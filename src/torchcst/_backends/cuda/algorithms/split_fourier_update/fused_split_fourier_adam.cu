// Fused CUDA optimizer kernels for Split Fourier Adam, Trust-Region Adam,
// and PR #186 movement-penalized + moment-transporting CSTAdam/CSTAdamW/CSTRMSprop.
// Supports both float32 and float64 [A, 5] atom tables, zero host syncs,
// zero temporary [A, 5] allocations, and 100% CUDA Graph capturability.

#include <torch/extension.h>
#include <pybind11/stl.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

namespace split_fourier_update {

using torch::Tensor;

constexpr int BLOCK_THREADS = 256;
constexpr int CST_THREADS = 128;
// CUDA 12.1+ supports 32 KB by-value kernel arguments (32,764 B) on sm_70+,
// allowing up to 256 uniform / 224 heterogeneous tables to launch in ONE
// single CUDA-Graph-safe kernel launch with zero H2D descriptor copies.
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12010
constexpr int kMaxHeteroTables = 224;
constexpr int kMaxUniformTables = 256;
constexpr size_t kMaxKernelArgBytes = 31000;
#else
constexpr int kMaxHeteroTables = 24;
constexpr int kMaxUniformTables = 64;
constexpr size_t kMaxKernelArgBytes = 3600;
#endif
constexpr int64_t MAX_GRID_X = 2147483647LL;
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double TWO_PI = 6.283185307179586476925286766559005768;
constexpr double INV_PI = 0.318309886183790671537767526745028724;
constexpr double INV_2PI = 0.159154943091895335768883763372514362;

struct StepRef {
    void* ptr;   // nullptr when host scalar (already incremented in `val`)
    double val;  // incremented step value when kind == 0
    int kind;    // 0: host scalar, 1: CUDA float*, 2: CUDA double*, 3: CUDA int64_t*
};

struct AxisConstants {
    double m;
    double alpha;
    double coef;
    int32_t width;
    float m_f;
    float m2_f;
    float alpha_f;
    float coef_f;
};

struct AxisConstantsF32 {
    int32_t width;
    float m_f;
    float m2_f;
    float alpha_f;
    float coef_f;
};

struct FieldRatios {
    double r[5];
};

inline AxisConstants make_axis_constants(int64_t width) {
    const double dw = static_cast<double>(width);
    const double m = static_cast<double>(width / 4);
    const double speed = PI * std::sqrt((1.0 - 1.0 / (dw * dw)) / 3.0);
    const double alpha = (PI / dw) / speed;
    const double coef = -0.75 * (dw * dw) / (dw * dw - 1.0);
    const float m_f = static_cast<float>(m);
    return AxisConstants{
        m,
        alpha,
        coef,
        static_cast<int32_t>(width),
        m_f,
        m_f * m_f,
        static_cast<float>(alpha),
        static_cast<float>(coef),
    };
}

__device__ __forceinline__ AxisConstantsF32 make_axis_constants_f32(int32_t width) {
    const float wf = static_cast<float>(width);
    const float m_f = static_cast<float>(width >> 2);
    const float w2_f = wf * wf;
    const float w2m1_f = fmaf(wf, wf, -1.0f);
    const float alpha_f = rsqrtf(w2m1_f * (1.0f / 3.0f));
    const float coef_f = -0.75f * w2_f / w2m1_f;
    return AxisConstantsF32{width, m_f, m_f * m_f, alpha_f, coef_f};
}

__device__ __forceinline__ AxisConstantsF32 to_axis_f32(const AxisConstants& ax) {
    return AxisConstantsF32{ax.width, ax.m_f, ax.m2_f, ax.alpha_f, ax.coef_f};
}

__device__ __forceinline__ double load_step_next(const StepRef& ref) {
    if (ref.kind == 0) {
        return ref.val;
    }
    if (ref.kind == 1) {
        return static_cast<double>(*reinterpret_cast<const float*>(ref.ptr)) + 1.0;
    }
    if (ref.kind == 2) {
        return (*reinterpret_cast<const double*>(ref.ptr)) + 1.0;
    }
    return static_cast<double>(*reinterpret_cast<const int64_t*>(ref.ptr)) + 1.0;
}

__device__ __forceinline__ double load_step_current(const StepRef& ref) {
    if (ref.kind == 0) {
        return ref.val;
    }
    if (ref.kind == 1) {
        return static_cast<double>(*reinterpret_cast<const float*>(ref.ptr));
    }
    if (ref.kind == 2) {
        return *reinterpret_cast<const double*>(ref.ptr);
    }
    return static_cast<double>(*reinterpret_cast<const int64_t*>(ref.ptr));
}

__device__ __forceinline__ void store_step(const StepRef& ref, double val) {
    if (ref.kind == 1) {
        *reinterpret_cast<float*>(ref.ptr) = static_cast<float>(val);
    } else if (ref.kind == 2) {
        *reinterpret_cast<double*>(ref.ptr) = val;
    } else if (ref.kind == 3) {
        *reinterpret_cast<int64_t*>(ref.ptr) = static_cast<int64_t>(val);
    }
}

__global__ void bump_step_kernel(StepRef ref) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double next_val = load_step_next(ref);
        store_step(ref, next_val);
    }
}

__device__ __forceinline__ float mul_rn(float a, float b) {
    return __fmul_rn(a, b);
}
__device__ __forceinline__ double mul_rn(double a, double b) {
    return __dmul_rn(a, b);
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    return fmaf(a, b, c);
}
__device__ __forceinline__ double fma_rn(double a, double b, double c) {
    return fma(a, b, c);
}

__device__ __forceinline__ float abs_t(float x) {
    return fabsf(x);
}
__device__ __forceinline__ double abs_t(double x) {
    return fabs(x);
}

// Bit-exact match to ATen at::native::lerp(m, g, T(1.0 - beta1)).
template <typename T>
__device__ __forceinline__ T adam_update_m(T m, T g, double beta1) {
    const T w1 = static_cast<T>(1.0 - beta1);
    return (abs_t(w1) < T(0.5))
        ? (m + w1 * (g - m))
        : (g - (g - m) * (T(1) - w1));
}

// Bit-exact match to ATen _foreach_mul_(v, beta2) + _foreach_addcmul_(v, g, g, 1 - beta2).
template <typename T>
__device__ __forceinline__ T adam_update_v(T v, T g, double beta2) {
    const T b2 = static_cast<T>(beta2);
    const T w2 = static_cast<T>(1.0 - beta2);
    const T v_scaled = mul_rn(v, b2);
    if (w2 == T(1)) {
        return fma_rn(g, g, v_scaled);
    }
    return fma_rn(w2, mul_rn(g, g), v_scaled);
}

// Pure-FP32 variants taking host-precomputed float constants (zero FP64 ops per atom).
__device__ __forceinline__ float adam_update_m_fp32(float m, float g, float w1) {
    return (fabsf(w1) < 0.5f)
        ? (m + w1 * (g - m))
        : (g - (g - m) * (1.0f - w1));
}

__device__ __forceinline__ float adam_update_v_fp32(float v, float g, float b2, float w2) {
    const float v_scaled = __fmul_rn(v, b2);
    if (w2 == 1.0f) {
        return fmaf(g, g, v_scaled);
    }
    return fmaf(w2, __fmul_rn(g, g), v_scaled);
}

inline double host_log_beta(double beta) {
    return (beta > 0.0) ? std::log(beta) : 0.0;
}

inline double host_bias_correction_from_log(double log_beta, double t) {
    return (log_beta == 0.0) ? 1.0 : -std::expm1(t * log_beta);
}

// Exact FP64 bias correction: 1 - beta^t = -expm1(t * log(beta)), safe for beta = 0 and beta = 1 - 1e-9.
__device__ __forceinline__ double bias_correction_fp64(double beta, double t) {
    if (beta == 0.0) {
        return 1.0;
    }
    return -expm1(t * log(beta));
}

// Zero-log variant using host-precomputed log_beta = (beta > 0) ? log(beta) : 0.
__device__ __forceinline__ double bias_correction_from_log_fp64(double log_beta, double t) {
    if (log_beta == 0.0) {
        return 1.0;
    }
    return -expm1(t * log_beta);
}

__device__ __forceinline__ double atomic_add_double(double* address, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    return atomicAdd(address, val);
#else
    unsigned long long int* address_as_ull =
        reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *address_as_ull;
    unsigned long long int assumed;
    do {
        assumed = old;
        old = atomicCAS(
            address_as_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

// Every thread in the block MUST participate (inactive threads pass 0.0).
template <int K>
__device__ __forceinline__ void block_reduce_add(double (&vals)[K], double* global_out) {
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            vals[k] += __shfl_down_sync(mask, vals[k], offset);
        }
    }

    __shared__ double smem[32][K];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            smem[warp][k] = vals[k];
        }
    }
    __syncthreads();

    if (warp == 0) {
        #pragma unroll
        for (int k = 0; k < K; ++k) {
            vals[k] = (lane < num_warps) ? smem[lane][k] : 0.0;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                vals[k] += __shfl_down_sync(mask, vals[k], offset);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int k = 0; k < K; ++k) {
                atomic_add_double(&global_out[k], vals[k]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact O(1) closed-form sinc-quotient axis overlap and 5x5 moment transfer
// ---------------------------------------------------------------------------

__device__ __forceinline__ void sinc_d012_fp64(
    double x,
    double& s0,
    double& s1,
    double& s2
) {
    if (fabs(x) < 0.25) {
        const double x2 = x * x;
        s0 = 1.0 + x2 * (-1.0 / 6.0 + x2 * (1.0 / 120.0 + x2 * (-1.0 / 5040.0 +
             x2 * (1.0 / 362880.0 + x2 * (-1.0 / 39916800.0 +
             x2 * (1.0 / 6227020800.0 - x2 / 1307674368000.0))))));
        s1 = x * (-1.0 / 3.0 + x2 * (1.0 / 30.0 + x2 * (-1.0 / 840.0 +
             x2 * (1.0 / 45360.0 + x2 * (-1.0 / 3991680.0 +
             x2 * (1.0 / 518918400.0 - x2 / 93405312000.0))))));
        s2 = -1.0 / 3.0 + x2 * (1.0 / 10.0 + x2 * (-1.0 / 168.0 +
             x2 * (1.0 / 6480.0 + x2 * (-1.0 / 443520.0 +
             x2 * (1.0 / 47174400.0 - x2 / 7185024000.0)))));
    } else {
        const double r = 1.0 / x;
        double sx, cx;
        sincos(x, &sx, &cx);
        s0 = sx * r;
        s1 = (cx - s0) * r;
        s2 = -s0 - 2.0 * s1 * r;
    }
}

__device__ __forceinline__ void axis_overlap_fp64(
    double new_c,
    double new_s,
    double old_c,
    double old_s,
    const AxisConstants& ax,
    double G[3][3]
) {
    const double m = ax.m;
    const double alpha = ax.alpha;
    const double theta = (new_c - old_c) * alpha;
    const double q = rint(theta * INV_PI);
    const double tr = theta - q * PI;
    const double sig = ((q - 2.0 * floor(q * 0.5)) == 0.0) ? 1.0 : -1.0;

    const double mtr = m * tr;
    double a0, a1_s, a2_s;
    double b0, b1, b2;
    sinc_d012_fp64(mtr, a0, a1_s, a2_s);
    sinc_d012_fp64(tr, b0, b1, b2);
    const double a1 = m * a1_s;
    const double m2 = m * m;
    const double a2 = m2 * a2_s;

    const double inv_b0 = 1.0 / b0;
    const double u0 = a0 * inv_b0;
    const double u1 = (a1 - u0 * b1) * inv_b0;
    const double u2 = (a2 - 2.0 * u1 * b1 - u0 * b2) * inv_b0;

    double sm, cm;
    sincos(mtr, &sm, &cm);
    const double c3m = cm * (4.0 * cm * cm - 3.0);
    const double s3m = sm * (3.0 - 4.0 * sm * sm);

    const double h = 0.5 * sig;
    const double c0_p = h * cm * u0;
    const double c0_m = h * c3m * u0;
    const double ha = h * alpha;
    const double s1_p = ha * (m * u0 * sm - u1 * cm);
    const double s1_m = ha * (3.0 * m * u0 * s3m - u1 * c3m);
    const double ha2 = ha * alpha;
    const double c2_p = ha2 * ((m2 * u0 - u2) * cm + 2.0 * m * u1 * sm);
    const double c2_m = ha2 * ((9.0 * m2 * u0 - u2) * c3m + 6.0 * m * u1 * s3m);

    double bn, an;
    double bo, ao;
    sincos(new_s, &bn, &an);
    sincos(old_s, &bo, &ao);
    const double vn_p = an + bn;
    const double vn_m = an - bn;
    const double dn_p = vn_m;
    const double dn_m = -vn_p;
    const double vo_p = ao + bo;
    const double vo_m = ao - bo;
    const double do_p = vo_m;
    const double do_m = -vo_p;

    const double inv_den = 1.0 / (1.0 + ax.coef * (2.0 * bo * ao));

    const double vv_s1 = vn_p * vo_p * s1_p + vn_m * vo_m * s1_m;
    G[0][0] = vn_p * vo_p * c0_p + vn_m * vo_m * c0_m;
    G[0][1] = vv_s1 * inv_den;
    G[0][2] = vn_p * do_p * c0_p + vn_m * do_m * c0_m;
    G[1][0] = -vv_s1;
    G[1][1] = (vn_p * vo_p * c2_p + vn_m * vo_m * c2_m) * inv_den;
    G[1][2] = -(vn_p * do_p * s1_p + vn_m * do_m * s1_m);
    G[2][0] = dn_p * vo_p * c0_p + dn_m * vo_m * c0_m;
    G[2][1] = (dn_p * vo_p * s1_p + dn_m * vo_m * s1_m) * inv_den;
    G[2][2] = dn_p * do_p * c0_p + dn_m * do_m * c0_m;
}

__device__ __forceinline__ void axis_frame_overlap_fp64(
    double new_c,
    double new_s,
    double old_c,
    double old_s,
    const AxisConstants& ax,
    double A[3][3]
) {
    const double m = ax.m;
    const double m2 = m * m;
    const double alpha = ax.alpha;

    const double theta = (new_c - old_c) * alpha;
    const double q = rint(theta * INV_PI);
    const double tr = theta - q * PI;
    const double sig =
        ((static_cast<long long>(llround(fabs(q))) & 1LL) != 0LL) ? -1.0 : 1.0;
    const double mtr = m * tr;

    double a0, a1_s, a2_s;
    double b0, b1, b2;
    sinc_d012_fp64(mtr, a0, a1_s, a2_s);
    sinc_d012_fp64(tr, b0, b1, b2);
    const double a1 = m * a1_s;
    const double a2 = m2 * a2_s;

    const double inv_b0 = 1.0 / b0;
    const double u0 = a0 * inv_b0;
    const double u1 = (a1 - u0 * b1) * inv_b0;
    const double u2 = (a2 - 2.0 * u1 * b1 - u0 * b2) * inv_b0;

    double sm, cm;
    sincos(mtr, &sm, &cm);
    const double c3m = cm * (4.0 * cm * cm - 3.0);
    const double s3m = sm * (3.0 - 4.0 * sm * sm);

    const double h = 0.5 * sig;
    const double c0_p = h * cm * u0;
    const double c0_m = h * c3m * u0;
    const double ha = h * alpha;
    const double s1_p = ha * (m * u0 * sm - u1 * cm);
    const double s1_m = ha * (3.0 * m * u0 * s3m - u1 * c3m);
    const double ha2 = ha * alpha;
    const double c2_p = ha2 * ((m2 * u0 - u2) * cm + 2.0 * m * u1 * sm);
    const double c2_m = ha2 * ((9.0 * m2 * u0 - u2) * c3m + 6.0 * m * u1 * s3m);

    double bn, an;
    double bo, ao;
    sincos(new_s, &bn, &an);
    sincos(old_s, &bo, &ao);
    const double vn_p = an + bn;
    const double vn_m = an - bn;
    const double dn_p = vn_m;
    const double dn_m = -vn_p;
    const double vo_p = ao + bo;
    const double vo_m = ao - bo;
    const double do_p = vo_m;
    const double do_m = -vo_p;

    const double inv_sq_o = rsqrt(1.0 + ax.coef * (2.0 * bo * ao));
    const double inv_sq_n = rsqrt(1.0 + ax.coef * (2.0 * bn * an));

    const double vv_s1 = vn_p * vo_p * s1_p + vn_m * vo_m * s1_m;
    A[0][0] = vn_p * vo_p * c0_p + vn_m * vo_m * c0_m;
    A[0][1] = vv_s1 * inv_sq_o;
    A[0][2] = vn_p * do_p * c0_p + vn_m * do_m * c0_m;
    A[1][0] = -vv_s1 * inv_sq_n;
    A[1][1] = (vn_p * vo_p * c2_p + vn_m * vo_m * c2_m) * (inv_sq_n * inv_sq_o);
    A[1][2] = -(vn_p * do_p * s1_p + vn_m * do_m * s1_m) * inv_sq_n;
    A[2][0] = dn_p * vo_p * c0_p + dn_m * vo_m * c0_m;
    A[2][1] = (dn_p * vo_p * s1_p + dn_m * vo_m * s1_m) * inv_sq_o;
    A[2][2] = dn_p * do_p * c0_p + dn_m * do_m * c0_m;
}

__device__ __forceinline__ void build_frame_transfer_fp64(
    const double new_p[5],
    const double old_p[5],
    const AxisConstants& ax_out,
    const AxisConstants& ax_in,
    double Q[5][5]
) {
    double L[3][3];
    double R[3][3];
    axis_frame_overlap_fp64(new_p[1], new_p[2], old_p[1], old_p[2], ax_out, L);
    axis_frame_overlap_fp64(new_p[3], new_p[4], old_p[3], old_p[4], ax_in, R);

    const double r00 = R[0][0];
    const double l00 = L[0][0];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            Q[i][j] = L[i][j] * r00;
        }
        Q[i][3] = L[i][0] * R[0][1];
        Q[i][4] = L[i][0] * R[0][2];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const double ri0 = R[i + 1][0];
        Q[i + 3][0] = l00 * ri0;
        Q[i + 3][1] = L[0][1] * ri0;
        Q[i + 3][2] = L[0][2] * ri0;
        Q[i + 3][3] = l00 * R[i + 1][1];
        Q[i + 3][4] = l00 * R[i + 1][2];
    }
}

__device__ __forceinline__ void build_transfer_fp64(
    const double new_p[5],
    const double old_p[5],
    const AxisConstants& ax_out,
    const AxisConstants& ax_in,
    double rho,
    double Tmat[5][5]
) {
    double L[3][3];
    double R[3][3];
    axis_overlap_fp64(new_p[1], new_p[2], old_p[1], old_p[2], ax_out, L);
    axis_overlap_fp64(new_p[3], new_p[4], old_p[3], old_p[4], ax_in, R);

    const double r00 = R[0][0];
    const double l00 = L[0][0];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            Tmat[i][j] = L[i][j] * r00;
        }
        Tmat[i][3] = L[i][0] * R[0][1];
        Tmat[i][4] = L[i][0] * R[0][2];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const double ri0 = R[i + 1][0];
        Tmat[i + 3][0] = l00 * ri0;
        Tmat[i + 3][1] = L[0][1] * ri0;
        Tmat[i + 3][2] = L[0][2] * ri0;
        Tmat[i + 3][3] = l00 * R[i + 1][1];
        Tmat[i + 3][4] = l00 * R[i + 1][2];
    }

    const double a_old = old_p[0];
    const double a_new = new_p[0];
    const double abs_a_old = fabs(a_old);
    const bool active = abs_a_old > 1e-4 * rho;
    const double safe = active ? a_old : 1.0;
    const double ratio = active ? fmin(2.0, fmax(-2.0, a_new / safe)) : 0.0;
    const double inv = (abs_a_old > 1e-2 * rho) ? (1.0 / safe) : 0.0;

    #pragma unroll
    for (int j = 1; j < 5; ++j) {
        Tmat[0][j] *= inv;
    }
    #pragma unroll
    for (int i = 1; i < 5; ++i) {
        Tmat[i][0] *= a_new;
        #pragma unroll
        for (int j = 1; j < 5; ++j) {
            Tmat[i][j] *= ratio;
        }
    }
}

// Fast FP32 overlap + 5x5 transfer for T = float:
// Hot normal-step path (|dc| < 16 and |theta| < 1.5, i.e. q == 0 guaranteed):
// executes ZERO FP64 instructions. Cold large-jump branch uses 3-FMA FP64 range
// reduction so dc up to 5000+ across width = 8..16384 stays within 1-3 FP32 ULPs.
__device__ __forceinline__ void sinc_d012_fp32_from_trig(
    float x,
    float sx,
    float cx,
    float& s0,
    float& s1,
    float& s2
) {
    if (fabsf(x) < 0.35f) {
        const float x2 = x * x;
        s0 = 1.0f + x2 * (-1.0f / 6.0f + x2 * (1.0f / 120.0f +
             x2 * (-1.0f / 5040.0f + x2 * (1.0f / 362880.0f))));
        s1 = x * (-1.0f / 3.0f + x2 * (1.0f / 30.0f +
             x2 * (-1.0f / 840.0f + x2 * (1.0f / 45360.0f))));
        s2 = -1.0f / 3.0f + x2 * (1.0f / 10.0f +
             x2 * (-1.0f / 168.0f + x2 * (1.0f / 6480.0f)));
    } else {
        const float r = 1.0f / x;
        s0 = sx * r;
        s1 = (cx - s0) * r;
        s2 = -s0 - 2.0f * s1 * r;
    }
}

__device__ __forceinline__ void sinc_d012_fp32(
    float x,
    float& s0,
    float& s1,
    float& s2
) {
    if (fabsf(x) < 0.35f) {
        const float x2 = x * x;
        s0 = 1.0f + x2 * (-1.0f / 6.0f + x2 * (1.0f / 120.0f +
             x2 * (-1.0f / 5040.0f + x2 * (1.0f / 362880.0f))));
        s1 = x * (-1.0f / 3.0f + x2 * (1.0f / 30.0f +
             x2 * (-1.0f / 840.0f + x2 * (1.0f / 45360.0f))));
        s2 = -1.0f / 3.0f + x2 * (1.0f / 10.0f +
             x2 * (-1.0f / 168.0f + x2 * (1.0f / 6480.0f)));
    } else {
        const float r = 1.0f / x;
        float sx, cx;
        sincosf(x, &sx, &cx);
        s0 = sx * r;
        s1 = (cx - s0) * r;
        s2 = -s0 - 2.0f * s1 * r;
    }
}

__device__ __forceinline__ void axis_overlap_fp32(
    float new_c,
    float new_s,
    float old_c,
    float ao,
    float bo,
    const AxisConstantsF32& ax,
    float G[3][3]
) {
    const float m = ax.m_f;
    const float m2 = ax.m2_f;
    const float alpha = ax.alpha_f;

    const float dc_f = new_c - old_c;
    const float theta_f = dc_f * alpha;
    float tr_f, mtr_f, mtr_trig_f, sig;
    if (fabsf(dc_f) < 16.0f && fabsf(theta_f) < 1.5f) {
        // Hot path: q == 0 guaranteed, |mtr| < 7 rad -> ZERO FP64 instructions.
        tr_f = theta_f;
        mtr_f = m * tr_f;
        mtr_trig_f = mtr_f;
        sig = 1.0f;
    } else {
        // Cold large-jump path: exact FP64 modular range reduction.
        const double dw = static_cast<double>(ax.width);
        const double alpha64 = rsqrt((dw * dw - 1.0) * (1.0 / 3.0));
        const double m64 = static_cast<double>(ax.width >> 2);
        const double theta64 =
            (static_cast<double>(new_c) - static_cast<double>(old_c)) * alpha64;
        const double q = rint(theta64 * INV_PI);
        const double tr64 = theta64 - q * PI;
        sig = ((static_cast<long long>(llround(fabs(q))) & 1LL) != 0LL)
            ? -1.0f
            : 1.0f;
        const double mtr64 = m64 * tr64;
        const double mtr_trig64 = mtr64 - rint(mtr64 * INV_2PI) * TWO_PI;
        tr_f = static_cast<float>(tr64);
        mtr_f = static_cast<float>(mtr64);
        mtr_trig_f = static_cast<float>(mtr_trig64);
    }

    float sm, cm;
    sincosf(mtr_trig_f, &sm, &cm);

    float a0, a1_s, a2_s;
    float b0, b1, b2;
    sinc_d012_fp32_from_trig(mtr_f, sm, cm, a0, a1_s, a2_s);
    sinc_d012_fp32(tr_f, b0, b1, b2);
    const float a1 = m * a1_s;
    const float a2 = m2 * a2_s;

    const float inv_b0 = 1.0f / b0;
    const float u0 = a0 * inv_b0;
    const float u1 = (a1 - u0 * b1) * inv_b0;
    const float u2 = (a2 - 2.0f * u1 * b1 - u0 * b2) * inv_b0;

    const float c3m = cm * (4.0f * cm * cm - 3.0f);
    const float s3m = sm * (3.0f - 4.0f * sm * sm);

    const float h = 0.5f * sig;
    const float c0_p = h * cm * u0;
    const float c0_m = h * c3m * u0;
    const float ha = h * alpha;
    const float s1_p = ha * (m * u0 * sm - u1 * cm);
    const float s1_m = ha * (3.0f * m * u0 * s3m - u1 * c3m);
    const float ha2 = ha * alpha;
    const float c2_p = ha2 * ((m2 * u0 - u2) * cm + 2.0f * m * u1 * sm);
    const float c2_m = ha2 * ((9.0f * m2 * u0 - u2) * c3m + 6.0f * m * u1 * s3m);

    float bn, an;
    sincosf(new_s, &bn, &an);
    const float vn_p = an + bn;
    const float vn_m = an - bn;
    const float dn_p = vn_m;
    const float dn_m = -vn_p;
    const float vo_p = ao + bo;
    const float vo_m = ao - bo;
    const float do_p = vo_m;
    const float do_m = -vo_p;

    const float inv_den = 1.0f / (1.0f + ax.coef_f * (2.0f * ao * bo));

    const float vv_s1 = vn_p * vo_p * s1_p + vn_m * vo_m * s1_m;
    G[0][0] = vn_p * vo_p * c0_p + vn_m * vo_m * c0_m;
    G[0][1] = vv_s1 * inv_den;
    G[0][2] = vn_p * do_p * c0_p + vn_m * do_m * c0_m;
    G[1][0] = -vv_s1;
    G[1][1] = (vn_p * vo_p * c2_p + vn_m * vo_m * c2_m) * inv_den;
    G[1][2] = -(vn_p * do_p * s1_p + vn_m * do_m * s1_m);
    G[2][0] = dn_p * vo_p * c0_p + dn_m * vo_m * c0_m;
    G[2][1] = (dn_p * vo_p * s1_p + dn_m * vo_m * s1_m) * inv_den;
    G[2][2] = dn_p * do_p * c0_p + dn_m * do_m * c0_m;
}

__device__ __forceinline__ void build_transfer_fp32(
    const float new_p[5],
    const float old_p[5],
    const AxisConstantsF32& ax_out,
    const AxisConstantsF32& ax_in,
    float ao_out,
    float bo_out,
    float ao_in,
    float bo_in,
    float rho,
    float Tmat[5][5]
) {
    float L[3][3];
    float R[3][3];
    axis_overlap_fp32(new_p[1], new_p[2], old_p[1], ao_out, bo_out, ax_out, L);
    axis_overlap_fp32(new_p[3], new_p[4], old_p[3], ao_in, bo_in, ax_in, R);

    const float r00 = R[0][0];
    const float l00 = L[0][0];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            Tmat[i][j] = L[i][j] * r00;
        }
        Tmat[i][3] = L[i][0] * R[0][1];
        Tmat[i][4] = L[i][0] * R[0][2];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float ri0 = R[i + 1][0];
        Tmat[i + 3][0] = l00 * ri0;
        Tmat[i + 3][1] = L[0][1] * ri0;
        Tmat[i + 3][2] = L[0][2] * ri0;
        Tmat[i + 3][3] = l00 * R[i + 1][1];
        Tmat[i + 3][4] = l00 * R[i + 1][2];
    }

    const float a_old = old_p[0];
    const float a_new = new_p[0];
    const float abs_a_old = fabsf(a_old);
    const bool active = abs_a_old > 1e-4f * rho;
    const float safe = active ? a_old : 1.0f;
    const float ratio = active ? fminf(2.0f, fmaxf(-2.0f, a_new / safe)) : 0.0f;
    const float inv = (abs_a_old > 1e-2f * rho) ? (1.0f / safe) : 0.0f;

    #pragma unroll
    for (int j = 1; j < 5; ++j) {
        Tmat[0][j] *= inv;
    }
    #pragma unroll
    for (int i = 1; i < 5; ++i) {
        Tmat[i][0] *= a_new;
        #pragma unroll
        for (int j = 1; j < 5; ++j) {
            Tmat[i][j] *= ratio;
        }
    }
}

// Branchless degree-8 FP32 polynomials for sinc(x) and its 1st/2nd derivatives
// on |x| <= 0.5 (verified < 4e-8 max abs error vs FP64 oracle).
__device__ __forceinline__ void sinc_d012_poly_fp32(
    float x,
    float& s0,
    float& s1,
    float& s2
) {
    const float x2 = x * x;
    s0 = fmaf(
        x2,
        fmaf(
            x2,
            fmaf(
                x2,
                fmaf(x2, 1.0f / 362880.0f, -1.0f / 5040.0f),
                1.0f / 120.0f
            ),
            -1.0f / 6.0f
        ),
        1.0f
    );
    s1 = x * fmaf(
        x2,
        fmaf(
            x2,
            fmaf(
                x2,
                fmaf(x2, -1.0f / 3991680.0f, 1.0f / 45360.0f),
                -1.0f / 840.0f
            ),
            1.0f / 30.0f
        ),
        -1.0f / 3.0f
    );
    s2 = fmaf(
        x2,
        fmaf(
            x2,
            fmaf(
                x2,
                fmaf(x2, -1.0f / 443520.0f, 1.0f / 6480.0f),
                -1.0f / 168.0f
            ),
            1.0f / 10.0f
        ),
        -1.0f / 3.0f
    );
}

// Lean FP32 axis frame overlap dedicated to Algorithm 1' conic retraction.
// Because ||w||_2 <= 0.5 unconditionally by AM-GM, for all widths N >= 8:
//   |dc| <= 1.025, |tr| <= 0.224 < 0.35, |mtr| <= 0.447 <= 0.5, |ds| <= 0.5.
// This eliminates the unreachable FP64 cold branch, derives sin/cos(mtr)
// directly from sinc_d012_poly_fp32 (sm = mtr*a0, cm = a0 + mtr*a1_s), and
// computes sin/cos(new_s) via angle addition from (ao, bo) with zero sincosf
// calls on the conic fast path (6 sincosf -> 2 sincosf per atom).
__device__ __forceinline__ void axis_frame_overlap_conic_fp32(
    float new_c,
    float new_s,
    float old_c,
    float old_s,
    float ao,
    float bo,
    float inv_sq_o,
    const AxisConstantsF32& ax,
    float A[3][3]
) {
    const float m = ax.m_f;
    const float m2 = ax.m2_f;
    const float alpha = ax.alpha_f;

    const float dc_f = new_c - old_c;
    const float tr_f = dc_f * alpha;
    const float mtr_f = m * tr_f;
    const float ds_f = new_s - old_s;

    float a0, a1_s, a2_s;
    float b0, b1, b2;
    float sm, cm;
    float bn, an;

    if (
        fabsf(dc_f) <= 2.0f &&
        fabsf(tr_f) < 0.35f &&
        fabsf(mtr_f) <= 0.5f &&
        fabsf(ds_f) <= 0.55f
    ) {
        sinc_d012_poly_fp32(mtr_f, a0, a1_s, a2_s);
        sinc_d012_poly_fp32(tr_f, b0, b1, b2);
        sm = mtr_f * a0;
        cm = fmaf(mtr_f, a1_s, a0);

        const float ds2 = ds_f * ds_f;
        const float sw = ds_f * fmaf(
            ds2,
            fmaf(
                ds2,
                fmaf(ds2, -1.0f / 5040.0f, 1.0f / 120.0f),
                -1.0f / 6.0f
            ),
            1.0f
        );
        const float cw = fmaf(
            ds2,
            fmaf(
                ds2,
                fmaf(
                    ds2,
                    fmaf(ds2, 1.0f / 40320.0f, -1.0f / 720.0f),
                    1.0f / 24.0f
                ),
                -0.5f
            ),
            1.0f
        );
        bn = fmaf(bo, cw, ao * sw);
        an = fmaf(ao, cw, -bo * sw);
    } else {
        // Only reachable for huge finite coordinates (|old_c| or |old_s| >= 2^20)
        // or NaN inputs; still q == 0 for all finite FP32 values (zero FP64).
        sincosf(mtr_f, &sm, &cm);
        sinc_d012_fp32_from_trig(mtr_f, sm, cm, a0, a1_s, a2_s);
        sinc_d012_fp32(tr_f, b0, b1, b2);
        sincosf(new_s, &bn, &an);
    }

    const float a1 = m * a1_s;
    const float a2 = m2 * a2_s;

    const float inv_b0 = 1.0f / b0;
    const float u0 = a0 * inv_b0;
    const float u1 = (a1 - u0 * b1) * inv_b0;
    const float u2 = (a2 - 2.0f * u1 * b1 - u0 * b2) * inv_b0;

    const float c3m = cm * fmaf(4.0f * cm, cm, -3.0f);
    const float s3m = sm * fmaf(-4.0f * sm, sm, 3.0f);

    const float h = 0.5f;
    const float c0_p = h * cm * u0;
    const float c0_m = h * c3m * u0;
    const float ha = h * alpha;
    const float s1_p = ha * (m * u0 * sm - u1 * cm);
    const float s1_m = ha * (3.0f * m * u0 * s3m - u1 * c3m);
    const float ha2 = ha * alpha;
    const float c2_p = ha2 * ((m2 * u0 - u2) * cm + 2.0f * m * u1 * sm);
    const float c2_m = ha2 * ((9.0f * m2 * u0 - u2) * c3m + 6.0f * m * u1 * s3m);

    const float vn_p = an + bn;
    const float vn_m = an - bn;
    const float dn_p = vn_m;
    const float dn_m = -vn_p;
    const float vo_p = ao + bo;
    const float vo_m = ao - bo;
    const float do_p = vo_m;
    const float do_m = -vo_p;

    const float inv_sq_n = rsqrtf(fmaf(ax.coef_f, 2.0f * an * bn, 1.0f));

    const float vv_s1 = vn_p * vo_p * s1_p + vn_m * vo_m * s1_m;
    A[0][0] = vn_p * vo_p * c0_p + vn_m * vo_m * c0_m;
    A[0][1] = vv_s1 * inv_sq_o;
    A[0][2] = vn_p * do_p * c0_p + vn_m * do_m * c0_m;
    A[1][0] = -vv_s1 * inv_sq_n;
    A[1][1] = (vn_p * vo_p * c2_p + vn_m * vo_m * c2_m) * (inv_sq_n * inv_sq_o);
    A[1][2] = -(vn_p * do_p * s1_p + vn_m * do_m * s1_m) * inv_sq_n;
    A[2][0] = dn_p * vo_p * c0_p + dn_m * vo_m * c0_m;
    A[2][1] = (dn_p * vo_p * s1_p + dn_m * vo_m * s1_m) * inv_sq_o;
    A[2][2] = dn_p * do_p * c0_p + dn_m * do_m * c0_m;
}

__device__ __forceinline__ void apply_frame_transport_conic_fp32(
    float new_co,
    float new_so,
    float old_co,
    float old_so,
    float ao_out,
    float bo_out,
    float inv_sq_o,
    float new_ci,
    float new_si,
    float old_ci,
    float old_si,
    float ao_in,
    float bo_in,
    float inv_sq_i,
    const AxisConstantsF32& ax_out,
    const AxisConstantsF32& ax_in,
    const float m_in[5],
    float* __restrict__ m_out
) {
    float l0_dot, l1_dot, l2_dot, l00, l10, l20;
    {
        float L[3][3];
        axis_frame_overlap_conic_fp32(
            new_co, new_so, old_co, old_so, ao_out, bo_out, inv_sq_o, ax_out, L
        );
        l0_dot = fmaf(L[0][0], m_in[0], fmaf(L[0][1], m_in[1], L[0][2] * m_in[2]));
        l1_dot = fmaf(L[1][0], m_in[0], fmaf(L[1][1], m_in[1], L[1][2] * m_in[2]));
        l2_dot = fmaf(L[2][0], m_in[0], fmaf(L[2][1], m_in[1], L[2][2] * m_in[2]));
        l00 = L[0][0];
        l10 = L[1][0];
        l20 = L[2][0];
    }
    float R[3][3];
    axis_frame_overlap_conic_fp32(
        new_ci, new_si, old_ci, old_si, ao_in, bo_in, inv_sq_i, ax_in, R
    );
    const float s_in = fmaf(R[0][1], m_in[3], R[0][2] * m_in[4]);
    m_out[0] = fmaf(R[0][0], l0_dot, l00 * s_in);
    m_out[1] = fmaf(R[0][0], l1_dot, l10 * s_in);
    m_out[2] = fmaf(R[0][0], l2_dot, l20 * s_in);
    m_out[3] = fmaf(R[1][0], l0_dot, l00 * fmaf(R[1][1], m_in[3], R[1][2] * m_in[4]));
    m_out[4] = fmaf(R[2][0], l0_dot, l00 * fmaf(R[2][1], m_in[3], R[2][2] * m_in[4]));
}

// Coalesced [128, 5] (2.5 KB, gcd(5, 32) = 1 => zero SMEM bank conflicts)
// staging helpers for full 128-atom tiles. Uses 128-bit float4 vector loads
// and stores whenever the tile pointer is 16-byte aligned, with unit-stride
// contiguous float fallback otherwise.
__device__ __forceinline__ void load_tile_to_smem_5(
    const float* __restrict__ src,
    int64_t tile_base,
    float* __restrict__ smem_flat,
    int tid
) {
    const float* __restrict__ base_ptr = src + tile_base;
    if ((reinterpret_cast<uintptr_t>(base_ptr) & 15u) == 0u) {
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(base_ptr);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(smem_flat);
        dst4[tid] = src4[tid];
        if (tid < 32) {
            dst4[CST_THREADS + tid] = src4[CST_THREADS + tid];
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            smem_flat[k * CST_THREADS + tid] = base_ptr[k * CST_THREADS + tid];
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void store_smem_to_tile_5(
    float* __restrict__ dst,
    int64_t tile_base,
    const float* __restrict__ smem_flat,
    int tid
) {
    __syncthreads();
    float* __restrict__ base_ptr = dst + tile_base;
    if ((reinterpret_cast<uintptr_t>(base_ptr) & 15u) == 0u) {
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(base_ptr);
        const float4* __restrict__ src4 = reinterpret_cast<const float4*>(smem_flat);
        dst4[tid] = src4[tid];
        if (tid < 32) {
            dst4[CST_THREADS + tid] = src4[CST_THREADS + tid];
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            base_ptr[k * CST_THREADS + tid] = smem_flat[k * CST_THREADS + tid];
        }
    }
}

// Block-cooperative coalesced tile worker for Algorithm 1' (all 128 threads
// in the block MUST belong to the same table and be in bounds).
__device__ __forceinline__ void cst_frame_adam_tile_fp32(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t tile_base,
    int tid,
    float lr_f,
    float w1_f,
    float b2_f,
    float w2_f,
    float eps_f,
    float movement_penalty_f,
    float amplitude_weight_decay_f,
    float inv_bc1,
    float inv_sqrt_bc2,
    const AxisConstantsF32& ax_out,
    const AxisConstantsF32& ax_in,
    bool transport_first,
    const float ratios[5]
) {
    alignas(16) __shared__ float s_tile[CST_THREADS][5];
    float* smem_flat = &s_tile[0][0];

    load_tile_to_smem_5(p, tile_base, smem_flat, tid);
    const float a_old  = s_tile[tid][0];
    const float old_co = s_tile[tid][1];
    const float old_so = s_tile[tid][2];
    const float old_ci = s_tile[tid][3];
    const float old_si = s_tile[tid][4];

    float bo_out, ao_out, bo_in, ao_in;
    sincosf(old_so, &bo_out, &ao_out);
    sincosf(old_si, &bo_in,  &ao_in);

    const float q_o      = fmaf(ax_out.coef_f, 2.0f * ao_out * bo_out, 1.0f);
    const float q_i      = fmaf(ax_in.coef_f,  2.0f * ao_in  * bo_in,  1.0f);
    const float inv_sq_o = rsqrtf(q_o);
    const float inv_sq_i = rsqrtf(q_i);

    const bool active_a = (fabsf(a_old) > 1e-6f);
    const float inv_a   = active_a ? (1.0f / a_old) : 0.0f;

    __syncthreads();
    load_tile_to_smem_5(g, tile_base, smem_flat, tid);
    float g_tilde[5];
    g_tilde[0] = s_tile[tid][0];
    g_tilde[1] = active_a ? (s_tile[tid][1] * (inv_a * inv_sq_o)) : 0.0f;
    g_tilde[2] = active_a ? (s_tile[tid][2] * inv_a)              : 0.0f;
    g_tilde[3] = active_a ? (s_tile[tid][3] * (inv_a * inv_sq_i)) : 0.0f;
    g_tilde[4] = active_a ? (s_tile[tid][4] * inv_a)              : 0.0f;

    __syncthreads();
    load_tile_to_smem_5(m, tile_base, smem_flat, tid);
    float m_new[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        m_new[j] = adam_update_m_fp32(s_tile[tid][j], g_tilde[j], w1_f);
    }

    __syncthreads();
    load_tile_to_smem_5(v, tile_base, smem_flat, tid);
    const float lr_pen_f = lr_f * movement_penalty_f;
    float d_tilde[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const float vn = adam_update_v_fp32(s_tile[tid][j], g_tilde[j], b2_f, w2_f);
        s_tile[tid][j] = vn;
        if (lr_f != 0.0f) {
            const float denom =
                sqrtf(fmaxf(0.0f, vn)) * inv_sqrt_bc2 + eps_f + lr_pen_f;
            d_tilde[j] = (-lr_f * (m_new[j] * inv_bc1) / denom) * ratios[j];
        }
    }
    store_smem_to_tile_5(v, tile_base, smem_flat, tid);

    if (lr_f == 0.0f) {
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            s_tile[tid][j] = m_new[j];
        }
        store_smem_to_tile_5(m, tile_base, smem_flat, tid);
        return;
    }

    const float lr_wd_f = lr_f * amplitude_weight_decay_f;
    const float new_a = a_old + d_tilde[0] - lr_wd_f * a_old;
    const float scale = fmaxf(
        fabsf(new_a),
        fmaxf(
            fmaxf(fabsf(d_tilde[1]), fabsf(d_tilde[2])),
            fmaxf(fabsf(d_tilde[3]), fabsf(d_tilde[4]))
        )
    );
    float w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if (scale > 0.0f) {
        const float inv_s = 1.0f / scale;
        const float an = new_a * inv_s;
        const float v1 = d_tilde[1] * inv_s;
        const float v2 = d_tilde[2] * inv_s;
        const float v3 = d_tilde[3] * inv_s;
        const float v4 = d_tilde[4] * inv_s;
        const float pull =
            an / fmaf(an, an, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, v4 * v4))));
        w1 = pull * v1;
        w2 = pull * v2;
        w3 = pull * v3;
        w4 = pull * v4;
    }
    const float new_co = old_co + w1 * inv_sq_o;
    const float new_so = old_so + w2;
    const float new_ci = old_ci + w3 * inv_sq_i;
    const float new_si = old_si + w4;

    __syncthreads();
    s_tile[tid][0] = new_a;
    s_tile[tid][1] = new_co;
    s_tile[tid][2] = new_so;
    s_tile[tid][3] = new_ci;
    s_tile[tid][4] = new_si;
    store_smem_to_tile_5(p, tile_base, smem_flat, tid);

    float m_out[5];
    if (transport_first) {
        apply_frame_transport_conic_fp32(
            new_co, new_so, old_co, old_so, ao_out, bo_out, inv_sq_o,
            new_ci, new_si, old_ci, old_si, ao_in,  bo_in,  inv_sq_i,
            ax_out, ax_in, m_new, m_out
        );
    } else {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            m_out[j] = m_new[j];
        }
    }

    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        s_tile[tid][j] = m_out[j];
    }
    store_smem_to_tile_5(m, tile_base, smem_flat, tid);
}

// Orthonormal Tangent-Frame CSTAdam (Algorithm 1'):
//   1. Recover g_tilde = U_r^T G_W = S_r^{-1} g (g_tilde[0] exact even at a=0).
//   2. Standard Adam in U_r with current RMS (s = t) and optional K = lr * movement_penalty.
//   3. Scale-normalized VarPro / Gr(1, N) conic retraction:
//        a' = a + d_tilde[0] - lr * wd * a
//        w  = (a' / (a'^2 + ||d_tilde_xi||_2^2)) * d_tilde_xi   (||w||_2 = 0.5 sin(2 phi) <= 0.5)
//        xi' = xi + Q_r(xi)^{-1/2} w
//   4. Guard-free contractive first-moment transport m_tilde_+ = (U_+^T U_-) m_tilde_-,
//      isotropy-preserving second-moment identity v_tilde_+ = v_tilde_-.
__device__ __forceinline__ void cst_frame_adam_atom_fp32(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t base,
    float lr_f,
    float w1_f,
    float b2_f,
    float w2_f,
    float eps_f,
    float movement_penalty_f,
    float amplitude_weight_decay_f,
    float inv_bc1,
    float inv_sqrt_bc2,
    const AxisConstantsF32& ax_out,
    const AxisConstantsF32& ax_in,
    bool transport_first,
    const float ratios[5]
) {
    const float a_old  = p[base + 0];
    const float old_co = p[base + 1];
    const float old_so = p[base + 2];
    const float old_ci = p[base + 3];
    const float old_si = p[base + 4];

    float bo_out, ao_out, bo_in, ao_in;
    sincosf(old_so, &bo_out, &ao_out);
    sincosf(old_si, &bo_in,  &ao_in);

    const float q_o      = fmaf(ax_out.coef_f, 2.0f * ao_out * bo_out, 1.0f);
    const float q_i      = fmaf(ax_in.coef_f,  2.0f * ao_in  * bo_in,  1.0f);
    const float inv_sq_o = rsqrtf(q_o);
    const float inv_sq_i = rsqrtf(q_i);

    const bool active_a = (fabsf(a_old) > 1e-6f);
    const float inv_a   = active_a ? (1.0f / a_old) : 0.0f;
    float g_tilde[5];
    g_tilde[0] = g[base + 0];
    g_tilde[1] = active_a ? (g[base + 1] * (inv_a * inv_sq_o)) : 0.0f;
    g_tilde[2] = active_a ? (g[base + 2] * inv_a)              : 0.0f;
    g_tilde[3] = active_a ? (g[base + 3] * (inv_a * inv_sq_i)) : 0.0f;
    g_tilde[4] = active_a ? (g[base + 4] * inv_a)              : 0.0f;

    if (lr_f == 0.0f) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            m[base + j] = adam_update_m_fp32(m[base + j], g_tilde[j], w1_f);
            v[base + j] = adam_update_v_fp32(v[base + j], g_tilde[j], b2_f, w2_f);
        }
        return;
    }

    const float lr_pen_f = lr_f * movement_penalty_f;
    const float lr_wd_f  = lr_f * amplitude_weight_decay_f;
    float m_new[5];
    float d_tilde[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const float mn = adam_update_m_fp32(m[base + j], g_tilde[j], w1_f);
        const float vn = adam_update_v_fp32(v[base + j], g_tilde[j], b2_f, w2_f);
        m_new[j] = mn;
        v[base + j] = vn;
        const float denom = sqrtf(fmaxf(0.0f, vn)) * inv_sqrt_bc2 + eps_f + lr_pen_f;
        d_tilde[j] = (-lr_f * (mn * inv_bc1) / denom) * ratios[j];
    }

    const float new_a = a_old + d_tilde[0] - lr_wd_f * a_old;
    const float scale = fmaxf(
        fabsf(new_a),
        fmaxf(
            fmaxf(fabsf(d_tilde[1]), fabsf(d_tilde[2])),
            fmaxf(fabsf(d_tilde[3]), fabsf(d_tilde[4]))
        )
    );
    float w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if (scale > 0.0f) {
        const float inv_s = 1.0f / scale;
        const float an = new_a * inv_s;
        const float v1 = d_tilde[1] * inv_s;
        const float v2 = d_tilde[2] * inv_s;
        const float v3 = d_tilde[3] * inv_s;
        const float v4 = d_tilde[4] * inv_s;
        const float pull = an / fmaf(an, an, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, v4 * v4))));
        w1 = pull * v1;
        w2 = pull * v2;
        w3 = pull * v3;
        w4 = pull * v4;
    }
    const float new_co = old_co + w1 * inv_sq_o;
    const float new_so = old_so + w2;
    const float new_ci = old_ci + w3 * inv_sq_i;
    const float new_si = old_si + w4;

    p[base + 0] = new_a;
    p[base + 1] = new_co;
    p[base + 2] = new_so;
    p[base + 3] = new_ci;
    p[base + 4] = new_si;

    if (transport_first) {
        apply_frame_transport_conic_fp32(
            new_co, new_so, old_co, old_so, ao_out, bo_out, inv_sq_o,
            new_ci, new_si, old_ci, old_si, ao_in,  bo_in,  inv_sq_i,
            ax_out, ax_in, m_new, &m[base]
        );
    } else {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            m[base + j] = m_new[j];
        }
    }
}

// Shared per-atom FP32 workers reused by single-table and multi-tensor kernels.
// Executes ZERO FP64 instructions on normal training steps (|dc| < 16 and |theta| < 1.5).
__device__ __forceinline__ void cst_adam_atom_fp32(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ m,
    float* __restrict__ v,
    int64_t base,
    float lr_f,
    float w1_f,
    float b2_f,
    float w2_f,
    float eps_f,
    float movement_penalty_f,
    float amplitude_weight_decay_f,
    float inv_bc1,
    float inv_sqrt_bc2_rms,
    bool use_prev_rms,
    const AxisConstantsF32& ax_out,
    const AxisConstantsF32& ax_in,
    float rho_f,
    bool transport_first,
    bool transport_second,
    const float ratios[5]
) {
    if (lr_f == 0.0f) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const float g_val = g[base + j];
            m[base + j] = adam_update_m_fp32(m[base + j], g_val, w1_f);
            v[base + j] = adam_update_v_fp32(v[base + j], g_val, b2_f, w2_f);
        }
        return;
    }

    float old_f[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        old_f[j] = p[base + j];
    }

    const bool has_penalty = (movement_penalty_f > 0.0f);
    const bool do_transport = transport_first || transport_second;

    float bo_out = 0.0f, ao_out = 1.0f;
    float bo_in = 0.0f, ao_in = 1.0f;
    if (has_penalty || do_transport) {
        sincosf(old_f[2], &bo_out, &ao_out);
        sincosf(old_f[4], &bo_in, &ao_in);
    }

    float D[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_penalty) {
        const float a2 = old_f[0] * old_f[0];
        D[0] = 1.0f;
        D[1] = a2 * (1.0f + ax_out.coef_f * (2.0f * bo_out * ao_out));
        D[2] = a2;
        D[3] = a2 * (1.0f + ax_in.coef_f * (2.0f * bo_in * ao_in));
        D[4] = a2;
    }

    const float lr_pen_f = lr_f * movement_penalty_f;
    const float lr_wd_f = lr_f * amplitude_weight_decay_f;

    float m_new[5];
    float v_new[5];
    float new_p_f[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const float g_val = g[base + j];
        const float m_old = m[base + j];
        const float v_old = v[base + j];
        const float mn = adam_update_m_fp32(m_old, g_val, w1_f);
        const float vn = adam_update_v_fp32(v_old, g_val, b2_f, w2_f);
        m_new[j] = mn;
        v_new[j] = vn;

        const float v_src = use_prev_rms ? v_old : vn;
        const float rms_j = sqrtf(fmaxf(0.0f, v_src)) * inv_sqrt_bc2_rms;
        const float h_j = rms_j + eps_f + lr_pen_f * D[j];
        const float m_hat_j = mn * inv_bc1;
        const float delta_j = (-lr_f * m_hat_j / h_j) * ratios[j];
        float np = old_f[j] + delta_j;
        if (j == 0 && lr_wd_f != 0.0f) {
            np -= lr_wd_f * old_f[0];
        }
        p[base + j] = np;
        new_p_f[j] = np;
    }

    if (do_transport) {
        float Tmat[5][5];
        build_transfer_fp32(
            new_p_f, old_f, ax_out, ax_in, ao_out, bo_out, ao_in, bo_in, rho_f, Tmat
        );

        if (transport_first) {
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    acc = fmaf(Tmat[i][j], m_new[j], acc);
                }
                m[base + i] = acc;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                m[base + j] = m_new[j];
            }
        }

        if (transport_second) {
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                float acc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    const float tij = Tmat[i][j];
                    acc = fmaf(tij * tij, v_new[j], acc);
                }
                v[base + i] = acc;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                v[base + j] = v_new[j];
            }
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            m[base + j] = m_new[j];
            v[base + j] = v_new[j];
        }
    }
}

__device__ __forceinline__ void cst_rmsprop_atom_fp32(
    float* __restrict__ p,
    const float* __restrict__ g,
    float* __restrict__ v,
    int64_t base,
    float lr_f,
    float alpha_f,
    float w_alpha_f,
    float eps_f,
    float movement_penalty_f,
    const AxisConstantsF32& ax_out,
    const AxisConstantsF32& ax_in,
    float rho_f,
    bool transport_second,
    const float ratios[5]
) {
    if (lr_f == 0.0f) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const float g_val = g[base + j];
            v[base + j] = adam_update_v_fp32(v[base + j], g_val, alpha_f, w_alpha_f);
        }
        return;
    }

    float old_f[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        old_f[j] = p[base + j];
    }

    const bool has_penalty = (movement_penalty_f > 0.0f);
    float bo_out = 0.0f, ao_out = 1.0f;
    float bo_in = 0.0f, ao_in = 1.0f;
    if (has_penalty || transport_second) {
        sincosf(old_f[2], &bo_out, &ao_out);
        sincosf(old_f[4], &bo_in, &ao_in);
    }

    float D[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (has_penalty) {
        const float a2 = old_f[0] * old_f[0];
        D[0] = 1.0f;
        D[1] = a2 * (1.0f + ax_out.coef_f * (2.0f * bo_out * ao_out));
        D[2] = a2;
        D[3] = a2 * (1.0f + ax_in.coef_f * (2.0f * bo_in * ao_in));
        D[4] = a2;
    }

    const float lr_pen_f = lr_f * movement_penalty_f;
    float v_new[5];
    float new_p_f[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const float g_val = g[base + j];
        const float vn = adam_update_v_fp32(v[base + j], g_val, alpha_f, w_alpha_f);
        v_new[j] = vn;
        const float rms_j = sqrtf(fmaxf(0.0f, vn));
        const float h_j = rms_j + eps_f + lr_pen_f * D[j];
        const float delta_j = (-lr_f * g_val / h_j) * ratios[j];
        const float np = old_f[j] + delta_j;
        p[base + j] = np;
        new_p_f[j] = np;
    }

    if (transport_second) {
        float Tmat[5][5];
        build_transfer_fp32(
            new_p_f, old_f, ax_out, ax_in, ao_out, bo_out, ao_in, bo_in, rho_f, Tmat
        );
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                const float tij = Tmat[i][j];
                acc = fmaf(tij * tij, v_new[j], acc);
            }
            v[base + i] = acc;
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            v[base + j] = v_new[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Fused Power Pair Step (SplitFourierAdam, direction="power")
//    2 launches, zero temporary [A, 5] buffers, zero race on step counters.
//    scratch[0..4] = [sum_a2_q, sum_a2_k, budget, raw_e, cross]
//    scratch[6..7] = [t_q, t_k]
// ---------------------------------------------------------------------------

template <typename T>
__global__ void power_pair_pass1_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ gq,
    const T* __restrict__ gk,
    T* __restrict__ mq,
    T* __restrict__ mk,
    T* __restrict__ vq,
    T* __restrict__ vk,
    StepRef ref_q,
    StepRef ref_k,
    double* __restrict__ scratch,
    int64_t A,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double coef
) {
    const double t_q = load_step_next(ref_q);
    const double t_k = load_step_next(ref_k);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scratch[6] = t_q;
        scratch[7] = t_k;
    }

    double vals[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    const int64_t total_atoms = 2 * A;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_atoms) {
        const bool is_k = (idx >= A);
        const int64_t a = is_k ? (idx - A) : idx;
        const int64_t base = a * 5;
        const T* p_ptr = is_k ? k : q;
        const T* g_ptr = is_k ? gk : gq;
        T* m_ptr = is_k ? mk : mq;
        T* v_ptr = is_k ? vk : vq;

        const double t = is_k ? t_k : t_q;
        const double bc1 = bias_correction_fp64(beta1, t);
        const double bc2 = bias_correction_fp64(beta2, t);
        const double sqrt_bc2 = sqrt(bc2);

        const double p0 = static_cast<double>(p_ptr[base + 0]);
        const double p2 = static_cast<double>(p_ptr[base + 2]);
        const double p4 = static_cast<double>(p_ptr[base + 4]);
        const double a2 = p0 * p0;

        double D[5];
        D[0] = 1.0;
        D[1] = a2 * (1.0 + coef * sin(2.0 * p2));
        D[2] = a2;
        D[3] = a2 * (1.0 + coef * sin(2.0 * p4));
        D[4] = a2;

        double b_sum = 0.0;
        double r_sum = 0.0;
        double c_sum = 0.0;
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const T g_val = g_ptr[base + j];
            const T m_new = adam_update_m(m_ptr[base + j], g_val, beta1);
            const T v_new = adam_update_v(v_ptr[base + j], g_val, beta2);
            m_ptr[base + j] = m_new;
            v_ptr[base + j] = v_new;

            const double denom =
                sqrt(fmax(0.0, static_cast<double>(v_new))) / sqrt_bc2 + eps;
            const double inv_denom = 1.0 / denom;
            const double adam_j = -lr * (static_cast<double>(m_new) / bc1) * inv_denom;
            const double raw_j = -lr * static_cast<double>(g_val) * inv_denom;

            b_sum += D[j] * adam_j * adam_j;
            r_sum += D[j] * raw_j * raw_j;
            c_sum += D[j] * adam_j * raw_j;
        }

        if (!is_k) {
            vals[0] = a2;
        } else {
            vals[1] = a2;
        }
        vals[2] = b_sum;
        vals[3] = r_sum;
        vals[4] = c_sum;
    }

    block_reduce_add<5>(vals, scratch);
}

template <typename T>
__global__ void power_pair_pass2_kernel(
    T* __restrict__ q,
    T* __restrict__ k,
    const T* __restrict__ gq,
    const T* __restrict__ gk,
    const T* __restrict__ mq,
    const T* __restrict__ mk,
    const T* __restrict__ vq,
    const T* __restrict__ vk,
    StepRef ref_q,
    StepRef ref_k,
    const double* __restrict__ scratch,
    int64_t N,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double dn
) {
    const double t_q = scratch[6];
    const double t_k = scratch[7];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_step(ref_q, t_q);
        store_step(ref_k, t_k);
    }

    const int64_t total_elems = 2 * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }

    const double sum_a2_q = scratch[0];
    const double sum_a2_k = scratch[1];
    const double budget = scratch[2];
    const double raw_e = scratch[3];
    const double cross = scratch[4];

    const double tau = (sum_a2_q / dn) * (sum_a2_k / dn);
    bool use_mixed = false;
    double alpha = 0.0;
    double inv_norm = 1.0;
    if (budget > 0.0 && raw_e > 0.0) {
        const double sqrt_b = sqrt(budget);
        const double sqrt_r = sqrt(raw_e);
        const double denom_corr = sqrt_b * sqrt_r;
        double cos_theta = 0.0;
        if (denom_corr > 0.0) {
            const double ratio = cross / denom_corr;
            if (isfinite(ratio)) {
                cos_theta = fmax(-1.0, fmin(1.0, ratio));
            }
        }
        // ||mixed||_D^2 / budget = (1 - tau)^2 + 2 * tau * (1 + cos_theta) >= 0.
        const double norm2_ratio =
            (1.0 - tau) * (1.0 - tau) + 2.0 * tau * (1.0 + cos_theta);
        if (norm2_ratio > 0.0) {
            use_mixed = true;
            alpha = tau * (sqrt_b / sqrt_r);
            inv_norm = rsqrt(norm2_ratio);
        }
    }

    const bool is_k = (idx >= N);
    const int64_t elem = is_k ? (idx - N) : idx;
    T* p_ptr = is_k ? k : q;
    const T* g_ptr = is_k ? gk : gq;
    const T* m_ptr = is_k ? mk : mq;
    const T* v_ptr = is_k ? vk : vq;

    const double t = is_k ? t_k : t_q;
    const double bc1 = bias_correction_fp64(beta1, t);
    const double bc2 = bias_correction_fp64(beta2, t);
    const double sqrt_bc2 = sqrt(bc2);

    const double denom =
        sqrt(fmax(0.0, static_cast<double>(v_ptr[elem]))) / sqrt_bc2 + eps;
    const double inv_denom = 1.0 / denom;
    const double adam_j = -lr * (static_cast<double>(m_ptr[elem]) / bc1) * inv_denom;

    double step_j = adam_j;
    if (use_mixed) {
        const double raw_j = -lr * static_cast<double>(g_ptr[elem]) * inv_denom;
        step_j = (adam_j + alpha * raw_j) * inv_norm;
    }

    p_ptr[elem] = static_cast<T>(static_cast<double>(p_ptr[elem]) + step_j);
}

// ---------------------------------------------------------------------------
// 2. Fused Current Pair Step (SplitFourierAdam, direction="current")
//    2 coalesced launches, zero temporary [A, 5] buffers.
//    scratch[0..1] = [g2, m2]
//    scratch[6..7] = [t_q, t_k]
// ---------------------------------------------------------------------------

template <typename T>
__global__ void current_pair_pass1_kernel(
    const T* __restrict__ gq,
    const T* __restrict__ gk,
    T* __restrict__ mq,
    T* __restrict__ mk,
    T* __restrict__ vq,
    T* __restrict__ vk,
    StepRef ref_q,
    StepRef ref_k,
    double* __restrict__ scratch,
    int64_t N,
    double beta1,
    double beta2,
    double eps
) {
    const double t_q = load_step_next(ref_q);
    const double t_k = load_step_next(ref_k);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scratch[6] = t_q;
        scratch[7] = t_k;
    }

    double vals[2] = {0.0, 0.0};
    const int64_t total_elems = 2 * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const bool is_k = (idx >= N);
        const int64_t elem = is_k ? (idx - N) : idx;
        const T* g_ptr = is_k ? gk : gq;
        T* m_ptr = is_k ? mk : mq;
        T* v_ptr = is_k ? vk : vq;

        const double t = is_k ? t_k : t_q;
        const double bc1 = bias_correction_fp64(beta1, t);
        const double bc2 = bias_correction_fp64(beta2, t);
        const double sqrt_bc2 = sqrt(bc2);

        const T g_val = g_ptr[elem];
        const T m_new = adam_update_m(m_ptr[elem], g_val, beta1);
        const T v_new = adam_update_v(v_ptr[elem], g_val, beta2);
        m_ptr[elem] = m_new;
        v_ptr[elem] = v_new;

        const double denom =
            sqrt(fmax(0.0, static_cast<double>(v_new))) / sqrt_bc2 + eps;
        const double inv = 1.0 / denom;
        const double g_d = static_cast<double>(g_val);
        const double m_hat = static_cast<double>(m_new) / bc1;

        vals[0] = g_d * inv * g_d;
        vals[1] = m_hat * inv * m_hat;
    }

    block_reduce_add<2>(vals, scratch);
}

template <typename T>
__global__ void current_pair_pass2_kernel(
    T* __restrict__ q,
    T* __restrict__ k,
    const T* __restrict__ gq,
    const T* __restrict__ gk,
    const T* __restrict__ vq,
    const T* __restrict__ vk,
    StepRef ref_q,
    StepRef ref_k,
    const double* __restrict__ scratch,
    int64_t N,
    double lr,
    double beta2,
    double eps
) {
    const double t_q = scratch[6];
    const double t_k = scratch[7];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_step(ref_q, t_q);
        store_step(ref_k, t_k);
    }

    const int64_t total_elems = 2 * N;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) {
        return;
    }

    const double g2 = scratch[0];
    const double m2 = scratch[1];
    const double scale = (g2 > 0.0 && m2 > 0.0) ? (lr * sqrt(m2) / sqrt(g2)) : 0.0;
    if (scale == 0.0) {
        return;
    }

    const bool is_k = (idx >= N);
    const int64_t elem = is_k ? (idx - N) : idx;
    T* p_ptr = is_k ? k : q;
    const T* g_ptr = is_k ? gk : gq;
    const T* v_ptr = is_k ? vk : vq;

    const double t = is_k ? t_k : t_q;
    const double bc2 = bias_correction_fp64(beta2, t);
    const double sqrt_bc2 = sqrt(bc2);

    const double denom =
        sqrt(fmax(0.0, static_cast<double>(v_ptr[elem]))) / sqrt_bc2 + eps;
    const double step_i = -scale * (static_cast<double>(g_ptr[elem]) / denom);
    p_ptr[elem] = static_cast<T>(static_cast<double>(p_ptr[elem]) + step_i);
}

// ---------------------------------------------------------------------------
// 3. Fused Single-Layer Lambda-Regularized Adam Step (mode="lambda_reg")
//    Single-pass fused kernel supporting rectangular (n_out, n_in).
// ---------------------------------------------------------------------------

template <typename T>
__global__ void lambda_reg_kernel(
    T* __restrict__ p,
    const T* __restrict__ g,
    T* __restrict__ m,
    T* __restrict__ v,
    StepRef ref,
    bool step_prebumped,
    int64_t A,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double lam,
    double coef_out,
    double coef_in
) {
    __shared__ double s_t;
    if (threadIdx.x == 0) {
        if (ref.kind == 0) {
            s_t = ref.val;
        } else if (step_prebumped) {
            s_t = load_step_current(ref);
        } else {
            // Guaranteed gridDim.x == 1 here, so no cross-block race on `ref`.
            s_t = load_step_next(ref);
            store_step(ref, s_t);
        }
    }
    __syncthreads();

    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= A) {
        return;
    }

    const double t = s_t;
    const double bc1 = bias_correction_fp64(beta1, t);
    const double bc2 = bias_correction_fp64(beta2, t);
    const double sqrt_bc2 = sqrt(bc2);

    const int64_t base = a * 5;
    double p_old[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        p_old[j] = static_cast<double>(p[base + j]);
    }

    const double a2 = p_old[0] * p_old[0];
    double D[5];
    D[0] = 1.0;
    D[1] = a2 * (1.0 + coef_out * sin(2.0 * p_old[2]));
    D[2] = a2;
    D[3] = a2 * (1.0 + coef_in * sin(2.0 * p_old[4]));
    D[4] = a2;

    const double lr_lam = lr * lam;
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const T g_val = g[base + j];
        const T m_new = adam_update_m(m[base + j], g_val, beta1);
        const T v_new = adam_update_v(v[base + j], g_val, beta2);
        m[base + j] = m_new;
        v[base + j] = v_new;

        const double m_hat = static_cast<double>(m_new) / bc1;
        const double V = sqrt(fmax(0.0, static_cast<double>(v_new))) / sqrt_bc2 + eps;
        const double delta = -lr * m_hat / (V + lr_lam * D[j]);
        p[base + j] = static_cast<T>(p_old[j] + delta);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Single-Layer Trust-Region Adam Step (tr_wscale / tr_gain / tr_gain_sq)
//    2 launches, zero temporary [A, 5] buffers, supports rectangular (n_out, n_in).
//    scratch[0..2] = [norm_d0_sq, norm_dt_sq, sum_a2]
//    scratch[6]    = t
// ---------------------------------------------------------------------------

template <typename T>
__global__ void trust_region_pass1_kernel(
    const T* __restrict__ p,
    const T* __restrict__ g,
    T* __restrict__ m,
    T* __restrict__ v,
    StepRef ref,
    double* __restrict__ scratch,
    int64_t A,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double rho2,
    double coef_out,
    double coef_in
) {
    const double t = load_step_next(ref);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scratch[6] = t;
    }

    double vals[3] = {0.0, 0.0, 0.0};
    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a < A) {
        const double bc1 = bias_correction_fp64(beta1, t);
        const double bc2 = bias_correction_fp64(beta2, t);
        const double sqrt_bc2 = sqrt(bc2);

        const int64_t base = a * 5;
        const double p0 = static_cast<double>(p[base + 0]);
        const double p2 = static_cast<double>(p[base + 2]);
        const double p4 = static_cast<double>(p[base + 4]);
        const double a2 = p0 * p0;

        double D[5];
        D[0] = 1.0;
        D[1] = a2 * (1.0 + coef_out * sin(2.0 * p2));
        D[2] = a2;
        D[3] = a2 * (1.0 + coef_in * sin(2.0 * p4));
        D[4] = a2;

        const double D0[5] = {1.0, rho2, rho2, rho2, rho2};

        double d0_sum = 0.0;
        double dt_sum = 0.0;
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const T g_val = g[base + j];
            const T m_new = adam_update_m(m[base + j], g_val, beta1);
            const T v_new = adam_update_v(v[base + j], g_val, beta2);
            m[base + j] = m_new;
            v[base + j] = v_new;

            const double denom =
                sqrt(fmax(0.0, static_cast<double>(v_new))) / sqrt_bc2 + eps;
            const double p_adam = -lr * (static_cast<double>(m_new) / bc1) / denom;
            const double p2_j = p_adam * p_adam;
            d0_sum += D0[j] * p2_j;
            dt_sum += D[j] * p2_j;
        }

        vals[0] = d0_sum;
        vals[1] = dt_sum;
        vals[2] = a2;
    }

    block_reduce_add<3>(vals, scratch);
}

template <typename T>
__global__ void trust_region_pass2_kernel(
    T* __restrict__ p,
    const T* __restrict__ m,
    const T* __restrict__ v,
    StepRef ref,
    const double* __restrict__ scratch,
    int64_t N,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double g_dim,
    int mode_id
) {
    const double t = scratch[6];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_step(ref, t);
    }

    const int64_t elem = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (elem >= N) {
        return;
    }

    const double norm_d0_sq = scratch[0];
    const double norm_dt_sq = scratch[1];
    const double sum_a2 = scratch[2];

    const double s_w =
        (norm_dt_sq > 0.0) ? fmin(1.0, sqrt(norm_d0_sq / norm_dt_sq)) : 1.0;
    double s = s_w;
    if (mode_id == 1) {
        const double e_sym = sum_a2 / g_dim;
        s = s_w / sqrt(fmax(1.0, e_sym));
    } else if (mode_id == 2) {
        const double e_sym = sum_a2 / g_dim;
        s = s_w / fmax(1.0, e_sym);
    }

    const double bc1 = bias_correction_fp64(beta1, t);
    const double bc2 = bias_correction_fp64(beta2, t);
    const double sqrt_bc2 = sqrt(bc2);

    const double denom =
        sqrt(fmax(0.0, static_cast<double>(v[elem]))) / sqrt_bc2 + eps;
    const double p_adam = -lr * (static_cast<double>(m[elem]) / bc1) / denom;
    p[elem] = static_cast<T>(static_cast<double>(p[elem]) + s * p_adam);
}

// ---------------------------------------------------------------------------
// 5. Single-Pass Fused CSTAdam / CSTAdamW Kernel (PR #186)
//    Fuses moment updates, predictable previous-RMS movement penalty,
//    field_ratios, amplitude_weight_decay, and exact O(1) 5x5 first/second
//    moment transport into ONE kernel launch per table.
//    `ref` is strictly read-only inside this kernel (race-free for any A).
// ---------------------------------------------------------------------------

template <typename T, bool ORTHONORMAL_FRAME>
__launch_bounds__(128)
__global__ void cst_adam_kernel(
    T* __restrict__ p,
    const T* __restrict__ g,
    T* __restrict__ m,
    T* __restrict__ v,
    StepRef ref,
    bool bump_step_in_kernel,
    int64_t A,
    double lr,
    double beta1,
    double beta2,
    double log_beta1,
    double log_beta2,
    double host_bc1,
    double host_inv_sqrt_bc2_rms,
    bool host_use_prev_rms,
    double eps,
    double movement_penalty,
    double amplitude_weight_decay,
    AxisConstants ax_out,
    AxisConstants ax_in,
    double rho,
    bool transport_first,
    bool transport_second,
    FieldRatios ratios
) {
    // Compute grid-uniform FP64 bias corrections once per block (1 thread per 128)
    // using host-precomputed log(beta1), log(beta2) (ZERO device log(double) calls,
    // and ZERO device expm1(double) calls when step is host-resident!).
    // When gridDim.x == 1 (A <= 128), thread 0 also writes back the incremented step
    // directly here (eliminating the 2nd bump_step_kernel launch cleanly with zero race).
    __shared__ double s_bc1;
    __shared__ double s_inv_sqrt_bc2_rms;
    __shared__ float s_inv_bc1_f;
    __shared__ float s_inv_sqrt_bc2_rms_f;
    __shared__ float s_w1_f;
    __shared__ float s_b2_f;
    __shared__ float s_w2_f;
    __shared__ int s_use_prev_rms;
    if (threadIdx.x == 0) {
        double bc1;
        double inv_sqrt_bc2;
        bool use_prev;
        if (ref.kind == 0) {
            bc1 = host_bc1;
            inv_sqrt_bc2 = host_inv_sqrt_bc2_rms;
            use_prev = host_use_prev_rms;
        } else {
            const double t = load_step_next(ref);
            use_prev = (!ORTHONORMAL_FRAME) && (movement_penalty > 0.0) && (t > 1.0);
            bc1 = bias_correction_from_log_fp64(log_beta1, t);
            const double bc2_rms = bias_correction_from_log_fp64(
                log_beta2, use_prev ? (t - 1.0) : t
            );
            inv_sqrt_bc2 = rsqrt(bc2_rms);
            if (bump_step_in_kernel) {
                store_step(ref, t);
            }
        }
        s_bc1 = bc1;
        s_inv_sqrt_bc2_rms = inv_sqrt_bc2;
        s_inv_bc1_f = static_cast<float>(1.0 / bc1);
        s_inv_sqrt_bc2_rms_f = static_cast<float>(inv_sqrt_bc2);
        s_w1_f = static_cast<float>(1.0 - beta1);
        s_b2_f = static_cast<float>(beta2);
        s_w2_f = static_cast<float>(1.0 - beta2);
        s_use_prev_rms = use_prev ? 1 : 0;
    }
    __syncthreads();

    const int64_t block_start = static_cast<int64_t>(blockIdx.x) * CST_THREADS;

    if constexpr (std::is_same_v<T, float> && ORTHONORMAL_FRAME) {
        const float ratios_f[5] = {
            static_cast<float>(ratios.r[0]),
            static_cast<float>(ratios.r[1]),
            static_cast<float>(ratios.r[2]),
            static_cast<float>(ratios.r[3]),
            static_cast<float>(ratios.r[4]),
        };
        if (block_start + CST_THREADS <= A) {
            cst_frame_adam_tile_fp32(
                p,
                g,
                m,
                v,
                block_start * 5,
                static_cast<int>(threadIdx.x),
                static_cast<float>(lr),
                s_w1_f,
                s_b2_f,
                s_w2_f,
                static_cast<float>(eps),
                static_cast<float>(movement_penalty),
                static_cast<float>(amplitude_weight_decay),
                s_inv_bc1_f,
                s_inv_sqrt_bc2_rms_f,
                to_axis_f32(ax_out),
                to_axis_f32(ax_in),
                transport_first,
                ratios_f
            );
            return;
        }
        const int64_t a = block_start + threadIdx.x;
        if (a >= A) {
            return;
        }
        cst_frame_adam_atom_fp32(
            p,
            g,
            m,
            v,
            a * 5,
            static_cast<float>(lr),
            s_w1_f,
            s_b2_f,
            s_w2_f,
            static_cast<float>(eps),
            static_cast<float>(movement_penalty),
            static_cast<float>(amplitude_weight_decay),
            s_inv_bc1_f,
            s_inv_sqrt_bc2_rms_f,
            to_axis_f32(ax_out),
            to_axis_f32(ax_in),
            transport_first,
            ratios_f
        );
        return;
    }

    const int64_t a = block_start + threadIdx.x;
    if (a >= A) {
        return;
    }

    const int64_t base = a * 5;

    if constexpr (std::is_same_v<T, float>) {
        const bool use_prev_rms = (s_use_prev_rms != 0);
        const float ratios_f[5] = {
            static_cast<float>(ratios.r[0]),
            static_cast<float>(ratios.r[1]),
            static_cast<float>(ratios.r[2]),
            static_cast<float>(ratios.r[3]),
            static_cast<float>(ratios.r[4]),
        };
        cst_adam_atom_fp32(
            p,
            g,
            m,
            v,
            base,
            static_cast<float>(lr),
            s_w1_f,
            s_b2_f,
            s_w2_f,
            static_cast<float>(eps),
            static_cast<float>(movement_penalty),
            static_cast<float>(amplitude_weight_decay),
            s_inv_bc1_f,
            s_inv_sqrt_bc2_rms_f,
            use_prev_rms,
            to_axis_f32(ax_out),
            to_axis_f32(ax_in),
            static_cast<float>(rho),
            transport_first,
            transport_second,
            ratios_f
        );
    } else if constexpr (ORTHONORMAL_FRAME) {
        double old_d[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            old_d[j] = static_cast<double>(p[base + j]);
        }
        const double a_old = old_d[0];
        const double q_o = 1.0 + ax_out.coef * sin(2.0 * old_d[2]);
        const double q_i = 1.0 + ax_in.coef * sin(2.0 * old_d[4]);
        const double inv_sq_o = rsqrt(q_o);
        const double inv_sq_i = rsqrt(q_i);
        const bool active_a = (fabs(a_old) > 1e-12);
        const double inv_a = active_a ? (1.0 / a_old) : 0.0;
        double gt[5];
        gt[0] = static_cast<double>(g[base + 0]);
        gt[1] = active_a ? (static_cast<double>(g[base + 1]) * (inv_a * inv_sq_o)) : 0.0;
        gt[2] = active_a ? (static_cast<double>(g[base + 2]) * inv_a) : 0.0;
        gt[3] = active_a ? (static_cast<double>(g[base + 3]) * (inv_a * inv_sq_i)) : 0.0;
        gt[4] = active_a ? (static_cast<double>(g[base + 4]) * inv_a) : 0.0;

        T m_new[5];
        T v_new[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const T gj = static_cast<T>(gt[j]);
            m_new[j] = adam_update_m(m[base + j], gj, beta1);
            v_new[j] = adam_update_v(v[base + j], gj, beta2);
            v[base + j] = v_new[j];
        }
        if (lr == 0.0) {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                m[base + j] = m_new[j];
            }
            return;
        }
        const double bc1 = s_bc1;
        const double inv_sqrt_bc2 = s_inv_sqrt_bc2_rms;
        const double lr_pen = lr * movement_penalty;
        double d_tilde[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const double rms_j = sqrt(fmax(0.0, static_cast<double>(v_new[j]))) * inv_sqrt_bc2;
            const double denom = rms_j + eps + lr_pen;
            const double m_hat_j = static_cast<double>(m_new[j]) / bc1;
            d_tilde[j] = (-lr * m_hat_j / denom) * ratios.r[j];
        }
        const double new_a = a_old + d_tilde[0] - (lr * amplitude_weight_decay) * a_old;
        const double scale = fmax(
            fabs(new_a),
            fmax(
                fmax(fabs(d_tilde[1]), fabs(d_tilde[2])),
                fmax(fabs(d_tilde[3]), fabs(d_tilde[4]))
            )
        );
        double w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0;
        if (scale > 0.0) {
            const double inv_s = 1.0 / scale;
            const double an = new_a * inv_s;
            const double v1 = d_tilde[1] * inv_s;
            const double v2 = d_tilde[2] * inv_s;
            const double v3 = d_tilde[3] * inv_s;
            const double v4 = d_tilde[4] * inv_s;
            const double pull = an / (an * an + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4);
            w1 = pull * v1;
            w2 = pull * v2;
            w3 = pull * v3;
            w4 = pull * v4;
        }
        double new_p_d[5];
        new_p_d[0] = new_a;
        new_p_d[1] = old_d[1] + w1 * inv_sq_o;
        new_p_d[2] = old_d[2] + w2;
        new_p_d[3] = old_d[3] + w3 * inv_sq_i;
        new_p_d[4] = old_d[4] + w4;
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const T np_t = static_cast<T>(new_p_d[j]);
            p[base + j] = np_t;
            new_p_d[j] = static_cast<double>(np_t);
        }
        if (transport_first) {
            double Q[5][5];
            build_frame_transfer_fp64(new_p_d, old_d, ax_out, ax_in, Q);
            double m_d[5];
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                m_d[j] = static_cast<double>(m_new[j]);
            }
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                double acc = 0.0;
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    acc += Q[i][j] * m_d[j];
                }
                m[base + i] = static_cast<T>(acc);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                m[base + j] = m_new[j];
            }
        }
    } else {
        T m_new[5];
        T v_new[5];
        double old_d[5];
        double v_old_d[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const T g_val = g[base + j];
            const T m_old = m[base + j];
            const T v_old = v[base + j];
            old_d[j] = static_cast<double>(p[base + j]);
            v_old_d[j] = static_cast<double>(v_old);
            m_new[j] = adam_update_m(m_old, g_val, beta1);
            v_new[j] = adam_update_v(v_old, g_val, beta2);
        }

        if (lr == 0.0) {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                m[base + j] = m_new[j];
                v[base + j] = v_new[j];
            }
            return;
        }

        const double bc1 = s_bc1;
        const double inv_sqrt_bc2_rms = s_inv_sqrt_bc2_rms;
        const bool use_prev_rms = (s_use_prev_rms != 0);

        double D[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (movement_penalty > 0.0) {
            const double a2 = old_d[0] * old_d[0];
            D[0] = 1.0;
            D[1] = a2 * (1.0 + ax_out.coef * sin(2.0 * old_d[2]));
            D[2] = a2;
            D[3] = a2 * (1.0 + ax_in.coef * sin(2.0 * old_d[4]));
            D[4] = a2;
        }

        const double lr_pen = lr * movement_penalty;
        double new_p_d[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const double v_src =
                use_prev_rms ? v_old_d[j] : static_cast<double>(v_new[j]);
            const double rms_j = sqrt(fmax(0.0, v_src)) * inv_sqrt_bc2_rms;
            const double h_j = rms_j + eps + lr_pen * D[j];
            const double m_hat_j = static_cast<double>(m_new[j]) / bc1;
            const double delta_j = (-lr * m_hat_j / h_j) * ratios.r[j];
            double np = old_d[j] + delta_j;
            if (j == 0 && amplitude_weight_decay != 0.0) {
                np -= lr * amplitude_weight_decay * old_d[0];
            }
            const T np_t = static_cast<T>(np);
            p[base + j] = np_t;
            new_p_d[j] = static_cast<double>(np_t);
        }

        if (transport_first || transport_second) {
            double Tmat[5][5];
            build_transfer_fp64(new_p_d, old_d, ax_out, ax_in, rho, Tmat);

            if (transport_first) {
                double m_d[5];
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    m_d[j] = static_cast<double>(m_new[j]);
                }
                #pragma unroll
                for (int i = 0; i < 5; ++i) {
                    double acc = 0.0;
                    #pragma unroll
                    for (int j = 0; j < 5; ++j) {
                        acc += Tmat[i][j] * m_d[j];
                    }
                    m[base + i] = static_cast<T>(acc);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    m[base + j] = m_new[j];
                }
            }

            if (transport_second) {
                double v_d[5];
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    v_d[j] = static_cast<double>(v_new[j]);
                }
                #pragma unroll
                for (int i = 0; i < 5; ++i) {
                    double acc = 0.0;
                    #pragma unroll
                    for (int j = 0; j < 5; ++j) {
                        const double tij = Tmat[i][j];
                        acc += (tij * tij) * v_d[j];
                    }
                    v[base + i] = static_cast<T>(acc);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    v[base + j] = v_new[j];
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                m[base + j] = m_new[j];
                v[base + j] = v_new[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Single-Pass Fused CSTRMSprop Kernel (PR #186)
//    Fuses square_avg update, movement penalty, field_ratios, and exact O(1)
//    diagonal second-moment transport into ONE kernel launch per table.
// ---------------------------------------------------------------------------

template <typename T>
__launch_bounds__(128)
__global__ void cst_rmsprop_kernel(
    T* __restrict__ p,
    const T* __restrict__ g,
    T* __restrict__ v,
    StepRef ref,
    int64_t A,
    double lr,
    double alpha,
    float alpha_f,
    float w_alpha_f,
    double eps,
    double movement_penalty,
    AxisConstants ax_out,
    AxisConstants ax_in,
    double rho,
    bool transport_second,
    FieldRatios ratios
) {
    // RMSprop has no bias correction, so no other block reads `ref`:
    // block 0 thread 0 can safely bump `ref` in-place for any A (1 launch total!).
    if (ref.kind != 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        store_step(ref, load_step_next(ref));
    }

    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= A) {
        return;
    }

    const int64_t base = a * 5;

    if constexpr (std::is_same_v<T, float>) {
        const float ratios_f[5] = {
            static_cast<float>(ratios.r[0]),
            static_cast<float>(ratios.r[1]),
            static_cast<float>(ratios.r[2]),
            static_cast<float>(ratios.r[3]),
            static_cast<float>(ratios.r[4]),
        };
        cst_rmsprop_atom_fp32(
            p,
            g,
            v,
            base,
            static_cast<float>(lr),
            alpha_f,
            w_alpha_f,
            static_cast<float>(eps),
            static_cast<float>(movement_penalty),
            to_axis_f32(ax_out),
            to_axis_f32(ax_in),
            static_cast<float>(rho),
            transport_second,
            ratios_f
        );
    } else {
        T v_new[5];
        double old_d[5];
        double g_d[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const T g_val = g[base + j];
            const T v_old = v[base + j];
            old_d[j] = static_cast<double>(p[base + j]);
            g_d[j] = static_cast<double>(g_val);
            v_new[j] = adam_update_v(v_old, g_val, alpha);
        }

        if (lr == 0.0) {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                v[base + j] = v_new[j];
            }
            return;
        }

        double D[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (movement_penalty > 0.0) {
            const double a2 = old_d[0] * old_d[0];
            D[0] = 1.0;
            D[1] = a2 * (1.0 + ax_out.coef * sin(2.0 * old_d[2]));
            D[2] = a2;
            D[3] = a2 * (1.0 + ax_in.coef * sin(2.0 * old_d[4]));
            D[4] = a2;
        }

        const double lr_pen = lr * movement_penalty;
        double new_p_d[5];
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            const double rms_j = sqrt(fmax(0.0, static_cast<double>(v_new[j])));
            const double h_j = rms_j + eps + lr_pen * D[j];
            const double delta_j = (-lr * g_d[j] / h_j) * ratios.r[j];
            const T np_t = static_cast<T>(old_d[j] + delta_j);
            p[base + j] = np_t;
            new_p_d[j] = static_cast<double>(np_t);
        }

        if (transport_second) {
            double Tmat[5][5];
            build_transfer_fp64(new_p_d, old_d, ax_out, ax_in, rho, Tmat);

            double v_d[5];
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                v_d[j] = static_cast<double>(v_new[j]);
            }
            #pragma unroll
            for (int i = 0; i < 5; ++i) {
                double acc = 0.0;
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    const double tij = Tmat[i][j];
                    acc += (tij * tij) * v_d[j];
                }
                v[base + i] = static_cast<T>(acc);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                v[base + j] = v_new[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 7. True Single-Launch Multi-Tensor FP32 Kernels
//    - Uniform-hyperparam kernels: up to 64 tables per launch (<= 3.5KB args,
//      strictly < 4KB cmem[0] including CUDA runtime header!).
//    - Heterogeneous fallback kernels: up to 24 tables per launch (<= 3.3KB args,
//      strictly < 4KB cmem[0]!).
//    Both cache AxisConstantsF32 + bias corrections ONCE per local table in SMEM
//    and use host-precomputed log(beta) (zero device log(double), zero per-thread
//    rsqrtf/fdiv for axis constants, zero cudaMalloc, 100% CUDA Graph capturable).
// ---------------------------------------------------------------------------

struct MultiTableAdamUniformArgs {
    float* p[kMaxUniformTables];
    const float* g[kMaxUniformTables];
    float* m[kMaxUniformTables];
    float* v[kMaxUniformTables];
    void* step_ptr[kMaxUniformTables];
    double log_beta1;
    double log_beta2;
    int32_t cum_atoms[kMaxUniformTables + 1];
    float rho[kMaxUniformTables];
    float shared_inv_bc1;
    float shared_inv_sqrt_bc2_rms;
    float lr;
    float w1;
    float b2;
    float w2;
    float eps;
    float movement_penalty;
    float amplitude_weight_decay;
    float ratios[5];
    int32_t num_tables;
    uint16_t n_out[kMaxUniformTables];
    uint16_t n_in[kMaxUniformTables];
    uint8_t step_kind[kMaxUniformTables];
    uint8_t shared_use_prev_rms;
    uint8_t transport_first;
    uint8_t transport_second;
    uint8_t bump_steps_in_kernel;
    uint8_t orthonormal_frame;
};
static_assert(
    sizeof(MultiTableAdamUniformArgs) <= kMaxKernelArgBytes,
    "MultiTableAdamUniformArgs must stay comfortably below CUDA kernel arg limit"
);

struct MultiTableRMSpropUniformArgs {
    float* p[kMaxUniformTables];
    const float* g[kMaxUniformTables];
    float* v[kMaxUniformTables];
    void* step_ptr[kMaxUniformTables];
    int32_t cum_atoms[kMaxUniformTables + 1];
    float rho[kMaxUniformTables];
    float lr;
    float alpha_f;
    float w_alpha_f;
    float eps;
    float movement_penalty;
    float ratios[5];
    int32_t num_tables;
    uint16_t n_out[kMaxUniformTables];
    uint16_t n_in[kMaxUniformTables];
    uint8_t step_kind[kMaxUniformTables];
    uint8_t transport_second;
};
static_assert(
    sizeof(MultiTableRMSpropUniformArgs) <= kMaxKernelArgBytes,
    "MultiTableRMSpropUniformArgs must stay comfortably below CUDA kernel arg limit"
);

struct MultiTableAdamArgs {
    float* p[kMaxHeteroTables];
    const float* g[kMaxHeteroTables];
    float* m[kMaxHeteroTables];
    float* v[kMaxHeteroTables];
    void* step_ptr[kMaxHeteroTables];
    double step_val[kMaxHeteroTables];
    double log_beta1[kMaxHeteroTables];
    double log_beta2[kMaxHeteroTables];
    int64_t cum_atoms[kMaxHeteroTables + 1];
    float lr[kMaxHeteroTables];
    float w1[kMaxHeteroTables];
    float b2[kMaxHeteroTables];
    float w2[kMaxHeteroTables];
    float eps[kMaxHeteroTables];
    float movement_penalty[kMaxHeteroTables];
    float amplitude_weight_decay[kMaxHeteroTables];
    float rho[kMaxHeteroTables];
    int32_t n_out[kMaxHeteroTables];
    int32_t n_in[kMaxHeteroTables];
    float ratios[kMaxHeteroTables][5];
    int32_t num_tables;
    uint8_t step_kind[kMaxHeteroTables];
    uint8_t transport_first;
    uint8_t transport_second;
    uint8_t bump_steps_in_kernel;
    uint8_t orthonormal_frame;
};
static_assert(
    sizeof(MultiTableAdamArgs) <= kMaxKernelArgBytes,
    "MultiTableAdamArgs must stay comfortably below CUDA kernel arg limit"
);

struct MultiTableRMSpropArgs {
    float* p[kMaxHeteroTables];
    const float* g[kMaxHeteroTables];
    float* v[kMaxHeteroTables];
    void* step_ptr[kMaxHeteroTables];
    int64_t cum_atoms[kMaxHeteroTables + 1];
    float lr[kMaxHeteroTables];
    float alpha_f[kMaxHeteroTables];
    float w_alpha_f[kMaxHeteroTables];
    float eps[kMaxHeteroTables];
    float movement_penalty[kMaxHeteroTables];
    float rho[kMaxHeteroTables];
    int32_t n_out[kMaxHeteroTables];
    int32_t n_in[kMaxHeteroTables];
    float ratios[kMaxHeteroTables][5];
    int32_t num_tables;
    uint8_t step_kind[kMaxHeteroTables];
    uint8_t transport_second;
};
static_assert(
    sizeof(MultiTableRMSpropArgs) <= kMaxKernelArgBytes,
    "MultiTableRMSpropArgs must stay comfortably below CUDA kernel arg limit"
);

struct MultiStepBumpArgs {
    void* ptr[kMaxUniformTables];
    uint8_t kind[kMaxUniformTables];
    int32_t count;
};
static_assert(
    sizeof(MultiStepBumpArgs) <= kMaxKernelArgBytes,
    "MultiStepBumpArgs must stay comfortably below CUDA kernel arg limit"
);

__global__ void bump_steps_multi_kernel(MultiStepBumpArgs args) {
    const int i = threadIdx.x;
    if (i < args.count) {
        const StepRef ref{args.ptr[i], 0.0, static_cast<int>(args.kind[i])};
        store_step(ref, load_step_next(ref));
    }
}

template <typename IndexT>
__device__ __forceinline__ int find_table_idx(
    const IndexT* cum_atoms,
    int num_tables,
    IndexT global_a
) {
    int lo = 0;
    int hi = num_tables;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cum_atoms[mid] <= global_a) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <bool ORTHONORMAL_FRAME>
__launch_bounds__(128)
__global__ void cst_adam_multitensor_uniform_kernel(MultiTableAdamUniformArgs args) {
    const int32_t total_atoms = args.cum_atoms[args.num_tables];
    const int32_t block_start =
        static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x);
    if (block_start >= total_atoms) {
        return;
    }
    const int32_t block_end =
        (block_start + static_cast<int32_t>(blockDim.x) - 1 < total_atoms)
            ? (block_start + static_cast<int32_t>(blockDim.x) - 1)
            : (total_atoms - 1);

    const int t_first = find_table_idx(args.cum_atoms, args.num_tables, block_start);
    const int t_last = find_table_idx(args.cum_atoms, args.num_tables, block_end);
    const int n_local_tables = t_last - t_first + 1;

    // Only 1..n_local_tables threads (always <= CST_THREADS since each table has A >= 1)
    // compute bias corrections (zero device log!) and AxisConstantsF32 into SMEM.
    __shared__ float s_inv_bc1[CST_THREADS];
    __shared__ float s_inv_sqrt_bc2_rms[CST_THREADS];
    [[maybe_unused]] __shared__ uint8_t s_use_prev_rms[ORTHONORMAL_FRAME ? 1 : CST_THREADS];
    __shared__ AxisConstantsF32 s_ax_out[CST_THREADS];
    __shared__ AxisConstantsF32 s_ax_in[CST_THREADS];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < n_local_tables) {
        const int ti = t_first + tid;
        if (args.step_kind[ti] == 0) {
            s_inv_bc1[tid] = args.shared_inv_bc1;
            s_inv_sqrt_bc2_rms[tid] = args.shared_inv_sqrt_bc2_rms;
            if constexpr (!ORTHONORMAL_FRAME) {
                s_use_prev_rms[tid] = args.shared_use_prev_rms;
            }
        } else {
            const StepRef sref{
                args.step_ptr[ti],
                0.0,
                static_cast<int>(args.step_kind[ti]),
            };
            const double t = load_step_next(sref);
            const bool use_prev =
                (!ORTHONORMAL_FRAME) && (args.movement_penalty > 0.0f) && (t > 1.0);
            const double bc1 = bias_correction_from_log_fp64(args.log_beta1, t);
            const double bc2_rms = bias_correction_from_log_fp64(
                args.log_beta2, use_prev ? (t - 1.0) : t
            );
            s_inv_bc1[tid] = static_cast<float>(1.0 / bc1);
            s_inv_sqrt_bc2_rms[tid] = static_cast<float>(rsqrt(bc2_rms));
            if constexpr (!ORTHONORMAL_FRAME) {
                s_use_prev_rms[tid] = use_prev ? 1 : 0;
            }
            if (args.bump_steps_in_kernel) {
                store_step(sref, t);
            }
        }

        const int32_t no = static_cast<int32_t>(args.n_out[ti]);
        const int32_t ni = static_cast<int32_t>(args.n_in[ti]);
        const AxisConstantsF32 ax_o = make_axis_constants_f32(no);
        s_ax_out[tid] = ax_o;
        s_ax_in[tid] = (ni == no) ? ax_o : make_axis_constants_f32(ni);
    }
    __syncthreads();

    if constexpr (ORTHONORMAL_FRAME) {
        const bool is_full_single_tile =
            (t_first == t_last) &&
            (static_cast<int64_t>(block_start) + CST_THREADS <= args.cum_atoms[t_first + 1]);
        if (is_full_single_tile) {
            const int64_t tile_base =
                static_cast<int64_t>(block_start - args.cum_atoms[t_first]) * 5;
            cst_frame_adam_tile_fp32(
                args.p[t_first],
                args.g[t_first],
                args.m[t_first],
                args.v[t_first],
                tile_base,
                tid,
                args.lr,
                args.w1,
                args.b2,
                args.w2,
                args.eps,
                args.movement_penalty,
                args.amplitude_weight_decay,
                s_inv_bc1[0],
                s_inv_sqrt_bc2_rms[0],
                s_ax_out[0],
                s_ax_in[0],
                args.transport_first != 0,
                args.ratios
            );
            return;
        }
    }

    const int32_t global_a = block_start + static_cast<int32_t>(threadIdx.x);
    if (global_a >= total_atoms) {
        return;
    }

    const int ti = (t_first == t_last)
        ? t_first
        : find_table_idx(args.cum_atoms, args.num_tables, global_a);
    const int local_ti = ti - t_first;
    const int64_t base = static_cast<int64_t>(global_a - args.cum_atoms[ti]) * 5;

    if constexpr (ORTHONORMAL_FRAME) {
        cst_frame_adam_atom_fp32(
            args.p[ti],
            args.g[ti],
            args.m[ti],
            args.v[ti],
            base,
            args.lr,
            args.w1,
            args.b2,
            args.w2,
            args.eps,
            args.movement_penalty,
            args.amplitude_weight_decay,
            s_inv_bc1[local_ti],
            s_inv_sqrt_bc2_rms[local_ti],
            s_ax_out[local_ti],
            s_ax_in[local_ti],
            args.transport_first != 0,
            args.ratios
        );
    } else {
        cst_adam_atom_fp32(
            args.p[ti],
            args.g[ti],
            args.m[ti],
            args.v[ti],
            base,
            args.lr,
            args.w1,
            args.b2,
            args.w2,
            args.eps,
            args.movement_penalty,
            args.amplitude_weight_decay,
            s_inv_bc1[local_ti],
            s_inv_sqrt_bc2_rms[local_ti],
            s_use_prev_rms[local_ti] != 0,
            s_ax_out[local_ti],
            s_ax_in[local_ti],
            args.rho[ti],
            args.transport_first != 0,
            args.transport_second != 0,
            args.ratios
        );
    }
}

__launch_bounds__(128)
__global__ void cst_rmsprop_multitensor_uniform_kernel(MultiTableRMSpropUniformArgs args) {
    const int32_t total_atoms = args.cum_atoms[args.num_tables];
    const int32_t block_start =
        static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x);
    if (block_start >= total_atoms) {
        return;
    }

    // RMSprop has no bias correction, so block 0 bumps all CUDA step counters
    // in parallel in the same single kernel launch (zero 2nd launch!).
    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0) {
        for (int i = tid; i < args.num_tables; i += CST_THREADS) {
            if (args.step_kind[i] != 0) {
                const StepRef sref{args.step_ptr[i], 0.0, static_cast<int>(args.step_kind[i])};
                store_step(sref, load_step_next(sref));
            }
        }
    }

    const int32_t block_end =
        (block_start + static_cast<int32_t>(blockDim.x) - 1 < total_atoms)
            ? (block_start + static_cast<int32_t>(blockDim.x) - 1)
            : (total_atoms - 1);
    const int t_first = find_table_idx(args.cum_atoms, args.num_tables, block_start);
    const int t_last = find_table_idx(args.cum_atoms, args.num_tables, block_end);
    const int n_local_tables = t_last - t_first + 1;

    __shared__ AxisConstantsF32 s_ax_out[CST_THREADS];
    __shared__ AxisConstantsF32 s_ax_in[CST_THREADS];
    if (tid < n_local_tables) {
        const int ti = t_first + tid;
        const int32_t no = static_cast<int32_t>(args.n_out[ti]);
        const int32_t ni = static_cast<int32_t>(args.n_in[ti]);
        const AxisConstantsF32 ax_o = make_axis_constants_f32(no);
        s_ax_out[tid] = ax_o;
        s_ax_in[tid] = (ni == no) ? ax_o : make_axis_constants_f32(ni);
    }
    __syncthreads();

    const int32_t global_a = block_start + static_cast<int32_t>(threadIdx.x);
    if (global_a >= total_atoms) {
        return;
    }

    const int ti = (t_first == t_last)
        ? t_first
        : find_table_idx(args.cum_atoms, args.num_tables, global_a);
    const int local_ti = ti - t_first;
    const int64_t base = static_cast<int64_t>(global_a - args.cum_atoms[ti]) * 5;

    cst_rmsprop_atom_fp32(
        args.p[ti],
        args.g[ti],
        args.v[ti],
        base,
        args.lr,
        args.alpha_f,
        args.w_alpha_f,
        args.eps,
        args.movement_penalty,
        s_ax_out[local_ti],
        s_ax_in[local_ti],
        args.rho[ti],
        args.transport_second != 0,
        args.ratios
    );
}

template <bool ORTHONORMAL_FRAME>
__launch_bounds__(128)
__global__ void cst_adam_multitensor_kernel(MultiTableAdamArgs args) {
    const int64_t total_atoms = args.cum_atoms[args.num_tables];
    const int64_t block_start = static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (block_start >= total_atoms) {
        return;
    }
    const int64_t block_end =
        (block_start + blockDim.x - 1 < total_atoms)
            ? (block_start + blockDim.x - 1)
            : (total_atoms - 1);

    const int t_first = find_table_idx(args.cum_atoms, args.num_tables, block_start);
    const int t_last = find_table_idx(args.cum_atoms, args.num_tables, block_end);
    const int n_local_tables = t_last - t_first + 1;

    __shared__ float s_inv_bc1[CST_THREADS];
    __shared__ float s_inv_sqrt_bc2_rms[CST_THREADS];
    [[maybe_unused]] __shared__ uint8_t s_use_prev_rms[ORTHONORMAL_FRAME ? 1 : CST_THREADS];
    __shared__ AxisConstantsF32 s_ax_out[CST_THREADS];
    __shared__ AxisConstantsF32 s_ax_in[CST_THREADS];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < n_local_tables) {
        const int ti = t_first + tid;
        const StepRef sref{
            args.step_ptr[ti],
            args.step_val[ti],
            static_cast<int>(args.step_kind[ti]),
        };
        const double t = load_step_next(sref);
        const bool use_prev =
            (!ORTHONORMAL_FRAME) && (args.movement_penalty[ti] > 0.0f) && (t > 1.0);
        const double bc1 = bias_correction_from_log_fp64(args.log_beta1[ti], t);
        const double bc2_rms = bias_correction_from_log_fp64(
            args.log_beta2[ti], use_prev ? (t - 1.0) : t
        );
        s_inv_bc1[tid] = static_cast<float>(1.0 / bc1);
        s_inv_sqrt_bc2_rms[tid] = static_cast<float>(rsqrt(bc2_rms));
        if constexpr (!ORTHONORMAL_FRAME) {
            s_use_prev_rms[tid] = use_prev ? 1 : 0;
        }

        const int32_t no = args.n_out[ti];
        const int32_t ni = args.n_in[ti];
        const AxisConstantsF32 ax_o = make_axis_constants_f32(no);
        s_ax_out[tid] = ax_o;
        s_ax_in[tid] = (ni == no) ? ax_o : make_axis_constants_f32(ni);

        if (args.bump_steps_in_kernel && args.step_kind[ti] != 0) {
            store_step(sref, t);
        }
    }
    __syncthreads();

    if constexpr (ORTHONORMAL_FRAME) {
        const bool is_full_single_tile =
            (t_first == t_last) &&
            (static_cast<int64_t>(block_start) + CST_THREADS <= args.cum_atoms[t_first + 1]);
        if (is_full_single_tile) {
            const int64_t tile_base = (block_start - args.cum_atoms[t_first]) * 5;
            cst_frame_adam_tile_fp32(
                args.p[t_first],
                args.g[t_first],
                args.m[t_first],
                args.v[t_first],
                tile_base,
                tid,
                args.lr[t_first],
                args.w1[t_first],
                args.b2[t_first],
                args.w2[t_first],
                args.eps[t_first],
                args.movement_penalty[t_first],
                args.amplitude_weight_decay[t_first],
                s_inv_bc1[0],
                s_inv_sqrt_bc2_rms[0],
                s_ax_out[0],
                s_ax_in[0],
                args.transport_first != 0,
                args.ratios[t_first]
            );
            return;
        }
    }

    const int64_t global_a = block_start + threadIdx.x;
    if (global_a >= total_atoms) {
        return;
    }

    const int ti = (t_first == t_last)
        ? t_first
        : find_table_idx(args.cum_atoms, args.num_tables, global_a);
    const int local_ti = ti - t_first;
    const int64_t base = (global_a - args.cum_atoms[ti]) * 5;

    if constexpr (ORTHONORMAL_FRAME) {
        cst_frame_adam_atom_fp32(
            args.p[ti],
            args.g[ti],
            args.m[ti],
            args.v[ti],
            base,
            args.lr[ti],
            args.w1[ti],
            args.b2[ti],
            args.w2[ti],
            args.eps[ti],
            args.movement_penalty[ti],
            args.amplitude_weight_decay[ti],
            s_inv_bc1[local_ti],
            s_inv_sqrt_bc2_rms[local_ti],
            s_ax_out[local_ti],
            s_ax_in[local_ti],
            args.transport_first != 0,
            args.ratios[ti]
        );
    } else {
        cst_adam_atom_fp32(
            args.p[ti],
            args.g[ti],
            args.m[ti],
            args.v[ti],
            base,
            args.lr[ti],
            args.w1[ti],
            args.b2[ti],
            args.w2[ti],
            args.eps[ti],
            args.movement_penalty[ti],
            args.amplitude_weight_decay[ti],
            s_inv_bc1[local_ti],
            s_inv_sqrt_bc2_rms[local_ti],
            s_use_prev_rms[local_ti] != 0,
            s_ax_out[local_ti],
            s_ax_in[local_ti],
            args.rho[ti],
            args.transport_first != 0,
            args.transport_second != 0,
            args.ratios[ti]
        );
    }
}

__launch_bounds__(128)
__global__ void cst_rmsprop_multitensor_kernel(MultiTableRMSpropArgs args) {
    const int64_t total_atoms = args.cum_atoms[args.num_tables];
    const int64_t block_start = static_cast<int64_t>(blockIdx.x) * blockDim.x;
    if (block_start >= total_atoms) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (blockIdx.x == 0) {
        for (int i = tid; i < args.num_tables; i += CST_THREADS) {
            if (args.step_kind[i] != 0) {
                const StepRef sref{args.step_ptr[i], 0.0, static_cast<int>(args.step_kind[i])};
                store_step(sref, load_step_next(sref));
            }
        }
    }

    const int64_t block_end =
        (block_start + blockDim.x - 1 < total_atoms)
            ? (block_start + blockDim.x - 1)
            : (total_atoms - 1);
    const int t_first = find_table_idx(args.cum_atoms, args.num_tables, block_start);
    const int t_last = find_table_idx(args.cum_atoms, args.num_tables, block_end);
    const int n_local_tables = t_last - t_first + 1;

    __shared__ AxisConstantsF32 s_ax_out[CST_THREADS];
    __shared__ AxisConstantsF32 s_ax_in[CST_THREADS];
    if (tid < n_local_tables) {
        const int ti = t_first + tid;
        const int32_t no = args.n_out[ti];
        const int32_t ni = args.n_in[ti];
        const AxisConstantsF32 ax_o = make_axis_constants_f32(no);
        s_ax_out[tid] = ax_o;
        s_ax_in[tid] = (ni == no) ? ax_o : make_axis_constants_f32(ni);
    }
    __syncthreads();

    const int64_t global_a = block_start + threadIdx.x;
    if (global_a >= total_atoms) {
        return;
    }

    const int ti = (t_first == t_last)
        ? t_first
        : find_table_idx(args.cum_atoms, args.num_tables, global_a);
    const int local_ti = ti - t_first;
    const int64_t base = (global_a - args.cum_atoms[ti]) * 5;

    cst_rmsprop_atom_fp32(
        args.p[ti],
        args.g[ti],
        args.v[ti],
        base,
        args.lr[ti],
        args.alpha_f[ti],
        args.w_alpha_f[ti],
        args.eps[ti],
        args.movement_penalty[ti],
        s_ax_out[local_ti],
        s_ax_in[local_ti],
        args.rho[ti],
        args.transport_second != 0,
        args.ratios[ti]
    );
}

// ---------------------------------------------------------------------------
// Host helpers & validation
// ---------------------------------------------------------------------------

inline void check_atom_table(const Tensor& t, const char* name) {
    TORCH_CHECK(
        t.is_cuda() && t.is_contiguous() && t.dim() == 2 && t.size(1) == 5,
        name,
        " must be a contiguous CUDA [A, 5] tensor"
    );
    TORCH_CHECK(
        t.scalar_type() == torch::kFloat || t.scalar_type() == torch::kDouble,
        name,
        " must be float32 or float64"
    );
}

inline void check_matching_table(const Tensor& t, const Tensor& ref, const char* name) {
    TORCH_CHECK(
        t.is_cuda() && t.is_contiguous() && t.device() == ref.device() &&
            t.scalar_type() == ref.scalar_type() && t.sizes() == ref.sizes(),
        name,
        " must match parameter device, dtype, contiguity, and shape"
    );
}

inline void check_scratch(const Tensor& scratch, const c10::Device& dev) {
    TORCH_CHECK(
        scratch.is_cuda() && scratch.is_contiguous() && scratch.device() == dev &&
            scratch.scalar_type() == torch::kDouble && scratch.numel() >= 8,
        "scratch must be a contiguous CUDA float64 tensor with at least 8 elements"
    );
}

inline void check_adam_scalars(double lr, double beta1, double beta2, double eps) {
    TORCH_CHECK(std::isfinite(lr) && lr >= 0.0, "lr must be finite and nonnegative");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be finite and positive");
    TORCH_CHECK(
        std::isfinite(beta1) && beta1 >= 0.0 && beta1 < 1.0 &&
            std::isfinite(beta2) && beta2 >= 0.0 && beta2 < 1.0,
        "betas must be in [0, 1)"
    );
}

inline void check_fourier_widths(int64_t n_out, int64_t n_in) {
    TORCH_CHECK(
        n_out >= 8 && (n_out % 4) == 0 && n_in >= 8 && (n_in % 4) == 0,
        "n_out and n_in must be >= 8 and divisible by 4"
    );
}

inline FieldRatios parse_field_ratios(const std::array<double, 5>& ratios) {
    FieldRatios out{};
    for (int j = 0; j < 5; ++j) {
        TORCH_CHECK(
            std::isfinite(ratios[j]) && ratios[j] >= 0.0,
            "field_ratios must be finite and nonnegative"
        );
        out.r[j] = ratios[j];
    }
    return out;
}

inline StepRef prepare_step_ref(Tensor& step, const c10::Device& cuda_dev) {
    TORCH_CHECK(step.dim() == 0 && step.numel() == 1, "step must be a 0-d scalar tensor");
    if (step.is_cuda()) {
        TORCH_CHECK(
            step.device() == cuda_dev,
            "CUDA step tensor must reside on the same device as parameters"
        );
        int kind = 0;
        if (step.scalar_type() == torch::kFloat) {
            kind = 1;
        } else if (step.scalar_type() == torch::kDouble) {
            kind = 2;
        } else if (step.scalar_type() == torch::kLong) {
            kind = 3;
        } else {
            TORCH_CHECK(false, "unsupported CUDA step dtype: ", step.scalar_type());
        }
        return StepRef{step.data_ptr(), 0.0, kind};
    }
    // Host-resident step scalar (default PyTorch Adam when capturable=False, fused=None):
    // increment on CPU without any GPU synchronization and pass by value.
    step.add_(1);
    return StepRef{nullptr, step.item<double>(), 0};
}

inline void check_optional_step(
    const std::optional<Tensor>& step_tensor,
    double step_val,
    const c10::Device& cuda_dev,
    bool require_positive_step
) {
    if (step_tensor.has_value()) {
        const Tensor& step = step_tensor.value();
        TORCH_CHECK(step.dim() == 0 && step.numel() == 1, "step must be a 0-d scalar tensor");
        if (step.is_cuda()) {
            TORCH_CHECK(
                step.device() == cuda_dev,
                "CUDA step tensor must reside on the same device as parameters"
            );
            TORCH_CHECK(
                step.scalar_type() == torch::kFloat ||
                    step.scalar_type() == torch::kDouble ||
                    step.scalar_type() == torch::kLong,
                "unsupported CUDA step dtype: ",
                step.scalar_type()
            );
        }
    } else {
        TORCH_CHECK(
            std::isfinite(step_val) && (!require_positive_step || step_val >= 1.0),
            "step_val must be finite (and >= 1 when step_tensor is None for Adam)"
        );
    }
}

inline StepRef prepare_optional_step_ref(
    const std::optional<Tensor>& step_tensor,
    double step_val,
    const c10::Device& cuda_dev,
    bool require_positive_step
) {
    if (step_tensor.has_value()) {
        Tensor step = step_tensor.value();
        return prepare_step_ref(step, cuda_dev);
    }
    TORCH_CHECK(
        std::isfinite(step_val) && (!require_positive_step || step_val >= 1.0),
        "step_val must be finite (and >= 1 when step_tensor is None for Adam)"
    );
    return StepRef{nullptr, step_val, 0};
}

inline int checked_grid_for(int64_t count, int block_threads) {
    const int64_t blocks = (count + block_threads - 1) / block_threads;
    TORCH_CHECK(blocks <= MAX_GRID_X, "work size exceeds CUDA gridDim.x limit");
    return static_cast<int>(blocks);
}

inline int checked_grid(int64_t count) {
    return checked_grid_for(count, BLOCK_THREADS);
}

// ---------------------------------------------------------------------------
// Public C++ entry points
// ---------------------------------------------------------------------------

void fused_power_pair_step(
    Tensor q,
    Tensor k,
    const Tensor& gq,
    const Tensor& gk,
    Tensor mq,
    Tensor mk,
    Tensor vq,
    Tensor vk,
    Tensor step_q,
    Tensor step_k,
    Tensor scratch,
    double lr,
    double beta1,
    double beta2,
    double eps,
    int64_t width_n
) {
    check_atom_table(q, "q");
    check_matching_table(k, q, "k");
    check_matching_table(gq, q, "gq");
    check_matching_table(gk, q, "gk");
    check_matching_table(mq, q, "mq");
    check_matching_table(mk, q, "mk");
    check_matching_table(vq, q, "vq");
    check_matching_table(vk, q, "vk");
    TORCH_CHECK(q.data_ptr() != k.data_ptr(), "q and k must own distinct storage");
    check_scratch(scratch, q.device());
    check_adam_scalars(lr, beta1, beta2, eps);
    TORCH_CHECK(width_n >= 2, "width_n must be >= 2");

    c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index());

    StepRef ref_q = prepare_step_ref(step_q, q.device());
    StepRef ref_k = prepare_step_ref(step_k, q.device());

    const int64_t A = q.size(0);
    if (A == 0) {
        if (ref_q.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref_q);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step_q.unsafeGetTensorImpl()->bump_version();
        }
        if (ref_k.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref_k);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step_k.unsafeGetTensorImpl()->bump_version();
        }
        return;
    }

    C10_CUDA_CHECK(
        cudaMemsetAsync(scratch.data_ptr<double>(), 0, 8 * sizeof(double), stream)
    );

    const double dn = static_cast<double>(width_n);
    const double coef = -0.75 * (dn * dn) / (dn * dn - 1.0);
    const int64_t N = A * 5;
    const int grid1 = checked_grid(2 * A);
    const int grid2 = checked_grid(2 * N);

    AT_DISPATCH_FLOATING_TYPES(q.scalar_type(), "fused_power_pair_step", [&] {
        power_pair_pass1_kernel<scalar_t><<<grid1, BLOCK_THREADS, 0, stream>>>(
            q.data_ptr<scalar_t>(),
            k.data_ptr<scalar_t>(),
            gq.data_ptr<scalar_t>(),
            gk.data_ptr<scalar_t>(),
            mq.data_ptr<scalar_t>(),
            mk.data_ptr<scalar_t>(),
            vq.data_ptr<scalar_t>(),
            vk.data_ptr<scalar_t>(),
            ref_q,
            ref_k,
            scratch.data_ptr<double>(),
            A,
            lr,
            beta1,
            beta2,
            eps,
            coef
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        power_pair_pass2_kernel<scalar_t><<<grid2, BLOCK_THREADS, 0, stream>>>(
            q.data_ptr<scalar_t>(),
            k.data_ptr<scalar_t>(),
            gq.data_ptr<scalar_t>(),
            gk.data_ptr<scalar_t>(),
            mq.data_ptr<scalar_t>(),
            mk.data_ptr<scalar_t>(),
            vq.data_ptr<scalar_t>(),
            vk.data_ptr<scalar_t>(),
            ref_q,
            ref_k,
            scratch.data_ptr<double>(),
            N,
            lr,
            beta1,
            beta2,
            eps,
            dn
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    q.unsafeGetTensorImpl()->bump_version();
    k.unsafeGetTensorImpl()->bump_version();
    mq.unsafeGetTensorImpl()->bump_version();
    mk.unsafeGetTensorImpl()->bump_version();
    vq.unsafeGetTensorImpl()->bump_version();
    vk.unsafeGetTensorImpl()->bump_version();
    if (ref_q.kind != 0) {
        step_q.unsafeGetTensorImpl()->bump_version();
    }
    if (ref_k.kind != 0) {
        step_k.unsafeGetTensorImpl()->bump_version();
    }
}

void fused_current_pair_step(
    Tensor q,
    Tensor k,
    const Tensor& gq,
    const Tensor& gk,
    Tensor mq,
    Tensor mk,
    Tensor vq,
    Tensor vk,
    Tensor step_q,
    Tensor step_k,
    Tensor scratch,
    double lr,
    double beta1,
    double beta2,
    double eps
) {
    check_atom_table(q, "q");
    check_matching_table(k, q, "k");
    check_matching_table(gq, q, "gq");
    check_matching_table(gk, q, "gk");
    check_matching_table(mq, q, "mq");
    check_matching_table(mk, q, "mk");
    check_matching_table(vq, q, "vq");
    check_matching_table(vk, q, "vk");
    TORCH_CHECK(q.data_ptr() != k.data_ptr(), "q and k must own distinct storage");
    check_scratch(scratch, q.device());
    check_adam_scalars(lr, beta1, beta2, eps);

    c10::cuda::CUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index());

    StepRef ref_q = prepare_step_ref(step_q, q.device());
    StepRef ref_k = prepare_step_ref(step_k, q.device());

    const int64_t N = q.numel();
    if (N == 0) {
        if (ref_q.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref_q);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step_q.unsafeGetTensorImpl()->bump_version();
        }
        if (ref_k.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref_k);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step_k.unsafeGetTensorImpl()->bump_version();
        }
        return;
    }

    C10_CUDA_CHECK(
        cudaMemsetAsync(scratch.data_ptr<double>(), 0, 8 * sizeof(double), stream)
    );

    const int grid = checked_grid(2 * N);

    AT_DISPATCH_FLOATING_TYPES(q.scalar_type(), "fused_current_pair_step", [&] {
        current_pair_pass1_kernel<scalar_t><<<grid, BLOCK_THREADS, 0, stream>>>(
            gq.data_ptr<scalar_t>(),
            gk.data_ptr<scalar_t>(),
            mq.data_ptr<scalar_t>(),
            mk.data_ptr<scalar_t>(),
            vq.data_ptr<scalar_t>(),
            vk.data_ptr<scalar_t>(),
            ref_q,
            ref_k,
            scratch.data_ptr<double>(),
            N,
            beta1,
            beta2,
            eps
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        current_pair_pass2_kernel<scalar_t><<<grid, BLOCK_THREADS, 0, stream>>>(
            q.data_ptr<scalar_t>(),
            k.data_ptr<scalar_t>(),
            gq.data_ptr<scalar_t>(),
            gk.data_ptr<scalar_t>(),
            vq.data_ptr<scalar_t>(),
            vk.data_ptr<scalar_t>(),
            ref_q,
            ref_k,
            scratch.data_ptr<double>(),
            N,
            lr,
            beta2,
            eps
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    q.unsafeGetTensorImpl()->bump_version();
    k.unsafeGetTensorImpl()->bump_version();
    mq.unsafeGetTensorImpl()->bump_version();
    mk.unsafeGetTensorImpl()->bump_version();
    vq.unsafeGetTensorImpl()->bump_version();
    vk.unsafeGetTensorImpl()->bump_version();
    if (ref_q.kind != 0) {
        step_q.unsafeGetTensorImpl()->bump_version();
    }
    if (ref_k.kind != 0) {
        step_k.unsafeGetTensorImpl()->bump_version();
    }
}

void fused_lambda_reg_step(
    Tensor p,
    const Tensor& g,
    Tensor m,
    Tensor v,
    Tensor step,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double lam,
    int64_t n_out,
    int64_t n_in
) {
    check_atom_table(p, "p");
    check_matching_table(g, p, "g");
    check_matching_table(m, p, "m");
    check_matching_table(v, p, "v");
    check_adam_scalars(lr, beta1, beta2, eps);
    TORCH_CHECK(std::isfinite(lam) && lam >= 0.0, "lam must be finite and nonnegative");
    TORCH_CHECK(n_out >= 2 && n_in >= 2, "n_out and n_in must be >= 2");

    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(p.device().index());

    StepRef ref = prepare_step_ref(step, p.device());

    const int64_t A = p.size(0);
    if (A == 0) {
        if (ref.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step.unsafeGetTensorImpl()->bump_version();
        }
        return;
    }

    const double dno = static_cast<double>(n_out);
    const double dni = static_cast<double>(n_in);
    const double coef_out = -0.75 * (dno * dno) / (dno * dno - 1.0);
    const double coef_in = -0.75 * (dni * dni) / (dni * dni - 1.0);

    const int grid = checked_grid(A);
    bool step_prebumped = false;
    if (ref.kind != 0 && grid > 1) {
        bump_step_kernel<<<1, 1, 0, stream>>>(ref);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        step_prebumped = true;
    }

    AT_DISPATCH_FLOATING_TYPES(p.scalar_type(), "fused_lambda_reg_step", [&] {
        lambda_reg_kernel<scalar_t><<<grid, BLOCK_THREADS, 0, stream>>>(
            p.data_ptr<scalar_t>(),
            g.data_ptr<scalar_t>(),
            m.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(),
            ref,
            step_prebumped,
            A,
            lr,
            beta1,
            beta2,
            eps,
            lam,
            coef_out,
            coef_in
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    p.unsafeGetTensorImpl()->bump_version();
    m.unsafeGetTensorImpl()->bump_version();
    v.unsafeGetTensorImpl()->bump_version();
    if (ref.kind != 0) {
        step.unsafeGetTensorImpl()->bump_version();
    }
}

void fused_trust_region_step(
    Tensor p,
    const Tensor& g,
    Tensor m,
    Tensor v,
    Tensor step,
    Tensor scratch,
    double lr,
    double beta1,
    double beta2,
    double eps,
    int64_t n_out,
    int64_t n_in,
    int64_t mode_id
) {
    check_atom_table(p, "p");
    check_matching_table(g, p, "g");
    check_matching_table(m, p, "m");
    check_matching_table(v, p, "v");
    check_scratch(scratch, p.device());
    check_adam_scalars(lr, beta1, beta2, eps);
    TORCH_CHECK(n_out >= 2 && n_in >= 2, "n_out and n_in must be >= 2");
    TORCH_CHECK(
        mode_id >= 0 && mode_id <= 2,
        "mode_id must be 0 (tr_wscale), 1 (tr_gain), or 2 (tr_gain_sq)"
    );

    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(p.device().index());

    StepRef ref = prepare_step_ref(step, p.device());

    const int64_t A = p.size(0);
    if (A == 0) {
        if (ref.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step.unsafeGetTensorImpl()->bump_version();
        }
        return;
    }

    C10_CUDA_CHECK(
        cudaMemsetAsync(scratch.data_ptr<double>(), 0, 8 * sizeof(double), stream)
    );

    const double dno = static_cast<double>(n_out);
    const double dni = static_cast<double>(n_in);
    const double rho2 = dno / (3.0 * static_cast<double>(A));
    const double g_dim = std::sqrt(dno * dni);
    const double coef_out = -0.75 * (dno * dno) / (dno * dno - 1.0);
    const double coef_in = -0.75 * (dni * dni) / (dni * dni - 1.0);

    const int64_t N = A * 5;
    const int grid1 = checked_grid(A);
    const int grid2 = checked_grid(N);

    AT_DISPATCH_FLOATING_TYPES(p.scalar_type(), "fused_trust_region_step", [&] {
        trust_region_pass1_kernel<scalar_t><<<grid1, BLOCK_THREADS, 0, stream>>>(
            p.data_ptr<scalar_t>(),
            g.data_ptr<scalar_t>(),
            m.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(),
            ref,
            scratch.data_ptr<double>(),
            A,
            lr,
            beta1,
            beta2,
            eps,
            rho2,
            coef_out,
            coef_in
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        trust_region_pass2_kernel<scalar_t><<<grid2, BLOCK_THREADS, 0, stream>>>(
            p.data_ptr<scalar_t>(),
            m.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(),
            ref,
            scratch.data_ptr<double>(),
            N,
            lr,
            beta1,
            beta2,
            eps,
            g_dim,
            static_cast<int>(mode_id)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    p.unsafeGetTensorImpl()->bump_version();
    m.unsafeGetTensorImpl()->bump_version();
    v.unsafeGetTensorImpl()->bump_version();
    if (ref.kind != 0) {
        step.unsafeGetTensorImpl()->bump_version();
    }
}

inline void launch_cst_adam_single_prepared(
    Tensor p,
    const Tensor& g,
    Tensor m,
    Tensor v,
    const std::optional<Tensor>& step_tensor,
    const StepRef& ref,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double movement_penalty,
    double amplitude_weight_decay,
    int64_t n_out,
    int64_t n_in,
    bool transport_first,
    bool transport_second,
    const FieldRatios& ratios,
    bool orthonormal_frame
) {
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(p.device().index());

    const int64_t A = p.size(0);
    if (A == 0) {
        if (ref.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step_tensor.value().unsafeGetTensorImpl()->bump_version();
        }
        return;
    }

    const AxisConstants ax_out = make_axis_constants(n_out);
    const AxisConstants ax_in = make_axis_constants(n_in);
    const double rho = std::sqrt(static_cast<double>(n_out) / (3.0 * static_cast<double>(A)));
    const double log_beta1 = host_log_beta(beta1);
    const double log_beta2 = host_log_beta(beta2);
    double host_bc1 = 1.0;
    double host_inv_sqrt_bc2_rms = 1.0;
    bool host_use_prev_rms = false;
    if (ref.kind == 0) {
        const double t = ref.val;
        host_use_prev_rms = (!orthonormal_frame) && (movement_penalty > 0.0) && (t > 1.0);
        host_bc1 = host_bias_correction_from_log(log_beta1, t);
        const double bc2_rms = host_bias_correction_from_log(
            log_beta2, host_use_prev_rms ? (t - 1.0) : t
        );
        host_inv_sqrt_bc2_rms = 1.0 / std::sqrt(bc2_rms);
    }
    const int grid = checked_grid_for(A, CST_THREADS);
    const bool bump_in_kernel = (ref.kind != 0) && (grid == 1);

    AT_DISPATCH_FLOATING_TYPES(p.scalar_type(), "fused_cst_adam_step", [&] {
        if (orthonormal_frame) {
            cst_adam_kernel<scalar_t, true><<<grid, CST_THREADS, 0, stream>>>(
                p.data_ptr<scalar_t>(),
                g.data_ptr<scalar_t>(),
                m.data_ptr<scalar_t>(),
                v.data_ptr<scalar_t>(),
                ref,
                bump_in_kernel,
                A,
                lr,
                beta1,
                beta2,
                log_beta1,
                log_beta2,
                host_bc1,
                host_inv_sqrt_bc2_rms,
                host_use_prev_rms,
                eps,
                movement_penalty,
                amplitude_weight_decay,
                ax_out,
                ax_in,
                rho,
                transport_first,
                transport_second,
                ratios
            );
        } else {
            cst_adam_kernel<scalar_t, false><<<grid, CST_THREADS, 0, stream>>>(
                p.data_ptr<scalar_t>(),
                g.data_ptr<scalar_t>(),
                m.data_ptr<scalar_t>(),
                v.data_ptr<scalar_t>(),
                ref,
                bump_in_kernel,
                A,
                lr,
                beta1,
                beta2,
                log_beta1,
                log_beta2,
                host_bc1,
                host_inv_sqrt_bc2_rms,
                host_use_prev_rms,
                eps,
                movement_penalty,
                amplitude_weight_decay,
                ax_out,
                ax_in,
                rho,
                transport_first,
                transport_second,
                ratios
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    if (ref.kind != 0) {
        if (!bump_in_kernel) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        step_tensor.value().unsafeGetTensorImpl()->bump_version();
    }

    p.unsafeGetTensorImpl()->bump_version();
    m.unsafeGetTensorImpl()->bump_version();
    v.unsafeGetTensorImpl()->bump_version();
}

void fused_cst_adam_step(
    Tensor p,
    const Tensor& g,
    Tensor m,
    Tensor v,
    const std::optional<Tensor>& step_tensor,
    double step_val,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double movement_penalty,
    double amplitude_weight_decay,
    int64_t n_out,
    int64_t n_in,
    bool transport_first,
    bool transport_second,
    const std::array<double, 5>& field_ratios,
    bool orthonormal_frame = false
) {
    check_atom_table(p, "p");
    check_matching_table(g, p, "g");
    check_matching_table(m, p, "m");
    check_matching_table(v, p, "v");
    check_adam_scalars(lr, beta1, beta2, eps);
    TORCH_CHECK(
        !(orthonormal_frame && transport_second),
        "orthonormal_frame requires transport_second=false"
    );
    TORCH_CHECK(
        std::isfinite(movement_penalty) && movement_penalty >= 0.0,
        "movement_penalty must be finite and nonnegative"
    );
    TORCH_CHECK(
        std::isfinite(amplitude_weight_decay) && amplitude_weight_decay >= 0.0,
        "amplitude_weight_decay must be finite and nonnegative"
    );
    check_fourier_widths(n_out, n_in);
    const FieldRatios ratios = parse_field_ratios(field_ratios);
    StepRef ref = prepare_optional_step_ref(step_tensor, step_val, p.device(), true);

    launch_cst_adam_single_prepared(
        p,
        g,
        m,
        v,
        step_tensor,
        ref,
        lr,
        beta1,
        beta2,
        eps,
        movement_penalty,
        amplitude_weight_decay,
        n_out,
        n_in,
        transport_first,
        transport_second,
        ratios,
        orthonormal_frame
    );
}

inline void launch_cst_rmsprop_single_prepared(
    Tensor p,
    const Tensor& g,
    Tensor v,
    const std::optional<Tensor>& step_tensor,
    const StepRef& ref,
    double lr,
    double alpha,
    double eps,
    double movement_penalty,
    int64_t n_out,
    int64_t n_in,
    bool transport_second,
    const FieldRatios& ratios
) {
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(p.device().index());

    const int64_t A = p.size(0);
    if (A == 0) {
        if (ref.kind != 0) {
            bump_step_kernel<<<1, 1, 0, stream>>>(ref);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            step_tensor.value().unsafeGetTensorImpl()->bump_version();
        }
        return;
    }

    const AxisConstants ax_out = make_axis_constants(n_out);
    const AxisConstants ax_in = make_axis_constants(n_in);
    const double rho = std::sqrt(static_cast<double>(n_out) / (3.0 * static_cast<double>(A)));
    const float alpha_f = static_cast<float>(alpha);
    const float w_alpha_f = static_cast<float>(1.0 - alpha);
    const int grid = checked_grid_for(A, CST_THREADS);

    AT_DISPATCH_FLOATING_TYPES(p.scalar_type(), "fused_cst_rmsprop_step", [&] {
        cst_rmsprop_kernel<scalar_t><<<grid, CST_THREADS, 0, stream>>>(
            p.data_ptr<scalar_t>(),
            g.data_ptr<scalar_t>(),
            v.data_ptr<scalar_t>(),
            ref,
            A,
            lr,
            alpha,
            alpha_f,
            w_alpha_f,
            eps,
            movement_penalty,
            ax_out,
            ax_in,
            rho,
            transport_second,
            ratios
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    if (ref.kind != 0) {
        step_tensor.value().unsafeGetTensorImpl()->bump_version();
    }

    p.unsafeGetTensorImpl()->bump_version();
    v.unsafeGetTensorImpl()->bump_version();
}

void fused_cst_rmsprop_step(
    Tensor p,
    const Tensor& g,
    Tensor v,
    const std::optional<Tensor>& step_tensor,
    double step_val,
    double lr,
    double alpha,
    double eps,
    double movement_penalty,
    int64_t n_out,
    int64_t n_in,
    bool transport_second,
    const std::array<double, 5>& field_ratios
) {
    check_atom_table(p, "p");
    check_matching_table(g, p, "g");
    check_matching_table(v, p, "v");
    TORCH_CHECK(std::isfinite(lr) && lr >= 0.0, "lr must be finite and nonnegative");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be finite and positive");
    TORCH_CHECK(
        std::isfinite(alpha) && alpha >= 0.0 && alpha <= 1.0,
        "alpha must be finite and in [0, 1]"
    );
    TORCH_CHECK(
        std::isfinite(movement_penalty) && movement_penalty >= 0.0,
        "movement_penalty must be finite and nonnegative"
    );
    check_fourier_widths(n_out, n_in);
    const FieldRatios ratios = parse_field_ratios(field_ratios);
    StepRef ref = prepare_optional_step_ref(step_tensor, step_val, p.device(), false);

    launch_cst_rmsprop_single_prepared(
        p,
        g,
        v,
        step_tensor,
        ref,
        lr,
        alpha,
        eps,
        movement_penalty,
        n_out,
        n_in,
        transport_second,
        ratios
    );
}

inline void launch_cst_adam_uniform_chunks(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& ms,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    const std::vector<StepRef>& refs,
    double shared_step_val,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double movement_penalty,
    double amplitude_weight_decay,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_first,
    bool transport_second,
    const std::array<double, 5>& field_ratios,
    const c10::Device& dev0,
    bool orthonormal_frame
) {
    c10::cuda::CUDAGuard device_guard(dev0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev0.index());

    MultiTableAdamUniformArgs args{};
    MultiStepBumpArgs bump_args{};
    std::vector<size_t> chunk_indices;
    chunk_indices.reserve(kMaxUniformTables);

    const double log_beta1 = host_log_beta(beta1);
    const double log_beta2 = host_log_beta(beta2);
    const bool shared_use_prev = (!orthonormal_frame) && (movement_penalty > 0.0) && (shared_step_val > 1.0);
    const double shared_bc1 = host_bias_correction_from_log(log_beta1, shared_step_val);
    const double shared_bc2_rms = host_bias_correction_from_log(
        log_beta2, shared_use_prev ? (shared_step_val - 1.0) : shared_step_val
    );
    const float shared_inv_bc1_f = static_cast<float>(1.0 / shared_bc1);
    const float shared_inv_sqrt_bc2_rms_f = static_cast<float>(1.0 / std::sqrt(shared_bc2_rms));
    const uint8_t shared_use_prev_u8 = shared_use_prev ? 1 : 0;
    const float lr_f = static_cast<float>(lr);
    const float w1_f = static_cast<float>(1.0 - beta1);
    const float b2_f = static_cast<float>(beta2);
    const float w2_f = static_cast<float>(1.0 - beta2);
    const float eps_f = static_cast<float>(eps);
    const float pen_f = static_cast<float>(movement_penalty);
    const float wd_f = static_cast<float>(amplitude_weight_decay);
    float ratios_f[5];
    for (int j = 0; j < 5; ++j) {
        ratios_f[j] = static_cast<float>(field_ratios[j]);
    }

    auto flush_chunk = [&]() {
        if (args.num_tables == 0) {
            return;
        }
        const int32_t total_atoms = args.cum_atoms[args.num_tables];
        const int grid = checked_grid_for(total_atoms, CST_THREADS);
        const bool bump_in_kernel = (grid == 1);
        args.log_beta1 = log_beta1;
        args.log_beta2 = log_beta2;
        args.shared_inv_bc1 = shared_inv_bc1_f;
        args.shared_inv_sqrt_bc2_rms = shared_inv_sqrt_bc2_rms_f;
        args.shared_use_prev_rms = shared_use_prev_u8;
        args.lr = lr_f;
        args.w1 = w1_f;
        args.b2 = b2_f;
        args.w2 = w2_f;
        args.eps = eps_f;
        args.movement_penalty = pen_f;
        args.amplitude_weight_decay = wd_f;
        for (int j = 0; j < 5; ++j) {
            args.ratios[j] = ratios_f[j];
        }
        args.transport_first = transport_first ? 1 : 0;
        args.transport_second = transport_second ? 1 : 0;
        args.bump_steps_in_kernel = bump_in_kernel ? 1 : 0;
        args.orthonormal_frame = orthonormal_frame ? 1 : 0;

        if (orthonormal_frame) {
            cst_adam_multitensor_uniform_kernel<true><<<grid, CST_THREADS, 0, stream>>>(args);
        } else {
            cst_adam_multitensor_uniform_kernel<false><<<grid, CST_THREADS, 0, stream>>>(args);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (!bump_in_kernel && bump_args.count > 0) {
            bump_steps_multi_kernel<<<1, bump_args.count, 0, stream>>>(bump_args);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        for (size_t idx : chunk_indices) {
            ps[idx].unsafeGetTensorImpl()->bump_version();
            ms[idx].unsafeGetTensorImpl()->bump_version();
            vs[idx].unsafeGetTensorImpl()->bump_version();
            if (step_tensors[idx].has_value() && step_tensors[idx].value().is_cuda()) {
                step_tensors[idx].value().unsafeGetTensorImpl()->bump_version();
            }
        }

        args.num_tables = 0;
        args.cum_atoms[0] = 0;
        bump_args.count = 0;
        chunk_indices.clear();
    };

    const size_t count = ps.size();
    args.cum_atoms[0] = 0;
    for (size_t i = 0; i < count; ++i) {
        const StepRef& sref = refs[i];
        const int64_t A = ps[i].size(0);
        if (A == 0) {
            if (sref.kind != 0) {
                bump_step_kernel<<<1, 1, 0, stream>>>(sref);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                step_tensors[i].value().unsafeGetTensorImpl()->bump_version();
            }
            continue;
        }

        const int t = args.num_tables;
        args.p[t] = ps[i].data_ptr<float>();
        args.g[t] = gs[i].data_ptr<float>();
        args.m[t] = ms[i].data_ptr<float>();
        args.v[t] = vs[i].data_ptr<float>();
        args.step_ptr[t] = sref.ptr;
        args.step_kind[t] = static_cast<uint8_t>(sref.kind);
        args.rho[t] = static_cast<float>(
            std::sqrt(static_cast<double>(n_outs[i]) / (3.0 * static_cast<double>(A)))
        );
        args.n_out[t] = static_cast<uint16_t>(n_outs[i]);
        args.n_in[t] = static_cast<uint16_t>(n_ins[i]);
        args.cum_atoms[t + 1] = args.cum_atoms[t] + static_cast<int32_t>(A);
        args.num_tables = t + 1;
        chunk_indices.push_back(i);

        if (sref.kind != 0) {
            const int b = bump_args.count;
            bump_args.ptr[b] = sref.ptr;
            bump_args.kind[b] = static_cast<uint8_t>(sref.kind);
            bump_args.count = b + 1;
        }

        if (args.num_tables == kMaxUniformTables) {
            flush_chunk();
        }
    }
    flush_chunk();
}

inline void launch_cst_adam_hetero_chunks(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& ms,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    const std::vector<StepRef>& refs,
    const std::vector<double>& lrs,
    const std::vector<double>& beta1s,
    const std::vector<double>& beta2s,
    const std::vector<double>& epses,
    const std::vector<double>& movement_penalties,
    const std::vector<double>& amplitude_weight_decays,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_first,
    bool transport_second,
    const std::vector<std::array<double, 5>>& field_ratios_list,
    const c10::Device& dev0,
    bool orthonormal_frame
) {
    c10::cuda::CUDAGuard device_guard(dev0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev0.index());

    MultiTableAdamArgs args{};
    MultiStepBumpArgs bump_args{};
    std::vector<size_t> chunk_indices;
    chunk_indices.reserve(kMaxHeteroTables);

    auto flush_chunk = [&]() {
        if (args.num_tables == 0) {
            return;
        }
        const int64_t total_atoms = args.cum_atoms[args.num_tables];
        const int grid = checked_grid_for(total_atoms, CST_THREADS);
        const bool bump_in_kernel = (grid == 1);
        args.transport_first = transport_first ? 1 : 0;
        args.transport_second = transport_second ? 1 : 0;
        args.bump_steps_in_kernel = bump_in_kernel ? 1 : 0;
        args.orthonormal_frame = orthonormal_frame ? 1 : 0;

        if (orthonormal_frame) {
            cst_adam_multitensor_kernel<true><<<grid, CST_THREADS, 0, stream>>>(args);
        } else {
            cst_adam_multitensor_kernel<false><<<grid, CST_THREADS, 0, stream>>>(args);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (!bump_in_kernel && bump_args.count > 0) {
            bump_steps_multi_kernel<<<1, bump_args.count, 0, stream>>>(bump_args);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        for (size_t idx : chunk_indices) {
            ps[idx].unsafeGetTensorImpl()->bump_version();
            ms[idx].unsafeGetTensorImpl()->bump_version();
            vs[idx].unsafeGetTensorImpl()->bump_version();
            if (step_tensors[idx].has_value() && step_tensors[idx].value().is_cuda()) {
                step_tensors[idx].value().unsafeGetTensorImpl()->bump_version();
            }
        }

        args.num_tables = 0;
        args.cum_atoms[0] = 0;
        bump_args.count = 0;
        chunk_indices.clear();
    };

    const size_t count = ps.size();
    args.cum_atoms[0] = 0;
    for (size_t i = 0; i < count; ++i) {
        const StepRef& sref = refs[i];
        const int64_t A = ps[i].size(0);
        if (A == 0) {
            if (sref.kind != 0) {
                bump_step_kernel<<<1, 1, 0, stream>>>(sref);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                step_tensors[i].value().unsafeGetTensorImpl()->bump_version();
            }
            continue;
        }

        const int t = args.num_tables;
        args.p[t] = ps[i].data_ptr<float>();
        args.g[t] = gs[i].data_ptr<float>();
        args.m[t] = ms[i].data_ptr<float>();
        args.v[t] = vs[i].data_ptr<float>();
        args.step_ptr[t] = sref.ptr;
        args.step_val[t] = sref.val;
        args.step_kind[t] = static_cast<uint8_t>(sref.kind);
        args.log_beta1[t] = host_log_beta(beta1s[i]);
        args.log_beta2[t] = host_log_beta(beta2s[i]);
        args.lr[t] = static_cast<float>(lrs[i]);
        args.w1[t] = static_cast<float>(1.0 - beta1s[i]);
        args.b2[t] = static_cast<float>(beta2s[i]);
        args.w2[t] = static_cast<float>(1.0 - beta2s[i]);
        args.eps[t] = static_cast<float>(epses[i]);
        args.movement_penalty[t] = static_cast<float>(movement_penalties[i]);
        args.amplitude_weight_decay[t] = static_cast<float>(amplitude_weight_decays[i]);
        args.rho[t] = static_cast<float>(
            std::sqrt(static_cast<double>(n_outs[i]) / (3.0 * static_cast<double>(A)))
        );
        args.n_out[t] = static_cast<int32_t>(n_outs[i]);
        args.n_in[t] = static_cast<int32_t>(n_ins[i]);
        for (int j = 0; j < 5; ++j) {
            args.ratios[t][j] = static_cast<float>(field_ratios_list[i][j]);
        }
        args.cum_atoms[t + 1] = args.cum_atoms[t] + A;
        args.num_tables = t + 1;
        chunk_indices.push_back(i);

        if (sref.kind != 0) {
            const int b = bump_args.count;
            bump_args.ptr[b] = sref.ptr;
            bump_args.kind[b] = static_cast<uint8_t>(sref.kind);
            bump_args.count = b + 1;
        }

        if (args.num_tables == kMaxHeteroTables) {
            flush_chunk();
        }
    }
    flush_chunk();
}

inline void launch_cst_rmsprop_uniform_chunks(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    const std::vector<StepRef>& refs,
    double lr,
    double alpha,
    double eps,
    double movement_penalty,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_second,
    const std::array<double, 5>& field_ratios,
    const c10::Device& dev0
) {
    c10::cuda::CUDAGuard device_guard(dev0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev0.index());

    MultiTableRMSpropUniformArgs args{};
    std::vector<size_t> chunk_indices;
    chunk_indices.reserve(kMaxUniformTables);

    const float lr_f = static_cast<float>(lr);
    const float alpha_f = static_cast<float>(alpha);
    const float w_alpha_f = static_cast<float>(1.0 - alpha);
    const float eps_f = static_cast<float>(eps);
    const float pen_f = static_cast<float>(movement_penalty);
    float ratios_f[5];
    for (int j = 0; j < 5; ++j) {
        ratios_f[j] = static_cast<float>(field_ratios[j]);
    }

    auto flush_chunk = [&]() {
        if (args.num_tables == 0) {
            return;
        }
        const int32_t total_atoms = args.cum_atoms[args.num_tables];
        const int grid = checked_grid_for(total_atoms, CST_THREADS);
        args.lr = lr_f;
        args.alpha_f = alpha_f;
        args.w_alpha_f = w_alpha_f;
        args.eps = eps_f;
        args.movement_penalty = pen_f;
        for (int j = 0; j < 5; ++j) {
            args.ratios[j] = ratios_f[j];
        }
        args.transport_second = transport_second ? 1 : 0;

        cst_rmsprop_multitensor_uniform_kernel<<<grid, CST_THREADS, 0, stream>>>(args);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        for (size_t idx : chunk_indices) {
            ps[idx].unsafeGetTensorImpl()->bump_version();
            vs[idx].unsafeGetTensorImpl()->bump_version();
            if (step_tensors[idx].has_value() && step_tensors[idx].value().is_cuda()) {
                step_tensors[idx].value().unsafeGetTensorImpl()->bump_version();
            }
        }

        args.num_tables = 0;
        args.cum_atoms[0] = 0;
        chunk_indices.clear();
    };

    const size_t count = ps.size();
    args.cum_atoms[0] = 0;
    for (size_t i = 0; i < count; ++i) {
        const StepRef& sref = refs[i];
        const int64_t A = ps[i].size(0);
        if (A == 0) {
            if (sref.kind != 0) {
                bump_step_kernel<<<1, 1, 0, stream>>>(sref);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                step_tensors[i].value().unsafeGetTensorImpl()->bump_version();
            }
            continue;
        }

        const int t = args.num_tables;
        args.p[t] = ps[i].data_ptr<float>();
        args.g[t] = gs[i].data_ptr<float>();
        args.v[t] = vs[i].data_ptr<float>();
        args.step_ptr[t] = sref.ptr;
        args.step_kind[t] = static_cast<uint8_t>(sref.kind);
        args.rho[t] = static_cast<float>(
            std::sqrt(static_cast<double>(n_outs[i]) / (3.0 * static_cast<double>(A)))
        );
        args.n_out[t] = static_cast<uint16_t>(n_outs[i]);
        args.n_in[t] = static_cast<uint16_t>(n_ins[i]);
        args.cum_atoms[t + 1] = args.cum_atoms[t] + static_cast<int32_t>(A);
        args.num_tables = t + 1;
        chunk_indices.push_back(i);

        if (args.num_tables == kMaxUniformTables) {
            flush_chunk();
        }
    }
    flush_chunk();
}

inline void launch_cst_rmsprop_hetero_chunks(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    const std::vector<StepRef>& refs,
    const std::vector<double>& lrs,
    const std::vector<double>& alphas,
    const std::vector<double>& epses,
    const std::vector<double>& movement_penalties,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_second,
    const std::vector<std::array<double, 5>>& field_ratios_list,
    const c10::Device& dev0
) {
    c10::cuda::CUDAGuard device_guard(dev0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev0.index());

    MultiTableRMSpropArgs args{};
    std::vector<size_t> chunk_indices;
    chunk_indices.reserve(kMaxHeteroTables);

    auto flush_chunk = [&]() {
        if (args.num_tables == 0) {
            return;
        }
        const int64_t total_atoms = args.cum_atoms[args.num_tables];
        const int grid = checked_grid_for(total_atoms, CST_THREADS);
        args.transport_second = transport_second ? 1 : 0;

        cst_rmsprop_multitensor_kernel<<<grid, CST_THREADS, 0, stream>>>(args);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        for (size_t idx : chunk_indices) {
            ps[idx].unsafeGetTensorImpl()->bump_version();
            vs[idx].unsafeGetTensorImpl()->bump_version();
            if (step_tensors[idx].has_value() && step_tensors[idx].value().is_cuda()) {
                step_tensors[idx].value().unsafeGetTensorImpl()->bump_version();
            }
        }

        args.num_tables = 0;
        args.cum_atoms[0] = 0;
        chunk_indices.clear();
    };

    const size_t count = ps.size();
    args.cum_atoms[0] = 0;
    for (size_t i = 0; i < count; ++i) {
        const StepRef& sref = refs[i];
        const int64_t A = ps[i].size(0);
        if (A == 0) {
            if (sref.kind != 0) {
                bump_step_kernel<<<1, 1, 0, stream>>>(sref);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                step_tensors[i].value().unsafeGetTensorImpl()->bump_version();
            }
            continue;
        }

        const int t = args.num_tables;
        args.p[t] = ps[i].data_ptr<float>();
        args.g[t] = gs[i].data_ptr<float>();
        args.v[t] = vs[i].data_ptr<float>();
        args.step_ptr[t] = sref.ptr;
        args.step_kind[t] = static_cast<uint8_t>(sref.kind);
        args.lr[t] = static_cast<float>(lrs[i]);
        args.alpha_f[t] = static_cast<float>(alphas[i]);
        args.w_alpha_f[t] = static_cast<float>(1.0 - alphas[i]);
        args.eps[t] = static_cast<float>(epses[i]);
        args.movement_penalty[t] = static_cast<float>(movement_penalties[i]);
        args.rho[t] = static_cast<float>(
            std::sqrt(static_cast<double>(n_outs[i]) / (3.0 * static_cast<double>(A)))
        );
        args.n_out[t] = static_cast<int32_t>(n_outs[i]);
        args.n_in[t] = static_cast<int32_t>(n_ins[i]);
        for (int j = 0; j < 5; ++j) {
            args.ratios[t][j] = static_cast<float>(field_ratios_list[i][j]);
        }
        args.cum_atoms[t + 1] = args.cum_atoms[t] + A;
        args.num_tables = t + 1;
        chunk_indices.push_back(i);

        if (args.num_tables == kMaxHeteroTables) {
            flush_chunk();
        }
    }
    flush_chunk();
}

void fused_cst_adam_foreach_step(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& ms,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    const std::vector<double>& step_vals,
    const std::vector<double>& lrs,
    const std::vector<double>& beta1s,
    const std::vector<double>& beta2s,
    const std::vector<double>& epses,
    const std::vector<double>& movement_penalties,
    const std::vector<double>& amplitude_weight_decays,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_first,
    bool transport_second,
    const std::vector<std::array<double, 5>>& field_ratios_list,
    bool orthonormal_frame = false
) {
    const size_t count = ps.size();
    TORCH_CHECK(
        !(orthonormal_frame && transport_second),
        "orthonormal_frame requires transport_second=false"
    );
    TORCH_CHECK(
        gs.size() == count && ms.size() == count && vs.size() == count &&
            step_tensors.size() == count && step_vals.size() == count &&
            lrs.size() == count && beta1s.size() == count && beta2s.size() == count &&
            epses.size() == count && movement_penalties.size() == count &&
            amplitude_weight_decays.size() == count && n_outs.size() == count &&
            n_ins.size() == count && field_ratios_list.size() == count,
        "all fused_cst_adam_foreach_step lists must have identical lengths"
    );
    if (count == 0) {
        return;
    }

    bool can_multitensor = (count >= 2);
    bool can_uniform = (count >= 2);
    int64_t total_atoms_all = 0;
    const c10::Device dev0 = ps[0].device();
    for (size_t i = 0; i < count; ++i) {
        check_atom_table(ps[i], "p");
        check_matching_table(gs[i], ps[i], "g");
        check_matching_table(ms[i], ps[i], "m");
        check_matching_table(vs[i], ps[i], "v");
        check_adam_scalars(lrs[i], beta1s[i], beta2s[i], epses[i]);
        TORCH_CHECK(
            std::isfinite(movement_penalties[i]) && movement_penalties[i] >= 0.0,
            "movement_penalty must be finite and nonnegative"
        );
        TORCH_CHECK(
            std::isfinite(amplitude_weight_decays[i]) && amplitude_weight_decays[i] >= 0.0,
            "amplitude_weight_decay must be finite and nonnegative"
        );
        check_fourier_widths(n_outs[i], n_ins[i]);
        (void)parse_field_ratios(field_ratios_list[i]);
        check_optional_step(step_tensors[i], step_vals[i], ps[i].device(), true);
        total_atoms_all += ps[i].size(0);
        if (
            ps[i].scalar_type() != torch::kFloat ||
            ps[i].device() != dev0 ||
            n_outs[i] > INT_MAX ||
            n_ins[i] > INT_MAX
        ) {
            can_multitensor = false;
            can_uniform = false;
        }
        if (can_uniform) {
            if (
                n_outs[i] > 65535 ||
                n_ins[i] > 65535 ||
                lrs[i] != lrs[0] ||
                beta1s[i] != beta1s[0] ||
                beta2s[i] != beta2s[0] ||
                epses[i] != epses[0] ||
                movement_penalties[i] != movement_penalties[0] ||
                amplitude_weight_decays[i] != amplitude_weight_decays[0] ||
                field_ratios_list[i] != field_ratios_list[0]
            ) {
                can_uniform = false;
            }
        }
    }
    if (total_atoms_all > static_cast<int64_t>(INT_MAX) - CST_THREADS) {
        can_uniform = false;
    }

    if (!can_multitensor) {
        for (size_t i = 0; i < count; ++i) {
            const FieldRatios ratios = parse_field_ratios(field_ratios_list[i]);
            StepRef sref = prepare_optional_step_ref(
                step_tensors[i], step_vals[i], ps[i].device(), true
            );
            launch_cst_adam_single_prepared(
                ps[i],
                gs[i],
                ms[i],
                vs[i],
                step_tensors[i],
                sref,
                lrs[i],
                beta1s[i],
                beta2s[i],
                epses[i],
                movement_penalties[i],
                amplitude_weight_decays[i],
                n_outs[i],
                n_ins[i],
                transport_first,
                transport_second,
                ratios,
                orthonormal_frame
            );
        }
        return;
    }

    std::vector<StepRef> refs;
    refs.reserve(count);
    bool has_host_step = false;
    double shared_step_val = 1.0;
    for (size_t i = 0; i < count; ++i) {
        StepRef sref = prepare_optional_step_ref(step_tensors[i], step_vals[i], dev0, true);
        if (sref.kind == 0) {
            if (!has_host_step) {
                shared_step_val = sref.val;
                has_host_step = true;
            } else if (sref.val != shared_step_val) {
                can_uniform = false;
            }
        }
        refs.push_back(sref);
    }

    if (can_uniform) {
        launch_cst_adam_uniform_chunks(
            ps,
            gs,
            ms,
            vs,
            step_tensors,
            refs,
            shared_step_val,
            lrs[0],
            beta1s[0],
            beta2s[0],
            epses[0],
            movement_penalties[0],
            amplitude_weight_decays[0],
            n_outs,
            n_ins,
            transport_first,
            transport_second,
            field_ratios_list[0],
            dev0,
            orthonormal_frame
        );
    } else {
        launch_cst_adam_hetero_chunks(
            ps,
            gs,
            ms,
            vs,
            step_tensors,
            refs,
            lrs,
            beta1s,
            beta2s,
            epses,
            movement_penalties,
            amplitude_weight_decays,
            n_outs,
            n_ins,
            transport_first,
            transport_second,
            field_ratios_list,
            dev0,
            orthonormal_frame
        );
    }
}

void fused_cst_adam_foreach_uniform_step(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& ms,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    double step_val,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double movement_penalty,
    double amplitude_weight_decay,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_first,
    bool transport_second,
    const std::array<double, 5>& field_ratios,
    bool orthonormal_frame = false
) {
    const size_t count = ps.size();
    TORCH_CHECK(
        !(orthonormal_frame && transport_second),
        "orthonormal_frame requires transport_second=false"
    );
    TORCH_CHECK(
        gs.size() == count && ms.size() == count && vs.size() == count &&
            step_tensors.size() == count && n_outs.size() == count && n_ins.size() == count,
        "all fused_cst_adam_foreach_uniform_step lists must have identical lengths"
    );
    if (count == 0) {
        return;
    }

    check_adam_scalars(lr, beta1, beta2, eps);
    TORCH_CHECK(
        std::isfinite(movement_penalty) && movement_penalty >= 0.0,
        "movement_penalty must be finite and nonnegative"
    );
    TORCH_CHECK(
        std::isfinite(amplitude_weight_decay) && amplitude_weight_decay >= 0.0,
        "amplitude_weight_decay must be finite and nonnegative"
    );
    const FieldRatios parsed_ratios = parse_field_ratios(field_ratios);

    bool can_multitensor = (count >= 2);
    bool can_uniform = (count >= 2);
    int64_t total_atoms_all = 0;
    const c10::Device dev0 = ps[0].device();
    for (size_t i = 0; i < count; ++i) {
        check_atom_table(ps[i], "p");
        check_matching_table(gs[i], ps[i], "g");
        check_matching_table(ms[i], ps[i], "m");
        check_matching_table(vs[i], ps[i], "v");
        check_fourier_widths(n_outs[i], n_ins[i]);
        check_optional_step(step_tensors[i], step_val, ps[i].device(), true);
        total_atoms_all += ps[i].size(0);
        if (
            ps[i].scalar_type() != torch::kFloat ||
            ps[i].device() != dev0 ||
            n_outs[i] > INT_MAX ||
            n_ins[i] > INT_MAX
        ) {
            can_multitensor = false;
            can_uniform = false;
        }
        if (n_outs[i] > 65535 || n_ins[i] > 65535) {
            can_uniform = false;
        }
    }
    if (total_atoms_all > static_cast<int64_t>(INT_MAX) - CST_THREADS) {
        can_uniform = false;
    }

    if (!can_multitensor) {
        for (size_t i = 0; i < count; ++i) {
            StepRef sref = prepare_optional_step_ref(
                step_tensors[i], step_val, ps[i].device(), true
            );
            launch_cst_adam_single_prepared(
                ps[i],
                gs[i],
                ms[i],
                vs[i],
                step_tensors[i],
                sref,
                lr,
                beta1,
                beta2,
                eps,
                movement_penalty,
                amplitude_weight_decay,
                n_outs[i],
                n_ins[i],
                transport_first,
                transport_second,
                parsed_ratios,
                orthonormal_frame
            );
        }
        return;
    }

    std::vector<StepRef> refs;
    refs.reserve(count);
    bool has_host_step = false;
    double shared_step_val = 1.0;
    for (size_t i = 0; i < count; ++i) {
        StepRef sref = prepare_optional_step_ref(step_tensors[i], step_val, dev0, true);
        if (sref.kind == 0) {
            if (!has_host_step) {
                shared_step_val = sref.val;
                has_host_step = true;
            } else if (sref.val != shared_step_val) {
                can_uniform = false;
            }
        }
        refs.push_back(sref);
    }

    if (can_uniform) {
        launch_cst_adam_uniform_chunks(
            ps,
            gs,
            ms,
            vs,
            step_tensors,
            refs,
            shared_step_val,
            lr,
            beta1,
            beta2,
            eps,
            movement_penalty,
            amplitude_weight_decay,
            n_outs,
            n_ins,
            transport_first,
            transport_second,
            field_ratios,
            dev0,
            orthonormal_frame
        );
    } else {
        std::vector<double> lrs(count, lr);
        std::vector<double> beta1s(count, beta1);
        std::vector<double> beta2s(count, beta2);
        std::vector<double> epses(count, eps);
        std::vector<double> pens(count, movement_penalty);
        std::vector<double> wds(count, amplitude_weight_decay);
        std::vector<std::array<double, 5>> rlist(count, field_ratios);
        launch_cst_adam_hetero_chunks(
            ps,
            gs,
            ms,
            vs,
            step_tensors,
            refs,
            lrs,
            beta1s,
            beta2s,
            epses,
            pens,
            wds,
            n_outs,
            n_ins,
            transport_first,
            transport_second,
            rlist,
            dev0,
            orthonormal_frame
        );
    }
}

void fused_cst_rmsprop_foreach_step(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    const std::vector<double>& step_vals,
    const std::vector<double>& lrs,
    const std::vector<double>& alphas,
    const std::vector<double>& epses,
    const std::vector<double>& movement_penalties,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_second,
    const std::vector<std::array<double, 5>>& field_ratios_list
) {
    const size_t count = ps.size();
    TORCH_CHECK(
        gs.size() == count && vs.size() == count && step_tensors.size() == count &&
            step_vals.size() == count && lrs.size() == count && alphas.size() == count &&
            epses.size() == count && movement_penalties.size() == count &&
            n_outs.size() == count && n_ins.size() == count &&
            field_ratios_list.size() == count,
        "all fused_cst_rmsprop_foreach_step lists must have identical lengths"
    );
    if (count == 0) {
        return;
    }

    bool can_multitensor = (count >= 2);
    bool can_uniform = (count >= 2);
    int64_t total_atoms_all = 0;
    const c10::Device dev0 = ps[0].device();
    for (size_t i = 0; i < count; ++i) {
        check_atom_table(ps[i], "p");
        check_matching_table(gs[i], ps[i], "g");
        check_matching_table(vs[i], ps[i], "v");
        TORCH_CHECK(std::isfinite(lrs[i]) && lrs[i] >= 0.0, "lr must be finite and nonnegative");
        TORCH_CHECK(std::isfinite(epses[i]) && epses[i] > 0.0, "eps must be finite and positive");
        TORCH_CHECK(
            std::isfinite(alphas[i]) && alphas[i] >= 0.0 && alphas[i] <= 1.0,
            "alpha must be finite and in [0, 1]"
        );
        TORCH_CHECK(
            std::isfinite(movement_penalties[i]) && movement_penalties[i] >= 0.0,
            "movement_penalty must be finite and nonnegative"
        );
        check_fourier_widths(n_outs[i], n_ins[i]);
        (void)parse_field_ratios(field_ratios_list[i]);
        check_optional_step(step_tensors[i], step_vals[i], ps[i].device(), false);
        total_atoms_all += ps[i].size(0);
        if (
            ps[i].scalar_type() != torch::kFloat ||
            ps[i].device() != dev0 ||
            n_outs[i] > INT_MAX ||
            n_ins[i] > INT_MAX
        ) {
            can_multitensor = false;
            can_uniform = false;
        }
        if (can_uniform) {
            if (
                n_outs[i] > 65535 ||
                n_ins[i] > 65535 ||
                lrs[i] != lrs[0] ||
                alphas[i] != alphas[0] ||
                epses[i] != epses[0] ||
                movement_penalties[i] != movement_penalties[0] ||
                field_ratios_list[i] != field_ratios_list[0]
            ) {
                can_uniform = false;
            }
        }
    }
    if (total_atoms_all > static_cast<int64_t>(INT_MAX) - CST_THREADS) {
        can_uniform = false;
    }

    if (!can_multitensor) {
        for (size_t i = 0; i < count; ++i) {
            const FieldRatios ratios = parse_field_ratios(field_ratios_list[i]);
            StepRef sref = prepare_optional_step_ref(
                step_tensors[i], step_vals[i], ps[i].device(), false
            );
            launch_cst_rmsprop_single_prepared(
                ps[i],
                gs[i],
                vs[i],
                step_tensors[i],
                sref,
                lrs[i],
                alphas[i],
                epses[i],
                movement_penalties[i],
                n_outs[i],
                n_ins[i],
                transport_second,
                ratios
            );
        }
        return;
    }

    std::vector<StepRef> refs;
    refs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        refs.push_back(prepare_optional_step_ref(step_tensors[i], step_vals[i], dev0, false));
    }

    if (can_uniform) {
        launch_cst_rmsprop_uniform_chunks(
            ps,
            gs,
            vs,
            step_tensors,
            refs,
            lrs[0],
            alphas[0],
            epses[0],
            movement_penalties[0],
            n_outs,
            n_ins,
            transport_second,
            field_ratios_list[0],
            dev0
        );
    } else {
        launch_cst_rmsprop_hetero_chunks(
            ps,
            gs,
            vs,
            step_tensors,
            refs,
            lrs,
            alphas,
            epses,
            movement_penalties,
            n_outs,
            n_ins,
            transport_second,
            field_ratios_list,
            dev0
        );
    }
}

void fused_cst_rmsprop_foreach_uniform_step(
    const std::vector<Tensor>& ps,
    const std::vector<Tensor>& gs,
    const std::vector<Tensor>& vs,
    const std::vector<std::optional<Tensor>>& step_tensors,
    double step_val,
    double lr,
    double alpha,
    double eps,
    double movement_penalty,
    const std::vector<int64_t>& n_outs,
    const std::vector<int64_t>& n_ins,
    bool transport_second,
    const std::array<double, 5>& field_ratios
) {
    const size_t count = ps.size();
    TORCH_CHECK(
        gs.size() == count && vs.size() == count && step_tensors.size() == count &&
            n_outs.size() == count && n_ins.size() == count,
        "all fused_cst_rmsprop_foreach_uniform_step lists must have identical lengths"
    );
    if (count == 0) {
        return;
    }

    TORCH_CHECK(std::isfinite(lr) && lr >= 0.0, "lr must be finite and nonnegative");
    TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be finite and positive");
    TORCH_CHECK(
        std::isfinite(alpha) && alpha >= 0.0 && alpha <= 1.0,
        "alpha must be finite and in [0, 1]"
    );
    TORCH_CHECK(
        std::isfinite(movement_penalty) && movement_penalty >= 0.0,
        "movement_penalty must be finite and nonnegative"
    );
    const FieldRatios parsed_ratios = parse_field_ratios(field_ratios);

    bool can_multitensor = (count >= 2);
    bool can_uniform = (count >= 2);
    int64_t total_atoms_all = 0;
    const c10::Device dev0 = ps[0].device();
    for (size_t i = 0; i < count; ++i) {
        check_atom_table(ps[i], "p");
        check_matching_table(gs[i], ps[i], "g");
        check_matching_table(vs[i], ps[i], "v");
        check_fourier_widths(n_outs[i], n_ins[i]);
        check_optional_step(step_tensors[i], step_val, ps[i].device(), false);
        total_atoms_all += ps[i].size(0);
        if (
            ps[i].scalar_type() != torch::kFloat ||
            ps[i].device() != dev0 ||
            n_outs[i] > INT_MAX ||
            n_ins[i] > INT_MAX
        ) {
            can_multitensor = false;
            can_uniform = false;
        }
        if (n_outs[i] > 65535 || n_ins[i] > 65535) {
            can_uniform = false;
        }
    }
    if (total_atoms_all > static_cast<int64_t>(INT_MAX) - CST_THREADS) {
        can_uniform = false;
    }

    if (!can_multitensor) {
        for (size_t i = 0; i < count; ++i) {
            StepRef sref = prepare_optional_step_ref(
                step_tensors[i], step_val, ps[i].device(), false
            );
            launch_cst_rmsprop_single_prepared(
                ps[i],
                gs[i],
                vs[i],
                step_tensors[i],
                sref,
                lr,
                alpha,
                eps,
                movement_penalty,
                n_outs[i],
                n_ins[i],
                transport_second,
                parsed_ratios
            );
        }
        return;
    }

    std::vector<StepRef> refs;
    refs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        refs.push_back(prepare_optional_step_ref(step_tensors[i], step_val, dev0, false));
    }

    if (can_uniform) {
        launch_cst_rmsprop_uniform_chunks(
            ps,
            gs,
            vs,
            step_tensors,
            refs,
            lr,
            alpha,
            eps,
            movement_penalty,
            n_outs,
            n_ins,
            transport_second,
            field_ratios,
            dev0
        );
    } else {
        std::vector<double> lrs(count, lr);
        std::vector<double> alphas(count, alpha);
        std::vector<double> epses(count, eps);
        std::vector<double> pens(count, movement_penalty);
        std::vector<std::array<double, 5>> rlist(count, field_ratios);
        launch_cst_rmsprop_hetero_chunks(
            ps,
            gs,
            vs,
            step_tensors,
            refs,
            lrs,
            alphas,
            epses,
            pens,
            n_outs,
            n_ins,
            transport_second,
            rlist,
            dev0
        );
    }
}

}  // namespace split_fourier_update

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_power_pair_step",
        &split_fourier_update::fused_power_pair_step,
        "Fused 2-pass CUDA Split Fourier power-corrected Adam step for a Q/K pair"
    );
    m.def(
        "fused_current_pair_step",
        &split_fourier_update::fused_current_pair_step,
        "Fused 2-pass CUDA Split Fourier current-direction Adam step for a Q/K pair"
    );
    m.def(
        "fused_lambda_reg_step",
        &split_fourier_update::fused_lambda_reg_step,
        "Fused 1-pass CUDA Split Fourier lambda-regularized Adam step for one layer"
    );
    m.def(
        "fused_trust_region_step",
        &split_fourier_update::fused_trust_region_step,
        "Fused 2-pass CUDA Split Fourier trust-region Adam step for one layer"
    );
    m.def(
        "fused_cst_adam_step",
        &split_fourier_update::fused_cst_adam_step,
        "Single-pass fused CUDA CSTAdam / CSTAdamW step with movement penalty, orthonormal tangent-frame mode, and O(1) moment transport",
        py::arg("p"),
        py::arg("g"),
        py::arg("m"),
        py::arg("v"),
        py::arg("step_tensor"),
        py::arg("step_val"),
        py::arg("lr"),
        py::arg("beta1"),
        py::arg("beta2"),
        py::arg("eps"),
        py::arg("movement_penalty"),
        py::arg("amplitude_weight_decay"),
        py::arg("n_out"),
        py::arg("n_in"),
        py::arg("transport_first"),
        py::arg("transport_second"),
        py::arg("field_ratios"),
        py::arg("orthonormal_frame") = false
    );
    m.def(
        "fused_cst_rmsprop_step",
        &split_fourier_update::fused_cst_rmsprop_step,
        "Single-pass fused CUDA CSTRMSprop step with movement penalty and O(1) second-moment transport"
    );
    m.def(
        "fused_cst_adam_foreach_step",
        &split_fourier_update::fused_cst_adam_foreach_step,
        "Batched C++ dispatch of fused_cst_adam_step over a list of Split Fourier tables",
        py::arg("ps"),
        py::arg("gs"),
        py::arg("ms"),
        py::arg("vs"),
        py::arg("step_tensors"),
        py::arg("step_vals"),
        py::arg("lrs"),
        py::arg("beta1s"),
        py::arg("beta2s"),
        py::arg("epses"),
        py::arg("movement_penalties"),
        py::arg("amplitude_weight_decays"),
        py::arg("n_outs"),
        py::arg("n_ins"),
        py::arg("transport_first"),
        py::arg("transport_second"),
        py::arg("field_ratios_list"),
        py::arg("orthonormal_frame") = false
    );
    m.def(
        "fused_cst_rmsprop_foreach_step",
        &split_fourier_update::fused_cst_rmsprop_foreach_step,
        "Batched C++ dispatch of fused_cst_rmsprop_step over a list of Split Fourier tables"
    );
    m.def(
        "fused_cst_adam_foreach_uniform_step",
        &split_fourier_update::fused_cst_adam_foreach_uniform_step,
        "Single-launch 64-table uniform-hyperparam fused CUDA CSTAdam / CSTAdamW step",
        py::arg("ps"),
        py::arg("gs"),
        py::arg("ms"),
        py::arg("vs"),
        py::arg("step_tensors"),
        py::arg("step_val"),
        py::arg("lr"),
        py::arg("beta1"),
        py::arg("beta2"),
        py::arg("eps"),
        py::arg("movement_penalty"),
        py::arg("amplitude_weight_decay"),
        py::arg("n_outs"),
        py::arg("n_ins"),
        py::arg("transport_first"),
        py::arg("transport_second"),
        py::arg("field_ratios"),
        py::arg("orthonormal_frame") = false
    );
    m.def(
        "fused_cst_rmsprop_foreach_uniform_step",
        &split_fourier_update::fused_cst_rmsprop_foreach_uniform_step,
        "Single-launch 64-table uniform-hyperparam fused CUDA CSTRMSprop step"
    );
}
