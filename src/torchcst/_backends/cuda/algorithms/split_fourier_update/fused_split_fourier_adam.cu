// Fused CUDA optimizer kernels for Split Fourier Adam and Trust-Region Adam.
// Supports both float32 and float64 [A, 5] atom tables, zero host syncs,
// zero temporary [A, 5] allocations, and 100% CUDA Graph capturability.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace split_fourier_update {

using torch::Tensor;

constexpr int BLOCK_THREADS = 256;
constexpr int64_t MAX_GRID_X = 2147483647LL;

struct StepRef {
    void* ptr;   // nullptr when host scalar (already incremented in `val`)
    double val;  // incremented step value when kind == 0
    int kind;    // 0: host scalar, 1: CUDA float*, 2: CUDA double*, 3: CUDA int64_t*
};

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

// Exact FP64 bias correction: 1 - beta^t = -expm1(t * log(beta)), safe for beta = 0 and beta = 1 - 1e-9.
__device__ __forceinline__ double bias_correction_fp64(double beta, double t) {
    if (beta == 0.0) {
        return 1.0;
    }
    return -expm1(t * log(beta));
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

inline int checked_grid(int64_t count) {
    const int64_t blocks = (count + BLOCK_THREADS - 1) / BLOCK_THREADS;
    TORCH_CHECK(blocks <= MAX_GRID_X, "work size exceeds CUDA gridDim.x limit");
    return static_cast<int>(blocks);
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
    TORCH_CHECK(mode_id >= 0 && mode_id <= 2, "mode_id must be 0 (tr_wscale), 1 (tr_gain), or 2 (tr_gain_sq)");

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
}
