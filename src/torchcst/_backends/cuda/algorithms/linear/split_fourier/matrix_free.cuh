#pragma once

// Matrix-free bounded-chunk Split Fourier forward and backward CUDA kernels (v3 Turbo).
//
// Operates strictly in the interleaved spectral domain without ever
// materializing W[no, ni], dW[no, ni], full F[A, n], or full H[B, A].
// Uses a 1-warp-per-atom pure-FP32 binary-exponentiation phasor recurrence
// (single lane-0 FP64 turns reduction per atom, zero FP64 inside the loop)
// paired with direct cublasGemmEx Tensor Cores:
//   - FP32_EXACT : CUBLAS_COMPUTE_32F_PEDANTIC (strict IEEE FP32)
//   - TF32       : CUBLAS_COMPUTE_32F_FAST_TF32 (SM80+ TF32 Tensor Cores)
//   - BF16       : CUDA_R_16BF direct basis output & inputs with CUBLAS_COMPUTE_32F
//
// v3 Turbo upgrades:
//   - Rectangular-aware chunk sizing budgeted on (no + ni) (not 2*max(no, ni)),
//     aligned to multiples of 32 for peak cuBLAS Tensor Core tile efficiency on
//     MLP shapes (512x2048, 2048x512, 128x384, 16x8, non-pow2 multiples of 4).
//   - 2 MiB reused H/G scratch buffer keeps B <= 1536 (at C <= 256) in a single
//     microbatch (up to 3x fewer cuBLAS GEMMs per chunk).
//   - Zero-modulo 2D grid-stride amp scaling kernel and __ldg BF16 cast kernel.
//   - 100% CUDA Graph capturable (zero host syncs, zero dynamic allocations inside loops).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "arch_traits.cuh"
#include "hopper_blackwell_mma.cuh"

namespace torchcst::split_fourier {
namespace mf_detail {

constexpr int kWarpsPerBlock = 4;                  // 128 threads = 4 warps = 4 atoms per CTA
constexpr int kMaxChunkBasisPairFloats = 524288;   // <= 2 MiB combined (F_i + F_o), <= 2 MiB (U + V)
constexpr int kMaxHgFloats = 524288;               // <= 2 MiB (FP32) / 1 MiB (BF16) reused H/G scratch
constexpr int64_t kMaxCachedBf16Bytes = 8LL * 1024LL * 1024LL;

inline c10::cuda::CUDAStream wrap_cuda_stream(cudaStream_t stream, c10::DeviceIndex dev) {
    auto cur = c10::cuda::getCurrentCUDAStream(dev);
    if (stream == cur.stream()) {
        return cur;
    }
    if (stream == nullptr) {
        return c10::cuda::getDefaultCUDAStream(dev);
    }
    return c10::cuda::getStreamFromExternal(stream, dev);
}

inline void check_cublas(cublasStatus_t status, const char* op) {
    TORCH_CHECK(
        status == CUBLAS_STATUS_SUCCESS,
        "matrix_free cuBLAS error in ",
        op,
        ": status=",
        static_cast<int>(status));
}

// -----------------------------------------------------------------------------
// Pure-FP32 warp phasor initializer (lane 0 performs ONE FP64 turns reduction
// and 4 sincosf calls; lanes 0..31 build exact exp(i*(base + lane*step)) via
// 5 complex squarings with < 1e-6 phase error even at n = 16384, |c| = 1e5).
// -----------------------------------------------------------------------------

__device__ __forceinline__ void init_warp_phasor(
    float c,
    double inv_speed,
    int n,
    int lane,
    float& init_r,
    float& init_i,
    float& step32_r,
    float& step32_i,
    float& step1024_r,
    float& step1024_i) {
    float b0r = 1.0f, b0i = 0.0f;
    float p1r = 1.0f, p1i = 0.0f;
    float dr = 1.0f, di = 0.0f;
    float bdr = 1.0f, bdi = 0.0f;

    if (lane == 0) {
        const double x0 = static_cast<double>(c) * inv_speed;
        const double step_turns = x0 / static_cast<double>(n);
        const double base_turns = 0.5 * step_turns;
        const double s32_turns = step_turns * 32.0;
        const double s1024_turns = step_turns * 1024.0;

        const float base_red = static_cast<float>((base_turns - rint(base_turns)) * kTwoPi);
        const float step_red = static_cast<float>((step_turns - rint(step_turns)) * kTwoPi);
        const float s32_red = static_cast<float>((s32_turns - rint(s32_turns)) * kTwoPi);
        const float s1024_red = static_cast<float>((s1024_turns - rint(s1024_turns)) * kTwoPi);

        sincosf(base_red, &b0i, &b0r);
        sincosf(step_red, &p1i, &p1r);
        sincosf(s32_red, &di, &dr);
        sincosf(s1024_red, &bdi, &bdr);
    }

    b0r = __shfl_sync(0xffffffffu, b0r, 0);
    b0i = __shfl_sync(0xffffffffu, b0i, 0);
    p1r = __shfl_sync(0xffffffffu, p1r, 0);
    p1i = __shfl_sync(0xffffffffu, p1i, 0);
    step32_r = __shfl_sync(0xffffffffu, dr, 0);
    step32_i = __shfl_sync(0xffffffffu, di, 0);
    step1024_r = __shfl_sync(0xffffffffu, bdr, 0);
    step1024_i = __shfl_sync(0xffffffffu, bdi, 0);

    // 5-bit binary exponentiation across lane = 0..31
    float r = b0r;
    float im = b0i;
    float pr = p1r;
    float pi_ = p1i;

    if (lane & 1) {
        complex_step(r, im, pr, pi_);
    }
    complex_step(pr, pi_, pr, pi_);
    if (lane & 2) {
        complex_step(r, im, pr, pi_);
    }
    complex_step(pr, pi_, pr, pi_);
    if (lane & 4) {
        complex_step(r, im, pr, pi_);
    }
    complex_step(pr, pi_, pr, pi_);
    if (lane & 8) {
        complex_step(r, im, pr, pi_);
    }
    complex_step(pr, pi_, pr, pi_);
    if (lane & 16) {
        complex_step(r, im, pr, pi_);
    }

    init_r = r;
    init_i = im;
}

__device__ __forceinline__ void store_spectral_pair(float* row, int k, float re, float im) {
    reinterpret_cast<float2*>(row)[k] = make_float2(re, im);
}

__device__ __forceinline__ void store_spectral_pair(
    __nv_bfloat16* row, int k, float re, float im) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    reinterpret_cast<__nv_bfloat162*>(row)[k] = __floats2bfloat162_rn(re, im);
#else
    (void)row;
    (void)k;
    (void)re;
    (void)im;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 1: Generate bounded spectral basis chunk F_chunk[c_cur, n]
// 1 warp per atom, pure-FP32 recurrence with direct float2 / bf16x2 stores.
// -----------------------------------------------------------------------------

template <typename ElemT, bool ScaleAmp>
__global__ __launch_bounds__(128, 8) void mf_gen_basis_kernel(
    const float* __restrict__ p,
    ElemT* __restrict__ f_out,
    int c_cur,
    int a0,
    int n,
    int c_col,
    int s_col,
    double inv_speed) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int a_loc = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (a_loc >= c_cur) {
        return;
    }

    const int half_n = n >> 1;
    const int quarter_n = n >> 2;
    ElemT* row = f_out + int64_t(a_loc) * n;

    const float* pa = p + int64_t(a0 + a_loc) * 5;
    const float amp = pa[0];
    if constexpr (ScaleAmp) {
        if (amp == 0.0f) {
            for (int k = lane; k < half_n; k += 32) {
                store_spectral_pair(row, k, 0.0f, 0.0f);
            }
            return;
        }
    }

    float g_lo = 0.0f;
    float g_hi = 0.0f;
    split_fourier_band_gains(pa[s_col], n, g_lo, g_hi);
    if constexpr (ScaleAmp) {
        g_lo *= amp;
        g_hi *= amp;
    }

    float blk_r, blk_i, step32_r, step32_i, step1024_r, step1024_i;
    init_warp_phasor(
        pa[c_col], inv_speed, n, lane, blk_r, blk_i, step32_r, step32_i, step1024_r, step1024_i);

    for (int k0 = 0; k0 < half_n; k0 += 1024) {
        float cr = blk_r;
        float ci = blk_i;
        const int k_limit = min(half_n, k0 + 1024);
        for (int k = k0 + lane; k < k_limit; k += 32) {
            const float g = (k < quarter_n) ? g_lo : g_hi;
            store_spectral_pair(row, k, g * cr, g * ci);
            complex_step(cr, ci, step32_r, step32_i);
        }
        if (k0 + 1024 < half_n) {
            complex_step(blk_r, blk_i, step1024_r, step1024_i);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Fused 1-warp-per-atom contraction of U_chunk[c_cur, no] and
// V_chunk[c_cur, ni] -> grad_p[a0 : a0 + c_cur, 0..4]
//
// Exact d_amp = sum_m U_chunk[a, m] * F_o[a, m] = sum_b H[b, a] * G[b, a]
// (exact even when amp_a == 0, while d_co/d_so/d_ci/d_si are exact 0.0f).
// Handles arbitrary square and rectangular (no, ni) >= 8 divisible by 4.
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(128, 6) void mf_reduce_uv_grad_p_kernel(
    const float* __restrict__ u_chunk,  // [c_cur, no] = sum_b H_chunk^T @ dY_hat
    const float* __restrict__ v_chunk,  // [c_cur, ni] = sum_b G_chunk^T @ X_hat
    const float* __restrict__ p,        // [A, 5]
    float* __restrict__ grad_p,         // [A, 5]
    int c_cur,
    int a0,
    int no,
    int ni,
    double inv_speed_o,
    double inv_speed_i) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int a_loc = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id;
    if (a_loc >= c_cur) {
        return;
    }

    const float* pa = p + int64_t(a0 + a_loc) * 5;
    const float amp = pa[0];
    const float co = pa[1];
    const float so = pa[2];
    const float ci = pa[3];
    const float si = pa[4];
    const bool nonzero_amp = (amp != 0.0f);

    float go_lo, go_hi, dgo_lo, dgo_hi;
    split_fourier_band_gains_and_ds(so, no, go_lo, go_hi, dgo_lo, dgo_hi);

    const int half_no = no >> 1;
    const int quarter_no = no >> 2;
    const float w_scale_o = static_cast<float>((kPi * inv_speed_o) / static_cast<double>(no));
    const float2* u_row = reinterpret_cast<const float2*>(u_chunk + int64_t(a_loc) * no);

    float acc_amp = 0.0f;
    float acc_co = 0.0f;
    float acc_so = 0.0f;
    float acc_ci = 0.0f;
    float acc_si = 0.0f;

    // Output axis sweep: exact d_amp, plus d_co and d_so
    {
        float blk_r, blk_i, step32_r, step32_i, step1024_r, step1024_i;
        init_warp_phasor(
            co, inv_speed_o, no, lane, blk_r, blk_i, step32_r, step32_i, step1024_r, step1024_i);

        for (int k0 = 0; k0 < half_no; k0 += 1024) {
            float cr = blk_r;
            float ci_ = blk_i;
            const int k_limit = min(half_no, k0 + 1024);
            for (int k = k0 + lane; k < k_limit; k += 32) {
                const float2 u = __ldg(u_row + k);
                const bool lo = k < quarter_no;
                const float g = lo ? go_lo : go_hi;
                const float dot_cs = fmaf(cr, u.x, ci_ * u.y);
                acc_amp = fmaf(g, dot_cs, acc_amp);
                if (nonzero_amp) {
                    const float dg = lo ? dgo_lo : dgo_hi;
                    acc_so = fmaf(dg, dot_cs, acc_so);
                    const float w_over_h = static_cast<float>(2 * k + 1) * w_scale_o;
                    acc_co = fmaf(w_over_h * g, fmaf(-ci_, u.x, cr * u.y), acc_co);
                }
                complex_step(cr, ci_, step32_r, step32_i);
            }
            if (k0 + 1024 < half_no) {
                complex_step(blk_r, blk_i, step1024_r, step1024_i);
            }
        }
    }

    // Input axis sweep: d_ci and d_si (uniform skip when amp == 0)
    if (nonzero_amp) {
        float gi_lo, gi_hi, dgi_lo, dgi_hi;
        split_fourier_band_gains_and_ds(si, ni, gi_lo, gi_hi, dgi_lo, dgi_hi);

        const int half_ni = ni >> 1;
        const int quarter_ni = ni >> 2;
        const float w_scale_i = static_cast<float>((kPi * inv_speed_i) / static_cast<double>(ni));
        const float2* v_row = reinterpret_cast<const float2*>(v_chunk + int64_t(a_loc) * ni);

        float blk_r, blk_i, step32_r, step32_i, step1024_r, step1024_i;
        init_warp_phasor(
            ci, inv_speed_i, ni, lane, blk_r, blk_i, step32_r, step32_i, step1024_r, step1024_i);

        for (int k0 = 0; k0 < half_ni; k0 += 1024) {
            float cr = blk_r;
            float ci_ = blk_i;
            const int k_limit = min(half_ni, k0 + 1024);
            for (int k = k0 + lane; k < k_limit; k += 32) {
                const float2 v = __ldg(v_row + k);
                const bool lo = k < quarter_ni;
                const float g = lo ? gi_lo : gi_hi;
                const float dg = lo ? dgi_lo : dgi_hi;
                acc_si = fmaf(dg, fmaf(cr, v.x, ci_ * v.y), acc_si);
                const float w_over_h = static_cast<float>(2 * k + 1) * w_scale_i;
                acc_ci = fmaf(w_over_h * g, fmaf(-ci_, v.x, cr * v.y), acc_ci);
                complex_step(cr, ci_, step32_r, step32_i);
            }
            if (k0 + 1024 < half_ni) {
                complex_step(blk_r, blk_i, step1024_r, step1024_i);
            }
        }
    }

    // Warp-wide butterfly reduction across all 32 lanes
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc_amp += __shfl_xor_sync(0xffffffffu, acc_amp, offset);
        acc_co += __shfl_xor_sync(0xffffffffu, acc_co, offset);
        acc_so += __shfl_xor_sync(0xffffffffu, acc_so, offset);
        acc_ci += __shfl_xor_sync(0xffffffffu, acc_ci, offset);
        acc_si += __shfl_xor_sync(0xffffffffu, acc_si, offset);
    }

    if (lane == 0) {
        float* dst = grad_p + int64_t(a0 + a_loc) * 5;
        dst[0] = acc_amp;
        dst[1] = nonzero_amp ? (amp * acc_co) : 0.0f;
        dst[2] = nonzero_amp ? (amp * acc_so) : 0.0f;
        dst[3] = nonzero_amp ? (amp * acc_ci) : 0.0f;
        dst[4] = nonzero_amp ? (amp * acc_si) : 0.0f;
    }
}

// -----------------------------------------------------------------------------
// Utility kernels: vectorized BF16 cast and zero-modulo 2D column amp scaling
// -----------------------------------------------------------------------------

__global__ void mf_cast_f32_to_bf16_kernel(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t numel) {
    const int64_t idx = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (idx + 1 < numel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const float2 v = __ldg(reinterpret_cast<const float2*>(src + idx));
        *reinterpret_cast<__nv_bfloat162*>(dst + idx) = __floats2bfloat162_rn(v.x, v.y);
#else
        (void)src;
        (void)dst;
#endif
    } else if (idx < numel) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        dst[idx] = __float2bfloat16_rn(__ldg(src + idx));
#endif
    }
}

// 2D zero-modulo in-place column scaling: mat[row, col] *= p[a0 + col, 0]
template <typename ElemT>
__global__ void mf_scale_cols_amp_inplace_kernel(
    ElemT* __restrict__ mat, const float* __restrict__ p, int b_cur, int c_cur, int a0) {
    const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (col >= c_cur) {
        return;
    }
    const float amp = __ldg(p + int64_t(a0 + col) * 5);
    const int row_start = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) +
                          static_cast<int>(threadIdx.y);
    const int row_step = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.y);

    for (int row = row_start; row < b_cur; row += row_step) {
        const int64_t idx = int64_t(row) * c_cur + col;
        if constexpr (std::is_same_v<ElemT, float>) {
            mat[idx] *= amp;
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            mat[idx] = __float2bfloat16_rn(__bfloat162float(mat[idx]) * amp);
#endif
        }
    }
}

// -----------------------------------------------------------------------------
// Host cuBLAS GEMM and launch helpers
// -----------------------------------------------------------------------------

inline void launch_cast_f32_to_bf16(
    const float* src, __nv_bfloat16* dst, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) {
        return;
    }
    const int64_t pairs = (numel + 1) / 2;
    const int block = 256;
    const int grid = static_cast<int>((pairs + block - 1) / block);
    mf_cast_f32_to_bf16_kernel<<<grid, block, 0, stream>>>(src, dst, numel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename ElemT>
inline void launch_scale_cols_amp_inplace(
    ElemT* mat, const float* p, int b_cur, int c_cur, int a0, cudaStream_t stream) {
    const dim3 block(32, 8);
    const int grid_x = (c_cur + 31) / 32;
    const int grid_y = std::min((b_cur + 7) / 8, 32768);
    mf_scale_cols_amp_inplace_kernel<ElemT><<<dim3(grid_x, grid_y), block, 0, stream>>>(
        mat, p, b_cur, c_cur, a0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool ScaleAmp>
inline void launch_gen_basis(
    const float* p_ptr,
    void* f_ptr,
    int c_cur,
    int a0,
    int n,
    int c_col,
    int s_col,
    double inv_speed,
    PrecisionMode prec,
    cudaStream_t stream) {
    const int grid = (c_cur + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const int block = kWarpsPerBlock * 32;
    if (prec == PrecisionMode::BF16) {
        mf_gen_basis_kernel<__nv_bfloat16, ScaleAmp><<<grid, block, 0, stream>>>(
            p_ptr, static_cast<__nv_bfloat16*>(f_ptr), c_cur, a0, n, c_col, s_col, inv_speed);
    } else {
        mf_gen_basis_kernel<float, ScaleAmp><<<grid, block, 0, stream>>>(
            p_ptr, static_cast<float*>(f_ptr), c_cur, a0, n, c_col, s_col, inv_speed);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline cublasComputeType_t gemm_compute_type(PrecisionMode prec) {
    switch (prec) {
        case PrecisionMode::FP32_EXACT:
            return CUBLAS_COMPUTE_32F_PEDANTIC;
        case PrecisionMode::TF32:
            return CUBLAS_COMPUTE_32F_FAST_TF32;
        case PrecisionMode::BF16:
            return CUBLAS_COMPUTE_32F;
    }
    return CUBLAS_COMPUTE_32F_PEDANTIC;
}

inline cudaDataType_t gemm_input_type(PrecisionMode prec) {
    return (prec == PrecisionMode::BF16) ? CUDA_R_16BF : CUDA_R_32F;
}

// Row-major: C[M, N] = A[M, K] @ B[N, K]^T + beta * C[M, N]
// Col-major: C_cm[N, M] = B_cm[K, N]^T @ A_cm[K, M]
inline void gemm_rm_nt(
    cublasHandle_t handle,
    int M,
    int N,
    int K,
    const void* A,
    const void* B,
    void* C,
    cudaDataType_t ab_type,
    cudaDataType_t c_type,
    cublasComputeType_t compute_type,
    float beta,
    const char* tag) {
    const float alpha = 1.0f;
    check_cublas(
        cublasGemmEx(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            B,
            ab_type,
            K,
            A,
            ab_type,
            K,
            &beta,
            C,
            c_type,
            N,
            compute_type,
            CUBLAS_GEMM_DEFAULT),
        tag);
}

// Row-major: C[M, N] = A[M, K] @ B[K, N] + beta * C[M, N]
// Col-major: C_cm[N, M] = B_cm[N, K] @ A_cm[K, M]
inline void gemm_rm_nn(
    cublasHandle_t handle,
    int M,
    int N,
    int K,
    const void* A,
    const void* B,
    void* C,
    cudaDataType_t ab_type,
    cudaDataType_t c_type,
    cublasComputeType_t compute_type,
    float beta,
    const char* tag) {
    const float alpha = 1.0f;
    check_cublas(
        cublasGemmEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            B,
            ab_type,
            N,
            A,
            ab_type,
            K,
            &beta,
            C,
            c_type,
            N,
            compute_type,
            CUBLAS_GEMM_DEFAULT),
        tag);
}

// Row-major: C[M, N] = A[K, M]^T @ B[K, N] + beta * C[M, N]
// Col-major: C_cm[N, M] = B_cm[N, K] @ A_cm[M, K]^T
inline void gemm_rm_tn(
    cublasHandle_t handle,
    int M,
    int N,
    int K,
    const void* A,
    const void* B,
    void* C,
    cudaDataType_t ab_type,
    cudaDataType_t c_type,
    cublasComputeType_t compute_type,
    float beta,
    const char* tag) {
    const float alpha = 1.0f;
    check_cublas(
        cublasGemmEx(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            N,
            M,
            K,
            &alpha,
            B,
            ab_type,
            N,
            A,
            ab_type,
            M,
            &beta,
            C,
            c_type,
            N,
            compute_type,
            CUBLAS_GEMM_DEFAULT),
        tag);
}

// Rectangular-aware chunk sizing budgeted on (no + ni) so combined (F_i + F_o)
// stays <= 2 MiB (<= 1 MiB in BF16) and Tensor Core chunks align to multiples of 32.
inline void choose_chunk_schedule(
    int B, int A, int no, int ni, int& b_micro, int& c_chunk) {
    const int sum_n = std::max(1, no + ni);
    int c_cap = std::max(32, std::min(512, kMaxChunkBasisPairFloats / sum_n));
    c_cap = std::max(32, c_cap & ~31);
    c_chunk = std::min(A, c_cap);
    int b_cap = std::max(64, kMaxHgFloats / std::max(1, c_chunk));
    if (b_cap < B && b_cap >= 64) {
        b_cap &= ~63;
    }
    b_micro = std::min(B, std::max(1, b_cap));
}

}  // namespace mf_detail

// -----------------------------------------------------------------------------
// Public Entry Points
// -----------------------------------------------------------------------------

inline void launch_matrix_free_forward(
    const at::Tensor& x_hat,
    const at::Tensor& p,
    at::Tensor& y_hat,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream) {
    TORCH_CHECK(
        x_hat.is_cuda() && x_hat.is_contiguous() && x_hat.scalar_type() == torch::kFloat32 &&
            x_hat.dim() == 2 && x_hat.size(1) == ni,
        "launch_matrix_free_forward: x_hat must be contiguous CUDA float32 [B, ni]");
    TORCH_CHECK(
        p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kFloat32 &&
            p.dim() == 2 && p.size(1) == 5,
        "launch_matrix_free_forward: p must be contiguous CUDA float32 [A, 5]");
    TORCH_CHECK(
        y_hat.is_cuda() && y_hat.is_contiguous() && y_hat.scalar_type() == torch::kFloat32 &&
            y_hat.dim() == 2 && y_hat.size(0) == x_hat.size(0) && y_hat.size(1) == no,
        "launch_matrix_free_forward: y_hat must be contiguous CUDA float32 [B, no]");
    TORCH_CHECK(no >= 8 && (no % 4 == 0) && ni >= 8 && (ni % 4 == 0),
                "launch_matrix_free_forward: no and ni must be >= 8 and divisible by 4");

    const int B = static_cast<int>(x_hat.size(0));
    const int A = static_cast<int>(p.size(0));
    if (B == 0) {
        return;
    }
    if (A == 0) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            y_hat.data_ptr<float>(), 0, static_cast<size_t>(B) * no * sizeof(float), stream));
        return;
    }

    c10::cuda::CUDAGuard device_guard(x_hat.device());
    c10::cuda::CUDAStreamGuard stream_guard(
        mf_detail::wrap_cuda_stream(stream, x_hat.device().index()));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    int b_micro = 0;
    int c_chunk = 0;
    mf_detail::choose_chunk_schedule(B, A, no, ni, b_micro, c_chunk);

    const bool use_bf16 = (prec == PrecisionMode::BF16);
    const auto elem_dtype = use_bf16 ? torch::kBFloat16 : torch::kFloat32;
    const auto work_opts = x_hat.options().dtype(elem_dtype);
    const cudaDataType_t ab_type = mf_detail::gemm_input_type(prec);
    const cublasComputeType_t compute_type = mf_detail::gemm_compute_type(prec);

    // Strictly bounded transient chunk buffers
    at::Tensor fi_buf = at::empty({c_chunk, ni}, work_opts);
    at::Tensor fo_buf = at::empty({c_chunk, no}, work_opts);
    at::Tensor h_buf = at::empty({b_micro, c_chunk}, work_opts);

    const bool cache_all_x_bf16 =
        use_bf16 && (int64_t(B) * ni * 2 <= mf_detail::kMaxCachedBf16Bytes);
    at::Tensor x_bf16_buf;
    if (use_bf16) {
        x_bf16_buf = at::empty({cache_all_x_bf16 ? B : b_micro, ni}, work_opts);
        if (cache_all_x_bf16) {
            mf_detail::launch_cast_f32_to_bf16(
                x_hat.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(x_bf16_buf.data_ptr()),
                int64_t(B) * ni,
                stream);
        }
    }

    const float* x_ptr = x_hat.data_ptr<float>();
    const float* p_ptr = p.data_ptr<float>();
    float* y_ptr = y_hat.data_ptr<float>();
    void* fi_ptr = fi_buf.data_ptr();
    void* fo_ptr = fo_buf.data_ptr();
    void* h_ptr = h_buf.data_ptr();

    const double inv_speed_i = split_fourier_inv_speed(ni);
    const double inv_speed_o = split_fourier_inv_speed(no);

    // Outer loop over atom chunks: generate F_i and (amp * F_o) ONCE per atom!
    for (int a0 = 0; a0 < A; a0 += c_chunk) {
        const int c_cur = std::min(c_chunk, A - a0);
        const float y_beta = (a0 > 0) ? 1.0f : 0.0f;

        mf_detail::launch_gen_basis</*ScaleAmp=*/false>(
            p_ptr, fi_ptr, c_cur, a0, ni, /*c_col=*/3, /*s_col=*/4, inv_speed_i, prec, stream);
        mf_detail::launch_gen_basis</*ScaleAmp=*/true>(
            p_ptr, fo_ptr, c_cur, a0, no, /*c_col=*/1, /*s_col=*/2, inv_speed_o, prec, stream);

        for (int b0 = 0; b0 < B; b0 += b_micro) {
            const int b_cur = std::min(b_micro, B - b0);
            const void* x_sub = nullptr;
            if (use_bf16) {
                auto* x16 = reinterpret_cast<__nv_bfloat16*>(x_bf16_buf.data_ptr());
                if (cache_all_x_bf16) {
                    x_sub = x16 + int64_t(b0) * ni;
                } else {
                    mf_detail::launch_cast_f32_to_bf16(
                        x_ptr + int64_t(b0) * ni, x16, int64_t(b_cur) * ni, stream);
                    x_sub = x16;
                }
            } else {
                x_sub = x_ptr + int64_t(b0) * ni;
            }
            float* y_sub = y_ptr + int64_t(b0) * no;

            // H_chunk[b_cur, c_cur] = X_hat[b_cur, ni] @ F_i_chunk[c_cur, ni]^T
            mf_detail::gemm_rm_nt(
                handle, b_cur, c_cur, ni, x_sub, fi_ptr, h_ptr, ab_type, ab_type, compute_type,
                0.0f, "fwd_project_in");

            // Y_hat[b_cur, no] (+)= H_chunk[b_cur, c_cur] @ (amp * F_o_chunk)[c_cur, no]
            mf_detail::gemm_rm_nn(
                handle, b_cur, no, c_cur, h_ptr, fo_ptr, y_sub, ab_type, CUDA_R_32F, compute_type,
                y_beta, "fwd_project_out");
        }
    }
}

inline void launch_matrix_free_backward(
    const at::Tensor& x_hat,
    const at::Tensor& dy_hat,
    const at::Tensor& p,
    at::Tensor& dx_hat,
    at::Tensor& grad_p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    PrecisionMode prec,
    cudaStream_t stream) {
    if (!compute_dx && !compute_dp) {
        return;
    }

    TORCH_CHECK(
        x_hat.is_cuda() && x_hat.is_contiguous() && x_hat.scalar_type() == torch::kFloat32 &&
            x_hat.dim() == 2 && x_hat.size(1) == ni,
        "launch_matrix_free_backward: x_hat must be contiguous CUDA float32 [B, ni]");
    TORCH_CHECK(
        dy_hat.is_cuda() && dy_hat.is_contiguous() && dy_hat.scalar_type() == torch::kFloat32 &&
            dy_hat.dim() == 2 && dy_hat.size(0) == x_hat.size(0) && dy_hat.size(1) == no,
        "launch_matrix_free_backward: dy_hat must be contiguous CUDA float32 [B, no]");
    TORCH_CHECK(
        p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kFloat32 &&
            p.dim() == 2 && p.size(1) == 5,
        "launch_matrix_free_backward: p must be contiguous CUDA float32 [A, 5]");
    TORCH_CHECK(no >= 8 && (no % 4 == 0) && ni >= 8 && (ni % 4 == 0),
                "launch_matrix_free_backward: no and ni must be >= 8 and divisible by 4");

    const int B = static_cast<int>(x_hat.size(0));
    const int A = static_cast<int>(p.size(0));

    if (compute_dx) {
        TORCH_CHECK(
            dx_hat.is_cuda() && dx_hat.is_contiguous() &&
                dx_hat.scalar_type() == torch::kFloat32 && dx_hat.dim() == 2 &&
                dx_hat.size(0) == B && dx_hat.size(1) == ni,
            "launch_matrix_free_backward: dx_hat must be contiguous CUDA float32 [B, ni]");
    }
    if (compute_dp) {
        TORCH_CHECK(
            grad_p.is_cuda() && grad_p.is_contiguous() &&
                grad_p.scalar_type() == torch::kFloat32 && grad_p.dim() == 2 &&
                grad_p.size(0) == A && grad_p.size(1) == 5,
            "launch_matrix_free_backward: grad_p must be contiguous CUDA float32 [A, 5]");
    }

    if (B == 0) {
        if (compute_dp && A > 0) {
            C10_CUDA_CHECK(cudaMemsetAsync(
                grad_p.data_ptr<float>(), 0, static_cast<size_t>(A) * 5 * sizeof(float), stream));
        }
        return;
    }
    if (A == 0) {
        if (compute_dx) {
            C10_CUDA_CHECK(cudaMemsetAsync(
                dx_hat.data_ptr<float>(), 0, static_cast<size_t>(B) * ni * sizeof(float), stream));
        }
        return;
    }

    c10::cuda::CUDAGuard device_guard(x_hat.device());
    c10::cuda::CUDAStreamGuard stream_guard(
        mf_detail::wrap_cuda_stream(stream, x_hat.device().index()));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    int b_micro = 0;
    int c_chunk = 0;
    mf_detail::choose_chunk_schedule(B, A, no, ni, b_micro, c_chunk);

    const bool use_bf16 = (prec == PrecisionMode::BF16);
    const auto elem_dtype = use_bf16 ? torch::kBFloat16 : torch::kFloat32;
    const auto f32_opts = x_hat.options().dtype(torch::kFloat32);
    const auto work_opts = x_hat.options().dtype(elem_dtype);
    const cudaDataType_t ab_type = mf_detail::gemm_input_type(prec);
    const cublasComputeType_t compute_type = mf_detail::gemm_compute_type(prec);

    // Bounded chunk buffers: F_i, F_o, ONE reused H/G scratch, plus U/V when compute_dp
    at::Tensor fi_buf = at::empty({c_chunk, ni}, work_opts);
    at::Tensor fo_buf = at::empty({c_chunk, no}, work_opts);
    at::Tensor hg_buf = at::empty({b_micro, c_chunk}, work_opts);
    at::Tensor u_buf = compute_dp ? at::empty({c_chunk, no}, f32_opts) : at::Tensor();
    at::Tensor v_buf = compute_dp ? at::empty({c_chunk, ni}, f32_opts) : at::Tensor();

    const int64_t bf16_total_bytes =
        int64_t(B) * (no + (compute_dp ? ni : 0)) * 2;
    const bool cache_all_bf16 = use_bf16 && (bf16_total_bytes <= mf_detail::kMaxCachedBf16Bytes);
    at::Tensor dy_bf16_buf;
    at::Tensor x_bf16_buf;
    if (use_bf16) {
        dy_bf16_buf = at::empty({cache_all_bf16 ? B : b_micro, no}, work_opts);
        if (cache_all_bf16) {
            mf_detail::launch_cast_f32_to_bf16(
                dy_hat.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(dy_bf16_buf.data_ptr()),
                int64_t(B) * no,
                stream);
        }
        if (compute_dp) {
            x_bf16_buf = at::empty({cache_all_bf16 ? B : b_micro, ni}, work_opts);
            if (cache_all_bf16) {
                mf_detail::launch_cast_f32_to_bf16(
                    x_hat.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(x_bf16_buf.data_ptr()),
                    int64_t(B) * ni,
                    stream);
            }
        }
    }

    const float* x_ptr = x_hat.data_ptr<float>();
    const float* dy_ptr = dy_hat.data_ptr<float>();
    const float* p_ptr = p.data_ptr<float>();
    float* dx_ptr = compute_dx ? dx_hat.data_ptr<float>() : nullptr;
    float* gp_ptr = compute_dp ? grad_p.data_ptr<float>() : nullptr;
    void* fi_ptr = fi_buf.data_ptr();
    void* fo_ptr = fo_buf.data_ptr();
    void* hg_ptr = hg_buf.data_ptr();
    float* u_ptr = compute_dp ? u_buf.data_ptr<float>() : nullptr;
    float* v_ptr = compute_dp ? v_buf.data_ptr<float>() : nullptr;

    const double inv_speed_i = split_fourier_inv_speed(ni);
    const double inv_speed_o = split_fourier_inv_speed(no);

    // Outer loop over atom chunks: generate basis ONCE per atom, accumulate U/V across B_micro,
    // and run ONE warp-per-atom grad_p reduction per chunk with ZERO grad_p atomics!
    for (int a0 = 0; a0 < A; a0 += c_chunk) {
        const int c_cur = std::min(c_chunk, A - a0);
        const float dx_beta = (a0 > 0) ? 1.0f : 0.0f;

        // Output basis F_o_chunk[c_cur, no] is always unscaled
        mf_detail::launch_gen_basis</*ScaleAmp=*/false>(
            p_ptr, fo_ptr, c_cur, a0, no, /*c_col=*/1, /*s_col=*/2, inv_speed_o, prec, stream);

        // Input basis F_i_chunk[c_cur, ni]: fuse amp directly if only compute_dx!
        if (!compute_dp) {
            mf_detail::launch_gen_basis</*ScaleAmp=*/true>(
                p_ptr, fi_ptr, c_cur, a0, ni, /*c_col=*/3, /*s_col=*/4, inv_speed_i, prec, stream);
        } else {
            mf_detail::launch_gen_basis</*ScaleAmp=*/false>(
                p_ptr, fi_ptr, c_cur, a0, ni, /*c_col=*/3, /*s_col=*/4, inv_speed_i, prec, stream);
        }

        for (int b0 = 0; b0 < B; b0 += b_micro) {
            const int b_cur = std::min(b_micro, B - b0);
            const float uv_beta = (b0 > 0) ? 1.0f : 0.0f;

            const void* dy_sub = nullptr;
            const void* x_sub = nullptr;
            if (use_bf16) {
                auto* dy16 = reinterpret_cast<__nv_bfloat16*>(dy_bf16_buf.data_ptr());
                if (cache_all_bf16) {
                    dy_sub = dy16 + int64_t(b0) * no;
                } else {
                    mf_detail::launch_cast_f32_to_bf16(
                        dy_ptr + int64_t(b0) * no, dy16, int64_t(b_cur) * no, stream);
                    dy_sub = dy16;
                }
                if (compute_dp) {
                    auto* x16 = reinterpret_cast<__nv_bfloat16*>(x_bf16_buf.data_ptr());
                    if (cache_all_bf16) {
                        x_sub = x16 + int64_t(b0) * ni;
                    } else {
                        mf_detail::launch_cast_f32_to_bf16(
                            x_ptr + int64_t(b0) * ni, x16, int64_t(b_cur) * ni, stream);
                        x_sub = x16;
                    }
                }
            } else {
                dy_sub = dy_ptr + int64_t(b0) * no;
                x_sub = compute_dp ? (x_ptr + int64_t(b0) * ni) : nullptr;
            }

            // 1. G_chunk[b_cur, c_cur] = dY_hat[b_cur, no] @ F_o_chunk[c_cur, no]^T
            mf_detail::gemm_rm_nt(
                handle, b_cur, c_cur, no, dy_sub, fo_ptr, hg_ptr, ab_type, ab_type, compute_type,
                0.0f, "bwd_G");

            // 2. V_chunk[c_cur, ni] (+)= G_chunk^T @ X_hat (unscaled G_chunk!)
            if (compute_dp) {
                mf_detail::gemm_rm_tn(
                    handle, c_cur, ni, b_cur, hg_ptr, x_sub, v_ptr, ab_type, CUDA_R_32F,
                    compute_type, uv_beta, "bwd_V");
            }

            // 3. dX_hat[b_cur, ni] (+)= (G_chunk * amp) @ F_i_chunk
            if (compute_dx) {
                if (compute_dp) {
                    // Scale G_chunk in-place by amp before overwriting hg_buf with H_chunk
                    if (use_bf16) {
                        mf_detail::launch_scale_cols_amp_inplace(
                            reinterpret_cast<__nv_bfloat16*>(hg_ptr), p_ptr, b_cur, c_cur, a0,
                            stream);
                    } else {
                        mf_detail::launch_scale_cols_amp_inplace(
                            static_cast<float*>(hg_ptr), p_ptr, b_cur, c_cur, a0, stream);
                    }
                }
                float* dx_sub = dx_ptr + int64_t(b0) * ni;
                mf_detail::gemm_rm_nn(
                    handle, b_cur, ni, c_cur, hg_ptr, fi_ptr, dx_sub, ab_type, CUDA_R_32F,
                    compute_type, dx_beta, "bwd_dX");
            }

            // 4. Reuse hg_buf for H_chunk = X_hat @ F_i_chunk^T, then U_chunk (+)= H_chunk^T @ dY
            if (compute_dp) {
                mf_detail::gemm_rm_nt(
                    handle, b_cur, c_cur, ni, x_sub, fi_ptr, hg_ptr, ab_type, ab_type,
                    compute_type, 0.0f, "bwd_H");
                mf_detail::gemm_rm_tn(
                    handle, c_cur, no, b_cur, hg_ptr, dy_sub, u_ptr, ab_type, CUDA_R_32F,
                    compute_type, uv_beta, "bwd_U");
            }
        }

        // 5. Fused 1-warp-per-atom contraction of U_chunk and V_chunk -> grad_p[a0:a0+c_cur]
        if (compute_dp) {
            const int grid = (c_cur + mf_detail::kWarpsPerBlock - 1) / mf_detail::kWarpsPerBlock;
            const int block = mf_detail::kWarpsPerBlock * 32;
            mf_detail::mf_reduce_uv_grad_p_kernel<<<grid, block, 0, stream>>>(
                u_ptr, v_ptr, p_ptr, gp_ptr, c_cur, a0, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
}

}  // namespace torchcst::split_fourier
