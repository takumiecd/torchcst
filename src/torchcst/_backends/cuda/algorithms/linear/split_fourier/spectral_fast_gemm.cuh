#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>

#include "arch_traits.cuh"

namespace torchcst {
namespace split_fourier {

// =============================================================================
// High-Throughput Spectral Weight Forward & Backward via Pure-FP32 Warp Factor
// Generation + Native cuBLAS Tensor Core GEMM (cublasGemmEx)
// =============================================================================
// Architecture goals:
//   1. Eliminate FP64 bottlenecks on 1:64-FP64 GPUs (RTX 3070/3090/4090/PRO 6000):
//      - Lane 0 computes exact FP64 turn reduction ONCE per atom (3 FP64 ops
//        amortized across 32 lanes * all M frequencies).
//      - Double-float (tau_hi, tau_lo) + 1 FP32 sincosf per lane + pure FP32
//        FMA complex recurrence across k += 32 gives < 1e-6 phase error even at
//        |c| = 1e6 and n up to 4096+, with ZERO FP64 inside any frequency loop.
//   2. Direct cublasGemmEx with native Tensor Cores and FP32 accumulation:
//      - FP32_EXACT: CUBLAS_COMPUTE_32F_PEDANTIC (strict IEEE FP32, no TF32)
//      - TF32:       CUBLAS_COMPUTE_32F_FAST_TF32 (native TF32 Tensor Cores)
//      - BF16:       CUDA_R_16BF A/B -> CUDA_R_32F C (or CUDA_R_16BF C) with
//                    CUBLAS_COMPUTE_32F (zero BF16->FP32 output cast kernel!)
//   3. Chunked atom streaming caps transient memory while running in a single
//      pass for typical shapes (n <= 512, A <= 4096).
//   4. Zero atomics, zero host syncs -> 100% deterministic & CUDA-Graph safe.
// =============================================================================

namespace spectral_fast_detail {

// -----------------------------------------------------------------------------
// Stream alignment helper (no-op when stream already matches ATen current stream)
// -----------------------------------------------------------------------------
struct ScopedStreamBind {
    std::optional<at::cuda::CUDAStreamGuard> guard;
    ScopedStreamBind(c10::DeviceIndex dev_idx, cudaStream_t stream) {
        auto cur = at::cuda::getCurrentCUDAStream(dev_idx);
        if (stream != cur.stream()) {
            auto target = (stream == nullptr)
                ? at::cuda::getDefaultCUDAStream(dev_idx)
                : at::cuda::getStreamFromExternal(stream, dev_idx);
            guard.emplace(target);
        }
    }
};

// -----------------------------------------------------------------------------
// Lane-0 once-per-atom FP64 turn reduction -> warp-broadcast double-float &
// 32-bin complex step (zero FP64 in any frequency loop!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void warp_prepare_axis_phase(
    float c,
    double inv_speed,
    int n,
    int lane,
    float& tau_hi,
    float& tau_lo,
    float& step32_cos,
    float& step32_sin) {
    if (lane == 0) {
        double x0 = static_cast<double>(c) * inv_speed;
        double raw_tau = x0 / (2.0 * static_cast<double>(n));
        // Exact modulo-1 turn in [-0.5, 0.5] in FP64:
        //   (2*k + 1) * pi / n * x0 == 2*pi * (2*k + 1) * raw_tau
        //                           == 2*pi * (2*k + 1) * tau (mod 2*pi)
        double tau = raw_tau - rint(raw_tau);
        tau_hi = static_cast<float>(tau);
        tau_lo = static_cast<float>(tau - static_cast<double>(tau_hi));

        // 32-frequency complex step: delta_turns = 2 * 32 * tau = 64 * tau.
        double step32_turns = 64.0 * tau;
        float step32_ang = static_cast<float>((step32_turns - rint(step32_turns)) * kTwoPi);
        sincosf(step32_ang, &step32_sin, &step32_cos);
    }
    tau_hi = __shfl_sync(0xFFFFFFFFu, tau_hi, 0);
    tau_lo = __shfl_sync(0xFFFFFFFFu, tau_lo, 0);
    step32_cos = __shfl_sync(0xFFFFFFFFu, step32_cos, 0);
    step32_sin = __shfl_sync(0xFFFFFFFFu, step32_sin, 0);
}

// Compute initial lane phasor at k = lane using Dekker double-float reduction
// in pure FP32 (accurate to ~1 ULP for all lane in [0, 31], zero FP64).
__device__ __forceinline__ void lane_init_phasor(
    int lane, float tau_hi, float tau_lo, float& cr, float& ci) {
    float odd = static_cast<float>(2 * lane + 1);
    float t_hi = odd * tau_hi;
    float t_rem = fmaf(odd, tau_hi, -t_hi) + odd * tau_lo;
    float t_red = (t_hi - rintf(t_hi)) + t_rem;
    sincosf(t_red * static_cast<float>(kTwoPi), &ci, &cr);
}

// Coalesced vectorized pair store helper for float / __nv_bfloat16.
template <typename OutT>
__device__ __forceinline__ void store_spectral_pair(
    OutT* __restrict__ row_ptr, int k, float v0, float v1);

template <>
__device__ __forceinline__ void store_spectral_pair<float>(
    float* __restrict__ row_ptr, int k, float v0, float v1) {
    reinterpret_cast<float2*>(row_ptr)[k] = make_float2(v0, v1);
}

template <>
__device__ __forceinline__ void store_spectral_pair<__nv_bfloat16>(
    __nv_bfloat16* __restrict__ row_ptr, int k, float v0, float v1) {
    reinterpret_cast<__nv_bfloat162*>(row_ptr)[k] = __floats2bfloat162_rn(v0, v1);
}

// Warp-level single-axis spectral basis writer for one atom.
template <typename OutT>
__device__ __forceinline__ void warp_write_axis_basis(
    float c,
    float s,
    float amp_scale,
    int n,
    double inv_speed,
    int lane,
    OutT* __restrict__ out_row) {
    float tau_hi = 0.0f, tau_lo = 0.0f;
    float step32_cos = 1.0f, step32_sin = 0.0f;
    warp_prepare_axis_phase(c, inv_speed, n, lane, tau_hi, tau_lo, step32_cos, step32_sin);

    float g_lo = 0.0f, g_hi = 0.0f;
    if (lane == 0) {
        split_fourier_band_gains(s, n, g_lo, g_hi);
        g_lo *= amp_scale;
        g_hi *= amp_scale;
    }
    g_lo = __shfl_sync(0xFFFFFFFFu, g_lo, 0);
    g_hi = __shfl_sync(0xFFFFFFFFu, g_hi, 0);

    const int M = n >> 1;
    const int Q = n >> 2;
    if (lane < M) {
        float cr, ci;
        lane_init_phasor(lane, tau_hi, tau_lo, cr, ci);
        for (int k = lane; k < M; k += 32) {
            float g = (k < Q) ? g_lo : g_hi;
            store_spectral_pair<OutT>(out_row, k, g * cr, g * ci);
            if (k + 32 < M) {
                complex_step(cr, ci, step32_cos, step32_sin);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1. Standalone Single-Axis Factor Generator Kernel (1 warp per atom)
// -----------------------------------------------------------------------------
template <typename OutT, bool ScaleAmp, int WarpsPerBlock = 4>
__global__ void generate_spectral_basis_chunk_kernel(
    const float* __restrict__ p,
    OutT* __restrict__ out,
    int a0,
    int C,
    int n,
    int c_col,
    int s_col,
    double inv_speed) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_a = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp_id;
    if (local_a >= C) return;

    const int global_a = a0 + local_a;
    float amp = 1.0f, c_val = 0.0f, s_val = 0.0f;
    if (lane == 0) {
        const float* pa = p + static_cast<int64_t>(global_a) * 5;
        if constexpr (ScaleAmp) {
            amp = pa[0];
        }
        c_val = pa[c_col];
        s_val = pa[s_col];
    }
    OutT* out_row = out + static_cast<int64_t>(local_a) * n;
    warp_write_axis_basis<OutT>(c_val, s_val, amp, n, inv_speed, lane, out_row);
}

// -----------------------------------------------------------------------------
// 2. Fused Dual-Axis Factor Generator Kernel (1 warp per atom, reads p ONCE)
// Generates F_o[C, no] (optionally scaled by amp) and F_i[C, ni] in one launch.
// -----------------------------------------------------------------------------
template <typename OutT, bool ScaleAmpO, int WarpsPerBlock = 4>
__global__ void generate_spectral_basis_pair_kernel(
    const float* __restrict__ p,
    OutT* __restrict__ f_o,
    OutT* __restrict__ f_i,
    int a0,
    int C,
    int no,
    int ni,
    double inv_speed_o,
    double inv_speed_i) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_a = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp_id;
    if (local_a >= C) return;

    const int global_a = a0 + local_a;
    float amp = 1.0f, co = 0.0f, so = 0.0f, ci = 0.0f, si = 0.0f;
    if (lane == 0) {
        const float* pa = p + static_cast<int64_t>(global_a) * 5;
        if constexpr (ScaleAmpO) {
            amp = pa[0];
        }
        co = pa[1];
        so = pa[2];
        ci = pa[3];
        si = pa[4];
    }

    warp_write_axis_basis<OutT>(
        co, so, amp, no, inv_speed_o, lane, f_o + static_cast<int64_t>(local_a) * no);
    warp_write_axis_basis<OutT>(
        ci, si, 1.0f, ni, inv_speed_i, lane, f_i + static_cast<int64_t>(local_a) * ni);
}

// -----------------------------------------------------------------------------
// 3. Fused 1-Warp-Per-Atom Backward Reduction Kernel (Zero Atomics, Zero FP64 in loop)
// Given U_o[C, no] = F_i @ dW_hat^T and V_i[C, ni] = F_o @ dW_hat (both FP32),
// regenerates pure-FP32 phasors in registers and reduces all 5 parameter grads.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void warp_reduce_axis_grad(
    float c,
    float s,
    int n,
    double inv_speed,
    float freq_scale,
    const float* __restrict__ vec_row,
    int lane,
    float& R_lo,
    float& R_hi,
    float& Q_lo,
    float& Q_hi,
    float& g_lo,
    float& g_hi,
    float& dg_lo,
    float& dg_hi) {
    float tau_hi = 0.0f, tau_lo = 0.0f;
    float step32_cos = 1.0f, step32_sin = 0.0f;
    warp_prepare_axis_phase(c, inv_speed, n, lane, tau_hi, tau_lo, step32_cos, step32_sin);

    if (lane == 0) {
        split_fourier_band_gains_and_ds(s, n, g_lo, g_hi, dg_lo, dg_hi);
    }

    const int M = n >> 1;
    const int Q = n >> 2;
    float r_lo = 0.0f, r_hi = 0.0f, q_lo = 0.0f, q_hi = 0.0f;

    if (lane < M) {
        float cr, ci;
        lane_init_phasor(lane, tau_hi, tau_lo, cr, ci);
        const float2* __restrict__ v2 = reinterpret_cast<const float2*>(vec_row);
        for (int k = lane; k < M; k += 32) {
            float2 u = v2[k];
            // dot   = u_re * cos(theta) + u_im * sin(theta)
            // cross = u_im * cos(theta) - u_re * sin(theta) = d/dtheta (dot)
            float dot = fmaf(u.x, cr, u.y * ci);
            float cross = fmaf(u.y, cr, -u.x * ci);
            float fk = static_cast<float>(2 * k + 1);
            if (k < Q) {
                r_lo += dot;
                q_lo = fmaf(fk, cross, q_lo);
            } else {
                r_hi += dot;
                q_hi = fmaf(fk, cross, q_hi);
            }
            if (k + 32 < M) {
                complex_step(cr, ci, step32_cos, step32_sin);
            }
        }
    }

    // Fixed-order deterministic warp tree reduction.
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        r_lo += __shfl_down_sync(0xFFFFFFFFu, r_lo, offset);
        r_hi += __shfl_down_sync(0xFFFFFFFFu, r_hi, offset);
        q_lo += __shfl_down_sync(0xFFFFFFFFu, q_lo, offset);
        q_hi += __shfl_down_sync(0xFFFFFFFFu, q_hi, offset);
    }

    if (lane == 0) {
        R_lo = r_lo;
        R_hi = r_hi;
        Q_lo = freq_scale * q_lo;
        Q_hi = freq_scale * q_hi;
    }
}

template <int WarpsPerBlock = 4>
__global__ void spectral_fast_bwd_reduce_kernel(
    const float* __restrict__ p,
    const float* __restrict__ u_o,
    const float* __restrict__ v_i,
    float* __restrict__ grad_p,
    int a0,
    int C,
    int no,
    int ni,
    double inv_speed_o,
    double inv_speed_i,
    float freq_scale_o,
    float freq_scale_i) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int local_a = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp_id;
    if (local_a >= C) return;

    const int global_a = a0 + local_a;
    float amp = 0.0f, co = 0.0f, so = 0.0f, ci = 0.0f, si = 0.0f;
    if (lane == 0) {
        const float* pa = p + static_cast<int64_t>(global_a) * 5;
        amp = pa[0];
        co = pa[1];
        so = pa[2];
        ci = pa[3];
        si = pa[4];
    }

    float R_lo_o = 0.0f, R_hi_o = 0.0f, Q_lo_o = 0.0f, Q_hi_o = 0.0f;
    float g_lo_o = 0.0f, g_hi_o = 0.0f, dg_lo_o = 0.0f, dg_hi_o = 0.0f;
    warp_reduce_axis_grad(
        co, so, no, inv_speed_o, freq_scale_o,
        u_o + static_cast<int64_t>(local_a) * no,
        lane,
        R_lo_o, R_hi_o, Q_lo_o, Q_hi_o,
        g_lo_o, g_hi_o, dg_lo_o, dg_hi_o);

    float R_lo_i = 0.0f, R_hi_i = 0.0f, Q_lo_i = 0.0f, Q_hi_i = 0.0f;
    float g_lo_i = 0.0f, g_hi_i = 0.0f, dg_lo_i = 0.0f, dg_hi_i = 0.0f;
    warp_reduce_axis_grad(
        ci, si, ni, inv_speed_i, freq_scale_i,
        v_i + static_cast<int64_t>(local_a) * ni,
        lane,
        R_lo_i, R_hi_i, Q_lo_i, Q_hi_i,
        g_lo_i, g_hi_i, dg_lo_i, dg_hi_i);

    if (lane == 0) {
        // Exact gradients (handles amp == 0 cleanly: da remains exact, d_{c,s} == 0).
        float da = fmaf(g_lo_o, R_lo_o, g_hi_o * R_hi_o);
        float d_co = amp * fmaf(g_lo_o, Q_lo_o, g_hi_o * Q_hi_o);
        float d_so = amp * fmaf(dg_lo_o, R_lo_o, dg_hi_o * R_hi_o);
        float d_ci = amp * fmaf(g_lo_i, Q_lo_i, g_hi_i * Q_hi_i);
        float d_si = amp * fmaf(dg_lo_i, R_lo_i, dg_hi_i * R_hi_i);

        float* gp = grad_p + static_cast<int64_t>(global_a) * 5;
        gp[0] = da;
        gp[1] = d_co;
        gp[2] = d_so;
        gp[3] = d_ci;
        gp[4] = d_si;
    }
}

inline int choose_atom_chunk(int atoms, int no, int ni) {
    int max_n = std::max(no, ni);
    int cap = std::max(128, (2 * 1024 * 1024) / max_n);
    return std::min(atoms, cap);
}

}  // namespace spectral_fast_detail

using spectral_fast_detail::generate_spectral_basis_chunk_kernel;
using spectral_fast_detail::generate_spectral_basis_pair_kernel;
using spectral_fast_detail::spectral_fast_bwd_reduce_kernel;

// =============================================================================
// Direct cublasGemmEx Wrappers (Row-Major Interface -> Column-Major cuBLAS)
// =============================================================================
// Computes row-major:
//   C[M, N] = alpha * opA(A)[M, K] @ opB(B)[K, N] + beta * C[M, N]
// where:
//   - If trans_a == false: A is row-major [M, K] with leading dim lda >= K
//   - If trans_a == true:  A is row-major [K, M] with leading dim lda >= M
//   - If trans_b == false: B is row-major [K, N] with leading dim ldb >= N
//   - If trans_b == true:  B is row-major [N, K] with leading dim ldb >= K
//   - C is row-major [M, N] with leading dim ldc >= N
// Supports mixed BF16 inputs directly into FP32 OR BF16 output without casts!
inline void cublas_gemm_ex_raw(
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    const void* A_ptr,
    int lda,
    const void* B_ptr,
    int ldb,
    void* C_ptr,
    int ldc,
    PrecisionMode prec,
    cudaDataType_t c_type,
    float alpha,
    float beta,
    c10::DeviceIndex dev_idx,
    cudaStream_t stream) {
    if (M == 0 || N == 0) {
        return;
    }
    if (K == 0) {
        if (beta == 0.0f) {
            size_t elem_bytes = (c_type == CUDA_R_16BF) ? 2u : 4u;
            TORCH_CHECK(ldc == N, "zero-K memset requires contiguous C");
            C10_CUDA_CHECK(cudaMemsetAsync(
                C_ptr, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * elem_bytes, stream));
        }
        return;
    }

    spectral_fast_detail::ScopedStreamBind bind(dev_idx, stream);
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();

    cudaDataType_t ab_type = CUDA_R_32F;
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;

    if (prec == PrecisionMode::FP32_EXACT) {
        ab_type = CUDA_R_32F;
        compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
        algo = CUBLAS_GEMM_DEFAULT;
    } else if (prec == PrecisionMode::TF32) {
        ab_type = CUDA_R_32F;
        compute_type = CUBLAS_COMPUTE_32F_FAST_TF32;
        algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    } else {
        // PrecisionMode::BF16: native BF16 Tensor Cores with FP32 accumulation.
        ab_type = CUDA_R_16BF;
        compute_type = CUBLAS_COMPUTE_32F;
        algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    }

    // Row-major C = opA(A) @ opB(B)  <==>  Col-major C^T = opB(B)^T @ opA(A)^T.
    cublasOperation_t op_b_col = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a_col = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasStatus_t status = cublasGemmEx(
        handle,
        op_b_col,
        op_a_col,
        N,
        M,
        K,
        &alpha,
        B_ptr,
        ab_type,
        ldb,
        A_ptr,
        ab_type,
        lda,
        &beta,
        C_ptr,
        c_type,
        ldc,
        compute_type,
        algo);
    TORCH_CHECK(
        status == CUBLAS_STATUS_SUCCESS,
        "cublasGemmEx failed with status ",
        static_cast<int>(status),
        " (M=", M, ", N=", N, ", K=", K,
        ", trans_a=", trans_a, ", trans_b=", trans_b,
        ", lda=", lda, ", ldb=", ldb, ", ldc=", ldc,
        ", prec=", static_cast<int>(prec), ")");
}

// Convenience wrapper always targeting FP32 output C[M, N].
inline void cublas_gemm_ex_f32_out(
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    const void* A_ptr,
    int lda,
    const void* B_ptr,
    int ldb,
    float* C_ptr,
    int ldc,
    PrecisionMode prec,
    float alpha,
    float beta,
    c10::DeviceIndex dev_idx,
    cudaStream_t stream) {
    cublas_gemm_ex_raw(
        trans_a, trans_b, M, N, K,
        A_ptr, lda, B_ptr, ldb,
        C_ptr, ldc,
        prec, CUDA_R_32F,
        alpha, beta, dev_idx, stream);
}

// =============================================================================
// Public Fast Forward & Backward Entry Points
// =============================================================================

// Computes W_hat[no, ni] = sum_{a=0}^{A-1} amp_a * F_o_hat[a] @ F_i_hat[a]^T
// directly into contiguous FP32 w_hat (overwrites w_hat via beta=0 on chunk 0).
inline void launch_spectral_fast_forward(
    const at::Tensor& p,
    at::Tensor& w_hat,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream) {
    TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.dim() == 2 && p.size(1) == 5 &&
                p.scalar_type() == at::kFloat,
                "launch_spectral_fast_forward requires contiguous FP32 p[A, 5]");
    TORCH_CHECK(w_hat.is_cuda() && w_hat.is_contiguous() && w_hat.dim() == 2 &&
                w_hat.size(0) == no && w_hat.size(1) == ni &&
                w_hat.scalar_type() == at::kFloat,
                "launch_spectral_fast_forward requires contiguous FP32 w_hat[no, ni]");

    const int atoms = static_cast<int>(p.size(0));
    if (atoms == 0) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            w_hat.data_ptr<float>(),
            0,
            static_cast<size_t>(no) * static_cast<size_t>(ni) * sizeof(float),
            stream));
        return;
    }

    const c10::DeviceIndex dev_idx = p.device().index();
    const double inv_speed_o = split_fourier_inv_speed(no);
    const double inv_speed_i = split_fourier_inv_speed(ni);
    const int chunk_cap = spectral_fast_detail::choose_atom_chunk(atoms, no, ni);
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    auto factor_opts = p.options().dtype(is_bf16 ? at::kBFloat16 : at::kFloat);

    at::Tensor f_o = at::empty({chunk_cap, no}, factor_opts);
    at::Tensor f_i = at::empty({chunk_cap, ni}, factor_opts);

    const float* p_ptr = p.data_ptr<float>();
    float* w_hat_ptr = w_hat.data_ptr<float>();

    for (int a0 = 0; a0 < atoms; a0 += chunk_cap) {
        const int cur_c = std::min(chunk_cap, atoms - a0);
        constexpr int kWarpsPerBlock = 4;
        const unsigned int blocks = static_cast<unsigned int>((cur_c + kWarpsPerBlock - 1) / kWarpsPerBlock);

        if (is_bf16) {
            auto* fo_ptr = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
            auto* fi_ptr = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            spectral_fast_detail::generate_spectral_basis_pair_kernel<__nv_bfloat16, true, kWarpsPerBlock>
                <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_ptr, fi_ptr, a0, cur_c, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            // W_hat[no, ni] = F_o[cur_c, no]^T @ F_i[cur_c, ni] + beta * W_hat
            cublas_gemm_ex_f32_out(
                /*trans_a=*/true,
                /*trans_b=*/false,
                /*M=*/no,
                /*N=*/ni,
                /*K=*/cur_c,
                /*A_ptr=*/fo_ptr,
                /*lda=*/no,
                /*B_ptr=*/fi_ptr,
                /*ldb=*/ni,
                /*C_ptr=*/w_hat_ptr,
                /*ldc=*/ni,
                prec,
                /*alpha=*/1.0f,
                /*beta=*/(a0 == 0) ? 0.0f : 1.0f,
                dev_idx,
                stream);
        } else {
            float* fo_ptr = f_o.data_ptr<float>();
            float* fi_ptr = f_i.data_ptr<float>();
            spectral_fast_detail::generate_spectral_basis_pair_kernel<float, true, kWarpsPerBlock>
                <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_ptr, fi_ptr, a0, cur_c, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            cublas_gemm_ex_f32_out(
                /*trans_a=*/true,
                /*trans_b=*/false,
                /*M=*/no,
                /*N=*/ni,
                /*K=*/cur_c,
                /*A_ptr=*/fo_ptr,
                /*lda=*/no,
                /*B_ptr=*/fi_ptr,
                /*ldb=*/ni,
                /*C_ptr=*/w_hat_ptr,
                /*ldc=*/ni,
                prec,
                /*alpha=*/1.0f,
                /*beta=*/(a0 == 0) ? 0.0f : 1.0f,
                dev_idx,
                stream);
        }
    }
}

// Computes exact atom gradients grad_p[A, 5] given spectral cotangent dW_hat[no, ni].
// Overwrites all A rows of grad_p directly (no pre-zeroing required).
inline void launch_spectral_fast_backward(
    const at::Tensor& p,
    const at::Tensor& dw_hat,
    at::Tensor& grad_p,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream) {
    TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.dim() == 2 && p.size(1) == 5 &&
                p.scalar_type() == at::kFloat,
                "launch_spectral_fast_backward requires contiguous FP32 p[A, 5]");
    TORCH_CHECK(dw_hat.is_cuda() && dw_hat.is_contiguous() && dw_hat.dim() == 2 &&
                dw_hat.size(0) == no && dw_hat.size(1) == ni &&
                dw_hat.scalar_type() == at::kFloat,
                "launch_spectral_fast_backward requires contiguous FP32 dw_hat[no, ni]");
    TORCH_CHECK(grad_p.is_cuda() && grad_p.is_contiguous() && grad_p.dim() == 2 &&
                grad_p.size(0) == p.size(0) && grad_p.size(1) == 5 &&
                grad_p.scalar_type() == at::kFloat,
                "launch_spectral_fast_backward requires contiguous FP32 grad_p[A, 5]");

    const int atoms = static_cast<int>(p.size(0));
    if (atoms == 0) {
        return;
    }

    const c10::DeviceIndex dev_idx = p.device().index();
    const double inv_speed_o = split_fourier_inv_speed(no);
    const double inv_speed_i = split_fourier_inv_speed(ni);
    const float freq_scale_o = static_cast<float>((kPi / static_cast<double>(no)) * inv_speed_o);
    const float freq_scale_i = static_cast<float>((kPi / static_cast<double>(ni)) * inv_speed_i);

    const int chunk_cap = spectral_fast_detail::choose_atom_chunk(atoms, no, ni);
    const bool single_chunk = (chunk_cap >= atoms);
    const bool is_bf16 = (prec == PrecisionMode::BF16);

    auto f32_opts = p.options().dtype(at::kFloat);
    auto factor_opts = p.options().dtype(is_bf16 ? at::kBFloat16 : at::kFloat);

    // Cast dw_hat ONCE outside chunk loop for BF16 (tiny: <= 512 KiB at n=512).
    at::Tensor dw_hat_gemm;
    const void* dw_hat_ptr = nullptr;
    if (is_bf16) {
        spectral_fast_detail::ScopedStreamBind bind(dev_idx, stream);
        dw_hat_gemm = dw_hat.to(at::kBFloat16).contiguous();
        dw_hat_ptr = dw_hat_gemm.data_ptr<at::BFloat16>();
    } else {
        dw_hat_ptr = dw_hat.data_ptr<float>();
    }

    const float* p_ptr = p.data_ptr<float>();
    float* grad_p_ptr = grad_p.data_ptr<float>();

    if (single_chunk) {
        // Single-pass path with early buffer release to minimize peak transient VRAM.
        constexpr int kWarpsPerBlock = 4;
        const unsigned int blocks = static_cast<unsigned int>((atoms + kWarpsPerBlock - 1) / kWarpsPerBlock);

        at::Tensor f_o = at::empty({atoms, no}, factor_opts);
        at::Tensor f_i = at::empty({atoms, ni}, factor_opts);

        const void* fo_ptr = nullptr;
        const void* fi_ptr = nullptr;
        if (is_bf16) {
            auto* fo_bf = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
            auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            spectral_fast_detail::generate_spectral_basis_pair_kernel<__nv_bfloat16, false, kWarpsPerBlock>
                <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_bf, fi_bf, 0, atoms, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_bf;
            fi_ptr = fi_bf;
        } else {
            float* fo_f = f_o.data_ptr<float>();
            float* fi_f = f_i.data_ptr<float>();
            spectral_fast_detail::generate_spectral_basis_pair_kernel<float, false, kWarpsPerBlock>
                <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_f, fi_f, 0, atoms, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_f;
            fi_ptr = fi_f;
        }

        // U_o[atoms, no] = F_i[atoms, ni] @ dW_hat[no, ni]^T
        at::Tensor u_o = at::empty({atoms, no}, f32_opts);
        cublas_gemm_ex_f32_out(
            /*trans_a=*/false,
            /*trans_b=*/true,
            /*M=*/atoms,
            /*N=*/no,
            /*K=*/ni,
            /*A_ptr=*/fi_ptr,
            /*lda=*/ni,
            /*B_ptr=*/dw_hat_ptr,
            /*ldb=*/ni,
            /*C_ptr=*/u_o.data_ptr<float>(),
            /*ldc=*/no,
            prec,
            /*alpha=*/1.0f,
            /*beta=*/0.0f,
            dev_idx,
            stream);
        f_i.reset();  // Release F_i before allocating V_i!

        // V_i[atoms, ni] = F_o[atoms, no] @ dW_hat[no, ni]
        at::Tensor v_i = at::empty({atoms, ni}, f32_opts);
        cublas_gemm_ex_f32_out(
            /*trans_a=*/false,
            /*trans_b=*/false,
            /*M=*/atoms,
            /*N=*/ni,
            /*K=*/no,
            /*A_ptr=*/fo_ptr,
            /*lda=*/no,
            /*B_ptr=*/dw_hat_ptr,
            /*ldb=*/ni,
            /*C_ptr=*/v_i.data_ptr<float>(),
            /*ldc=*/ni,
            prec,
            /*alpha=*/1.0f,
            /*beta=*/0.0f,
            dev_idx,
            stream);
        f_o.reset();
        dw_hat_gemm.reset();

        spectral_fast_detail::spectral_fast_bwd_reduce_kernel<kWarpsPerBlock>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                p_ptr,
                u_o.data_ptr<float>(),
                v_i.data_ptr<float>(),
                grad_p_ptr,
                0,
                atoms,
                no,
                ni,
                inv_speed_o,
                inv_speed_i,
                freq_scale_o,
                freq_scale_i);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Multi-chunk streaming path: reuse fixed-size chunk buffers across all chunks.
    at::Tensor f_o = at::empty({chunk_cap, no}, factor_opts);
    at::Tensor f_i = at::empty({chunk_cap, ni}, factor_opts);
    at::Tensor u_o = at::empty({chunk_cap, no}, f32_opts);
    at::Tensor v_i = at::empty({chunk_cap, ni}, f32_opts);

    float* uo_ptr = u_o.data_ptr<float>();
    float* vi_ptr = v_i.data_ptr<float>();

    for (int a0 = 0; a0 < atoms; a0 += chunk_cap) {
        const int cur_c = std::min(chunk_cap, atoms - a0);
        constexpr int kWarpsPerBlock = 4;
        const unsigned int blocks = static_cast<unsigned int>((cur_c + kWarpsPerBlock - 1) / kWarpsPerBlock);

        const void* fo_ptr = nullptr;
        const void* fi_ptr = nullptr;
        if (is_bf16) {
            auto* fo_bf = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
            auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            spectral_fast_detail::generate_spectral_basis_pair_kernel<__nv_bfloat16, false, kWarpsPerBlock>
                <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_bf, fi_bf, a0, cur_c, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_bf;
            fi_ptr = fi_bf;
        } else {
            float* fo_f = f_o.data_ptr<float>();
            float* fi_f = f_i.data_ptr<float>();
            spectral_fast_detail::generate_spectral_basis_pair_kernel<float, false, kWarpsPerBlock>
                <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_f, fi_f, a0, cur_c, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_f;
            fi_ptr = fi_f;
        }

        // U_o[cur_c, no] = F_i[cur_c, ni] @ dW_hat[no, ni]^T
        cublas_gemm_ex_f32_out(
            /*trans_a=*/false,
            /*trans_b=*/true,
            /*M=*/cur_c,
            /*N=*/no,
            /*K=*/ni,
            /*A_ptr=*/fi_ptr,
            /*lda=*/ni,
            /*B_ptr=*/dw_hat_ptr,
            /*ldb=*/ni,
            /*C_ptr=*/uo_ptr,
            /*ldc=*/no,
            prec,
            /*alpha=*/1.0f,
            /*beta=*/0.0f,
            dev_idx,
            stream);

        // V_i[cur_c, ni] = F_o[cur_c, no] @ dW_hat[no, ni]
        cublas_gemm_ex_f32_out(
            /*trans_a=*/false,
            /*trans_b=*/false,
            /*M=*/cur_c,
            /*N=*/ni,
            /*K=*/no,
            /*A_ptr=*/fo_ptr,
            /*lda=*/no,
            /*B_ptr=*/dw_hat_ptr,
            /*ldb=*/ni,
            /*C_ptr=*/vi_ptr,
            /*ldc=*/ni,
            prec,
            /*alpha=*/1.0f,
            /*beta=*/0.0f,
            dev_idx,
            stream);

        spectral_fast_detail::spectral_fast_bwd_reduce_kernel<kWarpsPerBlock>
            <<<blocks, kWarpsPerBlock * 32, 0, stream>>>(
                p_ptr,
                uo_ptr,
                vi_ptr,
                grad_p_ptr,
                a0,
                cur_c,
                no,
                ni,
                inv_speed_o,
                inv_speed_i,
                freq_scale_o,
                freq_scale_i);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace split_fourier
}  // namespace torchcst
