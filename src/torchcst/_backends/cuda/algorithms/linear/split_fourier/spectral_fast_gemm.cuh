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
// v3 Turbo Spectral Weight Forward & Backward:
//   - Fused 2D Dual-Axis Basis Generator (blockIdx.y=0 out axis, blockIdx.y=1 in axis)
//     with vectorized STG.E.128 (float4) / STG.E.64 (4x bf16) stores and pure-FP32
//     Dekker double-float step-64 recurrence (0 FP64 in frequency loop, ~1e-7 err).
//   - Direct FP32 or BF16 factor output (eliminates FP32->BF16 factor casts!).
//   - Direct cublasGemmEx with native Tensor Cores (FP32_EXACT / TF32 / BF16)
//     writing FP32 or BF16 directly without redundant output cast kernels.
//   - Vectorized float4 (LDG.E.128) fused dual-axis backward grad_p reduction
//     (zero atomics, zero FP64 in loop, deterministic warp tree reduction).
//   - Full rectangular (no != ni) support across all SM80..SM120a architectures.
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
// Coalesced warp-level atom parameter loader (lanes 0..4 issue parallel __ldg)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void warp_load_atom_params(
    const float* __restrict__ pa,
    int lane,
    float& amp,
    float& co,
    float& so,
    float& ci,
    float& si) {
    float v = (lane < 5) ? __ldg(pa + lane) : 0.0f;
    amp = __shfl_sync(0xFFFFFFFFu, v, 0);
    co = __shfl_sync(0xFFFFFFFFu, v, 1);
    so = __shfl_sync(0xFFFFFFFFu, v, 2);
    ci = __shfl_sync(0xFFFFFFFFu, v, 3);
    si = __shfl_sync(0xFFFFFFFFu, v, 4);
}

// -----------------------------------------------------------------------------
// Lane-0 once-per-atom FP64 turn reduction -> warp-broadcast double-float &
// step-1 / step-64 complex increments (zero FP64 in any frequency loop!)
// For M < 64 (n < 128), skips step1/step64 trig calls completely.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void warp_prepare_axis_phase(
    float c,
    double inv_speed,
    int n,
    bool need_step1,
    bool need_step64,
    int lane,
    float& tau_hi,
    float& tau_lo,
    float& step1_cos,
    float& step1_sin,
    float& step64_cos,
    float& step64_sin) {
    if (lane == 0) {
        double x0 = static_cast<double>(c) * inv_speed;
        double raw_tau = x0 / (2.0 * static_cast<double>(n));
        // Exact modulo-1 turn in [-0.5, 0.5] in FP64:
        //   (2*k + 1) * (pi / n) * x0 == 2*pi * (2*k + 1) * tau (mod 2*pi)
        double tau = raw_tau - rint(raw_tau);
        tau_hi = static_cast<float>(tau);
        tau_lo = static_cast<float>(tau - static_cast<double>(tau_hi));

        if (need_step1) {
            // Single-bin complex step (delta_k = 1 => delta_odd = 2):
            double s1_turns = 2.0 * tau;
            float s1_ang = static_cast<float>((s1_turns - rint(s1_turns)) * kTwoPi);
            sincosf(s1_ang, &step1_sin, &step1_cos);
        }
        if (need_step64) {
            // 64-bin complex step (32 quad pairs => delta_k = 64 => delta_odd = 128):
            double s64_turns = 128.0 * tau;
            float s64_ang = static_cast<float>((s64_turns - rint(s64_turns)) * kTwoPi);
            sincosf(s64_ang, &step64_sin, &step64_cos);
        }
    }
    tau_hi = __shfl_sync(0xFFFFFFFFu, tau_hi, 0);
    tau_lo = __shfl_sync(0xFFFFFFFFu, tau_lo, 0);
    if (need_step1) {
        step1_cos = __shfl_sync(0xFFFFFFFFu, step1_cos, 0);
        step1_sin = __shfl_sync(0xFFFFFFFFu, step1_sin, 0);
    }
    if (need_step64) {
        step64_cos = __shfl_sync(0xFFFFFFFFu, step64_cos, 0);
        step64_sin = __shfl_sync(0xFFFFFFFFu, step64_sin, 0);
    }
}

// Dekker double-float initial phasor at odd frequency index `odd_idx = 2*k + 1`
// in pure FP32 (~0.5 ULP accuracy for all odd_idx <= 125, zero FP64).
__device__ __forceinline__ void lane_init_phasor_odd(
    int odd_idx, float tau_hi, float tau_lo, float& cr, float& ci) {
    float odd = static_cast<float>(odd_idx);
    float t_hi = odd * tau_hi;
    float t_rem = fmaf(odd, tau_hi, -t_hi) + odd * tau_lo;
    float t_red = (t_hi - rintf(t_hi)) + t_rem;
    sincosf(t_red * static_cast<float>(kTwoPi), &ci, &cr);
}

// -----------------------------------------------------------------------------
// Vectorized Coalesced Stores: float2/bf16x2 (2 scalars) & float4/bf16x4 (4 scalars)
// -----------------------------------------------------------------------------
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

template <typename OutT>
__device__ __forceinline__ void store_spectral_quad(
    OutT* __restrict__ row_ptr, int p_idx, float a0, float a1, float b0, float b1);

template <>
__device__ __forceinline__ void store_spectral_quad<float>(
    float* __restrict__ row_ptr, int p_idx, float a0, float a1, float b0, float b1) {
    reinterpret_cast<float4*>(row_ptr)[p_idx] = make_float4(a0, a1, b0, b1);
}

template <>
__device__ __forceinline__ void store_spectral_quad<__nv_bfloat16>(
    __nv_bfloat16* __restrict__ row_ptr, int p_idx, float a0, float a1, float b0, float b1) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1);
    __nv_bfloat162 hi = __floats2bfloat162_rn(b0, b1);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&lo);
    packed.y = *reinterpret_cast<const uint32_t*>(&hi);
    reinterpret_cast<uint2*>(row_ptr)[p_idx] = packed;
}

// Warp-level single-axis spectral basis writer for one atom:
//   - n >  64 (M >  32): 128-bit float4 / 64-bit 4xbf16 coalesced stores (step-64 loop if Q > 32)
//   - n <= 64 (M <= 32): single-shot coalesced float2 / 2xbf16 stores (zero loop!)
template <typename OutT>
__device__ __forceinline__ void warp_write_axis_basis(
    float c,
    float s,
    float amp_scale,
    int n,
    double inv_speed,
    int lane,
    OutT* __restrict__ out_row) {
    const int M = n >> 1;
    const int Q = n >> 2;
    const bool use_quad = (M > 32);
    const bool need_step64 = (Q > 32);

    float tau_hi = 0.0f, tau_lo = 0.0f;
    float step1_cos = 1.0f, step1_sin = 0.0f;
    float step64_cos = 1.0f, step64_sin = 0.0f;
    warp_prepare_axis_phase(
        c, inv_speed, n, use_quad, need_step64, lane,
        tau_hi, tau_lo, step1_cos, step1_sin, step64_cos, step64_sin);

    float g_lo = 0.0f, g_hi = 0.0f;
    if (lane == 0) {
        split_fourier_band_gains(s, n, g_lo, g_hi);
        g_lo *= amp_scale;
        g_hi *= amp_scale;
    }
    g_lo = __shfl_sync(0xFFFFFFFFu, g_lo, 0);
    g_hi = __shfl_sync(0xFFFFFFFFu, g_hi, 0);

    if (use_quad) {
        if (lane < Q) {
            float cr0, ci0;
            lane_init_phasor_odd(4 * lane + 1, tau_hi, tau_lo, cr0, ci0);
            for (int p_idx = lane; p_idx < Q; p_idx += 32) {
                const int k0 = p_idx << 1;
                const int k1 = k0 + 1;
                const float cr1 = fmaf(cr0, step1_cos, -ci0 * step1_sin);
                const float ci1 = fmaf(cr0, step1_sin, ci0 * step1_cos);
                const float g0 = (k0 < Q) ? g_lo : g_hi;
                const float g1 = (k1 < Q) ? g_lo : g_hi;
                store_spectral_quad<OutT>(
                    out_row, p_idx, g0 * cr0, g0 * ci0, g1 * cr1, g1 * ci1);
                if (p_idx + 32 < Q) {
                    complex_step(cr0, ci0, step64_cos, step64_sin);
                }
            }
        }
    } else if (lane < M) {
        float cr, ci;
        lane_init_phasor_odd(2 * lane + 1, tau_hi, tau_lo, cr, ci);
        const float g = (lane < Q) ? g_lo : g_hi;
        store_spectral_pair<OutT>(out_row, lane, g * cr, g * ci);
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
    const float* pa = p + static_cast<int64_t>(global_a) * 5;
    float v = (lane < 5) ? __ldg(pa + lane) : 0.0f;
    float amp = ScaleAmp ? __shfl_sync(0xFFFFFFFFu, v, 0) : 1.0f;
    float c_val = __shfl_sync(0xFFFFFFFFu, v, c_col);
    float s_val = __shfl_sync(0xFFFFFFFFu, v, s_col);

    OutT* out_row = out + static_cast<int64_t>(local_a) * n;
    warp_write_axis_basis<OutT>(c_val, s_val, amp, n, inv_speed, lane, out_row);
}

// -----------------------------------------------------------------------------
// 2. v3 Fused 2D Dual-Axis Factor Generator Kernel (SINGLE LAUNCH for both axes!)
//    blockIdx.y == 0 -> output axis F_o[C, no] (optionally scaled by amp)
//    blockIdx.y == 1 -> input  axis F_i[C, ni] (unscaled)
//    Doubles CTA parallelism across SMs and eliminates rectangular (no != ni)
//    tail imbalance while writing directly to float or __nv_bfloat16!
// -----------------------------------------------------------------------------
template <typename OutT, bool ScaleAmpO = true, int WarpsPerBlock = 4>
__global__ void build_spectral_basis_pair_kernel(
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

    const bool is_in_axis = (blockIdx.y != 0);
    const int global_a = a0 + local_a;
    const float* pa = p + static_cast<int64_t>(global_a) * 5;

    // Parallel coalesced __ldg across lanes 0..4 (single 32B sector fetch per atom).
    float v = (lane < 5) ? __ldg(pa + lane) : 0.0f;
    float amp = (!is_in_axis && ScaleAmpO) ? __shfl_sync(0xFFFFFFFFu, v, 0) : 1.0f;
    float c_val = __shfl_sync(0xFFFFFFFFu, v, is_in_axis ? 3 : 1);
    float s_val = __shfl_sync(0xFFFFFFFFu, v, is_in_axis ? 4 : 2);

    const int n = is_in_axis ? ni : no;
    const double inv_speed = is_in_axis ? inv_speed_i : inv_speed_o;
    OutT* out_row = (is_in_axis ? f_i : f_o) + static_cast<int64_t>(local_a) * n;

    warp_write_axis_basis<OutT>(c_val, s_val, amp, n, inv_speed, lane, out_row);
}

// -----------------------------------------------------------------------------
// 3. v3 Fused Dual-Axis Backward Reduction Kernel (LDG.E.128 float4, Zero Atomics)
// Given U_o[C, no] = F_i @ dW_hat^T and V_i[C, ni] = F_o @ dW_hat (both FP32),
// regenerates pure-FP32 phasors in registers with float4 coalesced loads and
// reduces all 5 parameter gradients in a single fused launch (square or rect).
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
    const int M = n >> 1;
    const int Q = n >> 2;
    const bool use_quad = (M > 32);
    const bool need_step64 = (Q > 32);

    float tau_hi = 0.0f, tau_lo = 0.0f;
    float step1_cos = 1.0f, step1_sin = 0.0f;
    float step64_cos = 1.0f, step64_sin = 0.0f;
    warp_prepare_axis_phase(
        c, inv_speed, n, use_quad, need_step64, lane,
        tau_hi, tau_lo, step1_cos, step1_sin, step64_cos, step64_sin);

    if (lane == 0) {
        split_fourier_band_gains_and_ds(s, n, g_lo, g_hi, dg_lo, dg_hi);
    }

    float r_lo = 0.0f, r_hi = 0.0f, q_lo = 0.0f, q_hi = 0.0f;

    if (use_quad) {
        if (lane < Q) {
            float cr0, ci0;
            lane_init_phasor_odd(4 * lane + 1, tau_hi, tau_lo, cr0, ci0);
            const float4* __restrict__ v4 = reinterpret_cast<const float4*>(vec_row);
            for (int p_idx = lane; p_idx < Q; p_idx += 32) {
                const float4 u4 = __ldg(v4 + p_idx);
                const float cr1 = fmaf(cr0, step1_cos, -ci0 * step1_sin);
                const float ci1 = fmaf(cr0, step1_sin, ci0 * step1_cos);

                // dot   = u_re * cos + u_im * sin
                // cross = u_im * cos - u_re * sin = d/dtheta (dot)
                const float dot0 = fmaf(u4.x, cr0, u4.y * ci0);
                const float cross0 = fmaf(u4.y, cr0, -u4.x * ci0);
                const float dot1 = fmaf(u4.z, cr1, u4.w * ci1);
                const float cross1 = fmaf(u4.w, cr1, -u4.z * ci1);

                const int k0 = p_idx << 1;
                const int k1 = k0 + 1;
                const float fk0 = static_cast<float>(2 * k0 + 1);
                const float fk1 = fk0 + 2.0f;

                if (k1 < Q) {
                    r_lo += dot0 + dot1;
                    q_lo = fmaf(fk0, cross0, fmaf(fk1, cross1, q_lo));
                } else if (k0 >= Q) {
                    r_hi += dot0 + dot1;
                    q_hi = fmaf(fk0, cross0, fmaf(fk1, cross1, q_hi));
                } else {
                    // Odd Q split bin (e.g. n = 140 where Q = 35): k0 == Q - 1, k1 == Q.
                    r_lo += dot0;
                    q_lo = fmaf(fk0, cross0, q_lo);
                    r_hi += dot1;
                    q_hi = fmaf(fk1, cross1, q_hi);
                }

                if (p_idx + 32 < Q) {
                    complex_step(cr0, ci0, step64_cos, step64_sin);
                }
            }
        }
    } else if (lane < M) {
        float cr, ci;
        lane_init_phasor_odd(2 * lane + 1, tau_hi, tau_lo, cr, ci);
        const float2 u = __ldg(reinterpret_cast<const float2*>(vec_row) + lane);
        const float dot = fmaf(u.x, cr, u.y * ci);
        const float cross = fmaf(u.y, cr, -u.x * ci);
        const float fk = static_cast<float>(2 * lane + 1);
        if (lane < Q) {
            r_lo = dot;
            q_lo = fk * cross;
        } else {
            r_hi = dot;
            q_hi = fk * cross;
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
    warp_load_atom_params(p + static_cast<int64_t>(global_a) * 5, lane, amp, co, so, ci, si);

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
        const float da = fmaf(g_lo_o, R_lo_o, g_hi_o * R_hi_o);
        const float d_co = amp * fmaf(g_lo_o, Q_lo_o, g_hi_o * Q_hi_o);
        const float d_so = amp * fmaf(dg_lo_o, R_lo_o, dg_hi_o * R_hi_o);
        const float d_ci = amp * fmaf(g_lo_i, Q_lo_i, g_hi_i * Q_hi_i);
        const float d_si = amp * fmaf(dg_lo_i, R_lo_i, dg_hi_i * R_hi_i);

        float* gp = grad_p + static_cast<int64_t>(global_a) * 5;
        gp[0] = da;
        gp[1] = d_co;
        gp[2] = d_so;
        gp[3] = d_ci;
        gp[4] = d_si;
    }
}

inline int choose_atom_chunk(int atoms, int no, int ni) {
    // Bound transient factor buffers to <= ~2M elements per larger axis
    // (single pass for n <= 512, A <= 4096; smoothly chunked for larger widths).
    int max_n = std::max(no, ni);
    int cap = std::max(128, (2 * 1024 * 1024) / max_n);
    return std::min(atoms, cap);
}

}  // namespace spectral_fast_detail

using spectral_fast_detail::build_spectral_basis_pair_kernel;
using spectral_fast_detail::generate_spectral_basis_chunk_kernel;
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
// into contiguous w_hat[no, ni] (FP32, or BF16 when prec == BF16).
// When w_hat is BF16 and single-chunk, cuBLAS accumulates all atoms in FP32
// internally and writes BF16 directly with zero extra cast kernel.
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
                w_hat.size(0) == no && w_hat.size(1) == ni,
                "launch_spectral_fast_forward requires contiguous w_hat[no, ni]");
    const bool out_bf16 = (w_hat.scalar_type() == at::kBFloat16);
    TORCH_CHECK(w_hat.scalar_type() == at::kFloat || (out_bf16 && prec == PrecisionMode::BF16),
                "launch_spectral_fast_forward requires FP32 w_hat (or BF16 w_hat in BF16 mode)");

    const int atoms = static_cast<int>(p.size(0));
    if (atoms == 0) {
        size_t elem_bytes = out_bf16 ? 2u : 4u;
        C10_CUDA_CHECK(cudaMemsetAsync(
            w_hat.data_ptr(),
            0,
            static_cast<size_t>(no) * static_cast<size_t>(ni) * elem_bytes,
            stream));
        return;
    }

    const c10::DeviceIndex dev_idx = p.device().index();
    const double inv_speed_o = split_fourier_inv_speed(no);
    const double inv_speed_i = split_fourier_inv_speed(ni);
    const int chunk_cap = spectral_fast_detail::choose_atom_chunk(atoms, no, ni);
    const bool single_chunk = (chunk_cap >= atoms);
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    auto factor_opts = p.options().dtype(is_bf16 ? at::kBFloat16 : at::kFloat);

    // If multi-chunk with BF16 w_hat, accumulate partial sums in FP32 to avoid
    // multi-chunk BF16 rounding drift, then copy-cast once at the end.
    const bool direct_bf16_out = (out_bf16 && single_chunk);
    at::Tensor w_hat_acc;
    void* c_ptr = nullptr;
    cudaDataType_t c_type = CUDA_R_32F;
    if (direct_bf16_out) {
        c_ptr = w_hat.data_ptr<at::BFloat16>();
        c_type = CUDA_R_16BF;
    } else if (out_bf16) {
        w_hat_acc = at::empty({no, ni}, p.options().dtype(at::kFloat));
        c_ptr = w_hat_acc.data_ptr<float>();
        c_type = CUDA_R_32F;
    } else {
        c_ptr = w_hat.data_ptr<float>();
        c_type = CUDA_R_32F;
    }

    at::Tensor f_o = at::empty({chunk_cap, no}, factor_opts);
    at::Tensor f_i = at::empty({chunk_cap, ni}, factor_opts);

    const float* p_ptr = p.data_ptr<float>();

    for (int a0 = 0; a0 < atoms; a0 += chunk_cap) {
        const int cur_c = std::min(chunk_cap, atoms - a0);
        constexpr int kWarpsPerBlock = 4;
        const unsigned int blocks_x =
            static_cast<unsigned int>((cur_c + kWarpsPerBlock - 1) / kWarpsPerBlock);
        const dim3 grid(blocks_x, 2u, 1u);

        if (is_bf16) {
            auto* fo_ptr = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
            auto* fi_ptr = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            spectral_fast_detail::build_spectral_basis_pair_kernel<__nv_bfloat16, true, kWarpsPerBlock>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_ptr, fi_ptr, a0, cur_c, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            // W_hat[no, ni] = F_o[cur_c, no]^T @ F_i[cur_c, ni] + beta * W_hat
            cublas_gemm_ex_raw(
                /*trans_a=*/true,
                /*trans_b=*/false,
                /*M=*/no,
                /*N=*/ni,
                /*K=*/cur_c,
                /*A_ptr=*/fo_ptr,
                /*lda=*/no,
                /*B_ptr=*/fi_ptr,
                /*ldb=*/ni,
                /*C_ptr=*/c_ptr,
                /*ldc=*/ni,
                prec,
                c_type,
                /*alpha=*/1.0f,
                /*beta=*/(a0 == 0) ? 0.0f : 1.0f,
                dev_idx,
                stream);
        } else {
            float* fo_ptr = f_o.data_ptr<float>();
            float* fi_ptr = f_i.data_ptr<float>();
            spectral_fast_detail::build_spectral_basis_pair_kernel<float, true, kWarpsPerBlock>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_ptr, fi_ptr, a0, cur_c, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            cublas_gemm_ex_raw(
                /*trans_a=*/true,
                /*trans_b=*/false,
                /*M=*/no,
                /*N=*/ni,
                /*K=*/cur_c,
                /*A_ptr=*/fo_ptr,
                /*lda=*/no,
                /*B_ptr=*/fi_ptr,
                /*ldb=*/ni,
                /*C_ptr=*/c_ptr,
                /*ldc=*/ni,
                prec,
                c_type,
                /*alpha=*/1.0f,
                /*beta=*/(a0 == 0) ? 0.0f : 1.0f,
                dev_idx,
                stream);
        }
    }

    if (out_bf16 && !direct_bf16_out) {
        spectral_fast_detail::ScopedStreamBind bind(dev_idx, stream);
        w_hat.copy_(w_hat_acc);
    }
}

// Computes exact atom gradients grad_p[A, 5] given spectral cotangent dW_hat[no, ni].
// Accepts FP32 dW_hat in all modes, AND directly accepts BF16 dW_hat in BF16 mode
// (eliminating the FP32->BF16 cast kernel when produced by BF16 half-bin epilogue!).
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
                dw_hat.size(0) == no && dw_hat.size(1) == ni,
                "launch_spectral_fast_backward requires contiguous dw_hat[no, ni]");
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    TORCH_CHECK(dw_hat.scalar_type() == at::kFloat ||
                (is_bf16 && dw_hat.scalar_type() == at::kBFloat16),
                "launch_spectral_fast_backward requires FP32 dw_hat (or BF16 dw_hat in BF16 mode)");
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

    auto f32_opts = p.options().dtype(at::kFloat);
    auto factor_opts = p.options().dtype(is_bf16 ? at::kBFloat16 : at::kFloat);

    // Zero-cast when dw_hat is already BF16; otherwise cast once outside chunk loop.
    at::Tensor dw_hat_gemm;
    const void* dw_hat_ptr = nullptr;
    if (is_bf16) {
        if (dw_hat.scalar_type() == at::kBFloat16) {
            dw_hat_ptr = dw_hat.data_ptr<at::BFloat16>();
        } else {
            spectral_fast_detail::ScopedStreamBind bind(dev_idx, stream);
            dw_hat_gemm = dw_hat.to(at::kBFloat16).contiguous();
            dw_hat_ptr = dw_hat_gemm.data_ptr<at::BFloat16>();
        }
    } else {
        dw_hat_ptr = dw_hat.data_ptr<float>();
    }

    const float* p_ptr = p.data_ptr<float>();
    float* grad_p_ptr = grad_p.data_ptr<float>();

    if (single_chunk) {
        // Single-pass path with early buffer release to minimize peak transient VRAM.
        constexpr int kWarpsPerBlock = 4;
        const unsigned int blocks_x =
            static_cast<unsigned int>((atoms + kWarpsPerBlock - 1) / kWarpsPerBlock);
        const dim3 pair_grid(blocks_x, 2u, 1u);

        at::Tensor f_o = at::empty({atoms, no}, factor_opts);
        at::Tensor f_i = at::empty({atoms, ni}, factor_opts);

        const void* fo_ptr = nullptr;
        const void* fi_ptr = nullptr;
        if (is_bf16) {
            auto* fo_bf = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
            auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            spectral_fast_detail::build_spectral_basis_pair_kernel<__nv_bfloat16, false, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_bf, fi_bf, 0, atoms, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_bf;
            fi_ptr = fi_bf;
        } else {
            float* fo_f = f_o.data_ptr<float>();
            float* fi_f = f_i.data_ptr<float>();
            spectral_fast_detail::build_spectral_basis_pair_kernel<float, false, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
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
            <<<blocks_x, kWarpsPerBlock * 32, 0, stream>>>(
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
        const unsigned int blocks_x =
            static_cast<unsigned int>((cur_c + kWarpsPerBlock - 1) / kWarpsPerBlock);
        const dim3 pair_grid(blocks_x, 2u, 1u);

        const void* fo_ptr = nullptr;
        const void* fi_ptr = nullptr;
        if (is_bf16) {
            auto* fo_bf = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
            auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            spectral_fast_detail::build_spectral_basis_pair_kernel<__nv_bfloat16, false, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_bf, fi_bf, a0, cur_c, no, ni, inv_speed_o, inv_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_bf;
            fi_ptr = fi_bf;
        } else {
            float* fo_f = f_o.data_ptr<float>();
            float* fi_f = f_i.data_ptr<float>();
            spectral_fast_detail::build_spectral_basis_pair_kernel<float, false, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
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
            <<<blocks_x, kWarpsPerBlock * 32, 0, stream>>>(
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
