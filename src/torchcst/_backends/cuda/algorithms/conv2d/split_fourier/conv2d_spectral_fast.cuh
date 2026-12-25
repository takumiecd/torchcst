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
#include "spectral_fast_gemm.cuh"

namespace torchcst {
namespace split_fourier {
namespace conv2d {

// =============================================================================
// Batched Spectral Fast GEMM for Split Fourier Conv2d (All T Taps in Parallel)
// =============================================================================
// Features:
//   1. 3D-grid build_conv2d_spectral_basis_pair_kernel (dim3(blocks_a, 2, t_cur))
//      reusing Linear's v5 pure-FP32 5-step binary-exponentiation warp generator
//      (ZERO FP64 division, ZERO sincosf on lanes 1..31, STG.E.128 / STG.E.64!).
//   2. cublasGemmStridedBatchedEx across all T taps in ONE cuBLAS call
//      (dispatches to cublas_gemm_ex_raw when T == 1 for 1x1 conv peak speed!).
//   3. 2D-grid conv2d_spectral_fast_bwd_reduce_kernel (dim3(blocks_a, t_cur))
//      with parallel Lane-0 / Lane-1 dual-axis phase prep & deterministic warp
//      reduction (ZERO atomics, exact amp == 0 handling, 0 bytes spill!).
//   4. Shared-basis backward (launch_conv2d_spectral_fast_bwd_shared): builds
//      A_o = amp * F_o and F_i ONCE per chunk, reusing them L2-hot across all
//      3 strided-batched GEMMs (W_hat, U_o, V_i_s)!
//   5. Strictly bounded transient scratch <= 8 MiB even at C = 2048, T = 9 via
//      (a_chunk, t_chunk) streaming, 100% CUDA Graph capturable (0 host syncs!).
// =============================================================================

namespace sf_conv_detail {

using ::torchcst::split_fourier::cublas_gemm_ex_raw;
using ::torchcst::split_fourier::spectral_fast_detail::ScopedStreamBind;
using ::torchcst::split_fourier::spectral_fast_detail::warp_load_atom_params;
using ::torchcst::split_fourier::spectral_fast_detail::warp_reduce_axis_stream;
using ::torchcst::split_fourier::spectral_fast_detail::warp_write_axis_basis;

constexpr int64_t kMaxScratchBytes = 8LL * 1024LL * 1024LL;  // <= 8 MiB transient budget

// -----------------------------------------------------------------------------
// 1. 3D-Grid Dual-Axis Basis Pair Kernel across all t_cur Taps
//    blockIdx.x -> atom tiles (WarpsPerBlock atoms/CTA)
//    blockIdx.y -> 0: output axis F_o[t_cur, cur_c, no] (optionally * amp)
//                  1: input  axis F_i[t_cur, cur_c, ni] (unscaled)
//    blockIdx.z -> tap index local_t in [0, t_cur)
// -----------------------------------------------------------------------------
template <typename OutT, bool ScaleAmpO = true, int WarpsPerBlock = 4>
__global__ __launch_bounds__(WarpsPerBlock * 32, 8) void build_conv2d_spectral_basis_pair_kernel(
    const float* __restrict__ p_taps,
    OutT* __restrict__ f_o,
    OutT* __restrict__ f_i,
    int t0,
    int a0,
    int cur_c,
    int a_tap,
    int no,
    int ni,
    double inv_2n_speed_o,
    double inv_2n_speed_i) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_a = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp_id;
    if (local_a >= cur_c) return;

    const int local_t = static_cast<int>(blockIdx.z);
    const int global_t = t0 + local_t;
    const bool is_in_axis = (blockIdx.y != 0);
    const int64_t global_atom = static_cast<int64_t>(global_t) * a_tap + (a0 + local_a);
    const float* pa = p_taps + global_atom * 5;

    const float v = (lane < 5) ? __ldg(pa + lane) : 0.0f;
    const float amp = (!is_in_axis && ScaleAmpO) ? __shfl_sync(0xFFFFFFFFu, v, 0) : 1.0f;
    const float c_val = __shfl_sync(0xFFFFFFFFu, v, is_in_axis ? 3 : 1);
    const float s_val = __shfl_sync(0xFFFFFFFFu, v, is_in_axis ? 4 : 2);

    const int n = is_in_axis ? ni : no;
    const double inv_2n_speed = is_in_axis ? inv_2n_speed_i : inv_2n_speed_o;
    const int64_t row_idx = static_cast<int64_t>(local_t) * cur_c + local_a;
    OutT* out_row = (is_in_axis ? f_i : f_o) + row_idx * n;

    warp_write_axis_basis<OutT>(c_val, s_val, amp, n, inv_2n_speed, lane, out_row);
}

// -----------------------------------------------------------------------------
// 2. 2D-Grid Dual-Axis Backward Reduction Kernel across all t_cur Taps
//    blockIdx.x -> atom tiles (WarpsPerBlock atoms/CTA)
//    blockIdx.y -> tap index local_t in [0, t_cur)
//    Parallel Lane-0 (out axis) + Lane-1 (in axis) phase & gain prep; exact amp == 0!
// -----------------------------------------------------------------------------
template <int WarpsPerBlock = 4, bool ViPreScaledByAmp = false>
__global__ __launch_bounds__(WarpsPerBlock * 32, 8) void conv2d_spectral_fast_bwd_reduce_kernel(
    const float* __restrict__ p_taps,
    const float* __restrict__ u_o,
    const float* __restrict__ v_i,
    float* __restrict__ grad_p,
    int t0,
    int a0,
    int cur_c,
    int a_tap,
    int no,
    int ni,
    double inv_2n_speed_o,
    double inv_2n_speed_i,
    float freq_scale_o,
    float freq_scale_i) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_a = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp_id;
    if (local_a >= cur_c) return;

    const int local_t = static_cast<int>(blockIdx.y);
    const int global_t = t0 + local_t;
    const int64_t global_atom = static_cast<int64_t>(global_t) * a_tap + (a0 + local_a);

    float amp = 0.0f, co = 0.0f, so = 0.0f, ci = 0.0f, si = 0.0f;
    warp_load_atom_params(p_taps + global_atom * 5, lane, amp, co, so, ci, si);

    // Parallel dual-axis phase & band-gain prep (lane 0 = out, lane 1 = in).
    float my_b0c = 1.0f, my_b0s = 0.0f;
    float my_s1c = 1.0f, my_s1s = 0.0f;
    float my_slc = 1.0f, my_sls = 0.0f;
    float my_s64c = 1.0f, my_s64s = 0.0f;
    float my_glo = 0.0f, my_ghi = 0.0f;

    if (lane < 2) {
        const bool is_in = (lane == 1);
        const float c_axis = is_in ? ci : co;
        const float s_axis = is_in ? si : so;
        const int n_axis = is_in ? ni : no;
        const double inv_2n_axis = is_in ? inv_2n_speed_i : inv_2n_speed_o;
        const int M_axis = n_axis >> 1;
        const int Q_axis = n_axis >> 2;

        const double raw_tau = static_cast<double>(c_axis) * inv_2n_axis;
        const double tau = raw_tau - rint(raw_tau);

        sincosf(static_cast<float>(tau * kTwoPi), &my_b0s, &my_b0c);

        const double s1_turns = 2.0 * tau;
        const float s1_ang = static_cast<float>((s1_turns - rint(s1_turns)) * kTwoPi);
        sincosf(s1_ang, &my_s1s, &my_s1c);

        if (M_axis > 32) {
            const double s4_turns = 4.0 * tau;
            const float s4_ang = static_cast<float>((s4_turns - rint(s4_turns)) * kTwoPi);
            sincosf(s4_ang, &my_sls, &my_slc);
        } else {
            my_slc = my_s1c;
            my_sls = my_s1s;
        }

        if (Q_axis > 32) {
            const double s64_turns = 128.0 * tau;
            const float s64_ang = static_cast<float>((s64_turns - rint(s64_turns)) * kTwoPi);
            sincosf(s64_ang, &my_s64s, &my_s64c);
        }
        split_fourier_band_gains(s_axis, n_axis, my_glo, my_ghi);
    }

    const int64_t row_idx = static_cast<int64_t>(local_t) * cur_c + local_a;

    float R_lo_o = 0.0f, R_hi_o = 0.0f, Q_lo_o = 0.0f, Q_hi_o = 0.0f;
    {
        const float b0c = __shfl_sync(0xFFFFFFFFu, my_b0c, 0);
        const float b0s = __shfl_sync(0xFFFFFFFFu, my_b0s, 0);
        const float s1c = __shfl_sync(0xFFFFFFFFu, my_s1c, 0);
        const float s1s = __shfl_sync(0xFFFFFFFFu, my_s1s, 0);
        const float slc = __shfl_sync(0xFFFFFFFFu, my_slc, 0);
        const float sls = __shfl_sync(0xFFFFFFFFu, my_sls, 0);
        const float s64c = __shfl_sync(0xFFFFFFFFu, my_s64c, 0);
        const float s64s = __shfl_sync(0xFFFFFFFFu, my_s64s, 0);
        warp_reduce_axis_stream(
            no, b0c, b0s, s1c, s1s, slc, sls, s64c, s64s, freq_scale_o,
            u_o + row_idx * no,
            lane, R_lo_o, R_hi_o, Q_lo_o, Q_hi_o);
    }

    float R_lo_i = 0.0f, R_hi_i = 0.0f, Q_lo_i = 0.0f, Q_hi_i = 0.0f;
    {
        const float b0c = __shfl_sync(0xFFFFFFFFu, my_b0c, 1);
        const float b0s = __shfl_sync(0xFFFFFFFFu, my_b0s, 1);
        const float s1c = __shfl_sync(0xFFFFFFFFu, my_s1c, 1);
        const float s1s = __shfl_sync(0xFFFFFFFFu, my_s1s, 1);
        const float slc = __shfl_sync(0xFFFFFFFFu, my_slc, 1);
        const float sls = __shfl_sync(0xFFFFFFFFu, my_sls, 1);
        const float s64c = __shfl_sync(0xFFFFFFFFu, my_s64c, 1);
        const float s64s = __shfl_sync(0xFFFFFFFFu, my_s64s, 1);
        warp_reduce_axis_stream(
            ni, b0c, b0s, s1c, s1s, slc, sls, s64c, s64s, freq_scale_i,
            v_i + row_idx * ni,
            lane, R_lo_i, R_hi_i, Q_lo_i, Q_hi_i);
    }

    const float g_lo_i = __shfl_sync(0xFFFFFFFFu, my_glo, 1);
    const float g_hi_i = __shfl_sync(0xFFFFFFFFu, my_ghi, 1);

    if (lane == 0) {
        const float dg_lo_o = my_ghi;
        const float dg_hi_o = -my_glo;
        const float dg_lo_i = g_hi_i;
        const float dg_hi_i = -g_lo_i;

        const float da = fmaf(my_glo, R_lo_o, my_ghi * R_hi_o);
        const float d_co = amp * fmaf(my_glo, Q_lo_o, my_ghi * Q_hi_o);
        const float d_so = amp * fmaf(dg_lo_o, R_lo_o, dg_hi_o * R_hi_o);
        float d_ci = fmaf(g_lo_i, Q_lo_i, g_hi_i * Q_hi_i);
        float d_si = fmaf(dg_lo_i, R_lo_i, dg_hi_i * R_hi_i);
        if constexpr (!ViPreScaledByAmp) {
            d_ci *= amp;
            d_si *= amp;
        }

        float* gp = grad_p + global_atom * 5;
        gp[0] = da;
        gp[1] = d_co;
        gp[2] = d_so;
        gp[3] = d_ci;
        gp[4] = d_si;
    }
}

// -----------------------------------------------------------------------------
// 3. Direct cublasGemmStridedBatchedEx Wrapper (Row-Major -> Column-Major)
// -----------------------------------------------------------------------------
inline void cublas_gemm_strided_batched_ex_raw(
    bool trans_a,
    bool trans_b,
    int M,
    int N,
    int K,
    const void* A_ptr,
    int lda,
    int64_t stride_a,
    const void* B_ptr,
    int ldb,
    int64_t stride_b,
    void* C_ptr,
    int ldc,
    int64_t stride_c,
    int batch_count,
    PrecisionMode prec,
    cudaDataType_t c_type,
    float alpha,
    float beta,
    c10::DeviceIndex dev_idx,
    cudaStream_t stream) {
    if (batch_count <= 0 || M == 0 || N == 0) {
        return;
    }
    if (batch_count == 1) {
        cublas_gemm_ex_raw(
            trans_a, trans_b, M, N, K,
            A_ptr, lda, B_ptr, ldb,
            C_ptr, ldc, prec, c_type,
            alpha, beta, dev_idx, stream);
        return;
    }
    if (K == 0) {
        if (beta == 0.0f) {
            const size_t elem_bytes = (c_type == CUDA_R_16BF) ? 2u : 4u;
            TORCH_CHECK(ldc == N && stride_c == static_cast<int64_t>(M) * N,
                        "zero-K strided batched memset requires contiguous C");
            C10_CUDA_CHECK(cudaMemsetAsync(
                C_ptr, 0,
                static_cast<size_t>(batch_count) * static_cast<size_t>(M) * static_cast<size_t>(N) * elem_bytes,
                stream));
        }
        return;
    }

    ScopedStreamBind bind(dev_idx, stream);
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
        ab_type = CUDA_R_16BF;
        compute_type = CUBLAS_COMPUTE_32F;
        algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    }

    // Row-major C[b] = opA(A[b]) @ opB(B[b])  <==>  Col-major C[b]^T = opB(B[b])^T @ opA(A[b])^T.
    const cublasOperation_t op_b_col = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const cublasOperation_t op_a_col = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;

    const cublasStatus_t status = cublasGemmStridedBatchedEx(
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
        stride_b,
        A_ptr,
        ab_type,
        lda,
        stride_a,
        &beta,
        C_ptr,
        c_type,
        ldc,
        stride_c,
        batch_count,
        compute_type,
        algo);
    TORCH_CHECK(
        status == CUBLAS_STATUS_SUCCESS,
        "cublasGemmStridedBatchedEx failed with status ",
        static_cast<int>(status),
        " (batch=", batch_count, ", M=", M, ", N=", N, ", K=", K,
        ", trans_a=", trans_a, ", trans_b=", trans_b,
        ", lda=", lda, ", ldb=", ldb, ", ldc=", ldc,
        ", prec=", static_cast<int>(prec), ")");
}

// -----------------------------------------------------------------------------
// 4. Bounded-Scratch Schedule (<= 8 MiB transient workspace for ALL shapes!)
// -----------------------------------------------------------------------------
inline void choose_conv2d_chunk_schedule(
    int T,
    int a_tap,
    int no,
    int ni,
    bool is_bf16,
    bool is_backward,
    int& t_chunk,
    int& a_chunk) {
    const int64_t factor_bytes = is_bf16 ? 2LL : 4LL;
    // Forward holds (F_o + F_i); backward holds (F_o/A_o + F_i + U_o + V_i).
    const int64_t bytes_per_atom_tap =
        static_cast<int64_t>(no + ni) * (is_backward ? (factor_bytes + 4LL) : factor_bytes);

    const int max_t_grid = std::min(T, 32768);
    const int64_t all_t_denom = static_cast<int64_t>(max_t_grid) * std::max<int64_t>(1, bytes_per_atom_tap);
    const int64_t a_cap_all_t = kMaxScratchBytes / all_t_denom;

    if (a_cap_all_t >= a_tap) {
        t_chunk = max_t_grid;
        a_chunk = a_tap;
        return;
    }
    if (a_cap_all_t >= 64) {
        t_chunk = max_t_grid;
        const int aligned_a = std::max(64, static_cast<int>(a_cap_all_t & ~31LL));
        a_chunk = std::min(a_tap, aligned_a);
        return;
    }

    // Very wide channels + many taps (e.g. C=2048, T=9): chunk both atoms and taps cleanly <= 8 MiB.
    const int64_t a_cap_single_t = std::max<int64_t>(1, kMaxScratchBytes / std::max<int64_t>(1, bytes_per_atom_tap));
    if (a_cap_single_t >= 64) {
        a_chunk = std::min(a_tap, 64);
    } else if (a_cap_single_t >= 32) {
        a_chunk = std::min(a_tap, 32);
    } else {
        a_chunk = std::min(a_tap, static_cast<int>(a_cap_single_t));
    }
    const int64_t bytes_per_tap = static_cast<int64_t>(a_chunk) * std::max<int64_t>(1, bytes_per_atom_tap);
    const int t_cap = static_cast<int>(std::max<int64_t>(1, kMaxScratchBytes / bytes_per_tap));
    t_chunk = std::min(max_t_grid, t_cap);
}

inline int extract_atoms_per_tap(const at::Tensor& p_taps, int T, const char* caller) {
    TORCH_CHECK(p_taps.is_cuda() && p_taps.is_contiguous() && p_taps.scalar_type() == at::kFloat,
                caller, " requires contiguous CUDA float32 p_taps");
    TORCH_CHECK(T >= 1, caller, " requires T >= 1");
    if (p_taps.dim() == 3) {
        TORCH_CHECK(p_taps.size(0) == T && p_taps.size(2) == 5,
                    caller, " requires p_taps shape [T, A_tap, 5]");
        return static_cast<int>(p_taps.size(1));
    }
    TORCH_CHECK(p_taps.dim() == 2 && p_taps.size(1) == 5 && (p_taps.size(0) % T == 0),
                caller, " requires p_taps shape [T, A_tap, 5] or [T * A_tap, 5]");
    return static_cast<int>(p_taps.size(0) / T);
}

inline const void* byte_offset_ptr(const void* base, int64_t elem_offset, size_t elem_bytes) {
    return static_cast<const uint8_t*>(base) + static_cast<size_t>(elem_offset) * elem_bytes;
}

inline void* byte_offset_ptr(void* base, int64_t elem_offset, size_t elem_bytes) {
    return static_cast<uint8_t*>(base) + static_cast<size_t>(elem_offset) * elem_bytes;
}

}  // namespace sf_conv_detail

// =============================================================================
// Public Batched Spectral Fast Entry Points for Split Fourier Conv2d
// =============================================================================

inline void launch_conv2d_spectral_fast_forward(
    const at::Tensor& p_taps,
    at::Tensor& w_hat,
    int T,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream) {
    const int a_tap = sf_conv_detail::extract_atoms_per_tap(
        p_taps, T, "launch_conv2d_spectral_fast_forward");
    TORCH_CHECK(no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
                "launch_conv2d_spectral_fast_forward requires no, ni >= 8 divisible by 4");
    TORCH_CHECK(w_hat.is_cuda() && w_hat.is_contiguous() && w_hat.device() == p_taps.device() &&
                w_hat.numel() == static_cast<int64_t>(T) * no * ni,
                "launch_conv2d_spectral_fast_forward requires contiguous w_hat[T, no, ni]");
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const bool out_bf16 = (w_hat.scalar_type() == at::kBFloat16);
    TORCH_CHECK(w_hat.scalar_type() == at::kFloat || (out_bf16 && is_bf16),
                "launch_conv2d_spectral_fast_forward requires FP32 w_hat (or BF16 in BF16 mode)");

    c10::cuda::CUDAGuard device_guard(p_taps.device());
    const c10::DeviceIndex dev_idx = p_taps.device().index();
    sf_conv_detail::ScopedStreamBind stream_bind(dev_idx, stream);

    if (a_tap == 0) {
        const size_t elem_bytes = out_bf16 ? 2u : 4u;
        C10_CUDA_CHECK(cudaMemsetAsync(
            w_hat.data_ptr(), 0,
            static_cast<size_t>(T) * static_cast<size_t>(no) * static_cast<size_t>(ni) * elem_bytes,
            stream));
        return;
    }

    const double inv_2n_speed_o = split_fourier_inv_speed(no) / (2.0 * static_cast<double>(no));
    const double inv_2n_speed_i = split_fourier_inv_speed(ni) / (2.0 * static_cast<double>(ni));

    int t_chunk = 0, a_chunk = 0;
    sf_conv_detail::choose_conv2d_chunk_schedule(
        T, a_tap, no, ni, is_bf16, /*is_backward=*/false, t_chunk, a_chunk);
    const bool single_a_chunk = (a_chunk >= a_tap);
    const bool direct_bf16_out = (out_bf16 && single_a_chunk);

    auto f32_opts = p_taps.options().dtype(at::kFloat);
    auto factor_opts = p_taps.options().dtype(is_bf16 ? at::kBFloat16 : at::kFloat);

    at::Tensor w_hat_3d = w_hat.view({T, no, ni});
    at::Tensor w_hat_acc;
    if (out_bf16 && !direct_bf16_out) {
        w_hat_acc = at::empty({t_chunk, no, ni}, f32_opts);
    }

    at::Tensor f_o = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, no}, factor_opts);
    at::Tensor f_i = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, ni}, factor_opts);

    const float* p_ptr = p_taps.data_ptr<float>();
    const int64_t w_tap_elems = static_cast<int64_t>(no) * ni;
    const size_t w_elem_bytes = direct_bf16_out ? 2u : 4u;
    const cudaDataType_t c_type = direct_bf16_out ? CUDA_R_16BF : CUDA_R_32F;

    constexpr int kWarpsPerBlock = 4;

    for (int t0 = 0; t0 < T; t0 += t_chunk) {
        const int t_cur = std::min(t_chunk, T - t0);
        void* c_base_ptr = (out_bf16 && !direct_bf16_out)
            ? static_cast<void*>(w_hat_acc.data_ptr<float>())
            : sf_conv_detail::byte_offset_ptr(
                  w_hat.data_ptr(), static_cast<int64_t>(t0) * w_tap_elems, w_elem_bytes);

        for (int a0 = 0; a0 < a_tap; a0 += a_chunk) {
            const int cur_c = std::min(a_chunk, a_tap - a0);
            const unsigned int blocks_a =
                static_cast<unsigned int>((cur_c + kWarpsPerBlock - 1) / kWarpsPerBlock);
            const dim3 grid(blocks_a, 2u, static_cast<unsigned int>(t_cur));
            const int64_t stride_fo = static_cast<int64_t>(cur_c) * no;
            const int64_t stride_fi = static_cast<int64_t>(cur_c) * ni;

            if (is_bf16) {
                auto* fo_ptr = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
                auto* fi_ptr = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
                sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                    __nv_bfloat16, true, kWarpsPerBlock>
                    <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                        p_ptr, fo_ptr, fi_ptr, t0, a0, cur_c, a_tap, no, ni,
                        inv_2n_speed_o, inv_2n_speed_i);
                C10_CUDA_KERNEL_LAUNCH_CHECK();

                sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
                    true, false, no, ni, cur_c,
                    fo_ptr, no, stride_fo,
                    fi_ptr, ni, stride_fi,
                    c_base_ptr, ni, w_tap_elems,
                    t_cur, prec, c_type,
                    1.0f, (a0 == 0) ? 0.0f : 1.0f,
                    dev_idx, stream);
            } else {
                float* fo_ptr = f_o.data_ptr<float>();
                float* fi_ptr = f_i.data_ptr<float>();
                sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                    float, true, kWarpsPerBlock>
                    <<<grid, kWarpsPerBlock * 32, 0, stream>>>(
                        p_ptr, fo_ptr, fi_ptr, t0, a0, cur_c, a_tap, no, ni,
                        inv_2n_speed_o, inv_2n_speed_i);
                C10_CUDA_KERNEL_LAUNCH_CHECK();

                sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
                    true, false, no, ni, cur_c,
                    fo_ptr, no, stride_fo,
                    fi_ptr, ni, stride_fi,
                    c_base_ptr, ni, w_tap_elems,
                    t_cur, prec, c_type,
                    1.0f, (a0 == 0) ? 0.0f : 1.0f,
                    dev_idx, stream);
            }
        }

        if (out_bf16 && !direct_bf16_out) {
            w_hat_3d.narrow(0, t0, t_cur).copy_(w_hat_acc.narrow(0, 0, t_cur));
        }
    }
}

inline void launch_conv2d_spectral_fast_backward(
    const at::Tensor& p_taps,
    const at::Tensor& dw_hat,
    at::Tensor& grad_p,
    int T,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream) {
    const int a_tap = sf_conv_detail::extract_atoms_per_tap(
        p_taps, T, "launch_conv2d_spectral_fast_backward");
    TORCH_CHECK(no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
                "launch_conv2d_spectral_fast_backward requires no, ni >= 8 divisible by 4");
    TORCH_CHECK(dw_hat.is_cuda() && dw_hat.is_contiguous() && dw_hat.device() == p_taps.device() &&
                dw_hat.numel() == static_cast<int64_t>(T) * no * ni,
                "launch_conv2d_spectral_fast_backward requires contiguous dw_hat[T, no, ni]");
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    TORCH_CHECK(dw_hat.scalar_type() == at::kFloat ||
                (is_bf16 && dw_hat.scalar_type() == at::kBFloat16),
                "launch_conv2d_spectral_fast_backward requires FP32 dw_hat (or BF16 in BF16 mode)");
    TORCH_CHECK(grad_p.is_cuda() && grad_p.is_contiguous() && grad_p.device() == p_taps.device() &&
                grad_p.scalar_type() == at::kFloat && grad_p.numel() == p_taps.numel(),
                "launch_conv2d_spectral_fast_backward requires contiguous FP32 grad_p matching p_taps");

    if (a_tap == 0) {
        return;
    }

    c10::cuda::CUDAGuard device_guard(p_taps.device());
    const c10::DeviceIndex dev_idx = p_taps.device().index();
    sf_conv_detail::ScopedStreamBind stream_bind(dev_idx, stream);

    const double inv_speed_o = split_fourier_inv_speed(no);
    const double inv_speed_i = split_fourier_inv_speed(ni);
    const double inv_2n_speed_o = inv_speed_o / (2.0 * static_cast<double>(no));
    const double inv_2n_speed_i = inv_speed_i / (2.0 * static_cast<double>(ni));
    const float freq_scale_o = static_cast<float>((kPi / static_cast<double>(no)) * inv_speed_o);
    const float freq_scale_i = static_cast<float>((kPi / static_cast<double>(ni)) * inv_speed_i);

    int t_chunk = 0, a_chunk = 0;
    sf_conv_detail::choose_conv2d_chunk_schedule(
        T, a_tap, no, ni, is_bf16, /*is_backward=*/true, t_chunk, a_chunk);
    const bool single_pass = (t_chunk >= T && a_chunk >= a_tap);

    auto f32_opts = p_taps.options().dtype(at::kFloat);
    auto factor_opts = p_taps.options().dtype(is_bf16 ? at::kBFloat16 : at::kFloat);

    at::Tensor dw_hat_gemm;
    const void* dw_hat_base_ptr = nullptr;
    if (is_bf16) {
        if (dw_hat.scalar_type() == at::kBFloat16) {
            dw_hat_base_ptr = dw_hat.data_ptr<at::BFloat16>();
        } else {
            dw_hat_gemm = dw_hat.to(at::kBFloat16).contiguous();
            dw_hat_base_ptr = dw_hat_gemm.data_ptr<at::BFloat16>();
        }
    } else {
        dw_hat_base_ptr = dw_hat.data_ptr<float>();
    }

    const float* p_ptr = p_taps.data_ptr<float>();
    float* grad_p_ptr = grad_p.data_ptr<float>();
    const int64_t w_tap_elems = static_cast<int64_t>(no) * ni;
    const size_t ab_elem_bytes = is_bf16 ? 2u : 4u;
    constexpr int kWarpsPerBlock = 4;

    if (single_pass) {
        const unsigned int blocks_a =
            static_cast<unsigned int>((a_tap + kWarpsPerBlock - 1) / kWarpsPerBlock);
        const dim3 pair_grid(blocks_a, 2u, static_cast<unsigned int>(T));
        const dim3 red_grid(blocks_a, static_cast<unsigned int>(T));
        const int64_t stride_fo = static_cast<int64_t>(a_tap) * no;
        const int64_t stride_fi = static_cast<int64_t>(a_tap) * ni;

        at::Tensor f_o = at::empty({static_cast<int64_t>(T) * a_tap, no}, factor_opts);
        at::Tensor f_i = at::empty({static_cast<int64_t>(T) * a_tap, ni}, factor_opts);
        const void* fo_ptr = nullptr;
        const void* fi_ptr = nullptr;

        if (is_bf16) {
            auto* fo_bf = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
            auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                __nv_bfloat16, false, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_bf, fi_bf, 0, 0, a_tap, a_tap, no, ni,
                    inv_2n_speed_o, inv_2n_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_bf;
            fi_ptr = fi_bf;
        } else {
            float* fo_f = f_o.data_ptr<float>();
            float* fi_f = f_i.data_ptr<float>();
            sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                float, false, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, fo_f, fi_f, 0, 0, a_tap, a_tap, no, ni,
                    inv_2n_speed_o, inv_2n_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fo_ptr = fo_f;
            fi_ptr = fi_f;
        }

        at::Tensor u_o = at::empty({static_cast<int64_t>(T) * a_tap, no}, f32_opts);
        sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
            false, true, a_tap, no, ni,
            fi_ptr, ni, stride_fi,
            dw_hat_base_ptr, ni, w_tap_elems,
            u_o.data_ptr<float>(), no, stride_fo,
            T, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);
        f_i.reset();

        at::Tensor v_i = at::empty({static_cast<int64_t>(T) * a_tap, ni}, f32_opts);
        sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
            false, false, a_tap, ni, no,
            fo_ptr, no, stride_fo,
            dw_hat_base_ptr, ni, w_tap_elems,
            v_i.data_ptr<float>(), ni, stride_fi,
            T, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);
        f_o.reset();
        dw_hat_gemm.reset();

        sf_conv_detail::conv2d_spectral_fast_bwd_reduce_kernel<kWarpsPerBlock, false>
            <<<red_grid, kWarpsPerBlock * 32, 0, stream>>>(
                p_ptr, u_o.data_ptr<float>(), v_i.data_ptr<float>(), grad_p_ptr,
                0, 0, a_tap, a_tap, no, ni,
                inv_2n_speed_o, inv_2n_speed_i, freq_scale_o, freq_scale_i);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Bounded-scratch chunked streaming path (<= 8 MiB).
    at::Tensor f_o = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, no}, factor_opts);
    at::Tensor f_i = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, ni}, factor_opts);
    at::Tensor u_o = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, no}, f32_opts);
    at::Tensor v_i = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, ni}, f32_opts);
    float* uo_ptr = u_o.data_ptr<float>();
    float* vi_ptr = v_i.data_ptr<float>();

    for (int t0 = 0; t0 < T; t0 += t_chunk) {
        const int t_cur = std::min(t_chunk, T - t0);
        const void* dw_t_ptr = sf_conv_detail::byte_offset_ptr(
            dw_hat_base_ptr, static_cast<int64_t>(t0) * w_tap_elems, ab_elem_bytes);

        for (int a0 = 0; a0 < a_tap; a0 += a_chunk) {
            const int cur_c = std::min(a_chunk, a_tap - a0);
            const unsigned int blocks_a =
                static_cast<unsigned int>((cur_c + kWarpsPerBlock - 1) / kWarpsPerBlock);
            const dim3 pair_grid(blocks_a, 2u, static_cast<unsigned int>(t_cur));
            const dim3 red_grid(blocks_a, static_cast<unsigned int>(t_cur));
            const int64_t stride_fo = static_cast<int64_t>(cur_c) * no;
            const int64_t stride_fi = static_cast<int64_t>(cur_c) * ni;

            const void* fo_ptr = nullptr;
            const void* fi_ptr = nullptr;
            if (is_bf16) {
                auto* fo_bf = reinterpret_cast<__nv_bfloat16*>(f_o.data_ptr<at::BFloat16>());
                auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
                sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                    __nv_bfloat16, false, kWarpsPerBlock>
                    <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                        p_ptr, fo_bf, fi_bf, t0, a0, cur_c, a_tap, no, ni,
                        inv_2n_speed_o, inv_2n_speed_i);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                fo_ptr = fo_bf;
                fi_ptr = fi_bf;
            } else {
                float* fo_f = f_o.data_ptr<float>();
                float* fi_f = f_i.data_ptr<float>();
                sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                    float, false, kWarpsPerBlock>
                    <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                        p_ptr, fo_f, fi_f, t0, a0, cur_c, a_tap, no, ni,
                        inv_2n_speed_o, inv_2n_speed_i);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                fo_ptr = fo_f;
                fi_ptr = fi_f;
            }

            sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
                false, true, cur_c, no, ni,
                fi_ptr, ni, stride_fi,
                dw_t_ptr, ni, w_tap_elems,
                uo_ptr, no, stride_fo,
                t_cur, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);

            sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
                false, false, cur_c, ni, no,
                fo_ptr, no, stride_fo,
                dw_t_ptr, ni, w_tap_elems,
                vi_ptr, ni, stride_fi,
                t_cur, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);

            sf_conv_detail::conv2d_spectral_fast_bwd_reduce_kernel<kWarpsPerBlock, false>
                <<<red_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, uo_ptr, vi_ptr, grad_p_ptr,
                    t0, a0, cur_c, a_tap, no, ni,
                    inv_2n_speed_o, inv_2n_speed_i, freq_scale_o, freq_scale_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
}

// -----------------------------------------------------------------------------
// Shared-Basis Backward + Weight Recompute across all T Taps:
//   Builds A_o = amp * F_o and F_i ONCE per chunk and runs all 3 strided-batched
//   GEMMs while L2-hot:
//     1) W_hat[t] += A_o[t]^T @ F_i[t]
//     2) U_o[t]    = F_i[t] @ dW_hat[t]^T   (unscaled -> exact da/dco/dso even if amp==0!)
//     3) V_i_s[t]  = A_o[t] @ dW_hat[t]     (pre-scaled by amp -> exact dci/dsi!)
// -----------------------------------------------------------------------------
inline void launch_conv2d_spectral_fast_bwd_shared(
    const at::Tensor& p_taps,
    const at::Tensor& dw_hat,
    at::Tensor& w_hat_out,
    at::Tensor& grad_p,
    int T,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream) {
    const int a_tap = sf_conv_detail::extract_atoms_per_tap(
        p_taps, T, "launch_conv2d_spectral_fast_bwd_shared");
    TORCH_CHECK(no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
                "launch_conv2d_spectral_fast_bwd_shared requires no, ni >= 8 divisible by 4");
    const int64_t expected_w = static_cast<int64_t>(T) * no * ni;
    TORCH_CHECK(dw_hat.is_cuda() && dw_hat.is_contiguous() && dw_hat.device() == p_taps.device() &&
                dw_hat.numel() == expected_w,
                "launch_conv2d_spectral_fast_bwd_shared requires contiguous dw_hat[T, no, ni]");
    TORCH_CHECK(w_hat_out.is_cuda() && w_hat_out.is_contiguous() &&
                w_hat_out.device() == p_taps.device() && w_hat_out.numel() == expected_w,
                "launch_conv2d_spectral_fast_bwd_shared requires contiguous w_hat_out[T, no, ni]");
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const bool out_bf16 = (w_hat_out.scalar_type() == at::kBFloat16);
    TORCH_CHECK(dw_hat.scalar_type() == at::kFloat ||
                (is_bf16 && dw_hat.scalar_type() == at::kBFloat16),
                "launch_conv2d_spectral_fast_bwd_shared requires FP32 dw_hat (or BF16 in BF16 mode)");
    TORCH_CHECK(w_hat_out.scalar_type() == at::kFloat || (out_bf16 && is_bf16),
                "launch_conv2d_spectral_fast_bwd_shared requires FP32 w_hat_out (or BF16 in BF16 mode)");
    TORCH_CHECK(grad_p.is_cuda() && grad_p.is_contiguous() && grad_p.device() == p_taps.device() &&
                grad_p.scalar_type() == at::kFloat && grad_p.numel() == p_taps.numel(),
                "launch_conv2d_spectral_fast_bwd_shared requires contiguous FP32 grad_p matching p_taps");

    c10::cuda::CUDAGuard device_guard(p_taps.device());
    const c10::DeviceIndex dev_idx = p_taps.device().index();
    sf_conv_detail::ScopedStreamBind stream_bind(dev_idx, stream);

    if (a_tap == 0) {
        const size_t elem_bytes = out_bf16 ? 2u : 4u;
        C10_CUDA_CHECK(cudaMemsetAsync(
            w_hat_out.data_ptr(), 0,
            static_cast<size_t>(expected_w) * elem_bytes,
            stream));
        return;
    }

    const double inv_speed_o = split_fourier_inv_speed(no);
    const double inv_speed_i = split_fourier_inv_speed(ni);
    const double inv_2n_speed_o = inv_speed_o / (2.0 * static_cast<double>(no));
    const double inv_2n_speed_i = inv_speed_i / (2.0 * static_cast<double>(ni));
    const float freq_scale_o = static_cast<float>((kPi / static_cast<double>(no)) * inv_speed_o);
    const float freq_scale_i = static_cast<float>((kPi / static_cast<double>(ni)) * inv_speed_i);

    int t_chunk = 0, a_chunk = 0;
    sf_conv_detail::choose_conv2d_chunk_schedule(
        T, a_tap, no, ni, is_bf16, /*is_backward=*/true, t_chunk, a_chunk);
    const bool single_a_chunk = (a_chunk >= a_tap);
    const bool single_pass = (t_chunk >= T && single_a_chunk);
    const bool direct_bf16_w = (out_bf16 && single_a_chunk);

    auto f32_opts = p_taps.options().dtype(at::kFloat);
    auto factor_opts = p_taps.options().dtype(is_bf16 ? at::kBFloat16 : at::kFloat);

    at::Tensor w_hat_3d = w_hat_out.view({T, no, ni});
    at::Tensor w_hat_acc;
    if (out_bf16 && !direct_bf16_w) {
        w_hat_acc = at::empty({t_chunk, no, ni}, f32_opts);
    }

    at::Tensor dw_hat_gemm;
    const void* dw_hat_base_ptr = nullptr;
    if (is_bf16) {
        if (dw_hat.scalar_type() == at::kBFloat16) {
            dw_hat_base_ptr = dw_hat.data_ptr<at::BFloat16>();
        } else {
            dw_hat_gemm = dw_hat.to(at::kBFloat16).contiguous();
            dw_hat_base_ptr = dw_hat_gemm.data_ptr<at::BFloat16>();
        }
    } else {
        dw_hat_base_ptr = dw_hat.data_ptr<float>();
    }

    const float* p_ptr = p_taps.data_ptr<float>();
    float* grad_p_ptr = grad_p.data_ptr<float>();
    const int64_t w_tap_elems = static_cast<int64_t>(no) * ni;
    const size_t ab_elem_bytes = is_bf16 ? 2u : 4u;
    const size_t w_elem_bytes = direct_bf16_w ? 2u : 4u;
    const cudaDataType_t w_c_type = direct_bf16_w ? CUDA_R_16BF : CUDA_R_32F;
    constexpr int kWarpsPerBlock = 4;

    if (single_pass) {
        const unsigned int blocks_a =
            static_cast<unsigned int>((a_tap + kWarpsPerBlock - 1) / kWarpsPerBlock);
        const dim3 pair_grid(blocks_a, 2u, static_cast<unsigned int>(T));
        const dim3 red_grid(blocks_a, static_cast<unsigned int>(T));
        const int64_t stride_fo = static_cast<int64_t>(a_tap) * no;
        const int64_t stride_fi = static_cast<int64_t>(a_tap) * ni;

        at::Tensor a_o = at::empty({static_cast<int64_t>(T) * a_tap, no}, factor_opts);
        at::Tensor f_i = at::empty({static_cast<int64_t>(T) * a_tap, ni}, factor_opts);
        const void* ao_ptr = nullptr;
        const void* fi_ptr = nullptr;

        if (is_bf16) {
            auto* ao_bf = reinterpret_cast<__nv_bfloat16*>(a_o.data_ptr<at::BFloat16>());
            auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
            sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                __nv_bfloat16, true, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, ao_bf, fi_bf, 0, 0, a_tap, a_tap, no, ni,
                    inv_2n_speed_o, inv_2n_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            ao_ptr = ao_bf;
            fi_ptr = fi_bf;
        } else {
            float* ao_f = a_o.data_ptr<float>();
            float* fi_f = f_i.data_ptr<float>();
            sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                float, true, kWarpsPerBlock>
                <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, ao_f, fi_f, 0, 0, a_tap, a_tap, no, ni,
                    inv_2n_speed_o, inv_2n_speed_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            ao_ptr = ao_f;
            fi_ptr = fi_f;
        }

        // GEMM 1: W_hat[t] = A_o[t]^T @ F_i[t]
        sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
            true, false, no, ni, a_tap,
            ao_ptr, no, stride_fo,
            fi_ptr, ni, stride_fi,
            w_hat_out.data_ptr(), ni, w_tap_elems,
            T, prec, w_c_type, 1.0f, 0.0f, dev_idx, stream);

        // GEMM 2: U_o[t] = F_i[t] @ dW_hat[t]^T
        at::Tensor u_o = at::empty({static_cast<int64_t>(T) * a_tap, no}, f32_opts);
        sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
            false, true, a_tap, no, ni,
            fi_ptr, ni, stride_fi,
            dw_hat_base_ptr, ni, w_tap_elems,
            u_o.data_ptr<float>(), no, stride_fo,
            T, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);
        f_i.reset();  // Early release before allocating V_i_scaled!

        // GEMM 3: V_i_scaled[t] = A_o[t] @ dW_hat[t]
        at::Tensor v_i = at::empty({static_cast<int64_t>(T) * a_tap, ni}, f32_opts);
        sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
            false, false, a_tap, ni, no,
            ao_ptr, no, stride_fo,
            dw_hat_base_ptr, ni, w_tap_elems,
            v_i.data_ptr<float>(), ni, stride_fi,
            T, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);
        a_o.reset();
        dw_hat_gemm.reset();

        sf_conv_detail::conv2d_spectral_fast_bwd_reduce_kernel<kWarpsPerBlock, true>
            <<<red_grid, kWarpsPerBlock * 32, 0, stream>>>(
                p_ptr, u_o.data_ptr<float>(), v_i.data_ptr<float>(), grad_p_ptr,
                0, 0, a_tap, a_tap, no, ni,
                inv_2n_speed_o, inv_2n_speed_i, freq_scale_o, freq_scale_i);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Bounded-scratch chunked streaming path (<= 8 MiB).
    at::Tensor a_o = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, no}, factor_opts);
    at::Tensor f_i = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, ni}, factor_opts);
    at::Tensor u_o = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, no}, f32_opts);
    at::Tensor v_i = at::empty({static_cast<int64_t>(t_chunk) * a_chunk, ni}, f32_opts);
    float* uo_ptr = u_o.data_ptr<float>();
    float* vi_ptr = v_i.data_ptr<float>();

    for (int t0 = 0; t0 < T; t0 += t_chunk) {
        const int t_cur = std::min(t_chunk, T - t0);
        const void* dw_t_ptr = sf_conv_detail::byte_offset_ptr(
            dw_hat_base_ptr, static_cast<int64_t>(t0) * w_tap_elems, ab_elem_bytes);
        void* w_c_base_ptr = (out_bf16 && !direct_bf16_w)
            ? static_cast<void*>(w_hat_acc.data_ptr<float>())
            : sf_conv_detail::byte_offset_ptr(
                  w_hat_out.data_ptr(), static_cast<int64_t>(t0) * w_tap_elems, w_elem_bytes);

        for (int a0 = 0; a0 < a_tap; a0 += a_chunk) {
            const int cur_c = std::min(a_chunk, a_tap - a0);
            const unsigned int blocks_a =
                static_cast<unsigned int>((cur_c + kWarpsPerBlock - 1) / kWarpsPerBlock);
            const dim3 pair_grid(blocks_a, 2u, static_cast<unsigned int>(t_cur));
            const dim3 red_grid(blocks_a, static_cast<unsigned int>(t_cur));
            const int64_t stride_fo = static_cast<int64_t>(cur_c) * no;
            const int64_t stride_fi = static_cast<int64_t>(cur_c) * ni;

            const void* ao_ptr = nullptr;
            const void* fi_ptr = nullptr;
            if (is_bf16) {
                auto* ao_bf = reinterpret_cast<__nv_bfloat16*>(a_o.data_ptr<at::BFloat16>());
                auto* fi_bf = reinterpret_cast<__nv_bfloat16*>(f_i.data_ptr<at::BFloat16>());
                sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                    __nv_bfloat16, true, kWarpsPerBlock>
                    <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                        p_ptr, ao_bf, fi_bf, t0, a0, cur_c, a_tap, no, ni,
                        inv_2n_speed_o, inv_2n_speed_i);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                ao_ptr = ao_bf;
                fi_ptr = fi_bf;
            } else {
                float* ao_f = a_o.data_ptr<float>();
                float* fi_f = f_i.data_ptr<float>();
                sf_conv_detail::build_conv2d_spectral_basis_pair_kernel<
                    float, true, kWarpsPerBlock>
                    <<<pair_grid, kWarpsPerBlock * 32, 0, stream>>>(
                        p_ptr, ao_f, fi_f, t0, a0, cur_c, a_tap, no, ni,
                        inv_2n_speed_o, inv_2n_speed_i);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                ao_ptr = ao_f;
                fi_ptr = fi_f;
            }

            // GEMM 1: W_hat[t] += A_o[t]^T @ F_i[t]
            sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
                true, false, no, ni, cur_c,
                ao_ptr, no, stride_fo,
                fi_ptr, ni, stride_fi,
                w_c_base_ptr, ni, w_tap_elems,
                t_cur, prec, w_c_type,
                1.0f, (a0 == 0) ? 0.0f : 1.0f,
                dev_idx, stream);

            // GEMM 2: U_o[t] = F_i[t] @ dW_hat[t]^T
            sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
                false, true, cur_c, no, ni,
                fi_ptr, ni, stride_fi,
                dw_t_ptr, ni, w_tap_elems,
                uo_ptr, no, stride_fo,
                t_cur, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);

            // GEMM 3: V_i_scaled[t] = A_o[t] @ dW_hat[t]
            sf_conv_detail::cublas_gemm_strided_batched_ex_raw(
                false, false, cur_c, ni, no,
                ao_ptr, no, stride_fo,
                dw_t_ptr, ni, w_tap_elems,
                vi_ptr, ni, stride_fi,
                t_cur, prec, CUDA_R_32F, 1.0f, 0.0f, dev_idx, stream);

            sf_conv_detail::conv2d_spectral_fast_bwd_reduce_kernel<kWarpsPerBlock, true>
                <<<red_grid, kWarpsPerBlock * 32, 0, stream>>>(
                    p_ptr, uo_ptr, vi_ptr, grad_p_ptr,
                    t0, a0, cur_c, a_tap, no, ni,
                    inv_2n_speed_o, inv_2n_speed_i, freq_scale_o, freq_scale_i);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        if (out_bf16 && !direct_bf16_w) {
            w_hat_3d.narrow(0, t0, t_cur).copy_(w_hat_acc.narrow(0, 0, t_cur));
        }
    }
}

}  // namespace conv2d
}  // namespace split_fourier
}  // namespace torchcst
