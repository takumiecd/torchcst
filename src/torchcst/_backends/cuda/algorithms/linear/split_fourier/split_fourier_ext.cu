// PyBind11 CUDA extension for Split Fourier Linear forward/backward paths (v5 Extreme Squeeze).
// All device launches execute asynchronously on the current CUDA stream without
// host synchronization, keeping every path compatible with CUDA Graph capture.

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

#include "arch_traits.cuh"
#include "hopper_blackwell_mma.cuh"
#include "half_bin_transform.cuh"
#include "spectral_weight.cuh"
#include "spectral_fast_gemm.cuh"
#include "spatial_direct.cuh"
#include "matrix_free.cuh"
#include "nufft_large_n.cuh"
#include "weight_grid_transform.cuh"
#include "fp8_gemm.cuh"

namespace {

namespace weight_grid = torchcst::split_fourier::weight_grid_detail;

using torchcst::split_fourier::PrecisionMode;
using torchcst::split_fourier::cublas_gemm_ex_raw;
using torchcst::split_fourier::cublaslt_fp8_gemm;
using torchcst::split_fourier::current_sm_arch;
using torchcst::split_fourier::dual_quantize_and_transpose_fp8;
using torchcst::split_fourier::quantize_to_fp8;
using torchcst::split_fourier::transpose_fp8;
using torchcst::split_fourier::transpose_quantize_to_fp8;
using torchcst::split_fourier::launch_matrix_free_backward;
using torchcst::split_fourier::launch_matrix_free_forward;
using torchcst::split_fourier::launch_nufft_backward;
using torchcst::split_fourier::launch_nufft_forward;
using torchcst::split_fourier::launch_spatial_direct_backward;
using torchcst::split_fourier::launch_spatial_direct_forward;
using torchcst::split_fourier::launch_spectral_fast_backward;
using torchcst::split_fourier::launch_spectral_fast_bwd_shared;
using torchcst::split_fourier::launch_spectral_fast_forward;
using torchcst::split_fourier::launch_spectral_weight_backward;
using torchcst::split_fourier::launch_spectral_weight_forward;
using torchcst::split_fourier::normalize_sm_arch;
using torchcst::split_fourier::spatial_to_spectral;
using torchcst::split_fourier::spatial_weight_to_spectral;
using torchcst::split_fourier::spectral_to_spatial;
using torchcst::split_fourier::spectral_weight_to_spatial;

inline PrecisionMode parse_precision(int prec_mode, bool allow_fp8 = false) {
    const int max_mode = allow_fp8 ? 3 : 2;
    TORCH_CHECK(
        prec_mode >= 0 && prec_mode <= max_mode,
        allow_fp8
            ? "prec_mode must be 0 (FP32_EXACT), 1 (TF32), 2 (BF16), or 3 (FP8), got "
            : "prec_mode must be 0 (FP32_EXACT), 1 (TF32), or 2 (BF16), got ",
        prec_mode
    );
    return static_cast<PrecisionMode>(prec_mode);
}

inline void check_dims(int no, int ni) {
    TORCH_CHECK(
        no >= 8 && (no % 4 == 0) && ni >= 8 && (ni % 4 == 0),
        "split_fourier requires out_features and in_features >= 8 and divisible by 4, got (",
        no,
        ", ",
        ni,
        ")"
    );
}

inline void check_params(const at::Tensor& p) {
    TORCH_CHECK(
        p.is_cuda() && p.is_contiguous() && p.dim() == 2 && p.size(1) == 5,
        "expected contiguous CUDA parameters tensor of shape [A, 5]"
    );
    TORCH_CHECK(
        p.scalar_type() == torch::kFloat32,
        "split_fourier parameters must be float32"
    );
}

inline void check_input_matrix(const at::Tensor& x, const at::Tensor& p, int cols, const char* name) {
    TORCH_CHECK(
        x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.size(1) == cols,
        "expected contiguous CUDA ",
        name,
        " tensor of shape [B, ",
        cols,
        "]"
    );
    TORCH_CHECK(x.device() == p.device(), name, " and parameters must be on the same CUDA device");
    TORCH_CHECK(
        x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kBFloat16,
        name,
        " must be float32 or bfloat16"
    );
}

// -----------------------------------------------------------------------------
// v5 Vectorized float4 -> uint2 (4x BF16) Cast Kernels (replaces slow
// at::native::bfloat16_copy_kernel_cuda ~20x faster, 100% CUDA Graph safe!)
// -----------------------------------------------------------------------------

__device__ __forceinline__ void store_f32x4_as_bf16x4(
    __nv_bfloat16* __restrict__ dst_base, int64_t vec_idx, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&lo);
    packed.y = *reinterpret_cast<const uint32_t*>(&hi);
    reinterpret_cast<uint2*>(dst_base)[vec_idx] = packed;
#else
    (void)dst_base;
    (void)vec_idx;
    (void)v;
#endif
}

__global__ __launch_bounds__(256, 4) void fast_f32_to_bf16_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t numel) {
    const int64_t vec_n = numel >> 2;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < vec_n;
         idx += stride) {
        store_f32x4_as_bf16x4(dst, idx, __ldg(src4 + idx));
    }

    if (blockIdx.x == 0) {
        const int64_t rem = numel & 3;
        if (threadIdx.x < rem) {
            const int64_t i = (vec_n << 2) + threadIdx.x;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            dst[i] = __float2bfloat16_rn(__ldg(src + i));
#endif
        }
    }
}

__global__ __launch_bounds__(256, 4) void fast_dual_f32_to_bf16_kernel(
    const float* __restrict__ src0,
    __nv_bfloat16* __restrict__ dst0,
    int64_t n0,
    const float* __restrict__ src1,
    __nv_bfloat16* __restrict__ dst1,
    int64_t n1) {
    const int64_t v0 = n0 >> 2;
    const int64_t v1 = n1 >> 2;
    const int64_t total_v = v0 + v1;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const float4* __restrict__ src0_4 = reinterpret_cast<const float4*>(src0);
    const float4* __restrict__ src1_4 = reinterpret_cast<const float4*>(src1);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_v;
         idx += stride) {
        if (idx < v0) {
            store_f32x4_as_bf16x4(dst0, idx, __ldg(src0_4 + idx));
        } else {
            const int64_t j = idx - v0;
            store_f32x4_as_bf16x4(dst1, j, __ldg(src1_4 + j));
        }
    }

    if (blockIdx.x == 0) {
        const int64_t rem0 = n0 & 3;
        if (threadIdx.x < rem0) {
            const int64_t i = (v0 << 2) + threadIdx.x;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            dst0[i] = __float2bfloat16_rn(__ldg(src0 + i));
#endif
        }
        const int64_t rem1 = n1 & 3;
        if (threadIdx.x < rem1) {
            const int64_t i = (v1 << 2) + threadIdx.x;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            dst1[i] = __float2bfloat16_rn(__ldg(src1 + i));
#endif
        }
    }
}

inline at::Tensor fast_f32_to_bf16(const at::Tensor& src) {
    at::Tensor dst = at::empty_like(src, src.options().dtype(torch::kBFloat16));
    const int64_t numel = src.numel();
    if (numel == 0) {
        return dst;
    }
    const float* src_ptr = src.data_ptr<float>();
    auto* dst_ptr = reinterpret_cast<__nv_bfloat16*>(dst.data_ptr<at::BFloat16>());
    if ((reinterpret_cast<uintptr_t>(src_ptr) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_ptr) & 7u) != 0u) {
        return src.to(torch::kBFloat16);
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(src.device().index()).stream();
    const int64_t vec_n = numel >> 2;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
    fast_f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(src_ptr, dst_ptr, numel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}

inline std::pair<at::Tensor, at::Tensor> fast_dual_f32_to_bf16(
    const at::Tensor& src0, const at::Tensor& src1) {
    const bool s0_f32 = (src0.scalar_type() == torch::kFloat32);
    const bool s1_f32 = (src1.scalar_type() == torch::kFloat32);
    if (!s0_f32 && !s1_f32) {
        return {src0, src1};
    }
    if (s0_f32 && s1_f32 && src0.is_contiguous() && src1.is_contiguous()) {
        at::Tensor dst0 = at::empty_like(src0, src0.options().dtype(torch::kBFloat16));
        at::Tensor dst1 = at::empty_like(src1, src1.options().dtype(torch::kBFloat16));
        const int64_t n0 = src0.numel();
        const int64_t n1 = src1.numel();
        if (n0 == 0 && n1 == 0) {
            return {std::move(dst0), std::move(dst1)};
        }
        const float* p0 = src0.data_ptr<float>();
        const float* p1 = src1.data_ptr<float>();
        auto* q0 = reinterpret_cast<__nv_bfloat16*>(dst0.data_ptr<at::BFloat16>());
        auto* q1 = reinterpret_cast<__nv_bfloat16*>(dst1.data_ptr<at::BFloat16>());
        const bool aligned =
            ((reinterpret_cast<uintptr_t>(p0) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(p1) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(q0) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(q1) & 7u) == 0u);
        if (aligned) {
            cudaStream_t stream = at::cuda::getCurrentCUDAStream(src0.device().index()).stream();
            const int64_t total_v = (n0 >> 2) + (n1 >> 2);
            constexpr int kThreads = 256;
            const unsigned int blocks = static_cast<unsigned int>(
                std::max<int64_t>(1, std::min<int64_t>((total_v + kThreads - 1) / kThreads, 4096)));
            fast_dual_f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(p0, q0, n0, p1, q1, n1);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return {std::move(dst0), std::move(dst1)};
        }
    }
    return {
        s0_f32 ? (src0.is_contiguous() && src0.numel() >= 1024 ? fast_f32_to_bf16(src0) : src0.to(torch::kBFloat16)) : src0,
        s1_f32 ? (src1.is_contiguous() && src1.numel() >= 1024 ? fast_f32_to_bf16(src1) : src1.to(torch::kBFloat16)) : src1,
    };
}

inline at::Tensor cast_if_needed(const at::Tensor& t, c10::ScalarType dtype) {
    if (t.scalar_type() == dtype) {
        return t;
    }
    if (t.is_cuda() && t.is_contiguous() &&
        t.scalar_type() == torch::kFloat32 && dtype == torch::kBFloat16 &&
        t.numel() >= 1024) {
        return fast_f32_to_bf16(t);
    }
    if (!t.is_contiguous() && t.dim() == 2 && t.t().is_contiguous()) {
        at::Tensor t_trans = t.t();
        if (t_trans.is_cuda() &&
            t_trans.scalar_type() == torch::kFloat32 && dtype == torch::kBFloat16 &&
            t_trans.numel() >= 1024) {
            return fast_f32_to_bf16(t_trans).t();
        }
        return t_trans.to(dtype).t();
    }
    return t.to(dtype);
}

// Harmonic-mean spectral vs spatial crossover for arbitrary rectangular (no, ni):
//   Spectral FFT elements: B * (no + ni)
//   Spatial  FFT elements: 2 * no * ni
// Reduces cleanly to B < n / 2 when no == ni == n.
inline bool prefer_spectral_space_mm(int64_t batch, int no, int ni, bool return_weight) {
    if (return_weight) {
        return false;
    }
    const int64_t lhs = batch * static_cast<int64_t>(no + ni);
    const int64_t rhs = static_cast<int64_t>(no) * static_cast<int64_t>(ni);
    return lhs < rhs;
}

inline bool is_power_of_two_fast_fft(int n) {
    return n >= 8 && n <= 1024 && ((n & (n - 1)) == 0);
}

// Inspect a 2D tensor's row-major / pure-transpose layout without copying.
struct MatrixLayout2D {
    at::Tensor storage;
    bool transposed;
    int ld;
};

inline MatrixLayout2D prepare_gemm_operand(const at::Tensor& t, c10::ScalarType dtype) {
    at::Tensor typed = cast_if_needed(t, dtype);
    if (typed.is_contiguous()) {
        int ld = static_cast<int>(typed.size(1));
        return MatrixLayout2D{std::move(typed), false, ld};
    }
    if (typed.stride(1) == 1 && typed.stride(0) >= typed.size(1)) {
        int ld = static_cast<int>(typed.stride(0));
        return MatrixLayout2D{std::move(typed), false, ld};
    }
    if (typed.stride(0) == 1 && typed.stride(1) >= typed.size(0)) {
        int ld = static_cast<int>(typed.stride(1));
        return MatrixLayout2D{std::move(typed), true, ld};
    }
    at::Tensor contig = typed.contiguous();
    int ld = static_cast<int>(contig.size(1));
    return MatrixLayout2D{std::move(contig), false, ld};
}

// Execute C = A @ B via direct cublasGemmEx with explicit precision contract:
//   FP32_EXACT -> CUBLAS_COMPUTE_32F_PEDANTIC (strict IEEE FP32, never TF32)
//   TF32       -> CUBLAS_COMPUTE_32F_FAST_TF32 (native TF32 Tensor Cores)
//   BF16       -> native BF16 Tensor Cores writing DIRECTLY to FP32 or BF16 C
inline at::Tensor guarded_mm(
    const at::Tensor& a,
    const at::Tensor& b,
    PrecisionMode prec,
    c10::ScalarType out_dtype
) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0),
                "guarded_mm dimension mismatch");
    const int M = static_cast<int>(a.size(0));
    const int K = static_cast<int>(a.size(1));
    const int N = static_cast<int>(b.size(1));
    const c10::DeviceIndex dev_idx = a.device().index();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

    if (M == 0 || N == 0) {
        return at::empty({M, N}, a.options().dtype(out_dtype));
    }
    if (K == 0) {
        return at::zeros({M, N}, a.options().dtype(out_dtype));
    }

    if (prec == PrecisionMode::BF16) {
        MatrixLayout2D op_a = prepare_gemm_operand(a, torch::kBFloat16);
        MatrixLayout2D op_b = prepare_gemm_operand(b, torch::kBFloat16);
        const bool out_f32 = (out_dtype == torch::kFloat32);
        TORCH_CHECK(out_f32 || out_dtype == torch::kBFloat16,
                    "guarded_mm BF16 supports float32 or bfloat16 output");

        at::Tensor out = at::empty({M, N}, a.options().dtype(out_dtype));
        const void* a_ptr = op_a.storage.data_ptr<at::BFloat16>();
        const void* b_ptr = op_b.storage.data_ptr<at::BFloat16>();
        void* c_ptr = out_f32
            ? static_cast<void*>(out.data_ptr<float>())
            : static_cast<void*>(out.data_ptr<at::BFloat16>());
        cublas_gemm_ex_raw(
            op_a.transposed,
            op_b.transposed,
            M,
            N,
            K,
            a_ptr,
            op_a.ld,
            b_ptr,
            op_b.ld,
            c_ptr,
            N,
            PrecisionMode::BF16,
            out_f32 ? CUDA_R_32F : CUDA_R_16BF,
            /*alpha=*/1.0f,
            /*beta=*/0.0f,
            dev_idx,
            stream);
        return out;
    }

    MatrixLayout2D op_a = prepare_gemm_operand(a, torch::kFloat32);
    MatrixLayout2D op_b = prepare_gemm_operand(b, torch::kFloat32);
    at::Tensor out_f32 = at::empty({M, N}, a.options().dtype(torch::kFloat32));
    cublas_gemm_ex_raw(
        op_a.transposed,
        op_b.transposed,
        M,
        N,
        K,
        op_a.storage.data_ptr<float>(),
        op_a.ld,
        op_b.storage.data_ptr<float>(),
        op_b.ld,
        out_f32.data_ptr<float>(),
        N,
        prec,
        CUDA_R_32F,
        /*alpha=*/1.0f,
        /*beta=*/0.0f,
        dev_idx,
        stream);
    return cast_if_needed(out_f32, out_dtype);
}

// Execute out = A @ B + beta * out in-place into a row-major (possibly strided) FP32 matrix.
inline void guarded_mm_into(
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& out,
    PrecisionMode prec,
    float beta
) {
    TORCH_CHECK(
        a.dim() == 2 && b.dim() == 2 && out.dim() == 2 &&
            a.size(1) == b.size(0) && out.size(0) == a.size(0) && out.size(1) == b.size(1),
        "guarded_mm_into dimension mismatch"
    );
    TORCH_CHECK(
        out.is_cuda() && out.scalar_type() == torch::kFloat32 &&
            out.stride(1) == 1 && out.stride(0) >= out.size(1),
        "guarded_mm_into requires row-major float32 CUDA output tensor"
    );
    const int M = static_cast<int>(a.size(0));
    const int K = static_cast<int>(a.size(1));
    const int N = static_cast<int>(b.size(1));
    if (M == 0 || N == 0) {
        return;
    }
    if (K == 0) {
        if (beta == 0.0f) {
            out.zero_();
        }
        return;
    }
    const int ldc = static_cast<int>(out.stride(0));
    const c10::DeviceIndex dev_idx = a.device().index();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

    if (prec == PrecisionMode::BF16) {
        MatrixLayout2D op_a = prepare_gemm_operand(a, torch::kBFloat16);
        MatrixLayout2D op_b = prepare_gemm_operand(b, torch::kBFloat16);
        cublas_gemm_ex_raw(
            op_a.transposed,
            op_b.transposed,
            M,
            N,
            K,
            op_a.storage.data_ptr<at::BFloat16>(),
            op_a.ld,
            op_b.storage.data_ptr<at::BFloat16>(),
            op_b.ld,
            out.data_ptr<float>(),
            ldc,
            PrecisionMode::BF16,
            CUDA_R_32F,
            /*alpha=*/1.0f,
            beta,
            dev_idx,
            stream);
        return;
    }

    MatrixLayout2D op_a = prepare_gemm_operand(a, torch::kFloat32);
    MatrixLayout2D op_b = prepare_gemm_operand(b, torch::kFloat32);
    cublas_gemm_ex_raw(
        op_a.transposed,
        op_b.transposed,
        M,
        N,
        K,
        op_a.storage.data_ptr<float>(),
        op_a.ld,
        op_b.storage.data_ptr<float>(),
        op_b.ld,
        out.data_ptr<float>(),
        ldc,
        prec,
        CUDA_R_32F,
        /*alpha=*/1.0f,
        beta,
        dev_idx,
        stream);
}

// -----------------------------------------------------------------------------
// Architecture-Aware AUTO Dispatch Heuristic (SM80/86, SM89, SM90a, SM100a, SM120a)
// -----------------------------------------------------------------------------
enum class AutoMode : int {
    SPECTRAL_WEIGHT = 0,
    SPATIAL_DIRECT = 1,
    MATRIX_FREE = 2,
};

inline AutoMode select_auto_mode_for_sm(
    int no,
    int ni,
    int64_t batch,
    int64_t atoms,
    PrecisionMode prec,
    bool retain_weight,
    int sm_arch
) {
    (void)atoms;
    (void)prec;
    const int sm = normalize_sm_arch(sm_arch);
    const int max_n = std::max(no, ni);
    const int64_t w_elems = static_cast<int64_t>(no) * static_cast<int64_t>(ni);
    const int64_t w_bytes_f32 = w_elems * 4LL;
    const bool fast_fft_both = is_power_of_two_fast_fft(no) && is_power_of_two_fast_fft(ni);

    // v5 retuned dispatch: power-of-2 n=128, 256 route to SPECTRAL_WEIGHT (1.4x faster
    // than SPATIAL_DIRECT in v4/v5!), while SPATIAL_DIRECT remains preferred for tiny
    // max_n <= 64 or non-power-of-2 widths <= 256 (which avoid cuFFT fallback).
    if (sm >= 1200) {
        if ((fast_fft_both && max_n <= 64 && batch >= 128LL) ||
            (!fast_fft_both && max_n <= 256 && batch >= 64LL)) {
            return AutoMode::SPATIAL_DIRECT;
        }
    } else {
        if ((fast_fft_both && max_n <= 64 && batch >= 256LL) ||
            (!fast_fft_both && max_n <= 256 && batch >= 128LL)) {
            return AutoMode::SPATIAL_DIRECT;
        }
    }

    if (!retain_weight) {
        const bool datacenter_hbm =
            (sm == 800 || sm == 900 || sm == 1000 || sm == 1010 || sm == 1030);
        const int64_t exact_w_budget_bytes =
            datacenter_hbm ? (16LL * 1024LL * 1024LL) : (8LL * 1024LL * 1024LL);

        if (max_n >= 2048 && w_bytes_f32 > exact_w_budget_bytes) {
            return AutoMode::MATRIX_FREE;
        }
        if (max_n >= 1024 && (2LL * batch * static_cast<int64_t>(no + ni) < w_elems)) {
            return AutoMode::MATRIX_FREE;
        }
    }

    return AutoMode::SPECTRAL_WEIGHT;
}

inline const char* auto_mode_name(AutoMode mode) {
    switch (mode) {
        case AutoMode::SPATIAL_DIRECT:
            return "spatial_direct";
        case AutoMode::MATRIX_FREE:
            return "matrix_free";
        case AutoMode::SPECTRAL_WEIGHT:
        default:
            return "spectral_weight";
    }
}

// -----------------------------------------------------------------------------
// 1. Spectral-Weight Path (v4: Shared-Basis Backward + High-Occupancy 2D FFT)
// -----------------------------------------------------------------------------

at::Tensor spectral_weight_make_w(const at::Tensor& p, int no, int ni, int prec_mode) {
    check_dims(no, ni);
    check_params(p);
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    auto f32_opts = p.options().dtype(torch::kFloat32);
    at::Tensor w_hat = at::empty({no, ni}, f32_opts);
    launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor w = at::empty({no, ni}, f32_opts);
    spectral_weight_to_spatial(w_hat, w, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w;
}

std::tuple<at::Tensor, std::optional<at::Tensor>> spectral_weight_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& p,
    int no,
    int ni,
    int prec_mode,
    bool return_weight
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t batch = x.size(0);
    auto f32_opts = p.options().dtype(torch::kFloat32);
    auto bf16_opts = p.options().dtype(torch::kBFloat16);
    const bool is_bf16 = (prec == PrecisionMode::BF16);

    const bool use_spectral_mm = prefer_spectral_space_mm(batch, no, ni, return_weight);
    if (use_spectral_mm) {
        at::Tensor w_hat = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
        launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor x_hat = at::empty({batch, ni}, is_bf16 ? bf16_opts : f32_opts);
        spatial_to_spectral(x, x_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor y_hat = guarded_mm(x_hat, w_hat.t(), prec, torch::kFloat32);
        w_hat.reset();
        x_hat.reset();

        at::Tensor y = at::empty({batch, no}, x.options());
        spectral_to_spatial(y_hat, y, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::move(y), std::nullopt);
    }

    at::Tensor w_hat = at::empty({no, ni}, f32_opts);
    launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (is_bf16 && !return_weight) {
        at::Tensor w_bf16 = at::empty({no, ni}, bf16_opts);
        spectral_weight_to_spatial(w_hat, w_bf16, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        w_hat.reset();

        at::Tensor y = guarded_mm(x, w_bf16.t(), prec, x.scalar_type());
        return std::make_tuple(std::move(y), std::nullopt);
    }

    at::Tensor w = at::empty({no, ni}, f32_opts);
    spectral_weight_to_spatial(w_hat, w, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    w_hat.reset();

    at::Tensor y = guarded_mm(x, w.t(), prec, x.scalar_type());
    if (return_weight) {
        return std::make_tuple(std::move(y), std::optional<at::Tensor>(std::move(w)));
    }
    return std::make_tuple(std::move(y), std::nullopt);
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> spectral_weight_linear_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    int prec_mode,
    std::optional<at::Tensor> optional_w
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    check_input_matrix(dy, p, no, "dy");
    TORCH_CHECK(dy.size(0) == x.size(0), "dy batch size must match x");
    TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy dtype must match x");

    if (!compute_dx && !compute_dp) {
        return std::make_tuple(std::nullopt, std::nullopt);
    }

    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t batch = x.size(0);
    const int64_t atoms = p.size(0);
    auto f32_opts = p.options().dtype(torch::kFloat32);
    auto bf16_opts = p.options().dtype(torch::kBFloat16);
    const bool is_bf16 = (prec == PrecisionMode::BF16);

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;

    if (optional_w.has_value()) {
        const at::Tensor& w = *optional_w;
        TORCH_CHECK(
            w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
                w.size(0) == no && w.size(1) == ni &&
                (w.scalar_type() == torch::kFloat32 ||
                 (is_bf16 && w.scalar_type() == torch::kBFloat16)) &&
                w.device() == p.device(),
            "optional_w must be a contiguous float32 (or bfloat16 in BF16 mode) CUDA tensor [no, ni]"
        );
        at::Tensor dy_gemm;
        at::Tensor x_gemm;
        if (is_bf16 && compute_dx && compute_dp) {
            auto pair = fast_dual_f32_to_bf16(dy, x);
            dy_gemm = std::move(pair.first);
            x_gemm = std::move(pair.second);
        } else {
            dy_gemm = dy;
            x_gemm = x;
        }
        if (compute_dx) {
            dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        }
        if (compute_dp) {
            at::Tensor dw = guarded_mm(dy_gemm.t(), x_gemm, prec, torch::kFloat32);
            dy_gemm.reset();
            x_gemm.reset();
            at::Tensor dw_hat = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
            spatial_weight_to_spectral(dw, dw_hat, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dw.reset();

            at::Tensor grad_p = at::empty({atoms, 5}, f32_opts);
            launch_spectral_fast_backward(p, dw_hat, grad_p, no, ni, prec, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dp_opt = std::move(grad_p);
        }
        return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
    }

    const bool use_spectral_mm = prefer_spectral_space_mm(batch, no, ni, /*return_weight=*/false);
    if (use_spectral_mm) {
        at::Tensor dy_hat = at::empty({batch, no}, is_bf16 ? bf16_opts : f32_opts);
        spatial_to_spectral(dy, dy_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (compute_dx && compute_dp) {
            // v4 Shared-Basis Backward: builds (A_o, F_i) ONCE for BOTH w_hat and grad_p!
            at::Tensor x_hat = at::empty({batch, ni}, is_bf16 ? bf16_opts : f32_opts);
            spatial_to_spectral(x, x_hat, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            at::Tensor dw_hat =
                guarded_mm(dy_hat.t(), x_hat, prec, is_bf16 ? torch::kBFloat16 : torch::kFloat32);
            x_hat.reset();

            at::Tensor w_hat = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
            at::Tensor grad_p = at::empty({atoms, 5}, f32_opts);
            launch_spectral_fast_bwd_shared(p, dw_hat, w_hat, grad_p, no, ni, prec, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dw_hat.reset();

            at::Tensor dx_hat = guarded_mm(dy_hat, w_hat, prec, torch::kFloat32);
            dy_hat.reset();
            w_hat.reset();

            at::Tensor dx = at::empty({batch, ni}, x.options());
            spectral_to_spatial(dx_hat, dx, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            return std::make_tuple(
                std::optional<at::Tensor>(std::move(dx)),
                std::optional<at::Tensor>(std::move(grad_p)));
        }

        if (compute_dx) {
            at::Tensor w_hat = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
            launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            at::Tensor dx_hat = guarded_mm(dy_hat, w_hat, prec, torch::kFloat32);
            w_hat.reset();

            at::Tensor dx = at::empty({batch, ni}, x.options());
            spectral_to_spatial(dx_hat, dx, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dx_opt = std::move(dx);
        }
        if (compute_dp) {
            at::Tensor x_hat = at::empty({batch, ni}, is_bf16 ? bf16_opts : f32_opts);
            spatial_to_spectral(x, x_hat, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            at::Tensor dw_hat =
                guarded_mm(dy_hat.t(), x_hat, prec, is_bf16 ? torch::kBFloat16 : torch::kFloat32);
            dy_hat.reset();
            x_hat.reset();

            at::Tensor grad_p = at::empty({atoms, 5}, f32_opts);
            launch_spectral_fast_backward(p, dw_hat, grad_p, no, ni, prec, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dp_opt = std::move(grad_p);
        }
        return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
    }

    // Spatial path with transient recomputed W (zero retained dense W across layers).
    if (compute_dx && compute_dp) {
        // v5 Shared-Basis Backward + Single-Launch Dual FP32->BF16 Cast:
        //   1) Cast BOTH dy and x to BF16 in ONE vectorized kernel launch (when is_bf16).
        //   2) Compute dW = dY^T @ X while dY is hot in L2, then dW_hat = U_no dW U_ni^T.
        //   3) Build (A_o = amp*F_o, F_i) ONCE for BOTH W_hat and grad_p (3 GEMMs L2-hot!).
        //   4) Transform W = U_no^T W_hat U_ni (fused BF16 epilogue!) and dX = dY @ W.
        at::Tensor dy_gemm;
        at::Tensor x_gemm;
        if (is_bf16) {
            auto pair = fast_dual_f32_to_bf16(dy, x);
            dy_gemm = std::move(pair.first);
            x_gemm = std::move(pair.second);
        } else {
            dy_gemm = dy;
            x_gemm = x;
        }

        at::Tensor dw = guarded_mm(dy_gemm.t(), x_gemm, prec, torch::kFloat32);
        x_gemm.reset();
        at::Tensor dw_hat = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
        spatial_weight_to_spectral(dw, dw_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dw.reset();

        at::Tensor w_hat = at::empty({no, ni}, f32_opts);
        at::Tensor grad_p = at::empty({atoms, 5}, f32_opts);
        launch_spectral_fast_bwd_shared(p, dw_hat, w_hat, grad_p, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dw_hat.reset();

        at::Tensor w = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
        spectral_weight_to_spatial(w_hat, w, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        w_hat.reset();

        at::Tensor dx = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        w.reset();
        dy_gemm.reset();

        return std::make_tuple(
            std::optional<at::Tensor>(std::move(dx)),
            std::optional<at::Tensor>(std::move(grad_p)));
    }

    if (compute_dx) {
        at::Tensor w_hat = at::empty({no, ni}, f32_opts);
        launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor w = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
        spectral_weight_to_spatial(w_hat, w, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        w_hat.reset();

        dx_opt = guarded_mm(dy, w, prec, x.scalar_type());
        w.reset();
    }
    if (compute_dp) {
        at::Tensor dw = guarded_mm(dy.t(), x, prec, torch::kFloat32);
        at::Tensor dw_hat = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
        spatial_weight_to_spectral(dw, dw_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dw.reset();

        at::Tensor grad_p = at::empty({atoms, 5}, f32_opts);
        launch_spectral_fast_backward(p, dw_hat, grad_p, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dp_opt = std::move(grad_p);
    }
    return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
}

// Grid synthesis and its adjoint operate in FP32. Precision selects GEMM
// operands independently of the FP32 parameter interface; BF16 and FP8 modes
// also accept native BF16 activations (x -> y, dy -> dx) with FP32 parameters.
template <bool Compact, bool AllowFp8 = false>
inline PrecisionMode check_nufft_weight(
    const at::Tensor& x, const at::Tensor& p, int no, int ni, int prec_mode) {
    TORCH_CHECK(no >= 16 && ni >= 16 && no % 8 == 0 && ni % 8 == 0,
                "nufft_weight requires dimensions >= 16 divisible by 8");
    if constexpr (Compact) {
        TORCH_CHECK(weight_grid::atom_detail::supports_compact(no, ni),
                    "compact NUFFT weights require dimensions >= 512 divisible by 64");
        TORCH_CHECK(x.dim() == 2 && x.size(0) > 0, "compact NUFFT requires a positive batch");
    }
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    const auto prec = parse_precision(prec_mode, AllowFp8);
    TORCH_CHECK(
        x.scalar_type() == at::kFloat ||
            ((prec == PrecisionMode::BF16 || prec == PrecisionMode::FP8) &&
             x.scalar_type() == at::kBFloat16),
        "nufft_weight requires float32 inputs (or bfloat16 inputs in BF16/FP8 mode)");
    TORCH_CHECK(p.size(0) <= 2147483647 && x.size(0) <= 2147483647,
                "nufft_weight requires Atom and batch counts that fit int32");
    if (prec == PrecisionMode::FP8) {
        TORCH_CHECK(current_sm_arch(p.device().index()) >= 890,
                    "nufft_weight_packed FP8 requires compute capability >= 8.9");
    } else {
        TORCH_CHECK(prec == PrecisionMode::FP32_EXACT || current_sm_arch(p.device().index()) >= 800,
                    "nufft_weight TF32 and BF16 require compute capability >= 8.0");
    }
    return prec;
}

inline c10::ScalarType nufft_weight_dtype(PrecisionMode prec) {
    if (prec == PrecisionMode::FP8) return at::kFloat8_e4m3fn;
    return prec == PrecisionMode::BF16 ? at::kBFloat16 : at::kFloat;
}

inline void check_fp8_matrix(
    const at::Tensor& t, const at::Tensor& p, int64_t rows, int64_t cols, const char* name) {
    TORCH_CHECK(
        t.is_cuda() && t.is_contiguous() && t.dim() == 2 &&
            t.size(0) == rows && t.size(1) == cols &&
            t.scalar_type() == at::kFloat8_e4m3fn && t.device() == p.device(),
        name,
        " must be a contiguous float8_e4m3fn CUDA tensor of shape [",
        rows,
        ", ",
        cols,
        "] on p.device");
}

inline void check_fp8_scale(
    const std::optional<at::Tensor>& s, const at::Tensor& p, const char* name) {
    TORCH_CHECK(
        s.has_value() && s->is_cuda() && s->is_contiguous() &&
            s->scalar_type() == at::kFloat && s->numel() == 1 && s->device() == p.device(),
        name,
        " must be a 1-element float32 CUDA tensor on p.device in FP8 mode");
}

template <bool Compact>
std::tuple<at::Tensor, std::optional<at::Tensor>> nufft_weight_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& p,
    int no,
    int ni,
    int prec_mode,
    bool return_weight
) {
    const auto prec = check_nufft_weight<Compact>(x, p, no, ni, prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto w = weight_grid::synthesize_weight<Compact>(p, no, ni, stream, nufft_weight_dtype(prec));
    auto y = guarded_mm(x, w.t(), prec, x.scalar_type());
    std::optional<at::Tensor> saved;
    if (return_weight) saved = std::move(w);
    return std::make_tuple(std::move(y), std::move(saved));
}

template <bool Compact>
std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> nufft_weight_linear_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    int prec_mode,
    std::optional<at::Tensor> optional_w
) {
    const auto prec = check_nufft_weight<Compact>(x, p, no, ni, prec_mode);
    const auto weight_dtype = nufft_weight_dtype(prec);
    check_input_matrix(dy, p, no, "dy");
    TORCH_CHECK(dy.size(0) == x.size(0) && dy.scalar_type() == x.scalar_type(),
                "dy batch and dtype must match x");
    if (optional_w) {
        const auto& w = *optional_w;
        TORCH_CHECK(w.device() == p.device() && w.scalar_type() == weight_dtype &&
                        w.is_contiguous() && w.dim() == 2 && w.size(0) == no && w.size(1) == ni,
                    "optional_w must be a contiguous CUDA tensor [no, ni] on p.device "
                    "with dtype bfloat16 in BF16 mode and float32 otherwise");
    }
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    std::optional<at::Tensor> dx;
    std::optional<at::Tensor> dp;
    at::Tensor dy_gemm = dy;
    at::Tensor x_gemm = x;
    if (compute_dx) {
        auto w = optional_w ? *optional_w
                            : weight_grid::synthesize_weight<Compact>(p, no, ni, stream, weight_dtype);
        if (compute_dp && prec == PrecisionMode::BF16) {
            // Cast dY once for both products, after any weight reconstruction.
            // Zero-copy no-op when dy and x are already native bfloat16.
            std::tie(dy_gemm, x_gemm) = fast_dual_f32_to_bf16(dy, x);
        }
        dx = guarded_mm(dy_gemm, w, prec, x.scalar_type());
    }
    if (compute_dp) {
        auto dw = guarded_mm(dy_gemm.t(), x_gemm, prec, at::kFloat);
        dy_gemm.reset();
        x_gemm.reset();
        dp = weight_grid::differentiate_weight<Compact>(p, std::move(dw), no, ni, stream);
    }
    return std::make_tuple(std::move(dx), std::move(dp));
}

// -----------------------------------------------------------------------------
// CUDA-Graph-safe dual-stream overlap primitives
// -----------------------------------------------------------------------------
struct OverlapEvents {
    cudaEvent_t fork = nullptr;
    cudaEvent_t join = nullptr;
};

struct TlsOverlapPool {
    static constexpr int kMaxDevices = 64;
    struct Entry {
        OverlapEvents ev{};
        bool streams_init = false;
        std::optional<c10::cuda::CUDAStream> aux_a;
        std::optional<c10::cuda::CUDAStream> aux_b;
    };
    Entry per_dev[kMaxDevices];
};

inline TlsOverlapPool::Entry* get_overlap_entry(int dev_idx) {
    // Heap-allocated per thread so CUDA events/streams are never torn down after CUDA exit.
    thread_local TlsOverlapPool* pool = new TlsOverlapPool();
    if (dev_idx < 0 || dev_idx >= TlsOverlapPool::kMaxDevices) {
        return nullptr;
    }
    auto& e = pool->per_dev[dev_idx];
    if (e.ev.fork == nullptr) {
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&e.ev.fork, cudaEventDisableTiming));
    }
    if (e.ev.join == nullptr) {
        C10_CUDA_CHECK(cudaEventCreateWithFlags(&e.ev.join, cudaEventDisableTiming));
    }
    if (!e.streams_init) {
        e.aux_a.emplace(c10::cuda::getStreamFromPool(/*isHighPriority=*/false, dev_idx));
        e.aux_b.emplace(c10::cuda::getStreamFromPool(/*isHighPriority=*/false, dev_idx));
        e.streams_init = true;
    }
    return &e;
}

struct ScopedStreamJoin {
    cudaStream_t main_s = nullptr;
    cudaEvent_t join_ev = nullptr;
    bool active = false;

    void arm(cudaStream_t m, cudaEvent_t j) {
        main_s = m;
        join_ev = j;
        active = true;
    }

    void join_now() {
        if (active) {
            active = false;
            C10_CUDA_CHECK(cudaStreamWaitEvent(main_s, join_ev, 0));
        }
    }

    ~ScopedStreamJoin() {
        if (active) {
            cudaStreamWaitEvent(main_s, join_ev, 0);
        }
    }
};

// The packed route holds the same approximate weight in the orthogonal
// half-bin basis. W = Uo^T W_hat Ui. X_hat = X Ui^T, Y = (X_hat W_hat^T) Uo.
// When return_weight=false on large pruned grids, W_hat is never materialized
// as a full [no, ni] matrix (FP32/TF32) or is freed immediately after the
// forward GEMM (BF16/FP8) so saved_weights == 0 across layers.
// In FP8 mode (SM >= 8.9), W_hat and X_hat are dynamically quantized per-tensor
// to float8_e4m3fn with device-resident FP32 scales (100% CUDA Graph safe),
// halving saved x_hat memory to 1 B/elem while keeping Atom parameters, dP,
// and NUFFT grids in FP32. When save_x_hat_transposed is true in FP8 mode,
// x_hat is fused-quantized and returned already transposed as [ni, B_pad] so
// backward skips transpose_fp8(*x_hat) with zero extra saved VRAM.
// Its saved operands must never be interpreted as spatial tensors.
std::tuple<
    at::Tensor,
    at::Tensor,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>>
nufft_packed_fwd(
    const at::Tensor& x, const at::Tensor& p, int no, int ni, int prec_mode,
    bool return_weight = true,
    bool save_x_hat_transposed = false) {
    const auto prec = check_nufft_weight<true, true>(x, p, no, ni, prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    const int dev_idx = p.device().index();
    c10::cuda::CUDAStream main_stream = at::cuda::getCurrentCUDAStream(dev_idx);
    cudaStream_t stream = main_stream.stream();

    if (prec == PrecisionMode::FP8) {
        if (p.size(0) == 0) {
            auto x_hat_tmp = at::empty(x.sizes(), x.options().dtype(at::kBFloat16));
            spatial_to_spectral(x, x_hat_tmp, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            at::Tensor saved_x_hat;
            at::Tensor x_scale;
            if (save_x_hat_transposed) {
                at::Tensor x_hat_t;
                std::tie(x_hat_t, x_scale) =
                    transpose_quantize_to_fp8(x_hat_tmp, /*pad_cols_to_16=*/true, stream);
                saved_x_hat = x_hat_t.narrow(1, 0, x.size(0)).t();
            } else {
                std::tie(saved_x_hat, x_scale) = quantize_to_fp8(x_hat_tmp, stream);
            }
            x_hat_tmp.reset();
            std::optional<at::Tensor> saved_w;
            std::optional<at::Tensor> saved_w_scale;
            if (return_weight) {
                saved_w = at::zeros({no, ni}, p.options().dtype(at::kFloat8_e4m3fn));
                saved_w_scale = at::ones({1}, p.options().dtype(at::kFloat));
            }
            return std::make_tuple(
                at::zeros({x.size(0), no}, x.options()),
                std::move(saved_x_hat),
                std::move(saved_w),
                std::optional<at::Tensor>(std::move(x_scale)),
                std::move(saved_w_scale));
        }

        // Overlap synthesize_weight + FP8 quantize on aux stream with
        // spatial_to_spectral(x) + FP8 quantize on main stream (100% CUDA Graph safe).
        at::Tensor w_hat_fp8;
        at::Tensor w_scale;
        ScopedStreamJoin fwd_join;
        bool overlapped = false;
        if (auto* ov = get_overlap_entry(dev_idx)) {
            c10::cuda::CUDAStream aux_stream =
                (ov->aux_a->stream() != stream) ? *ov->aux_a : *ov->aux_b;
            cudaStream_t aux_s = aux_stream.stream();
            if (aux_s != stream) {
                C10_CUDA_CHECK(cudaEventRecord(ov->ev.fork, stream));
                C10_CUDA_CHECK(cudaStreamWaitEvent(aux_s, ov->ev.fork, 0));
                p.record_stream(aux_stream);
                {
                    c10::cuda::CUDAStreamGuard aux_guard(aux_stream);
                    auto w_hat_tmp = weight_grid::synthesize_weight<true>(
                        p, no, ni, aux_s, at::kBFloat16, /*spectral=*/true);
                    std::tie(w_hat_fp8, w_scale) = quantize_to_fp8(w_hat_tmp, aux_s);
                    w_hat_tmp.reset();
                }
                C10_CUDA_CHECK(cudaEventRecord(ov->ev.join, aux_s));
                fwd_join.arm(stream, ov->ev.join);
                overlapped = true;
            }
        }
        if (!overlapped) {
            auto w_hat_tmp = weight_grid::synthesize_weight<true>(
                p, no, ni, stream, at::kBFloat16, /*spectral=*/true);
            std::tie(w_hat_fp8, w_scale) = quantize_to_fp8(w_hat_tmp, stream);
            w_hat_tmp.reset();
        }

        auto x_hat_tmp = at::empty(x.sizes(), x.options().dtype(at::kBFloat16));
        spatial_to_spectral(x, x_hat_tmp, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        at::Tensor x_hat_fp8;
        at::Tensor x_hat_saved;
        at::Tensor x_scale;
        if (save_x_hat_transposed) {
            at::Tensor x_hat_t;
            std::tie(x_hat_fp8, x_hat_t, x_scale) =
                dual_quantize_and_transpose_fp8(x_hat_tmp, /*pad_cols_to_16=*/true, stream);
            // Return zero-copy [B, ni] transposed view (stride (1, B_pad)) over the
            // already zero-padded [ni, B_pad] buffer so backward skips transpose_fp8
            // while preserving [B, ni] shape for saved_tensors_hooks contracts.
            x_hat_saved = x_hat_t.narrow(1, 0, x.size(0)).t();
        } else {
            std::tie(x_hat_fp8, x_scale) = quantize_to_fp8(x_hat_tmp, stream);
            x_hat_saved = x_hat_fp8;
        }
        x_hat_tmp.reset();

        if (overlapped) {
            fwd_join.join_now();
            w_hat_fp8.record_stream(main_stream);
            w_scale.record_stream(main_stream);
        }

        auto y = cublaslt_fp8_gemm(
            x_hat_fp8, w_hat_fp8, x_scale, w_scale, x.scalar_type(), stream);
        if (save_x_hat_transposed) {
            x_hat_fp8.reset();
        }
        if (!return_weight) {
            w_hat_fp8.reset();
            w_scale.reset();
        }
        spectral_to_spatial(y, y, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        std::optional<at::Tensor> saved_w;
        std::optional<at::Tensor> saved_w_scale;
        if (return_weight) {
            saved_w = std::move(w_hat_fp8);
            saved_w_scale = std::move(w_scale);
        }
        return std::make_tuple(
            std::move(y),
            std::move(x_hat_saved),
            std::move(saved_w),
            std::optional<at::Tensor>(std::move(x_scale)),
            std::move(saved_w_scale));
    }

    const auto dtype = nufft_weight_dtype(prec);

    if (return_weight || dtype == at::kBFloat16) {
        // In BF16 mode, transient [no, ni] BF16 W_hat (2 B/elem) lets spread/FFT
        // scratch free before Y is allocated (lowering peak VRAM vs live Y + w_quad)
        // and runs ONE full contiguous cuBLAS BF16 GEMM while keeping saved_weights == 0.
        // Overlap synthesize_weight (aux stream) with spatial_to_spectral(x) (main stream).
        at::Tensor w_hat;
        ScopedStreamJoin fwd_join;
        bool overlapped = false;
        if (p.size(0) > 0) {
            if (auto* ov = get_overlap_entry(dev_idx)) {
                c10::cuda::CUDAStream aux_stream =
                    (ov->aux_a->stream() != stream) ? *ov->aux_a : *ov->aux_b;
                cudaStream_t aux_s = aux_stream.stream();
                if (aux_s != stream) {
                    C10_CUDA_CHECK(cudaEventRecord(ov->ev.fork, stream));
                    C10_CUDA_CHECK(cudaStreamWaitEvent(aux_s, ov->ev.fork, 0));
                    p.record_stream(aux_stream);
                    {
                        c10::cuda::CUDAStreamGuard aux_guard(aux_stream);
                        w_hat = weight_grid::synthesize_weight<true>(
                            p, no, ni, aux_s, dtype, /*spectral=*/true);
                    }
                    C10_CUDA_CHECK(cudaEventRecord(ov->ev.join, aux_s));
                    fwd_join.arm(stream, ov->ev.join);
                    overlapped = true;
                }
            }
        }
        if (!overlapped) {
            w_hat = weight_grid::synthesize_weight<true>(
                p, no, ni, stream, dtype, /*spectral=*/true);
        }

        auto x_hat = at::empty(x.sizes(), x.options().dtype(dtype));
        spatial_to_spectral(x, x_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (overlapped) {
            fwd_join.join_now();
            w_hat.record_stream(main_stream);
        }

        auto y = guarded_mm(x_hat, w_hat.t(), prec, x.scalar_type());
        if (!return_weight) w_hat.reset();
        spectral_to_spatial(y, y, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        std::optional<at::Tensor> saved;
        if (return_weight) saved = std::move(w_hat);
        return std::make_tuple(
            std::move(y), std::move(x_hat), std::move(saved), std::nullopt, std::nullopt);
    }

    auto x_hat = at::empty(x.sizes(), x.options().dtype(dtype));
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (p.size(0) == 0) {
        return std::make_tuple(
            at::zeros({x.size(0), no}, x.options()),
            std::move(x_hat),
            std::nullopt,
            std::nullopt,
            std::nullopt);
    }

    const int mo = weight_grid::atom_detail::grid_extent<true>(no);
    const int mi = weight_grid::atom_detail::grid_extent<true>(ni);
    if (weight_grid::pruned::enabled(no, ni) &&
        weight_grid::pruned_rows::enabled(ni) &&
        weight_grid::stream_pairs_enabled(mo, mi)) {
        auto spread_st = weight_grid::prepare_spread_tiled8_pair<true>(p, no, ni, stream);
        if (spread_st.valid) {
            const auto cplx_opts = p.options().dtype(at::kComplexFloat);
            at::Tensor grid_pair = at::empty({mo, mi, 2}, cplx_opts);
            at::Tensor mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
            at::Tensor v_roots = weight_grid::pruned::make_roots(mo, cplx_opts, stream);
            at::Tensor h_roots = weight_grid::pruned_rows::make_roots(ni, cplx_opts, stream);
            at::Tensor scales =
                weight_grid::compute_weight_grid_scales<true>(no, ni, p.options(), stream);
            at::Tensor w_quad = at::empty({no / 2, ni / 2}, p.options().dtype(dtype));
            at::Tensor y = at::empty({x.size(0), no}, x.options());
            for (int bc = 0; bc < 4; ++bc) {
                const int b = bc >> 1;
                const int c = bc & 1;
                weight_grid::emit_spread_tiled8_pair(spread_st, grid_pair, bc, stream);
                if (bc == 3) spread_st.scratch.reset();
                weight_grid::pruned::transform_vertical_into<false>(
                    grid_pair, mid_pair, v_roots, mo, 2 * mi, 1, stream);
                weight_grid::pruned_rows::dispatch_fwd_pair<float>(
                    mid_pair, scales, h_roots, w_quad, no, ni, no / 4, true, bc, stream,
                    /*packed_is_quad=*/true);
                auto x_q = x_hat.narrow(1, c * (ni / 2), ni / 2);
                auto y_q = y.narrow(1, b * (no / 2), no / 2);
                guarded_mm_into(x_q, w_quad.t(), y_q, prec, c ? 1.0f : 0.0f);
            }
            w_quad.reset();
            grid_pair.reset();
            mid_pair.reset();
            spectral_to_spatial(y, y, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return std::make_tuple(
                std::move(y), std::move(x_hat), std::nullopt, std::nullopt, std::nullopt);
        }
    }

    auto w_hat = weight_grid::synthesize_weight<true>(
        p, no, ni, stream, dtype, /*spectral=*/true);
    auto y = guarded_mm(x_hat, w_hat.t(), prec, at::kFloat);
    w_hat.reset();
    spectral_to_spatial(y, y, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(
        std::move(y), std::move(x_hat), std::nullopt, std::nullopt, std::nullopt);
}

inline at::Tensor resolve_fp8_x_hat_t(
    const at::Tensor& x_hat,
    const at::Tensor& p,
    int64_t batch,
    int64_t ni,
    bool x_hat_transposed,
    cudaStream_t stream) {
    const int64_t b_pad = ((batch + 15) / 16) * 16;
    if (x_hat.size(0) == batch && x_hat.size(1) == ni) {
        if (x_hat_transposed && x_hat.stride(0) == 1 && x_hat.stride(1) == b_pad) {
            const int64_t need_bytes = x_hat.storage_offset() + ni * b_pad;
            if (static_cast<int64_t>(x_hat.storage().nbytes()) >= need_bytes) {
                if (b_pad == batch) {
                    return x_hat.t();
                }
                return x_hat.as_strided({ni, b_pad}, {b_pad, 1}, x_hat.storage_offset());
            }
        }
        return transpose_fp8(x_hat.contiguous(), /*pad_cols_to_16=*/true, stream);
    }
    TORCH_CHECK(
        x_hat_transposed && x_hat.is_contiguous() &&
            x_hat.size(0) == ni && x_hat.size(1) == b_pad &&
            x_hat.device() == p.device(),
        "x_hat must have shape [",
        batch,
        ", ",
        ni,
        "] (or contiguous [",
        ni,
        ", ",
        b_pad,
        "] when x_hat_transposed=True)");
    return x_hat;
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> nufft_packed_bwd(
    const at::Tensor& dy, const at::Tensor& p, int no, int ni, int prec_mode,
    const std::optional<at::Tensor>& x_hat, const std::optional<at::Tensor>& w_hat,
    bool compute_dx = false,
    const std::optional<at::Tensor>& x_scale = std::nullopt,
    const std::optional<at::Tensor>& w_scale = std::nullopt,
    bool x_hat_transposed = false) {
    // Each example in dY has out_features columns. Swap the axes for input validation.
    const auto prec = check_nufft_weight<true, true>(dy, p, ni, no, prec_mode);
    const bool is_fp8 = (prec == PrecisionMode::FP8);
    const auto dtype = nufft_weight_dtype(prec);
    if (x_hat) {
        if (is_fp8) {
            const int64_t b_pad = ((dy.size(0) + 15) / 16) * 16;
            const bool shape_bn = (x_hat->size(0) == dy.size(0) && x_hat->size(1) == ni);
            const bool shape_nb_t =
                (x_hat_transposed && x_hat->is_contiguous() &&
                 x_hat->size(0) == ni && x_hat->size(1) == b_pad);
            TORCH_CHECK(
                x_hat->is_cuda() && x_hat->dim() == 2 &&
                    x_hat->scalar_type() == at::kFloat8_e4m3fn &&
                    x_hat->device() == p.device() &&
                    (shape_bn || shape_nb_t),
                "x_hat must be a 2D float8_e4m3fn CUDA tensor of shape [",
                dy.size(0),
                ", ",
                ni,
                "] (or contiguous [",
                ni,
                ", ",
                b_pad,
                "] when x_hat_transposed=True) on p.device");
            check_fp8_scale(x_scale, p, "x_scale");
        } else {
            TORCH_CHECK(!x_hat_transposed, "x_hat_transposed is only supported in FP8 mode");
            check_input_matrix(*x_hat, p, ni, "x_hat");
            TORCH_CHECK(x_hat->size(0) == dy.size(0) && x_hat->scalar_type() == dtype,
                        "x_hat must have dY's batch size and the requested operand dtype");
        }
    }
    if (w_hat) {
        if (is_fp8) {
            check_fp8_matrix(*w_hat, p, no, ni, "w_hat");
            check_fp8_scale(w_scale, p, "w_scale");
        } else {
            check_input_matrix(*w_hat, p, ni, "w_hat");
            TORCH_CHECK(w_hat->size(0) == no && w_hat->scalar_type() == dtype,
                        "w_hat must have shape [no, ni] and the requested operand dtype");
        }
    }
    const bool need_dx = compute_dx || w_hat.has_value();
    const bool need_dp = x_hat.has_value();
    if (!need_dx && !need_dp) return {std::nullopt, std::nullopt};

    c10::cuda::CUDAGuard device_guard(p.device());
    const int dev_idx = p.device().index();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();
    if (p.size(0) == 0) {
        std::optional<at::Tensor> dx;
        std::optional<at::Tensor> dp;
        if (need_dx) dx = at::zeros({dy.size(0), ni}, dy.options());
        if (need_dp) dp = at::empty_like(p);
        return std::make_tuple(std::move(dx), std::move(dp));
    }

    const int mo = weight_grid::atom_detail::grid_extent<true>(no);
    const int mi = weight_grid::atom_detail::grid_extent<true>(ni);
    const bool can_stream =
        weight_grid::pruned::enabled(no, ni) &&
        weight_grid::pruned_rows::enabled(ni) &&
        weight_grid::stream_pairs_enabled(mo, mi);
    // Single full [no, ni] FP32 dw_hat GEMM in FP8/BF16 whenever <= 512 MiB
    // (covers all 4B/8B shapes including 16384x4096 = 256 MiB while keeping
    // 16384x16384 = 1 GiB in 4-quadrant streaming).
    const bool use_full_dw_hat =
        (prec == PrecisionMode::FP8 || prec == PrecisionMode::BF16) &&
        (4LL * static_cast<int64_t>(no) * static_cast<int64_t>(ni) <= (512LL << 20));

    ScopedStreamJoin dx_join;
    auto launch_dx_ifft = [&](at::Tensor& dx_buf) {
        if (need_dp) {
            if (auto* ov = get_overlap_entry(dev_idx)) {
                c10::cuda::CUDAStream aux_stream =
                    (ov->aux_a->stream() != stream) ? *ov->aux_a : *ov->aux_b;
                cudaStream_t aux_s = aux_stream.stream();
                if (aux_s != stream) {
                    C10_CUDA_CHECK(cudaEventRecord(ov->ev.fork, stream));
                    C10_CUDA_CHECK(cudaStreamWaitEvent(aux_s, ov->ev.fork, 0));
                    dx_buf.record_stream(aux_stream);
                    {
                        c10::cuda::CUDAStreamGuard aux_guard(aux_stream);
                        spectral_to_spatial(dx_buf, dx_buf, aux_s);
                        C10_CUDA_KERNEL_LAUNCH_CHECK();
                    }
                    C10_CUDA_CHECK(cudaEventRecord(ov->ev.join, aux_s));
                    dx_join.arm(stream, ov->ev.join);
                    return;
                }
            }
        }
        spectral_to_spatial(dx_buf, dx_buf, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (is_fp8) {
        auto dy_hat_tmp = at::empty(dy.sizes(), dy.options().dtype(at::kBFloat16));
        spatial_to_spectral(dy, dy_hat_tmp, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        std::optional<at::Tensor> dx;
        std::optional<at::Tensor> dp;

        at::Tensor dy_hat_fp8;
        at::Tensor dy_hat_t_fp8;
        at::Tensor dy_scale;
        if (need_dx && need_dp) {
            // Single-pass fused quantization + transpose: reads dy_hat_tmp ONCE!
            std::tie(dy_hat_fp8, dy_hat_t_fp8, dy_scale) =
                dual_quantize_and_transpose_fp8(dy_hat_tmp, /*pad_cols_to_16=*/true, stream);
        } else if (need_dx) {
            std::tie(dy_hat_fp8, dy_scale) = quantize_to_fp8(dy_hat_tmp, stream);
        } else {
            std::tie(dy_hat_t_fp8, dy_scale) =
                transpose_quantize_to_fp8(dy_hat_tmp, /*pad_cols_to_16=*/true, stream);
        }
        dy_hat_tmp.reset();

        const auto cplx_opts = p.options().dtype(at::kComplexFloat);
        at::Tensor shared_prep;
        at::Tensor v_roots;
        at::Tensor h_roots;
        at::Tensor scales;

        if (need_dx) {
            at::Tensor w_t_fp8;
            at::Tensor w_scale_use;
            if (w_hat) {
                w_t_fp8 = transpose_fp8(*w_hat, /*pad_cols_to_16=*/false, stream);
                w_scale_use = *w_scale;
            } else if (can_stream) {
                const auto ao = weight_grid::atom_detail::axis<true>(no);
                const auto ai = weight_grid::atom_detail::axis<true>(ni);
                shared_prep = weight_grid::atom_detail::make_atom_prep(p, ao, ai, stream);
                auto spread_st = weight_grid::prepare_spread_tiled8_pair_with_prep<true>(
                    p, &shared_prep, no, ni, stream);
                if (spread_st.valid) {
                    at::Tensor grid_pair = at::empty({mo, mi, 2}, cplx_opts);
                    at::Tensor mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
                    v_roots = weight_grid::pruned::make_roots(mo, cplx_opts, stream);
                    h_roots = weight_grid::pruned_rows::make_roots(ni, cplx_opts, stream);
                    scales =
                        weight_grid::compute_weight_grid_scales<true>(no, ni, p.options(), stream);
                    at::Tensor w_tmp = at::empty({no, ni}, p.options().dtype(at::kBFloat16));
                    for (int bc = 0; bc < 4; ++bc) {
                        weight_grid::emit_spread_tiled8_pair(spread_st, grid_pair, bc, stream);
                        if (bc == 3) spread_st.scratch.reset();
                        weight_grid::pruned::transform_vertical_into<false>(
                            grid_pair, mid_pair, v_roots, mo, 2 * mi, 1, stream);
                        weight_grid::pruned_rows::dispatch_fwd_pair<at::BFloat16>(
                            mid_pair, scales, h_roots, w_tmp, no, ni, no / 4, true, bc, stream,
                            /*packed_is_quad=*/false);
                    }
                    // Free grid_pair/mid_pair before w_t_fp8/dx/dw_hat GEMMs to minimize peak VRAM.
                    grid_pair.reset();
                    mid_pair.reset();
                    if (!need_dp) shared_prep.reset();
                    std::tie(w_t_fp8, w_scale_use) =
                        transpose_quantize_to_fp8(w_tmp, /*pad_cols_to_16=*/false, stream);
                    w_tmp.reset();
                } else {
                    if (!need_dp) shared_prep.reset();
                    auto w_tmp = weight_grid::synthesize_weight<true>(
                        p, no, ni, stream, at::kBFloat16, /*spectral=*/true);
                    std::tie(w_t_fp8, w_scale_use) =
                        transpose_quantize_to_fp8(w_tmp, /*pad_cols_to_16=*/false, stream);
                    w_tmp.reset();
                }
            } else {
                auto w_tmp = weight_grid::synthesize_weight<true>(
                    p, no, ni, stream, at::kBFloat16, /*spectral=*/true);
                std::tie(w_t_fp8, w_scale_use) =
                    transpose_quantize_to_fp8(w_tmp, /*pad_cols_to_16=*/false, stream);
                w_tmp.reset();
            }

            auto dx_buf = cublaslt_fp8_gemm(
                dy_hat_fp8, w_t_fp8, dy_scale, w_scale_use, dy.scalar_type(), stream);
            w_t_fp8.reset();
            w_scale_use.reset();
            dy_hat_fp8.reset();
            launch_dx_ifft(dx_buf);
            dx = std::move(dx_buf);
        }

        if (need_dp) {
            at::Tensor x_hat_t_fp8 = resolve_fp8_x_hat_t(
                *x_hat, p, dy.size(0), ni, x_hat_transposed, stream);
            if (can_stream) {
                at::Tensor grad_p = at::empty_like(p);
                if (!v_roots.defined()) {
                    v_roots = weight_grid::pruned::make_roots(mo, cplx_opts, stream);
                    h_roots = weight_grid::pruned_rows::make_roots(ni, cplx_opts, stream);
                    scales =
                        weight_grid::compute_weight_grid_scales<true>(no, ni, p.options(), stream);
                }
                if (use_full_dw_hat) {
                    auto dw_hat = cublaslt_fp8_gemm(
                        dy_hat_t_fp8, x_hat_t_fp8, dy_scale, *x_scale, at::kFloat, stream);
                    dy_hat_t_fp8.reset();
                    x_hat_t_fp8.reset();
                    auto g_st = shared_prep.defined()
                        ? weight_grid::gather_order::prepare_gather_order_with_prep<true>(
                              p, &shared_prep, grad_p, no, ni, stream)
                        : weight_grid::gather_order::prepare_gather_order<true>(
                              p, grad_p, no, ni, stream);
                    at::Tensor d_mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
                    at::Tensor grid_pair = at::empty({mo, mi, 2}, cplx_opts);
                    for (int bc = 0; bc < 4; ++bc) {
                        weight_grid::pruned_rows::dispatch_bwd_pair(
                            dw_hat, scales, h_roots, d_mid_pair, no, ni, no / 4, true, bc, stream,
                            /*packed_is_quad=*/false);
                        weight_grid::pruned::transform_vertical_into<true>(
                            d_mid_pair, grid_pair, v_roots, mo, 2 * mi, 1, stream);
                        weight_grid::gather_order::gather_pair_with_order<true>(
                            p, grid_pair, grad_p, g_st, bc, stream);
                    }
                    dw_hat.reset();
                } else {
                    auto g_st = shared_prep.defined()
                        ? weight_grid::gather_order::prepare_gather_order_with_prep<true>(
                              p, &shared_prep, grad_p, no, ni, stream)
                        : weight_grid::gather_order::prepare_gather_order<true>(
                              p, grad_p, no, ni, stream);
                    at::Tensor d_mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
                    at::Tensor grid_pair = at::empty({mo, mi, 2}, cplx_opts);
                    for (int bc = 0; bc < 4; ++bc) {
                        const int b = bc >> 1;
                        const int c = bc & 1;
                        auto dy_q_t = dy_hat_t_fp8.narrow(0, b * (no / 2), no / 2);
                        auto x_q_t = x_hat_t_fp8.narrow(0, c * (ni / 2), ni / 2);
                        auto dw_q = cublaslt_fp8_gemm(
                            dy_q_t, x_q_t, dy_scale, *x_scale, at::kFloat, stream);
                        if (bc == 3) {
                            dy_hat_t_fp8.reset();
                            x_hat_t_fp8.reset();
                        }
                        weight_grid::pruned_rows::dispatch_bwd_pair(
                            dw_q, scales, h_roots, d_mid_pair, no, ni, no / 4, true, bc, stream,
                            /*packed_is_quad=*/true);
                        dw_q.reset();
                        weight_grid::pruned::transform_vertical_into<true>(
                            d_mid_pair, grid_pair, v_roots, mo, 2 * mi, 1, stream);
                        weight_grid::gather_order::gather_pair_with_order<true>(
                            p, grid_pair, grad_p, g_st, bc, stream);
                    }
                }
                dp = std::move(grad_p);
            } else {
                auto dw_hat = cublaslt_fp8_gemm(
                    dy_hat_t_fp8, x_hat_t_fp8, dy_scale, *x_scale, at::kFloat, stream);
                dy_hat_t_fp8.reset();
                x_hat_t_fp8.reset();
                dp = weight_grid::differentiate_weight<true>(
                    p, std::move(dw_hat), no, ni, stream, /*spectral=*/true);
            }
        }
        dx_join.join_now();
        return std::make_tuple(std::move(dx), std::move(dp));
    }

    auto dy_hat = at::empty(dy.sizes(), dy.options().dtype(dtype));
    spatial_to_spectral(dy, dy_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    std::optional<at::Tensor> dx;
    std::optional<at::Tensor> dp;
    const auto cplx_opts = p.options().dtype(at::kComplexFloat);
    at::Tensor shared_prep;
    at::Tensor grid_pair;
    at::Tensor mid_pair;
    at::Tensor v_roots;
    at::Tensor h_roots;
    at::Tensor scales;

    if (need_dx) {
        if (!w_hat && can_stream) {
            const auto ao = weight_grid::atom_detail::axis<true>(no);
            const auto ai = weight_grid::atom_detail::axis<true>(ni);
            shared_prep = weight_grid::atom_detail::make_atom_prep(p, ao, ai, stream);
            auto spread_st = weight_grid::prepare_spread_tiled8_pair_with_prep<true>(
                p, &shared_prep, no, ni, stream);
            if (spread_st.valid) {
                grid_pair = at::empty({mo, mi, 2}, cplx_opts);
                mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
                v_roots = weight_grid::pruned::make_roots(mo, cplx_opts, stream);
                h_roots = weight_grid::pruned_rows::make_roots(ni, cplx_opts, stream);
                scales = weight_grid::compute_weight_grid_scales<true>(no, ni, p.options(), stream);
                at::Tensor dx_buf;
                if (dtype == at::kBFloat16) {
                    at::Tensor w_tmp = at::empty({no, ni}, p.options().dtype(at::kBFloat16));
                    for (int bc = 0; bc < 4; ++bc) {
                        weight_grid::emit_spread_tiled8_pair(spread_st, grid_pair, bc, stream);
                        if (bc == 3) spread_st.scratch.reset();
                        weight_grid::pruned::transform_vertical_into<false>(
                            grid_pair, mid_pair, v_roots, mo, 2 * mi, 1, stream);
                        weight_grid::pruned_rows::dispatch_fwd_pair<at::BFloat16>(
                            mid_pair, scales, h_roots, w_tmp, no, ni, no / 4, true, bc, stream,
                            /*packed_is_quad=*/false);
                    }
                    // Free grid_pair/mid_pair before dX and full dw_hat GEMMs to lower peak VRAM.
                    grid_pair.reset();
                    mid_pair.reset();
                    if (!need_dp) shared_prep.reset();
                    dx_buf = guarded_mm(dy_hat, w_tmp, prec, dy.scalar_type());
                    w_tmp.reset();
                    if (!need_dp) dy_hat.reset();
                } else {
                    at::Tensor w_quad = at::empty({no / 2, ni / 2}, p.options().dtype(dtype));
                    dx_buf = at::empty({dy.size(0), ni}, dy.options());
                    for (int bc = 0; bc < 4; ++bc) {
                        const int b = bc >> 1;
                        const int c = bc & 1;
                        weight_grid::emit_spread_tiled8_pair(spread_st, grid_pair, bc, stream);
                        if (bc == 3) spread_st.scratch.reset();
                        weight_grid::pruned::transform_vertical_into<false>(
                            grid_pair, mid_pair, v_roots, mo, 2 * mi, 1, stream);
                        weight_grid::pruned_rows::dispatch_fwd_pair<float>(
                            mid_pair, scales, h_roots, w_quad, no, ni, no / 4, true, bc, stream,
                            /*packed_is_quad=*/true);
                        auto dy_q = dy_hat.narrow(1, b * (no / 2), no / 2);
                        auto dx_q = dx_buf.narrow(1, c * (ni / 2), ni / 2);
                        guarded_mm_into(dy_q, w_quad, dx_q, prec, b ? 1.0f : 0.0f);
                    }
                    w_quad.reset();
                    if (!need_dp) {
                        dy_hat.reset();
                        grid_pair.reset();
                        mid_pair.reset();
                        shared_prep.reset();
                    }
                }
                launch_dx_ifft(dx_buf);
                dx = std::move(dx_buf);
            } else {
                if (!need_dp) shared_prep.reset();
                auto w_tmp = weight_grid::synthesize_weight<true>(
                    p, no, ni, stream, dtype, /*spectral=*/true);
                auto dx_buf = guarded_mm(dy_hat, w_tmp, prec, dy.scalar_type());
                w_tmp.reset();
                if (!need_dp) dy_hat.reset();
                launch_dx_ifft(dx_buf);
                dx = std::move(dx_buf);
            }
        } else {
            at::Tensor dx_buf;
            if (w_hat) {
                dx_buf = guarded_mm(dy_hat, *w_hat, prec, dy.scalar_type());
            } else {
                auto w_tmp = weight_grid::synthesize_weight<true>(
                    p, no, ni, stream, dtype, /*spectral=*/true);
                dx_buf = guarded_mm(dy_hat, w_tmp, prec, dy.scalar_type());
                w_tmp.reset();
            }
            if (!need_dp) dy_hat.reset();
            launch_dx_ifft(dx_buf);
            dx = std::move(dx_buf);
        }
    }

    if (need_dp) {
        if (can_stream) {
            at::Tensor grad_p = at::empty_like(p);
            if (!v_roots.defined()) {
                v_roots = weight_grid::pruned::make_roots(mo, cplx_opts, stream);
                h_roots = weight_grid::pruned_rows::make_roots(ni, cplx_opts, stream);
                scales = weight_grid::compute_weight_grid_scales<true>(no, ni, p.options(), stream);
            }
            if (use_full_dw_hat) {
                auto dw_hat = guarded_mm(dy_hat.t(), *x_hat, prec, at::kFloat);
                dy_hat.reset();
                auto g_st = shared_prep.defined()
                    ? weight_grid::gather_order::prepare_gather_order_with_prep<true>(
                          p, &shared_prep, grad_p, no, ni, stream)
                    : weight_grid::gather_order::prepare_gather_order<true>(
                          p, grad_p, no, ni, stream);
                if (!grid_pair.defined()) {
                    mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
                    grid_pair = at::empty({mo, mi, 2}, cplx_opts);
                }
                for (int bc = 0; bc < 4; ++bc) {
                    weight_grid::pruned_rows::dispatch_bwd_pair(
                        dw_hat, scales, h_roots, mid_pair, no, ni, no / 4, true, bc, stream,
                        /*packed_is_quad=*/false);
                    weight_grid::pruned::transform_vertical_into<true>(
                        mid_pair, grid_pair, v_roots, mo, 2 * mi, 1, stream);
                    weight_grid::gather_order::gather_pair_with_order<true>(
                        p, grid_pair, grad_p, g_st, bc, stream);
                }
                dw_hat.reset();
            } else {
                auto g_st = shared_prep.defined()
                    ? weight_grid::gather_order::prepare_gather_order_with_prep<true>(
                          p, &shared_prep, grad_p, no, ni, stream)
                    : weight_grid::gather_order::prepare_gather_order<true>(
                          p, grad_p, no, ni, stream);
                if (!grid_pair.defined()) {
                    mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
                    grid_pair = at::empty({mo, mi, 2}, cplx_opts);
                }
                for (int bc = 0; bc < 4; ++bc) {
                    const int b = bc >> 1;
                    const int c = bc & 1;
                    auto dy_q = dy_hat.narrow(1, b * (no / 2), no / 2);
                    auto x_q = x_hat->narrow(1, c * (ni / 2), ni / 2);
                    auto dw_q = guarded_mm(dy_q.t(), x_q, prec, at::kFloat);
                    if (bc == 3) dy_hat.reset();
                    weight_grid::pruned_rows::dispatch_bwd_pair(
                        dw_q, scales, h_roots, mid_pair, no, ni, no / 4, true, bc, stream,
                        /*packed_is_quad=*/true);
                    dw_q.reset();
                    weight_grid::pruned::transform_vertical_into<true>(
                        mid_pair, grid_pair, v_roots, mo, 2 * mi, 1, stream);
                    weight_grid::gather_order::gather_pair_with_order<true>(
                        p, grid_pair, grad_p, g_st, bc, stream);
                }
            }
            dp = std::move(grad_p);
        } else {
            auto dw_hat = guarded_mm(dy_hat.t(), *x_hat, prec, at::kFloat);
            dy_hat.reset();
            dp = weight_grid::differentiate_weight<true>(
                p, std::move(dw_hat), no, ni, stream, /*spectral=*/true);
        }
    }
    dx_join.join_now();
    return std::make_tuple(std::move(dx), std::move(dp));
}

// -----------------------------------------------------------------------------
// 2. Spatial-Direct Path (v4: Zero-Fill & Direct BF16 Output Wiring)
// -----------------------------------------------------------------------------

std::tuple<at::Tensor, std::optional<at::Tensor>> spatial_direct_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& p,
    int no,
    int ni,
    int prec_mode,
    bool return_weight
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const bool empty_atoms = (p.size(0) == 0);
    auto f32_opts = p.options().dtype(torch::kFloat32);
    auto bf16_opts = p.options().dtype(torch::kBFloat16);

    if (is_bf16 && !return_weight) {
        // Direct BF16 output from launch_spatial_direct_forward: eliminates BOTH
        // FillFunctor zero-init AND w.to(bf16) cast!
        at::Tensor w_bf16 = empty_atoms ? at::zeros({no, ni}, bf16_opts) : at::empty({no, ni}, bf16_opts);
        launch_spatial_direct_forward(p, w_bf16, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor y = guarded_mm(x, w_bf16.t(), prec, x.scalar_type());
        return std::make_tuple(std::move(y), std::nullopt);
    }

    at::Tensor w = empty_atoms ? at::zeros({no, ni}, f32_opts) : at::empty({no, ni}, f32_opts);
    launch_spatial_direct_forward(p, w, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor y = guarded_mm(x, w.t(), prec, x.scalar_type());
    if (return_weight) {
        return std::make_tuple(std::move(y), std::optional<at::Tensor>(std::move(w)));
    }
    return std::make_tuple(std::move(y), std::nullopt);
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> spatial_direct_linear_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    int prec_mode,
    std::optional<at::Tensor> optional_w
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    check_input_matrix(dy, p, no, "dy");
    TORCH_CHECK(dy.size(0) == x.size(0), "dy batch size must match x");
    TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy dtype must match x");

    if (!compute_dx && !compute_dp) {
        return std::make_tuple(std::nullopt, std::nullopt);
    }

    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t atoms = p.size(0);
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    auto f32_opts = p.options().dtype(torch::kFloat32);
    auto bf16_opts = p.options().dtype(torch::kBFloat16);

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;

    at::Tensor dy_gemm;
    at::Tensor x_gemm;
    if (is_bf16 && compute_dx && compute_dp) {
        auto pair = fast_dual_f32_to_bf16(dy, x);
        dy_gemm = std::move(pair.first);
        x_gemm = std::move(pair.second);
    } else {
        dy_gemm = dy;
        x_gemm = x;
    }

    if (compute_dx) {
        if (optional_w.has_value()) {
            const at::Tensor& w = *optional_w;
            TORCH_CHECK(
                w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
                    w.size(0) == no && w.size(1) == ni &&
                    (w.scalar_type() == torch::kFloat32 ||
                     (is_bf16 && w.scalar_type() == torch::kBFloat16)) &&
                    w.device() == p.device(),
                "optional_w must be a contiguous float32 (or bfloat16 in BF16 mode) CUDA tensor [no, ni]"
            );
            dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        } else {
            auto w_opts = is_bf16 ? bf16_opts : f32_opts;
            at::Tensor w = (atoms == 0) ? at::zeros({no, ni}, w_opts) : at::empty({no, ni}, w_opts);
            launch_spatial_direct_forward(p, w, no, ni, prec, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
            w.reset();
        }
    }
    if (compute_dp) {
        at::Tensor dw = guarded_mm(
            dy_gemm.t(), x_gemm, prec, is_bf16 ? torch::kBFloat16 : torch::kFloat32);
        dy_gemm.reset();
        x_gemm.reset();
        at::Tensor grad_p = at::empty({atoms, 5}, f32_opts);
        launch_spatial_direct_backward(p, dw, grad_p, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dp_opt = std::move(grad_p);
    }
    return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
}

// -----------------------------------------------------------------------------
// 3. Matrix-Free Path
// -----------------------------------------------------------------------------

at::Tensor matrix_free_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& p,
    int no,
    int ni,
    int prec_mode
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t batch = x.size(0);
    auto f32_opts = p.options().dtype(torch::kFloat32);

    at::Tensor x_hat = at::empty({batch, ni}, f32_opts);
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor y_hat = at::empty({batch, no}, f32_opts);
    launch_matrix_free_forward(x_hat, p, y_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    x_hat.reset();

    at::Tensor y = at::empty({batch, no}, x.options());
    spectral_to_spatial(y_hat, y, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> matrix_free_linear_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    int prec_mode
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    check_input_matrix(dy, p, no, "dy");
    TORCH_CHECK(dy.size(0) == x.size(0), "dy batch size must match x");
    TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy dtype must match x");

    if (!compute_dx && !compute_dp) {
        return std::make_tuple(std::nullopt, std::nullopt);
    }

    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t batch = x.size(0);
    const int64_t atoms = p.size(0);
    auto f32_opts = p.options().dtype(torch::kFloat32);

    at::Tensor x_hat = at::empty({batch, ni}, f32_opts);
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor dy_hat = at::empty({batch, no}, f32_opts);
    spatial_to_spectral(dy, dy_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor dx_hat = compute_dx ? at::empty({batch, ni}, f32_opts) : at::empty({0}, f32_opts);
    at::Tensor grad_p = compute_dp ? at::empty({atoms, 5}, f32_opts) : at::empty({0}, f32_opts);

    launch_matrix_free_backward(
        x_hat, dy_hat, p, dx_hat, grad_p, no, ni, compute_dx, compute_dp, prec, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;
    if (compute_dx) {
        at::Tensor dx = at::empty({batch, ni}, x.options());
        spectral_to_spatial(dx_hat, dx, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dx_opt = std::move(dx);
    }
    if (compute_dp) {
        dp_opt = std::move(grad_p);
    }
    return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
}

// -----------------------------------------------------------------------------
// 4. NUFFT Large-N Path (passes prec directly for TF32/BF16 W=4 fast path!)
// -----------------------------------------------------------------------------

at::Tensor nufft_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& p,
    int no,
    int ni,
    int prec_mode
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t batch = x.size(0);
    auto f32_opts = p.options().dtype(torch::kFloat32);

    at::Tensor x_hat = at::empty({batch, ni}, f32_opts);
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor y_hat = at::empty({batch, no}, f32_opts);
    launch_nufft_forward(x_hat, p, y_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    x_hat.reset();

    at::Tensor y = at::empty({batch, no}, x.options());
    spectral_to_spatial(y_hat, y, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> nufft_linear_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    int prec_mode
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    check_input_matrix(dy, p, no, "dy");
    TORCH_CHECK(dy.size(0) == x.size(0), "dy batch size must match x");
    TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy dtype must match x");

    if (!compute_dx && !compute_dp) {
        return std::make_tuple(std::nullopt, std::nullopt);
    }

    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int64_t batch = x.size(0);
    const int64_t atoms = p.size(0);
    auto f32_opts = p.options().dtype(torch::kFloat32);

    at::Tensor x_hat = at::empty({batch, ni}, f32_opts);
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor dy_hat = at::empty({batch, no}, f32_opts);
    spatial_to_spectral(dy, dy_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor dx_hat = compute_dx ? at::empty({batch, ni}, f32_opts) : at::empty({0}, f32_opts);
    at::Tensor grad_p = compute_dp ? at::empty({atoms, 5}, f32_opts) : at::empty({0}, f32_opts);

    launch_nufft_backward(
        x_hat, dy_hat, p, dx_hat, grad_p, no, ni, compute_dx, compute_dp, prec, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;
    if (compute_dx) {
        at::Tensor dx = at::empty({batch, ni}, x.options());
        spectral_to_spatial(dx_hat, dx, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        dx_opt = std::move(dx);
    }
    if (compute_dp) {
        dp_opt = std::move(grad_p);
    }
    return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
}

// -----------------------------------------------------------------------------
// 5. Arch-Aware AUTO Dispatch Entry Points
// -----------------------------------------------------------------------------

std::string select_auto_mode(
    int no,
    int ni,
    int64_t batch,
    int64_t atoms,
    int prec_mode,
    bool retain_weight,
    int sm_arch
) {
    check_dims(no, ni);
    PrecisionMode prec = parse_precision(prec_mode);
    int resolved_sm = (sm_arch < 0) ? current_sm_arch(-1) : sm_arch;
    return std::string(auto_mode_name(
        select_auto_mode_for_sm(no, ni, batch, atoms, prec, retain_weight, resolved_sm)));
}

std::tuple<at::Tensor, std::optional<at::Tensor>> auto_linear_fwd(
    const at::Tensor& x,
    const at::Tensor& p,
    int no,
    int ni,
    int prec_mode,
    bool retain_weight
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    PrecisionMode prec = parse_precision(prec_mode);
    int sm = current_sm_arch(p.device().index());
    AutoMode mode = select_auto_mode_for_sm(no, ni, x.size(0), p.size(0), prec, retain_weight, sm);
    if (mode == AutoMode::SPATIAL_DIRECT) {
        return spatial_direct_linear_fwd(x, p, no, ni, prec_mode, retain_weight);
    }
    if (mode == AutoMode::MATRIX_FREE) {
        at::Tensor y = matrix_free_linear_fwd(x, p, no, ni, prec_mode);
        return std::make_tuple(std::move(y), std::nullopt);
    }
    return spectral_weight_linear_fwd(x, p, no, ni, prec_mode, retain_weight);
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> auto_linear_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    int prec_mode,
    std::optional<at::Tensor> optional_w
) {
    check_dims(no, ni);
    check_params(p);
    check_input_matrix(x, p, ni, "x");
    check_input_matrix(dy, p, no, "dy");
    PrecisionMode prec = parse_precision(prec_mode);
    const bool retain_weight = optional_w.has_value();
    int sm = current_sm_arch(p.device().index());
    AutoMode mode = select_auto_mode_for_sm(no, ni, x.size(0), p.size(0), prec, retain_weight, sm);
    if (mode == AutoMode::SPATIAL_DIRECT) {
        return spatial_direct_linear_bwd(
            x, dy, p, no, ni, compute_dx, compute_dp, prec_mode, std::move(optional_w));
    }
    if (mode == AutoMode::MATRIX_FREE) {
        return matrix_free_linear_bwd(x, dy, p, no, ni, compute_dx, compute_dp, prec_mode);
    }
    return spectral_weight_linear_bwd(
        x, dy, p, no, ni, compute_dx, compute_dp, prec_mode, std::move(optional_w));
}

// -----------------------------------------------------------------------------
// 6. Debug & Architecture Helpers
// -----------------------------------------------------------------------------

at::Tensor debug_spatial_to_spectral(const at::Tensor& x) {
    TORCH_CHECK(
        x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
            (x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kBFloat16) &&
            x.size(1) >= 8 && (x.size(1) % 4 == 0),
        "expected contiguous float32/bfloat16 CUDA tensor of shape [B, n] with n >= 8 and n % 4 == 0"
    );
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor x_hat = at::empty_like(x, x.options().dtype(torch::kFloat32));
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return x_hat;
}

at::Tensor debug_spatial_to_spectral_bf16(const at::Tensor& x) {
    TORCH_CHECK(
        x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
            (x.scalar_type() == torch::kFloat32 || x.scalar_type() == torch::kBFloat16) &&
            x.size(1) >= 8 && (x.size(1) % 4 == 0),
        "expected contiguous float32/bfloat16 CUDA tensor of shape [B, n] with n >= 8 and n % 4 == 0"
    );
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor x_hat = at::empty_like(x, x.options().dtype(torch::kBFloat16));
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return x_hat;
}

at::Tensor debug_spectral_to_spatial(const at::Tensor& x_hat) {
    TORCH_CHECK(
        x_hat.is_cuda() && x_hat.is_contiguous() && x_hat.dim() == 2 &&
            (x_hat.scalar_type() == torch::kFloat32 || x_hat.scalar_type() == torch::kBFloat16) &&
            x_hat.size(1) >= 8 && (x_hat.size(1) % 4 == 0),
        "expected contiguous float32/bfloat16 CUDA tensor of shape [B, n] with n >= 8 and n % 4 == 0"
    );
    c10::cuda::CUDAGuard device_guard(x_hat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor y = at::empty_like(x_hat, x_hat.options().dtype(torch::kFloat32));
    spectral_to_spatial(x_hat, y, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor debug_spectral_weight(const at::Tensor& p, int no, int ni, int prec_mode) {
    check_dims(no, ni);
    check_params(p);
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor w_hat = at::empty({no, ni}, p.options().dtype(torch::kFloat32));
    launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w_hat;
}

at::Tensor debug_spectral_weight_bwd(
    const at::Tensor& p, const at::Tensor& dw_hat, int no, int ni, int prec_mode
) {
    check_dims(no, ni);
    check_params(p);
    TORCH_CHECK(
        dw_hat.is_cuda() && dw_hat.is_contiguous() && dw_hat.dim() == 2 &&
            dw_hat.size(0) == no && dw_hat.size(1) == ni &&
            (dw_hat.scalar_type() == torch::kFloat32 ||
             (prec_mode == 2 && dw_hat.scalar_type() == torch::kBFloat16)) &&
            dw_hat.device() == p.device(),
        "expected contiguous float32 (or bfloat16 in BF16 mode) CUDA tensor dw_hat[no, ni]"
    );
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor grad_p = at::empty({p.size(0), 5}, p.options().dtype(torch::kFloat32));
    launch_spectral_fast_backward(p, dw_hat, grad_p, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

std::tuple<at::Tensor, at::Tensor> debug_spectral_weight_bwd_shared(
    const at::Tensor& p, const at::Tensor& dw_hat, int no, int ni, int prec_mode
) {
    check_dims(no, ni);
    check_params(p);
    TORCH_CHECK(
        dw_hat.is_cuda() && dw_hat.is_contiguous() && dw_hat.dim() == 2 &&
            dw_hat.size(0) == no && dw_hat.size(1) == ni &&
            (dw_hat.scalar_type() == torch::kFloat32 ||
             (prec_mode == 2 && dw_hat.scalar_type() == torch::kBFloat16)) &&
            dw_hat.device() == p.device(),
        "expected contiguous float32 (or bfloat16 in BF16 mode) CUDA tensor dw_hat[no, ni]"
    );
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto f32_opts = p.options().dtype(torch::kFloat32);
    at::Tensor w_hat = at::empty({no, ni}, f32_opts);
    at::Tensor grad_p = at::empty({p.size(0), 5}, f32_opts);
    launch_spectral_fast_bwd_shared(p, dw_hat, w_hat, grad_p, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(std::move(w_hat), std::move(grad_p));
}

at::Tensor debug_spectral_weight_fused(const at::Tensor& p, int no, int ni, int prec_mode) {
    check_dims(no, ni);
    check_params(p);
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor w_hat = at::zeros({no, ni}, p.options().dtype(torch::kFloat32));
    launch_spectral_weight_forward(p, w_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w_hat;
}

at::Tensor debug_spectral_weight_bwd_fused(
    const at::Tensor& p, const at::Tensor& dw_hat, int no, int ni, int prec_mode
) {
    check_dims(no, ni);
    check_params(p);
    TORCH_CHECK(
        dw_hat.is_cuda() && dw_hat.is_contiguous() && dw_hat.dim() == 2 &&
            dw_hat.size(0) == no && dw_hat.size(1) == ni &&
            dw_hat.scalar_type() == torch::kFloat32 && dw_hat.device() == p.device(),
        "expected contiguous float32 CUDA tensor dw_hat[no, ni]"
    );
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor grad_p = at::zeros({p.size(0), 5}, p.options().dtype(torch::kFloat32));
    launch_spectral_weight_backward(p, dw_hat, grad_p, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

at::Tensor debug_spatial_weight(const at::Tensor& p, int no, int ni, int prec_mode) {
    check_dims(no, ni);
    check_params(p);
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto f32_opts = p.options().dtype(torch::kFloat32);
    at::Tensor w = (p.size(0) == 0) ? at::zeros({no, ni}, f32_opts) : at::empty({no, ni}, f32_opts);
    launch_spatial_direct_forward(p, w, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w;
}

at::Tensor debug_spectral_weight_to_spatial(const at::Tensor& w_hat) {
    TORCH_CHECK(
        w_hat.is_cuda() && w_hat.is_contiguous() && w_hat.dim() == 2 &&
            w_hat.scalar_type() == torch::kFloat32,
        "expected contiguous float32 CUDA tensor [no, ni]"
    );
    check_dims(static_cast<int>(w_hat.size(0)), static_cast<int>(w_hat.size(1)));
    c10::cuda::CUDAGuard device_guard(w_hat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor w = at::empty_like(w_hat);
    spectral_weight_to_spatial(w_hat, w, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w;
}

at::Tensor debug_spatial_weight_to_spectral(const at::Tensor& dw) {
    TORCH_CHECK(
        dw.is_cuda() && dw.is_contiguous() && dw.dim() == 2 &&
            dw.scalar_type() == torch::kFloat32,
        "expected contiguous float32 CUDA tensor [no, ni]"
    );
    check_dims(static_cast<int>(dw.size(0)), static_cast<int>(dw.size(1)));
    c10::cuda::CUDAGuard device_guard(dw.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor dw_hat = at::empty_like(dw);
    spatial_weight_to_spectral(dw, dw_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dw_hat;
}

std::tuple<int, int> arch_info() {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    return std::make_tuple(prop.major * 10 + prop.minor, static_cast<int>(CUDART_VERSION));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("spectral_weight_make_w", &spectral_weight_make_w);
    m.def(
        "spectral_weight_forward",
        &spectral_weight_linear_fwd,
        py::arg("x"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("prec_mode"),
        py::arg("return_weight") = false
    );
    m.def(
        "spectral_weight_linear_fwd",
        &spectral_weight_linear_fwd,
        py::arg("x"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("prec_mode"),
        py::arg("return_weight") = false
    );
    m.def(
        "spectral_weight_linear_bwd",
        &spectral_weight_linear_bwd,
        py::arg("x"),
        py::arg("dy"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("compute_dx"),
        py::arg("compute_dp"),
        py::arg("prec_mode"),
        py::arg("optional_w") = std::nullopt
    );

    m.def(
        "nufft_weight_linear_fwd",
        &nufft_weight_linear_fwd<false>,
        py::arg("x"), py::arg("p"), py::arg("no"), py::arg("ni"),
        py::arg("prec_mode"), py::arg("return_weight") = false
    );
    m.def(
        "nufft_weight_linear_bwd",
        &nufft_weight_linear_bwd<false>,
        py::arg("x"), py::arg("dy"), py::arg("p"), py::arg("no"), py::arg("ni"),
        py::arg("compute_dx"), py::arg("compute_dp"),
        py::arg("prec_mode"), py::arg("optional_w") = std::nullopt
    );

    m.def("_nufft_compact_fwd", &nufft_weight_linear_fwd<true>);
    m.def("_nufft_compact_bwd", &nufft_weight_linear_bwd<true>);
    m.def(
        "_nufft_packed_fwd",
        &nufft_packed_fwd,
        py::arg("x"), py::arg("p"), py::arg("no"), py::arg("ni"),
        py::arg("prec_mode"), py::arg("return_weight") = true,
        py::arg("save_x_hat_transposed") = false
    );
    m.def(
        "_nufft_packed_bwd",
        &nufft_packed_bwd,
        py::arg("dy"), py::arg("p"), py::arg("no"), py::arg("ni"),
        py::arg("prec_mode"), py::arg("x_hat"), py::arg("w_hat"),
        py::arg("compute_dx") = false,
        py::arg("x_scale") = std::nullopt,
        py::arg("w_scale") = std::nullopt,
        py::arg("x_hat_transposed") = false
    );

    m.def(
        "spatial_direct_linear_fwd",
        &spatial_direct_linear_fwd,
        py::arg("x"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("prec_mode"),
        py::arg("return_weight") = false
    );
    m.def(
        "spatial_direct_linear_bwd",
        &spatial_direct_linear_bwd,
        py::arg("x"),
        py::arg("dy"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("compute_dx"),
        py::arg("compute_dp"),
        py::arg("prec_mode"),
        py::arg("optional_w") = std::nullopt
    );

    m.def("matrix_free_linear_fwd", &matrix_free_linear_fwd);
    m.def("matrix_free_linear_bwd", &matrix_free_linear_bwd);

    m.def("nufft_linear_fwd", &nufft_linear_fwd);
    m.def("nufft_linear_bwd", &nufft_linear_bwd);

    m.def(
        "select_auto_mode",
        &select_auto_mode,
        py::arg("no"),
        py::arg("ni"),
        py::arg("batch"),
        py::arg("atoms"),
        py::arg("prec_mode"),
        py::arg("retain_weight") = false,
        py::arg("sm_arch") = -1
    );
    m.def(
        "auto_linear_fwd",
        &auto_linear_fwd,
        py::arg("x"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("prec_mode"),
        py::arg("retain_weight") = false
    );
    m.def(
        "auto_linear_bwd",
        &auto_linear_bwd,
        py::arg("x"),
        py::arg("dy"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("compute_dx"),
        py::arg("compute_dp"),
        py::arg("prec_mode"),
        py::arg("optional_w") = std::nullopt
    );

    m.def("debug_spatial_to_spectral", &debug_spatial_to_spectral);
    m.def("debug_spatial_to_spectral_bf16", &debug_spatial_to_spectral_bf16);
    m.def("debug_spectral_to_spatial", &debug_spectral_to_spatial);
    m.def("debug_spectral_weight", &debug_spectral_weight);
    m.def("debug_spectral_weight_bwd", &debug_spectral_weight_bwd);
    m.def("debug_spectral_weight_bwd_shared", &debug_spectral_weight_bwd_shared);
    m.def("debug_spectral_weight_fused", &debug_spectral_weight_fused);
    m.def("debug_spectral_weight_bwd_fused", &debug_spectral_weight_bwd_fused);
    m.def("debug_spatial_weight", &debug_spatial_weight);
    m.def("debug_spectral_weight_to_spatial", &debug_spectral_weight_to_spatial);
    m.def("debug_spatial_weight_to_spectral", &debug_spatial_weight_to_spectral);
    m.def("arch_info", &arch_info);
}
