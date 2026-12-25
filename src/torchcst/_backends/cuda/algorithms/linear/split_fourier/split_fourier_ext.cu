// PyBind11 CUDA extension for Split Fourier Linear forward/backward paths.
// All device launches execute asynchronously on the current CUDA stream without
// host synchronization, keeping every path compatible with CUDA Graph capture.

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <optional>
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

namespace {

using torchcst::split_fourier::PrecisionMode;
using torchcst::split_fourier::cublas_gemm_ex_raw;
using torchcst::split_fourier::launch_matrix_free_backward;
using torchcst::split_fourier::launch_matrix_free_forward;
using torchcst::split_fourier::launch_nufft_backward;
using torchcst::split_fourier::launch_nufft_forward;
using torchcst::split_fourier::launch_spatial_direct_backward;
using torchcst::split_fourier::launch_spatial_direct_forward;
using torchcst::split_fourier::launch_spectral_fast_backward;
using torchcst::split_fourier::launch_spectral_fast_forward;
using torchcst::split_fourier::launch_spectral_weight_backward;
using torchcst::split_fourier::launch_spectral_weight_forward;
using torchcst::split_fourier::spatial_to_spectral;
using torchcst::split_fourier::spatial_weight_to_spectral;
using torchcst::split_fourier::spectral_to_spatial;
using torchcst::split_fourier::spectral_weight_to_spatial;

inline PrecisionMode parse_precision(int prec_mode) {
    TORCH_CHECK(
        prec_mode >= 0 && prec_mode <= 2,
        "prec_mode must be 0 (FP32_EXACT), 1 (TF32), or 2 (BF16), got ",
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

inline at::Tensor cast_if_needed(const at::Tensor& t, c10::ScalarType dtype) {
    if (t.scalar_type() == dtype) {
        return t;
    }
    if (!t.is_contiguous() && t.dim() == 2 && t.t().is_contiguous()) {
        return t.t().to(dtype).t();
    }
    return t.to(dtype);
}

// Inspect a 2D tensor's row-major / pure-transpose layout without copying.
// If neither contiguous nor pure-transposed-contiguous, materializes a contiguous copy.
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
//                 (zero BF16->FP32 output cast kernel and zero BF16 output rounding!)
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

    // FP32_EXACT or TF32: FP32 inputs -> FP32 output directly via cublasGemmEx.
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

// -----------------------------------------------------------------------------
// 1. Spectral-Weight Path (Turbo cuBLAS + Zero-FP64-Loop Basis Pipeline)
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

    at::Tensor w_hat = at::empty({no, ni}, f32_opts);
    launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const bool use_spectral_mm = (!return_weight) && (batch < std::min(no, ni) / 2);
    if (use_spectral_mm) {
        // spatial_to_spectral accepts FP32 or BF16 x directly (zero pre-cast).
        at::Tensor x_hat = at::empty({batch, ni}, f32_opts);
        spatial_to_spectral(x, x_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor y_hat = guarded_mm(x_hat, w_hat.t(), prec, torch::kFloat32);
        w_hat.reset();
        x_hat.reset();

        // spectral_to_spatial writes directly into x.scalar_type() (zero post-cast).
        at::Tensor y = at::empty({batch, no}, x.options());
        spectral_to_spatial(y_hat, y, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::move(y), std::nullopt);
    }

    at::Tensor w = at::empty({no, ni}, f32_opts);
    spectral_weight_to_spatial(w_hat, w, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    w_hat.reset();

    // guarded_mm writes directly into x.scalar_type() via cublasGemmEx
    // (for BF16, casts w once and avoids any BF16->FP32 output cast kernel).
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

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;

    if (optional_w.has_value()) {
        const at::Tensor& w = *optional_w;
        TORCH_CHECK(
            w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
                w.size(0) == no && w.size(1) == ni &&
                w.scalar_type() == torch::kFloat32 && w.device() == p.device(),
            "optional_w must be a contiguous float32 CUDA tensor of shape [no, ni]"
        );
        // For BF16 when computing both dx and dp, cast dy ONCE and reuse.
        at::Tensor dy_gemm =
            (prec == PrecisionMode::BF16 && compute_dx && compute_dp)
                ? cast_if_needed(dy, torch::kBFloat16)
                : dy;
        if (compute_dx) {
            dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        }
        if (compute_dp) {
            at::Tensor dw = guarded_mm(dy_gemm.t(), x, prec, torch::kFloat32);
            dy_gemm.reset();
            at::Tensor dw_hat = at::empty({no, ni}, f32_opts);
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

    const bool use_spectral_mm = (batch < std::min(no, ni) / 2);
    if (use_spectral_mm) {
        at::Tensor dy_hat = at::empty({batch, no}, f32_opts);
        spatial_to_spectral(dy, dy_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor dy_hat_gemm =
            (prec == PrecisionMode::BF16 && compute_dx && compute_dp)
                ? cast_if_needed(dy_hat, torch::kBFloat16)
                : dy_hat;

        if (compute_dx) {
            at::Tensor w_hat = at::empty({no, ni}, f32_opts);
            launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            at::Tensor dx_hat = guarded_mm(dy_hat_gemm, w_hat, prec, torch::kFloat32);
            w_hat.reset();

            at::Tensor dx = at::empty({batch, ni}, x.options());
            spectral_to_spatial(dx_hat, dx, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dx_opt = std::move(dx);
        }
        if (compute_dp) {
            at::Tensor x_hat = at::empty({batch, ni}, f32_opts);
            spatial_to_spectral(x, x_hat, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            at::Tensor dw_hat = guarded_mm(dy_hat_gemm.t(), x_hat, prec, torch::kFloat32);
            dy_hat_gemm.reset();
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
    // Cast dy ONCE for BF16 when both dx and dp are requested.
    at::Tensor dy_gemm =
        (prec == PrecisionMode::BF16 && compute_dx && compute_dp)
            ? cast_if_needed(dy, torch::kBFloat16)
            : dy;

    if (compute_dx) {
        at::Tensor w_hat = at::empty({no, ni}, f32_opts);
        launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor w = at::empty({no, ni}, f32_opts);
        spectral_weight_to_spatial(w_hat, w, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        w_hat.reset();

        dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        w.reset();
    }
    if (compute_dp) {
        at::Tensor dw = guarded_mm(dy_gemm.t(), x, prec, torch::kFloat32);
        dy_gemm.reset();
        at::Tensor dw_hat = at::empty({no, ni}, f32_opts);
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

// -----------------------------------------------------------------------------
// 2. Spatial-Direct Path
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

    auto f32_opts = p.options().dtype(torch::kFloat32);
    at::Tensor w = at::zeros({no, ni}, f32_opts);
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
    auto f32_opts = p.options().dtype(torch::kFloat32);

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;

    at::Tensor dy_gemm =
        (prec == PrecisionMode::BF16 && compute_dx && compute_dp)
            ? cast_if_needed(dy, torch::kBFloat16)
            : dy;

    if (compute_dx) {
        if (optional_w.has_value()) {
            const at::Tensor& w = *optional_w;
            TORCH_CHECK(
                w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
                    w.size(0) == no && w.size(1) == ni &&
                    w.scalar_type() == torch::kFloat32 && w.device() == p.device(),
                "optional_w must be a contiguous float32 CUDA tensor of shape [no, ni]"
            );
            dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        } else {
            at::Tensor w = at::zeros({no, ni}, f32_opts);
            launch_spatial_direct_forward(p, w, no, ni, prec, stream);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
            w.reset();
        }
    }
    if (compute_dp) {
        at::Tensor dw = guarded_mm(dy_gemm.t(), x, prec, torch::kFloat32);
        dy_gemm.reset();
        at::Tensor grad_p = at::zeros({atoms, 5}, f32_opts);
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

    at::Tensor y_hat = at::zeros({batch, no}, f32_opts);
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

    at::Tensor dx_hat = compute_dx ? at::zeros({batch, ni}, f32_opts) : at::empty({0}, f32_opts);
    at::Tensor grad_p = compute_dp ? at::zeros({atoms, 5}, f32_opts) : at::empty({0}, f32_opts);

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
// 4. NUFFT Large-N Path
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

    at::Tensor y_hat = at::zeros({batch, no}, f32_opts);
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

    at::Tensor dx_hat = compute_dx ? at::zeros({batch, ni}, f32_opts) : at::empty({0}, f32_opts);
    at::Tensor grad_p = compute_dp ? at::zeros({atoms, 5}, f32_opts) : at::empty({0}, f32_opts);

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
// 5. Debug & Architecture Helpers
// -----------------------------------------------------------------------------

at::Tensor debug_spatial_to_spectral(const at::Tensor& x) {
    TORCH_CHECK(
        x.is_cuda() && x.is_contiguous() && x.dim() == 2 &&
            x.scalar_type() == torch::kFloat32 &&
            x.size(1) >= 8 && (x.size(1) % 4 == 0),
        "expected contiguous float32 CUDA tensor of shape [B, n] with n >= 8 and n % 4 == 0"
    );
    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor x_hat = at::empty_like(x);
    spatial_to_spectral(x, x_hat, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return x_hat;
}

at::Tensor debug_spectral_to_spatial(const at::Tensor& x_hat) {
    TORCH_CHECK(
        x_hat.is_cuda() && x_hat.is_contiguous() && x_hat.dim() == 2 &&
            x_hat.scalar_type() == torch::kFloat32 &&
            x_hat.size(1) >= 8 && (x_hat.size(1) % 4 == 0),
        "expected contiguous float32 CUDA tensor of shape [B, n] with n >= 8 and n % 4 == 0"
    );
    c10::cuda::CUDAGuard device_guard(x_hat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor y = at::empty_like(x_hat);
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
            dw_hat.scalar_type() == torch::kFloat32 && dw_hat.device() == p.device(),
        "expected contiguous float32 CUDA tensor dw_hat[no, ni]"
    );
    PrecisionMode prec = parse_precision(prec_mode);
    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    at::Tensor grad_p = at::empty({p.size(0), 5}, p.options().dtype(torch::kFloat32));
    launch_spectral_fast_backward(p, dw_hat, grad_p, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

// Exposes the custom fused WGMMA/TCGen05/MMA spectral weight kernels directly
// so all SM80/86/89/90a/100a/120a custom kernels remain compiled and testable.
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
    at::Tensor w = at::zeros({no, ni}, p.options().dtype(torch::kFloat32));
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

    m.def("debug_spatial_to_spectral", &debug_spatial_to_spectral);
    m.def("debug_spectral_to_spatial", &debug_spectral_to_spatial);
    m.def("debug_spectral_weight", &debug_spectral_weight);
    m.def("debug_spectral_weight_bwd", &debug_spectral_weight_bwd);
    m.def("debug_spectral_weight_fused", &debug_spectral_weight_fused);
    m.def("debug_spectral_weight_bwd_fused", &debug_spectral_weight_bwd_fused);
    m.def("debug_spatial_weight", &debug_spatial_weight);
    m.def("debug_spectral_weight_to_spatial", &debug_spectral_weight_to_spatial);
    m.def("debug_spatial_weight_to_spectral", &debug_spatial_weight_to_spectral);
    m.def("arch_info", &arch_info);
}
