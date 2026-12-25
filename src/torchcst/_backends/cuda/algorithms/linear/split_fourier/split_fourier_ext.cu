// PyBind11 CUDA extension for Split Fourier Linear forward/backward paths (v3 Turbo).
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

namespace {

using torchcst::split_fourier::PrecisionMode;
using torchcst::split_fourier::cublas_gemm_ex_raw;
using torchcst::split_fourier::current_sm_arch;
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
using torchcst::split_fourier::normalize_sm_arch;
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
// Architecture-Aware AUTO Dispatch Heuristic (SM80/86, SM89, SM90a, SM100a, SM120a)
// -----------------------------------------------------------------------------
// Grounded in multi-GPU empirical profiles across Ampere, Ada L4, Hopper, Blackwell:
//   1. spatial_direct beats spectral_fast_gemm at small widths (<= 256, B >= 256;
//      down to B >= 128 on Blackwell sm_120a or non-pow2 widths avoiding cuFFT).
//   2. matrix_free wins for very wide exact mode (>= 2048 exceeding exact dense
//      budget, or large widths >= 1024 with small B where O(B*A*(no+ni)) < O(A*no*ni)).
//   3. spectral_fast_gemm dominates medium widths (<= 1024, or small B <= 512).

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

    // 1. Small widths: spatial_direct avoids 2D half-bin FFT overhead completely.
    if (sm >= 1200) {
        // SM120a (Workstation/GeForce Blackwell, 96-128 MB L2 + GDDR7):
        // spatial_direct dominates up through max_n <= 256.
        const int64_t min_b = fast_fft_both ? 128LL : 64LL;
        if (max_n <= 256 && batch >= min_b) {
            return AutoMode::SPATIAL_DIRECT;
        }
    } else if (sm == 900 || sm == 1000 || sm == 1010 || sm == 1030) {
        // SM90a / SM100a (Hopper / Datacenter Blackwell): massive cuBLAS Tensor Core
        // throughput favors spectral_fast_gemm at n=256; spatial_direct wins at <= 128
        // (or non-pow2 <= 256).
        if ((max_n <= 128 && batch >= 256LL) ||
            (!fast_fft_both && max_n <= 256 && batch >= 128LL)) {
            return AutoMode::SPATIAL_DIRECT;
        }
    } else if (sm == 890) {
        // SM89 (Ada Lovelace L4 / RTX 4090 / 6000 Ada, 48-96 MB L2):
        const int64_t min_b = fast_fft_both ? 256LL : 128LL;
        if (max_n <= 256 && batch >= min_b) {
            return AutoMode::SPATIAL_DIRECT;
        }
    } else {
        // SM80 / SM86 / SM87 (Ampere A100 / RTX 3090 / 3070):
        const int64_t min_b = fast_fft_both ? 256LL : 128LL;
        if (max_n <= 256 && batch >= min_b) {
            return AutoMode::SPATIAL_DIRECT;
        }
    }

    // 2. Very wide exact mode or small-batch wide regime -> matrix_free (zero dense W).
    if (!retain_weight) {
        // Datacenter HBM GPUs (SM80, SM90a, SM100a) tolerate a 16 MiB transient W;
        // consumer/workstation/L4 GPUs (SM86, SM89, SM120a) switch to matrix_free at > 8 MiB.
        const bool datacenter_hbm =
            (sm == 800 || sm == 900 || sm == 1000 || sm == 1010 || sm == 1030);
        const int64_t exact_w_budget_bytes =
            datacenter_hbm ? (16LL * 1024LL * 1024LL) : (8LL * 1024LL * 1024LL);

        if (max_n >= 2048 && w_bytes_f32 > exact_w_budget_bytes) {
            return AutoMode::MATRIX_FREE;
        }
        // FLOP crossover for wide shapes (square or rectangular):
        // O(2 * B * A * (no + ni)) < O(A * no * ni) <=> 2 * B * (no + ni) < no * ni.
        if (max_n >= 1024 && (2LL * batch * static_cast<int64_t>(no + ni) < w_elems)) {
            return AutoMode::MATRIX_FREE;
        }
    }

    // 3. Medium widths (<= 1024) and wide-large-batch shapes -> spectral_fast_gemm.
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
// 1. Spectral-Weight Path (v3 Turbo: Fused 2D Dual-Axis Basis + Fused BF16 Epilogue)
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
        // In BF16 mode, fuse BF16 output directly into BOTH launch_spectral_fast_forward
        // and spatial_to_spectral -> ZERO cast kernels on the entire spectral forward path!
        at::Tensor w_hat = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
        launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        at::Tensor x_hat = at::empty({batch, ni}, is_bf16 ? bf16_opts : f32_opts);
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

    at::Tensor w_hat = at::empty({no, ni}, f32_opts);
    launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (is_bf16 && !return_weight) {
        // Fused BF16 epilogue in spectral_weight_to_spatial eliminates w.to(bf16) cast!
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
        at::Tensor dy_gemm =
            (is_bf16 && compute_dx && compute_dp) ? cast_if_needed(dy, torch::kBFloat16) : dy;
        if (compute_dx) {
            dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        }
        if (compute_dp) {
            at::Tensor dw = guarded_mm(dy_gemm.t(), x, prec, torch::kFloat32);
            dy_gemm.reset();
            // Fused BF16 epilogue writes dw_hat directly in BF16 -> zero cast before cuBLAS!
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
        // Fused BF16 output directly from spatial_to_spectral eliminates dy_hat.to(bf16)
        // and x_hat.to(bf16) round-trips completely!
        at::Tensor dy_hat = at::empty({batch, no}, is_bf16 ? bf16_opts : f32_opts);
        spatial_to_spectral(dy, dy_hat, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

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

            // Write dw_hat directly in BF16 when prec==BF16 (FP32 internal TC accumulation,
            // zero cast before launch_spectral_fast_backward!).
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
    at::Tensor dy_gemm =
        (is_bf16 && compute_dx && compute_dp) ? cast_if_needed(dy, torch::kBFloat16) : dy;

    if (compute_dx) {
        at::Tensor w_hat = at::empty({no, ni}, f32_opts);
        launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // Fused BF16 epilogue eliminates w.to(bf16) cast!
        at::Tensor w = at::empty({no, ni}, is_bf16 ? bf16_opts : f32_opts);
        spectral_weight_to_spatial(w_hat, w, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        w_hat.reset();

        dx_opt = guarded_mm(dy_gemm, w, prec, x.scalar_type());
        w.reset();
    }
    if (compute_dp) {
        at::Tensor dw = guarded_mm(dy_gemm.t(), x, prec, torch::kFloat32);
        dy_gemm.reset();
        // Fused BF16 epilogue writes dw_hat directly in BF16 -> zero cast before cuBLAS!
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
                    (w.scalar_type() == torch::kFloat32 ||
                     (prec == PrecisionMode::BF16 && w.scalar_type() == torch::kBFloat16)) &&
                    w.device() == p.device(),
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
    m.def("debug_spectral_weight_fused", &debug_spectral_weight_fused);
    m.def("debug_spectral_weight_bwd_fused", &debug_spectral_weight_bwd_fused);
    m.def("debug_spatial_weight", &debug_spatial_weight);
    m.def("debug_spectral_weight_to_spatial", &debug_spectral_weight_to_spatial);
    m.def("debug_spatial_weight_to_spectral", &debug_spatial_weight_to_spectral);
    m.def("arch_info", &arch_info);
}
