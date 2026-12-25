// PyBind11 CUDA extension for Split Fourier CSTConv2d (channel_taps & patch).
// All device launches execute asynchronously on the current CUDA stream without
// host synchronization, keeping every path 100% compatible with CUDA Graph capture.

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Context.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>

#include "arch_traits.cuh"
#include "hopper_blackwell_mma.cuh"
#include "half_bin_transform.cuh"
#include "spectral_fast_gemm.cuh"
#include "spatial_direct.cuh"

#include "conv2d_layout.cuh"
#include "conv2d_half_bin.cuh"
#include "conv2d_spectral_fast.cuh"
#include "conv2d_spatial_direct.cuh"

namespace {

using torchcst::split_fourier::PrecisionMode;
using torchcst::split_fourier::launch_spatial_direct_backward;
using torchcst::split_fourier::launch_spatial_direct_forward;
using torchcst::split_fourier::launch_spectral_fast_backward;
using torchcst::split_fourier::launch_spectral_fast_bwd_shared;
using torchcst::split_fourier::launch_spectral_fast_forward;
using torchcst::split_fourier::spectral_weight_to_spatial;

using torchcst::split_fourier::conv2d::batched_spatial_weight_to_spectral;
using torchcst::split_fourier::conv2d::batched_spectral_weight_to_spatial;
using torchcst::split_fourier::conv2d::fast_cast_bf16_to_f32;
using torchcst::split_fourier::conv2d::fast_cast_f32_to_bf16;
using torchcst::split_fourier::conv2d::launch_conv2d_spatial_direct_backward;
using torchcst::split_fourier::conv2d::launch_conv2d_spatial_direct_forward;
using torchcst::split_fourier::conv2d::launch_conv2d_spectral_fast_backward;
using torchcst::split_fourier::conv2d::launch_conv2d_spectral_fast_bwd_shared;
using torchcst::split_fourier::conv2d::launch_conv2d_spectral_fast_forward;
using torchcst::split_fourier::conv2d::launch_nchw_to_taps;
using torchcst::split_fourier::conv2d::launch_patch_nchw_to_nhwc;
using torchcst::split_fourier::conv2d::launch_patch_nhwc_to_nchw;
using torchcst::split_fourier::conv2d::launch_taps_to_nchw;

constexpr int kModeAuto = 0;
constexpr int kModeSpectralWeight = 1;
constexpr int kModeSpatialDirect = 2;

// -----------------------------------------------------------------------------
// RAII Precision Contract Guard for cuBLAS & cuDNN TF32 flags
//   FP32_EXACT -> forces both allowTF32CuBLAS & allowTF32CuDNN to false
//   TF32       -> forces both allowTF32CuBLAS & allowTF32CuDNN to true
//   BF16       -> leaves TF32 flags untouched and uses bfloat16 operands
// -----------------------------------------------------------------------------
struct ScopedConvPrecisionGuard {
    bool active;
    bool prev_cublas_tf32;
    bool prev_cudnn_tf32;

    explicit ScopedConvPrecisionGuard(PrecisionMode prec)
        : active(prec != PrecisionMode::BF16),
          prev_cublas_tf32(false),
          prev_cudnn_tf32(false) {
        if (active) {
            auto& ctx = at::globalContext();
            prev_cublas_tf32 = ctx.allowTF32CuBLAS();
            prev_cudnn_tf32 = ctx.allowTF32CuDNN();
            const bool enable_tf32 = (prec == PrecisionMode::TF32);
            ctx.setAllowTF32CuBLAS(enable_tf32);
            ctx.setAllowTF32CuDNN(enable_tf32);
        }
    }

    ~ScopedConvPrecisionGuard() {
        if (active) {
            auto& ctx = at::globalContext();
            ctx.setAllowTF32CuBLAS(prev_cublas_tf32);
            ctx.setAllowTF32CuDNN(prev_cudnn_tf32);
        }
    }

    ScopedConvPrecisionGuard(const ScopedConvPrecisionGuard&) = delete;
    ScopedConvPrecisionGuard& operator=(const ScopedConvPrecisionGuard&) = delete;
};

inline PrecisionMode parse_precision(int prec_mode) {
    TORCH_CHECK(
        prec_mode >= 0 && prec_mode <= 2,
        "prec_mode must be 0 (FP32_EXACT), 1 (TF32), or 2 (BF16), got ",
        prec_mode
    );
    return static_cast<PrecisionMode>(prec_mode);
}

inline bool is_pow2_fast_fft(int n) {
    return n >= 8 && n <= 1024 && ((n & (n - 1)) == 0);
}

inline int resolve_conv2d_mode(
    int mode_enum,
    int no,
    int ni,
    int T,
    int64_t a_per_tap,
    bool is_patch,
    PrecisionMode prec
) {
    TORCH_CHECK(
        mode_enum >= kModeAuto && mode_enum <= kModeSpatialDirect,
        "mode_enum must be 0 (AUTO), 1 (SPECTRAL_WEIGHT), or 2 (SPATIAL_DIRECT), got ",
        mode_enum
    );
    if (mode_enum != kModeAuto) {
        return mode_enum;
    }
    const int max_n = std::max(no, ni);
    if (is_patch) {
        // Small patch stems (e.g., ConvNeXt 3->96 4x4) win in SPATIAL_DIRECT.
        if (no <= 96 && ni <= 96) {
            return kModeSpatialDirect;
        }
        if ((!is_pow2_fast_fft(no) || !is_pow2_fast_fft(ni)) &&
            max_n <= 256 && a_per_tap <= 512) {
            return kModeSpatialDirect;
        }
        return kModeSpectralWeight;
    }
    // Channel-taps BF16 Tensor Core SPATIAL_DIRECT avoids materializing w_hat[T,no,ni]
    // and FFT passes on 256..512 channels when A_tap is compact (<= 256).
    if (prec == PrecisionMode::BF16 && max_n >= 256 && max_n <= 512 && a_per_tap <= 256) {
        return kModeSpatialDirect;
    }
    if (T <= 9 && max_n <= 32) {
        return kModeSpatialDirect;
    }
    if (T <= 9 && (!is_pow2_fast_fft(no) || !is_pow2_fast_fft(ni)) && max_n <= 128) {
        return kModeSpatialDirect;
    }
    return kModeSpectralWeight;
}

inline void check_split_fourier_dims(int no, int ni) {
    TORCH_CHECK(
        no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
        "split_fourier conv2d requires chart features >= 8 and divisible by 4, got (",
        no, ", ", ni, ")"
    );
}

inline void check_kernel_shape(int kh, int kw, int64_t groups) {
    TORCH_CHECK(kh >= 1 && kw >= 1, "kernel_size must be positive, got (", kh, ", ", kw, ")");
    TORCH_CHECK(groups >= 1, "groups must be positive, got ", groups);
}

inline void check_conv_tensor(
    const at::Tensor& t,
    const at::Tensor& ref,
    int64_t expected_channels,
    const char* name
) {
    TORCH_CHECK(
        t.is_cuda() && t.dim() == 4 && t.size(1) == expected_channels,
        "expected 4D CUDA ", name, " tensor with ", expected_channels, " channels"
    );
    TORCH_CHECK(t.device() == ref.device(), name, " and parameters must reside on the same CUDA device");
    TORCH_CHECK(
        t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kBFloat16,
        name, " must be float32 or bfloat16"
    );
}

inline bool detect_channels_last_4d(const at::Tensor& x) {
    if (x.dim() != 4) {
        return false;
    }
    // For degenerate H == 1 && W == 1, PyTorch reports both Contiguous and ChannelsLast
    // as contiguous; only choose ChannelsLast when spatial dims > 1 or stride(1) == 1
    // strictly matches NHWC layout.
    if (x.size(2) == 1 && x.size(3) == 1) {
        return x.is_contiguous(at::MemoryFormat::ChannelsLast) && !x.is_contiguous();
    }
    return x.is_contiguous(at::MemoryFormat::ChannelsLast);
}

// Verify exact physical NHWC strides for 4D weight tensor [no, ci_g, kh, kw]:
//   flat offset of (o, i, r_kh, r_kw) with t = r_kh * kw + r_kw is (o * T + t) * ci_g + i.
inline bool has_exact_nhwc_weight_strides(
    const at::Tensor& w, int no, int ci_g, int kh, int kw
) {
    const int T = kh * kw;
    if (w.dim() != 4 || w.size(0) != no || w.size(1) != ci_g ||
        w.size(2) != kh || w.size(3) != kw) {
        return false;
    }
    if (T == 1) {
        return w.stride(0) == ci_g && w.stride(1) == 1;
    }
    return w.stride(0) == static_cast<int64_t>(T) * ci_g &&
           w.stride(1) == 1 &&
           (kh == 1 || w.stride(2) == static_cast<int64_t>(kw) * ci_g) &&
           (kw == 1 || w.stride(3) == ci_g);
}

inline at::Tensor alloc_conv_weight(
    int no,
    int ci_g,
    int kh,
    int kw,
    const at::TensorOptions& opts,
    bool channels_last
) {
    const auto mem_fmt =
        channels_last ? at::MemoryFormat::ChannelsLast : at::MemoryFormat::Contiguous;
    return at::empty({no, ci_g, kh, kw}, opts, mem_fmt);
}

inline at::Tensor prepare_conv_operand(
    const at::Tensor& t, PrecisionMode prec, cudaStream_t stream
) {
    const c10::ScalarType target_dtype =
        (prec == PrecisionMode::BF16) ? torch::kBFloat16 : torch::kFloat32;
    if (t.scalar_type() == target_dtype) {
        return t;
    }
    if (target_dtype == torch::kBFloat16 && t.scalar_type() == torch::kFloat32) {
        return fast_cast_f32_to_bf16(t, stream);
    }
    if (target_dtype == torch::kFloat32 && t.scalar_type() == torch::kBFloat16) {
        return fast_cast_bf16_to_f32(t, stream);
    }
    return t.to(target_dtype, /*non_blocking=*/false, /*copy=*/false, at::MemoryFormat::Preserve);
}

inline at::Tensor restore_dtype_preserve_layout(
    const at::Tensor& t, c10::ScalarType target_dtype, cudaStream_t stream
) {
    if (t.scalar_type() == target_dtype) {
        return t;
    }
    if (target_dtype == torch::kBFloat16 && t.scalar_type() == torch::kFloat32) {
        return fast_cast_f32_to_bf16(t, stream);
    }
    if (target_dtype == torch::kFloat32 && t.scalar_type() == torch::kBFloat16) {
        return fast_cast_bf16_to_f32(t, stream);
    }
    return t.to(target_dtype, /*non_blocking=*/false, /*copy=*/false, at::MemoryFormat::Preserve);
}

// -----------------------------------------------------------------------------
// Internal Channel-Taps Weight Synthesis & Backward Helpers
// -----------------------------------------------------------------------------

inline at::Tensor synth_channel_taps_weight(
    const at::Tensor& p_taps,
    int no,
    int ni,
    int kh,
    int kw,
    bool channels_last,
    int resolved_mode,
    PrecisionMode prec,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const auto f32_opts = p_taps.options().dtype(torch::kFloat32);
    const auto w_opts = p_taps.options().dtype(is_bf16 ? torch::kBFloat16 : torch::kFloat32);

    at::Tensor w_out = alloc_conv_weight(no, ni, kh, kw, w_opts, channels_last);
    const bool direct_nhwc = (T > 1) && has_exact_nhwc_weight_strides(w_out, no, ni, kh, kw);
    const bool direct_1x1 = (T == 1) && (w_out.stride(0) == ni) && (w_out.stride(1) == 1);

    if (resolved_mode == kModeSpatialDirect) {
        if (direct_nhwc) {
            launch_conv2d_spatial_direct_forward(
                p_taps, w_out, T, no, ni,
                /*out_tap_stride=*/static_cast<int64_t>(ni),
                /*out_row_stride=*/static_cast<int64_t>(T) * ni,
                prec, stream
            );
        } else if (direct_1x1) {
            launch_conv2d_spatial_direct_forward(
                p_taps, w_out, 1, no, ni,
                /*out_tap_stride=*/static_cast<int64_t>(no) * ni,
                /*out_row_stride=*/static_cast<int64_t>(ni),
                prec, stream
            );
        } else {
            at::Tensor w_taps = at::empty({T, no, ni}, w_opts);
            launch_conv2d_spatial_direct_forward(
                p_taps, w_taps, T, no, ni,
                /*out_tap_stride=*/static_cast<int64_t>(no) * ni,
                /*out_row_stride=*/static_cast<int64_t>(ni),
                prec, stream
            );
            launch_taps_to_nchw(w_taps, w_out, T, no, ni, stream);
        }
        return w_out;
    }

    // SPECTRAL_WEIGHT: batched spectral GEMM -> batched 2D half-bin transform
    at::Tensor w_hat = at::empty({T, no, ni}, f32_opts);
    launch_conv2d_spectral_fast_forward(p_taps, w_hat, T, no, ni, prec, stream);

    if (direct_nhwc) {
        batched_spectral_weight_to_spatial(
            w_hat, w_out, T, no, ni,
            /*out_tap_stride=*/static_cast<int64_t>(ni),
            /*out_row_stride=*/static_cast<int64_t>(T) * ni,
            stream
        );
    } else if (direct_1x1) {
        batched_spectral_weight_to_spatial(
            w_hat, w_out, 1, no, ni,
            /*out_tap_stride=*/static_cast<int64_t>(no) * ni,
            /*out_row_stride=*/static_cast<int64_t>(ni),
            stream
        );
    } else {
        at::Tensor w_taps = at::empty({T, no, ni}, w_opts);
        batched_spectral_weight_to_spatial(
            w_hat, w_taps, T, no, ni,
            /*out_tap_stride=*/static_cast<int64_t>(no) * ni,
            /*out_row_stride=*/static_cast<int64_t>(ni),
            stream
        );
        w_hat.reset();
        launch_taps_to_nchw(w_taps, w_out, T, no, ni, stream);
    }
    return w_out;
}

inline at::Tensor channel_taps_dw_to_dw_hat(
    const at::Tensor& dw,
    int no,
    int ni,
    int kh,
    int kw,
    PrecisionMode prec,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const auto dw_hat_opts = dw.options().dtype(is_bf16 ? torch::kBFloat16 : torch::kFloat32);
    at::Tensor dw_hat = at::empty({T, no, ni}, dw_hat_opts);

    if (T > 1 && has_exact_nhwc_weight_strides(dw, no, ni, kh, kw)) {
        batched_spatial_weight_to_spectral(
            dw, dw_hat, T, no, ni,
            /*in_tap_stride=*/static_cast<int64_t>(ni),
            /*in_row_stride=*/static_cast<int64_t>(T) * ni,
            stream
        );
        return dw_hat;
    }
    if (T == 1 && dw.stride(0) == ni && dw.stride(1) == 1) {
        batched_spatial_weight_to_spectral(
            dw, dw_hat, 1, no, ni,
            /*in_tap_stride=*/static_cast<int64_t>(no) * ni,
            /*in_row_stride=*/static_cast<int64_t>(ni),
            stream
        );
        return dw_hat;
    }
    at::Tensor dw_nchw = dw.is_contiguous() ? dw : dw.contiguous();
    at::Tensor dw_taps = at::empty({T, no, ni}, dw_nchw.options());
    launch_nchw_to_taps(dw_nchw, dw_taps, T, no, ni, stream);
    dw_nchw.reset();
    batched_spatial_weight_to_spectral(
        dw_taps, dw_hat, T, no, ni,
        /*in_tap_stride=*/static_cast<int64_t>(no) * ni,
        /*in_row_stride=*/static_cast<int64_t>(ni),
        stream
    );
    return dw_hat;
}

inline at::Tensor channel_taps_w_hat_to_w(
    const at::Tensor& w_hat,
    int no,
    int ni,
    int kh,
    int kw,
    bool channels_last,
    PrecisionMode prec,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const auto w_opts = w_hat.options().dtype(is_bf16 ? torch::kBFloat16 : torch::kFloat32);
    at::Tensor w_out = alloc_conv_weight(no, ni, kh, kw, w_opts, channels_last);

    const bool direct_nhwc = (T > 1) && has_exact_nhwc_weight_strides(w_out, no, ni, kh, kw);
    const bool direct_1x1 = (T == 1) && (w_out.stride(0) == ni) && (w_out.stride(1) == 1);

    if (direct_nhwc) {
        batched_spectral_weight_to_spatial(
            w_hat, w_out, T, no, ni,
            /*out_tap_stride=*/static_cast<int64_t>(ni),
            /*out_row_stride=*/static_cast<int64_t>(T) * ni,
            stream
        );
    } else if (direct_1x1) {
        batched_spectral_weight_to_spatial(
            w_hat, w_out, 1, no, ni,
            /*out_tap_stride=*/static_cast<int64_t>(no) * ni,
            /*out_row_stride=*/static_cast<int64_t>(ni),
            stream
        );
    } else {
        at::Tensor w_taps = at::empty({T, no, ni}, w_opts);
        batched_spectral_weight_to_spatial(
            w_hat, w_taps, T, no, ni,
            /*out_tap_stride=*/static_cast<int64_t>(no) * ni,
            /*out_row_stride=*/static_cast<int64_t>(ni),
            stream
        );
        launch_taps_to_nchw(w_taps, w_out, T, no, ni, stream);
    }
    return w_out;
}

inline at::Tensor channel_taps_grad_p_from_dw(
    const at::Tensor& p_taps,
    const at::Tensor& dw,
    int no,
    int ni,
    int kh,
    int kw,
    int resolved_mode,
    PrecisionMode prec,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const int64_t a_tap = p_taps.size(1);
    at::Tensor grad_p = at::empty({T, a_tap, 5}, p_taps.options().dtype(torch::kFloat32));
    if (a_tap == 0) {
        return grad_p;
    }

    if (resolved_mode == kModeSpatialDirect) {
        if (T > 1 && has_exact_nhwc_weight_strides(dw, no, ni, kh, kw)) {
            launch_conv2d_spatial_direct_backward(
                p_taps, dw, grad_p, T, no, ni,
                /*in_tap_stride=*/static_cast<int64_t>(ni),
                /*in_row_stride=*/static_cast<int64_t>(T) * ni,
                prec, stream
            );
        } else if (T == 1 && dw.stride(0) == ni && dw.stride(1) == 1) {
            launch_conv2d_spatial_direct_backward(
                p_taps, dw, grad_p, 1, no, ni,
                /*in_tap_stride=*/static_cast<int64_t>(no) * ni,
                /*in_row_stride=*/static_cast<int64_t>(ni),
                prec, stream
            );
        } else {
            at::Tensor dw_nchw = dw.is_contiguous() ? dw : dw.contiguous();
            at::Tensor dw_taps = at::empty({T, no, ni}, dw_nchw.options());
            launch_nchw_to_taps(dw_nchw, dw_taps, T, no, ni, stream);
            dw_nchw.reset();
            launch_conv2d_spatial_direct_backward(
                p_taps, dw_taps, grad_p, T, no, ni,
                /*in_tap_stride=*/static_cast<int64_t>(no) * ni,
                /*in_row_stride=*/static_cast<int64_t>(ni),
                prec, stream
            );
        }
        return grad_p;
    }

    at::Tensor dw_hat = channel_taps_dw_to_dw_hat(dw, no, ni, kh, kw, prec, stream);
    launch_conv2d_spectral_fast_backward(p_taps, dw_hat, grad_p, T, no, ni, prec, stream);
    return grad_p;
}

// -----------------------------------------------------------------------------
// Internal Patch Weight Synthesis & Backward Helpers
// -----------------------------------------------------------------------------

inline at::Tensor patch_w_2d_to_4d(
    const at::Tensor& w_2d,
    int no,
    int ci_g,
    int kh,
    int kw,
    bool channels_last,
    cudaStream_t stream
) {
    const int T = kh * kw;
    if (!channels_last || T == 1) {
        at::Tensor w_4d = w_2d.view({no, ci_g, kh, kw});
        if (channels_last && T == 1) {
            return w_4d.contiguous(at::MemoryFormat::ChannelsLast);
        }
        return w_4d;
    }
    at::Tensor w_nhwc = alloc_conv_weight(no, ci_g, kh, kw, w_2d.options(), /*channels_last=*/true);
    if (has_exact_nhwc_weight_strides(w_nhwc, no, ci_g, kh, kw)) {
        launch_patch_nchw_to_nhwc(w_2d, w_nhwc, no, ci_g, T, stream);
        return w_nhwc;
    }
    return w_2d.view({no, ci_g, kh, kw}).contiguous(at::MemoryFormat::ChannelsLast);
}

inline at::Tensor patch_dw_4d_to_2d(
    const at::Tensor& dw,
    int no,
    int ci_g,
    int kh,
    int kw,
    c10::ScalarType target_dtype,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const int ni = ci_g * T;
    if (T > 1 && has_exact_nhwc_weight_strides(dw, no, ci_g, kh, kw)) {
        at::Tensor dw_2d = at::empty({no, ni}, dw.options().dtype(target_dtype));
        launch_patch_nhwc_to_nchw(dw, dw_2d, no, ci_g, T, stream);
        return dw_2d;
    }
    at::Tensor dw_c = dw.is_contiguous() ? dw : dw.contiguous();
    if (dw_c.scalar_type() != target_dtype) {
        dw_c = restore_dtype_preserve_layout(dw_c, target_dtype, stream);
    }
    return dw_c.view({no, ni});
}

inline at::Tensor synth_patch_weight(
    const at::Tensor& p,
    int no,
    int ci_g,
    int kh,
    int kw,
    bool channels_last,
    int resolved_mode,
    PrecisionMode prec,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const int ni = ci_g * T;
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const auto f32_opts = p.options().dtype(torch::kFloat32);
    const auto w_opts = p.options().dtype(is_bf16 ? torch::kBFloat16 : torch::kFloat32);

    at::Tensor w_2d = at::empty({no, ni}, w_opts);
    if (resolved_mode == kModeSpatialDirect) {
        launch_spatial_direct_forward(p, w_2d, no, ni, prec, stream);
    } else {
        at::Tensor w_hat = at::empty({no, ni}, f32_opts);
        launch_spectral_fast_forward(p, w_hat, no, ni, prec, stream);
        spectral_weight_to_spatial(w_hat, w_2d, stream);
    }
    return patch_w_2d_to_4d(w_2d, no, ci_g, kh, kw, channels_last, stream);
}

inline at::Tensor patch_dw_to_dw_hat(
    const at::Tensor& dw,
    int no,
    int ci_g,
    int kh,
    int kw,
    PrecisionMode prec,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const int ni = ci_g * T;
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const c10::ScalarType dw_2d_dtype =
        (is_bf16 && dw.scalar_type() == torch::kBFloat16) ? torch::kBFloat16 : torch::kFloat32;
    at::Tensor dw_2d = patch_dw_4d_to_2d(dw, no, ci_g, kh, kw, dw_2d_dtype, stream);
    at::Tensor dw_hat = at::empty(
        {no, ni}, dw.options().dtype(is_bf16 ? torch::kBFloat16 : torch::kFloat32)
    );
    // batched_spatial_weight_to_spectral with T=1 natively supports both FP32 & BF16 dw_2d!
    batched_spatial_weight_to_spectral(
        dw_2d, dw_hat, /*T=*/1, no, ni,
        /*in_tap_stride=*/static_cast<int64_t>(no) * ni,
        /*in_row_stride=*/static_cast<int64_t>(ni),
        stream
    );
    return dw_hat;
}

inline at::Tensor patch_grad_p_from_dw(
    const at::Tensor& p,
    const at::Tensor& dw,
    int no,
    int ci_g,
    int kh,
    int kw,
    int resolved_mode,
    PrecisionMode prec,
    cudaStream_t stream
) {
    const int T = kh * kw;
    const int ni = ci_g * T;
    const int64_t atoms = p.size(0);
    at::Tensor grad_p = at::empty({atoms, 5}, p.options().dtype(torch::kFloat32));
    if (atoms == 0) {
        return grad_p;
    }

    if (resolved_mode == kModeSpatialDirect) {
        const c10::ScalarType dw_2d_dtype =
            (prec == PrecisionMode::BF16 && dw.scalar_type() == torch::kBFloat16)
                ? torch::kBFloat16
                : torch::kFloat32;
        at::Tensor dw_2d = patch_dw_4d_to_2d(dw, no, ci_g, kh, kw, dw_2d_dtype, stream);
        launch_spatial_direct_backward(p, dw_2d, grad_p, no, ni, prec, stream);
        return grad_p;
    }

    at::Tensor dw_hat = patch_dw_to_dw_hat(dw, no, ci_g, kh, kw, prec, stream);
    launch_spectral_fast_backward(p, dw_hat, grad_p, no, ni, prec, stream);
    return grad_p;
}

// -----------------------------------------------------------------------------
// PyBind11 Public Entry Points
// -----------------------------------------------------------------------------

std::tuple<int, int> arch_info() {
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    return std::make_tuple(prop.major * 10 + prop.minor, static_cast<int>(CUDART_VERSION));
}

at::Tensor channel_taps_make_w(
    const at::Tensor& p_taps,
    int no,
    int ni,
    int kh,
    int kw,
    bool channels_last,
    int mode_enum,
    int prec_mode
) {
    check_kernel_shape(kh, kw, 1);
    check_split_fourier_dims(no, ni);
    const int T = kh * kw;
    TORCH_CHECK(
        p_taps.is_cuda() && p_taps.dim() == 3 && p_taps.size(0) == T && p_taps.size(2) == 5 &&
            p_taps.scalar_type() == torch::kFloat32,
        "channel_taps_make_w requires CUDA float32 p_taps[T, A_tap, 5]"
    );
    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, T, p_taps.size(1), /*is_patch=*/false, prec);

    c10::cuda::CUDAGuard device_guard(p_taps.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    at::Tensor p_c = p_taps.is_contiguous() ? p_taps : p_taps.contiguous();
    at::Tensor w = synth_channel_taps_weight(
        p_c, no, ni, kh, kw, channels_last, resolved_mode, prec, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w;
}

at::Tensor channel_taps_bwd_w(
    const at::Tensor& p_taps,
    const at::Tensor& dw,
    int no,
    int ni,
    int kh,
    int kw,
    int mode_enum,
    int prec_mode
) {
    check_kernel_shape(kh, kw, 1);
    check_split_fourier_dims(no, ni);
    const int T = kh * kw;
    TORCH_CHECK(
        p_taps.is_cuda() && p_taps.dim() == 3 && p_taps.size(0) == T && p_taps.size(2) == 5 &&
            p_taps.scalar_type() == torch::kFloat32,
        "channel_taps_bwd_w requires CUDA float32 p_taps[T, A_tap, 5]"
    );
    TORCH_CHECK(
        dw.is_cuda() && dw.device() == p_taps.device() && dw.dim() == 4 &&
            dw.size(0) == no && dw.size(1) == ni && dw.size(2) == kh && dw.size(3) == kw &&
            (dw.scalar_type() == torch::kFloat32 || dw.scalar_type() == torch::kBFloat16),
        "channel_taps_bwd_w requires CUDA float32/bfloat16 dw[no, ni, kh, kw]"
    );
    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, T, p_taps.size(1), /*is_patch=*/false, prec);

    c10::cuda::CUDAGuard device_guard(p_taps.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    at::Tensor p_c = p_taps.is_contiguous() ? p_taps : p_taps.contiguous();
    at::Tensor grad_p = channel_taps_grad_p_from_dw(
        p_c, dw, no, ni, kh, kw, resolved_mode, prec, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

at::Tensor patch_make_w(
    const at::Tensor& p,
    int no,
    int ci_g,
    int kh,
    int kw,
    bool channels_last,
    int mode_enum,
    int prec_mode
) {
    check_kernel_shape(kh, kw, 1);
    TORCH_CHECK(ci_g >= 1, "ci_g must be positive, got ", ci_g);
    const int ni = ci_g * kh * kw;
    check_split_fourier_dims(no, ni);
    TORCH_CHECK(
        p.is_cuda() && p.dim() == 2 && p.size(1) == 5 && p.scalar_type() == torch::kFloat32,
        "patch_make_w requires CUDA float32 p[A, 5]"
    );
    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, kh * kw, p.size(0), /*is_patch=*/true, prec);

    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    at::Tensor p_c = p.is_contiguous() ? p : p.contiguous();
    at::Tensor w = synth_patch_weight(
        p_c, no, ci_g, kh, kw, channels_last, resolved_mode, prec, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return w;
}

at::Tensor patch_bwd_w(
    const at::Tensor& p,
    const at::Tensor& dw,
    int no,
    int ci_g,
    int kh,
    int kw,
    int mode_enum,
    int prec_mode
) {
    check_kernel_shape(kh, kw, 1);
    TORCH_CHECK(ci_g >= 1, "ci_g must be positive, got ", ci_g);
    const int ni = ci_g * kh * kw;
    check_split_fourier_dims(no, ni);
    TORCH_CHECK(
        p.is_cuda() && p.dim() == 2 && p.size(1) == 5 && p.scalar_type() == torch::kFloat32,
        "patch_bwd_w requires CUDA float32 p[A, 5]"
    );
    TORCH_CHECK(
        dw.is_cuda() && dw.device() == p.device() && dw.dim() == 4 &&
            dw.size(0) == no && dw.size(1) == ci_g && dw.size(2) == kh && dw.size(3) == kw &&
            (dw.scalar_type() == torch::kFloat32 || dw.scalar_type() == torch::kBFloat16),
        "patch_bwd_w requires CUDA float32/bfloat16 dw[no, ci_g, kh, kw]"
    );
    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, kh * kw, p.size(0), /*is_patch=*/true, prec);

    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    at::Tensor p_c = p.is_contiguous() ? p : p.contiguous();
    at::Tensor grad_p = patch_grad_p_from_dw(
        p_c, dw, no, ci_g, kh, kw, resolved_mode, prec, stream
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

std::tuple<at::Tensor, std::optional<at::Tensor>> channel_taps_conv2d_fwd(
    const at::Tensor& x,
    const at::Tensor& p_taps,
    int no,
    int ni,
    int kh,
    int kw,
    std::array<int64_t, 2> stride,
    std::array<int64_t, 2> padding,
    std::array<int64_t, 2> dilation,
    int64_t groups,
    int mode_enum,
    int prec_mode,
    bool retain_weight
) {
    check_kernel_shape(kh, kw, groups);
    check_split_fourier_dims(no, ni);
    const int T = kh * kw;
    TORCH_CHECK(
        p_taps.is_cuda() && p_taps.dim() == 3 && p_taps.size(0) == T && p_taps.size(2) == 5 &&
            p_taps.scalar_type() == torch::kFloat32,
        "channel_taps_conv2d_fwd requires CUDA float32 p_taps[T, A_tap, 5]"
    );
    check_conv_tensor(x, p_taps, static_cast<int64_t>(ni) * groups, "x");
    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, T, p_taps.size(1), /*is_patch=*/false, prec);

    c10::cuda::CUDAGuard device_guard(p_taps.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    const bool is_nhwc = detect_channels_last_4d(x);
    at::Tensor p_c = p_taps.is_contiguous() ? p_taps : p_taps.contiguous();
    at::Tensor w_conv = synth_channel_taps_weight(
        p_c, no, ni, kh, kw, is_nhwc, resolved_mode, prec, stream
    );
    at::Tensor x_conv = prepare_conv_operand(x, prec, stream);

    const std::array<int64_t, 2> zero_out_pad{0, 0};
    at::Tensor y_conv = at::convolution(
        x_conv,
        w_conv,
        /*bias=*/std::nullopt,
        at::IntArrayRef(stride),
        at::IntArrayRef(padding),
        at::IntArrayRef(dilation),
        /*transposed=*/false,
        at::IntArrayRef(zero_out_pad),
        groups
    );
    at::Tensor y = restore_dtype_preserve_layout(y_conv, x.scalar_type(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (retain_weight) {
        return std::make_tuple(std::move(y), std::optional<at::Tensor>(std::move(w_conv)));
    }
    return std::make_tuple(std::move(y), std::nullopt);
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> channel_taps_conv2d_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p_taps,
    int no,
    int ni,
    int kh,
    int kw,
    std::array<int64_t, 2> stride,
    std::array<int64_t, 2> padding,
    std::array<int64_t, 2> dilation,
    int64_t groups,
    bool compute_dx,
    bool compute_dp,
    int mode_enum,
    int prec_mode,
    std::optional<at::Tensor> optional_w
) {
    check_kernel_shape(kh, kw, groups);
    check_split_fourier_dims(no, ni);
    const int T = kh * kw;
    TORCH_CHECK(
        p_taps.is_cuda() && p_taps.dim() == 3 && p_taps.size(0) == T && p_taps.size(2) == 5 &&
            p_taps.scalar_type() == torch::kFloat32,
        "channel_taps_conv2d_bwd requires CUDA float32 p_taps[T, A_tap, 5]"
    );
    check_conv_tensor(x, p_taps, static_cast<int64_t>(ni) * groups, "x");
    check_conv_tensor(dy, p_taps, no, "dy");

    if (!compute_dx && !compute_dp) {
        return std::make_tuple(std::nullopt, std::nullopt);
    }

    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, T, p_taps.size(1), /*is_patch=*/false, prec);
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const c10::ScalarType conv_dtype = is_bf16 ? torch::kBFloat16 : torch::kFloat32;

    c10::cuda::CUDAGuard device_guard(p_taps.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    const bool is_nhwc = detect_channels_last_4d(x);
    const std::array<int64_t, 2> zero_out_pad{0, 0};
    at::Tensor p_c = p_taps.is_contiguous() ? p_taps : p_taps.contiguous();
    at::Tensor x_conv = prepare_conv_operand(x, prec, stream);
    at::Tensor dy_conv = prepare_conv_operand(dy, prec, stream);

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;

    // Case 1: Retained weight provided -> single cuDNN backward call for both dX & dW!
    if (optional_w.has_value()) {
        at::Tensor w_conv = *optional_w;
        TORCH_CHECK(
            w_conv.is_cuda() && w_conv.device() == p_taps.device() && w_conv.dim() == 4 &&
                w_conv.size(0) == no && w_conv.size(1) == ni &&
                w_conv.size(2) == kh && w_conv.size(3) == kw,
            "optional_w shape/device mismatch in channel_taps_conv2d_bwd"
        );
        if (w_conv.scalar_type() != conv_dtype) {
            w_conv = restore_dtype_preserve_layout(w_conv, conv_dtype, stream);
        }
        auto grads = at::convolution_backward(
            dy_conv, x_conv, w_conv,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{compute_dx, compute_dp, false}
        );
        if (compute_dx) {
            dx_opt = restore_dtype_preserve_layout(std::get<0>(grads), x.scalar_type(), stream);
        }
        if (compute_dp) {
            at::Tensor dw = std::get<1>(grads);
            dp_opt = channel_taps_grad_p_from_dw(
                p_c, dw, no, ni, kh, kw, resolved_mode, prec, stream
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
    }

    // Case 2: Zero-retained-W, SPECTRAL_WEIGHT, BOTH dX and dP -> Shared-Basis Backward!
    //   1) Compute dW with metadata-only w_desc ({false, true, false} never reads weight data)
    //   2) Transform dW -> dW_hat
    //   3) Build (A_o, F_i) ONCE for BOTH W_hat and grad_p across all T taps
    //   4) Transform W_hat -> W and compute dX ({true, false, false})
    if (resolved_mode == kModeSpectralWeight && compute_dx && compute_dp) {
        at::Tensor w_desc = alloc_conv_weight(
            no, ni, kh, kw, p_c.options().dtype(conv_dtype), is_nhwc
        );
        auto dw_grads = at::convolution_backward(
            dy_conv, x_conv, w_desc,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{false, true, false}
        );
        w_desc.reset();
        at::Tensor dw = std::get<1>(dw_grads);
        at::Tensor dw_hat = channel_taps_dw_to_dw_hat(dw, no, ni, kh, kw, prec, stream);
        dw.reset();

        at::Tensor w_hat = at::empty({T, no, ni}, p_c.options().dtype(torch::kFloat32));
        at::Tensor grad_p =
            at::empty({T, p_c.size(1), 5}, p_c.options().dtype(torch::kFloat32));
        launch_conv2d_spectral_fast_bwd_shared(
            p_c, dw_hat, w_hat, grad_p, T, no, ni, prec, stream
        );
        dw_hat.reset();

        at::Tensor w_conv = channel_taps_w_hat_to_w(
            w_hat, no, ni, kh, kw, is_nhwc, prec, stream
        );
        w_hat.reset();

        auto dx_grads = at::convolution_backward(
            dy_conv, x_conv, w_conv,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{true, false, false}
        );
        w_conv.reset();
        dx_opt = restore_dtype_preserve_layout(std::get<0>(dx_grads), x.scalar_type(), stream);
        dp_opt = std::move(grad_p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
    }

    // Case 3: Only dP needed -> skip weight synthesis completely!
    if (!compute_dx && compute_dp) {
        at::Tensor w_desc = alloc_conv_weight(
            no, ni, kh, kw, p_c.options().dtype(conv_dtype), is_nhwc
        );
        auto dw_grads = at::convolution_backward(
            dy_conv, x_conv, w_desc,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{false, true, false}
        );
        w_desc.reset();
        at::Tensor dw = std::get<1>(dw_grads);
        dp_opt = channel_taps_grad_p_from_dw(
            p_c, dw, no, ni, kh, kw, resolved_mode, prec, stream
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::nullopt, std::move(dp_opt));
    }

    // Case 4: SPATIAL_DIRECT (dX or dX+dP) or SPECTRAL_WEIGHT (dX only)
    at::Tensor w_conv = synth_channel_taps_weight(
        p_c, no, ni, kh, kw, is_nhwc, resolved_mode, prec, stream
    );
    auto grads = at::convolution_backward(
        dy_conv, x_conv, w_conv,
        /*bias_sizes=*/at::OptionalIntArrayRef{},
        at::IntArrayRef(stride),
        at::IntArrayRef(padding),
        at::IntArrayRef(dilation),
        /*transposed=*/false,
        at::IntArrayRef(zero_out_pad),
        groups,
        std::array<bool, 3>{compute_dx, compute_dp, false}
    );
    w_conv.reset();
    if (compute_dx) {
        dx_opt = restore_dtype_preserve_layout(std::get<0>(grads), x.scalar_type(), stream);
    }
    if (compute_dp) {
        at::Tensor dw = std::get<1>(grads);
        dp_opt = channel_taps_grad_p_from_dw(
            p_c, dw, no, ni, kh, kw, resolved_mode, prec, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
}

std::tuple<at::Tensor, std::optional<at::Tensor>> patch_conv2d_fwd(
    const at::Tensor& x,
    const at::Tensor& p,
    int no,
    int ci_g,
    int kh,
    int kw,
    std::array<int64_t, 2> stride,
    std::array<int64_t, 2> padding,
    std::array<int64_t, 2> dilation,
    int64_t groups,
    int mode_enum,
    int prec_mode,
    bool retain_weight
) {
    check_kernel_shape(kh, kw, groups);
    TORCH_CHECK(ci_g >= 1, "ci_g must be positive, got ", ci_g);
    const int ni = ci_g * kh * kw;
    check_split_fourier_dims(no, ni);
    TORCH_CHECK(
        p.is_cuda() && p.dim() == 2 && p.size(1) == 5 && p.scalar_type() == torch::kFloat32,
        "patch_conv2d_fwd requires CUDA float32 p[A, 5]"
    );
    check_conv_tensor(x, p, static_cast<int64_t>(ci_g) * groups, "x");
    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, kh * kw, p.size(0), /*is_patch=*/true, prec);

    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    const bool is_nhwc = detect_channels_last_4d(x);
    at::Tensor p_c = p.is_contiguous() ? p : p.contiguous();
    at::Tensor w_conv = synth_patch_weight(
        p_c, no, ci_g, kh, kw, is_nhwc, resolved_mode, prec, stream
    );
    at::Tensor x_conv = prepare_conv_operand(x, prec, stream);

    const std::array<int64_t, 2> zero_out_pad{0, 0};
    at::Tensor y_conv = at::convolution(
        x_conv,
        w_conv,
        /*bias=*/std::nullopt,
        at::IntArrayRef(stride),
        at::IntArrayRef(padding),
        at::IntArrayRef(dilation),
        /*transposed=*/false,
        at::IntArrayRef(zero_out_pad),
        groups
    );
    at::Tensor y = restore_dtype_preserve_layout(y_conv, x.scalar_type(), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (retain_weight) {
        return std::make_tuple(std::move(y), std::optional<at::Tensor>(std::move(w_conv)));
    }
    return std::make_tuple(std::move(y), std::nullopt);
}

std::tuple<std::optional<at::Tensor>, std::optional<at::Tensor>> patch_conv2d_bwd(
    const at::Tensor& x,
    const at::Tensor& dy,
    const at::Tensor& p,
    int no,
    int ci_g,
    int kh,
    int kw,
    std::array<int64_t, 2> stride,
    std::array<int64_t, 2> padding,
    std::array<int64_t, 2> dilation,
    int64_t groups,
    bool compute_dx,
    bool compute_dp,
    int mode_enum,
    int prec_mode,
    std::optional<at::Tensor> optional_w
) {
    check_kernel_shape(kh, kw, groups);
    TORCH_CHECK(ci_g >= 1, "ci_g must be positive, got ", ci_g);
    const int ni = ci_g * kh * kw;
    check_split_fourier_dims(no, ni);
    TORCH_CHECK(
        p.is_cuda() && p.dim() == 2 && p.size(1) == 5 && p.scalar_type() == torch::kFloat32,
        "patch_conv2d_bwd requires CUDA float32 p[A, 5]"
    );
    check_conv_tensor(x, p, static_cast<int64_t>(ci_g) * groups, "x");
    check_conv_tensor(dy, p, no, "dy");

    if (!compute_dx && !compute_dp) {
        return std::make_tuple(std::nullopt, std::nullopt);
    }

    const PrecisionMode prec = parse_precision(prec_mode);
    const int resolved_mode =
        resolve_conv2d_mode(mode_enum, no, ni, kh * kw, p.size(0), /*is_patch=*/true, prec);
    const bool is_bf16 = (prec == PrecisionMode::BF16);
    const c10::ScalarType conv_dtype = is_bf16 ? torch::kBFloat16 : torch::kFloat32;

    c10::cuda::CUDAGuard device_guard(p.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    ScopedConvPrecisionGuard prec_guard(prec);

    const bool is_nhwc = detect_channels_last_4d(x);
    const std::array<int64_t, 2> zero_out_pad{0, 0};
    at::Tensor p_c = p.is_contiguous() ? p : p.contiguous();
    at::Tensor x_conv = prepare_conv_operand(x, prec, stream);
    at::Tensor dy_conv = prepare_conv_operand(dy, prec, stream);

    std::optional<at::Tensor> dx_opt = std::nullopt;
    std::optional<at::Tensor> dp_opt = std::nullopt;

    // Case 1: Retained weight provided
    if (optional_w.has_value()) {
        at::Tensor w_conv = *optional_w;
        TORCH_CHECK(
            w_conv.is_cuda() && w_conv.device() == p.device() && w_conv.dim() == 4 &&
                w_conv.size(0) == no && w_conv.size(1) == ci_g &&
                w_conv.size(2) == kh && w_conv.size(3) == kw,
            "optional_w shape/device mismatch in patch_conv2d_bwd"
        );
        if (w_conv.scalar_type() != conv_dtype) {
            w_conv = restore_dtype_preserve_layout(w_conv, conv_dtype, stream);
        }
        auto grads = at::convolution_backward(
            dy_conv, x_conv, w_conv,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{compute_dx, compute_dp, false}
        );
        if (compute_dx) {
            dx_opt = restore_dtype_preserve_layout(std::get<0>(grads), x.scalar_type(), stream);
        }
        if (compute_dp) {
            at::Tensor dw = std::get<1>(grads);
            dp_opt = patch_grad_p_from_dw(p_c, dw, no, ci_g, kh, kw, resolved_mode, prec, stream);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
    }

    // Case 2: Zero-retained-W, SPECTRAL_WEIGHT, BOTH dX and dP -> Shared-Basis Backward!
    if (resolved_mode == kModeSpectralWeight && compute_dx && compute_dp) {
        at::Tensor w_desc = alloc_conv_weight(
            no, ci_g, kh, kw, p_c.options().dtype(conv_dtype), is_nhwc
        );
        auto dw_grads = at::convolution_backward(
            dy_conv, x_conv, w_desc,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{false, true, false}
        );
        w_desc.reset();
        at::Tensor dw = std::get<1>(dw_grads);
        at::Tensor dw_hat = patch_dw_to_dw_hat(dw, no, ci_g, kh, kw, prec, stream);
        dw.reset();

        at::Tensor w_hat = at::empty({no, ni}, p_c.options().dtype(torch::kFloat32));
        at::Tensor grad_p = at::empty({p_c.size(0), 5}, p_c.options().dtype(torch::kFloat32));
        launch_spectral_fast_bwd_shared(p_c, dw_hat, w_hat, grad_p, no, ni, prec, stream);
        dw_hat.reset();

        at::Tensor w_2d = at::empty({no, ni}, p_c.options().dtype(conv_dtype));
        spectral_weight_to_spatial(w_hat, w_2d, stream);
        w_hat.reset();
        at::Tensor w_conv = patch_w_2d_to_4d(w_2d, no, ci_g, kh, kw, is_nhwc, stream);
        w_2d.reset();

        auto dx_grads = at::convolution_backward(
            dy_conv, x_conv, w_conv,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{true, false, false}
        );
        w_conv.reset();
        dx_opt = restore_dtype_preserve_layout(std::get<0>(dx_grads), x.scalar_type(), stream);
        dp_opt = std::move(grad_p);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
    }

    // Case 3: Only dP needed
    if (!compute_dx && compute_dp) {
        at::Tensor w_desc = alloc_conv_weight(
            no, ci_g, kh, kw, p_c.options().dtype(conv_dtype), is_nhwc
        );
        auto dw_grads = at::convolution_backward(
            dy_conv, x_conv, w_desc,
            /*bias_sizes=*/at::OptionalIntArrayRef{},
            at::IntArrayRef(stride),
            at::IntArrayRef(padding),
            at::IntArrayRef(dilation),
            /*transposed=*/false,
            at::IntArrayRef(zero_out_pad),
            groups,
            std::array<bool, 3>{false, true, false}
        );
        w_desc.reset();
        at::Tensor dw = std::get<1>(dw_grads);
        dp_opt = patch_grad_p_from_dw(p_c, dw, no, ci_g, kh, kw, resolved_mode, prec, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return std::make_tuple(std::nullopt, std::move(dp_opt));
    }

    // Case 4: SPATIAL_DIRECT (dX or dX+dP) or SPECTRAL_WEIGHT (dX only)
    at::Tensor w_conv = synth_patch_weight(
        p_c, no, ci_g, kh, kw, is_nhwc, resolved_mode, prec, stream
    );
    auto grads = at::convolution_backward(
        dy_conv, x_conv, w_conv,
        /*bias_sizes=*/at::OptionalIntArrayRef{},
        at::IntArrayRef(stride),
        at::IntArrayRef(padding),
        at::IntArrayRef(dilation),
        /*transposed=*/false,
        at::IntArrayRef(zero_out_pad),
        groups,
        std::array<bool, 3>{compute_dx, compute_dp, false}
    );
    w_conv.reset();
    if (compute_dx) {
        dx_opt = restore_dtype_preserve_layout(std::get<0>(grads), x.scalar_type(), stream);
    }
    if (compute_dp) {
        at::Tensor dw = std::get<1>(grads);
        dp_opt = patch_grad_p_from_dw(p_c, dw, no, ci_g, kh, kw, resolved_mode, prec, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(std::move(dx_opt), std::move(dp_opt));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("arch_info", &arch_info);

    m.def(
        "channel_taps_conv2d_fwd",
        &channel_taps_conv2d_fwd,
        py::arg("x"),
        py::arg("p_taps"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("stride"),
        py::arg("padding"),
        py::arg("dilation"),
        py::arg("groups"),
        py::arg("mode_enum"),
        py::arg("prec_mode"),
        py::arg("retain_weight") = false
    );
    m.def(
        "channel_taps_conv2d_bwd",
        &channel_taps_conv2d_bwd,
        py::arg("x"),
        py::arg("dy"),
        py::arg("p_taps"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("stride"),
        py::arg("padding"),
        py::arg("dilation"),
        py::arg("groups"),
        py::arg("compute_dx"),
        py::arg("compute_dp"),
        py::arg("mode_enum"),
        py::arg("prec_mode"),
        py::arg("optional_w") = std::nullopt
    );

    m.def(
        "patch_conv2d_fwd",
        &patch_conv2d_fwd,
        py::arg("x"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ci_g"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("stride"),
        py::arg("padding"),
        py::arg("dilation"),
        py::arg("groups"),
        py::arg("mode_enum"),
        py::arg("prec_mode"),
        py::arg("retain_weight") = false
    );
    m.def(
        "patch_conv2d_bwd",
        &patch_conv2d_bwd,
        py::arg("x"),
        py::arg("dy"),
        py::arg("p"),
        py::arg("no"),
        py::arg("ci_g"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("stride"),
        py::arg("padding"),
        py::arg("dilation"),
        py::arg("groups"),
        py::arg("compute_dx"),
        py::arg("compute_dp"),
        py::arg("mode_enum"),
        py::arg("prec_mode"),
        py::arg("optional_w") = std::nullopt
    );

    m.def(
        "channel_taps_make_w",
        &channel_taps_make_w,
        py::arg("p_taps"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("channels_last") = false,
        py::arg("mode_enum") = 0,
        py::arg("prec_mode") = 0
    );
    m.def(
        "channel_taps_bwd_w",
        &channel_taps_bwd_w,
        py::arg("p_taps"),
        py::arg("dw"),
        py::arg("no"),
        py::arg("ni"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("mode_enum") = 0,
        py::arg("prec_mode") = 0
    );

    m.def(
        "patch_make_w",
        &patch_make_w,
        py::arg("p"),
        py::arg("no"),
        py::arg("ci_g"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("channels_last") = false,
        py::arg("mode_enum") = 0,
        py::arg("prec_mode") = 0
    );
    m.def(
        "patch_bwd_w",
        &patch_bwd_w,
        py::arg("p"),
        py::arg("dw"),
        py::arg("no"),
        py::arg("ci_g"),
        py::arg("kh"),
        py::arg("kw"),
        py::arg("mode_enum") = 0,
        py::arg("prec_mode") = 0
    );
}
