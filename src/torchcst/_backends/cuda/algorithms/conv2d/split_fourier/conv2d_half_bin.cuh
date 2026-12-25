#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string_view>

#include "arch_traits.cuh"
#include "half_bin_transform.cuh"

namespace torchcst {
namespace split_fourier {
namespace conv2d {

// =============================================================================
// Batched 2D Orthonormal Half-Bin Weight Transforms for Split Fourier Conv2d
// =============================================================================
// Computes across all T spatial taps simultaneously with ZERO per-tap host loop
// and ZERO intermediate transpose copies:
//   - batched_spectral_weight_to_spatial:
//       W[t] = U_{no}^T @ W_hat[t] @ U_{ni}   (writes directly to NHWC or TAP_MAJOR,
//       with fused FP32 -> BF16 uint2 epilogue!)
//   - batched_spatial_weight_to_spectral:
//       dW_hat[t] = U_{no} @ dW[t] @ U_{ni}^T (reads directly from NHWC or TAP_MAJOR
//       FP32 or BF16 with zero copy, writes contiguous FP32 or fused BF16 dW_hat!)
// =============================================================================

namespace hb_detail {

using ::torchcst::split_fourier::detail::ScopedStreamBind;
using ::torchcst::split_fourier::detail::bitrev;
using ::torchcst::split_fourier::detail::checked_grid_1d;
using ::torchcst::split_fourier::detail::kCosPi128F;
using ::torchcst::split_fourier::detail::kCosPi256F;
using ::torchcst::split_fourier::detail::kCosPi8F;
using ::torchcst::split_fourier::detail::kInvSqrt2F;
using ::torchcst::split_fourier::detail::kSinPi128F;
using ::torchcst::split_fourier::detail::kSinPi256F;
using ::torchcst::split_fourier::detail::kSinPi8F;
using ::torchcst::split_fourier::detail::launch_spatial_to_spectral_typed;
using ::torchcst::split_fourier::detail::launch_spectral_to_spatial_typed;
using ::torchcst::split_fourier::detail::load_as_float;
using ::torchcst::split_fourier::detail::store_from_float;
using ::torchcst::split_fourier::detail::store_pair_from_float2;
using ::torchcst::split_fourier::detail::store_quad_aligned;
using ::torchcst::split_fourier::detail::swiz_tile_row;
using ::torchcst::split_fourier::detail::warp_fft_dif;
using ::torchcst::split_fourier::detail::warp_radix_r_32_fft;

// -----------------------------------------------------------------------------
// Batched 2D-Grid Column Half-Bin Kernels (grid.x = col tiles, grid.y = taps)
// Read element (t, r, c) at in + t*in_tap_stride + r*in_row_stride + c
// Write element (t, r, c) at out + t*out_tap_stride + r*out_row_stride + c
// -----------------------------------------------------------------------------

template <typename OutT, int No, int LogM, int TileC, bool Forward>
__global__ void batched_col_subwarp_kernel(
    const float* __restrict__ in,
    OutT* __restrict__ out,
    int T,
    int64_t ni,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    int64_t out_tap_stride,
    int64_t out_row_stride) {
    constexpr int M = No / 2;
    constexpr int kStride = TileC + 1;
    constexpr int kThreads = 128;
    static_assert(TileC == 8 || TileC == 16, "TileC must be 8 or 16");

    __shared__ float tile[No * kStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t c_base = static_cast<int64_t>(blockIdx.x) * TileC;
    const int col_load = tid & (TileC - 1);
    const int row_init = tid / TileC;
    constexpr int kRowStep = kThreads / TileC;
    const int64_t gc = c_base + col_load;

    const int sw_id = tid / M;
    const int j = tid & (M - 1);
    constexpr int kNumSw = kThreads / M;
    const float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int t = static_cast<int>(blockIdx.y); t < T; t += static_cast<int>(gridDim.y)) {
        const float* in_t = in + static_cast<int64_t>(t) * in_tap_stride;
        OutT* out_t = out + static_cast<int64_t>(t) * out_tap_stride;

        for (int r = row_init; r < No; r += kRowStep) {
            tile[r * kStride + col_load] =
                (gc < ni) ? in_t[static_cast<int64_t>(r) * in_row_stride + gc] : 0.0f;
        }
        __syncthreads();

        for (int c = sw_id; c < TileC; c += kNumSw) {
            const bool valid_c = (c_base + c < ni);
            float re = 0.0f, im = 0.0f;
            if (valid_c) {
                if constexpr (Forward) {
                    const float x0 = tile[j * kStride + c];
                    const float x1 = tile[(j + M) * kStride + c];
                    const float ang =
                        (static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(j);
                    float s, cs;
                    sincosf(ang, &s, &cs);
                    re = fmaf(x0, cs, -x1 * s);
                    im = fmaf(x0, s, x1 * cs);
                } else {
                    if (j < (M >> 1)) {
                        const int k = 2 * j;
                        re = tile[(2 * k) * kStride + c];
                        im = tile[(2 * k + 1) * kStride + c];
                    } else {
                        const int k = 2 * (M - 1 - j) + 1;
                        re = tile[(2 * k) * kStride + c];
                        im = -tile[(2 * k + 1) * kStride + c];
                    }
                }
            }

            warp_fft_dif<M, Forward ? 1 : -1>(re, im, j);

            if (valid_c) {
                if constexpr (Forward) {
                    const int m = bitrev<LogM>(j);
                    int k;
                    const float yr = scale * re;
                    float yi = scale * im;
                    if (m < (M >> 1)) {
                        k = 2 * m;
                    } else {
                        k = 2 * (M - 1 - m) + 1;
                        yi = -yi;
                    }
                    tile[(2 * k) * kStride + c] = yr;
                    tile[(2 * k + 1) * kStride + c] = yi;
                } else {
                    const int out_j = bitrev<LogM>(j);
                    const float ang = -(static_cast<float>(kPi) / static_cast<float>(No)) *
                                      static_cast<float>(out_j);
                    float s, cs;
                    sincosf(ang, &s, &cs);
                    tile[out_j * kStride + c] = scale * fmaf(re, cs, -im * s);
                    tile[(out_j + M) * kStride + c] = scale * fmaf(re, s, im * cs);
                }
            }
        }
        __syncthreads();

        if (gc < ni) {
            for (int r = row_init; r < No; r += kRowStep) {
                store_from_float(
                    out_t + static_cast<int64_t>(r) * out_row_stride + gc,
                    tile[r * kStride + col_load]);
            }
        }
        if (t + static_cast<int>(gridDim.y) < T) {
            __syncthreads();
        }
    }
}

template <typename OutT, int No, int R, int LogR, bool Forward, int TileC = 4>
__global__ void batched_col_warp_reg_kernel(
    const float* __restrict__ in,
    OutT* __restrict__ out,
    int T,
    int64_t ni,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    int64_t out_tap_stride,
    int64_t out_row_stride) {
    constexpr int M = No / 2;
    constexpr int kTileC = TileC;
    constexpr int kStride = TileC + 1;  // 3 or 5 -> odd => conflict-free with swiz_tile_row!
    constexpr int kThreads = TileC * 32;
    static_assert(M == R * 32 && (R == 2 || R == 4), "No must be 128 or 256");
    static_assert(TileC == 2 || TileC == 4, "TileC must be 2 or 4");
    constexpr float kPreStepC = (R == 2) ? kInvSqrt2F : kCosPi8F;
    constexpr float kPreStepS = (R == 2) ? kInvSqrt2F : kSinPi8F;
    constexpr float kPostStepC = (R == 2) ? kCosPi128F : kCosPi256F;
    constexpr float kPostStepS = (R == 2) ? -kSinPi128F : -kSinPi256F;

    __shared__ float tile[No * kStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t c_base = static_cast<int64_t>(blockIdx.x) * kTileC;
    constexpr uintptr_t kInAlignMask = sizeof(float) * kTileC - 1u;
    constexpr uintptr_t kOutAlignMask = sizeof(OutT) * kTileC - 1u;
    const bool in_strides_ok =
        ((in_row_stride & (kTileC - 1)) == 0) &&
        ((in_tap_stride & (kTileC - 1)) == 0) &&
        (c_base + kTileC <= ni) &&
        ((reinterpret_cast<uintptr_t>(in) & kInAlignMask) == 0u);
    const bool out_strides_ok =
        ((out_row_stride & (kTileC - 1)) == 0) &&
        ((out_tap_stride & (kTileC - 1)) == 0) &&
        (c_base + kTileC <= ni) &&
        ((reinterpret_cast<uintptr_t>(out) & kOutAlignMask) == 0u);

    const int warp_id = tid >> 5;
    const int j0 = tid & 31;
    const int m0 = bitrev<5>(j0);
    const float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int t = static_cast<int>(blockIdx.y); t < T; t += static_cast<int>(gridDim.y)) {
        const float* in_t = in + static_cast<int64_t>(t) * in_tap_stride;
        OutT* out_t = out + static_cast<int64_t>(t) * out_tap_stride;

        if (in_strides_ok) {
            for (int r = tid; r < No; r += kThreads) {
                float* dst = tile + swiz_tile_row(r) * kStride;
                const float* row_src = in_t + static_cast<int64_t>(r) * in_row_stride + c_base;
                if constexpr (kTileC == 4) {
                    const float4 v = *reinterpret_cast<const float4*>(row_src);
                    dst[0] = v.x;
                    dst[1] = v.y;
                    dst[2] = v.z;
                    dst[3] = v.w;
                } else {
                    const float2 v = *reinterpret_cast<const float2*>(row_src);
                    dst[0] = v.x;
                    dst[1] = v.y;
                }
            }
        } else {
            const int col_load = tid & (kTileC - 1);
            const int row_init = tid / kTileC;
            const int64_t gc = c_base + col_load;
            for (int r = row_init; r < No; r += (kThreads / kTileC)) {
                tile[swiz_tile_row(r) * kStride + col_load] =
                    (gc < ni) ? in_t[static_cast<int64_t>(r) * in_row_stride + gc] : 0.0f;
            }
        }
        __syncthreads();

        if (c_base + warp_id < ni) {
            const int c = warp_id;
            float vr[R], vi[R];
            if constexpr (Forward) {
                float s, cs;
                sincosf(
                    (static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(j0),
                    &s, &cs);
#pragma unroll
                for (int q = 0; q < R; ++q) {
                    const int idx = q * 32 + j0;
                    const float x0 = tile[swiz_tile_row(idx) * kStride + c];
                    const float x1 = tile[swiz_tile_row(idx + M) * kStride + c];
                    vr[q] = fmaf(x0, cs, -x1 * s);
                    vi[q] = fmaf(x0, s, x1 * cs);
                    if (q + 1 < R) {
                        const float nc = fmaf(cs, kPreStepC, -s * kPreStepS);
                        const float ns = fmaf(cs, kPreStepS, s * kPreStepC);
                        cs = nc;
                        s = ns;
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < R; ++q) {
                    const int idx = q * 32 + j0;
                    if (idx < (M >> 1)) {
                        const int k = 2 * idx;
                        vr[q] = tile[swiz_tile_row(2 * k) * kStride + c];
                        vi[q] = tile[swiz_tile_row(2 * k + 1) * kStride + c];
                    } else {
                        const int k = 2 * (M - 1 - idx) + 1;
                        vr[q] = tile[swiz_tile_row(2 * k) * kStride + c];
                        vi[q] = -tile[swiz_tile_row(2 * k + 1) * kStride + c];
                    }
                }
            }

            warp_radix_r_32_fft<R, LogR, Forward ? 1 : -1>(vr, vi, j0);

            if constexpr (Forward) {
#pragma unroll
                for (int q = 0; q < R; ++q) {
                    const int m1 = bitrev<LogR>(q);
                    const int m = m0 * R + m1;
                    int k;
                    const float yr = scale * vr[q];
                    float yi = scale * vi[q];
                    if (m < (M >> 1)) {
                        k = 2 * m;
                    } else {
                        k = 2 * (M - 1 - m) + 1;
                        yi = -yi;
                    }
                    tile[swiz_tile_row(2 * k) * kStride + c] = yr;
                    tile[swiz_tile_row(2 * k + 1) * kStride + c] = yi;
                }
            } else {
                const int base_j = m0 * R;
                float s, cs;
                sincosf(
                    -(static_cast<float>(kPi) / static_cast<float>(No)) *
                        static_cast<float>(base_j),
                    &s, &cs);
#pragma unroll
                for (int m1 = 0; m1 < R; ++m1) {
                    const int q = bitrev<LogR>(m1);
                    const int out_j = base_j + m1;
                    tile[swiz_tile_row(out_j) * kStride + c] = scale * fmaf(vr[q], cs, -vi[q] * s);
                    tile[swiz_tile_row(out_j + M) * kStride + c] =
                        scale * fmaf(vr[q], s, vi[q] * cs);
                    if (m1 + 1 < R) {
                        const float nc = fmaf(cs, kPostStepC, -s * kPostStepS);
                        const float ns = fmaf(cs, kPostStepS, s * kPostStepC);
                        cs = nc;
                        s = ns;
                    }
                }
            }
        }
        __syncthreads();

        if (out_strides_ok) {
            for (int r = tid; r < No; r += kThreads) {
                const float* src = tile + swiz_tile_row(r) * kStride;
                OutT* row_dst = out_t + static_cast<int64_t>(r) * out_row_stride + c_base;
                if constexpr (kTileC == 4) {
                    store_quad_aligned<OutT>(row_dst, src[0], src[1], src[2], src[3]);
                } else {
                    store_pair_from_float2<OutT>(row_dst, 0, src[0], src[1]);
                }
            }
        } else {
            const int col_load = tid & (kTileC - 1);
            const int row_init = tid / kTileC;
            const int64_t gc = c_base + col_load;
            if (gc < ni) {
                for (int r = row_init; r < No; r += (kThreads / kTileC)) {
                    store_from_float(
                        out_t + static_cast<int64_t>(r) * out_row_stride + gc,
                        tile[swiz_tile_row(r) * kStride + col_load]);
                }
            }
        }
        if (t + static_cast<int>(gridDim.y) < T) {
            __syncthreads();
        }
    }
}

template <typename OutT, int No, int R, int LogR, bool Forward>
__global__ void batched_col_smem_2step_kernel(
    const float* __restrict__ in,
    OutT* __restrict__ out,
    int T,
    int64_t ni,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    int64_t out_tap_stride,
    int64_t out_row_stride) {
    constexpr int M = No / 2;
    constexpr int kTileC = 4;
    constexpr int kStride = 5;
    constexpr int kThreads = 128;
    constexpr int kIter = R / 4;
    static_assert(M == R * 32 && (R == 8 || R == 16), "No must be 512 or 1024");

    __shared__ float tile[No * kStride];
    __shared__ float s_re[R * 33];
    __shared__ float s_im[R * 33];

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t c_base = static_cast<int64_t>(blockIdx.x) * kTileC;
    constexpr uintptr_t kOutAlignMask = sizeof(OutT) * 4u - 1u;
    const bool in_strides_ok =
        ((in_row_stride & 3) == 0) &&
        ((in_tap_stride & 3) == 0) &&
        (c_base + 4 <= ni) &&
        ((reinterpret_cast<uintptr_t>(in) & 15u) == 0u);
    const bool out_strides_ok =
        ((out_row_stride & 3) == 0) &&
        ((out_tap_stride & 3) == 0) &&
        (c_base + 4 <= ni) &&
        ((reinterpret_cast<uintptr_t>(out) & kOutAlignMask) == 0u);

    const int sw_id = tid / R;
    const int j1 = tid & (R - 1);
    constexpr int kNumSw = kThreads / R;
    const int warp_id = tid >> 5;
    const int j0 = tid & 31;
    const int m0 = bitrev<5>(j0);
    const float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int t = static_cast<int>(blockIdx.y); t < T; t += static_cast<int>(gridDim.y)) {
        const float* in_t = in + static_cast<int64_t>(t) * in_tap_stride;
        OutT* out_t = out + static_cast<int64_t>(t) * out_tap_stride;

        if (in_strides_ok) {
            for (int r = tid; r < No; r += kThreads) {
                const float4 v = *reinterpret_cast<const float4*>(
                    in_t + static_cast<int64_t>(r) * in_row_stride + c_base);
                float* dst = tile + swiz_tile_row(r) * kStride;
                dst[0] = v.x;
                dst[1] = v.y;
                dst[2] = v.z;
                dst[3] = v.w;
            }
        } else {
            const int col_load = tid & 3;
            const int row_init = tid >> 2;
            const int64_t gc = c_base + col_load;
            for (int r = row_init; r < No; r += (kThreads >> 2)) {
                tile[swiz_tile_row(r) * kStride + col_load] =
                    (gc < ni) ? in_t[static_cast<int64_t>(r) * in_row_stride + gc] : 0.0f;
            }
        }
        __syncthreads();

        for (int c = 0; c < kTileC; ++c) {
            if (c_base + c >= ni) break;

            if constexpr (Forward) {
                for (int idx = tid; idx < M; idx += kThreads) {
                    const float x0 = tile[swiz_tile_row(idx) * kStride + c];
                    const float x1 = tile[swiz_tile_row(idx + M) * kStride + c];
                    const float ang =
                        (static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(idx);
                    float s, cs;
                    sincosf(ang, &s, &cs);
                    const int r1 = idx >> 5;
                    const int r0 = idx & 31;
                    s_re[r1 * 33 + r0] = fmaf(x0, cs, -x1 * s);
                    s_im[r1 * 33 + r0] = fmaf(x0, s, x1 * cs);
                }
            } else {
                for (int k = tid; k < M; k += kThreads) {
                    const float re = tile[swiz_tile_row(2 * k) * kStride + c];
                    float im = tile[swiz_tile_row(2 * k + 1) * kStride + c];
                    int idx;
                    if ((k & 1) == 0) {
                        idx = k >> 1;
                    } else {
                        idx = M - 1 - (k >> 1);
                        im = -im;
                    }
                    const int r1 = idx >> 5;
                    const int r0 = idx & 31;
                    s_re[r1 * 33 + r0] = re;
                    s_im[r1 * 33 + r0] = im;
                }
            }
            __syncthreads();

            for (int r0 = sw_id; r0 < 32; r0 += kNumSw) {
                float re = s_re[j1 * 33 + r0];
                float im = s_im[j1 * 33 + r0];
                warp_fft_dif<R, Forward ? 1 : -1>(re, im, j1);
                const int m1 = bitrev<LogR>(j1);
                if (m1 != 0 && r0 != 0) {
                    const float ang = static_cast<float>(Forward ? 1 : -1) *
                                      (static_cast<float>(kTwoPi) / static_cast<float>(M)) *
                                      static_cast<float>(m1 * r0);
                    float st, ct;
                    sincosf(ang, &st, &ct);
                    const float tr = fmaf(re, ct, -im * st);
                    const float ti = fmaf(re, st, im * ct);
                    re = tr;
                    im = ti;
                }
                s_re[m1 * 33 + r0] = re;
                s_im[m1 * 33 + r0] = im;
            }
            __syncthreads();

#pragma unroll
            for (int it = 0; it < kIter; ++it) {
                const int m1 = warp_id + it * 4;
                float re = s_re[m1 * 33 + j0];
                float im = s_im[m1 * 33 + j0];
                warp_fft_dif<32, Forward ? 1 : -1>(re, im, j0);
                const int m = m0 * R + m1;
                if constexpr (Forward) {
                    int k;
                    const float yr = scale * re;
                    float yi = scale * im;
                    if (m < (M >> 1)) {
                        k = 2 * m;
                    } else {
                        k = 2 * (M - 1 - m) + 1;
                        yi = -yi;
                    }
                    tile[swiz_tile_row(2 * k) * kStride + c] = yr;
                    tile[swiz_tile_row(2 * k + 1) * kStride + c] = yi;
                } else {
                    const float ang = -(static_cast<float>(kPi) / static_cast<float>(No)) *
                                      static_cast<float>(m);
                    float st, ct;
                    sincosf(ang, &st, &ct);
                    tile[swiz_tile_row(m) * kStride + c] = scale * fmaf(re, ct, -im * st);
                    tile[swiz_tile_row(m + M) * kStride + c] = scale * fmaf(re, st, im * ct);
                }
            }
            __syncthreads();
        }

        if (out_strides_ok) {
            for (int r = tid; r < No; r += kThreads) {
                const float* src = tile + swiz_tile_row(r) * kStride;
                store_quad_aligned<OutT>(
                    out_t + static_cast<int64_t>(r) * out_row_stride + c_base,
                    src[0], src[1], src[2], src[3]);
            }
        } else {
            const int col_load = tid & 3;
            const int row_init = tid >> 2;
            const int64_t gc = c_base + col_load;
            if (gc < ni) {
                for (int r = row_init; r < No; r += (kThreads >> 2)) {
                    store_from_float(
                        out_t + static_cast<int64_t>(r) * out_row_stride + gc,
                        tile[swiz_tile_row(r) * kStride + col_load]);
                }
            }
        }
        if (t + static_cast<int>(gridDim.y) < T) {
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// General Non-Pow2 / Large-no Batched Fallback Pack/Unpack Kernels
// -----------------------------------------------------------------------------

template <typename InT>
__global__ void batched_gather_strided_to_dense_kernel(
    const InT* __restrict__ src,
    float* __restrict__ dst,
    int T,
    int64_t no,
    int64_t ni,
    int64_t in_tap_stride,
    int64_t in_row_stride) {
    const int64_t plane = no * ni;
    const int64_t total = static_cast<int64_t>(T) * plane;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t t = idx / plane;
        const int64_t rem = idx - t * plane;
        const int64_t r = rem / ni;
        const int64_t c = rem - r * ni;
        dst[idx] = load_as_float(src + t * in_tap_stride + r * in_row_stride + c);
    }
}

static __global__ void batched_fallback_col_fwd_pack_kernel(
    const float* __restrict__ in,
    float2* __restrict__ z,
    int T,
    int64_t no,
    int64_t ni,
    int64_t in_tap_stride,
    int64_t in_row_stride) {
    const int64_t M = no >> 1;
    const int64_t plane = M * ni;
    const int64_t total = static_cast<int64_t>(T) * plane;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t t = idx / plane;
        const int64_t rem = idx - t * plane;
        const int64_t j = rem / ni;
        const int64_t col = rem - j * ni;
        const float* in_t = in + t * in_tap_stride;
        const float x0 = in_t[j * in_row_stride + col];
        const float x1 = in_t[(j + M) * in_row_stride + col];
        const float ang = static_cast<float>((kPi / static_cast<double>(no)) * static_cast<double>(j));
        float s, c;
        sincosf(ang, &s, &c);
        z[idx] = make_float2(fmaf(x0, c, -x1 * s), fmaf(x0, s, x1 * c));
    }
}

template <typename OutT>
__global__ void batched_fallback_col_fwd_unpack_kernel(
    const float2* __restrict__ A,
    OutT* __restrict__ out,
    int T,
    int64_t no,
    int64_t ni,
    int64_t out_tap_stride,
    int64_t out_row_stride) {
    const int64_t M = no >> 1;
    const int64_t half_ceil = (M + 1) >> 1;
    const int64_t plane = M * ni;
    const int64_t total = static_cast<int64_t>(T) * plane;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t t = idx / plane;
        const int64_t rem = idx - t * plane;
        const int64_t m = rem / ni;
        const int64_t col = rem - m * ni;
        float2 v = A[idx];
        int64_t k;
        if (m < half_ceil) {
            k = 2 * m;
        } else {
            k = 2 * (M - 1 - m) + 1;
            v.y = -v.y;
        }
        OutT* out_t = out + t * out_tap_stride;
        store_from_float(out_t + (2 * k) * out_row_stride + col, v.x);
        store_from_float(out_t + (2 * k + 1) * out_row_stride + col, v.y);
    }
}

static __global__ void batched_fallback_col_inv_pack_kernel(
    const float* __restrict__ in,
    float2* __restrict__ A,
    int T,
    int64_t no,
    int64_t ni,
    int64_t in_tap_stride,
    int64_t in_row_stride) {
    const int64_t M = no >> 1;
    const int64_t half_ceil = (M + 1) >> 1;
    const int64_t plane = M * ni;
    const int64_t total = static_cast<int64_t>(T) * plane;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t t = idx / plane;
        const int64_t rem = idx - t * plane;
        const int64_t m = rem / ni;
        const int64_t col = rem - m * ni;
        const float* in_t = in + t * in_tap_stride;
        if (m < half_ceil) {
            const int64_t k = 2 * m;
            A[idx] = make_float2(
                in_t[(2 * k) * in_row_stride + col],
                in_t[(2 * k + 1) * in_row_stride + col]);
        } else {
            const int64_t k = 2 * (M - 1 - m) + 1;
            A[idx] = make_float2(
                in_t[(2 * k) * in_row_stride + col],
                -in_t[(2 * k + 1) * in_row_stride + col]);
        }
    }
}

template <typename OutT>
__global__ void batched_fallback_col_inv_unpack_kernel(
    const float2* __restrict__ u,
    OutT* __restrict__ out,
    int T,
    int64_t no,
    int64_t ni,
    int64_t out_tap_stride,
    int64_t out_row_stride) {
    const int64_t M = no >> 1;
    const int64_t plane = M * ni;
    const int64_t total = static_cast<int64_t>(T) * plane;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += stride) {
        const int64_t t = idx / plane;
        const int64_t rem = idx - t * plane;
        const int64_t j = rem / ni;
        const int64_t col = rem - j * ni;
        const float2 v = u[idx];
        const float ang = static_cast<float>(-(kPi / static_cast<double>(no)) * static_cast<double>(j));
        float s, c;
        sincosf(ang, &s, &c);
        OutT* out_t = out + t * out_tap_stride;
        store_from_float(out_t + j * out_row_stride + col, fmaf(v.x, c, -v.y * s));
        store_from_float(out_t + (j + M) * out_row_stride + col, fmaf(v.x, s, v.y * c));
    }
}

// -----------------------------------------------------------------------------
// Batched Column Dispatcher
// -----------------------------------------------------------------------------

template <bool Forward, typename OutT>
inline void launch_batched_col_half_bin_typed(
    const at::Tensor& in,
    at::Tensor& out,
    int T,
    int no,
    int ni,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    cudaStream_t stream) {
    if (T <= 0 || no <= 0 || ni <= 0) return;

    const float* in_ptr = in.data_ptr<float>();
    OutT* out_ptr = out.data_ptr<OutT>();
    const unsigned int grid_t = static_cast<unsigned int>(std::min(T, 32768));

    switch (no) {
        case 8: {
            unsigned int blocks_c = checked_grid_1d((ni + 15) / 16);
            batched_col_subwarp_kernel<OutT, 8, 2, 16, Forward>
                <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                    in_ptr, out_ptr, T, ni,
                    in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 16: {
            unsigned int blocks_c = checked_grid_1d((ni + 15) / 16);
            batched_col_subwarp_kernel<OutT, 16, 3, 16, Forward>
                <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                    in_ptr, out_ptr, T, ni,
                    in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 32: {
            unsigned int blocks_c = checked_grid_1d((ni + 15) / 16);
            batched_col_subwarp_kernel<OutT, 32, 4, 16, Forward>
                <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                    in_ptr, out_ptr, T, ni,
                    in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 64: {
            unsigned int blocks_c = checked_grid_1d((ni + 7) / 8);
            batched_col_subwarp_kernel<OutT, 64, 5, 8, Forward>
                <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                    in_ptr, out_ptr, T, ni,
                    in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 128: {
            const int64_t ctas_tile4 = static_cast<int64_t>(T) * ((ni + 3) / 4);
            if (ctas_tile4 < 128) {
                unsigned int blocks_c = checked_grid_1d((ni + 1) / 2);
                batched_col_warp_reg_kernel<OutT, 128, 2, 1, Forward, 2>
                    <<<dim3(blocks_c, grid_t), 64, 0, stream>>>(
                        in_ptr, out_ptr, T, ni,
                        in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            } else {
                unsigned int blocks_c = checked_grid_1d((ni + 3) / 4);
                batched_col_warp_reg_kernel<OutT, 128, 2, 1, Forward, 4>
                    <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                        in_ptr, out_ptr, T, ni,
                        in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 256: {
            const int64_t ctas_tile4 = static_cast<int64_t>(T) * ((ni + 3) / 4);
            if (ctas_tile4 < 128) {
                unsigned int blocks_c = checked_grid_1d((ni + 1) / 2);
                batched_col_warp_reg_kernel<OutT, 256, 4, 2, Forward, 2>
                    <<<dim3(blocks_c, grid_t), 64, 0, stream>>>(
                        in_ptr, out_ptr, T, ni,
                        in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            } else {
                unsigned int blocks_c = checked_grid_1d((ni + 3) / 4);
                batched_col_warp_reg_kernel<OutT, 256, 4, 2, Forward, 4>
                    <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                        in_ptr, out_ptr, T, ni,
                        in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 512: {
            unsigned int blocks_c = checked_grid_1d((ni + 3) / 4);
            batched_col_smem_2step_kernel<OutT, 512, 8, 3, Forward>
                <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                    in_ptr, out_ptr, T, ni,
                    in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 1024: {
            unsigned int blocks_c = checked_grid_1d((ni + 3) / 4);
            batched_col_smem_2step_kernel<OutT, 1024, 16, 4, Forward>
                <<<dim3(blocks_c, grid_t), 128, 0, stream>>>(
                    in_ptr, out_ptr, T, ni,
                    in_tap_stride, in_row_stride, out_tap_stride, out_row_stride);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        default: {
            // General non-pow2 or no > 1024: single batched cuFFT across all T taps!
            const int64_t M = no >> 1;
            const int64_t total = static_cast<int64_t>(T) * M * ni;
            ScopedStreamBind bind(in.device().index(), stream);
            auto buf = at::empty({T, M, ni}, in.options().dtype(at::kComplexFloat));
            constexpr int kThreads = 256;
            const unsigned int blocks = static_cast<unsigned int>(
                std::max<int64_t>(1, std::min<int64_t>((total + kThreads - 1) / kThreads, 65535)));
            if constexpr (Forward) {
                batched_fallback_col_fwd_pack_kernel<<<blocks, kThreads, 0, stream>>>(
                    in_ptr,
                    reinterpret_cast<float2*>(buf.data_ptr<c10::complex<float>>()),
                    T, no, ni, in_tap_stride, in_row_stride);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                auto A = at::fft_ifft(
                    buf, c10::nullopt, /*dim=*/1,
                    c10::optional<c10::string_view>("ortho")).contiguous();
                batched_fallback_col_fwd_unpack_kernel<OutT><<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<const float2*>(A.data_ptr<c10::complex<float>>()),
                    out_ptr, T, no, ni, out_tap_stride, out_row_stride);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                batched_fallback_col_inv_pack_kernel<<<blocks, kThreads, 0, stream>>>(
                    in_ptr,
                    reinterpret_cast<float2*>(buf.data_ptr<c10::complex<float>>()),
                    T, no, ni, in_tap_stride, in_row_stride);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                auto u = at::fft_fft(
                    buf, c10::nullopt, /*dim=*/1,
                    c10::optional<c10::string_view>("ortho")).contiguous();
                batched_fallback_col_inv_unpack_kernel<OutT><<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<const float2*>(u.data_ptr<c10::complex<float>>()),
                    out_ptr, T, no, ni, out_tap_stride, out_row_stride);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            return;
        }
    }
}

// Zero-copy contiguous [rows, cols] view for standard contiguous OR 4D channels_last tensors.
inline std::optional<at::Tensor> try_as_contig_2d_rows(
    const at::Tensor& t, int64_t rows, int64_t cols) {
    if (t.numel() != rows * cols) {
        return std::nullopt;
    }
    if (t.is_contiguous()) {
        return t.view({rows, cols});
    }
    if (t.dim() == 4 && t.is_contiguous(at::MemoryFormat::ChannelsLast) &&
        t.size(1) == cols) {
        return t.permute({0, 2, 3, 1}).view({rows, cols});
    }
    return std::nullopt;
}

}  // namespace hb_detail

// =============================================================================
// Public Batched Conv2d Half-Bin Entry Points
// =============================================================================

inline void batched_spectral_weight_to_spatial(
    const at::Tensor& w_hat,
    at::Tensor& w_out,
    int T,
    int no,
    int ni,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    cudaStream_t stream) {
    TORCH_CHECK(w_hat.is_cuda() && w_out.is_cuda() && w_hat.device() == w_out.device(),
                "batched_spectral_weight_to_spatial requires CUDA tensors on the same device");
    TORCH_CHECK(w_hat.is_contiguous() && w_hat.scalar_type() == at::kFloat,
                "batched_spectral_weight_to_spatial requires contiguous float32 w_hat");
    TORCH_CHECK(w_out.scalar_type() == at::kFloat || w_out.scalar_type() == at::kBFloat16,
                "batched_spectral_weight_to_spatial supports float32 or bfloat16 w_out");
    TORCH_CHECK(no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
                "batched_spectral_weight_to_spatial requires no, ni >= 8 divisible by 4");
    const int64_t expected = static_cast<int64_t>(T) * no * ni;
    TORCH_CHECK(w_hat.numel() == expected && w_out.numel() >= expected,
                "batched_spectral_weight_to_spatial size mismatch");
    if (T <= 0) return;

    c10::cuda::CUDAGuard device_guard(w_hat.device());
    hb_detail::ScopedStreamBind stream_bind(w_hat.device().index(), stream);

    // Step 1: Row pass U_{ni} on flattened [T * no, ni] -> tmp[T * no, ni] (FP32)
    at::Tensor w_hat_2d = w_hat.view({static_cast<int64_t>(T) * no, ni});
    at::Tensor tmp = at::empty({static_cast<int64_t>(T) * no, ni}, w_hat.options());
    hb_detail::launch_spectral_to_spatial_typed<float, float>(w_hat_2d, tmp, stream);

    // Step 2: Batched Col pass U_{no}^T writing directly to strided w_out (FP32 or fused BF16)
    const int64_t tmp_tap_stride = static_cast<int64_t>(no) * ni;
    const int64_t tmp_row_stride = static_cast<int64_t>(ni);
    if (w_out.scalar_type() == at::kFloat) {
        hb_detail::launch_batched_col_half_bin_typed<false, float>(
            tmp, w_out, T, no, ni,
            tmp_tap_stride, tmp_row_stride, out_tap_stride, out_row_stride, stream);
    } else {
        hb_detail::launch_batched_col_half_bin_typed<false, at::BFloat16>(
            tmp, w_out, T, no, ni,
            tmp_tap_stride, tmp_row_stride, out_tap_stride, out_row_stride, stream);
    }
}

inline void batched_spatial_weight_to_spectral(
    const at::Tensor& dw_in,
    at::Tensor& dw_hat,
    int T,
    int no,
    int ni,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    cudaStream_t stream) {
    TORCH_CHECK(dw_in.is_cuda() && dw_hat.is_cuda() && dw_in.device() == dw_hat.device(),
                "batched_spatial_weight_to_spectral requires CUDA tensors on the same device");
    TORCH_CHECK(dw_in.scalar_type() == at::kFloat || dw_in.scalar_type() == at::kBFloat16,
                "batched_spatial_weight_to_spectral supports float32 or bfloat16 dw_in");
    TORCH_CHECK(dw_hat.is_contiguous() &&
                (dw_hat.scalar_type() == at::kFloat || dw_hat.scalar_type() == at::kBFloat16),
                "batched_spatial_weight_to_spectral requires contiguous float32/bfloat16 dw_hat");
    TORCH_CHECK(no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
                "batched_spatial_weight_to_spectral requires no, ni >= 8 divisible by 4");
    const int64_t expected = static_cast<int64_t>(T) * no * ni;
    TORCH_CHECK(dw_in.numel() >= expected && dw_hat.numel() == expected,
                "batched_spatial_weight_to_spectral size mismatch");
    if (T <= 0) return;

    c10::cuda::CUDAGuard device_guard(dw_in.device());
    hb_detail::ScopedStreamBind stream_bind(dw_in.device().index(), stream);

    const int64_t total_rows = static_cast<int64_t>(T) * no;
    const auto f32_opts = dw_in.options().dtype(at::kFloat);

    // Zero-copy detection for TAP_MAJOR ([T, no, ni]) and NHWC ([no, T, ni] / channels_last)!
    const bool is_tap_major =
        (in_row_stride == static_cast<int64_t>(ni)) &&
        (T == 1 || in_tap_stride == static_cast<int64_t>(no) * ni);
    const bool is_nhwc =
        !is_tap_major &&
        (in_tap_stride == static_cast<int64_t>(ni)) &&
        (in_row_stride == static_cast<int64_t>(T) * ni);

    at::Tensor tmp = at::empty({total_rows, ni}, f32_opts);
    int64_t tmp_tap_stride = static_cast<int64_t>(no) * ni;
    int64_t tmp_row_stride = static_cast<int64_t>(ni);

    std::optional<at::Tensor> dw_2d_opt =
        (is_tap_major || is_nhwc)
            ? hb_detail::try_as_contig_2d_rows(dw_in, total_rows, ni)
            : std::nullopt;

    if (dw_2d_opt.has_value()) {
        // Step 1 (Zero-Copy!): Run row pass U_{ni}^T directly on [T*no, ni] or [no*T, ni]!
        if (dw_in.scalar_type() == at::kFloat) {
            hb_detail::launch_spatial_to_spectral_typed<float, float>(*dw_2d_opt, tmp, stream);
        } else {
            hb_detail::launch_spatial_to_spectral_typed<at::BFloat16, float>(
                *dw_2d_opt, tmp, stream);
        }
        if (is_nhwc) {
            tmp_tap_stride = static_cast<int64_t>(ni);
            tmp_row_stride = static_cast<int64_t>(T) * ni;
        }
    } else {
        // Arbitrary strided layout fallback: gather into dense FP32 [T * no, ni] first.
        at::Tensor dense = at::empty({total_rows, ni}, f32_opts);
        constexpr int kThreads = 256;
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<int64_t>(1, std::min<int64_t>((expected + kThreads - 1) / kThreads, 65535)));
        if (dw_in.scalar_type() == at::kFloat) {
            hb_detail::batched_gather_strided_to_dense_kernel<float>
                <<<blocks, kThreads, 0, stream>>>(
                    dw_in.data_ptr<float>(), dense.data_ptr<float>(),
                    T, no, ni, in_tap_stride, in_row_stride);
        } else {
            hb_detail::batched_gather_strided_to_dense_kernel<at::BFloat16>
                <<<blocks, kThreads, 0, stream>>>(
                    dw_in.data_ptr<at::BFloat16>(), dense.data_ptr<float>(),
                    T, no, ni, in_tap_stride, in_row_stride);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        hb_detail::launch_spatial_to_spectral_typed<float, float>(dense, tmp, stream);
    }

    // Step 2: Batched Col pass U_{no} -> contiguous dw_hat[T, no, ni] (FP32 or fused BF16)
    const int64_t out_tap_stride = static_cast<int64_t>(no) * ni;
    const int64_t out_row_stride = static_cast<int64_t>(ni);
    if (dw_hat.scalar_type() == at::kFloat) {
        hb_detail::launch_batched_col_half_bin_typed<true, float>(
            tmp, dw_hat, T, no, ni,
            tmp_tap_stride, tmp_row_stride, out_tap_stride, out_row_stride, stream);
    } else {
        hb_detail::launch_batched_col_half_bin_typed<true, at::BFloat16>(
            tmp, dw_hat, T, no, ni,
            tmp_tap_stride, tmp_row_stride, out_tap_stride, out_row_stride, stream);
    }
}

}  // namespace conv2d
}  // namespace split_fourier
}  // namespace torchcst
