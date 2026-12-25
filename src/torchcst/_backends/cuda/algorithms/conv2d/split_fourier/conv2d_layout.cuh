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
#include <type_traits>

#include "arch_traits.cuh"

namespace torchcst {
namespace split_fourier {
namespace conv2d {

// =============================================================================
// Split Fourier Conv2d Weight Layout Conversion & Vectorized BF16 Cast Kernels
// =============================================================================
// Supports:
//   - TAP_MAJOR: [T, no, ni]  (tap-major contiguous, col_stride=1)
//   - NHWC:      [no, T, ni]  (channels_last [no, ni, Kh, Kw], col_stride=1)
//   - NCHW:      [no, ni, T]  (standard [no, ni, Kh, Kw], tap_stride=1)
//   - Patch 2D:  [no, ci_g * T] <-> [no, T, ci_g]
// All kernels are 100% asynchronous, zero host-sync, CUDA Graph capturable,
// and support both float32 and bfloat16 (including mixed FP32 <-> BF16).
// =============================================================================

enum class ConvWeightLayout : int {
    TAP_MAJOR = 0,
    NHWC = 1,
    NCHW = 2,
};

namespace layout_detail {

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

template <typename InT, typename OutT>
__device__ __forceinline__ OutT convert_elem(InT v) {
    if constexpr (std::is_same_v<InT, OutT>) {
        return v;
    } else if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, uint16_t>) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        __nv_bfloat16 h = __float2bfloat16_rn(v);
        return *reinterpret_cast<const uint16_t*>(&h);
#else
        at::BFloat16 h = static_cast<at::BFloat16>(v);
        return *reinterpret_cast<const uint16_t*>(&h);
#endif
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v));
#else
        return static_cast<float>(*reinterpret_cast<const at::BFloat16*>(&v));
#endif
    }
}

// -----------------------------------------------------------------------------
// Fast 128-bit float4 -> 64-bit uint2 (4x BF16) Cast Kernel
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

static __global__ __launch_bounds__(256, 4) void conv2d_fast_f32_to_bf16_kernel(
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

__device__ __forceinline__ float4 load_bf16x4_as_f32x4(
    const __nv_bfloat16* __restrict__ src_base, int64_t vec_idx) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint2 packed = __ldg(reinterpret_cast<const uint2*>(src_base) + vec_idx);
    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&packed.x);
    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&packed.y);
    const float2 flo = __bfloat1622float2(lo);
    const float2 fhi = __bfloat1622float2(hi);
    return make_float4(flo.x, flo.y, fhi.x, fhi.y);
#else
    (void)src_base;
    (void)vec_idx;
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#endif
}

static __global__ __launch_bounds__(256, 4) void conv2d_fast_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int64_t numel) {
    const int64_t vec_n = numel >> 2;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < vec_n;
         idx += stride) {
        dst4[idx] = load_bf16x4_as_f32x4(src, idx);
    }

    if (blockIdx.x == 0) {
        const int64_t rem = numel & 3;
        if (threadIdx.x < rem) {
            const int64_t i = (vec_n << 2) + threadIdx.x;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            dst[i] = __bfloat162float(__ldg(src + i));
#endif
        }
    }
}

template <typename InT, typename OutT>
__global__ __launch_bounds__(256, 4) void conv2d_copy_convert_1d_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int64_t numel) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < numel;
         idx += stride) {
        dst[idx] = convert_elem<InT, OutT>(__ldg(src + idx));
    }
}

// -----------------------------------------------------------------------------
// Coalesced 2D Transpose: [T, P] -> [P, T] (taps_to_nchw)
//   - Small T <= 49: s_tile[MaxT][33] (100% coalesced loads along P, 100%
//     coalesced stores along P*T, compile-time division for T=9 and T=25!).
//   - Large T > 49:  32x32 SMEM tile s_tile[32][33] (coalesced both ways!).
// -----------------------------------------------------------------------------

template <typename InT, typename OutT, int MaxT, int FixedT = 0>
__global__ __launch_bounds__(128, 6) void taps_to_nchw_small_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int T_arg,
    int64_t P) {
    const int T = (FixedT > 0) ? FixedT : T_arg;
    __shared__ InT s_tile[MaxT][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 31;
    const int ty = tid >> 5;  // 0..3
    const int64_t p_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t p_rem = P - p_base;
    if (p_rem <= 0) return;
    const int p_cur = (p_rem < 32) ? static_cast<int>(p_rem) : 32;

    const int64_t gp = p_base + tx;
    for (int t = ty; t < T; t += 4) {
        if (tx < p_cur) {
            s_tile[t][tx] = __ldg(src + static_cast<int64_t>(t) * P + gp);
        }
    }
    __syncthreads();

    const int total = p_cur * T;
    OutT* dst_base = dst + p_base * T;
    for (int idx = tid; idx < total; idx += 128) {
        const int lp = idx / T;
        const int t = idx - lp * T;
        dst_base[idx] = convert_elem<InT, OutT>(s_tile[t][lp]);
    }
}

template <typename InT, typename OutT>
__global__ __launch_bounds__(256, 4) void taps_to_nchw_large_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int T,
    int64_t P) {
    __shared__ InT s_tile[32][33];

    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7
    const int64_t p_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 32;

    const int64_t gp_in = p_base + tx;
    if (gp_in < P) {
#pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const int t = t_base + ty + i;
            if (t < T) {
                s_tile[ty + i][tx] = __ldg(src + static_cast<int64_t>(t) * P + gp_in);
            }
        }
    }
    __syncthreads();

    const int gt_out = t_base + tx;
    if (gt_out < T) {
#pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const int64_t gp_out = p_base + ty + i;
            if (gp_out < P) {
                dst[gp_out * T + gt_out] = convert_elem<InT, OutT>(s_tile[tx][ty + i]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Coalesced 2D Transpose: [P, T] -> [T, P] (nchw_to_taps)
// -----------------------------------------------------------------------------

template <typename InT, typename OutT, int MaxT, int FixedT = 0>
__global__ __launch_bounds__(128, 6) void nchw_to_taps_small_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int T_arg,
    int64_t P) {
    const int T = (FixedT > 0) ? FixedT : T_arg;
    __shared__ InT s_tile[MaxT][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 31;
    const int ty = tid >> 5;
    const int64_t p_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t p_rem = P - p_base;
    if (p_rem <= 0) return;
    const int p_cur = (p_rem < 32) ? static_cast<int>(p_rem) : 32;

    const int total = p_cur * T;
    const InT* src_base = src + p_base * T;
    for (int idx = tid; idx < total; idx += 128) {
        const int lp = idx / T;
        const int t = idx - lp * T;
        s_tile[t][lp] = __ldg(src_base + idx);
    }
    __syncthreads();

    const int64_t gp = p_base + tx;
    for (int t = ty; t < T; t += 4) {
        if (tx < p_cur) {
            dst[static_cast<int64_t>(t) * P + gp] = convert_elem<InT, OutT>(s_tile[t][tx]);
        }
    }
}

template <typename InT, typename OutT>
__global__ __launch_bounds__(256, 4) void nchw_to_taps_large_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int T,
    int64_t P) {
    __shared__ InT s_tile[32][33];

    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7
    const int64_t p_base = static_cast<int64_t>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 32;

    const int gt_in = t_base + tx;
    if (gt_in < T) {
#pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const int64_t gp_in = p_base + ty + i;
            if (gp_in < P) {
                s_tile[ty + i][tx] = __ldg(src + gp_in * T + gt_in);
            }
        }
    }
    __syncthreads();

    const int64_t gp_out = p_base + tx;
    if (gp_out < P) {
#pragma unroll
        for (int i = 0; i < 32; i += 8) {
            const int gt_out = t_base + ty + i;
            if (gt_out < T) {
                dst[static_cast<int64_t>(gt_out) * P + gp_out] =
                    convert_elem<InT, OutT>(s_tile[tx][ty + i]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Batched Patch Transpose:
//   - nchw_to_nhwc: [no, ci_g, T] -> [no, T, ci_g]
//   - nhwc_to_nchw: [no, T, ci_g] -> [no, ci_g, T]
// -----------------------------------------------------------------------------

template <typename InT, typename OutT, int MaxT, int FixedT = 0>
__global__ __launch_bounds__(128, 6) void patch_nchw_to_nhwc_small_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int no,
    int ci_g,
    int T_arg) {
    const int T = (FixedT > 0) ? FixedT : T_arg;
    __shared__ InT s_tile[MaxT][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 31;
    const int ty = tid >> 5;
    const int c_base = static_cast<int>(blockIdx.x) * 32;
    const int c_cur = min(32, ci_g - c_base);
    if (c_cur <= 0) return;

    const int64_t row_stride = static_cast<int64_t>(ci_g) * T;
    const int total = c_cur * T;

    for (int r = static_cast<int>(blockIdx.y); r < no; r += static_cast<int>(gridDim.y)) {
        const InT* src_row = src + static_cast<int64_t>(r) * row_stride + static_cast<int64_t>(c_base) * T;
        for (int idx = tid; idx < total; idx += 128) {
            const int lc = idx / T;
            const int t = idx - lc * T;
            s_tile[t][lc] = __ldg(src_row + idx);
        }
        __syncthreads();

        OutT* dst_row = dst + static_cast<int64_t>(r) * row_stride + c_base;
        for (int t = ty; t < T; t += 4) {
            if (tx < c_cur) {
                dst_row[static_cast<int64_t>(t) * ci_g + tx] =
                    convert_elem<InT, OutT>(s_tile[t][tx]);
            }
        }
        if (r + static_cast<int>(gridDim.y) < no) {
            __syncthreads();
        }
    }
}

template <typename InT, typename OutT>
__global__ __launch_bounds__(256, 4) void patch_nchw_to_nhwc_large_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int no,
    int ci_g,
    int T) {
    __shared__ InT s_tile[32][33];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int c_base = static_cast<int>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 32;
    const int64_t row_stride = static_cast<int64_t>(ci_g) * T;

    for (int r = static_cast<int>(blockIdx.z); r < no; r += static_cast<int>(gridDim.z)) {
        const InT* src_row = src + static_cast<int64_t>(r) * row_stride;
        const int gt_in = t_base + tx;
        if (gt_in < T) {
#pragma unroll
            for (int i = 0; i < 32; i += 8) {
                const int gc = c_base + ty + i;
                if (gc < ci_g) {
                    s_tile[ty + i][tx] = __ldg(src_row + static_cast<int64_t>(gc) * T + gt_in);
                }
            }
        }
        __syncthreads();

        OutT* dst_row = dst + static_cast<int64_t>(r) * row_stride;
        const int gc_out = c_base + tx;
        if (gc_out < ci_g) {
#pragma unroll
            for (int i = 0; i < 32; i += 8) {
                const int gt_out = t_base + ty + i;
                if (gt_out < T) {
                    dst_row[static_cast<int64_t>(gt_out) * ci_g + gc_out] =
                        convert_elem<InT, OutT>(s_tile[tx][ty + i]);
                }
            }
        }
        if (r + static_cast<int>(gridDim.z) < no) {
            __syncthreads();
        }
    }
}

template <typename InT, typename OutT, int MaxT, int FixedT = 0>
__global__ __launch_bounds__(128, 6) void patch_nhwc_to_nchw_small_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int no,
    int ci_g,
    int T_arg) {
    const int T = (FixedT > 0) ? FixedT : T_arg;
    __shared__ InT s_tile[MaxT][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 31;
    const int ty = tid >> 5;
    const int c_base = static_cast<int>(blockIdx.x) * 32;
    const int c_cur = min(32, ci_g - c_base);
    if (c_cur <= 0) return;

    const int64_t row_stride = static_cast<int64_t>(ci_g) * T;
    const int total = c_cur * T;

    for (int r = static_cast<int>(blockIdx.y); r < no; r += static_cast<int>(gridDim.y)) {
        const InT* src_row = src + static_cast<int64_t>(r) * row_stride + c_base;
        for (int t = ty; t < T; t += 4) {
            if (tx < c_cur) {
                s_tile[t][tx] = __ldg(src_row + static_cast<int64_t>(t) * ci_g + tx);
            }
        }
        __syncthreads();

        OutT* dst_row = dst + static_cast<int64_t>(r) * row_stride + static_cast<int64_t>(c_base) * T;
        for (int idx = tid; idx < total; idx += 128) {
            const int lc = idx / T;
            const int t = idx - lc * T;
            dst_row[idx] = convert_elem<InT, OutT>(s_tile[t][lc]);
        }
        if (r + static_cast<int>(gridDim.y) < no) {
            __syncthreads();
        }
    }
}

template <typename InT, typename OutT>
__global__ __launch_bounds__(256, 4) void patch_nhwc_to_nchw_large_t_kernel(
    const InT* __restrict__ src,
    OutT* __restrict__ dst,
    int no,
    int ci_g,
    int T) {
    __shared__ InT s_tile[32][33];

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int c_base = static_cast<int>(blockIdx.x) * 32;
    const int t_base = static_cast<int>(blockIdx.y) * 32;
    const int64_t row_stride = static_cast<int64_t>(ci_g) * T;

    for (int r = static_cast<int>(blockIdx.z); r < no; r += static_cast<int>(gridDim.z)) {
        const InT* src_row = src + static_cast<int64_t>(r) * row_stride;
        const int gc_in = c_base + tx;
        if (gc_in < ci_g) {
#pragma unroll
            for (int i = 0; i < 32; i += 8) {
                const int gt = t_base + ty + i;
                if (gt < T) {
                    s_tile[ty + i][tx] = __ldg(src_row + static_cast<int64_t>(gt) * ci_g + gc_in);
                }
            }
        }
        __syncthreads();

        OutT* dst_row = dst + static_cast<int64_t>(r) * row_stride;
        const int gt_out = t_base + tx;
        if (gt_out < T) {
#pragma unroll
            for (int i = 0; i < 32; i += 8) {
                const int gc_out = c_base + ty + i;
                if (gc_out < ci_g) {
                    dst_row[static_cast<int64_t>(gc_out) * T + gt_out] =
                        convert_elem<InT, OutT>(s_tile[tx][ty + i]);
                }
            }
        }
        if (r + static_cast<int>(gridDim.z) < no) {
            __syncthreads();
        }
    }
}

// -----------------------------------------------------------------------------
// Typed Dispatch Helpers
// -----------------------------------------------------------------------------

inline bool is_dense_nhwc_or_contig(const at::Tensor& t) {
    return t.is_contiguous() ||
           (t.dim() == 4 && t.is_contiguous(at::MemoryFormat::ChannelsLast));
}

template <typename InT, typename OutT>
inline void launch_copy_1d_typed(
    const void* src_v, void* dst_v, int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    if constexpr (std::is_same_v<InT, OutT>) {
        if (src_v == dst_v) return;
        C10_CUDA_CHECK(cudaMemcpyAsync(
            dst_v, src_v, static_cast<size_t>(numel) * sizeof(InT),
            cudaMemcpyDeviceToDevice, stream));
        return;
    }
    if constexpr (std::is_same_v<InT, float> && std::is_same_v<OutT, uint16_t>) {
        if ((reinterpret_cast<uintptr_t>(src_v) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(dst_v) & 7u) == 0u) {
            const int64_t vec_n = numel >> 2;
            constexpr int kThreads = 256;
            const unsigned int blocks = static_cast<unsigned int>(
                std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
            conv2d_fast_f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
                static_cast<const float*>(src_v),
                static_cast<__nv_bfloat16*>(dst_v),
                numel);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::max<int64_t>(1, std::min<int64_t>((numel + kThreads - 1) / kThreads, 4096)));
    conv2d_copy_convert_1d_kernel<InT, OutT><<<blocks, kThreads, 0, stream>>>(
        static_cast<const InT*>(src_v), static_cast<OutT*>(dst_v), numel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, typename OutT>
inline void dispatch_taps_to_nchw_typed(
    const void* src_v, void* dst_v, int T, int64_t P, cudaStream_t stream) {
    if (T <= 0 || P <= 0) return;
    if (T == 1) {
        launch_copy_1d_typed<InT, OutT>(src_v, dst_v, P, stream);
        return;
    }
    const auto* src = static_cast<const InT*>(src_v);
    auto* dst = static_cast<OutT*>(dst_v);
    const unsigned int blocks_p = static_cast<unsigned int>((P + 31) / 32);

    if (T == 9) {
        taps_to_nchw_small_t_kernel<InT, OutT, 9, 9><<<blocks_p, 128, 0, stream>>>(src, dst, 9, P);
    } else if (T == 25) {
        taps_to_nchw_small_t_kernel<InT, OutT, 25, 25><<<blocks_p, 128, 0, stream>>>(src, dst, 25, P);
    } else if (T <= 16) {
        taps_to_nchw_small_t_kernel<InT, OutT, 16, 0><<<blocks_p, 128, 0, stream>>>(src, dst, T, P);
    } else if (T <= 32) {
        taps_to_nchw_small_t_kernel<InT, OutT, 32, 0><<<blocks_p, 128, 0, stream>>>(src, dst, T, P);
    } else if (T <= 49) {
        taps_to_nchw_small_t_kernel<InT, OutT, 49, 0><<<blocks_p, 128, 0, stream>>>(src, dst, T, P);
    } else {
        const unsigned int blocks_t = static_cast<unsigned int>((T + 31) / 32);
        taps_to_nchw_large_t_kernel<InT, OutT><<<dim3(blocks_p, blocks_t), dim3(32, 8), 0, stream>>>(
            src, dst, T, P);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, typename OutT>
inline void dispatch_nchw_to_taps_typed(
    const void* src_v, void* dst_v, int T, int64_t P, cudaStream_t stream) {
    if (T <= 0 || P <= 0) return;
    if (T == 1) {
        launch_copy_1d_typed<InT, OutT>(src_v, dst_v, P, stream);
        return;
    }
    const auto* src = static_cast<const InT*>(src_v);
    auto* dst = static_cast<OutT*>(dst_v);
    const unsigned int blocks_p = static_cast<unsigned int>((P + 31) / 32);

    if (T == 9) {
        nchw_to_taps_small_t_kernel<InT, OutT, 9, 9><<<blocks_p, 128, 0, stream>>>(src, dst, 9, P);
    } else if (T == 25) {
        nchw_to_taps_small_t_kernel<InT, OutT, 25, 25><<<blocks_p, 128, 0, stream>>>(src, dst, 25, P);
    } else if (T <= 16) {
        nchw_to_taps_small_t_kernel<InT, OutT, 16, 0><<<blocks_p, 128, 0, stream>>>(src, dst, T, P);
    } else if (T <= 32) {
        nchw_to_taps_small_t_kernel<InT, OutT, 32, 0><<<blocks_p, 128, 0, stream>>>(src, dst, T, P);
    } else if (T <= 49) {
        nchw_to_taps_small_t_kernel<InT, OutT, 49, 0><<<blocks_p, 128, 0, stream>>>(src, dst, T, P);
    } else {
        const unsigned int blocks_t = static_cast<unsigned int>((T + 31) / 32);
        nchw_to_taps_large_t_kernel<InT, OutT><<<dim3(blocks_p, blocks_t), dim3(32, 8), 0, stream>>>(
            src, dst, T, P);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, typename OutT>
inline void dispatch_patch_nchw_to_nhwc_typed(
    const void* src_v, void* dst_v, int no, int ci_g, int T, cudaStream_t stream) {
    if (no <= 0 || ci_g <= 0 || T <= 0) return;
    if (T == 1 || ci_g == 1) {
        launch_copy_1d_typed<InT, OutT>(
            src_v, dst_v, static_cast<int64_t>(no) * ci_g * T, stream);
        return;
    }
    const auto* src = static_cast<const InT*>(src_v);
    auto* dst = static_cast<OutT*>(dst_v);
    const unsigned int blocks_c = static_cast<unsigned int>((ci_g + 31) / 32);
    const unsigned int blocks_r = static_cast<unsigned int>(std::min(no, 32768));

    if (T == 9) {
        patch_nchw_to_nhwc_small_t_kernel<InT, OutT, 9, 9>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, 9);
    } else if (T == 25) {
        patch_nchw_to_nhwc_small_t_kernel<InT, OutT, 25, 25>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, 25);
    } else if (T <= 16) {
        patch_nchw_to_nhwc_small_t_kernel<InT, OutT, 16, 0>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, T);
    } else if (T <= 32) {
        patch_nchw_to_nhwc_small_t_kernel<InT, OutT, 32, 0>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, T);
    } else if (T <= 49) {
        patch_nchw_to_nhwc_small_t_kernel<InT, OutT, 49, 0>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, T);
    } else {
        const unsigned int blocks_t = static_cast<unsigned int>((T + 31) / 32);
        patch_nchw_to_nhwc_large_t_kernel<InT, OutT>
            <<<dim3(blocks_c, blocks_t, blocks_r), dim3(32, 8), 0, stream>>>(
                src, dst, no, ci_g, T);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename InT, typename OutT>
inline void dispatch_patch_nhwc_to_nchw_typed(
    const void* src_v, void* dst_v, int no, int ci_g, int T, cudaStream_t stream) {
    if (no <= 0 || ci_g <= 0 || T <= 0) return;
    if (T == 1 || ci_g == 1) {
        launch_copy_1d_typed<InT, OutT>(
            src_v, dst_v, static_cast<int64_t>(no) * ci_g * T, stream);
        return;
    }
    const auto* src = static_cast<const InT*>(src_v);
    auto* dst = static_cast<OutT*>(dst_v);
    const unsigned int blocks_c = static_cast<unsigned int>((ci_g + 31) / 32);
    const unsigned int blocks_r = static_cast<unsigned int>(std::min(no, 32768));

    if (T == 9) {
        patch_nhwc_to_nchw_small_t_kernel<InT, OutT, 9, 9>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, 9);
    } else if (T == 25) {
        patch_nhwc_to_nchw_small_t_kernel<InT, OutT, 25, 25>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, 25);
    } else if (T <= 16) {
        patch_nhwc_to_nchw_small_t_kernel<InT, OutT, 16, 0>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, T);
    } else if (T <= 32) {
        patch_nhwc_to_nchw_small_t_kernel<InT, OutT, 32, 0>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, T);
    } else if (T <= 49) {
        patch_nhwc_to_nchw_small_t_kernel<InT, OutT, 49, 0>
            <<<dim3(blocks_c, blocks_r), 128, 0, stream>>>(src, dst, no, ci_g, T);
    } else {
        const unsigned int blocks_t = static_cast<unsigned int>((T + 31) / 32);
        patch_nhwc_to_nchw_large_t_kernel<InT, OutT>
            <<<dim3(blocks_c, blocks_t, blocks_r), dim3(32, 8), 0, stream>>>(
                src, dst, no, ci_g, T);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace layout_detail

// =============================================================================
// Public Conv2d Layout & Fast Cast API
// =============================================================================

inline void launch_taps_to_nchw(
    const at::Tensor& w_taps,
    at::Tensor& w_nchw,
    int T,
    int no,
    int ni,
    cudaStream_t stream) {
    TORCH_CHECK(w_taps.is_cuda() && w_nchw.is_cuda() && w_taps.device() == w_nchw.device(),
                "launch_taps_to_nchw requires CUDA tensors on the same device");
    TORCH_CHECK(w_taps.is_contiguous() && w_nchw.is_contiguous(),
                "launch_taps_to_nchw requires contiguous tensors");
    const int64_t expected = static_cast<int64_t>(T) * no * ni;
    TORCH_CHECK(w_taps.numel() == expected && w_nchw.numel() == expected,
                "launch_taps_to_nchw numel mismatch");

    c10::cuda::CUDAGuard device_guard(w_taps.device());
    const int64_t P = static_cast<int64_t>(no) * ni;
    const auto in_dt = w_taps.scalar_type();
    const auto out_dt = w_nchw.scalar_type();

    if (in_dt == at::kFloat && out_dt == at::kFloat) {
        layout_detail::dispatch_taps_to_nchw_typed<float, float>(
            w_taps.data_ptr(), w_nchw.data_ptr(), T, P, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kBFloat16) {
        layout_detail::dispatch_taps_to_nchw_typed<uint16_t, uint16_t>(
            w_taps.data_ptr(), w_nchw.data_ptr(), T, P, stream);
    } else if (in_dt == at::kFloat && out_dt == at::kBFloat16) {
        layout_detail::dispatch_taps_to_nchw_typed<float, uint16_t>(
            w_taps.data_ptr(), w_nchw.data_ptr(), T, P, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kFloat) {
        layout_detail::dispatch_taps_to_nchw_typed<uint16_t, float>(
            w_taps.data_ptr(), w_nchw.data_ptr(), T, P, stream);
    } else {
        TORCH_CHECK(false, "launch_taps_to_nchw supports float32 and bfloat16 only");
    }
}

inline void launch_nchw_to_taps(
    const at::Tensor& dw_nchw,
    at::Tensor& dw_taps,
    int T,
    int no,
    int ni,
    cudaStream_t stream) {
    TORCH_CHECK(dw_nchw.is_cuda() && dw_taps.is_cuda() && dw_nchw.device() == dw_taps.device(),
                "launch_nchw_to_taps requires CUDA tensors on the same device");
    TORCH_CHECK(dw_nchw.is_contiguous() && dw_taps.is_contiguous(),
                "launch_nchw_to_taps requires contiguous tensors");
    const int64_t expected = static_cast<int64_t>(T) * no * ni;
    TORCH_CHECK(dw_nchw.numel() == expected && dw_taps.numel() == expected,
                "launch_nchw_to_taps numel mismatch");

    c10::cuda::CUDAGuard device_guard(dw_nchw.device());
    const int64_t P = static_cast<int64_t>(no) * ni;
    const auto in_dt = dw_nchw.scalar_type();
    const auto out_dt = dw_taps.scalar_type();

    if (in_dt == at::kFloat && out_dt == at::kFloat) {
        layout_detail::dispatch_nchw_to_taps_typed<float, float>(
            dw_nchw.data_ptr(), dw_taps.data_ptr(), T, P, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kBFloat16) {
        layout_detail::dispatch_nchw_to_taps_typed<uint16_t, uint16_t>(
            dw_nchw.data_ptr(), dw_taps.data_ptr(), T, P, stream);
    } else if (in_dt == at::kFloat && out_dt == at::kBFloat16) {
        layout_detail::dispatch_nchw_to_taps_typed<float, uint16_t>(
            dw_nchw.data_ptr(), dw_taps.data_ptr(), T, P, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kFloat) {
        layout_detail::dispatch_nchw_to_taps_typed<uint16_t, float>(
            dw_nchw.data_ptr(), dw_taps.data_ptr(), T, P, stream);
    } else {
        TORCH_CHECK(false, "launch_nchw_to_taps supports float32 and bfloat16 only");
    }
}

inline void launch_patch_nchw_to_nhwc(
    const at::Tensor& w_2d,
    at::Tensor& w_nhwc,
    int no,
    int ci_g,
    int T,
    cudaStream_t stream) {
    TORCH_CHECK(w_2d.is_cuda() && w_nhwc.is_cuda() && w_2d.device() == w_nhwc.device(),
                "launch_patch_nchw_to_nhwc requires CUDA tensors on the same device");
    TORCH_CHECK(w_2d.is_contiguous() && layout_detail::is_dense_nhwc_or_contig(w_nhwc),
                "launch_patch_nchw_to_nhwc requires contiguous w_2d and dense NCHW/NHWC w_nhwc");
    const int64_t expected = static_cast<int64_t>(no) * ci_g * T;
    TORCH_CHECK(w_2d.numel() == expected && w_nhwc.numel() == expected,
                "launch_patch_nchw_to_nhwc numel mismatch");

    c10::cuda::CUDAGuard device_guard(w_2d.device());
    const auto in_dt = w_2d.scalar_type();
    const auto out_dt = w_nhwc.scalar_type();

    if (in_dt == at::kFloat && out_dt == at::kFloat) {
        layout_detail::dispatch_patch_nchw_to_nhwc_typed<float, float>(
            w_2d.data_ptr(), w_nhwc.data_ptr(), no, ci_g, T, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kBFloat16) {
        layout_detail::dispatch_patch_nchw_to_nhwc_typed<uint16_t, uint16_t>(
            w_2d.data_ptr(), w_nhwc.data_ptr(), no, ci_g, T, stream);
    } else if (in_dt == at::kFloat && out_dt == at::kBFloat16) {
        layout_detail::dispatch_patch_nchw_to_nhwc_typed<float, uint16_t>(
            w_2d.data_ptr(), w_nhwc.data_ptr(), no, ci_g, T, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kFloat) {
        layout_detail::dispatch_patch_nchw_to_nhwc_typed<uint16_t, float>(
            w_2d.data_ptr(), w_nhwc.data_ptr(), no, ci_g, T, stream);
    } else {
        TORCH_CHECK(false, "launch_patch_nchw_to_nhwc supports float32 and bfloat16 only");
    }
}

inline void launch_patch_nhwc_to_nchw(
    const at::Tensor& dw_nhwc,
    at::Tensor& dw_2d,
    int no,
    int ci_g,
    int T,
    cudaStream_t stream) {
    TORCH_CHECK(dw_nhwc.is_cuda() && dw_2d.is_cuda() && dw_nhwc.device() == dw_2d.device(),
                "launch_patch_nhwc_to_nchw requires CUDA tensors on the same device");
    TORCH_CHECK(layout_detail::is_dense_nhwc_or_contig(dw_nhwc) && dw_2d.is_contiguous(),
                "launch_patch_nhwc_to_nchw requires dense NCHW/NHWC dw_nhwc and contiguous dw_2d");
    const int64_t expected = static_cast<int64_t>(no) * ci_g * T;
    TORCH_CHECK(dw_nhwc.numel() == expected && dw_2d.numel() == expected,
                "launch_patch_nhwc_to_nchw numel mismatch");

    c10::cuda::CUDAGuard device_guard(dw_nhwc.device());
    const auto in_dt = dw_nhwc.scalar_type();
    const auto out_dt = dw_2d.scalar_type();

    if (in_dt == at::kFloat && out_dt == at::kFloat) {
        layout_detail::dispatch_patch_nhwc_to_nchw_typed<float, float>(
            dw_nhwc.data_ptr(), dw_2d.data_ptr(), no, ci_g, T, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kBFloat16) {
        layout_detail::dispatch_patch_nhwc_to_nchw_typed<uint16_t, uint16_t>(
            dw_nhwc.data_ptr(), dw_2d.data_ptr(), no, ci_g, T, stream);
    } else if (in_dt == at::kFloat && out_dt == at::kBFloat16) {
        layout_detail::dispatch_patch_nhwc_to_nchw_typed<float, uint16_t>(
            dw_nhwc.data_ptr(), dw_2d.data_ptr(), no, ci_g, T, stream);
    } else if (in_dt == at::kBFloat16 && out_dt == at::kFloat) {
        layout_detail::dispatch_patch_nhwc_to_nchw_typed<uint16_t, float>(
            dw_nhwc.data_ptr(), dw_2d.data_ptr(), no, ci_g, T, stream);
    } else {
        TORCH_CHECK(false, "launch_patch_nhwc_to_nchw supports float32 and bfloat16 only");
    }
}

inline at::Tensor fast_cast_f32_to_bf16(const at::Tensor& src, cudaStream_t stream) {
    TORCH_CHECK(src.is_cuda(), "fast_cast_f32_to_bf16 requires a CUDA tensor");
    if (src.scalar_type() == at::kBFloat16) {
        return src;
    }
    TORCH_CHECK(src.scalar_type() == at::kFloat,
                "fast_cast_f32_to_bf16 requires float32 or bfloat16 input");

    c10::cuda::CUDAGuard device_guard(src.device());
    layout_detail::ScopedStreamBind stream_bind(src.device().index(), stream);

    const bool is_contig = src.is_contiguous();
    const bool is_nhwc = !is_contig && src.dim() == 4 &&
                         src.is_contiguous(at::MemoryFormat::ChannelsLast);
    if (!is_contig && !is_nhwc) {
        return src.to(at::kBFloat16, /*non_blocking=*/false, /*copy=*/false, at::MemoryFormat::Preserve);
    }

    at::Tensor dst = at::empty_strided(
        src.sizes(), src.strides(), src.options().dtype(at::kBFloat16));

    const int64_t numel = src.numel();
    if (numel == 0) {
        return dst;
    }

    const float* src_ptr = src.data_ptr<float>();
    auto* dst_ptr = reinterpret_cast<__nv_bfloat16*>(dst.data_ptr<at::BFloat16>());
    if ((reinterpret_cast<uintptr_t>(src_ptr) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_ptr) & 7u) != 0u) {
        return src.to(at::kBFloat16, /*non_blocking=*/false, /*copy=*/false, at::MemoryFormat::Preserve);
    }

    const int64_t vec_n = numel >> 2;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
    layout_detail::conv2d_fast_f32_to_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        src_ptr, dst_ptr, numel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}

inline at::Tensor fast_cast_bf16_to_f32(const at::Tensor& src, cudaStream_t stream) {
    TORCH_CHECK(src.is_cuda(), "fast_cast_bf16_to_f32 requires a CUDA tensor");
    if (src.scalar_type() == at::kFloat) {
        return src;
    }
    TORCH_CHECK(src.scalar_type() == at::kBFloat16,
                "fast_cast_bf16_to_f32 requires bfloat16 or float32 input");

    c10::cuda::CUDAGuard device_guard(src.device());
    layout_detail::ScopedStreamBind stream_bind(src.device().index(), stream);

    const bool is_contig = src.is_contiguous();
    const bool is_nhwc = !is_contig && src.dim() == 4 &&
                         src.is_contiguous(at::MemoryFormat::ChannelsLast);
    if (!is_contig && !is_nhwc) {
        return src.to(at::kFloat, /*non_blocking=*/false, /*copy=*/false, at::MemoryFormat::Preserve);
    }

    at::Tensor dst = at::empty_strided(
        src.sizes(), src.strides(), src.options().dtype(at::kFloat));

    const int64_t numel = src.numel();
    if (numel == 0) {
        return dst;
    }

    const auto* src_ptr = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
    float* dst_ptr = dst.data_ptr<float>();
    if ((reinterpret_cast<uintptr_t>(src_ptr) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_ptr) & 15u) != 0u) {
        return src.to(at::kFloat, /*non_blocking=*/false, /*copy=*/false, at::MemoryFormat::Preserve);
    }

    const int64_t vec_n = numel >> 2;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>(
        std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
    layout_detail::conv2d_fast_bf16_to_f32_kernel<<<blocks, kThreads, 0, stream>>>(
        src_ptr, dst_ptr, numel);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}

}  // namespace conv2d
}  // namespace split_fourier
}  // namespace torchcst
