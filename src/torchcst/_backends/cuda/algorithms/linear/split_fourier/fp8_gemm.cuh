#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "arch_traits.cuh"
#include "spectral_fast_gemm.cuh"

namespace torchcst {
namespace split_fourier {
namespace fp8_detail {

constexpr float kFp8E4M3Max = 448.0f;
constexpr float kFp8MinAmax = 1e-30f;

__device__ __forceinline__ void atomic_max_nonneg_float(float* addr, float val) {
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<int*>(addr), __float_as_int(val));
    }
}

__device__ __forceinline__ void compute_fp8_scales(
    float amax, float& inv_scale, float& scale) {
    if (!isfinite(amax)) {
        inv_scale = 1.0f;
        scale = 1.0f;
    } else if (amax > kFp8MinAmax) {
        inv_scale = kFp8E4M3Max / amax;
        scale = amax / kFp8E4M3Max;
    } else if (amax > 0.0f) {
        inv_scale = kFp8E4M3Max / kFp8MinAmax;
        scale = kFp8MinAmax / kFp8E4M3Max;
    } else {
        inv_scale = 0.0f;
        scale = 1.0f;
    }
}

__device__ __forceinline__ float load_scalar_f32(const float* p) {
    return __ldg(p);
}

__device__ __forceinline__ float load_scalar_f32(const __nv_bfloat16* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(__ldg(p));
#else
    (void)p;
    return 0.0f;
#endif
}

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t cvt_f32x4_to_e4m3x4(
    float v0, float v1, float v2, float v3, float inv_scale) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
        make_float2(v0 * inv_scale, v1 * inv_scale), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
        make_float2(v2 * inv_scale, v3 * inv_scale), __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

template <typename InT>
__global__ __launch_bounds__(256, 4) void amax_reduce_kernel(
    const InT* __restrict__ src, int64_t numel, float* __restrict__ amax_out) {
    float local_max = 0.0f;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
        const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
        if (aligned) {
            const int64_t vec_n = numel >> 3;
            const uint4* __restrict__ src8 = reinterpret_cast<const uint4*>(src);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 v = __ldg(src8 + i);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                local_max = fmaxf(local_max, fmaxf(fabsf(f0.x), fabsf(f0.y)));
                local_max = fmaxf(local_max, fmaxf(fabsf(f1.x), fabsf(f1.y)));
                local_max = fmaxf(local_max, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                local_max = fmaxf(local_max, fmaxf(fabsf(f3.x), fabsf(f3.y)));
#endif
            }
            if (blockIdx.x == 0) {
                const int64_t rem_base = vec_n << 3;
                for (int64_t i = rem_base + threadIdx.x; i < numel; i += blockDim.x) {
                    local_max = fmaxf(local_max, fabsf(load_scalar_f32(src + i)));
                }
            }
        } else {
            for (int64_t i = tid; i < numel; i += stride) {
                local_max = fmaxf(local_max, fabsf(load_scalar_f32(src + i)));
            }
        }
    } else {
        const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
        if (aligned) {
            const int64_t vec_n = numel >> 2;
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const float4 v = __ldg(src4 + i);
                local_max = fmaxf(local_max, fmaxf(fabsf(v.x), fabsf(v.y)));
                local_max = fmaxf(local_max, fmaxf(fabsf(v.z), fabsf(v.w)));
            }
            if (blockIdx.x == 0) {
                const int64_t rem_base = vec_n << 2;
                for (int64_t i = rem_base + threadIdx.x; i < numel; i += blockDim.x) {
                    local_max = fmaxf(local_max, fabsf(__ldg(src + i)));
                }
            }
        } else {
            for (int64_t i = tid; i < numel; i += stride) {
                local_max = fmaxf(local_max, fabsf(__ldg(src + i)));
            }
        }
    }

    // Warp reduction
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
    }

    __shared__ float warp_max[8];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        warp_max[warp_id] = local_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? warp_max[lane] : 0.0f;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
        }
        if (lane == 0) {
            atomic_max_nonneg_float(amax_out, val);
        }
    }
}

template <typename InT>
__global__ __launch_bounds__(256, 4) void quantize_fp8_kernel(
    const InT* __restrict__ src,
    uint8_t* __restrict__ dst,
    const float* __restrict__ amax_in,
    float* __restrict__ scale_out,
    int64_t numel) {
    float inv_scale = 0.0f;
    float scale = 1.0f;
    compute_fp8_scales(*amax_in, inv_scale, scale);

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *scale_out = scale;
    }

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
        // Vectorized 128-bit uint4 (8x BF16) load -> 64-bit uint2 (8x FP8) store.
        const bool aligned8 =
            ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
        if (aligned8) {
            const int64_t vec8_n = numel >> 3;
            const uint4* __restrict__ src8 = reinterpret_cast<const uint4*>(src);
            uint2* __restrict__ dst8 = reinterpret_cast<uint2*>(dst);
            for (int64_t i = tid; i < vec8_n; i += stride) {
                const uint4 v = __ldg(src8 + i);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                uint2 packed;
                packed.x = cvt_f32x4_to_e4m3x4(f0.x, f0.y, f1.x, f1.y, inv_scale);
                packed.y = cvt_f32x4_to_e4m3x4(f2.x, f2.y, f3.x, f3.y, inv_scale);
                dst8[i] = packed;
#else
                (void)v;
                (void)dst8;
#endif
            }
            if (blockIdx.x == 0) {
                const int64_t rem_base = vec8_n << 3;
                for (int64_t i = rem_base + threadIdx.x; i < numel; i += blockDim.x) {
                    dst[i] = cvt_f32_to_e4m3(load_scalar_f32(src + i) * inv_scale);
                }
            }
            return;
        }
        const bool aligned4 =
            ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
        if (aligned4) {
            const int64_t vec_n = numel >> 2;
            const uint2* __restrict__ src4 = reinterpret_cast<const uint2*>(src);
            uint32_t* __restrict__ dst4 = reinterpret_cast<uint32_t*>(dst);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint2 v = __ldg(src4 + i);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                dst4[i] = cvt_f32x4_to_e4m3x4(f0.x, f0.y, f1.x, f1.y, inv_scale);
#else
                (void)v;
                (void)dst4;
#endif
            }
            if (blockIdx.x == 0) {
                const int64_t rem_base = vec_n << 2;
                for (int64_t i = rem_base + threadIdx.x; i < numel; i += blockDim.x) {
                    dst[i] = cvt_f32_to_e4m3(load_scalar_f32(src + i) * inv_scale);
                }
            }
            return;
        }
    } else {
        const bool aligned =
            ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
        if (aligned) {
            const int64_t vec_n = numel >> 2;
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
            uint32_t* __restrict__ dst4 = reinterpret_cast<uint32_t*>(dst);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const float4 v = __ldg(src4 + i);
                dst4[i] = cvt_f32x4_to_e4m3x4(v.x, v.y, v.z, v.w, inv_scale);
            }
            if (blockIdx.x == 0) {
                const int64_t rem_base = vec_n << 2;
                for (int64_t i = rem_base + threadIdx.x; i < numel; i += blockDim.x) {
                    dst[i] = cvt_f32_to_e4m3(__ldg(src + i) * inv_scale);
                }
            }
            return;
        }
    }

    for (int64_t i = tid; i < numel; i += stride) {
        dst[i] = cvt_f32_to_e4m3(load_scalar_f32(src + i) * inv_scale);
    }
}

// 4x4 in-register byte matrix transpose using 8 __byte_perm instructions.
__device__ __forceinline__ void transpose_4x4_bytes(
    uint32_t r0,
    uint32_t r1,
    uint32_t r2,
    uint32_t r3,
    uint32_t& c0,
    uint32_t& c1,
    uint32_t& c2,
    uint32_t& c3) {
    const uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
    const uint32_t t1 = __byte_perm(r0, r1, 0x7362u);
    const uint32_t t2 = __byte_perm(r2, r3, 0x5140u);
    const uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
    c0 = __byte_perm(t0, t2, 0x5410u);
    c1 = __byte_perm(t0, t2, 0x7632u);
    c2 = __byte_perm(t1, t3, 0x5410u);
    c3 = __byte_perm(t1, t3, 0x7632u);
}

template <typename InT>
__device__ __forceinline__ uint32_t load_quantize_4_e4m3(
    const InT* row_ptr, int64_t c4, float inv_scale);

template <>
__device__ __forceinline__ uint32_t load_quantize_4_e4m3<__nv_bfloat16>(
    const __nv_bfloat16* row_ptr, int64_t c4, float inv_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(row_ptr) + c4);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    return cvt_f32x4_to_e4m3x4(f0.x, f0.y, f1.x, f1.y, inv_scale);
#else
    (void)row_ptr;
    (void)c4;
    (void)inv_scale;
    return 0u;
#endif
}

template <>
__device__ __forceinline__ uint32_t load_quantize_4_e4m3<float>(
    const float* row_ptr, int64_t c4, float inv_scale) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(row_ptr) + c4);
    return cvt_f32x4_to_e4m3x4(v.x, v.y, v.z, v.w, inv_scale);
}

// Vectorized 64x64 SMEM tile fused (optional row-major +) transposed E4M3 quantization:
//   src [R, C] (BF16/FP32) -> dst_col [C, R_pad] (E4M3) and optionally dst_row [R, C] (E4M3).
// Requires C % 4 == 0, R_pad % 4 == 0, and aligned pointers. Uses 64B/128B coalesced
// loads, 8-op __byte_perm 4x4 in-register transpose, and bank-conflict-free XOR SMEM.
template <typename InT, bool WriteRow>
__global__ __launch_bounds__(256, 4) void transpose_quantize_fp8_vec4_kernel(
    const InT* __restrict__ src,
    uint8_t* __restrict__ dst_row,
    uint8_t* __restrict__ dst_col,
    const float* __restrict__ amax_in,
    float* __restrict__ scale_out,
    int64_t R,
    int64_t C,
    int64_t R_pad) {
    float inv_scale = 0.0f;
    float scale = 1.0f;
    compute_fp8_scales(*amax_in, inv_scale, scale);

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        *scale_out = scale;
    }

    const int tx = threadIdx.x;  // 0..15 (4-byte columns)
    const int ty = threadIdx.y;  // 0..15 (4-row groups)
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * 64;
    const int64_t C4 = C >> 2;
    const int64_t R_pad4 = R_pad >> 2;
    const int64_t c4 = (c0 >> 2) + tx;

    uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
    if (c4 < C4) {
        const int64_t base_r = r0 + (ty << 2);
        if (base_r + 0 < R) {
            q0 = load_quantize_4_e4m3(src + (base_r + 0) * C, c4, inv_scale);
            if constexpr (WriteRow) {
                reinterpret_cast<uint32_t*>(dst_row)[(base_r + 0) * C4 + c4] = q0;
            }
        }
        if (base_r + 1 < R) {
            q1 = load_quantize_4_e4m3(src + (base_r + 1) * C, c4, inv_scale);
            if constexpr (WriteRow) {
                reinterpret_cast<uint32_t*>(dst_row)[(base_r + 1) * C4 + c4] = q1;
            }
        }
        if (base_r + 2 < R) {
            q2 = load_quantize_4_e4m3(src + (base_r + 2) * C, c4, inv_scale);
            if constexpr (WriteRow) {
                reinterpret_cast<uint32_t*>(dst_row)[(base_r + 2) * C4 + c4] = q2;
            }
        }
        if (base_r + 3 < R) {
            q3 = load_quantize_4_e4m3(src + (base_r + 3) * C, c4, inv_scale);
            if constexpr (WriteRow) {
                reinterpret_cast<uint32_t*>(dst_row)[(base_r + 3) * C4 + c4] = q3;
            }
        }
    }

    uint32_t t0, t1, t2, t3;
    transpose_4x4_bytes(q0, q1, q2, q3, t0, t1, t2, t3);

    __shared__ uint32_t sm[4][16][16];
    const int sw_w = ty ^ tx;
    sm[0][tx][sw_w] = t0;
    sm[1][tx][sw_w] = t1;
    sm[2][tx][sw_w] = t2;
    sm[3][tx][sw_w] = t3;
    __syncthreads();

    const int64_t dst_col4 = (r0 >> 2) + tx;
    if (dst_col4 < R_pad4) {
        uint32_t* dst_col_v = reinterpret_cast<uint32_t*>(dst_col);
        const int sw_r = tx ^ ty;
        const int64_t dst_row_base = c0 + (ty << 2);
        if (dst_row_base + 0 < C)
            dst_col_v[(dst_row_base + 0) * R_pad4 + dst_col4] = sm[0][ty][sw_r];
        if (dst_row_base + 1 < C)
            dst_col_v[(dst_row_base + 1) * R_pad4 + dst_col4] = sm[1][ty][sw_r];
        if (dst_row_base + 2 < C)
            dst_col_v[(dst_row_base + 2) * R_pad4 + dst_col4] = sm[2][ty][sw_r];
        if (dst_row_base + 3 < C)
            dst_col_v[(dst_row_base + 3) * R_pad4 + dst_col4] = sm[3][ty][sw_r];
    }
}

// Scalar 32x32 SMEM tile fallback for unaligned or non-multiple-of-4 dimensions.
template <typename InT, bool WriteRow>
__global__ __launch_bounds__(256, 4) void transpose_quantize_fp8_kernel(
    const InT* __restrict__ src,
    uint8_t* __restrict__ dst_row,
    uint8_t* __restrict__ dst_col,
    const float* __restrict__ amax_in,
    float* __restrict__ scale_out,
    int64_t R,
    int64_t C,
    int64_t R_pad) {
    float inv_scale = 0.0f;
    float scale = 1.0f;
    compute_fp8_scales(*amax_in, inv_scale, scale);

    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        *scale_out = scale;
    }

    __shared__ uint8_t tile[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * 32;

    const int64_t c_in = c0 + tx;
    if (c_in < C) {
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const int64_t r_in = r0 + ty + k;
            uint8_t q = 0u;
            if (r_in < R) {
                q = cvt_f32_to_e4m3(load_scalar_f32(src + r_in * C + c_in) * inv_scale);
                if constexpr (WriteRow) {
                    dst_row[r_in * C + c_in] = q;
                }
            }
            tile[ty + k][tx] = q;
        }
    }
    __syncthreads();

    const int64_t dst_col_idx = r0 + tx;
    if (dst_col_idx < R_pad) {
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const int64_t dst_row_idx = c0 + ty + k;
            if (dst_row_idx < C) {
                dst_col[dst_row_idx * R_pad + dst_col_idx] = tile[tx][ty + k];
            }
        }
    }
}

// Vectorized 64x64 SMEM tile FP8 transpose using 32-bit (uchar4) coalesced loads/stores
// + 8-op __byte_perm 4x4 in-register transpose + bank-conflict-free XOR SMEM.
__global__ __launch_bounds__(256, 4) void transpose_fp8_vec4_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t R,
    int64_t C,
    int64_t R_pad) {
    const int tx = threadIdx.x;  // 0..15
    const int ty = threadIdx.y;  // 0..15
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * 64;
    const int64_t C4 = C >> 2;
    const int64_t R_pad4 = R_pad >> 2;
    const int64_t c4 = (c0 >> 2) + tx;

    uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
    if (c4 < C4) {
        const uint32_t* src4 = reinterpret_cast<const uint32_t*>(src);
        const int64_t base_r = r0 + (ty << 2);
        if (base_r + 0 < R) q0 = __ldg(src4 + (base_r + 0) * C4 + c4);
        if (base_r + 1 < R) q1 = __ldg(src4 + (base_r + 1) * C4 + c4);
        if (base_r + 2 < R) q2 = __ldg(src4 + (base_r + 2) * C4 + c4);
        if (base_r + 3 < R) q3 = __ldg(src4 + (base_r + 3) * C4 + c4);
    }

    uint32_t t0, t1, t2, t3;
    transpose_4x4_bytes(q0, q1, q2, q3, t0, t1, t2, t3);

    __shared__ uint32_t sm[4][16][16];
    const int sw_w = ty ^ tx;
    sm[0][tx][sw_w] = t0;
    sm[1][tx][sw_w] = t1;
    sm[2][tx][sw_w] = t2;
    sm[3][tx][sw_w] = t3;
    __syncthreads();

    const int64_t dst_col4 = (r0 >> 2) + tx;
    if (dst_col4 < R_pad4) {
        uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst);
        const int sw_r = tx ^ ty;
        const int64_t dst_row_base = c0 + (ty << 2);
        if (dst_row_base + 0 < C) dst4[(dst_row_base + 0) * R_pad4 + dst_col4] = sm[0][ty][sw_r];
        if (dst_row_base + 1 < C) dst4[(dst_row_base + 1) * R_pad4 + dst_col4] = sm[1][ty][sw_r];
        if (dst_row_base + 2 < C) dst4[(dst_row_base + 2) * R_pad4 + dst_col4] = sm[2][ty][sw_r];
        if (dst_row_base + 3 < C) dst4[(dst_row_base + 3) * R_pad4 + dst_col4] = sm[3][ty][sw_r];
    }
}

// Scalar 32x32 SMEM tile fallback for non-multiple-of-4 dimensions.
__global__ __launch_bounds__(256, 4) void transpose_fp8_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int64_t R,
    int64_t C,
    int64_t R_pad) {
    __shared__ uint8_t tile[32][33];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t c0 = static_cast<int64_t>(blockIdx.x) * 32;
    const int64_t r0 = static_cast<int64_t>(blockIdx.y) * 32;

    const int64_t c_in = c0 + tx;
    if (c_in < C) {
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const int64_t r_in = r0 + ty + k;
            tile[ty + k][tx] = (r_in < R) ? __ldg(src + r_in * C + c_in) : 0u;
        }
    }
    __syncthreads();

    const int64_t dst_col = r0 + tx;
    if (dst_col < R_pad) {
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const int64_t dst_row = c0 + ty + k;
            if (dst_row < C) {
                dst[dst_row * R_pad + dst_col] = tile[tx][ty + k];
            }
        }
    }
}

inline void launch_amax(
    const at::Tensor& src, float* amax_ptr, cudaStream_t stream) {
    const int64_t numel = src.numel();
    C10_CUDA_CHECK(cudaMemsetAsync(amax_ptr, 0, sizeof(float), stream));
    if (numel == 0) {
        return;
    }
    constexpr int kThreads = 256;
    if (src.scalar_type() == at::kBFloat16) {
        const int64_t vec_n = std::max<int64_t>(1, (numel + 7) >> 3);
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 2048)));
        const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
        amax_reduce_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(ptr, numel, amax_ptr);
    } else if (src.scalar_type() == at::kFloat) {
        const int64_t vec_n = std::max<int64_t>(1, (numel + 3) >> 2);
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 2048)));
        amax_reduce_kernel<float><<<blocks, kThreads, 0, stream>>>(
            src.data_ptr<float>(), numel, amax_ptr);
    } else {
        TORCH_CHECK(false, "FP8 dynamic quantization requires float32 or bfloat16 input");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Dynamic per-tensor quantization: [R, C] -> ([R, C] float8_e4m3fn, [1] float32 scale).
inline std::pair<at::Tensor, at::Tensor> quantize_to_fp8(
    const at::Tensor& src, cudaStream_t stream) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous(),
                "quantize_to_fp8 requires contiguous CUDA tensor");
    auto fp8_out = at::empty(src.sizes(), src.options().dtype(at::kFloat8_e4m3fn));
    auto scale_buf = at::empty({2}, src.options().dtype(at::kFloat));
    // scale_buf[0] = inverse-dequant scale for cuBLASLt; scale_buf[1] = scratch amax.
    float* scale_ptr = scale_buf.data_ptr<float>();
    float* amax_ptr = scale_ptr + 1;

    launch_amax(src, amax_ptr, stream);

    const int64_t numel = src.numel();
    constexpr int kThreads = 256;
    auto* dst_ptr = reinterpret_cast<uint8_t*>(fp8_out.data_ptr());
    if (src.scalar_type() == at::kBFloat16) {
        const int64_t vec_n = std::max<int64_t>(1, (numel + 7) >> 3);
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
        const auto* src_ptr = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
        quantize_fp8_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            src_ptr, dst_ptr, amax_ptr, scale_ptr, numel);
    } else {
        const int64_t vec_n = std::max<int64_t>(1, (numel + 3) >> 2);
        const unsigned int blocks = static_cast<unsigned int>(
            std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
        quantize_fp8_kernel<float><<<blocks, kThreads, 0, stream>>>(
            src.data_ptr<float>(), dst_ptr, amax_ptr, scale_ptr, numel);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {std::move(fp8_out), scale_buf.narrow(0, 0, 1)};
}

template <bool WriteRow>
inline void launch_transpose_quantize_fp8_impl(
    const at::Tensor& src,
    uint8_t* dst_row_ptr,
    uint8_t* dst_col_ptr,
    const float* amax_ptr,
    float* scale_ptr,
    int64_t R,
    int64_t C,
    int64_t R_pad,
    cudaStream_t stream) {
    const bool is_bf16 = (src.scalar_type() == at::kBFloat16);
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src.data_ptr());
    const uintptr_t col_addr = reinterpret_cast<uintptr_t>(dst_col_ptr);
    const uintptr_t row_addr = reinterpret_cast<uintptr_t>(dst_row_ptr);
    const bool use_vec4 =
        ((C & 3) == 0) &&
        ((R_pad & 3) == 0) &&
        ((col_addr & 3u) == 0u) &&
        (!WriteRow || ((row_addr & 3u) == 0u)) &&
        (is_bf16 ? ((src_addr & 7u) == 0u) : ((src_addr & 15u) == 0u));

    if (use_vec4) {
        const dim3 block(16, 16);
        const dim3 grid(
            static_cast<unsigned int>(std::max<int64_t>(1, (C + 63) / 64)),
            static_cast<unsigned int>(std::max<int64_t>(1, (R_pad + 63) / 64)));
        if (is_bf16) {
            const auto* src_ptr =
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
            transpose_quantize_fp8_vec4_kernel<__nv_bfloat16, WriteRow><<<grid, block, 0, stream>>>(
                src_ptr, dst_row_ptr, dst_col_ptr, amax_ptr, scale_ptr, R, C, R_pad);
        } else {
            transpose_quantize_fp8_vec4_kernel<float, WriteRow><<<grid, block, 0, stream>>>(
                src.data_ptr<float>(), dst_row_ptr, dst_col_ptr, amax_ptr, scale_ptr, R, C, R_pad);
        }
    } else {
        const dim3 block(32, 8);
        const dim3 grid(
            static_cast<unsigned int>(std::max<int64_t>(1, (C + 31) / 32)),
            static_cast<unsigned int>(std::max<int64_t>(1, (R_pad + 31) / 32)));
        if (is_bf16) {
            const auto* src_ptr =
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
            transpose_quantize_fp8_kernel<__nv_bfloat16, WriteRow><<<grid, block, 0, stream>>>(
                src_ptr, dst_row_ptr, dst_col_ptr, amax_ptr, scale_ptr, R, C, R_pad);
        } else {
            transpose_quantize_fp8_kernel<float, WriteRow><<<grid, block, 0, stream>>>(
                src.data_ptr<float>(), dst_row_ptr, dst_col_ptr, amax_ptr, scale_ptr, R, C, R_pad);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Fused transpose + dynamic per-tensor quantization:
//   [R, C] (BF16/FP32) -> ([C, R_pad] float8_e4m3fn, [1] float32 scale).
inline std::pair<at::Tensor, at::Tensor> transpose_quantize_to_fp8(
    const at::Tensor& src, bool pad_cols_to_16, cudaStream_t stream) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous() && src.dim() == 2,
                "transpose_quantize_to_fp8 requires contiguous 2D CUDA tensor");
    const int64_t R = src.size(0);
    const int64_t C = src.size(1);
    const int64_t R_pad = pad_cols_to_16 ? (((R + 15) / 16) * 16) : R;

    auto fp8_out = at::empty({C, R_pad}, src.options().dtype(at::kFloat8_e4m3fn));
    auto scale_buf = at::empty({2}, src.options().dtype(at::kFloat));
    float* scale_ptr = scale_buf.data_ptr<float>();
    float* amax_ptr = scale_ptr + 1;

    launch_amax(src, amax_ptr, stream);
    launch_transpose_quantize_fp8_impl<false>(
        src,
        nullptr,
        reinterpret_cast<uint8_t*>(fp8_out.data_ptr()),
        amax_ptr,
        scale_ptr,
        R,
        C,
        R_pad,
        stream);
    return {std::move(fp8_out), scale_buf.narrow(0, 0, 1)};
}

// Single-pass fused dynamic per-tensor quantization producing BOTH:
//   - row-major [R, C] float8_e4m3fn
//   - transposed [C, R_pad] float8_e4m3fn (zero-padded in [R, R_pad))
//   - [1] float32 scale
// Reads src once after amax, eliminating a separate transpose_fp8 pass.
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> dual_quantize_and_transpose_fp8(
    const at::Tensor& src, bool pad_cols_to_16, cudaStream_t stream) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous() && src.dim() == 2,
                "dual_quantize_and_transpose_fp8 requires contiguous 2D CUDA tensor");
    const int64_t R = src.size(0);
    const int64_t C = src.size(1);
    const int64_t R_pad = pad_cols_to_16 ? (((R + 15) / 16) * 16) : R;

    auto fp8_row = at::empty({R, C}, src.options().dtype(at::kFloat8_e4m3fn));
    auto fp8_col = at::empty({C, R_pad}, src.options().dtype(at::kFloat8_e4m3fn));
    auto scale_buf = at::empty({2}, src.options().dtype(at::kFloat));
    float* scale_ptr = scale_buf.data_ptr<float>();
    float* amax_ptr = scale_ptr + 1;

    launch_amax(src, amax_ptr, stream);
    launch_transpose_quantize_fp8_impl<true>(
        src,
        reinterpret_cast<uint8_t*>(fp8_row.data_ptr()),
        reinterpret_cast<uint8_t*>(fp8_col.data_ptr()),
        amax_ptr,
        scale_ptr,
        R,
        C,
        R_pad,
        stream);
    return std::make_tuple(std::move(fp8_row), std::move(fp8_col), scale_buf.narrow(0, 0, 1));
}

// Coalesced transpose of an already-quantized FP8 matrix:
//   [R, C] -> [C, R_pad] (float8_e4m3fn), optionally zero-padding R to a multiple of 16.
inline at::Tensor transpose_fp8(
    const at::Tensor& src, bool pad_cols_to_16, cudaStream_t stream) {
    TORCH_CHECK(src.is_cuda() && src.is_contiguous() && src.dim() == 2 &&
                    src.scalar_type() == at::kFloat8_e4m3fn,
                "transpose_fp8 requires contiguous 2D float8_e4m3fn CUDA tensor");
    const int64_t R = src.size(0);
    const int64_t C = src.size(1);
    const int64_t R_pad = pad_cols_to_16 ? (((R + 15) / 16) * 16) : R;

    auto fp8_out = at::empty({C, R_pad}, src.options());
    if (C == 0 || R_pad == 0) {
        return fp8_out;
    }
    const auto* src_ptr = reinterpret_cast<const uint8_t*>(src.data_ptr());
    auto* dst_ptr = reinterpret_cast<uint8_t*>(fp8_out.data_ptr());
    const bool use_vec4 =
        ((C & 3) == 0) &&
        ((R_pad & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_ptr) & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_ptr) & 3u) == 0u);
    if (use_vec4) {
        const dim3 block(16, 16);
        const dim3 grid(
            static_cast<unsigned int>((C + 63) / 64),
            static_cast<unsigned int>((R_pad + 63) / 64));
        transpose_fp8_vec4_kernel<<<grid, block, 0, stream>>>(src_ptr, dst_ptr, R, C, R_pad);
    } else {
        const dim3 block(32, 8);
        const dim3 grid(
            static_cast<unsigned int>((C + 31) / 32),
            static_cast<unsigned int>((R_pad + 31) / 32));
        transpose_fp8_kernel<<<grid, block, 0, stream>>>(src_ptr, dst_ptr, R, C, R_pad);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return fp8_out;
}

// -----------------------------------------------------------------------------
// RAII guards and heuristic cache for CUDA-Graph-safe cublasLtMatmul FP8
// -----------------------------------------------------------------------------
struct ScopedMatmulDesc {
    cublasLtMatmulDesc_t desc = nullptr;
    ~ScopedMatmulDesc() {
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
};

struct ScopedMatrixLayout {
    cublasLtMatrixLayout_t layout = nullptr;
    ~ScopedMatrixLayout() {
        if (layout) cublasLtMatrixLayoutDestroy(layout);
    }
};

struct ScopedMatmulPref {
    cublasLtMatmulPreference_t pref = nullptr;
    ~ScopedMatmulPref() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
    }
};

struct Fp8AlgoKey {
    int dev_idx;
    int M;
    int N;
    int K;
    int out_type;
    size_t ws_bytes;

    bool operator==(const Fp8AlgoKey& o) const {
        return dev_idx == o.dev_idx && M == o.M && N == o.N && K == o.K &&
               out_type == o.out_type && ws_bytes == o.ws_bytes;
    }
};

struct Fp8AlgoKeyHash {
    size_t operator()(const Fp8AlgoKey& k) const {
        size_t h = static_cast<size_t>(k.dev_idx) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<size_t>(k.M) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.N) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.out_type) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= k.ws_bytes + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedFp8Plan {
    cublasLtMatmulAlgo_t algo{};
    int8_t fast_accum = 0;
    cudaDataType_t c_type = CUDA_R_32F;
    cublasLtMatrixLayout_t layout_a = nullptr;
    cublasLtMatrixLayout_t layout_b = nullptr;
    cublasLtMatrixLayout_t layout_c = nullptr;
    cublasLtMatrixLayout_t layout_d = nullptr;
};

struct GlobalFp8PlanCache {
    std::mutex mu;
    std::unordered_map<Fp8AlgoKey, std::unique_ptr<CachedFp8Plan>, Fp8AlgoKeyHash> entries;
};

inline GlobalFp8PlanCache& global_fp8_plan_cache() {
    // Heap-allocated once so cuBLASLt layout handles are never destroyed after driver teardown.
    static GlobalFp8PlanCache* cache = new GlobalFp8PlanCache();
    return *cache;
}

// Per-thread lock-free L1 cache of immutable CachedFp8Plan* + 2 reusable matmul descriptors
// (one per fast_accum in {0, 1}), avoiding per-GEMM descriptor/layout create & destroy calls.
struct TlsFp8Cache {
    static constexpr size_t kSlots = 64;
    struct Slot {
        bool valid = false;
        Fp8AlgoKey key{};
        const CachedFp8Plan* plan = nullptr;
    };
    Slot slots[kSlots]{};
    cublasLtMatmulDesc_t desc_fa[2] = {nullptr, nullptr};

    cublasLtMatmulDesc_t get_desc(int8_t fast_accum) {
        const int idx = fast_accum ? 1 : 0;
        if (desc_fa[idx] == nullptr) {
            cublasLtMatmulDesc_t d = nullptr;
            TORCH_CHECK(
                cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
                    CUBLAS_STATUS_SUCCESS,
                "cublasLtMatmulDescCreate failed");
            const cublasOperation_t op_t = CUBLAS_OP_T;
            const cublasOperation_t op_n = CUBLAS_OP_N;
            const int8_t fa = static_cast<int8_t>(idx);
            TORCH_CHECK(
                cublasLtMatmulDescSetAttribute(
                    d, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) ==
                    CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(
                    d, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) ==
                    CUBLAS_STATUS_SUCCESS &&
                cublasLtMatmulDescSetAttribute(
                    d, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa)) ==
                    CUBLAS_STATUS_SUCCESS,
                "cublasLtMatmulDescSetAttribute failed");
            desc_fa[idx] = d;
        }
        return desc_fa[idx];
    }
};

inline TlsFp8Cache& tls_fp8_cache() {
    thread_local TlsFp8Cache* cache = new TlsFp8Cache();
    return *cache;
}

inline const CachedFp8Plan* select_fp8_plan(
    cublasLtHandle_t handle,
    int dev_idx,
    int M,
    int N,
    int K,
    cudaDataType_t d_type,
    size_t ws_bytes,
    const void* scale_a_col,
    const void* scale_b_col) {
    const Fp8AlgoKey key{dev_idx, M, N, K, static_cast<int>(d_type), ws_bytes};
    TlsFp8Cache& tls = tls_fp8_cache();
    const size_t slot_idx = Fp8AlgoKeyHash{}(key) & (TlsFp8Cache::kSlots - 1);
    if (tls.slots[slot_idx].valid && tls.slots[slot_idx].key == key) {
        return tls.slots[slot_idx].plan;
    }

    GlobalFp8PlanCache& gcache = global_fp8_plan_cache();
    {
        std::lock_guard<std::mutex> lock(gcache.mu);
        auto it = gcache.entries.find(key);
        if (it != gcache.entries.end()) {
            const CachedFp8Plan* plan = it->second.get();
            tls.slots[slot_idx] = TlsFp8Cache::Slot{true, key, plan};
            return plan;
        }
    }

    ScopedMatrixLayout layout_a, layout_b, layout_d;
    // Column-major TN: D_col[N, M] = (B_col[K, N])^T @ A_col[K, M]
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&layout_a.layout, CUDA_R_8F_E4M3, K, N, K) == CUBLAS_STATUS_SUCCESS,
                "cublasLtMatrixLayoutCreate(A) failed");
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&layout_b.layout, CUDA_R_8F_E4M3, K, M, K) == CUBLAS_STATUS_SUCCESS,
                "cublasLtMatrixLayoutCreate(B) failed");
    TORCH_CHECK(cublasLtMatrixLayoutCreate(&layout_d.layout, d_type, N, M, N) == CUBLAS_STATUS_SUCCESS,
                "cublasLtMatrixLayoutCreate(D) failed");

    ScopedMatmulPref pref;
    TORCH_CHECK(cublasLtMatmulPreferenceCreate(&pref.pref) == CUBLAS_STATUS_SUCCESS,
                "cublasLtMatmulPreferenceCreate failed");
    TORCH_CHECK(
        cublasLtMatmulPreferenceSetAttribute(
            pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) ==
            CUBLAS_STATUS_SUCCESS,
        "cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE_BYTES) failed");

    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;

    // On Blackwell (SM >= 10.0), Tensor Cores accumulate natively in FP32 (TMEM/accum)
    // so try fast_accum=0 first; on Ada/Hopper (SM < 10.0) try fast_accum=1 first.
    const int sm = current_sm_arch(dev_idx);
    const int8_t first_fa = (sm >= 1000) ? 0 : 1;
    const int8_t second_fa = (sm >= 1000) ? 1 : 0;
    struct Candidate {
        int8_t fast_accum;
        cudaDataType_t c_type;
    };
    Candidate candidates[4] = {
        {first_fa, d_type},
        {second_fa, d_type},
        {first_fa, CUDA_R_16BF},
        {second_fa, CUDA_R_16BF},
    };
    const int num_candidates = (d_type == CUDA_R_32F) ? 4 : 2;

    auto plan_ptr = std::make_unique<CachedFp8Plan>();
    ScopedMatrixLayout chosen_layout_c;
    bool found = false;
    for (int ci = 0; ci < num_candidates && !found; ++ci) {
        ScopedMatmulDesc desc;
        if (cublasLtMatmulDescCreate(&desc.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
            CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
        int8_t fa = candidates[ci].fast_accum;
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_col, sizeof(scale_a_col));
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_col, sizeof(scale_b_col));

        ScopedMatrixLayout layout_c;
        if (cublasLtMatrixLayoutCreate(
                &layout_c.layout, candidates[ci].c_type, N, M, N) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }

        constexpr int kRequestedAlgos = 8;
        cublasLtMatmulHeuristicResult_t results[kRequestedAlgos]{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            handle,
            desc.desc,
            layout_a.layout,
            layout_b.layout,
            layout_c.layout,
            layout_d.layout,
            pref.pref,
            kRequestedAlgos,
            results,
            &returned);
        if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
            for (int ri = 0; ri < returned; ++ri) {
                if (results[ri].state == CUBLAS_STATUS_SUCCESS &&
                    results[ri].workspaceSize <= ws_bytes) {
                    plan_ptr->algo = results[ri].algo;
                    plan_ptr->fast_accum = fa;
                    plan_ptr->c_type = candidates[ci].c_type;
                    chosen_layout_c.layout = layout_c.layout;
                    layout_c.layout = nullptr;
                    found = true;
                    break;
                }
            }
        }
    }

    TORCH_CHECK(
        found,
        "cublasLtMatmulAlgoGetHeuristic found no FP8 E4M3 algorithm for (M=",
        M,
        ", N=",
        N,
        ", K=",
        K,
        ", d_type=",
        static_cast<int>(d_type),
        ", ws=",
        ws_bytes,
        ")");

    plan_ptr->layout_a = layout_a.layout;
    plan_ptr->layout_b = layout_b.layout;
    plan_ptr->layout_c = chosen_layout_c.layout;
    plan_ptr->layout_d = layout_d.layout;
    layout_a.layout = nullptr;
    layout_b.layout = nullptr;
    chosen_layout_c.layout = nullptr;
    layout_d.layout = nullptr;

    const CachedFp8Plan* result_plan = nullptr;
    {
        std::lock_guard<std::mutex> lock(gcache.mu);
        auto [it, inserted] = gcache.entries.try_emplace(key, std::move(plan_ptr));
        if (!inserted && plan_ptr) {
            if (plan_ptr->layout_a) cublasLtMatrixLayoutDestroy(plan_ptr->layout_a);
            if (plan_ptr->layout_b) cublasLtMatrixLayoutDestroy(plan_ptr->layout_b);
            if (plan_ptr->layout_c) cublasLtMatrixLayoutDestroy(plan_ptr->layout_c);
            if (plan_ptr->layout_d) cublasLtMatrixLayoutDestroy(plan_ptr->layout_d);
        }
        result_plan = it->second.get();
    }
    tls.slots[slot_idx] = TlsFp8Cache::Slot{true, key, result_plan};
    return result_plan;
}

// Compute row-major D [M, N] = A_fp8 [M, K] @ B_fp8 [N, K]^T using FP8 E4M3
// Tensor Cores with dynamic device-resident FP32 scales (100% CUDA Graph safe).
// A_fp8 and B_fp8 must be contiguous 2D float8_e4m3fn tensors with N % 16 == 0
// and K % 16 == 0. Non-16-multiple M is transparently zero-padded to M_pad and
// narrowed back to [M, N] with zero copy.
inline at::Tensor cublaslt_fp8_gemm(
    const at::Tensor& a_fp8,
    const at::Tensor& b_fp8,
    const at::Tensor& a_scale,
    const at::Tensor& b_scale,
    c10::ScalarType out_dtype,
    cudaStream_t stream) {
    TORCH_CHECK(a_fp8.is_cuda() && a_fp8.is_contiguous() && a_fp8.dim() == 2 &&
                    a_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "cublaslt_fp8_gemm requires contiguous 2D float8_e4m3fn A");
    TORCH_CHECK(b_fp8.is_cuda() && b_fp8.is_contiguous() && b_fp8.dim() == 2 &&
                    b_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "cublaslt_fp8_gemm requires contiguous 2D float8_e4m3fn B");
    TORCH_CHECK(a_fp8.size(1) == b_fp8.size(1),
                "cublaslt_fp8_gemm K dimension mismatch");
    TORCH_CHECK(out_dtype == at::kFloat || out_dtype == at::kBFloat16,
                "cublaslt_fp8_gemm supports float32 or bfloat16 output");

    const int64_t M_orig = a_fp8.size(0);
    const int64_t N = b_fp8.size(0);
    const int64_t K = a_fp8.size(1);
    if (M_orig == 0 || N == 0) {
        return at::empty({M_orig, N}, a_fp8.options().dtype(out_dtype));
    }
    if (K == 0) {
        return at::zeros({M_orig, N}, a_fp8.options().dtype(out_dtype));
    }
    TORCH_CHECK((N % 16) == 0 && (K % 16) == 0,
                "cublaslt_fp8_gemm requires N and K divisible by 16, got N=",
                N,
                ", K=",
                K);

    // Ensure M is a multiple of 16 so cuBLASLt FP8 heuristics always succeed
    // even for small unit-test batch sizes (B=1, 4, 7, ...). Zero overhead for
    // real training batches where B % 16 == 0.
    const int64_t M_pad = ((M_orig + 15) / 16) * 16;
    at::Tensor a_padded;
    const at::Tensor* a_use = &a_fp8;
    if (M_pad != M_orig) {
        a_padded = at::empty({M_pad, K}, a_fp8.options());
        C10_CUDA_CHECK(cudaMemcpyAsync(
            a_padded.data_ptr(),
            a_fp8.data_ptr(),
            static_cast<size_t>(M_orig) * static_cast<size_t>(K),
            cudaMemcpyDeviceToDevice,
            stream));
        C10_CUDA_CHECK(cudaMemsetAsync(
            reinterpret_cast<uint8_t*>(a_padded.data_ptr()) + M_orig * K,
            0,
            static_cast<size_t>(M_pad - M_orig) * static_cast<size_t>(K),
            stream));
        a_use = &a_padded;
    }

    const int M = static_cast<int>(M_pad);
    const int Ni = static_cast<int>(N);
    const int Ki = static_cast<int>(K);
    const c10::DeviceIndex dev_idx = a_fp8.device().index();
    const cudaDataType_t d_type = (out_dtype == at::kBFloat16) ? CUDA_R_16BF : CUDA_R_32F;

    spectral_fast_detail::ScopedStreamBind bind(dev_idx, stream);
    cublasLtHandle_t handle = at::cuda::getCurrentCUDABlasLtHandle();

    const int sm = current_sm_arch(dev_idx);
    const size_t min_ws = (sm >= 1000) ? (64ULL * 1024ULL * 1024ULL)
                        : (sm >= 900)  ? (32ULL * 1024ULL * 1024ULL)
                                       : (4ULL * 1024ULL * 1024ULL);
    void* ws_ptr = at::cuda::getCUDABlasLtWorkspace();
    size_t ws_bytes = at::cuda::getCUDABlasLtWorkspaceSize();
    at::Tensor ws_fallback;
    if (ws_ptr == nullptr || ws_bytes < min_ws) {
        ws_fallback = at::empty({static_cast<int64_t>(min_ws)}, a_fp8.options().dtype(at::kByte));
        ws_ptr = ws_fallback.data_ptr();
        ws_bytes = min_ws;
    }

    const void* scale_a_col = b_scale.data_ptr<float>();
    const void* scale_b_col = a_scale.data_ptr<float>();
    const CachedFp8Plan* plan = select_fp8_plan(
        handle, dev_idx, M, Ni, Ki, d_type, ws_bytes, scale_a_col, scale_b_col);

    cublasLtMatmulDesc_t desc = tls_fp8_cache().get_desc(plan->fast_accum);
    TORCH_CHECK(
        cublasLtMatmulDescSetAttribute(
            desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_col, sizeof(scale_a_col)) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(
            desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_col, sizeof(scale_b_col)) ==
            CUBLAS_STATUS_SUCCESS,
        "cublasLtMatmulDescSetAttribute(SCALE_POINTER) failed");

    at::Tensor out = at::empty({M_pad, N}, a_fp8.options().dtype(out_dtype));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    void* d_ptr = out.data_ptr();
    const void* c_ptr = (plan->c_type == d_type) ? d_ptr : nullptr;

    cublasStatus_t status = cublasLtMatmul(
        handle,
        desc,
        &alpha,
        b_fp8.data_ptr(),
        plan->layout_a,
        a_use->data_ptr(),
        plan->layout_b,
        &beta,
        c_ptr,
        plan->layout_c,
        d_ptr,
        plan->layout_d,
        &plan->algo,
        ws_ptr,
        ws_bytes,
        stream);
    TORCH_CHECK(
        status == CUBLAS_STATUS_SUCCESS,
        "cublasLtMatmul FP8 failed with status ",
        static_cast<int>(status),
        " (M=",
        M,
        ", N=",
        Ni,
        ", K=",
        Ki,
        ", d_type=",
        static_cast<int>(d_type),
        ", fast_accum=",
        static_cast<int>(plan->fast_accum),
        ")");

    if (M_pad != M_orig) {
        return out.narrow(0, 0, M_orig);
    }
    return out;
}

}  // namespace fp8_detail

using fp8_detail::cublaslt_fp8_gemm;
using fp8_detail::dual_quantize_and_transpose_fp8;
using fp8_detail::quantize_to_fp8;
using fp8_detail::transpose_fp8;
using fp8_detail::transpose_quantize_to_fp8;

}  // namespace split_fourier
}  // namespace torchcst
