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
#include <mutex>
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
    const int64_t vec_n = numel >> 2;
    const bool aligned_dst = ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);

    if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
        const bool aligned = aligned_dst && ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u);
        if (aligned) {
            const uint2* __restrict__ src4 = reinterpret_cast<const uint2*>(src);
            uint32_t* __restrict__ dst4 = reinterpret_cast<uint32_t*>(dst);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint2 v = __ldg(src4 + i);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                dst4[i] = cvt_f32x4_to_e4m3x4(f0.x, f0.y, f1.x, f1.y, inv_scale);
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
        const bool aligned = aligned_dst && ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
        if (aligned) {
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

// Coalesced 32x32 SMEM tile fused transpose + E4M3 quantization:
//   src [R, C] (BF16 or FP32) -> dst [C, R_pad] (E4M3), zero-filling [R, R_pad).
template <typename InT>
__global__ __launch_bounds__(256, 4) void transpose_quantize_fp8_kernel(
    const InT* __restrict__ src,
    uint8_t* __restrict__ dst,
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
            }
            tile[ty + k][tx] = q;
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

// Coalesced 32x32 SMEM tile 1-byte transpose for already-quantized FP8 tensors:
//   src [R, C] (E4M3) -> dst [C, R_pad] (E4M3), zero-filling [R, R_pad).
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
    const int64_t vec_n = std::max<int64_t>(1, (numel + 3) >> 2);
    const unsigned int blocks = static_cast<unsigned int>(
        std::max<int64_t>(1, std::min<int64_t>((vec_n + kThreads - 1) / kThreads, 4096)));
    auto* dst_ptr = reinterpret_cast<uint8_t*>(fp8_out.data_ptr());
    if (src.scalar_type() == at::kBFloat16) {
        const auto* src_ptr = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
        quantize_fp8_kernel<__nv_bfloat16><<<blocks, kThreads, 0, stream>>>(
            src_ptr, dst_ptr, amax_ptr, scale_ptr, numel);
    } else {
        quantize_fp8_kernel<float><<<blocks, kThreads, 0, stream>>>(
            src.data_ptr<float>(), dst_ptr, amax_ptr, scale_ptr, numel);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {std::move(fp8_out), scale_buf.narrow(0, 0, 1)};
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

    const dim3 block(32, 8);
    const dim3 grid(
        static_cast<unsigned int>(std::max<int64_t>(1, (C + 31) / 32)),
        static_cast<unsigned int>(std::max<int64_t>(1, (R_pad + 31) / 32)));
    auto* dst_ptr = reinterpret_cast<uint8_t*>(fp8_out.data_ptr());
    if (src.scalar_type() == at::kBFloat16) {
        const auto* src_ptr = reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>());
        transpose_quantize_fp8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            src_ptr, dst_ptr, amax_ptr, scale_ptr, R, C, R_pad);
    } else {
        transpose_quantize_fp8_kernel<float><<<grid, block, 0, stream>>>(
            src.data_ptr<float>(), dst_ptr, amax_ptr, scale_ptr, R, C, R_pad);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {std::move(fp8_out), scale_buf.narrow(0, 0, 1)};
}

// Pure 1-byte coalesced transpose of an already-quantized FP8 matrix:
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
    const dim3 block(32, 8);
    const dim3 grid(
        static_cast<unsigned int>((C + 31) / 32),
        static_cast<unsigned int>((R_pad + 31) / 32));
    transpose_fp8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src.data_ptr()),
        reinterpret_cast<uint8_t*>(fp8_out.data_ptr()),
        R,
        C,
        R_pad);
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

struct CachedFp8Algo {
    cublasLtMatmulAlgo_t algo{};
    int8_t fast_accum = 1;
    cudaDataType_t c_type = CUDA_R_32F;
};

inline std::unordered_map<Fp8AlgoKey, CachedFp8Algo, Fp8AlgoKeyHash>& algo_cache() {
    static std::unordered_map<Fp8AlgoKey, CachedFp8Algo, Fp8AlgoKeyHash> cache;
    return cache;
}

inline std::mutex& algo_cache_mutex() {
    static std::mutex m;
    return m;
}

inline CachedFp8Algo select_fp8_algo(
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
    {
        std::lock_guard<std::mutex> lock(algo_cache_mutex());
        auto it = algo_cache().find(key);
        if (it != algo_cache().end()) {
            return it->second;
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

    // Try fast_accum=1 first (peak Ada/Hopper/Blackwell FP8 Tensor Core throughput),
    // falling back to fast_accum=0, and for FP32 D also testing BF16 C (with beta=0).
    struct Candidate {
        int8_t fast_accum;
        cudaDataType_t c_type;
    };
    Candidate candidates[4] = {
        {1, d_type},
        {0, d_type},
        {1, CUDA_R_16BF},
        {0, CUDA_R_16BF},
    };
    const int num_candidates = (d_type == CUDA_R_32F) ? 4 : 2;

    CachedFp8Algo chosen{};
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

        cublasLtMatmulHeuristicResult_t result{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            handle,
            desc.desc,
            layout_a.layout,
            layout_b.layout,
            layout_c.layout,
            layout_d.layout,
            pref.pref,
            1,
            &result,
            &returned);
        if (st == CUBLAS_STATUS_SUCCESS && returned > 0 && result.state == CUBLAS_STATUS_SUCCESS) {
            chosen.algo = result.algo;
            chosen.fast_accum = fa;
            chosen.c_type = candidates[ci].c_type;
            found = true;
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

    {
        std::lock_guard<std::mutex> lock(algo_cache_mutex());
        algo_cache().emplace(key, chosen);
    }
    return chosen;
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

    const size_t min_ws =
        (current_sm_arch(dev_idx) >= 900) ? (32ULL * 1024ULL * 1024ULL) : (4ULL * 1024ULL * 1024ULL);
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
    const CachedFp8Algo chosen = select_fp8_algo(
        handle, dev_idx, M, Ni, Ki, d_type, ws_bytes, scale_a_col, scale_b_col);

    ScopedMatmulDesc desc;
    TORCH_CHECK(
        cublasLtMatmulDescCreate(&desc.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) ==
            CUBLAS_STATUS_SUCCESS,
        "cublasLtMatmulDescCreate failed");
    const cublasOperation_t op_t = CUBLAS_OP_T;
    const cublasOperation_t op_n = CUBLAS_OP_N;
    TORCH_CHECK(
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &chosen.fast_accum, sizeof(chosen.fast_accum)) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_col, sizeof(scale_a_col)) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulDescSetAttribute(
            desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_col, sizeof(scale_b_col)) ==
            CUBLAS_STATUS_SUCCESS,
        "cublasLtMatmulDescSetAttribute failed");

    ScopedMatrixLayout layout_a, layout_b, layout_c, layout_d;
    TORCH_CHECK(
        cublasLtMatrixLayoutCreate(&layout_a.layout, CUDA_R_8F_E4M3, Ki, Ni, Ki) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layout_b.layout, CUDA_R_8F_E4M3, Ki, M, Ki) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layout_c.layout, chosen.c_type, Ni, M, Ni) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layout_d.layout, d_type, Ni, M, Ni) ==
            CUBLAS_STATUS_SUCCESS,
        "cublasLtMatrixLayoutCreate failed");

    at::Tensor out = at::empty({M_pad, N}, a_fp8.options().dtype(out_dtype));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    void* d_ptr = out.data_ptr();
    const void* c_ptr = (chosen.c_type == d_type) ? d_ptr : nullptr;

    cublasStatus_t status = cublasLtMatmul(
        handle,
        desc.desc,
        &alpha,
        b_fp8.data_ptr(),
        layout_a.layout,
        a_use->data_ptr(),
        layout_b.layout,
        &beta,
        c_ptr,
        layout_c.layout,
        d_ptr,
        layout_d.layout,
        &chosen.algo,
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
        static_cast<int>(chosen.fast_accum),
        ")");

    if (M_pad != M_orig) {
        return out.narrow(0, 0, M_orig);
    }
    return out;
}

}  // namespace fp8_detail

using fp8_detail::cublaslt_fp8_gemm;
using fp8_detail::quantize_to_fp8;
using fp8_detail::transpose_fp8;
using fp8_detail::transpose_quantize_to_fp8;

}  // namespace split_fourier
}  // namespace torchcst
