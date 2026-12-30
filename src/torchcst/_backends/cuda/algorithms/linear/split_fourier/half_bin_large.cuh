#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include "arch_traits.cuh"

namespace torchcst::split_fourier::detail::large_hb {

using Z = float2;

__device__ __forceinline__ Z add(Z a, Z b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ Z sub(Z a, Z b) { return {a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ Z mul(Z a, Z b) {
    return {fmaf(-a.y, b.y, a.x * b.x), fmaf(a.y, b.x, a.x * b.y)};
}
template <int Sign> __device__ __forceinline__ Z rotate(Z a) { return {-Sign * a.y, Sign * a.x}; }
template <int Sign> __device__ __forceinline__ Z tw(Z a, Z w) { return mul(a, {w.x, Sign * w.y}); }

template <int S> __device__ __forceinline__ Z w16(Z v, int j) {
    constexpr float h = 0.7071067811865475244f;
    constexpr float c = 0.9238795325112867561f, s = 0.3826834323650897717f;
    switch (j) {
        case 0: return v;
        case 1: return mul(v, {c, S * s});
        case 2: return {h * (v.x - S * v.y), h * (S * v.x + v.y)};
        case 3: return mul(v, {s, S * c});
        case 4: return rotate<S>(v);
        case 5: return mul(v, {-s, S * c});
        case 6: return {-h * (v.x + S * v.y), h * (S * v.x - v.y)};
        default: return mul(v, {-c, S * s});
    }
}

template <int N, int S> __device__ __forceinline__ void small(Z* x) {
    if constexpr (N == 2) {
        const Z a = x[0], b = x[1];
        x[0] = add(a, b);
        x[1] = sub(a, b);
    } else if constexpr (N == 3) {
        constexpr float h = 0.8660254037844386468f;
        const Z u = add(x[1], x[2]), v = rotate<S>(sub(x[1], x[2]));
        const Z a = {fmaf(-0.5f, u.x, x[0].x), fmaf(-0.5f, u.y, x[0].y)};
        x[0] = add(x[0], u);
        x[1] = {fmaf(h, v.x, a.x), fmaf(h, v.y, a.y)};
        x[2] = {fmaf(-h, v.x, a.x), fmaf(-h, v.y, a.y)};
    } else if constexpr (N == 6) {
        Z e[3] = {x[0], x[2], x[4]};
        Z o[3] = {x[1], x[3], x[5]};
        small<3, S>(e);
        small<3, S>(o);
        constexpr float h = 0.8660254037844386468f;
        const Z y0 = o[0];
        const Z y1 = mul(o[1], {0.5f, S * h});
        const Z y2 = mul(o[2], {-0.5f, S * h});
        x[0] = add(e[0], y0); x[3] = sub(e[0], y0);
        x[1] = add(e[1], y1); x[4] = sub(e[1], y1);
        x[2] = add(e[2], y2); x[5] = sub(e[2], y2);
    } else if constexpr (N == 12) {
        Z t0[3] = {x[0], x[4], x[8]};
        Z t1[3] = {x[1], x[5], x[9]};
        Z t2[3] = {x[2], x[6], x[10]};
        Z t3[3] = {x[3], x[7], x[11]};
        small<3, S>(t0); small<3, S>(t1); small<3, S>(t2); small<3, S>(t3);
        constexpr float h = 0.8660254037844386468f;
        const Z w12[7] = {
            {1.0f, 0.0f}, {h, S * 0.5f}, {0.5f, S * h}, {0.0f, static_cast<float>(S)},
            {-0.5f, S * h}, {-h, S * 0.5f}, {-1.0f, 0.0f}
        };
#pragma unroll
        for (int f = 0; f < 3; ++f) {
            Z v[4] = {t0[f], mul(t1[f], w12[f]), mul(t2[f], w12[2 * f]), mul(t3[f], w12[3 * f])};
            small<4, S>(v);
            x[f]     = v[0];
            x[f + 3] = v[1];
            x[f + 6] = v[2];
            x[f + 9] = v[3];
        }
    } else if constexpr (N == 24) {
        Z e[12], o[12];
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            e[j] = x[2 * j];
            o[j] = x[2 * j + 1];
        }
        small<12, S>(e);
        small<12, S>(o);
        constexpr float c15 = 0.9659258262890683122f;
        constexpr float s15 = 0.2588190451025207623f;
        constexpr float h = 0.8660254037844386468f;
        constexpr float q = 0.7071067811865475244f;
        const Z w24[12] = {
            {1.0f, 0.0f},  {c15, S * s15},   {h, S * 0.5f},    {q, S * q},
            {0.5f, S * h}, {s15, S * c15},   {0.0f, static_cast<float>(S)}, {-s15, S * c15},
            {-0.5f, S * h}, {-q, S * q},     {-h, S * 0.5f},   {-c15, S * s15},
        };
#pragma unroll
        for (int j = 0; j < 12; ++j) {
            const Z y = (j == 0) ? o[0] : mul(o[j], w24[j]);
            x[j] = add(e[j], y);
            x[j + 12] = sub(e[j], y);
        }
    } else if constexpr (N == 32) {
        Z e[16], o[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            e[j] = x[2 * j];
            o[j] = x[2 * j + 1];
        }
        small<16, S>(e);
        small<16, S>(o);
        constexpr float c1 = 0.9807852804032304491f, s1 = 0.1950903220161282678f;
        constexpr float c2 = 0.9238795325112867561f, s2 = 0.3826834323650897717f;
        constexpr float c3 = 0.8314696123025452371f, s3 = 0.5555702330196022247f;
        constexpr float q = 0.7071067811865475244f;
        const Z w32[16] = {
            {1.0f, 0.0f}, {c1, S * s1},  {c2, S * s2},  {c3, S * s3},
            {q, S * q},   {s3, S * c3},  {s2, S * c2},  {s1, S * c1},
            {0.0f, static_cast<float>(S)}, {-s1, S * c1}, {-s2, S * c2}, {-s3, S * c3},
            {-q, S * q},  {-c3, S * s3}, {-c2, S * s2}, {-c1, S * s1},
        };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const Z y = (j == 0) ? o[0] : mul(o[j], w32[j]);
            x[j] = add(e[j], y);
            x[j + 16] = sub(e[j], y);
        }
    } else {
        static_assert(N == 4 || N == 8 || N == 16);
        Z e[N / 2], o[N / 2];
#pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            e[j] = x[2 * j];
            o[j] = x[2 * j + 1];
        }
        small<N / 2, S>(e);
        small<N / 2, S>(o);
#pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            const Z y = w16<S>(o[j], j * (16 / N));
            x[j] = add(e[j], y);
            x[j + N / 2] = sub(e[j], y);
        }
    }
}

// Precomputes [0..M): W_M^(a*j), [M..M+J): W_J^(b*r), [M+J..2M+J): exp(i*pi*idx/(2M)).
static __global__ void hb_phases(Z* out, int m, int j, int r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 2 * m + j;
    if (i >= total) return;
    double phase;
    if (i < m) {
        phase = 6.283185307179586476925286766559 * double((i / j) * (i % j)) / m;
    } else if (i < m + j) {
        const int k = i - m;
        phase = 6.283185307179586476925286766559 * double((k / r) * (k % r)) / j;
    } else {
        const int q = i - m - j;
        phase = 3.1415926535897932384626433832795 * double(q) / (2.0 * m);
    }
    double s, c;
    sincos(phase, &s, &c);
    out[i] = {static_cast<float>(c), static_cast<float>(s)};
}

// Single-pass SMEM orthonormal half-bin transform for large FFN/Attention widths
// N in {1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384} (M = N/2 = R*B^2).
// Eliminates the 3-pass pack -> cuFFT -> ortho-scale -> unpack fallback and its
// two [B, M] complex64 temporary buffers.
template <int R, int B>
struct LargeHbConfig {
    static constexpr int M = R * B * B;
    static constexpr int N = 2 * M;
    static constexpr int J = R * B;
    static constexpr int K = B * B;
    static constexpr int Stride = J + 1;
    static constexpr int Size = B * Stride;
    static constexpr int Bytes = Size * static_cast<int>(sizeof(Z));
    static constexpr int MinThreads = (B == 8 ? 128 : 256);
    static constexpr int Threads =
        J > MinThreads ? (((J + 31) / 32) * 32) : MinThreads;
    static_assert(Threads % 32 == 0 && Threads <= 512 && Threads >= J && Threads >= K);
    static_assert(M % 4 == 0 && N % 8 == 0);
    static_assert(Bytes <= 99 * 1024);
};

struct HbPhasesKey {
    int dev_idx;
    int m;
    int j;
    int r;
    bool operator==(const HbPhasesKey& o) const {
        return dev_idx == o.dev_idx && m == o.m && j == o.j && r == o.r;
    }
};

struct HbPhasesKeyHash {
    size_t operator()(const HbPhasesKey& k) const {
        size_t h = static_cast<size_t>(k.dev_idx) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<size_t>(k.m) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.j) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.r) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct HbPhasesEntry {
    at::Tensor tensor;
    cudaStream_t creator_stream = nullptr;
    cudaEvent_t ready_event = nullptr;
    bool is_ready = false;
};

struct HbPhasesCache {
    std::mutex mu;
    std::unordered_map<HbPhasesKey, HbPhasesEntry, HbPhasesKeyHash> entries;
};

inline at::Tensor get_cached_hb_phases(
    int dev_idx, int m, int j, int r, const at::TensorOptions& options, cudaStream_t stream) {
    static HbPhasesCache* cache = new HbPhasesCache();
    if (dev_idx < 0) {
        C10_CUDA_CHECK(cudaGetDevice(&dev_idx));
    }
    const HbPhasesKey key{dev_idx, m, j, r};

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);

    {
        std::lock_guard<std::mutex> lock(cache->mu);
        auto it = cache->entries.find(key);
        if (it != cache->entries.end()) {
            HbPhasesEntry& entry = it->second;
            if (!entry.is_ready && !is_capturing && entry.ready_event != nullptr) {
                if (cudaEventQuery(entry.ready_event) == cudaSuccess) {
                    entry.is_ready = true;
                    cudaEventDestroy(entry.ready_event);
                    entry.ready_event = nullptr;
                } else if (stream != entry.creator_stream) {
                    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, entry.ready_event, 0));
                }
            }
            if (entry.is_ready || stream == entry.creator_stream || !is_capturing) {
                return entry.tensor;
            }
        }
    }

    const int total_roots = 2 * m + j;
    auto roots = at::empty({total_roots}, options.dtype(at::kComplexFloat));
    auto* w = reinterpret_cast<Z*>(roots.data_ptr<c10::complex<float>>());
    hb_phases<<<(total_roots + 127) / 128, 128, 0, stream>>>(w, m, j, r);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (!is_capturing) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
            if (cudaEventRecord(ev, stream) != cudaSuccess) {
                cudaEventDestroy(ev);
                ev = nullptr;
            }
        }
        std::lock_guard<std::mutex> lock(cache->mu);
        if (cache->entries.size() < 256) {
            const bool inserted = cache->entries.emplace(
                key, HbPhasesEntry{roots, stream, ev, ev == nullptr}).second;
            if (!inserted && ev != nullptr) {
                cudaEventDestroy(ev);
            }
        } else if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    return roots;
}

template <int R, int B, bool Forward, typename InT, typename OutT>
__global__ void __launch_bounds__(LargeHbConfig<R, B>::Threads)
    half_bin_large_kernel(
        const InT* in,
        OutT* out,
        const Z* __restrict__ w,
        int64_t rows) {
    using Cfg = LargeHbConfig<R, B>;
    constexpr int M = Cfg::M;
    constexpr int N = Cfg::N;
    constexpr int J = Cfg::J;
    constexpr int K = Cfg::K;
    constexpr int Sign = Forward ? 1 : -1;
    constexpr int Stride = Cfg::Stride;

    extern __shared__ float2 sm[];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;
    const int t = threadIdx.x;
    const InT* in_row = in + row * N;
    OutT* out_row = out + row * N;
    const Z* w_hb = w + M + J;

    // Stage input row into sm[] with coalesced 128-bit uint4 (8x BF16) /
    // float4 (4x FP32) global loads, eliminating strided pair reads in inverse
    // and scalar 2B loads in forward BF16.
    const bool aligned_in = ((reinterpret_cast<uintptr_t>(in_row) & 15u) == 0u);
    if constexpr (std::is_same_v<InT, at::BFloat16>) {
        if (aligned_in) {
            const uint4* in_v = reinterpret_cast<const uint4*>(in_row);
            float4* sm4 = reinterpret_cast<float4*>(sm);
            constexpr int kVecs = M >> 2;  // N / 8
            for (int i = t; i < kVecs; i += Cfg::Threads) {
                const uint4 v = __ldg(in_v + i);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const float2 f0 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                const float2 f2 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                const float2 f3 =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                sm4[2 * i + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                sm4[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
#else
                (void)v;
                (void)sm4;
#endif
            }
        } else {
            float* sm_f = reinterpret_cast<float*>(sm);
            for (int i = t; i < N; i += Cfg::Threads) {
                sm_f[i] = load_as_float(in_row + i);
            }
        }
    } else {
        if (aligned_in) {
            const float4* in_v = reinterpret_cast<const float4*>(in_row);
            float4* sm4 = reinterpret_cast<float4*>(sm);
            constexpr int kVecs = M >> 1;  // N / 4
            for (int i = t; i < kVecs; i += Cfg::Threads) {
                sm4[i] = __ldg(in_v + i);
            }
        } else {
            float* sm_f = reinterpret_cast<float*>(sm);
            for (int i = t; i < N; i += Cfg::Threads) {
                sm_f[i] = load_as_float(in_row + i);
            }
        }
    }
    __syncthreads();

    Z x1[B];
    if (t < J) {
        if constexpr (Forward) {
            const float* sm_f = reinterpret_cast<const float*>(sm);
#pragma unroll
            for (int u = 0; u < B; ++u) {
                const int idx = t + u * J;
                const float x0 = sm_f[idx];
                const float x1_v = sm_f[idx + M];
                const Z rot = w_hb[idx];
                x1[u] = {fmaf(x0, rot.x, -x1_v * rot.y), fmaf(x0, rot.y, x1_v * rot.x)};
            }
        } else {
#pragma unroll
            for (int u = 0; u < B; ++u) {
                const int idx = t + u * J;
                if (idx < (M >> 1)) {
                    x1[u] = sm[2 * idx];
                } else {
                    const Z p = sm[2 * (M - 1 - idx) + 1];
                    x1[u] = {p.x, -p.y};
                }
            }
        }
        small<B, Sign>(x1);
    }
    __syncthreads();

    if (t < J) {
#pragma unroll
        for (int a = 0; a < B; ++a) {
            sm[a * Stride + t] = (a == 0 ? x1[a] : tw<Sign>(x1[a], w[a * J + t]));
        }
    }
    __syncthreads();

    if (t < J) {
        const int r = t % R;
        const int a = t / R;
        Z* base = sm + a * Stride + r;
        Z x[B];
#pragma unroll
        for (int v = 0; v < B; ++v) x[v] = base[v * R];
        small<B, Sign>(x);
#pragma unroll
        for (int b = 0; b < B; ++b) {
            base[b * R] = (b == 0 ? x[b] : tw<Sign>(x[b], w[M + b * R + r]));
        }
    }
    __syncthreads();

    Z x3[R];
    if (t < K) {
        const int a = t % B;
        const int b = t / B;
        const Z* base = sm + a * Stride + b * R;
#pragma unroll
        for (int r = 0; r < R; ++r) x3[r] = base[r];
        small<R, Sign>(x3);
    }
    __syncthreads();

    if (t < K) {
        const float scale = rsqrtf(static_cast<float>(M));
        if constexpr (Forward) {
#pragma unroll
            for (int c = 0; c < R; ++c) {
                const int q = t + K * c;
                Z v = {scale * x3[c].x, scale * x3[c].y};
                int k;
                if (q < (M >> 1)) {
                    k = 2 * q;
                } else {
                    k = 2 * (M - 1 - q) + 1;
                    v.y = -v.y;
                }
                sm[k] = v;
            }
        } else {
            float* sm_f = reinterpret_cast<float*>(sm);
#pragma unroll
            for (int c = 0; c < R; ++c) {
                const int q = t + K * c;
                const Z v = {scale * x3[c].x, scale * x3[c].y};
                const Z rot = w_hb[q];
                sm_f[q] = fmaf(v.x, rot.x, v.y * rot.y);
                sm_f[q + M] = fmaf(-v.x, rot.y, v.y * rot.x);
            }
        }
    }
    __syncthreads();

    // Flush staged output row with coalesced 128-bit uint4 (8x BF16) /
    // float4 (4x FP32) global stores.
    const bool aligned_out = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
    if constexpr (std::is_same_v<OutT, at::BFloat16>) {
        if (aligned_out) {
            uint4* out_v = reinterpret_cast<uint4*>(out_row);
            const float4* sm4 = reinterpret_cast<const float4*>(sm);
            constexpr int kVecs = M >> 2;  // N / 8
            for (int i = t; i < kVecs; i += Cfg::Threads) {
                const float4 v0 = sm4[2 * i + 0];
                const float4 v1 = sm4[2 * i + 1];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0.x, v0.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(v0.z, v0.w);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(v1.x, v1.y);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(v1.z, v1.w);
                uint4 pack;
                pack.x = *reinterpret_cast<const uint32_t*>(&b0);
                pack.y = *reinterpret_cast<const uint32_t*>(&b1);
                pack.z = *reinterpret_cast<const uint32_t*>(&b2);
                pack.w = *reinterpret_cast<const uint32_t*>(&b3);
                out_v[i] = pack;
#else
                (void)v0;
                (void)v1;
                (void)out_v;
#endif
            }
        } else {
            const float* sm_f = reinterpret_cast<const float*>(sm);
            for (int i = t; i < N; i += Cfg::Threads) {
                store_from_float(out_row + i, sm_f[i]);
            }
        }
    } else {
        if (aligned_out) {
            float4* out_v = reinterpret_cast<float4*>(out_row);
            const float4* sm4 = reinterpret_cast<const float4*>(sm);
            constexpr int kVecs = M >> 1;  // N / 4
            for (int i = t; i < kVecs; i += Cfg::Threads) {
                out_v[i] = sm4[i];
            }
        } else {
            const float* sm_f = reinterpret_cast<const float*>(sm);
            for (int i = t; i < N; i += Cfg::Threads) {
                store_from_float(out_row + i, sm_f[i]);
            }
        }
    }
}

template <int R, int B, bool Forward, typename InT, typename OutT>
inline bool launch_half_bin_large(
    const at::Tensor& in, at::Tensor& out, int64_t rows, cudaStream_t stream) {
    using Cfg = LargeHbConfig<R, B>;
    constexpr int M = Cfg::M;
    constexpr int J = Cfg::J;
    constexpr int Threads = Cfg::Threads;
    constexpr int Bytes = Cfg::Bytes;
    const int dev_idx = in.device().index();
    if constexpr (Bytes > 48 * 1024) {
        if (current_max_optin_smem_bytes(dev_idx) < Bytes) {
            return false;
        }
        static std::atomic<uint64_t> smem_configured{0ULL};
        C10_CUDA_CHECK(ensure_dynamic_smem_bitmask(
            smem_configured,
            half_bin_large_kernel<R, B, Forward, InT, OutT>,
            Bytes,
            dev_idx));
    }
    at::Tensor roots = get_cached_hb_phases(dev_idx, M, J, R, in.options(), stream);
    const auto* w = reinterpret_cast<const Z*>(roots.data_ptr<c10::complex<float>>());
    unsigned int blocks = checked_grid_1d(rows);
    half_bin_large_kernel<R, B, Forward, InT, OutT><<<blocks, Threads, Bytes, stream>>>(
        in.data_ptr<InT>(), out.data_ptr<OutT>(), w, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

}  // namespace torchcst::split_fourier::detail::large_hb
