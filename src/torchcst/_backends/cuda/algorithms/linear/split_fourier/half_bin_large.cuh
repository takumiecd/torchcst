#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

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
    static_assert(Bytes <= 99 * 1024);
};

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

    if (t < J) {
        Z x[B];
#pragma unroll
        for (int u = 0; u < B; ++u) {
            const int idx = t + u * J;
            if constexpr (Forward) {
                const float x0 = load_as_float(in_row + idx);
                const float x1 = load_as_float(in_row + idx + M);
                const Z rot = w_hb[idx];
                x[u] = {fmaf(x0, rot.x, -x1 * rot.y), fmaf(x0, rot.y, x1 * rot.x)};
            } else {
                if (idx < (M >> 1)) {
                    const int k = 2 * idx;
                    x[u] = load_pair_as_float2<InT>(in_row, k);
                } else {
                    const int k = 2 * (M - 1 - idx) + 1;
                    const float2 p = load_pair_as_float2<InT>(in_row, k);
                    x[u] = {p.x, -p.y};
                }
            }
        }
        small<B, Sign>(x);
#pragma unroll
        for (int a = 0; a < B; ++a) {
            sm[a * Stride + t] = (a == 0 ? x[a] : tw<Sign>(x[a], w[a * J + t]));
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

    if (t < K) {
        const int a = t % B;
        const int b = t / B;
        const Z* base = sm + a * Stride + b * R;
        Z x[R];
#pragma unroll
        for (int r = 0; r < R; ++r) x[r] = base[r];
        small<R, Sign>(x);
        const float scale = rsqrtf(static_cast<float>(M));
#pragma unroll
        for (int c = 0; c < R; ++c) {
            const int q = t + K * c;
            Z v = {scale * x[c].x, scale * x[c].y};
            if constexpr (Forward) {
                int k;
                if (q < (M >> 1)) {
                    k = 2 * q;
                } else {
                    k = 2 * (M - 1 - q) + 1;
                    v.y = -v.y;
                }
                store_pair_from_float2<OutT>(out_row, k, v.x, v.y);
            } else {
                const Z rot = w_hb[q];
                const float y0 = fmaf(v.x, rot.x, v.y * rot.y);
                const float y1 = fmaf(-v.x, rot.y, v.y * rot.x);
                store_from_float(out_row + q, y0);
                store_from_float(out_row + q + M, y1);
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
    if constexpr (Bytes > 48 * 1024) {
        if (at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin < Bytes) {
            return false;
        }
        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(
            &attrs, half_bin_large_kernel<R, B, Forward, InT, OutT>));
        if (attrs.maxDynamicSharedSizeBytes < Bytes) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                half_bin_large_kernel<R, B, Forward, InT, OutT>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                Bytes));
        }
    }
    constexpr int total_roots = 2 * M + J;
    auto roots = at::empty({total_roots}, in.options().dtype(at::kComplexFloat));
    auto* w = reinterpret_cast<Z*>(roots.data_ptr<c10::complex<float>>());
    hb_phases<<<(total_roots + 127) / 128, 128, 0, stream>>>(w, M, J, R);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    unsigned int blocks = checked_grid_1d(rows);
    half_bin_large_kernel<R, B, Forward, InT, OutT><<<blocks, Threads, Bytes, stream>>>(
        in.data_ptr<InT>(), out.data_ptr<OutT>(), w, rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return true;
}

}  // namespace torchcst::split_fourier::detail::large_hb
