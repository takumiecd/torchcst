#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "arch_traits.cuh"

namespace torchcst::split_fourier::weight_grid_detail {
namespace atom_detail {

// One warp owns the entire 8 x 8 stencil of one atom. Its first 16 lanes
// tabulate the two axes. Lanes 0..7 also hold the eight complex carriers.
// No atom-sized or grid-sized intermediate tensors are required.
constexpr int kThreads = 128;
constexpr unsigned kAll = 0xffffffffu;

struct Axis {
    double inv_n_speed;
    float half_inv_speed;
    float low_rate;
    float high_rate;
    int extent;
};

inline Axis axis(int n) {
    const double inv = split_fourier_inv_speed(n);
    const double per_turn = inv / n;
    return {
        per_turn,
        static_cast<float>(0.5 * inv),
        static_cast<float>(kTwoPi * (n / 8 + 0.5) * per_turn),
        static_cast<float>(kTwoPi * (3 * (n / 8) + 0.5) * per_turn),
        n / 2
    };
}

// Keep spread, gather and deconvolution on the same Kaiser-Bessel window.
// With eight taps in each direction one warp processes exactly two cells
// per lane. No cell needs a lane mask, including at a periodic boundary.
constexpr int kWidth = 8;
constexpr double kBeta = 18.7;
constexpr double kI0Beta = 12282349.869762337;
constexpr int kDegree = 26;

// I0(beta sqrt(t)) / I0(beta) = sum_k (beta^2/4)^k t^k / (k!^2 I0(beta)).
// For 0 <= t <= 1 the omitted tail is <9e-11. Keeping the polynomial
// in t also gives a finite derivative at the ends of the stencil.
__device__ constexpr float tap_coefficient(int k) {
    double v = 1.0 / kI0Beta;
    constexpr double beta = kBeta;
    for (int j = 1; j <= k; ++j) {
        v *= (0.25 * beta * beta) / (j * j);
    }
    return static_cast<float>(v);
}

template <int K, bool Backward>
__device__ __forceinline__ void horner(float t, float& v, float& dv) {
    if constexpr (Backward) {
        dv = fmaf(dv, t, v);
    }
    constexpr float c = tap_coefficient(K);
    v = fmaf(v, t, c);
    if constexpr (K > 0) {
        horner<K - 1, Backward>(t, v, dv);
    }
}

struct Tap {
    int index;
    float w;
    float dz;
};

template <bool Backward>
__device__ __forceinline__ Tap window(double turns, Axis ax, int j) {
    // Reduce before conversion to FP32. Only the stencil position is
    // periodic in n. The half-bin carrier below retains its sign at x+n.
    const double u = (turns - floor(turns)) * ax.extent;
    const double base = floor(u);
    const int delta = j + 1 - kWidth / 2;
    // Keep nonfinite model coordinates from forming an invalid address.
    // The carrier still propagates nonfinite values to the numerical result.
    int index = (base >= 0.0 && base <= ax.extent ? __double2int_rz(base) : 0) + delta;
    if (index < 0) index += ax.extent;
    if (index >= ax.extent) index -= ax.extent;
    const float r = static_cast<float>(delta - (u - base));
    constexpr float scale = 4.0f / (kWidth * kWidth);
    const float t = fmaxf(0.0f, fmaf(-scale * r, r, 1.0f));
    float v = tap_coefficient(kDegree);
    float dv = 0.0f;
    horner<kDegree - 1, Backward>(t, v, dv);
    // r = j - z/(2 speed(n)), t = 1 - 4r^2/kWidth^2.
    return {index, v, dv * (2.0f * scale * ax.half_inv_speed) * r};
}

struct Carrier {
    float re;
    float im;
    float gain;
    float d_out;
    float d_in;
};

__device__ __forceinline__ Carrier carrier(
    int lane, double turns, float angle, Axis ao, Axis ai
) {
    // h=4*b+2*c+r. The input phase is conjugated when r=1.
    const int b = (lane >> 2) & 1;
    const int c = (lane >> 1) & 1;
    const double xo = __shfl_sync(kAll, turns, 0);
    const double xi = __shfl_sync(kAll, turns, kWidth);
    const double fo = (2 * b + 1) * (ao.extent / 4) + 0.5;
    const double fi = (2 * c + 1) * (ai.extent / 4) + 0.5;
    const double phase = fo * xo + ((lane & 1) ? -fi : fi) * xi;
    float re, im;
    sincosf(static_cast<float>(kTwoPi * (phase - rint(phase))), &im, &re);
    float sn, cs;
    sincosf(angle, &sn, &cs);
    const float g = (lane & 1) ? cs - sn : cs + sn;
    const float go = __shfl_sync(kAll, g, b);
    const float gi = __shfl_sync(kAll, g, kWidth + c);
    // d(cos ± sin)/dtheta = ±(cos ∓ sin). Avoid dividing by a
    // vanishing band gain or amplitude.
    const float dgo = __shfl_sync(kAll, g, 1 - b) * (b ? -1.0f : 1.0f);
    const float dgi = __shfl_sync(kAll, g, kWidth + 1 - c) * (c ? -1.0f : 1.0f);
    return {re, im, go * gi, dgo * gi, go * dgi};
}

__device__ __forceinline__ float sum_warp(float x) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) {
        x += __shfl_down_sync(kAll, x, i);
    }
    return x;
}

template <bool Backward>
__global__ __launch_bounds__(kThreads, 4) void stencil(
    const float* __restrict__ params,
    int64_t atoms,
    Axis ao,
    Axis ai,
    float2* __restrict__ grid,
    const float2* __restrict__ grad_grid,
    float* __restrict__ grad_params
) {
    const int64_t atom = static_cast<int64_t>(blockIdx.x) * (kThreads / 32)
        + (threadIdx.x >> 5);
    if (atom >= atoms) return;
    const int lane = threadIdx.x & 31;
    const float* p = params + atom * 5;
    const float a = p[0];
    const bool input = lane >= kWidth;
    const Axis ax = input ? ai : ao;
    const double turns = static_cast<double>(p[input ? 3 : 1]) * ax.inv_n_speed;
    const Carrier z = carrier(lane, turns, p[input ? 4 : 2], ao, ai);
    const Tap tap = window<Backward>(turns, ax, lane % kWidth);

    // Map each group of eight lanes to consecutive complex cells in a row.
    // For 8 taps the warp covers four rows in each of two passes. Every
    // lane contributes, with no masked cells or unused columns.
    constexpr int rows = 32 / kWidth;
    constexpr int passes = kWidth / rows;
    static_assert(passes * 32 == kWidth * kWidth);
    const int col = kWidth + (lane % kWidth);
    const int v = __shfl_sync(kAll, tap.index, col);
    const float wi = __shfl_sync(kAll, tap.w, col);
    const float dwi = __shfl_sync(kAll, tap.dz, col);
    const int64_t plane = static_cast<int64_t>(ao.extent) * ai.extent;
    int64_t offset[passes];
    float wo[passes], dwo[passes];
    #pragma unroll
    for (int j = 0; j < passes; ++j) {
        const int row = j * rows + lane / kWidth;
        const int u = __shfl_sync(kAll, tap.index, row);
        offset[j] = static_cast<int64_t>(u) * ai.extent + v;
        wo[j] = __shfl_sync(kAll, tap.w, row);
        dwo[j] = __shfl_sync(kAll, tap.dz, row);
        if constexpr (!Backward) {
            wo[j] *= wi;
        }
    }

    if constexpr (!Backward) {
        const float re = (a * z.gain) * z.re;
        const float im = (a * z.gain) * z.im;
        #pragma unroll 2
        for (int h = 0; h < 8; ++h) {
            const float cr = __shfl_sync(kAll, re, h);
            const float ci = __shfl_sync(kAll, im, h);
            #pragma unroll
            for (int j = 0; j < passes; ++j) {
                float2* dest = grid + h * plane + offset[j];
                atomicAdd(&dest->x, wo[j] * cr);
                atomicAdd(&dest->y, wo[j] * ci);
            }
        }
    } else {
        // The real adjoint of complex multiplication uses the dot product
        // with (re,im). The phase derivative uses (-im,re). Differentiate
        // the stencil as well, including its center-unit scaling on each axis.
        float da = 0.0f, dzo = 0.0f, dto = 0.0f, dzi = 0.0f, dti = 0.0f;
        #pragma unroll 2
        for (int h = 0; h < 8; ++h) {
            float re = 0.0f, im = 0.0f, dre = 0.0f, dim = 0.0f;
            #pragma unroll
            for (int j = 0; j < passes; ++j) {
                const float2 q = grad_grid[h * plane + offset[j]];
                re = fmaf(wo[j], q.x, re);
                im = fmaf(wo[j], q.y, im);
                dre = fmaf(dwo[j], q.x, dre);
                dim = fmaf(dwo[j], q.y, dim);
            }
            const float cr = __shfl_sync(kAll, z.re, h);
            const float ci = __shfl_sync(kAll, z.im, h);
            const float g = __shfl_sync(kAll, z.gain, h);
            const float rate_o = (h & 4) ? ao.high_rate : ao.low_rate;
            const float rate_i = (h & 2) ? ai.high_rate : ai.low_rate;
            const float dot = fmaf(cr, re, ci * im);
            const float phase = fmaf(cr, im, -ci * re);
            da = fmaf(g, dot, da);
            dto = fmaf(__shfl_sync(kAll, z.d_out, h), dot, dto);
            dti = fmaf(__shfl_sync(kAll, z.d_in, h), dot, dti);
            dzo = fmaf(g, fmaf(rate_o, phase, fmaf(cr, dre, ci * dim)), dzo);
            dzi = fmaf(g * ((h & 1) ? -rate_i : rate_i), phase, dzi);
        }
        // Each lane has the same input-side tap in all passes. Its derivative
        // multiplies the same dot product used in the amplitude gradient.
        const float g0 = sum_warp(wi * da);
        const float g1 = sum_warp(wi * dzo);
        const float g2 = sum_warp(wi * dto);
        const float g3 = sum_warp(fmaf(wi, dzi, dwi * da));
        const float g4 = sum_warp(wi * dti);
        if (lane == 0) {
            float* dp = grad_params + atom * 5;
            dp[0] = g0;
            dp[1] = a * g1;
            dp[2] = a * g2;
            dp[3] = a * g3;
            dp[4] = a * g4;
        }
    }
}

inline unsigned block_count(int64_t atoms) {
    constexpr int per_block = kThreads / 32;
    return static_cast<unsigned>((atoms + per_block - 1) / per_block);
}

}  // namespace atom_detail

// Caller provides an initially zero complex64 [8, no/2, ni/2] grid.
// Gather overwrites the complete FP32 [A, 5] gradient.
inline void spread(
    const at::Tensor& p, at::Tensor& grid, int no, int ni, cudaStream_t stream
) {
    if (!p.size(0)) return;
    atom_detail::stencil<false>
        <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
            p.data_ptr<float>(), p.size(0), atom_detail::axis(no), atom_detail::axis(ni),
            reinterpret_cast<float2*>(grid.data_ptr<c10::complex<float>>()), nullptr, nullptr
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline void gather(
    const at::Tensor& p, const at::Tensor& grad_grid, at::Tensor& grad_p,
    int no, int ni, cudaStream_t stream
) {
    if (!p.size(0)) return;
    atom_detail::stencil<true>
        <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
            p.data_ptr<float>(), p.size(0), atom_detail::axis(no), atom_detail::axis(ni),
            nullptr, reinterpret_cast<const float2*>(grad_grid.data_ptr<c10::complex<float>>()),
            grad_p.data_ptr<float>()
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace torchcst::split_fourier::weight_grid_detail
