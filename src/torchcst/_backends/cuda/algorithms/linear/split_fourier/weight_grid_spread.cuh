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
    float grid_inv_speed;
    float low_rate;
    float high_rate;
    int extent;
    int band;
};

// The physical frequencies are always measured against the original n.
// Only the periodic interpolation lattice has extent M.
template <bool Compact>
__host__ __device__ constexpr int grid_extent(int n) {
    return Compact ? 3 * (n / 8) : n / 2;
}

inline bool supports_compact(int no, int ni) {
    return no >= 512 && ni >= 512 && no % 64 == 0 && ni % 64 == 0;
}

template <bool Compact>
inline Axis axis(int n) {
    const double inv = split_fourier_inv_speed(n);
    const double per_turn = inv / n;
    const int extent = grid_extent<Compact>(n);
    return {
        per_turn,
        static_cast<float>(extent * per_turn),
        static_cast<float>(kTwoPi * (n / 8 + 0.5) * per_turn),
        static_cast<float>(kTwoPi * (3 * (n / 8) + 0.5) * per_turn),
        extent,
        n / 8
    };
}

// Deconvolution uses the same band response as the Kaiser-Bessel transform.
// The compact window below approximates this response with edge constraints.
// With eight taps in each direction one warp processes exactly two cells
// per lane. No cell needs a lane mask, including at a periodic boundary.
constexpr int kWidth = 8;
constexpr int kDegree = 26;

template <bool Compact>
struct Window {
    static constexpr double beta = Compact ? 16.6 : 18.7;
    static constexpr double i0 = Compact ? 1597791.3359867807 : 12282349.869762337;
};

// I0(beta sqrt(t)) / I0(beta) = sum_k (beta^2/4)^k t^k / (k!^2 I0(beta)).
// For 0 <= t <= 1 the omitted tail is <9e-11. Keeping the polynomial
// in t also gives a finite derivative at the ends of the stencil.
template <bool Compact>
__device__ constexpr float tap_coefficient(int k) {
    double v = 1.0 / Window<Compact>::i0;
    constexpr double beta = Window<Compact>::beta;
    for (int j = 1; j <= k; ++j) {
        v *= (0.25 * beta * beta) / (j * j);
    }
    return static_cast<float>(v);
}

template <int K, bool Backward, bool Compact>
__device__ __forceinline__ void horner(float t, float& v, float& dv) {
    if constexpr (Backward) {
        dv = fmaf(dv, t, v);
    }
    constexpr float c = tap_coefficient<Compact>(K);
    v = fmaf(v, t, c);
    if constexpr (K > 0) {
        horner<K - 1, Backward, Compact>(t, v, dv);
    }
}

struct Tap {
    int index;
    float w;
    float dz;
};


// Compact grid only. Even taper on |r| in [0,4], C1 across unit intervals.
// The 12 coefficients per interval fit the KB transfer while matching its
// value at q/M=-1/3, including the half-bin center derivative. Both end
// constraints at |r|=4 are zero before FP32 coefficient rounding.
static __device__ const float4 kCompactTaps[3][4] = {
    {
        {8.8144105673e-01f, -2.2330319881e-01f, -8.5086241364e-02f, 2.4567183107e-02f},
        {3.0947774649e-01f, -2.5119829178e-01f, 5.3460251540e-02f, 9.2347748578e-03f},
        {2.9733022675e-02f, -4.7439232469e-02f, 3.0201448128e-02f, -8.8777272031e-03f},
        {2.7591598337e-04f, -9.7815156914e-04f, 1.4272362459e-03f, -1.1233970290e-03f}
    },
    {
        {3.7765463348e-03f, -1.2446560431e-03f, -1.0159716476e-04f, -3.4415235859e-05f},
        {-4.8867673613e-03f, 1.1653509864e-04f, 1.8487863417e-04f, 5.8208253904e-05f},
        {5.8401247952e-04f, 3.7140247878e-04f, -8.6365202151e-05f, -2.8875141652e-05f},
        {5.2209111163e-04f, -1.5616674500e-04f, 2.1978010409e-05f, 5.1812839956e-05f}
    },
    {
        {1.2610571503e-06f, 8.8551722001e-05f, 2.0446948668e-07f, -3.5897850466e-05f},
        {-1.2716622223e-05f, -8.8168155344e-05f, 4.0084273678e-06f, 3.5537737858e-05f},
        {-2.2591962079e-06f, 3.4214386687e-05f, 2.0504339773e-06f, -1.3871504052e-05f},
        {-1.3947480511e-05f, -5.5041859014e-05f, 5.6372987274e-06f, 2.2033191271e-05f}
    }
};

template <bool Backward>
__device__ __forceinline__ void eval_step(float x, float c, float& v, float& dv) {
    if constexpr (Backward) dv = fmaf(dv, x, v);
    v = fmaf(v, x, c);
}

template <bool Backward>
__device__ __forceinline__ Tap compact_window(
    int index, int j, double fraction, float grid_inv_speed
) {
    // Segment 0 covers the central pair. The derivative uses the same
    // power polynomial as the value, with dx/df = +2 or -2 by symmetry.
    const int segment = j < 4 ? 3 - j : j - 4;
    const float sign = j < 4 ? 1.0f : -1.0f;
    const float x = sign * static_cast<float>(2.0 * fraction - 1.0);
    const float4 a = kCompactTaps[0][segment];
    const float4 b = kCompactTaps[1][segment];
    const float4 c = kCompactTaps[2][segment];
    float v = c.w, dv = 0.0f;
    eval_step<Backward>(x, c.z, v, dv);
    eval_step<Backward>(x, c.y, v, dv);
    eval_step<Backward>(x, c.x, v, dv);
    eval_step<Backward>(x, b.w, v, dv);
    eval_step<Backward>(x, b.z, v, dv);
    eval_step<Backward>(x, b.y, v, dv);
    eval_step<Backward>(x, b.x, v, dv);
    eval_step<Backward>(x, a.w, v, dv);
    eval_step<Backward>(x, a.z, v, dv);
    eval_step<Backward>(x, a.y, v, dv);
    eval_step<Backward>(x, a.x, v, dv);
    return {index, v, dv * (2.0f * grid_inv_speed) * sign};
}

template <bool Backward, bool Compact>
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
    if constexpr (Compact) {
        return compact_window<Backward>(index, j, u - base, ax.grid_inv_speed);
    }
    const float r = static_cast<float>(delta - (u - base));
    constexpr float scale = 4.0f / (kWidth * kWidth);
    const float t = fmaxf(0.0f, fmaf(-scale * r, r, 1.0f));
    float v = tap_coefficient<Compact>(kDegree);
    float dv = 0.0f;
    horner<kDegree - 1, Backward, Compact>(t, v, dv);
    // r = j - M*z/(n*speed(n)), t = 1 - 4r^2/kWidth^2.
    return {index, v, dv * (2.0f * scale * ax.grid_inv_speed) * r};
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
    const double fo = (2 * b + 1) * ao.band + 0.5;
    const double fi = (2 * c + 1) * ai.band + 0.5;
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

template <bool Backward, bool Compact, bool Ordered = false>
__global__ __launch_bounds__(kThreads, 4) void stencil(
    const float* __restrict__ params,
    int64_t atoms,
    Axis ao,
    Axis ai,
    float2* __restrict__ grid,
    const float2* __restrict__ grad_grid,
    float* __restrict__ grad_params,
    const int* __restrict__ order
) {
    const int64_t slot = static_cast<int64_t>(blockIdx.x) * (kThreads / 32)
        + (threadIdx.x >> 5);
    if (slot >= atoms) return;
    const int64_t atom = Ordered ? order[slot] : slot;
    const int lane = threadIdx.x & 31;
    const float* p = params + atom * 5;
    const float a = p[0];
    const bool input = lane >= kWidth;
    const Axis ax = input ? ai : ao;
    const double turns = static_cast<double>(p[input ? 3 : 1]) * ax.inv_n_speed;
    const Carrier z = carrier(lane, turns, p[input ? 4 : 2], ao, ai);
    const Tap tap = window<Backward, Compact>(turns, ax, lane % kWidth);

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

template <bool Compact, bool Ordered = false>
__global__ __launch_bounds__(kThreads, 4) void stencil_bwd_pair(
    const float* __restrict__ params,
    int64_t atoms,
    Axis ao,
    Axis ai,
    const float2* __restrict__ grad_grid_pair,
    float* __restrict__ grad_params,
    const int* __restrict__ order,
    int bc
) {
    const int64_t slot = static_cast<int64_t>(blockIdx.x) * (kThreads / 32)
        + (threadIdx.x >> 5);
    if (slot >= atoms) return;
    const int64_t atom = Ordered ? order[slot] : slot;
    const int lane = threadIdx.x & 31;
    const float* p = params + atom * 5;
    const float a = p[0];
    const bool input = lane >= kWidth;
    const Axis ax = input ? ai : ao;
    const double turns = static_cast<double>(p[input ? 3 : 1]) * ax.inv_n_speed;
    const Carrier z = carrier(lane, turns, p[input ? 4 : 2], ao, ai);
    const Tap tap = window<true, Compact>(turns, ax, lane % kWidth);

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
    }

    float da = 0.0f, dzo = 0.0f, dto = 0.0f, dzi = 0.0f, dti = 0.0f;
    #pragma unroll
    for (int local_h = 0; local_h < 2; ++local_h) {
        const int h = 2 * bc + local_h;
        float re = 0.0f, im = 0.0f, dre = 0.0f, dim = 0.0f;
        #pragma unroll
        for (int j = 0; j < passes; ++j) {
            const float2 q = grad_grid_pair[local_h * plane + offset[j]];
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
    const float g0 = sum_warp(wi * da);
    const float g1 = sum_warp(wi * dzo);
    const float g2 = sum_warp(wi * dto);
    const float g3 = sum_warp(fmaf(wi, dzi, dwi * da));
    const float g4 = sum_warp(wi * dti);
    if (lane == 0) {
        float* dp = grad_params + atom * 5;
        if (bc == 0) {
            dp[0] = g0;
            dp[1] = a * g1;
            dp[2] = a * g2;
            dp[3] = a * g3;
            dp[4] = a * g4;
        } else {
            dp[0] += g0;
            dp[1] += a * g1;
            dp[2] += a * g2;
            dp[3] += a * g3;
            dp[4] += a * g4;
        }
    }
}

struct AtomPrep {
    int base_o;
    int base_i;
    float x_o;
    float x_i;
    float co0;
    float so0;
    float co1;
    float so1;
    float ci0;
    float si0;
    float ci1;
    float si1;
    float go0;
    float go1;
    float gi0;
    float gi1;
};
static_assert(sizeof(AtomPrep) == 64);

// One thread per atom executes ALL FP64 range reductions AND ALL SFU sincosf
// calls once per atom, reducing FP64 and SFU warp instructions by 32x on SM 8.9.
// Uses the exact algebraic identity (3*B + 0.5)*t = 3*(B + 0.5)*t - t to cut
// FP64 multiplies and rints by 1/3, and writes via 4 vectorized float4 stores.
static __global__ __launch_bounds__(256) void prep_atoms_fp64_kernel(
    const float* __restrict__ params,
    int64_t atoms,
    Axis ao,
    Axis ai,
    AtomPrep* __restrict__ out
) {
    const int64_t atom = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (atom >= atoms) return;
    const float* p = params + atom * 5;
    const double to = static_cast<double>(p[1]) * ao.inv_n_speed;
    const double to_frac = to - floor(to);
    const double uo = to_frac * ao.extent;
    const double bo = floor(uo);
    const double ti = static_cast<double>(p[3]) * ai.inv_n_speed;
    const double ti_frac = ti - floor(ti);
    const double ui = ti_frac * ai.extent;
    const double bi = floor(ui);
    const double po0 = (ao.band + 0.5) * to;
    const double pi0 = (ai.band + 0.5) * ti;
    const float fo0 = static_cast<float>(po0 - rint(po0));
    const float fi0 = static_cast<float>(pi0 - rint(pi0));
    const float fo1 = fmaf(3.0f, fo0, -static_cast<float>(to_frac));
    const float fi1 = fmaf(3.0f, fi0, -static_cast<float>(ti_frac));
    const int base_o = (bo >= 0.0 && bo <= ao.extent) ? __double2int_rz(bo) : 0;
    const int base_i = (bi >= 0.0 && bi <= ai.extent) ? __double2int_rz(bi) : 0;
    const float x_o = static_cast<float>(2.0 * (uo - bo) - 1.0);
    const float x_i = static_cast<float>(2.0 * (ui - bi) - 1.0);
    constexpr float kTwoPiF = 6.2831853071795864769f;
    float so0, co0, so1, co1, si0, ci0, si1, ci1, sto, cto, sti, cti;
    sincosf(kTwoPiF * fo0, &so0, &co0);
    sincosf(kTwoPiF * fo1, &so1, &co1);
    sincosf(kTwoPiF * fi0, &si0, &ci0);
    sincosf(kTwoPiF * fi1, &si1, &ci1);
    sincosf(p[2], &sto, &cto);
    sincosf(p[4], &sti, &cti);
    float4* dst = reinterpret_cast<float4*>(out) + 4 * atom;
    dst[0] = make_float4(__int_as_float(base_o), __int_as_float(base_i), x_o, x_i);
    dst[1] = make_float4(co0, so0, co1, so1);
    dst[2] = make_float4(ci0, si0, ci1, si1);
    dst[3] = make_float4(cto + sto, cto - sto, cti + sti, cti - sti);
}

inline at::Tensor make_atom_prep(
    const at::Tensor& p, Axis ao, Axis ai, cudaStream_t stream
) {
    const int64_t atoms = p.size(0);
    at::Tensor prep = at::empty({atoms * 16}, p.options().dtype(at::kFloat));
    if (atoms > 0) {
        const unsigned blocks = static_cast<unsigned>((atoms + 255) / 256);
        prep_atoms_fp64_kernel<<<blocks, 256, 0, stream>>>(
            p.data_ptr<float>(), atoms, ao, ai,
            reinterpret_cast<AtomPrep*>(prep.data_ptr<float>()));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return prep;
}

template <bool Backward>
__device__ __forceinline__ Tap compact_window_from_prep(
    int base, float x_center, int j, Axis ax
) {
    const int delta = j + 1 - kWidth / 2;
    int index = base + delta;
    if (index < 0) index += ax.extent;
    if (index >= ax.extent) index -= ax.extent;
    const int segment = j < 4 ? 3 - j : j - 4;
    const float sign = j < 4 ? 1.0f : -1.0f;
    const float x = sign * x_center;
    const float4 a = kCompactTaps[0][segment];
    const float4 b = kCompactTaps[1][segment];
    const float4 c = kCompactTaps[2][segment];
    float v = c.w, dv = 0.0f;
    eval_step<Backward>(x, c.z, v, dv);
    eval_step<Backward>(x, c.y, v, dv);
    eval_step<Backward>(x, c.x, v, dv);
    eval_step<Backward>(x, b.w, v, dv);
    eval_step<Backward>(x, b.z, v, dv);
    eval_step<Backward>(x, b.y, v, dv);
    eval_step<Backward>(x, b.x, v, dv);
    eval_step<Backward>(x, a.w, v, dv);
    eval_step<Backward>(x, a.z, v, dv);
    eval_step<Backward>(x, a.y, v, dv);
    eval_step<Backward>(x, a.x, v, dv);
    return {index, v, dv * (2.0f * ax.grid_inv_speed) * sign};
}

template <bool Ordered = false>
__global__ __launch_bounds__(kThreads, 8) void stencil_bwd_pair_compact_prep(
    const float* __restrict__ params,
    const AtomPrep* __restrict__ prep,
    int64_t atoms,
    Axis ao,
    Axis ai,
    const float2* __restrict__ grad_grid_pair,
    float* __restrict__ grad_params,
    const int* __restrict__ order,
    int bc
) {
    const int64_t slot = static_cast<int64_t>(blockIdx.x) * (kThreads / 32)
        + (threadIdx.x >> 5);
    if (slot >= atoms) return;
    const int64_t atom = Ordered ? order[slot] : slot;
    const int lane = threadIdx.x & 31;
    const float4* src = reinterpret_cast<const float4*>(prep) + 4 * atom;
    const float4 v0 = __ldg(src);
    Tap tap{0, 0.0f, 0.0f};
    if (lane < 16) {
        const bool input = lane >= kWidth;
        tap = compact_window_from_prep<true>(
            input ? __float_as_int(v0.y) : __float_as_int(v0.x),
            input ? v0.w : v0.z,
            lane & 7,
            input ? ai : ao);
    }

    constexpr int rows = 32 / kWidth;
    constexpr int passes = kWidth / rows;
    static_assert(passes == 2 && passes * 32 == kWidth * kWidth);
    const int col = kWidth + (lane % kWidth);
    const int v = __shfl_sync(kAll, tap.index, col);
    const float wi = __shfl_sync(kAll, tap.w, col);
    const float dwi = __shfl_sync(kAll, tap.dz, col);
    const int64_t plane = static_cast<int64_t>(ao.extent) * ai.extent;
    const int row0 = lane / kWidth;
    const int row1 = rows + row0;
    const int64_t off0 = static_cast<int64_t>(__shfl_sync(kAll, tap.index, row0)) * ai.extent + v;
    const int64_t off1 = static_cast<int64_t>(__shfl_sync(kAll, tap.index, row1)) * ai.extent + v;
    const float wo0 = __shfl_sync(kAll, tap.w, row0);
    const float dwo0 = __shfl_sync(kAll, tap.dz, row0);
    const float wo1 = __shfl_sync(kAll, tap.w, row1);
    const float dwo1 = __shfl_sync(kAll, tap.dz, row1);

    // Issue all four grid loads back-to-back to overlap memory latency with carrier prep.
    const float2 q00 = __ldg(grad_grid_pair + off0);
    const float2 q01 = __ldg(grad_grid_pair + off1);
    const float2 q10 = __ldg(grad_grid_pair + plane + off0);
    const float2 q11 = __ldg(grad_grid_pair + plane + off1);

    const float4 v1 = __ldg(src + 1);
    const float4 v2 = __ldg(src + 2);
    const int b = bc >> 1;
    const int c = bc & 1;
    const float co = b ? v1.z : v1.x;
    const float so = b ? v1.w : v1.y;
    const float ci = c ? v2.z : v2.x;
    const float si = c ? v2.w : v2.y;
    const float cr0 = fmaf(-so, si, co * ci);
    const float ci0 = fmaf(co, si, so * ci);
    const float cr1 = fmaf(so, si, co * ci);
    const float ci1 = fmaf(-co, si, so * ci);
    const float rate_o = b ? ao.high_rate : ao.low_rate;
    const float rate_i = c ? ai.high_rate : ai.low_rate;

    const float re0 = fmaf(wo1, q01.x, wo0 * q00.x);
    const float im0 = fmaf(wo1, q01.y, wo0 * q00.y);
    const float dre0 = fmaf(dwo1, q01.x, dwo0 * q00.x);
    const float dim0 = fmaf(dwo1, q01.y, dwo0 * q00.y);
    const float re1 = fmaf(wo1, q11.x, wo0 * q10.x);
    const float im1 = fmaf(wo1, q11.y, wo0 * q10.y);
    const float dre1 = fmaf(dwo1, q11.x, dwo0 * q10.x);
    const float dim1 = fmaf(dwo1, q11.y, dwo0 * q10.y);

    const float dot_sum = fmaf(cr0, re0, ci0 * im0) + fmaf(cr1, re1, ci1 * im1);
    const float phase0 = fmaf(cr0, im0, -ci0 * re0);
    const float phase1 = fmaf(cr1, im1, -ci1 * re1);
    const float dzo_raw = fmaf(cr0, dre0, ci0 * dim0) + fmaf(cr1, dre1, ci1 * dim1);

    // Band gains (g, d_out, d_in) are uniform across the warp and both local_h planes,
    // so only 3 warp reductions are needed instead of 5.
    const float s_dot = sum_warp(wi * dot_sum);
    const float s_dzo = sum_warp(wi * fmaf(rate_o, phase0 + phase1, dzo_raw));
    const float s_dzi = sum_warp(fmaf(wi * rate_i, phase0 - phase1, dwi * dot_sum));

    if (lane == 0) {
        const float a = params[atom * 5];
        const float4 v3 = __ldg(src + 3);
        const float go = b ? v3.y : v3.x;
        const float dgo = b ? -v3.x : v3.y;
        const float gi = c ? v3.w : v3.z;
        const float dgi = c ? -v3.z : v3.w;
        const float g = go * gi;
        const float ag = a * g;
        float* dp = grad_params + atom * 5;
        if (bc == 0) {
            dp[0] = g * s_dot;
            dp[1] = ag * s_dzo;
            dp[2] = (a * dgo * gi) * s_dot;
            dp[3] = ag * s_dzi;
            dp[4] = (a * go * dgi) * s_dot;
        } else {
            dp[0] += g * s_dot;
            dp[1] += ag * s_dzo;
            dp[2] += (a * dgo * gi) * s_dot;
            dp[3] += ag * s_dzi;
            dp[4] += (a * go * dgi) * s_dot;
        }
    }
}

inline unsigned block_count(int64_t atoms) {
    constexpr int per_block = kThreads / 32;
    return static_cast<unsigned>((atoms + per_block - 1) / per_block);
}

}  // namespace atom_detail

// Caller provides an initially zero complex64 [8, Mo, Mi] grid.
// Gather overwrites the complete FP32 [A, 5] gradient.
template <bool Compact>
inline void spread(
    const at::Tensor& p, at::Tensor& grid, int no, int ni, cudaStream_t stream
) {
    if (!p.size(0)) return;
    atom_detail::stencil<false, Compact>
        <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
            p.data_ptr<float>(), p.size(0),
            atom_detail::axis<Compact>(no), atom_detail::axis<Compact>(ni),
            reinterpret_cast<float2*>(grid.data_ptr<c10::complex<float>>()), nullptr, nullptr, nullptr
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Compact>
inline void gather(
    const at::Tensor& p, const at::Tensor& grad_grid, at::Tensor& grad_p,
    int no, int ni, cudaStream_t stream
) {
    if (!p.size(0)) return;
    atom_detail::stencil<true, Compact>
        <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
            p.data_ptr<float>(), p.size(0),
            atom_detail::axis<Compact>(no), atom_detail::axis<Compact>(ni),
            nullptr, reinterpret_cast<const float2*>(grad_grid.data_ptr<c10::complex<float>>()),
            grad_p.data_ptr<float>(), nullptr
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace torchcst::split_fourier::weight_grid_detail
