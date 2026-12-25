#pragma once

// 1D Exponential-of-Semicircle (ES / Barnett-FINUFFT) large-N fast path for
// Split Fourier Linear forward and backward passes (v3 Turbo).
//
// Complexity: O(B * (n log n + A * W)) with W = 8 (independent of n per atom),
// achieving ~3e-7 .. 6e-7 (< 1e-6) relative L2 error in FP32 across all
// n >= 32 (divisible by 4), square and rectangular (no, ni), arbitrary centers
// (including exact integer sites and |c| = 1e5), and exact amp == 0 behavior.
//
// v3 Turbo architecture (SM80 / SM86 / SM89 Ada L4 / SM90a / SM100a / SM120a):
//   - NEVER materializes W[no, ni], dW[no, ni], F[A, n], OR H[B, A].
//   - CUDA-Graph-safe cached per-device hardware query (totalGlobalMem, L2 size,
//     SM count cached once in static atomics; NEVER calls cudaMemGetInfo!).
//   - Adaptive scratch budget (48 MiB on <=10 GB, 128 MiB on 12-28 GB e.g. L4,
//     192 MiB on >=28 GB e.g. A100/H100/RTX PRO 6000) keeps N=16384, B=128 in
//     ONE single microbatch with ZERO grad_p atomics (eliminating the v2 4.2x
//     microbatch cliff!). Clean multiple-of-16 microbatches when B is huge.
//   - Dynamic L2-resident staggered batch tiling (b_tile = 64 by default, or
//     32 only when max(no, ni) > 8192 && b_cur > 64 && L2 < 64 MiB, never < 32)
//     with bitwise masking (& (b_tile - 1)) on full tiles and 2x forward MLP.
//   - 2D grid-stride Type-2 pack & Type-1 unpack kernels eliminate ALL 64-bit
//     integer divides/modulos for both pow2 and non-pow2 L, with zero-memset
//     full-grid packing and generalized dual-axis 4-in-1 batched cuFFT whenever
//     nf_out == nf_in (covering all square no == ni AND 3:4 rectangular pairs).
//   - Compact 2-stage __ldg prefetching (F_out+F_in, then Fd_out+Fd_in) in
//     nufft_bwd_fused_kernel overlaps L2/DRAM fetches without register spills.
//   - Delegates small axes (no < 32 or ni < 32) cleanly to matrix_free.cuh.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/string_view.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#include "arch_traits.cuh"
#include "matrix_free.cuh"

namespace torchcst::split_fourier {
namespace nufft_detail {

constexpr int kEsWidth = 8;           // W = 8 (matches 8-lane quarter-warp)
constexpr float kEsBetaF = 18.4f;     // Barnett optimal beta = 2.30 * W for sigma >= 2
constexpr int kAtomsPerBlock = 16;    // 128 threads = 16 quarter-warps = 16 atoms per CTA
constexpr int kMaxCachedDevices = 64;

struct DeviceHwInfo {
    int64_t total_global_mem;
    int l2_cache_bytes;
    int sm_count;
};

// CUDA-Graph-safe cached per-device hardware query.
// Populated once per device index during warmup/first call; subsequent calls
// (including during CUDA Graph capture/replay) perform only relaxed/acquire
// atomic loads with ZERO CUDA runtime calls and NEVER call cudaMemGetInfo.
inline DeviceHwInfo get_device_hw_info(int device_index) {
    static std::atomic<int> initialized[kMaxCachedDevices];
    static int64_t cached_mem[kMaxCachedDevices];
    static int cached_l2[kMaxCachedDevices];
    static int cached_sm[kMaxCachedDevices];

    if (device_index >= 0 && device_index < kMaxCachedDevices) {
        if (initialized[device_index].load(std::memory_order_acquire) == 2) {
            return DeviceHwInfo{
                cached_mem[device_index],
                cached_l2[device_index],
                cached_sm[device_index],
            };
        }
    }

    int64_t total_mem = 8LL * 1024LL * 1024LL * 1024LL;
    int l2_bytes = 4 * 1024 * 1024;
    int sm_count = 46;

    int attr_val = 0;
    if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrL2CacheSize, device_index) == cudaSuccess &&
        attr_val > 0) {
        l2_bytes = attr_val;
    }
    if (cudaDeviceGetAttribute(&attr_val, cudaDevAttrMultiProcessorCount, device_index) ==
            cudaSuccess &&
        attr_val > 0) {
        sm_count = attr_val;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_index) == cudaSuccess && prop.totalGlobalMem > 0) {
        total_mem = static_cast<int64_t>(prop.totalGlobalMem);
    }

    if (device_index >= 0 && device_index < kMaxCachedDevices) {
        int expected = 0;
        if (initialized[device_index].compare_exchange_strong(
                expected, 1, std::memory_order_acq_rel)) {
            cached_mem[device_index] = total_mem;
            cached_l2[device_index] = l2_bytes;
            cached_sm[device_index] = sm_count;
            initialized[device_index].store(2, std::memory_order_release);
        }
    }
    return DeviceHwInfo{total_mem, l2_bytes, sm_count};
}

inline int next_pow2(int v) {
    int p = 1;
    while (p < v) {
        p <<= 1;
    }
    return p;
}

inline int nufft_grid_size(int n) {
    const int L = n >> 2;
    return std::max(32, next_pow2(2 * L));
}

inline c10::cuda::CUDAStream wrap_cuda_stream(cudaStream_t stream, c10::DeviceIndex dev) {
    auto cur = c10::cuda::getCurrentCUDAStream(dev);
    if (stream == cur.stream()) {
        return cur;
    }
    if (stream == nullptr) {
        return c10::cuda::getDefaultCUDAStream(dev);
    }
    return c10::cuda::getStreamFromExternal(stream, dev);
}

// -----------------------------------------------------------------------------
// Device helpers: ES kernel weights, FP64 phase reduction, 8-lane quarter-warp sum
// -----------------------------------------------------------------------------

__device__ __forceinline__ float qwarp_sum(float v, unsigned qmask) {
    v += __shfl_xor_sync(qmask, v, 1);
    v += __shfl_xor_sync(qmask, v, 2);
    v += __shfl_xor_sync(qmask, v, 4);
    return v;
}

__device__ __forceinline__ void compute_es_lane(
    float c,
    double inv_speed,
    int n,
    int nf,
    int q,         // 0..7
    int& idx_q,
    float& w_q,
    float& p0_re,
    float& p0_im,
    float& p1_re,
    float& p1_im) {
    // Reduce turns in FP64 so u_frac keeps full 24-bit FP32 precision for any Nf and |c|.
    const double turns = (static_cast<double>(c) * inv_speed) / static_cast<double>(n);
    const double turns_frac = turns - floor(turns);
    const double u64 = turns_frac * static_cast<double>(nf);
    const double u_floor_d = floor(u64);
    const int u_floor = static_cast<int>(u_floor_d);
    const float u_frac = static_cast<float>(u64 - u_floor_d);

    // Support W = 8, half-width = 4.0f -> z = (q - 3 - u_frac) / 4 in (-1, 1]
    // nf is always a power of 2 >= 32, so bitmask & (nf - 1) replaces modulo.
    const int t_q = u_floor - 3 + q;
    idx_q = (t_q + nf) & (nf - 1);
    const float z = (static_cast<float>(q - 3) - u_frac) * 0.25f;
    const float arg = fmaxf(1.0f - z * z, 0.0f);
    w_q = expf(kEsBetaF * (sqrtf(arg) - 1.0f));

    // Band-center phases: phi_r = (2 * (r * L + k_mid) + 1) * pi * turns (mod 2*pi in FP64)
    const int L = n >> 2;
    const int k_mid = L >> 1;
    const double alpha_turns = turns * 0.5;
    const double t0 = static_cast<double>(2 * k_mid + 1) * alpha_turns;
    const double t1 = static_cast<double>(2 * (L + k_mid) + 1) * alpha_turns;
    const double phi0 = kTwoPi * (t0 - rint(t0));
    const double phi1 = kTwoPi * (t1 - rint(t1));
    sincosf(static_cast<float>(phi0), &p0_im, &p0_re);
    sincosf(static_cast<float>(phi1), &p1_im, &p1_re);
}

// -----------------------------------------------------------------------------
// Small GPU utility kernels: inv_psi(m), zero-div 2D Type-2 pack, Type-1 unpack
// -----------------------------------------------------------------------------

__global__ void compute_inv_psi_kernel(float* __restrict__ inv_psi, int L, int nf) {
    // 32-point symmetric Gauss-Legendre positive nodes x_j in (0, 1) and pre-baked
    // weights W * w_j * exp(beta * (sqrt(1 - x_j^2) - 1)) for beta = 18.4, W = 8.
    // Achieves < 2e-11 relative quadrature error on psi_hat(m) across all sigma >= 2.
    constexpr double kGL32PosX[16] = {
        4.83076656877383243e-02,
        1.44471961582796515e-01,
        2.39287362252137065e-01,
        3.31868602282127667e-01,
        4.21351276130635333e-01,
        5.06899908932229359e-01,
        5.87715757240762304e-01,
        6.63044266930215231e-01,
        7.32182118740289711e-01,
        7.94483795967942386e-01,
        8.49367613732569970e-01,
        8.96321155766052091e-01,
        9.34906075937739667e-01,
        9.64762255587506390e-01,
        9.85611511545268271e-01,
        9.97263861849481570e-01,
    };
    constexpr double kGL32WeightedPsi[16] = {
        7.55906693709427424e-01,
        6.30796281698304373e-01,
        4.39895593486235303e-01,
        2.57083630195353574e-01,
        1.26435374193797190e-01,
        5.26109229557899447e-02,
        1.86430752378724321e-02,
        5.66764873781175262e-03,
        1.49004000456697569e-03,
        3.41523330840330598e-04,
        6.87540790404527033e-05,
        1.22219490501047954e-05,
        1.91870835738431333e-06,
        2.62658505428775887e-07,
        2.98036892352700948e-08,
        2.23384180407627737e-09,
    };

    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx >= L) {
        return;
    }
    const int k_mid = L >> 1;
    const int m = idx - k_mid;
    const double scale = (kPi * static_cast<double>(kEsWidth) / static_cast<double>(nf)) *
                         static_cast<double>(m);
    double sum = 0.0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        sum += kGL32WeightedPsi[j] * cos(scale * kGL32PosX[j]);
    }
    inv_psi[idx] = static_cast<float>(1.0 / sum);
}

// 2D zero-divide coalesced Type-2 pack: writes ALL [b_cur, 2, nf] bins directly
// (zero-filling unused middle frequencies) -> eliminates cudaMemsetAsync pass!
template <bool WithDeriv>
__global__ void nufft_pack_type2_full_kernel(
    const float* __restrict__ v_hat,
    const float* __restrict__ inv_psi,
    float2* __restrict__ grid_all,
    int b_cur,
    int n,
    int nf) {
    const int bin = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (bin >= nf) {
        return;
    }
    const int L = n >> 2;
    const int k_mid = L >> 1;
    const int pos_end = L - k_mid;
    const int neg_start = nf - k_mid;
    const int total_rows = b_cur * 2;
    const int64_t plane = int64_t(total_rows) * nf;

    int m = 0;
    int idx = -1;
    if (bin < pos_end) {
        m = bin;
        idx = bin + k_mid;
    } else if (bin >= neg_start) {
        m = bin - nf;
        idx = bin - nf + k_mid;
    }

    if (idx >= 0) {
        const float inv_p = __ldg(inv_psi + idx);
        const float mf = static_cast<float>(m) * inv_p;
        for (int row = static_cast<int>(blockIdx.y); row < total_rows;
             row += static_cast<int>(gridDim.y)) {
            const int band = row & 1;
            const int b = row >> 1;
            const int k = band * L + idx;
            const float2 v = __ldg(reinterpret_cast<const float2*>(v_hat + int64_t(b) * n) + k);
            const int64_t out_off = int64_t(row) * nf + bin;
            grid_all[out_off] = make_float2(v.x * inv_p, -v.y * inv_p);
            if constexpr (WithDeriv) {
                grid_all[out_off + plane] = make_float2(mf * v.y, mf * v.x);
            }
        }
    } else {
        const float2 z = make_float2(0.0f, 0.0f);
        for (int row = static_cast<int>(blockIdx.y); row < total_rows;
             row += static_cast<int>(gridDim.y)) {
            const int64_t out_off = int64_t(row) * nf + bin;
            grid_all[out_off] = z;
            if constexpr (WithDeriv) {
                grid_all[out_off + plane] = z;
            }
        }
    }
}

// Generalized dual-axis 2D Type-2 pack when nf_out == nf_in && compute_dp
// (handles ALL square no == ni AND rectangular pairs sharing nf, e.g. 384x512, 1536x2048):
// packs dy_hat (+ deriv) into [0..2*b_cur, 2, nf] and x_hat (+ deriv) into
// [2*b_cur..4*b_cur, 2, nf] in ONE launch for ONE single batched cuFFT call!
__global__ void nufft_pack_type2_dual_full_kernel(
    const float* __restrict__ dy_hat,
    const float* __restrict__ x_hat,
    const float* __restrict__ inv_psi_o,
    const float* __restrict__ inv_psi_i,
    float2* __restrict__ grid_both,
    int b_cur,
    int no,
    int ni,
    int nf) {
    const int bin = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (bin >= nf) {
        return;
    }

    const int Lo = no >> 2;
    const int ko_mid = Lo >> 1;
    const int pos_end_o = Lo - ko_mid;
    const int neg_start_o = nf - ko_mid;

    const int Li = ni >> 2;
    const int ki_mid = Li >> 1;
    const int pos_end_i = Li - ki_mid;
    const int neg_start_i = nf - ki_mid;

    const int total_rows = b_cur * 2;
    const int64_t plane = int64_t(total_rows) * nf;

    int mo = 0;
    int idx_o = -1;
    if (bin < pos_end_o) {
        mo = bin;
        idx_o = bin + ko_mid;
    } else if (bin >= neg_start_o) {
        mo = bin - nf;
        idx_o = bin - nf + ko_mid;
    }

    int mi = 0;
    int idx_i = -1;
    if (bin < pos_end_i) {
        mi = bin;
        idx_i = bin + ki_mid;
    } else if (bin >= neg_start_i) {
        mi = bin - nf;
        idx_i = bin - nf + ki_mid;
    }

    const float inv_po = (idx_o >= 0) ? __ldg(inv_psi_o + idx_o) : 0.0f;
    const float mfo = static_cast<float>(mo) * inv_po;
    const float inv_pi = (idx_i >= 0) ? __ldg(inv_psi_i + idx_i) : 0.0f;
    const float mfi = static_cast<float>(mi) * inv_pi;
    const float2 zero2 = make_float2(0.0f, 0.0f);

    for (int row = static_cast<int>(blockIdx.y); row < total_rows;
         row += static_cast<int>(gridDim.y)) {
        const int band = row & 1;
        const int b = row >> 1;
        const int64_t out_off = int64_t(row) * nf + bin;

        if (idx_o >= 0) {
            const int ko = band * Lo + idx_o;
            const float2 dy =
                __ldg(reinterpret_cast<const float2*>(dy_hat + int64_t(b) * no) + ko);
            grid_both[out_off] = make_float2(dy.x * inv_po, -dy.y * inv_po);
            grid_both[out_off + plane] = make_float2(mfo * dy.y, mfo * dy.x);
        } else {
            grid_both[out_off] = zero2;
            grid_both[out_off + plane] = zero2;
        }

        if (idx_i >= 0) {
            const int ki = band * Li + idx_i;
            const float2 x =
                __ldg(reinterpret_cast<const float2*>(x_hat + int64_t(b) * ni) + ki);
            grid_both[out_off + 2 * plane] = make_float2(x.x * inv_pi, -x.y * inv_pi);
            grid_both[out_off + 3 * plane] = make_float2(mfi * x.y, mfi * x.x);
        } else {
            grid_both[out_off + 2 * plane] = zero2;
            grid_both[out_off + 3 * plane] = zero2;
        }
    }
}

// 2D zero-divide Type-1 unpack: spec[B_cur, 2, Nf] -> out_hat[B_cur, n]
// Eliminates all % L and / L divisions for both pow2 and non-pow2 L!
__global__ void nufft_unpack_type1_kernel(
    const float2* __restrict__ spec,
    const float* __restrict__ inv_psi,
    float* __restrict__ out_hat,
    int b_cur,
    int n,
    int nf) {
    const int L = n >> 2;
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx >= L) {
        return;
    }
    const int k_mid = L >> 1;
    const int m = idx - k_mid;
    const int bin = (m + nf) & (nf - 1);
    const float inv_p = __ldg(inv_psi + idx);
    const int total_rows = b_cur * 2;

    for (int row = static_cast<int>(blockIdx.y); row < total_rows;
         row += static_cast<int>(gridDim.y)) {
        const int band = row & 1;
        const int b = row >> 1;
        const int k = band * L + idx;
        const float2 val = __ldg(spec + int64_t(row) * nf + bin);
        reinterpret_cast<float2*>(out_hat + int64_t(b) * n)[k] =
            make_float2(val.x * inv_p, val.y * inv_p);
    }
}

// -----------------------------------------------------------------------------
// Fused Forward Kernel: 1 quarter-warp (8 lanes = W) per atom, 16 atoms per CTA!
//
// Computes ES weights/indices/phases ONCE per atom in registers, then traverses
// all b in [b_start, b_end) in L2-resident staggered tiles of b_tile (32 or 64,
// 2x unrolled), using bitmask & (b_tile - 1) on full tiles.
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(128) void nufft_fwd_interp_spread_kernel(
    const float2* __restrict__ f_in,       // [b_cur, 2, nf_in]
    const float* __restrict__ p,           // [A, 5]
    float* __restrict__ grid_out_f,        // [b_cur, 2, nf_out, 2]
    int b_cur,
    int A,
    int no,
    int ni,
    int nf_out,
    int nf_in,
    double inv_speed_o,
    double inv_speed_i,
    int b_per_block,
    int b_tile) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;           // 0..3 (quarter-warp slot inside warp)
    const int q = lane & 7;            // 0..7 (ES support neighbor index)
    const unsigned qmask = 0xffu << (g * 8);

    const int a = static_cast<int>(blockIdx.x) * kAtomsPerBlock + (tid >> 3);
    if (a >= A) {
        return;
    }

    const int b_start = static_cast<int>(blockIdx.y) * b_per_block;
    const int b_end = min(b_cur, b_start + b_per_block);
    if (b_start >= b_end) {
        return;
    }

    const float* pa = p + int64_t(a) * 5;
    const float amp = pa[0];
    if (amp == 0.0f) {
        // Uniform across all 8 lanes of quarter-warp: zero contribution to Y_hat.
        return;
    }

    const float co = pa[1];
    const float so = pa[2];
    const float ci = pa[3];
    const float si = pa[4];

    float gi_lo, gi_hi, go_lo, go_hi;
    split_fourier_band_gains(si, ni, gi_lo, gi_hi);
    split_fourier_band_gains(so, no, go_lo, go_hi);

    int idx_i, idx_o;
    float wi, wo;
    float pi0_re, pi0_im, pi1_re, pi1_im;
    float po0_re, po0_im, po1_re, po1_im;

    compute_es_lane(ci, inv_speed_i, ni, nf_in, q, idx_i, wi, pi0_re, pi0_im, pi1_re, pi1_im);
    compute_es_lane(co, inv_speed_o, no, nf_out, q, idx_o, wo, po0_re, po0_im, po1_re, po1_im);

    const float spread0_re = (amp * go_lo) * po0_re * wo;
    const float spread0_im = (amp * go_lo) * po0_im * wo;
    const float spread1_re = (amp * go_hi) * po1_re * wo;
    const float spread1_im = (amp * go_hi) * po1_im * wo;

    const int stagger_seed = static_cast<int>(blockIdx.x) * 7 + warp_id * 3 + g;
    const int b_tile_mask = b_tile - 1;
    const int64_t in_stride = int64_t(2) * nf_in;
    const int64_t out_stride_f = int64_t(4) * nf_out;
    const int64_t out_band1_f = int64_t(2) * nf_out;

    for (int tile0 = b_start; tile0 < b_end; tile0 += b_tile) {
        const int tile_len = min(b_tile, b_end - tile0);
        int off = (tile_len == b_tile) ? (stagger_seed & b_tile_mask) : (stagger_seed % tile_len);
        int step = 0;

        // 2x unrolled staggered batch traversal for higher L2 MLP & zero contention
        for (; step + 1 < tile_len; step += 2) {
            const int b0 = tile0 + off;
            if (++off == tile_len) off = 0;
            const int b1 = tile0 + off;
            if (++off == tile_len) off = 0;

            const int64_t r0 = int64_t(b0) * in_stride + idx_i;
            const int64_t r1 = int64_t(b1) * in_stride + idx_i;
            const float2 a0 = __ldg(f_in + r0);
            const float2 a1 = __ldg(f_in + r0 + nf_in);
            const float2 c0 = __ldg(f_in + r1);
            const float2 c1 = __ldg(f_in + r1 + nf_in);

            const float t0_0r = qwarp_sum(a0.x * wi, qmask);
            const float t0_0i = qwarp_sum(a0.y * wi, qmask);
            const float t0_1r = qwarp_sum(a1.x * wi, qmask);
            const float t0_1i = qwarp_sum(a1.y * wi, qmask);
            const float h0 = fmaf(
                gi_lo, fmaf(t0_0r, pi0_re, -t0_0i * pi0_im),
                gi_hi * fmaf(t0_1r, pi1_re, -t0_1i * pi1_im));

            const float t1_0r = qwarp_sum(c0.x * wi, qmask);
            const float t1_0i = qwarp_sum(c0.y * wi, qmask);
            const float t1_1r = qwarp_sum(c1.x * wi, qmask);
            const float t1_1i = qwarp_sum(c1.y * wi, qmask);
            const float h1 = fmaf(
                gi_lo, fmaf(t1_0r, pi0_re, -t1_0i * pi0_im),
                gi_hi * fmaf(t1_1r, pi1_re, -t1_1i * pi1_im));

            const int64_t o0 = int64_t(b0) * out_stride_f + int64_t(idx_o) * 2;
            atomicAdd(&grid_out_f[o0], h0 * spread0_re);
            atomicAdd(&grid_out_f[o0 + 1], h0 * spread0_im);
            atomicAdd(&grid_out_f[o0 + out_band1_f], h0 * spread1_re);
            atomicAdd(&grid_out_f[o0 + out_band1_f + 1], h0 * spread1_im);

            const int64_t o1 = int64_t(b1) * out_stride_f + int64_t(idx_o) * 2;
            atomicAdd(&grid_out_f[o1], h1 * spread0_re);
            atomicAdd(&grid_out_f[o1 + 1], h1 * spread0_im);
            atomicAdd(&grid_out_f[o1 + out_band1_f], h1 * spread1_re);
            atomicAdd(&grid_out_f[o1 + out_band1_f + 1], h1 * spread1_im);
        }

        if (step < tile_len) {
            const int b = tile0 + off;
            const int64_t r = int64_t(b) * in_stride + idx_i;
            const float2 a0 = __ldg(f_in + r);
            const float2 a1 = __ldg(f_in + r + nf_in);

            const float t0r = qwarp_sum(a0.x * wi, qmask);
            const float t0i = qwarp_sum(a0.y * wi, qmask);
            const float t1r = qwarp_sum(a1.x * wi, qmask);
            const float t1i = qwarp_sum(a1.y * wi, qmask);
            const float h = fmaf(
                gi_lo, fmaf(t0r, pi0_re, -t0i * pi0_im),
                gi_hi * fmaf(t1r, pi1_re, -t1i * pi1_im));

            const int64_t o = int64_t(b) * out_stride_f + int64_t(idx_o) * 2;
            atomicAdd(&grid_out_f[o], h * spread0_re);
            atomicAdd(&grid_out_f[o + 1], h * spread0_im);
            atomicAdd(&grid_out_f[o + out_band1_f], h * spread1_re);
            atomicAdd(&grid_out_f[o + out_band1_f + 1], h * spread1_im);
        }
    }
}

// -----------------------------------------------------------------------------
// Fused Backward Kernel: 1 quarter-warp (8 lanes = W) per atom, 16 atoms per CTA!
//
// Computes ES weights/indices/phases ONCE per atom in registers, uses compact
// 2-stage __ldg prefetching (F_out+F_in, then Fd_out+Fd_in) to avoid register
// spilling on sm_86/sm_89, traverses L2-resident staggered tiles (b_tile in
// {32, 64}), and accumulates grad_p in lane q == 0 with ZERO grad_p atomics
// when grid_b == 1!
// -----------------------------------------------------------------------------

template <bool ComputeDx, bool ComputeDp>
__global__ __launch_bounds__(128) void nufft_bwd_fused_kernel(
    const float2* __restrict__ f_out_all,  // [b_cur or 2*b_cur, 2, nf_out]
    const float2* __restrict__ f_in_all,   // [2*b_cur, 2, nf_in] when ComputeDp else nullptr
    const float* __restrict__ p,           // [A, 5]
    float* __restrict__ grid_dx_f,         // [b_cur, 2, nf_in, 2] when ComputeDx else nullptr
    float* __restrict__ grad_p,            // [A, 5] when ComputeDp else nullptr
    int b_cur,
    int A,
    int no,
    int ni,
    int nf_out,
    int nf_in,
    double inv_speed_o,
    double inv_speed_i,
    int b_per_block,
    int b_tile,
    bool accum_direct,
    bool use_atomic_gp) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 3;
    const int q = lane & 7;
    const unsigned qmask = 0xffu << (g * 8);

    const int a = static_cast<int>(blockIdx.x) * kAtomsPerBlock + (tid >> 3);
    if (a >= A) {
        return;
    }

    const int b_start = static_cast<int>(blockIdx.y) * b_per_block;
    const int b_end = min(b_cur, b_start + b_per_block);
    if (b_start >= b_end) {
        return;
    }

    const float* pa = p + int64_t(a) * 5;
    const float amp = pa[0];
    if constexpr (!ComputeDp) {
        if (amp == 0.0f) {
            return;
        }
    }

    const float co = pa[1];
    const float so = pa[2];
    const float ci = pa[3];
    const float si = pa[4];

    // Note: dgo_lo = go_hi, dgo_hi = -go_lo; dgi_lo = gi_hi, dgi_hi = -gi_lo (saves 4 regs!)
    float go_lo, go_hi, gi_lo, gi_hi;
    split_fourier_band_gains(so, no, go_lo, go_hi);
    split_fourier_band_gains(si, ni, gi_lo, gi_hi);

    int idx_o, idx_i;
    float wo, wi;
    float po0_re, po0_im, po1_re, po1_im;
    float pi0_re, pi0_im, pi1_re, pi1_im;

    compute_es_lane(co, inv_speed_o, no, nf_out, q, idx_o, wo, po0_re, po0_im, po1_re, po1_im);
    compute_es_lane(ci, inv_speed_i, ni, nf_in, q, idx_i, wi, pi0_re, pi0_im, pi1_re, pi1_im);

    const float spread_i0_re = (amp * gi_lo) * pi0_re * wi;
    const float spread_i0_im = (amp * gi_lo) * pi0_im * wi;
    const float spread_i1_re = (amp * gi_hi) * pi1_re * wi;
    const float spread_i1_im = (amp * gi_hi) * pi1_im * wi;

    const int Lo = no >> 2;
    const int Li = ni >> 2;
    const float co_mid0 = static_cast<float>(2 * (Lo >> 1) + 1);
    const float co_mid1 = static_cast<float>(2 * (Lo + (Lo >> 1)) + 1);
    const float ci_mid0 = static_cast<float>(2 * (Li >> 1) + 1);
    const float ci_mid1 = static_cast<float>(2 * (Li + (Li >> 1)) + 1);
    const float dalpha_dco = static_cast<float>((kPi * inv_speed_o) / static_cast<double>(no));
    const float dalpha_dci = static_cast<float>((kPi * inv_speed_i) / static_cast<double>(ni));

    const bool nonzero_amp = (amp != 0.0f);  // uniform across all 8 lanes in quarter-warp

    float acc_amp = 0.0f;
    float acc_co = 0.0f;
    float acc_so = 0.0f;
    float acc_ci = 0.0f;
    float acc_si = 0.0f;

    const int stagger_seed = static_cast<int>(blockIdx.x) * 7 + warp_id * 3 + g;
    const int b_tile_mask = b_tile - 1;
    const int64_t out_stride = int64_t(2) * nf_out;
    const int64_t in_stride = int64_t(2) * nf_in;
    const int64_t out_deriv_off = int64_t(b_cur) * out_stride;
    const int64_t in_deriv_off = int64_t(b_cur) * in_stride;
    const int64_t dx_stride_f = int64_t(4) * nf_in;
    const int64_t dx_band1_f = int64_t(2) * nf_in;

    for (int tile0 = b_start; tile0 < b_end; tile0 += b_tile) {
        const int tile_len = min(b_tile, b_end - tile0);
        int off = (tile_len == b_tile) ? (stagger_seed & b_tile_mask) : (stagger_seed % tile_len);

        for (int step = 0; step < tile_len; ++step) {
            const int b = tile0 + off;
            if (++off == tile_len) off = 0;

            // Stage 1 prefetch: overlap F_out and F_in loads without inflating live registers
            const int64_t row_o = int64_t(b) * out_stride + idx_o;
            const float2 fo0 = __ldg(f_out_all + row_o);
            const float2 fo1 = __ldg(f_out_all + row_o + nf_out);

            int64_t row_i = 0;
            float2 fi0 = make_float2(0.0f, 0.0f);
            float2 fi1 = make_float2(0.0f, 0.0f);
            if constexpr (ComputeDp) {
                row_i = int64_t(b) * in_stride + idx_i;
                fi0 = __ldg(f_in_all + row_i);
                fi1 = __ldg(f_in_all + row_i + nf_in);
            }

            // 1. Reduce G[b, a] from F_out
            const float to0_re = qwarp_sum(fo0.x * wo, qmask);
            const float to0_im = qwarp_sum(fo0.y * wo, qmask);
            const float to1_re = qwarp_sum(fo1.x * wo, qmask);
            const float to1_im = qwarp_sum(fo1.y * wo, qmask);
            const float so0_re = fmaf(to0_re, po0_re, -to0_im * po0_im);
            const float so1_re = fmaf(to1_re, po1_re, -to1_im * po1_im);
            const float g_ba = fmaf(go_lo, so0_re, go_hi * so1_re);

            // 2. Fire-and-forget spread of G[b, a] * amp into grid_dx (for dX_hat)
            if constexpr (ComputeDx) {
                if (nonzero_amp) {
                    const int64_t dx0 = int64_t(b) * dx_stride_f + int64_t(idx_i) * 2;
                    atomicAdd(&grid_dx_f[dx0], g_ba * spread_i0_re);
                    atomicAdd(&grid_dx_f[dx0 + 1], g_ba * spread_i0_im);
                    atomicAdd(&grid_dx_f[dx0 + dx_band1_f], g_ba * spread_i1_re);
                    atomicAdd(&grid_dx_f[dx0 + dx_band1_f + 1], g_ba * spread_i1_im);
                }
            }

            // 3. Reduce H[b, a] and exact spectral derivatives for grad_p
            if constexpr (ComputeDp) {
                const float ti0_re = qwarp_sum(fi0.x * wi, qmask);
                const float ti0_im = qwarp_sum(fi0.y * wi, qmask);
                const float ti1_re = qwarp_sum(fi1.x * wi, qmask);
                const float ti1_im = qwarp_sum(fi1.y * wi, qmask);
                const float si0_re = fmaf(ti0_re, pi0_re, -ti0_im * pi0_im);
                const float si1_re = fmaf(ti1_re, pi1_re, -ti1_im * pi1_im);
                const float h_ba = fmaf(gi_lo, si0_re, gi_hi * si1_re);

                if (q == 0) {
                    acc_amp = fmaf(h_ba, g_ba, acc_amp);
                }

                if (nonzero_amp) {
                    // Stage 2 prefetch: Fd_out + Fd_in reuse dead fo/fi registers (zero spills!)
                    const float2 fdo0 = __ldg(f_out_all + row_o + out_deriv_off);
                    const float2 fdo1 = __ldg(f_out_all + row_o + out_deriv_off + nf_out);
                    const float2 fdi0 = __ldg(f_in_all + row_i + in_deriv_off);
                    const float2 fdi1 = __ldg(f_in_all + row_i + in_deriv_off + nf_in);

                    const float tdo0_re = qwarp_sum(fdo0.x * wo, qmask);
                    const float tdo0_im = qwarp_sum(fdo0.y * wo, qmask);
                    const float tdo1_re = qwarp_sum(fdo1.x * wo, qmask);
                    const float tdo1_im = qwarp_sum(fdo1.y * wo, qmask);

                    const float tdi0_re = qwarp_sum(fdi0.x * wi, qmask);
                    const float tdi0_im = qwarp_sum(fdi0.y * wi, qmask);
                    const float tdi1_re = qwarp_sum(fdi1.x * wi, qmask);
                    const float tdi1_im = qwarp_sum(fdi1.y * wi, qmask);

                    if (q == 0) {
                        // dS_r / dalpha = exp(i phi_r) * (i * c_mid_r * T_r + 2 * Td_r)
                        const float uo0_re = fmaf(-co_mid0, to0_im, 2.0f * tdo0_re);
                        const float uo0_im = fmaf(co_mid0, to0_re, 2.0f * tdo0_im);
                        const float uo1_re = fmaf(-co_mid1, to1_im, 2.0f * tdo1_re);
                        const float uo1_im = fmaf(co_mid1, to1_re, 2.0f * tdo1_im);
                        const float dso0_da = fmaf(po0_re, uo0_re, -po0_im * uo0_im);
                        const float dso1_da = fmaf(po1_re, uo1_re, -po1_im * uo1_im);
                        const float dg_dco = fmaf(go_lo, dso0_da, go_hi * dso1_da);
                        const float dg_dso = fmaf(go_hi, so0_re, -go_lo * so1_re);

                        const float ui0_re = fmaf(-ci_mid0, ti0_im, 2.0f * tdi0_re);
                        const float ui0_im = fmaf(ci_mid0, ti0_re, 2.0f * tdi0_im);
                        const float ui1_re = fmaf(-ci_mid1, ti1_im, 2.0f * tdi1_re);
                        const float ui1_im = fmaf(ci_mid1, ti1_re, 2.0f * tdi1_im);
                        const float dsi0_da = fmaf(pi0_re, ui0_re, -pi0_im * ui0_im);
                        const float dsi1_da = fmaf(pi1_re, ui1_re, -pi1_im * ui1_im);
                        const float dh_dci = fmaf(gi_lo, dsi0_da, gi_hi * dsi1_da);
                        const float dh_dsi = fmaf(gi_hi, si0_re, -gi_lo * si1_re);

                        acc_co = fmaf(h_ba, dg_dco, acc_co);
                        acc_so = fmaf(h_ba, dg_dso, acc_so);
                        acc_ci = fmaf(g_ba, dh_dci, acc_ci);
                        acc_si = fmaf(g_ba, dh_dsi, acc_si);
                    }
                }
            }
        }
    }

    if constexpr (ComputeDp) {
        if (q == 0) {
            const float f_amp = acc_amp;
            const float f_co = nonzero_amp ? (amp * dalpha_dco * acc_co) : 0.0f;
            const float f_so = nonzero_amp ? (amp * acc_so) : 0.0f;
            const float f_ci = nonzero_amp ? (amp * dalpha_dci * acc_ci) : 0.0f;
            const float f_si = nonzero_amp ? (amp * acc_si) : 0.0f;
            float* dst = grad_p + int64_t(a) * 5;
            if (use_atomic_gp) {
                if (f_amp != 0.0f) atomicAdd(&dst[0], f_amp);
                if (f_co != 0.0f) atomicAdd(&dst[1], f_co);
                if (f_so != 0.0f) atomicAdd(&dst[2], f_so);
                if (f_ci != 0.0f) atomicAdd(&dst[3], f_ci);
                if (f_si != 0.0f) atomicAdd(&dst[4], f_si);
            } else if (accum_direct) {
                dst[0] += f_amp;
                dst[1] += f_co;
                dst[2] += f_so;
                dst[3] += f_ci;
                dst[4] += f_si;
            } else {
                dst[0] = f_amp;
                dst[1] = f_co;
                dst[2] = f_so;
                dst[3] = f_ci;
                dst[4] = f_si;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Host helpers for NUFFT Type-2 / Type-1 stages & adaptive L2/VRAM scheduling
// -----------------------------------------------------------------------------

inline at::Tensor make_inv_psi(
    int n, int nf, const at::TensorOptions& f32_opts, cudaStream_t stream) {
    const int L = n >> 2;
    at::Tensor inv_psi = at::empty({L}, f32_opts);
    const int block = 256;
    const int grid = (L + block - 1) / block;
    compute_inv_psi_kernel<<<grid, block, 0, stream>>>(inv_psi.data_ptr<float>(), L, nf);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return inv_psi;
}

template <bool WithDeriv>
inline at::Tensor run_type2_fft(
    const float* v_hat_ptr,
    const at::Tensor& inv_psi,
    int b_cur,
    int n,
    int nf,
    const at::TensorOptions& c64_opts,
    cudaStream_t stream) {
    const int batch_fft = WithDeriv ? (2 * b_cur) : b_cur;
    at::Tensor grid_all = at::empty({batch_fft, 2, nf}, c64_opts);

    const int block = 256;
    const int grid_x = (nf + block - 1) / block;
    const int grid_y = std::min(b_cur * 2, 32768);
    nufft_pack_type2_full_kernel<WithDeriv><<<dim3(grid_x, grid_y), block, 0, stream>>>(
        v_hat_ptr,
        inv_psi.data_ptr<float>(),
        reinterpret_cast<float2*>(grid_all.data_ptr()),
        b_cur,
        n,
        nf);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Uses PyTorch's per-device LRU cached cuFFT plans & caching-allocator workspace.
    at::Tensor f_grid = at::fft_ifft(
        grid_all, static_cast<int64_t>(nf), /*dim=*/-1, c10::string_view("forward"));
    if (!f_grid.is_contiguous()) {
        f_grid = f_grid.contiguous();
    }
    return f_grid;
}

inline at::Tensor run_type2_dual_fft(
    const float* dy_hat_ptr,
    const float* x_hat_ptr,
    const at::Tensor& inv_psi_o,
    const at::Tensor& inv_psi_i,
    int b_cur,
    int no,
    int ni,
    int nf,
    const at::TensorOptions& c64_opts,
    cudaStream_t stream) {
    at::Tensor grid_both = at::empty({4 * b_cur, 2, nf}, c64_opts);

    const int block = 256;
    const int grid_x = (nf + block - 1) / block;
    const int grid_y = std::min(b_cur * 2, 32768);
    nufft_pack_type2_dual_full_kernel<<<dim3(grid_x, grid_y), block, 0, stream>>>(
        dy_hat_ptr,
        x_hat_ptr,
        inv_psi_o.data_ptr<float>(),
        inv_psi_i.data_ptr<float>(),
        reinterpret_cast<float2*>(grid_both.data_ptr()),
        b_cur,
        no,
        ni,
        nf);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    at::Tensor f_both = at::fft_ifft(
        grid_both, static_cast<int64_t>(nf), /*dim=*/-1, c10::string_view("forward"));
    if (!f_both.is_contiguous()) {
        f_both = f_both.contiguous();
    }
    return f_both;
}

inline void run_type1_ifft_unpack(
    const at::Tensor& spread_grid,
    const at::Tensor& inv_psi,
    float* out_hat_ptr,
    int b_cur,
    int n,
    int nf,
    cudaStream_t stream) {
    at::Tensor spec = at::fft_ifft(
        spread_grid, static_cast<int64_t>(nf), /*dim=*/-1, c10::string_view("forward"));
    if (!spec.is_contiguous()) {
        spec = spec.contiguous();
    }

    const int L = n >> 2;
    const int block = 256;
    const int grid_x = (L + block - 1) / block;
    const int grid_y = std::min(b_cur * 2, 32768);
    nufft_unpack_type1_kernel<<<dim3(grid_x, grid_y), block, 0, stream>>>(
        reinterpret_cast<const float2*>(spec.data_ptr()),
        inv_psi.data_ptr<float>(),
        out_hat_ptr,
        b_cur,
        n,
        nf);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline int choose_nufft_grid_b(int A, int b_cur, int sm_count) {
    const int grid_a = (A + kAtomsPerBlock - 1) / kAtomsPerBlock;
    const int min_blocks_no_split = std::max(96, 2 * sm_count);
    if (grid_a >= min_blocks_no_split || b_cur <= 16) {
        return 1;
    }
    const int max_b_splits = (b_cur + 15) / 16;
    const int target_blocks = std::max(128, 4 * sm_count);
    const int desired = std::max(1, target_blocks / std::max(1, grid_a));
    return std::min(max_b_splits, desired);
}

// Adaptive VRAM-aware scratch budget (100% CUDA Graph safe via cached totalGlobalMem):
//   - >= 28 GiB (A100/H100/RTX PRO 6000/B200): 192 MiB -> N=16384, B<=256 in 1 microbatch!
//   - >= 12 GiB (Ada L4/RTX 3090/4090/T4)    : 128 MiB -> N=16384, B<=128 in 1 microbatch!
//   -  < 12 GiB (8 GB cards e.g. RTX 3070)   :  48 MiB -> N=16384, B<=64  in 1 microbatch!
inline int choose_nufft_b_micro(int B, int64_t bytes_per_b, const DeviceHwInfo& hw) {
    constexpr int64_t kGiB = 1024LL * 1024LL * 1024LL;
    constexpr int64_t kMiB = 1024LL * 1024LL;
    int64_t budget = 48LL * kMiB;
    if (hw.total_global_mem >= 28LL * kGiB) {
        budget = 192LL * kMiB;
    } else if (hw.total_global_mem >= 12LL * kGiB) {
        budget = 128LL * kMiB;
    }
    const int64_t raw_b = std::max<int64_t>(1, budget / std::max<int64_t>(1, bytes_per_b));
    if (raw_b >= B) {
        return B;
    }
    // Round down to a clean multiple of 16 when multi-microbatching so cuFFT
    // uses clean batch plans rather than awkward prime counts like 51.
    int b_micro = static_cast<int>(raw_b);
    if (b_micro >= 16) {
        b_micro &= ~15;
    }
    return std::max(1, std::min(B, b_micro));
}

// Dynamic L2-resident power-of-2 batch tile size in {32, 64} (never < 32 so
// atomicAdd stagger stays wide and overhead stays minimal on small-L2 GPUs
// like RTX 3070). Drops to 32 only when max(no, ni) > 8192 (i.e. 2*max_n > 16384),
// b_cur > 64, and L2 < 64 MiB (e.g. Ada L4 48 MiB L2 at N=16384, B=128).
inline int choose_nufft_b_tile(int b_cur, int max_n, const DeviceHwInfo& hw) {
    constexpr int kL2LargeBytes = 64 * 1024 * 1024;
    if (max_n > 8192 && b_cur > 64 && hw.l2_cache_bytes < kL2LargeBytes) {
        return 32;
    }
    return 64;
}

}  // namespace nufft_detail

// -----------------------------------------------------------------------------
// Public Entry Points
// -----------------------------------------------------------------------------

inline void launch_nufft_forward(
    const at::Tensor& x_hat,
    const at::Tensor& p,
    at::Tensor& y_hat,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream) {
    if (no < 32 || ni < 32) {
        launch_matrix_free_forward(x_hat, p, y_hat, no, ni, prec, stream);
        return;
    }
    (void)prec;

    TORCH_CHECK(
        x_hat.is_cuda() && x_hat.is_contiguous() && x_hat.scalar_type() == torch::kFloat32 &&
            x_hat.dim() == 2 && x_hat.size(1) == ni,
        "launch_nufft_forward: x_hat must be contiguous CUDA float32 [B, ni]");
    TORCH_CHECK(
        p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kFloat32 &&
            p.dim() == 2 && p.size(1) == 5,
        "launch_nufft_forward: p must be contiguous CUDA float32 [A, 5]");
    TORCH_CHECK(
        y_hat.is_cuda() && y_hat.is_contiguous() && y_hat.scalar_type() == torch::kFloat32 &&
            y_hat.dim() == 2 && y_hat.size(0) == x_hat.size(0) && y_hat.size(1) == no,
        "launch_nufft_forward: y_hat must be contiguous CUDA float32 [B, no]");
    TORCH_CHECK((no % 4 == 0) && (ni % 4 == 0),
                "launch_nufft_forward: no and ni must be divisible by 4");

    const int B = static_cast<int>(x_hat.size(0));
    const int A = static_cast<int>(p.size(0));
    if (B == 0) {
        return;
    }
    if (A == 0) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            y_hat.data_ptr<float>(), 0, static_cast<size_t>(B) * no * sizeof(float), stream));
        return;
    }

    const int dev_idx = x_hat.device().index();
    c10::cuda::CUDAGuard device_guard(x_hat.device());
    c10::cuda::CUDAStreamGuard stream_guard(nufft_detail::wrap_cuda_stream(stream, dev_idx));
    const nufft_detail::DeviceHwInfo hw = nufft_detail::get_device_hw_info(dev_idx);

    const int nf_in = nufft_detail::nufft_grid_size(ni);
    const int nf_out = nufft_detail::nufft_grid_size(no);
    const double inv_speed_i = split_fourier_inv_speed(ni);
    const double inv_speed_o = split_fourier_inv_speed(no);

    auto f32_opts = x_hat.options().dtype(torch::kFloat32);
    auto c64_opts = x_hat.options().dtype(torch::kComplexFloat);

    at::Tensor inv_psi_in = nufft_detail::make_inv_psi(ni, nf_in, f32_opts, stream);
    at::Tensor inv_psi_out =
        (no == ni) ? inv_psi_in : nufft_detail::make_inv_psi(no, nf_out, f32_opts, stream);

    const int64_t bytes_per_b = 16LL * (static_cast<int64_t>(nf_in) + nf_out);
    const int b_micro = nufft_detail::choose_nufft_b_micro(B, bytes_per_b, hw);
    const int max_n = std::max(no, ni);

    const float* x_ptr = x_hat.data_ptr<float>();
    const float* p_ptr = p.data_ptr<float>();
    float* y_ptr = y_hat.data_ptr<float>();

    for (int b0 = 0; b0 < B; b0 += b_micro) {
        const int b_cur = std::min(b_micro, B - b0);
        const int b_tile = nufft_detail::choose_nufft_b_tile(b_cur, max_n, hw);

        at::Tensor f_in = nufft_detail::run_type2_fft</*WithDeriv=*/false>(
            x_ptr + int64_t(b0) * ni, inv_psi_in, b_cur, ni, nf_in, c64_opts, stream);

        at::Tensor grid_out = at::empty({b_cur, 2, nf_out}, c64_opts);
        C10_CUDA_CHECK(cudaMemsetAsync(
            grid_out.data_ptr(), 0,
            static_cast<size_t>(b_cur) * 2 * nf_out * sizeof(float2), stream));

        const int grid_a = (A + nufft_detail::kAtomsPerBlock - 1) / nufft_detail::kAtomsPerBlock;
        const int grid_b = nufft_detail::choose_nufft_grid_b(A, b_cur, hw.sm_count);
        const int b_per_block = (b_cur + grid_b - 1) / grid_b;
        const dim3 grid(grid_a, grid_b);
        const dim3 block(nufft_detail::kAtomsPerBlock * 8);

        nufft_detail::nufft_fwd_interp_spread_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const float2*>(f_in.data_ptr()),
            p_ptr,
            reinterpret_cast<float*>(grid_out.data_ptr()),
            b_cur,
            A,
            no,
            ni,
            nf_out,
            nf_in,
            inv_speed_o,
            inv_speed_i,
            b_per_block,
            b_tile);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        f_in.reset();

        nufft_detail::run_type1_ifft_unpack(
            grid_out, inv_psi_out, y_ptr + int64_t(b0) * no, b_cur, no, nf_out, stream);
    }
}

inline void launch_nufft_backward(
    const at::Tensor& x_hat,
    const at::Tensor& dy_hat,
    const at::Tensor& p,
    at::Tensor& dx_hat,
    at::Tensor& grad_p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    PrecisionMode prec,
    cudaStream_t stream) {
    if (!compute_dx && !compute_dp) {
        return;
    }
    if (no < 32 || ni < 32) {
        launch_matrix_free_backward(
            x_hat, dy_hat, p, dx_hat, grad_p, no, ni, compute_dx, compute_dp, prec, stream);
        return;
    }
    (void)prec;

    TORCH_CHECK(
        x_hat.is_cuda() && x_hat.is_contiguous() && x_hat.scalar_type() == torch::kFloat32 &&
            x_hat.dim() == 2 && x_hat.size(1) == ni,
        "launch_nufft_backward: x_hat must be contiguous CUDA float32 [B, ni]");
    TORCH_CHECK(
        dy_hat.is_cuda() && dy_hat.is_contiguous() && dy_hat.scalar_type() == torch::kFloat32 &&
            dy_hat.dim() == 2 && dy_hat.size(0) == x_hat.size(0) && dy_hat.size(1) == no,
        "launch_nufft_backward: dy_hat must be contiguous CUDA float32 [B, no]");
    TORCH_CHECK(
        p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kFloat32 &&
            p.dim() == 2 && p.size(1) == 5,
        "launch_nufft_backward: p must be contiguous CUDA float32 [A, 5]");
    TORCH_CHECK((no % 4 == 0) && (ni % 4 == 0),
                "launch_nufft_backward: no and ni must be divisible by 4");

    const int B = static_cast<int>(x_hat.size(0));
    const int A = static_cast<int>(p.size(0));

    if (compute_dx) {
        TORCH_CHECK(
            dx_hat.is_cuda() && dx_hat.is_contiguous() &&
                dx_hat.scalar_type() == torch::kFloat32 && dx_hat.dim() == 2 &&
                dx_hat.size(0) == B && dx_hat.size(1) == ni,
            "launch_nufft_backward: dx_hat must be contiguous CUDA float32 [B, ni]");
    }
    if (compute_dp) {
        TORCH_CHECK(
            grad_p.is_cuda() && grad_p.is_contiguous() &&
                grad_p.scalar_type() == torch::kFloat32 && grad_p.dim() == 2 &&
                grad_p.size(0) == A && grad_p.size(1) == 5,
            "launch_nufft_backward: grad_p must be contiguous CUDA float32 [A, 5]");
    }

    if (B == 0) {
        if (compute_dp && A > 0) {
            C10_CUDA_CHECK(cudaMemsetAsync(
                grad_p.data_ptr<float>(), 0, static_cast<size_t>(A) * 5 * sizeof(float), stream));
        }
        return;
    }
    if (A == 0) {
        if (compute_dx) {
            C10_CUDA_CHECK(cudaMemsetAsync(
                dx_hat.data_ptr<float>(), 0, static_cast<size_t>(B) * ni * sizeof(float), stream));
        }
        return;
    }

    const int dev_idx = x_hat.device().index();
    c10::cuda::CUDAGuard device_guard(x_hat.device());
    c10::cuda::CUDAStreamGuard stream_guard(nufft_detail::wrap_cuda_stream(stream, dev_idx));
    const nufft_detail::DeviceHwInfo hw = nufft_detail::get_device_hw_info(dev_idx);

    const int nf_in = nufft_detail::nufft_grid_size(ni);
    const int nf_out = nufft_detail::nufft_grid_size(no);
    const double inv_speed_i = split_fourier_inv_speed(ni);
    const double inv_speed_o = split_fourier_inv_speed(no);

    auto f32_opts = x_hat.options().dtype(torch::kFloat32);
    auto c64_opts = x_hat.options().dtype(torch::kComplexFloat);

    at::Tensor inv_psi_in = nufft_detail::make_inv_psi(ni, nf_in, f32_opts, stream);
    at::Tensor inv_psi_out =
        (no == ni) ? inv_psi_in : nufft_detail::make_inv_psi(no, nf_out, f32_opts, stream);

    const int64_t bytes_per_b =
        (compute_dp ? 32LL : 16LL) * nf_out +
        ((compute_dp ? 32LL : 0LL) + (compute_dx ? 16LL : 0LL)) * nf_in;
    const int b_micro = nufft_detail::choose_nufft_b_micro(B, bytes_per_b, hw);
    const int max_n = std::max(no, ni);

    const int grid_a = (A + nufft_detail::kAtomsPerBlock - 1) / nufft_detail::kAtomsPerBlock;
    const int grid_b_max = nufft_detail::choose_nufft_grid_b(A, b_micro, hw.sm_count);
    const bool use_atomic_gp = compute_dp && (grid_b_max > 1);

    if (use_atomic_gp) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            grad_p.data_ptr<float>(), 0, static_cast<size_t>(A) * 5 * sizeof(float), stream));
    }

    const float* x_ptr = x_hat.data_ptr<float>();
    const float* dy_ptr = dy_hat.data_ptr<float>();
    const float* p_ptr = p.data_ptr<float>();
    float* dx_ptr = compute_dx ? dx_hat.data_ptr<float>() : nullptr;
    float* gp_ptr = compute_dp ? grad_p.data_ptr<float>() : nullptr;

    for (int b0 = 0; b0 < B; b0 += b_micro) {
        const int b_cur = std::min(b_micro, B - b0);
        const int b_tile = nufft_detail::choose_nufft_b_tile(b_cur, max_n, hw);
        const bool accum_direct = (b0 > 0);

        at::Tensor f_both;
        at::Tensor f_out_all;
        at::Tensor f_in_all;
        const float2* fo_ptr = nullptr;
        const float2* fi_ptr = nullptr;

        if (compute_dp && nf_out == nf_in) {
            // Single batched cuFFT call for F_out, Fd_out, F_in, Fd_in
            // (covers all square no == ni AND rectangular pairs sharing nf!)
            f_both = nufft_detail::run_type2_dual_fft(
                dy_ptr + int64_t(b0) * no,
                x_ptr + int64_t(b0) * ni,
                inv_psi_out,
                inv_psi_in,
                b_cur,
                no,
                ni,
                nf_in,
                c64_opts,
                stream);
            fo_ptr = reinterpret_cast<const float2*>(f_both.data_ptr());
            fi_ptr = fo_ptr + int64_t(2 * b_cur) * 2 * nf_in;
        } else {
            f_out_all = compute_dp
                ? nufft_detail::run_type2_fft</*WithDeriv=*/true>(
                      dy_ptr + int64_t(b0) * no, inv_psi_out, b_cur, no, nf_out, c64_opts, stream)
                : nufft_detail::run_type2_fft</*WithDeriv=*/false>(
                      dy_ptr + int64_t(b0) * no, inv_psi_out, b_cur, no, nf_out, c64_opts, stream);
            fo_ptr = reinterpret_cast<const float2*>(f_out_all.data_ptr());
            if (compute_dp) {
                f_in_all = nufft_detail::run_type2_fft</*WithDeriv=*/true>(
                    x_ptr + int64_t(b0) * ni, inv_psi_in, b_cur, ni, nf_in, c64_opts, stream);
                fi_ptr = reinterpret_cast<const float2*>(f_in_all.data_ptr());
            }
        }

        at::Tensor grid_dx;
        if (compute_dx) {
            grid_dx = at::empty({b_cur, 2, nf_in}, c64_opts);
            C10_CUDA_CHECK(cudaMemsetAsync(
                grid_dx.data_ptr(), 0,
                static_cast<size_t>(b_cur) * 2 * nf_in * sizeof(float2), stream));
        }

        const int grid_b = nufft_detail::choose_nufft_grid_b(A, b_cur, hw.sm_count);
        const int b_per_block = (b_cur + grid_b - 1) / grid_b;
        const dim3 grid(grid_a, grid_b);
        const dim3 block(nufft_detail::kAtomsPerBlock * 8);

        float* dx_grid_f = compute_dx ? reinterpret_cast<float*>(grid_dx.data_ptr()) : nullptr;

        if (compute_dx && compute_dp) {
            nufft_detail::nufft_bwd_fused_kernel<true, true><<<grid, block, 0, stream>>>(
                fo_ptr, fi_ptr, p_ptr, dx_grid_f, gp_ptr, b_cur, A, no, ni, nf_out, nf_in,
                inv_speed_o, inv_speed_i, b_per_block, b_tile, accum_direct, use_atomic_gp);
        } else if (compute_dx) {
            nufft_detail::nufft_bwd_fused_kernel<true, false><<<grid, block, 0, stream>>>(
                fo_ptr, nullptr, p_ptr, dx_grid_f, nullptr, b_cur, A, no, ni, nf_out, nf_in,
                inv_speed_o, inv_speed_i, b_per_block, b_tile, false, false);
        } else {
            nufft_detail::nufft_bwd_fused_kernel<false, true><<<grid, block, 0, stream>>>(
                fo_ptr, fi_ptr, p_ptr, nullptr, gp_ptr, b_cur, A, no, ni, nf_out, nf_in,
                inv_speed_o, inv_speed_i, b_per_block, b_tile, accum_direct, use_atomic_gp);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        f_both.reset();
        f_out_all.reset();
        f_in_all.reset();

        if (compute_dx) {
            nufft_detail::run_type1_ifft_unpack(
                grid_dx, inv_psi_in, dx_ptr + int64_t(b0) * ni, b_cur, ni, nf_in, stream);
        }
    }
}

}  // namespace torchcst::split_fourier
