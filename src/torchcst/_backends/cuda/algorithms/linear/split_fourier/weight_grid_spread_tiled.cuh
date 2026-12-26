#pragma once

#include "weight_grid_spread.cuh"

namespace torchcst::split_fourier::weight_grid_detail {
namespace tile8_detail {

using atom_detail::Axis;
using atom_detail::kAll;
using atom_detail::kThreads;
static_assert(atom_detail::kWidth == 8, "tile geometry assumes an 8 x 8 stencil");

// A warp owns a 4 x 8 tile of all eight channels. An 8 x 8 stencil
// intersects at most 3 x 2 such tiles, including across periodic seams.
// The low byte of each entry encodes both signed offsets, biased by 7.
constexpr int kCapacity = 64;
constexpr int kWarp = 32;

static __global__ __launch_bounds__(kThreads, 4) void bin_atoms(
    const float* __restrict__ params, int atoms, Axis ao, Axis ai,
    float* __restrict__ coeff, int* __restrict__ counts,
    unsigned* __restrict__ bins, float2* __restrict__ grid
) {
    const int atom = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (atom >= atoms) return;
    const int lane = threadIdx.x & 31;
    const float* p = params + atom * 5;
    const bool input = lane >= 8;
    const Axis ax = input ? ai : ao;
    const double turns = static_cast<double>(p[input ? 3 : 1]) * ax.inv_n_speed;
    const auto z = atom_detail::carrier(lane, turns, p[input ? 4 : 2], ao, ai);
    const auto tap = atom_detail::window<false>(turns, ax, lane & 7);
    const float re = (p[0] * z.gain) * z.re;
    const float im = (p[0] * z.gain) * z.im;

    // carrier repeats every eight lanes. One aligned warp load recovers
    // all the row taps, column taps, real carriers and imaginary carriers.
    coeff[atom * kWarp + lane] = lane < 16 ? tap.w : ((lane & 8) ? im : re);
    const int top = __shfl_sync(kAll, tap.index, 0);
    const int left = __shfl_sync(kAll, tap.index, 8);
    const int dr = (lane / 2) * 4 - (top & 3);
    const int dc = (lane & 1) * 8 - (left & 7);
    bool overflow = false;
    if (lane < 6 && dr < 8 && dc < 8) {
        int row = top + dr;
        int col = left + dc;
        if (row >= ao.extent) row -= ao.extent;
        if (col >= ai.extent) col -= ai.extent;
        const int tile = (row / 4) * (ai.extent / 8) + col / 8;
        const int slot = atomicAdd(counts + tile, 1);
        if (slot < kCapacity) {
            bins[tile * kCapacity + slot] = (static_cast<unsigned>(atom) << 8)
                | ((dr + 7) << 4) | (dc + 7);
        } else {
            overflow = true;
        }
    }

    // A dense cluster cannot drop an atom or overrun a bin. Only the parts
    // that lost a slot use atomicAdd on the caller's initially zero grid.
    // No other kernel touches this grid until bin_atoms has completed.
    const unsigned spilled = __ballot_sync(kAll, overflow);
    if (!spilled) return;
    const int col = lane & 7;
    const int v = __shfl_sync(kAll, tap.index, 8 + col);
    const float wi = __shfl_sync(kAll, tap.w, 8 + col);
    const int64_t plane = static_cast<int64_t>(ao.extent) * ai.extent;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int row = lane / 8 + j * 4;
        const int u = __shfl_sync(kAll, tap.index, row);
        const float w = wi * __shfl_sync(kAll, tap.w, row);
        const int owner = 2 * (((top & 3) + row) / 4) + (((left & 7) + col) / 8);
        const int64_t offset = static_cast<int64_t>(u) * ai.extent + v;
        #pragma unroll 2
        for (int h = 0; h < 8; ++h) {
            const float cr = __shfl_sync(kAll, re, h);
            const float ci = __shfl_sync(kAll, im, h);
            if (spilled & (1u << owner)) {
                float2* dest = grid + h * plane + offset;
                atomicAdd(&dest->x, w * cr);
                atomicAdd(&dest->y, w * ci);
            }
        }
    }
}

static __global__ __launch_bounds__(kThreads, 6) void sum_tiles(
    const float* __restrict__ coeff, const int* __restrict__ counts,
    const unsigned* __restrict__ bins, float2* __restrict__ grid,
    int tiles, int columns, int64_t plane
) {
    const int tile = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (tile >= tiles) return;
    const int lane = threadIdx.x & 31;
    const int total = counts[tile];
    if (!total) return;
    const int n = total > kCapacity ? kCapacity : total;
    const unsigned* list = bins + tile * kCapacity;
    const unsigned lo = lane < n ? list[lane] : 0u;
    const unsigned hi = lane + 32 < n ? list[lane + 32] : 0u;
    float2 sum[8] = {};
    // Issue independent coefficient loads together to hide their latency.
    constexpr int batch = 4;
    for (int base = 0; base < n; base += batch) {
        unsigned ids[batch];
        float part[batch];
        #pragma unroll
        for (int j = 0; j < batch; ++j) {
            ids[j] = __shfl_sync(kAll, base < 32 ? lo : hi, (base & 31) + j);
            part[j] = coeff[(ids[j] >> 8) * kWarp + lane];
        }
        #pragma unroll
        for (int j = 0; j < batch; ++j) {
            if (base + j < n) {
                const int row = static_cast<int>((ids[j] >> 4) & 15) - 7 + lane / 8;
                const int col = static_cast<int>(ids[j] & 15) - 7 + (lane & 7);
                const float wo = __shfl_sync(kAll, part[j], row & 7);
                const float wi = __shfl_sync(kAll, part[j], 8 + (col & 7));
                const float w = static_cast<unsigned>(row | col) < 8u ? wo * wi : 0.0f;
                #pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const float cr = __shfl_sync(kAll, part[j], 16 + h);
                    const float ci = __shfl_sync(kAll, part[j], 24 + h);
                    sum[h].x = fmaf(w, cr, sum[h].x);
                    sum[h].y = fmaf(w, ci, sum[h].y);
                }
            }
        }
    }
    const int tr = tile / (columns / 8);
    const int tc = tile - tr * (columns / 8);
    const int64_t offset = static_cast<int64_t>(tr * 4 + lane / 8) * columns
        + tc * 8 + (lane & 7);
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        float2* dest = grid + h * plane + offset;
        if (total > kCapacity) {
            const float2 tail = *dest;
            sum[h].x += tail.x;
            sum[h].y += tail.y;
        }
        *dest = sum[h];
    }
}

}  // namespace tile8_detail

// Same zero-grid and stream contract as spread. The two kernels allocate
// 128 bytes per atom plus 260 bytes per 32 complex spatial sites.
inline void spread_tiled8(
    const at::Tensor& p, at::Tensor& grid, int no, int ni, cudaStream_t stream
) {
    const auto atoms = p.size(0);
    if (!atoms) return;
    const int64_t plane = static_cast<int64_t>(no / 2) * (ni / 2);
    const int64_t tiles = plane / 32;
    if ((no % 8) || (ni % 16) || atoms > (1 << 24) || tiles >= (1 << 25)) {
        spread(p, grid, no, ni, stream);
        return;
    }
    constexpr int capacity = tile8_detail::kCapacity;
    auto scratch = at::empty({atoms * 32 + tiles * (capacity + 1)}, p.options());
    auto* coeff = scratch.data_ptr<float>();
    auto* counts = reinterpret_cast<int*>(coeff + atoms * 32);
    auto* bins = reinterpret_cast<unsigned*>(counts + tiles);
    auto* dest = reinterpret_cast<float2*>(grid.data_ptr<c10::complex<float>>());
    C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, tiles * sizeof(int), stream));
    tile8_detail::bin_atoms
        <<<atom_detail::block_count(atoms), atom_detail::kThreads, 0, stream>>>(
            p.data_ptr<float>(), static_cast<int>(atoms), atom_detail::axis(no),
            atom_detail::axis(ni), coeff, counts, bins, dest
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    tile8_detail::sum_tiles
        <<<atom_detail::block_count(tiles), atom_detail::kThreads, 0, stream>>>(
            coeff, counts, bins, dest, static_cast<int>(tiles), ni / 2, plane
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace torchcst::split_fourier::weight_grid_detail
