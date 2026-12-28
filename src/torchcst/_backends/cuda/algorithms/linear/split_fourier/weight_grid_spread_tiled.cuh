#pragma once

#include "weight_grid_spread.cuh"

namespace torchcst::split_fourier::weight_grid_detail {
namespace tile8_detail {

using atom_detail::Axis;
using atom_detail::kAll;
using atom_detail::kThreads;
static_assert(atom_detail::kWidth == 8, "tile geometry assumes an 8 x 8 stencil");

// A warp owns a 4 x 8 tile of all eight channels. An 8 x 8 stencil
// intersects at most three tiles per axis, counting periodic seam
// pieces separately. A short final column tile can be four cells wide.
// The low byte of each entry encodes both signed offsets, biased by 7.
constexpr int kCapacity = 64;
constexpr int kWarp = 32;
// Occupancy is counted before bin truncation. Only tiles with at least
// this many contributions use double precision for the spilled terms.
constexpr int kHot = 1024;
constexpr int kTileValues = kWarp * 8;
constexpr int kTileValuesPair = kWarp * 2;

static __global__ __launch_bounds__(kThreads, 8) void bin_atoms_compact_prep(
    const float* __restrict__ params, const atom_detail::AtomPrep* __restrict__ prep,
    int atoms, Axis ao, Axis ai,
    float* __restrict__ taps, float* __restrict__ carriers, int* __restrict__ counts,
    unsigned* __restrict__ bins, int* __restrict__ queued, unsigned* __restrict__ queue
) {
    const int atom = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (atom >= atoms) return;
    const int lane = threadIdx.x & 31;
    const float4* src = reinterpret_cast<const float4*>(prep) + 4 * atom;
    const float4 v0 = __ldg(src);
    atom_detail::Tap tap{0, 0.0f, 0.0f};
    if (lane < 16) {
        const bool input = lane >= 8;
        tap = atom_detail::compact_window_from_prep<false>(
            input ? __float_as_int(v0.y) : __float_as_int(v0.x),
            input ? v0.w : v0.z,
            lane & 7,
            input ? ai : ao);
        taps[static_cast<int64_t>(atom) * 16 + lane] = tap.w;
    } else {
        const float4 v1 = __ldg(src + 1);
        const float4 v2 = __ldg(src + 2);
        const float4 v3 = __ldg(src + 3);
        const int u = lane - 16;
        const int bc = u >> 2;
        const int b = bc >> 1;
        const int c = bc & 1;
        const int lh = (u >> 1) & 1;
        const int is_im = u & 1;
        const float co = b ? v1.z : v1.x;
        const float so = b ? v1.w : v1.y;
        const float ci = c ? v2.z : v2.x;
        const float si = c ? v2.w : v2.y;
        const float re = lh ? fmaf(so, si, co * ci) : fmaf(-so, si, co * ci);
        const float im = lh ? fmaf(-co, si, so * ci) : fmaf(co, si, so * ci);
        const float go = b ? v3.y : v3.x;
        const float gi = c ? v3.w : v3.z;
        const float amp_gain = params[atom * 5] * go * gi;
        const float c_val = is_im ? (amp_gain * im) : (amp_gain * re);
        carriers[(static_cast<int64_t>(bc) * atoms + atom) * 4 + (u & 3)] = c_val;
    }
    const int top = __shfl_sync(kAll, tap.index, 0);
    const int left = __shfl_sync(kAll, tap.index, 8);
    const int dr = (lane / 3) * 4 - (top & 3);
    int dc = (lane % 3) * 8 - (left & 7);
    if ((ai.extent & 7) && left + dc >= ai.extent) dc -= 4;
    bool overflow = false;
    if (lane < 9 && dr < 8 && dc < 8) {
        int row = top + dr;
        int col = left + dc;
        if (row >= ao.extent) row -= ao.extent;
        if (col >= ai.extent) col -= ai.extent;
        const int tile = (row / 4) * ((ai.extent + 7) / 8) + col / 8;
        const int slot = atomicAdd(counts + tile, 1);
        if (slot < kCapacity) {
            bins[tile * kCapacity + slot] = (static_cast<unsigned>(atom) << 8)
                | ((dr + 7) << 4) | (dc + 7);
        } else {
            overflow = true;
        }
    }
    const unsigned spilled = __ballot_sync(kAll, overflow);
    if (spilled && lane == 0) {
        const int slot = atomicAdd(queued, 1);
        queue[2 * slot] = (static_cast<unsigned>(atom) << 8) | (spilled & 255u);
        queue[2 * slot + 1] = (static_cast<unsigned>(top * ai.extent + left) << 1)
            | (spilled >> 8);
    }
}

template <bool Compact>
static __global__ __launch_bounds__(kThreads, 4) void bin_atoms_split(
    const float* __restrict__ params, int atoms, Axis ao, Axis ai,
    float* __restrict__ taps, float* __restrict__ carriers, int* __restrict__ counts,
    unsigned* __restrict__ bins, int* __restrict__ queued, unsigned* __restrict__ queue
) {
    const int atom = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (atom >= atoms) return;
    const int lane = threadIdx.x & 31;
    const float* p = params + atom * 5;
    const bool input = lane >= 8;
    const Axis ax = input ? ai : ao;
    const double turns = static_cast<double>(p[input ? 3 : 1]) * ax.inv_n_speed;
    const auto z = atom_detail::carrier(lane, turns, p[input ? 4 : 2], ao, ai);
    const auto tap = atom_detail::window<false, Compact>(turns, ax, lane & 7);
    const float re = (p[0] * z.gain) * z.re;
    const float im = (p[0] * z.gain) * z.im;
    const int u = lane & 15;
    const int h_src = (u >> 1);
    const float re_sh = __shfl_sync(kAll, re, h_src);
    const float im_sh = __shfl_sync(kAll, im, h_src);
    if (lane < 16) {
        taps[static_cast<int64_t>(atom) * 16 + lane] = tap.w;
    } else {
        const int bc = u >> 2;
        carriers[(static_cast<int64_t>(bc) * atoms + atom) * 4 + (u & 3)] =
            (u & 1) ? im_sh : re_sh;
    }
    const int top = __shfl_sync(kAll, tap.index, 0);
    const int left = __shfl_sync(kAll, tap.index, 8);
    const int dr = (lane / 3) * 4 - (top & 3);
    int dc = (lane % 3) * 8 - (left & 7);
    if ((ai.extent & 7) && left + dc >= ai.extent) dc -= 4;
    bool overflow = false;
    if (lane < 9 && dr < 8 && dc < 8) {
        int row = top + dr;
        int col = left + dc;
        if (row >= ao.extent) row -= ao.extent;
        if (col >= ai.extent) col -= ai.extent;
        const int tile = (row / 4) * ((ai.extent + 7) / 8) + col / 8;
        const int slot = atomicAdd(counts + tile, 1);
        if (slot < kCapacity) {
            bins[tile * kCapacity + slot] = (static_cast<unsigned>(atom) << 8)
                | ((dr + 7) << 4) | (dc + 7);
        } else {
            overflow = true;
        }
    }
    const unsigned spilled = __ballot_sync(kAll, overflow);
    if (spilled && lane == 0) {
        const int slot = atomicAdd(queued, 1);
        queue[2 * slot] = (static_cast<unsigned>(atom) << 8) | (spilled & 255u);
        queue[2 * slot + 1] = (static_cast<unsigned>(top * ai.extent + left) << 1)
            | (spilled >> 8);
    }
}

template <bool Compact>
static __global__ __launch_bounds__(kThreads, 4) void bin_atoms(
    const float* __restrict__ params, int atoms, Axis ao, Axis ai,
    float* __restrict__ coeff, int* __restrict__ counts,
    unsigned* __restrict__ bins, int* __restrict__ queued, unsigned* __restrict__ queue
) {
    const int atom = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (atom >= atoms) return;
    const int lane = threadIdx.x & 31;
    const float* p = params + atom * 5;
    const bool input = lane >= 8;
    const Axis ax = input ? ai : ao;
    const double turns = static_cast<double>(p[input ? 3 : 1]) * ax.inv_n_speed;
    const auto z = atom_detail::carrier(lane, turns, p[input ? 4 : 2], ao, ai);
    const auto tap = atom_detail::window<false, Compact>(turns, ax, lane & 7);
    const float re = (p[0] * z.gain) * z.re;
    const float im = (p[0] * z.gain) * z.im;

    // carrier repeats every eight lanes. One aligned warp load recovers
    // all the row taps, column taps, real carriers and imaginary carriers.
    coeff[atom * kWarp + lane] = lane < 16 ? tap.w : ((lane & 8) ? im : re);
    const int top = __shfl_sync(kAll, tap.index, 0);
    const int left = __shfl_sync(kAll, tap.index, 8);
    const int dr = (lane / 3) * 4 - (top & 3);
    int dc = (lane % 3) * 8 - (left & 7);
    // Skip the four missing columns after the last partial tile. In
    // particular, one stencil can visit a full tile, the last four
    // columns and then the first tile again.
    if ((ai.extent & 7) && left + dc >= ai.extent) dc -= 4;
    bool overflow = false;
    if (lane < 9 && dr < 8 && dc < 8) {
        int row = top + dr;
        int col = left + dc;
        if (row >= ao.extent) row -= ao.extent;
        if (col >= ai.extent) col -= ai.extent;
        const int tile = (row / 4) * ((ai.extent + 7) / 8) + col / 8;
        const int slot = atomicAdd(counts + tile, 1);
        if (slot < kCapacity) {
            bins[tile * kCapacity + slot] = (static_cast<unsigned>(atom) << 8)
                | ((dr + 7) << 4) | (dc + 7);
        } else {
            overflow = true;
        }
    }

    // At most one pair per atom. Keeping spills separate frees the tile
    // kernel to overwrite every grid cell, including untouched ones.
    const unsigned spilled = __ballot_sync(kAll, overflow);
    if (spilled && lane == 0) {
        const int slot = atomicAdd(queued, 1);
        // 24 atom bits plus 9 mask bits. The tile-count guard below
        // bounds the flattened grid index by 2^30, leaving a spare bit.
        queue[2 * slot] = (static_cast<unsigned>(atom) << 8) | (spilled & 255u);
        queue[2 * slot + 1] = (static_cast<unsigned>(top * ai.extent + left) << 1)
            | (spilled >> 8);
    }
}

// A fixed, small grid is enough to drain rare spills. For a concentrated
// input, grid-striding keeps the queue bounded without a host synchronization.
static __global__ __launch_bounds__(kThreads, 4) void add_spills(
    const float* __restrict__ coeff, const int* __restrict__ queued,
    const unsigned* __restrict__ queue, float2* __restrict__ grid,
    int rows, int columns, int64_t plane, const int* __restrict__ counts,
    const int* __restrict__ hot_count, double2* __restrict__ partial
) {
    const int warp = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x & 31;
    const int count = *queued;
    const bool any_hot = *hot_count != 0;
    for (int k = warp; k < count; k += gridDim.x * (kThreads / kWarp)) {
        const unsigned entry = queue[2 * k];
        const unsigned packed = queue[2 * k + 1];
        const unsigned spilled = (entry & 255u) | ((packed & 1u) << 8);
        const int start = static_cast<int>(packed >> 1);
        const int top = start / columns;
        const int left = start - top * columns;
        const float part = coeff[(entry >> 8) * kWarp + lane];
        const int col = lane & 7;
        const bool wrap = left + col >= columns;
        const int v = left + col - (wrap ? columns : 0);
        const int dc = (left & 7) + col + (wrap ? (columns & 7) : 0);
        const float wi = __shfl_sync(kAll, part, 8 + col);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = lane / 8 + j * 4;
            int u = top + row;
            if (u >= rows) u -= rows;
            const float w = wi * __shfl_sync(kAll, part, row);
            const int owner = 3 * (((top & 3) + row) / 4) + dc / 8;
            const int64_t offset = static_cast<int64_t>(u) * columns + v;
            // sum_tiles recycles the count of each hot tile as -(slot+1).
            const int slot = any_hot ? -1 - counts[(u / 4) * ((columns + 7) / 8) + v / 8] : -1;
            const int point = (u & 3) * 8 + (v & 7);
            #pragma unroll 2
            for (int h = 0; h < 8; ++h) {
                const float cr = __shfl_sync(kAll, part, 16 + h);
                const float ci = __shfl_sync(kAll, part, 24 + h);
                if (spilled & (1u << owner)) {
                    if (slot >= 0) {
                        double2* dst = partial + slot * kTileValues + h * kWarp + point;
                        atomicAdd(&dst->x, static_cast<double>(w * cr));
                        atomicAdd(&dst->y, static_cast<double>(w * ci));
                    } else {
                        float2* dst = grid + h * plane + offset;
                        atomicAdd(&dst->x, w * cr);
                        atomicAdd(&dst->y, w * ci);
                    }
                }
            }
        }
    }
}

static __global__ __launch_bounds__(kThreads, 6) void sum_tiles(
    const float* __restrict__ coeff, int* __restrict__ counts,
    const unsigned* __restrict__ bins, float2* __restrict__ grid,
    int tiles, int columns, int64_t plane, int* __restrict__ hot_count,
    int* __restrict__ hot_tiles, double2* __restrict__ partial
) {
    const int tile = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (tile >= tiles) return;
    const int lane = threadIdx.x & 31;
    const int total = counts[tile];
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
    if (total >= kHot) {
        int id = 0;
        if (lane == 0) {
            id = atomicAdd(hot_count, 1);
            hot_tiles[id] = tile;
            counts[tile] = -(id + 1);
        }
        id = __shfl_sync(kAll, id, 0);
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            partial[id * kTileValues + h * kWarp + lane] =
                make_double2(sum[h].x, sum[h].y);
        }
        return;
    }
    const int pitch = (columns + 7) / 8;
    const int tr = tile / pitch;
    const int tc = tile - tr * pitch;
    const int col = tc * 8 + (lane & 7);
    // All lanes have participated in the shuffles before the last store.
    if (col >= columns) return;
    const int64_t offset = static_cast<int64_t>(tr * 4 + lane / 8) * columns + col;
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        float2* dest = grid + h * plane + offset;
        *dest = sum[h];
    }
}

// Grid-striding keeps launch geometry independent of the runtime count.
// Each output cell is rounded once after accumulating all spilled terms.
static __global__ void finish_hot(
    const int* __restrict__ hot_count, const int* __restrict__ hot_tiles,
    const double2* __restrict__ partial, float2* __restrict__ grid,
    int columns, int64_t plane
) {
    const int n = *hot_count;
    const int pitch = (columns + 7) / 8;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int tile = hot_tiles[i];
        const int tr = tile / pitch;
        const int tc = tile - tr * pitch;
        const int col = tc * 8 + (threadIdx.x & 7);
        if (col >= columns) continue;
        const int row = tr * 4 + ((threadIdx.x & 31) / 8);
        const int channel = threadIdx.x / kWarp;
        const double2 z = partial[i * kTileValues + threadIdx.x];
        grid[channel * plane + static_cast<int64_t>(row) * columns + col] =
            make_float2(static_cast<float>(z.x), static_cast<float>(z.y));
    }
}

static __global__ __launch_bounds__(kThreads, 8) void sum_tiles_pair(
    const float* __restrict__ taps, const float* __restrict__ carriers_bc,
    const int* __restrict__ counts, const unsigned* __restrict__ bins,
    float4* __restrict__ grid_pair4,
    int tiles, int columns, int* __restrict__ hot_count,
    int* __restrict__ hot_tiles, int* __restrict__ hot_map,
    double2* __restrict__ partial, int bc
) {
    const int tile = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    if (tile >= tiles) return;
    const int lane = threadIdx.x & 31;
    const int total = counts[tile];
    const int n = total > kCapacity ? kCapacity : total;
    const unsigned* list = bins + tile * kCapacity;
    const unsigned lo = lane < n ? __ldg(list + lane) : 0u;
    const unsigned hi = (n > 32 && lane + 32 < n) ? __ldg(list + lane + 32) : 0u;
    float2 sum[2] = {};
    const int tap_lane = lane & 15;
    const int pair_slot = lane >> 4;
    const int cj = lane >> 2;
    const int c_lane = lane & 3;
    constexpr int batch = 4;
    for (int base = 0; base < n; base += batch) {
        const unsigned src_ids = base < 32 ? lo : hi;
        const int b31 = base & 31;
        unsigned ids[batch];
        #pragma unroll
        for (int j = 0; j < batch; ++j) {
            ids[j] = __shfl_sync(kAll, src_ids, b31 + j);
        }
        // Two warp loads fetch 16-float taps for all 4 atoms (2 atoms per load),
        // and one half-warp load fetches this quadrant's 4-float carriers for all 4 atoms.
        const unsigned id_01 = pair_slot ? ids[1] : ids[0];
        const unsigned id_23 = pair_slot ? ids[3] : ids[2];
        const unsigned id_c =
            (cj & 2) ? ((cj & 1) ? ids[3] : ids[2]) : ((cj & 1) ? ids[1] : ids[0]);
        const float taps01 = (base + pair_slot < n)
            ? __ldg(taps + ((id_01 >> 8) * 16u) + tap_lane)
            : 0.0f;
        const float taps23 = (base + 2 + pair_slot < n)
            ? __ldg(taps + ((id_23 >> 8) * 16u) + tap_lane)
            : 0.0f;
        const float carr = (lane < 16 && base + cj < n)
            ? __ldg(carriers_bc + ((id_c >> 8) * 4u) + c_lane)
            : 0.0f;
        #pragma unroll
        for (int j = 0; j < batch; ++j) {
            if (base + j < n) {
                const int row = static_cast<int>((ids[j] >> 4) & 15) - 7 + (lane >> 3);
                const int col = static_cast<int>(ids[j] & 15) - 7 + (lane & 7);
                const float tv = (j < 2) ? taps01 : taps23;
                const int toff = (j & 1) * 16;
                const float wo = __shfl_sync(kAll, tv, toff + (row & 7));
                const float wi = __shfl_sync(kAll, tv, toff + 8 + (col & 7));
                const float w = static_cast<unsigned>(row | col) < 8u ? wo * wi : 0.0f;
                const float cr0 = __shfl_sync(kAll, carr, 4 * j + 0);
                const float ci0 = __shfl_sync(kAll, carr, 4 * j + 1);
                const float cr1 = __shfl_sync(kAll, carr, 4 * j + 2);
                const float ci1 = __shfl_sync(kAll, carr, 4 * j + 3);
                sum[0].x = fmaf(w, cr0, sum[0].x);
                sum[0].y = fmaf(w, ci0, sum[0].y);
                sum[1].x = fmaf(w, cr1, sum[1].x);
                sum[1].y = fmaf(w, ci1, sum[1].y);
            }
        }
    }
    if (total >= kHot) {
        int id = 0;
        if (lane == 0) {
            if (bc == 0) {
                id = atomicAdd(hot_count, 1);
                hot_tiles[id] = tile;
                hot_map[tile] = id + 1;
            } else {
                id = hot_map[tile] - 1;
            }
        }
        id = __shfl_sync(kAll, id, 0);
        #pragma unroll
        for (int lh = 0; lh < 2; ++lh) {
            partial[id * kTileValuesPair + lh * kWarp + lane] =
                make_double2(sum[lh].x, sum[lh].y);
        }
        return;
    }
    const int pitch = (columns + 7) / 8;
    const int tr = tile / pitch;
    const int tc = tile - tr * pitch;
    const int col = tc * 8 + (lane & 7);
    if (col >= columns) return;
    const int64_t offset = static_cast<int64_t>(tr * 4 + (lane >> 3)) * columns + col;
    // Write both planes in one 128-bit STG.128 (8 lanes = one full 128B L2 cache line).
    grid_pair4[offset] = make_float4(sum[0].x, sum[0].y, sum[1].x, sum[1].y);
}

static __global__ __launch_bounds__(kThreads, 4) void add_spills_pair(
    const float* __restrict__ taps, const float* __restrict__ carriers_bc,
    const int* __restrict__ queued, const unsigned* __restrict__ queue,
    float4* __restrict__ grid_pair4,
    int rows, int columns, const int* __restrict__ hot_map,
    const int* __restrict__ hot_count, double2* __restrict__ partial
) {
    const int warp = blockIdx.x * (kThreads / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x & 31;
    const int count = *queued;
    const bool any_hot = *hot_count != 0;
    for (int k = warp; k < count; k += gridDim.x * (kThreads / kWarp)) {
        const unsigned entry = queue[2 * k];
        const unsigned packed = queue[2 * k + 1];
        const unsigned spilled = (entry & 255u) | ((packed & 1u) << 8);
        const int start = static_cast<int>(packed >> 1);
        const int top = start / columns;
        const int left = start - top * columns;
        const unsigned atom = entry >> 8;
        const float part = lane < 16
            ? __ldg(taps + static_cast<int64_t>(atom) * 16 + lane)
            : (lane < 20 ? __ldg(carriers_bc + static_cast<int64_t>(atom) * 4 + (lane - 16))
                         : 0.0f);
        const int col = lane & 7;
        const bool wrap = left + col >= columns;
        const int v = left + col - (wrap ? columns : 0);
        const int dc = (left & 7) + col + (wrap ? (columns & 7) : 0);
        const float wi = __shfl_sync(kAll, part, 8 + col);
        const float cr0 = __shfl_sync(kAll, part, 16);
        const float ci0 = __shfl_sync(kAll, part, 17);
        const float cr1 = __shfl_sync(kAll, part, 18);
        const float ci1 = __shfl_sync(kAll, part, 19);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = lane / 8 + j * 4;
            int u = top + row;
            if (u >= rows) u -= rows;
            const float w = wi * __shfl_sync(kAll, part, row);
            const int owner = 3 * (((top & 3) + row) / 4) + dc / 8;
            if (spilled & (1u << owner)) {
                const int64_t offset = static_cast<int64_t>(u) * columns + v;
                const int slot = any_hot ? hot_map[(u / 4) * ((columns + 7) / 8) + v / 8] - 1 : -1;
                if (slot >= 0) {
                    const int point = (u & 3) * 8 + (v & 7);
                    double2* dst0 = partial + slot * kTileValuesPair + point;
                    atomicAdd(&dst0->x, static_cast<double>(w * cr0));
                    atomicAdd(&dst0->y, static_cast<double>(w * ci0));
                    double2* dst1 = partial + slot * kTileValuesPair + kWarp + point;
                    atomicAdd(&dst1->x, static_cast<double>(w * cr1));
                    atomicAdd(&dst1->y, static_cast<double>(w * ci1));
                } else {
                    float* dst = reinterpret_cast<float*>(grid_pair4 + offset);
                    atomicAdd(dst + 0, w * cr0);
                    atomicAdd(dst + 1, w * ci0);
                    atomicAdd(dst + 2, w * cr1);
                    atomicAdd(dst + 3, w * ci1);
                }
            }
        }
    }
}

static __global__ void finish_hot_pair(
    const int* __restrict__ hot_count, const int* __restrict__ hot_tiles,
    const double2* __restrict__ partial, float4* __restrict__ grid_pair4,
    int columns
) {
    const int n = *hot_count;
    const int pitch = (columns + 7) / 8;
    const int lane = threadIdx.x;
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int tile = hot_tiles[i];
        const int tr = tile / pitch;
        const int tc = tile - tr * pitch;
        const int col = tc * 8 + (lane & 7);
        if (col >= columns) continue;
        const int row = tr * 4 + (lane >> 3);
        const double2 z0 = partial[i * kTileValuesPair + lane];
        const double2 z1 = partial[i * kTileValuesPair + kWarp + lane];
        grid_pair4[static_cast<int64_t>(row) * columns + col] = make_float4(
            static_cast<float>(z0.x), static_cast<float>(z0.y),
            static_cast<float>(z1.x), static_cast<float>(z1.y));
    }
}

}  // namespace tile8_detail

struct TiledSpreadPairState {
    at::Tensor scratch;
    float* taps = nullptr;
    float* carriers = nullptr;
    unsigned* bins = nullptr;
    int* counts = nullptr;
    int* queued = nullptr;
    int* hot_count = nullptr;
    unsigned* queue = nullptr;
    int* hot_tiles = nullptr;
    int* hot_map = nullptr;
    double2* partial = nullptr;
    int64_t atoms = 0;
    int64_t plane = 0;
    int64_t tiles = 0;
    int64_t slots = 0;
    atom_detail::Axis ao;
    atom_detail::Axis ai;
    bool valid = false;
};

template <bool Compact>
inline TiledSpreadPairState prepare_spread_tiled8_pair_with_prep(
    const at::Tensor& p, const at::Tensor* shared_prep, int no, int ni, cudaStream_t stream
) {
    TiledSpreadPairState st;
    const auto atoms = p.size(0);
    st.atoms = atoms;
    st.ao = atom_detail::axis<Compact>(no);
    st.ai = atom_detail::axis<Compact>(ni);
    st.plane = static_cast<int64_t>(st.ao.extent) * st.ai.extent;
    st.tiles = static_cast<int64_t>(st.ao.extent / 4) * ((st.ai.extent + 7) / 8);
    if (!atoms || (st.ao.extent % 4) || (st.ai.extent % 4) ||
        atoms > (1 << 24) || st.tiles >= (1 << 25)) {
        return st;
    }
    constexpr int capacity = tile8_detail::kCapacity;
    const int64_t entries = (st.ai.extent % 8 ? 9 : 6) * atoms;
    st.slots = std::min(st.tiles, entries / tile8_detail::kHot);
    const int64_t wide = st.slots * tile8_detail::kTileValuesPair * 4;
    const int64_t map_words = st.slots ? st.tiles : 0;
    st.scratch = at::empty(
        {wide + atoms * 34 + st.tiles * (capacity + 1) + 2 + st.slots + map_words}, p.options());
    st.partial = reinterpret_cast<double2*>(st.scratch.data_ptr<float>());
    st.taps = st.scratch.data_ptr<float>() + wide;
    st.carriers = st.taps + atoms * 16;
    st.bins = reinterpret_cast<unsigned*>(st.carriers + atoms * 16);
    st.counts = reinterpret_cast<int*>(st.bins + st.tiles * capacity);
    st.queued = st.counts + st.tiles;
    st.hot_count = st.queued + 1;
    st.queue = reinterpret_cast<unsigned*>(st.hot_count + 1);
    st.hot_tiles = reinterpret_cast<int*>(st.queue + 2 * atoms);
    st.hot_map = st.slots ? (st.hot_tiles + st.slots) : nullptr;
    C10_CUDA_CHECK(cudaMemsetAsync(st.counts, 0, (st.tiles + 2) * sizeof(int), stream));
    if (st.slots) {
        C10_CUDA_CHECK(cudaMemsetAsync(st.hot_map, 0, st.tiles * sizeof(int), stream));
    }
    if constexpr (Compact) {
        at::Tensor owned_prep;
        const at::Tensor* prep_ref = shared_prep;
        if (!prep_ref) {
            owned_prep = atom_detail::make_atom_prep(p, st.ao, st.ai, stream);
            prep_ref = &owned_prep;
        }
        tile8_detail::bin_atoms_compact_prep
            <<<atom_detail::block_count(atoms), atom_detail::kThreads, 0, stream>>>(
                p.data_ptr<float>(),
                reinterpret_cast<const atom_detail::AtomPrep*>(prep_ref->data_ptr<float>()),
                static_cast<int>(atoms), st.ao, st.ai,
                st.taps, st.carriers, st.counts, st.bins, st.queued, st.queue
            );
    } else {
        tile8_detail::bin_atoms_split<Compact>
            <<<atom_detail::block_count(atoms), atom_detail::kThreads, 0, stream>>>(
                p.data_ptr<float>(), static_cast<int>(atoms), st.ao, st.ai,
                st.taps, st.carriers, st.counts, st.bins, st.queued, st.queue
            );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    st.valid = true;
    return st;
}

template <bool Compact>
inline TiledSpreadPairState prepare_spread_tiled8_pair(
    const at::Tensor& p, int no, int ni, cudaStream_t stream
) {
    return prepare_spread_tiled8_pair_with_prep<Compact>(p, nullptr, no, ni, stream);
}

inline void emit_spread_tiled8_pair(
    const TiledSpreadPairState& st, at::Tensor& grid_pair, int bc, cudaStream_t stream
) {
    auto* dest4 = reinterpret_cast<float4*>(grid_pair.data_ptr<c10::complex<float>>());
    const float* carriers_bc = st.carriers + static_cast<int64_t>(bc) * st.atoms * 4;
    tile8_detail::sum_tiles_pair
        <<<atom_detail::block_count(st.tiles), atom_detail::kThreads, 0, stream>>>(
            st.taps, carriers_bc, st.counts, st.bins, dest4, static_cast<int>(st.tiles),
            st.ai.extent, st.hot_count, st.hot_tiles, st.hot_map, st.partial, bc
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    tile8_detail::add_spills_pair<<<128, atom_detail::kThreads, 0, stream>>>(
        st.taps, carriers_bc, st.queued, st.queue, dest4, st.ao.extent, st.ai.extent,
        st.hot_map, st.hot_count, st.partial
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (st.slots) {
        tile8_detail::finish_hot_pair
            <<<static_cast<unsigned>(std::min<int64_t>(st.slots, 128)),
               tile8_detail::kWarp, 0, stream>>>(
                st.hot_count, st.hot_tiles, st.partial, dest4, st.ai.extent
            );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

// This variant overwrites every cell of a contiguous complex64 grid.
// Call with at::empty instead of zeroing the grid. Temporary storage
// is 136 bytes per atom plus 260 bytes per (possibly partial) 4 x 8 tile
// plus two counters and a bounded 4 KiB + tile index per hot tile.
template <bool Compact>
inline void spread_tiled8(
    const at::Tensor& p, at::Tensor& grid, int no, int ni, cudaStream_t stream
) {
    const auto atoms = p.size(0);
    const auto ao = atom_detail::axis<Compact>(no);
    const auto ai = atom_detail::axis<Compact>(ni);
    const int64_t plane = static_cast<int64_t>(ao.extent) * ai.extent;
    const int64_t tiles = static_cast<int64_t>(ao.extent / 4) * ((ai.extent + 7) / 8);
    auto* dest = reinterpret_cast<float2*>(grid.data_ptr<c10::complex<float>>());
    if (!atoms || (ao.extent % 4) || (ai.extent % 4) || atoms > (1 << 24) || tiles >= (1 << 25)) {
        C10_CUDA_CHECK(cudaMemsetAsync(dest, 0, grid.numel() * sizeof(float2), stream));
        if (atoms) spread<Compact>(p, grid, no, ni, stream);
        return;
    }
    constexpr int capacity = tile8_detail::kCapacity;
    // A stencil costs at most six entries (nine with a partial column).
    // Consequently at most floor(entries / kHot) tiles can be hot.
    const int64_t entries = (ai.extent % 8 ? 9 : 6) * atoms;
    const int64_t slots = std::min(tiles, entries / tile8_detail::kHot);
    const int64_t wide = slots * tile8_detail::kTileValues * 4;
    auto scratch = at::empty(
        {wide + atoms * 34 + tiles * (capacity + 1) + 2 + slots}, p.options());
    auto* partial = reinterpret_cast<double2*>(scratch.data_ptr<float>());
    auto* coeff = scratch.data_ptr<float>() + wide;
    auto* bins = reinterpret_cast<unsigned*>(coeff + atoms * 32);
    auto* counts = reinterpret_cast<int*>(bins + tiles * capacity);
    auto* queued = counts + tiles;
    auto* hot_count = queued + 1;
    auto* queue = reinterpret_cast<unsigned*>(hot_count + 1);
    auto* hot_tiles = reinterpret_cast<int*>(queue + 2 * atoms);
    C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, (tiles + 2) * sizeof(int), stream));
    tile8_detail::bin_atoms<Compact>
        <<<atom_detail::block_count(atoms), atom_detail::kThreads, 0, stream>>>(
            p.data_ptr<float>(), static_cast<int>(atoms), ao, ai, coeff, counts, bins, queued, queue
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    tile8_detail::sum_tiles
        <<<atom_detail::block_count(tiles), atom_detail::kThreads, 0, stream>>>(
            coeff, counts, bins, dest, static_cast<int>(tiles), ai.extent, plane,
            hot_count, hot_tiles, partial
        );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    tile8_detail::add_spills<<<128, atom_detail::kThreads, 0, stream>>>(
        coeff, queued, queue, dest, ao.extent, ai.extent, plane, counts, hot_count, partial
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (slots) {
        tile8_detail::finish_hot
            <<<static_cast<unsigned>(std::min<int64_t>(slots, 128)),
               tile8_detail::kTileValues, 0, stream>>>(
                hot_count, hot_tiles, partial, dest, ai.extent, plane
            );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace torchcst::split_fourier::weight_grid_detail
