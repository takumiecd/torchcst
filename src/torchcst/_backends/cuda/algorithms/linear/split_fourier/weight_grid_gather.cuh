#pragma once

#include "weight_grid_spread.cuh"

namespace torchcst::split_fourier::weight_grid_detail {

// Group nearby interpolation centers. The order inside a bucket is immaterial:
// each warp gathers one complete Atom and writes to its original gradient row.
namespace gather_order {
using atom_detail::Axis;
constexpr int kScanBlockThreads = 256;
constexpr int kScanItemsPerThread = 4;
constexpr int kScanBlockElems = kScanBlockThreads * kScanItemsPerThread;
constexpr int kMaxBuckets = 65536;
constexpr int kMapThreads = 256;

inline int64_t bucket_count_axis(int extent, int bits) {
    return 1LL + ((extent - 1) >> bits);
}

inline int choose_bucket_bits(int extent_o, int extent_i, int64_t atoms) {
    const int64_t fine = bucket_count_axis(extent_o, 3) * bucket_count_axis(extent_i, 3);
    int bits = (fine <= kMaxBuckets && atoms >= 4 * fine) ? 3 : 4;
    while (bits < 16 &&
           bucket_count_axis(extent_o, bits) * bucket_count_axis(extent_i, bits) > kMaxBuckets) {
        ++bits;
    }
    return bits;
}

__device__ __forceinline__ int cell(float center, Axis axis) {
    const double t = static_cast<double>(center) * axis.inv_n_speed;
    const double u = (t - floor(t)) * axis.extent;
    // At the periodic seam u may round up to extent. Nonfinite centers
    // also map to a valid bucket. The stencil remains responsible for values.
    return u >= 0.0 && u < axis.extent ? static_cast<int>(u) : 0;
}

static __global__ void histogram_from_prep(
    const atom_detail::AtomPrep* __restrict__ prep, int atoms, int extent_o, int extent_i,
    int bits, int ncols, int* __restrict__ counts, float* __restrict__ scratch
) {
    const int id = blockIdx.x * kMapThreads + threadIdx.x;
    if (id >= atoms) return;
    const int bo = prep[id].base_o;
    const int bi = prep[id].base_i;
    const int row = (bo >= 0 && bo < extent_o ? bo : 0) >> bits;
    const int col = (bi >= 0 && bi < extent_i ? bi : 0) >> bits;
    const int key = row * ncols + col;
    const int rank = atomicAdd(counts + key, 1);
    scratch[id] = __int_as_float(key);
    scratch[atoms + id] = __int_as_float(rank);
}

static __global__ void histogram(const float* __restrict__ p, int atoms, Axis ao, Axis ai,
                                 int bits, int ncols,
                                 int* __restrict__ counts, float* __restrict__ scratch) {
    const int id = blockIdx.x * kMapThreads + threadIdx.x;
    if (id >= atoms) return;
    const float* point = p + 5LL * id;
    const int row = cell(point[1], ao) >> bits;
    const int col = cell(point[3], ai) >> bits;
    const int key = row * ncols + col;
    const int rank = atomicAdd(counts + key, 1);
    // grad_p is uninitialized here. Use two of its five columns' worth
    // of storage until scatter finishes. These are bitcasts, never FP math.
    scratch[id] = __int_as_float(key);
    scratch[atoms + id] = __int_as_float(rank);
}

__device__ __forceinline__ int inclusive(int value, int lane) {
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int prior = __shfl_up_sync(0xffffffffu, value, delta);
        if (lane >= delta) value += prior;
    }
    return value;
}

// 2-pass parallel exclusive block-scan (1024 elements/CTA, up to 256 blocks = 262K buckets).
// Eliminates the single-block stall of prefix<<<1, 512>>> on high-SM GPUs (B300/B200/H100).
static __global__ __launch_bounds__(kScanBlockThreads) void scan_blocks_local(
    int* __restrict__ counts, int* __restrict__ block_totals, int n) {
    constexpr int warps = kScanBlockThreads / 32;
    __shared__ int warp_sums[warps];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = blockIdx.x * kScanBlockElems + tid * kScanItemsPerThread;

    int v0 = 0, v1 = 0, v2 = 0, v3 = 0;
    if (base + 3 < n) {
        const int4 pack = *reinterpret_cast<const int4*>(counts + base);
        v0 = pack.x;
        v1 = pack.y;
        v2 = pack.z;
        v3 = pack.w;
    } else {
        if (base + 0 < n) v0 = counts[base + 0];
        if (base + 1 < n) v1 = counts[base + 1];
        if (base + 2 < n) v2 = counts[base + 2];
        if (base + 3 < n) v3 = counts[base + 3];
    }
    const int s01 = v0 + v1;
    const int s012 = s01 + v2;
    const int s = s012 + v3;

    const int w_inc = inclusive(s, lane);
    if (lane == 31) warp_sums[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        const int ws = (lane < warps) ? warp_sums[lane] : 0;
        const int ws_inc = inclusive(ws, lane);
        if (lane < warps) warp_sums[lane] = ws_inc;
    }
    __syncthreads();

    const int warp_base = (warp > 0) ? warp_sums[warp - 1] : 0;
    const int t_exc = warp_base + (w_inc - s);

    if (base + 3 < n) {
        *reinterpret_cast<int4*>(counts + base) =
            make_int4(t_exc, t_exc + v0, t_exc + s01, t_exc + s012);
    } else {
        if (base + 0 < n) counts[base + 0] = t_exc;
        if (base + 1 < n) counts[base + 1] = t_exc + v0;
        if (base + 2 < n) counts[base + 2] = t_exc + s01;
        if (base + 3 < n) counts[base + 3] = t_exc + s012;
    }
    if (block_totals != nullptr && tid == kScanBlockThreads - 1) {
        block_totals[blockIdx.x] = warp_sums[warps - 1];
    }
}

static __global__ __launch_bounds__(kScanBlockThreads) void scan_block_totals(
    int* __restrict__ block_totals, int num_blocks) {
    constexpr int warps = kScanBlockThreads / 32;
    __shared__ int warp_sums[warps];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v = (tid < num_blocks) ? block_totals[tid] : 0;
    const int w_inc = inclusive(v, lane);
    if (lane == 31) warp_sums[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        const int ws = (lane < warps) ? warp_sums[lane] : 0;
        const int ws_inc = inclusive(ws, lane);
        if (lane < warps) warp_sums[lane] = ws_inc;
    }
    __syncthreads();
    if (tid < num_blocks) {
        const int warp_base = (warp > 0) ? warp_sums[warp - 1] : 0;
        block_totals[tid] = warp_base + (w_inc - v);
    }
}

static __global__ __launch_bounds__(kScanBlockThreads) void add_block_offsets(
    int* __restrict__ counts, const int* __restrict__ block_totals, int n) {
    if (blockIdx.x == 0) return;
    const int off = block_totals[blockIdx.x];
    const int base = blockIdx.x * kScanBlockElems + threadIdx.x * kScanItemsPerThread;
    if (base + 3 < n) {
        int4 pack = *reinterpret_cast<const int4*>(counts + base);
        pack.x += off;
        pack.y += off;
        pack.z += off;
        pack.w += off;
        *reinterpret_cast<int4*>(counts + base) = pack;
    } else {
        if (base + 0 < n) counts[base + 0] += off;
        if (base + 1 < n) counts[base + 1] += off;
        if (base + 2 < n) counts[base + 2] += off;
        if (base + 3 < n) counts[base + 3] += off;
    }
}

inline void launch_exclusive_scan(
    int* counts, int* block_totals, int n, cudaStream_t stream) {
    if (n <= 0) return;
    const int num_blocks = (n + kScanBlockElems - 1) / kScanBlockElems;
    TORCH_INTERNAL_ASSERT(
        num_blocks <= kScanBlockThreads, "bucket count exceeds 2-pass parallel scan capacity");
    scan_blocks_local<<<num_blocks, kScanBlockThreads, 0, stream>>>(
        counts, num_blocks > 1 ? block_totals : nullptr, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (num_blocks > 1) {
        scan_block_totals<<<1, kScanBlockThreads, 0, stream>>>(block_totals, num_blocks);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        add_block_offsets<<<num_blocks, kScanBlockThreads, 0, stream>>>(counts, block_totals, n);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

static __global__ void scatter(const float* __restrict__ scratch, int atoms,
                               const int* __restrict__ starts, int* __restrict__ order) {
    const int id = blockIdx.x * kMapThreads + threadIdx.x;
    if (id >= atoms) return;
    const int bucket = __float_as_int(scratch[id]);
    const int rank = __float_as_int(scratch[atoms + id]);
    order[starts[bucket] + rank] = id;
}

// All launches and allocations use the caller's current CUDA stream.
// No device counter is read by the host, even in clustered distributions.
template <bool Compact>
inline void gather_by_tile(
    const at::Tensor& p, const at::Tensor& grad_grid, at::Tensor& grad_p,
    int no, int ni, cudaStream_t stream
) {
    const auto ao = atom_detail::axis<Compact>(no);
    const auto ai = atom_detail::axis<Compact>(ni);
    // On the RTX 6000 Ada, grouping paid off for grids of at least 80 MiB
    // (8 complex64 planes) with at least 16K Atoms. Keep the direct gather
    // for small problems. One 32-bit key and rank per Atom fit inside dP.
    constexpr int64_t min_cells = (80LL << 20) / (8 * sizeof(float2));
    const int64_t cells = static_cast<int64_t>(ao.extent) * ai.extent;
    if (cells < min_cells || p.size(0) < 16384 || p.size(0) > (1LL << 30)) {
        gather<Compact>(p, grad_grid, grad_p, no, ni, stream);
        return;
    }
    // Dynamically pick smallest bits >= 3 keeping total buckets <= kMaxBuckets
    // so large shapes such as 16384x16384 (bits=5 -> 36864 buckets) stay ordered.
    const int bits = choose_bucket_bits(ao.extent, ai.extent, p.size(0));
    const int cols = static_cast<int>(bucket_count_axis(ai.extent, bits));
    const int64_t buckets = bucket_count_axis(ao.extent, bits) * cols;
    if (buckets > kMaxBuckets) {
        gather<Compact>(p, grad_grid, grad_p, no, ni, stream);
        return;
    }
    const int n = static_cast<int>(buckets);
    const int atoms = static_cast<int>(p.size(0));
    const int blocks = (atoms + kMapThreads - 1) / kMapThreads;
    const int scan_blocks = (n + kScanBlockElems - 1) / kScanBlockElems;
    auto storage = at::empty(
        {buckets + atoms + (scan_blocks > 1 ? scan_blocks : 0)},
        p.options().dtype(at::kInt));
    int* counts = storage.data_ptr<int>();
    int* order = counts + n;
    int* block_totals = (scan_blocks > 1) ? (order + atoms) : nullptr;
    float* dp = grad_p.data_ptr<float>();
    C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, n * sizeof(int), stream));
    histogram<<<blocks, kMapThreads, 0, stream>>>(
        p.data_ptr<float>(), atoms, ao, ai, bits, cols, counts, dp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    launch_exclusive_scan(counts, block_totals, n, stream);
    scatter<<<blocks, kMapThreads, 0, stream>>>(dp, atoms, counts, order);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    atom_detail::stencil<true, Compact, true>
        <<<atom_detail::block_count(atoms), atom_detail::kThreads, 0, stream>>>(
            p.data_ptr<float>(), atoms, ao, ai, nullptr,
            reinterpret_cast<const float2*>(grad_grid.data_ptr<c10::complex<float>>()),
            dp, order);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct GatherOrderState {
    at::Tensor storage;
    at::Tensor prep;
    const int* order = nullptr;
    const atom_detail::AtomPrep* prep_ptr = nullptr;
    Axis ao;
    Axis ai;
};

template <bool Compact>
inline GatherOrderState prepare_gather_order_with_prep(
    const at::Tensor& p, const at::Tensor* shared_prep, at::Tensor& grad_p,
    int no, int ni, cudaStream_t stream
) {
    GatherOrderState st;
    st.ao = atom_detail::axis<Compact>(no);
    st.ai = atom_detail::axis<Compact>(ni);
    if constexpr (Compact) {
        if (shared_prep) {
            st.prep_ptr =
                reinterpret_cast<const atom_detail::AtomPrep*>(shared_prep->data_ptr<float>());
        } else {
            st.prep = atom_detail::make_atom_prep(p, st.ao, st.ai, stream);
            st.prep_ptr =
                reinterpret_cast<const atom_detail::AtomPrep*>(st.prep.data_ptr<float>());
        }
    }
    constexpr int64_t min_cells = (80LL << 20) / (8 * sizeof(float2));
    const int64_t cells = static_cast<int64_t>(st.ao.extent) * st.ai.extent;
    if (cells < min_cells || p.size(0) < 16384 || p.size(0) > (1LL << 30)) {
        return st;
    }
    const int bits = choose_bucket_bits(st.ao.extent, st.ai.extent, p.size(0));
    const int cols = static_cast<int>(bucket_count_axis(st.ai.extent, bits));
    const int64_t buckets = bucket_count_axis(st.ao.extent, bits) * cols;
    if (buckets > kMaxBuckets) {
        return st;
    }
    const int n = static_cast<int>(buckets);
    const int atoms = static_cast<int>(p.size(0));
    const int blocks = (atoms + kMapThreads - 1) / kMapThreads;
    const int scan_blocks = (n + kScanBlockElems - 1) / kScanBlockElems;
    st.storage = at::empty(
        {buckets + atoms + (scan_blocks > 1 ? scan_blocks : 0)},
        p.options().dtype(at::kInt));
    int* counts = st.storage.data_ptr<int>();
    int* order = counts + n;
    int* block_totals = (scan_blocks > 1) ? (order + atoms) : nullptr;
    float* dp = grad_p.data_ptr<float>();
    C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, n * sizeof(int), stream));
    if constexpr (Compact) {
        histogram_from_prep<<<blocks, kMapThreads, 0, stream>>>(
            st.prep_ptr, atoms, st.ao.extent, st.ai.extent, bits, cols, counts, dp);
    } else {
        histogram<<<blocks, kMapThreads, 0, stream>>>(
            p.data_ptr<float>(), atoms, st.ao, st.ai, bits, cols, counts, dp);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    launch_exclusive_scan(counts, block_totals, n, stream);
    scatter<<<blocks, kMapThreads, 0, stream>>>(dp, atoms, counts, order);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    st.order = order;
    return st;
}

template <bool Compact>
inline GatherOrderState prepare_gather_order(
    const at::Tensor& p, at::Tensor& grad_p, int no, int ni, cudaStream_t stream
) {
    return prepare_gather_order_with_prep<Compact>(p, nullptr, grad_p, no, ni, stream);
}

template <bool Compact>
inline void gather_pair_with_order(
    const at::Tensor& p, const at::Tensor& grad_grid_pair, at::Tensor& grad_p,
    const GatherOrderState& st, int bc, cudaStream_t stream
) {
    const auto* gg4 = reinterpret_cast<const float4*>(grad_grid_pair.data_ptr<c10::complex<float>>());
    if constexpr (Compact) {
        if (st.order) {
            atom_detail::stencil_bwd_pair_compact_prep<true>
                <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
                    p.data_ptr<float>(), st.prep_ptr, p.size(0), st.ao, st.ai, gg4,
                    grad_p.data_ptr<float>(), st.order, bc);
        } else {
            atom_detail::stencil_bwd_pair_compact_prep<false>
                <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
                    p.data_ptr<float>(), st.prep_ptr, p.size(0), st.ao, st.ai, gg4,
                    grad_p.data_ptr<float>(), nullptr, bc);
        }
    } else {
        if (st.order) {
            atom_detail::stencil_bwd_pair<Compact, true>
                <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
                    p.data_ptr<float>(), p.size(0), st.ao, st.ai, gg4, grad_p.data_ptr<float>(),
                    st.order, bc);
        } else {
            atom_detail::stencil_bwd_pair<Compact, false>
                <<<atom_detail::block_count(p.size(0)), atom_detail::kThreads, 0, stream>>>(
                    p.data_ptr<float>(), p.size(0), st.ao, st.ai, gg4, grad_p.data_ptr<float>(),
                    nullptr, bc);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace gather_order

}  // namespace torchcst::split_fourier::weight_grid_detail
