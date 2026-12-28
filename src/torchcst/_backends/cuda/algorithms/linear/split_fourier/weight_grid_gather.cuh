#pragma once

#include "weight_grid_spread.cuh"

namespace torchcst::split_fourier::weight_grid_detail {

// Group nearby interpolation centers. The order inside a bucket is immaterial:
// each warp gathers one complete Atom and writes to its original gradient row.
namespace gather_order {
using atom_detail::Axis;
constexpr int kScanThreads = 512;
constexpr int kMaxBuckets = 65536;
constexpr int kMapThreads = 256;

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

// One block computes exclusive bucket starts in place. Each warp owns an
// independent contiguous stripe, rounded up to a multiple of 32 buckets.
template <int Threads>
static __global__ void prefix(int* counts, int n) {
    static_assert(Threads % 32 == 0 && Threads <= 1024);
    constexpr int warps = Threads / 32;
    __shared__ int totals[warps];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int stripe = ((n + Threads - 1) / Threads) * 32;
    const int start = stripe * warp;
    const int end = (start + stripe < n) ? start + stripe : n;
    int subtotal = 0;
    for (int j = start + lane; j < end; j += 32) subtotal += counts[j];
    subtotal = inclusive(subtotal, lane);
    if (lane == 31) totals[warp] = subtotal;
    __syncthreads();
    const int prev = (lane > 0 && lane <= warps) ? totals[lane - 1] : 0;
    int base = __shfl_sync(0xffffffffu, inclusive(prev, lane), warp);
    for (int first = start; first < end; first += 32) {
        const int j = first + lane;
        const int v = j < end ? counts[j] : 0;
        const int sum = inclusive(v, lane);
        if (j < end) counts[j] = base + (sum - v);
        base += __shfl_sync(0xffffffffu, sum, 31);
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
    // Coarser bins reduce scan overhead at low occupancy. A single block
    // scans at most 64K buckets. Bound the workspace for larger grids too.
    const auto bucket_count = [](int extent, int bits) { return 1 + ((extent - 1) >> bits); };
    const int64_t fine = 1LL * bucket_count(ao.extent, 3) * bucket_count(ai.extent, 3);
    const int bits = fine <= kMaxBuckets && p.size(0) >= 4 * fine ? 3 : 4;
    const int cols = bucket_count(ai.extent, bits);
    const int64_t buckets = 1LL * bucket_count(ao.extent, bits) * cols;
    if (buckets > kMaxBuckets) {
        gather<Compact>(p, grad_grid, grad_p, no, ni, stream);
        return;
    }
    const int n = static_cast<int>(buckets);
    const int atoms = static_cast<int>(p.size(0));
    const int blocks = (atoms + kMapThreads - 1) / kMapThreads;
    auto storage = at::empty({buckets + atoms}, p.options().dtype(at::kInt));
    int* counts = storage.data_ptr<int>();
    int* order = counts + n;
    float* dp = grad_p.data_ptr<float>();
    C10_CUDA_CHECK(cudaMemsetAsync(counts, 0, n * sizeof(int), stream));
    histogram<<<blocks, kMapThreads, 0, stream>>>(
        p.data_ptr<float>(), atoms, ao, ai, bits, cols, counts, dp);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    prefix<kScanThreads><<<1, kScanThreads, 0, stream>>>(counts, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
    const auto bucket_count = [](int extent, int bits) { return 1 + ((extent - 1) >> bits); };
    const int64_t fine = 1LL * bucket_count(st.ao.extent, 3) * bucket_count(st.ai.extent, 3);
    const int bits = fine <= kMaxBuckets && p.size(0) >= 4 * fine ? 3 : 4;
    const int cols = bucket_count(st.ai.extent, bits);
    const int64_t buckets = 1LL * bucket_count(st.ao.extent, bits) * cols;
    if (buckets > kMaxBuckets) {
        return st;
    }
    const int n = static_cast<int>(buckets);
    const int atoms = static_cast<int>(p.size(0));
    const int blocks = (atoms + kMapThreads - 1) / kMapThreads;
    st.storage = at::empty({buckets + atoms}, p.options().dtype(at::kInt));
    int* counts = st.storage.data_ptr<int>();
    int* order = counts + n;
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
    prefix<kScanThreads><<<1, kScanThreads, 0, stream>>>(counts, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
