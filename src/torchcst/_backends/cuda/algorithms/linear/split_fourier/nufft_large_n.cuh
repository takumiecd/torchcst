#pragma once

// 1D Exponential-of-Semicircle (ES / Barnett-FINUFFT) large-N fast path for
// Split Fourier Linear forward and backward passes (v5 Extreme Squeeze).
//
// Complexity: O(B * (n log n + A * W)) with:
//   - PrecisionMode::FP32_EXACT -> W = 8 (beta = 18.4, 8-lane sub-warp, 16 atoms/CTA,
//     rel L2 ~ 3e-7 .. 6e-7 vs FP64 oracle).
//   - PrecisionMode::TF32 / BF16 -> W = 4 (beta = 8.9, 4-lane sub-warp, 32 atoms/CTA,
//     rel L2 ~ 1.0e-3 vs FP64 oracle, 2x fewer loads/atomics/shuffles!).
//
// Round-5 Extreme Squeeze (SM80 / SM86 / SM89 Ada L4 / SM90a / SM100a / SM120a):
//   - Per-warp SMEM spread slices + inside-warp butterfly register pre-combine
//     eliminate cross-warp and same-u_floor intra-warp SMEM atomicAdd serialization
//     (critical for W=4 with 32 atoms/CTA at high density!).
//   - Double-buffered ping-pong per-warp SMEM (s_spread[2][2][4][4][32] = 8 KB) cuts
//     CTA synchronization in half to EXACTLY ONE __syncthreads() per 2 batch rows!
//   - K <= 2048 bucket sort (8 KB SMEM histogram + 2-bin/thread 1-CTA scan) gives exact
//     u_floor sorting up to n = 4096 (nf = 2048) and 4-cell sorting at n = 16384.
//   - Lockstep dual-axis compute_es_pair_lanes<W> executes FP64 turns reduction +
//     sincosf ONLY on q==0 (out) and q==1 (in) in parallel (8x-16x less setup ALU).
//   - Reordered 2-stage bwd_process_one_b drops peak live registers by ~18 regs
//     (<= 64 regs, ZERO stack frame, ZERO spill stores/loads on all 6 SM targets!).
//   - Improved choose_nufft_grid_b<W> (4 * sm_count ceiling target) eliminates wave-tail
//     stalls on W=4 moderate-A shapes (e.g. A=4096 on 46-SM SM86 & 58-SM SM89).
//   - Static mutex-guarded cache of inv_psi per (device, L, nf, W) (stream-capture
//     and cross-stream safe -> 0 us during CUDA Graph replay!), adaptive VRAM-aware
//     choose_nufft_b_micro (NEVER calls cudaMemGetInfo), and at::empty output safety.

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
#include <mutex>
#include <unordered_map>

#include "arch_traits.cuh"
#include "matrix_free.cuh"

namespace torchcst::split_fourier {
namespace nufft_detail {

constexpr int kBlockThreads = 128;
constexpr int kWarpsPerCta = kBlockThreads / 32;  // 4 warps per CTA
constexpr int kSmemCells = 32;                    // 32 contiguous cells per SMEM spread window
constexpr int kSortMinAtoms = 256;                // Skip bucket sort on tiny atom counts
constexpr int kMaxSortBins = 2048;                // 8 KB SMEM histogram & 2-bin/thread 1-CTA scan
constexpr int kMaxCachedDevices = 64;

struct DeviceHwInfo {
    int64_t total_global_mem;
    int l2_cache_bytes;
    int sm_count;
};

// CUDA-Graph-safe cached per-device hardware query.
// Populated once per device index during warmup/first call; subsequent calls
// perform only acquire atomic loads with ZERO CUDA API calls (NEVER cudaMemGetInfo).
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
// Device helpers: templated W in {4, 8} ES kernel & sub-warp reductions
// -----------------------------------------------------------------------------

template <int W>
__device__ __forceinline__ float subwarp_sum(float v, unsigned mask) {
    v += __shfl_xor_sync(mask, v, 1);
    v += __shfl_xor_sync(mask, v, 2);
    if constexpr (W == 8) {
        v += __shfl_xor_sync(mask, v, 4);
    }
    return v;
}

// Parallel lockstep dual-axis ES setup:
//   q == 0 computes output-axis FP64 turns reduction + 2 sincosf + band gains
//   q == 1 computes input-axis  FP64 turns reduction + 2 sincosf + band gains
// simultaneously in lockstep, broadcasts across the W-lane sub-warp via __shfl_sync,
// and computes only pure-FP32 (idx_o, wo) and (idx_i, wi) per lane!
// Eliminates 4x-8x redundant FP64/SFU work per axis (8x-16x lower setup latency).
template <int W>
__device__ __forceinline__ void compute_es_pair_lanes(
    const float* __restrict__ pa,  // [5] = (amp, co, so, ci, si)
    double inv_n_speed_o,          // precomputed inv_speed_o / double(no)
    int no,
    int nf_out,
    double inv_n_speed_i,          // precomputed inv_speed_i / double(ni)
    int ni,
    int nf_in,
    int q,                         // 0..W-1
    int base_lane,                 // g * W
    unsigned smask,
    int& u_floor_o,
    int& idx_o,
    float& wo,
    float& po0_re,
    float& po0_im,
    float& po1_re,
    float& po1_im,
    float& go_lo,
    float& go_hi,
    int& u_floor_i,
    int& idx_i,
    float& wi,
    float& pi0_re,
    float& pi0_im,
    float& pi1_re,
    float& pi1_im,
    float& gi_lo,
    float& gi_hi) {
    static_assert(W == 4 || W == 8, "ES support width W must be 4 or 8");
    constexpr int kLeftRad = (W == 8) ? 3 : 1;
    constexpr float kInvHalfW = (W == 8) ? 0.25f : 0.5f;
    constexpr float kBetaF = (W == 8) ? 18.4f : 8.9f;

    int uf_loc = 0;
    float ufrac_loc = 0.0f;
    float p0r_loc = 0.0f, p0i_loc = 0.0f, p1r_loc = 0.0f, p1i_loc = 0.0f;
    float glo_loc = 0.0f, ghi_loc = 0.0f;

    if (q < 2) {
        const bool is_in = (q == 1);
        const float c_ax = __ldg(pa + (is_in ? 3 : 1));
        const float s_ax = __ldg(pa + (is_in ? 4 : 2));
        const double inv_ns = is_in ? inv_n_speed_i : inv_n_speed_o;
        const int n_ax = is_in ? ni : no;
        const int nf_ax = is_in ? nf_in : nf_out;

        split_fourier_band_gains(s_ax, n_ax, glo_loc, ghi_loc);

        // FP64 turns reduction with zero FP64 division keeps full 24-bit u_frac for any Nf & |c|.
        const double turns = static_cast<double>(c_ax) * inv_ns;
        const double turns_frac = turns - floor(turns);
        const double u64 = turns_frac * static_cast<double>(nf_ax);
        const double u_floor_d = floor(u64);
        uf_loc = static_cast<int>(u_floor_d) & (nf_ax - 1);
        ufrac_loc = static_cast<float>(u64 - u_floor_d);

        // Band-center phases: phi_r = (2 * (r * L + k_mid) + 1) * pi * turns (mod 2*pi in FP64)
        const int L = n_ax >> 2;
        const int k_mid = L >> 1;
        const double alpha_turns = turns * 0.5;
        const double t0 = static_cast<double>(2 * k_mid + 1) * alpha_turns;
        const double t1 = static_cast<double>(2 * (L + k_mid) + 1) * alpha_turns;
        const double phi0 = kTwoPi * (t0 - rint(t0));
        const double phi1 = kTwoPi * (t1 - rint(t1));
        sincosf(static_cast<float>(phi0), &p0i_loc, &p0r_loc);
        sincosf(static_cast<float>(phi1), &p1i_loc, &p1r_loc);
    }

    // Broadcast output axis from q == 0 (base_lane)
    u_floor_o = __shfl_sync(smask, uf_loc, base_lane);
    const float ufrac_o = __shfl_sync(smask, ufrac_loc, base_lane);
    po0_re = __shfl_sync(smask, p0r_loc, base_lane);
    po0_im = __shfl_sync(smask, p0i_loc, base_lane);
    po1_re = __shfl_sync(smask, p1r_loc, base_lane);
    po1_im = __shfl_sync(smask, p1i_loc, base_lane);
    go_lo = __shfl_sync(smask, glo_loc, base_lane);
    go_hi = __shfl_sync(smask, ghi_loc, base_lane);

    // Broadcast input axis from q == 1 (base_lane + 1)
    u_floor_i = __shfl_sync(smask, uf_loc, base_lane + 1);
    const float ufrac_i = __shfl_sync(smask, ufrac_loc, base_lane + 1);
    pi0_re = __shfl_sync(smask, p0r_loc, base_lane + 1);
    pi0_im = __shfl_sync(smask, p0i_loc, base_lane + 1);
    pi1_re = __shfl_sync(smask, p1r_loc, base_lane + 1);
    pi1_im = __shfl_sync(smask, p1i_loc, base_lane + 1);
    gi_lo = __shfl_sync(smask, glo_loc, base_lane + 1);
    gi_hi = __shfl_sync(smask, ghi_loc, base_lane + 1);

    // Per-lane ES window weights & periodic indices (pure FP32!)
    const float q_off = static_cast<float>(q - kLeftRad);
    idx_o = (u_floor_o - kLeftRad + q + nf_out) & (nf_out - 1);
    const float zo = (q_off - ufrac_o) * kInvHalfW;
    wo = expf(kBetaF * (sqrtf(fmaxf(1.0f - zo * zo, 0.0f)) - 1.0f));

    idx_i = (u_floor_i - kLeftRad + q + nf_in) & (nf_in - 1);
    const float zi = (q_off - ufrac_i) * kInvHalfW;
    wi = expf(kBetaF * (sqrtf(fmaxf(1.0f - zi * zi, 0.0f)) - 1.0f));
}

// Inside-warp register pre-combine + per-warp SMEM atomicAdd.
// MUST be called UNCONDITIONALLY by all 32 lanes of every warp!
//   cell_key = local_cell (0..31) if this lane is writing, else -1.
// Because XOR strides are multiples of W, peer lanes always share the exact same q,
// so cell_key == peer_cell_key >= 0 iff both atoms are active AND share u_floor.
// Collapses up to 4 (W=8) or 8 (W=4) identical-u_floor atoms into 1 single writer
// per warp before touching that warp's private SMEM slice!
template <int W>
__device__ __forceinline__ void warp_precombine_and_smem_add(
    int cell_key,
    float r0,
    float i0,
    float r1,
    float i1,
    float (*s_warp)[kSmemCells]) {
    const int lane = static_cast<int>(threadIdx.x) & 31;

    {
        const int pk = __shfl_xor_sync(0xffffffffu, cell_key, W);
        const float pr0 = __shfl_xor_sync(0xffffffffu, r0, W);
        const float pi0 = __shfl_xor_sync(0xffffffffu, i0, W);
        const float pr1 = __shfl_xor_sync(0xffffffffu, r1, W);
        const float pi1 = __shfl_xor_sync(0xffffffffu, i1, W);
        if (cell_key >= 0 && cell_key == pk) {
            if ((lane & W) == 0) {
                r0 += pr0;
                i0 += pi0;
                r1 += pr1;
                i1 += pi1;
            } else {
                cell_key = -1;
            }
        }
    }
    {
        constexpr int kS2 = 2 * W;
        const int pk = __shfl_xor_sync(0xffffffffu, cell_key, kS2);
        const float pr0 = __shfl_xor_sync(0xffffffffu, r0, kS2);
        const float pi0 = __shfl_xor_sync(0xffffffffu, i0, kS2);
        const float pr1 = __shfl_xor_sync(0xffffffffu, r1, kS2);
        const float pi1 = __shfl_xor_sync(0xffffffffu, i1, kS2);
        if (cell_key >= 0 && cell_key == pk) {
            if ((lane & kS2) == 0) {
                r0 += pr0;
                i0 += pi0;
                r1 += pr1;
                i1 += pi1;
            } else {
                cell_key = -1;
            }
        }
    }
    if constexpr (W == 4) {
        constexpr int kS3 = 16;
        const int pk = __shfl_xor_sync(0xffffffffu, cell_key, kS3);
        const float pr0 = __shfl_xor_sync(0xffffffffu, r0, kS3);
        const float pi0 = __shfl_xor_sync(0xffffffffu, i0, kS3);
        const float pr1 = __shfl_xor_sync(0xffffffffu, r1, kS3);
        const float pi1 = __shfl_xor_sync(0xffffffffu, i1, kS3);
        if (cell_key >= 0 && cell_key == pk) {
            if ((lane & kS3) == 0) {
                r0 += pr0;
                i0 += pi0;
                r1 += pr1;
                i1 += pi1;
            } else {
                cell_key = -1;
            }
        }
    }

    if (cell_key >= 0) {
        atomicAdd(&s_warp[0][cell_key], r0);
        atomicAdd(&s_warp[1][cell_key], i0);
        atomicAdd(&s_warp[2][cell_key], r1);
        atomicAdd(&s_warp[3][cell_key], i1);
    }
}

// -----------------------------------------------------------------------------
// Deconvolution weights inv_psi(m) + static CUDA-Graph-safe cache
// -----------------------------------------------------------------------------

template <int W>
__global__ void compute_inv_psi_kernel(float* __restrict__ inv_psi, int L, int nf) {
    static_assert(W == 4 || W == 8, "ES support width W must be 4 or 8");
    // 32-point symmetric Gauss-Legendre positive nodes x_j in (0, 1)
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
    // Pre-baked W * w_j * exp(beta * (sqrt(1 - x_j^2) - 1))
    //   W = 8, beta = 18.4 -> quad err < 2e-11, end-to-end rel L2 ~ 3e-7 .. 6e-7
    //   W = 4, beta =  8.9 -> quad err < 6e-8,  end-to-end rel L2 ~ 1.0e-3
    constexpr double kGL32WeightedPsiW8[16] = {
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
    constexpr double kGL32WeightedPsiW4[16] = {
        3.82168643625744653e-01,
        3.48452276846416498e-01,
        2.89853811885279367e-01,
        2.20227442788353239e-01,
        1.53094860390588228e-01,
        9.75855898137791972e-02,
        5.71789902088079074e-02,
        3.08802050812731869e-02,
        1.54116105730713465e-02,
        7.12281276145850135e-03,
        3.05114599702349491e-03,
        1.20922454480467192e-03,
        4.40099262478288293e-04,
        1.44067563319591279e-04,
        3.99639676785134337e-05,
        7.39304996433948632e-06,
    };

    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    if (idx >= L) {
        return;
    }
    const int k_mid = L >> 1;
    const int m = idx - k_mid;
    const double scale =
        (kPi * static_cast<double>(W) / static_cast<double>(nf)) * static_cast<double>(m);
    double sum = 0.0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const double w_psi = (W == 8) ? kGL32WeightedPsiW8[j] : kGL32WeightedPsiW4[j];
        sum += w_psi * cos(scale * kGL32PosX[j]);
    }
    inv_psi[idx] = static_cast<float>(1.0 / sum);
}

struct InvPsiCacheKey {
    int dev_idx;
    int L;
    int nf;
    int W;
    bool operator==(const InvPsiCacheKey& o) const {
        return dev_idx == o.dev_idx && L == o.L && nf == o.nf && W == o.W;
    }
};

struct InvPsiCacheKeyHash {
    size_t operator()(const InvPsiCacheKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.dev_idx) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<uint64_t>(k.L) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(k.nf) * 0x94d049bb133111ebULL;
        h ^= static_cast<uint64_t>(k.W);
        return static_cast<size_t>(h ^ (h >> 30));
    }
};

struct InvPsiCacheEntry {
    at::Tensor tensor;
    cudaStream_t creator_stream = nullptr;
    cudaEvent_t ready_event = nullptr;
    bool is_ready = false;
};

struct InvPsiCache {
    std::mutex mu;
    std::unordered_map<InvPsiCacheKey, InvPsiCacheEntry, InvPsiCacheKeyHash> entries;
};

template <int W>
inline at::Tensor get_cached_inv_psi(
    int dev_idx, int n, int nf, const at::TensorOptions& f32_opts, cudaStream_t stream) {
    // Heap-allocated once so CUDA tensors/events are never destroyed after driver teardown at exit.
    static InvPsiCache* cache = new InvPsiCache();
    const int L = n >> 2;
    const InvPsiCacheKey key{dev_idx, L, nf, W};

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);

    {
        std::lock_guard<std::mutex> lock(cache->mu);
        auto it = cache->entries.find(key);
        if (it != cache->entries.end()) {
            InvPsiCacheEntry& entry = it->second;
            if (!entry.is_ready && !is_capturing && entry.ready_event != nullptr) {
                if (cudaEventQuery(entry.ready_event) == cudaSuccess) {
                    entry.is_ready = true;
                } else if (stream != entry.creator_stream) {
                    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, entry.ready_event, 0));
                }
            }
            if (entry.is_ready || stream == entry.creator_stream || !is_capturing) {
                return entry.tensor;
            }
            // Capturing on a different stream while creator_stream hasn't been confirmed ready:
            // fall through to compute inv_psi directly on the capture stream (zero external event waits!).
        }
    }

    at::Tensor inv_psi = at::empty({L}, f32_opts);
    const int block = 256;
    const int grid = (L + block - 1) / block;
    compute_inv_psi_kernel<W><<<grid, block, 0, stream>>>(inv_psi.data_ptr<float>(), L, nf);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Only insert into the global cache when NOT inside CUDA Graph stream capture
    // (avoids caching a capture-pool tensor that could outlive the graph pool).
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
                key, InvPsiCacheEntry{inv_psi, stream, ev, ev == nullptr}).second;
            if (!inserted && ev != nullptr) {
                cudaEventDestroy(ev);
            }
        } else if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    return inv_psi;
}

// -----------------------------------------------------------------------------
// Fast 3-kernel CUDA-Graph-safe bucket sort (adaptive K <= 2048 bins, 8 KB SMEM)
// -----------------------------------------------------------------------------

__global__ void bucket_count_kernel(
    const float* __restrict__ p,
    int* __restrict__ bin_counts,
    int16_t* __restrict__ atom_bins,
    int A,
    int c_col,
    int nf,
    int bin_shift,
    int K,
    double inv_n_speed) {
    __shared__ int s_hist[kMaxSortBins];
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < K; i += static_cast<int>(blockDim.x)) {
        s_hist[i] = 0;
    }
    __syncthreads();

    const int nf_mask = nf - 1;
    const double nf_d = static_cast<double>(nf);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int a = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
         a < A;
         a += stride) {
        const float c = p[int64_t(a) * 5 + c_col];
        const double turns = static_cast<double>(c) * inv_n_speed;
        const double u64 = (turns - floor(turns)) * nf_d;
        const int u_floor = static_cast<int>(floor(u64)) & nf_mask;
        const int bin = u_floor >> bin_shift;
        atom_bins[a] = static_cast<int16_t>(bin);
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();

    for (int i = tid; i < K; i += static_cast<int>(blockDim.x)) {
        const int cnt = s_hist[i];
        if (cnt > 0) {
            atomicAdd(&bin_counts[i], cnt);
        }
    }
}

// 1-CTA 1024-thread exclusive prefix scan supporting up to K <= 2048 bins (2 bins/thread).
__global__ void bucket_scan_kernel(
    const int* __restrict__ bin_counts,
    int* __restrict__ bin_cursors,
    int K) {
    __shared__ int s_warp_sums[32];
    const int tid = static_cast<int>(threadIdx.x);  // 0..1023
    const int warp_id = tid >> 5;                   // 0..31
    const int lane = tid & 31;                      // 0..31

    const int i0 = tid << 1;
    const int i1 = i0 + 1;
    const int v0 = (i0 < K) ? bin_counts[i0] : 0;
    const int v1 = (i1 < K) ? bin_counts[i1] : 0;
    const int val = v0 + v1;

    int incl = val;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, incl, offset);
        if (lane >= offset) {
            incl += up;
        }
    }
    if (lane == 31) {
        s_warp_sums[warp_id] = incl;
    }
    __syncthreads();

    if (warp_id == 0) {
        const int w = s_warp_sums[lane];
        int w_incl = w;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, w_incl, offset);
            if (lane >= offset) {
                w_incl += up;
            }
        }
        s_warp_sums[lane] = w_incl - w;  // exclusive warp prefix
    }
    __syncthreads();

    const int excl_pair = s_warp_sums[warp_id] + (incl - val);
    if (i0 < K) {
        bin_cursors[i0] = excl_pair;
    }
    if (i1 < K) {
        bin_cursors[i1] = excl_pair + v0;
    }
}

__global__ void bucket_scatter_kernel(
    const int16_t* __restrict__ atom_bins,
    int* __restrict__ bin_cursors,
    int* __restrict__ sorted_idx,
    int A) {
    const int a = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (a >= A) {
        return;
    }
    const int bin = static_cast<int>(atom_bins[a]);
    const int pos = atomicAdd(&bin_cursors[bin], 1);
    sorted_idx[pos] = a;
}

inline at::Tensor build_coarse_sorted_atoms(
    const float* p_ptr,
    int A,
    int c_col,
    int nf,
    double inv_n_speed,
    const at::TensorOptions& base_opts,
    cudaStream_t stream) {
    if (A < kSortMinAtoms) {
        return at::Tensor();
    }
    // Use the finest bin resolution fitting K <= 2048 (8 KB SMEM histogram + 1-CTA scan):
    //   nf <= 2048 (n <= 4096): bin_shift = 0 (exact u_floor sort -> 16x-32x fewer global atomics!)
    //   nf == 4096 (n == 8192): bin_shift = 1 (2-cell bins -> ~100% SMEM hit)
    //   nf == 8192 (n == 16384): bin_shift = 2 (4-cell bins -> ~100% SMEM hit)
    int bin_shift = 0;
    while ((nf >> bin_shift) > kMaxSortBins) {
        ++bin_shift;
    }
    const int K = std::max(1, nf >> bin_shift);

    auto i32_opts = base_opts.dtype(torch::kInt32);
    auto i16_opts = base_opts.dtype(torch::kInt16);

    at::Tensor bin_counts = at::empty({K}, i32_opts);
    at::Tensor bin_cursors = at::empty({K}, i32_opts);
    at::Tensor atom_bins = at::empty({A}, i16_opts);
    at::Tensor sorted_idx = at::empty({A}, i32_opts);

    C10_CUDA_CHECK(cudaMemsetAsync(
        bin_counts.data_ptr(), 0, static_cast<size_t>(K) * sizeof(int), stream));

    const int count_grid = std::min((A + 255) / 256, 256);
    bucket_count_kernel<<<count_grid, 256, 0, stream>>>(
        p_ptr,
        bin_counts.data_ptr<int>(),
        atom_bins.data_ptr<int16_t>(),
        A,
        c_col,
        nf,
        bin_shift,
        K,
        inv_n_speed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    bucket_scan_kernel<<<1, 1024, 0, stream>>>(
        bin_counts.data_ptr<int>(), bin_cursors.data_ptr<int>(), K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const int scatter_grid = (A + 255) / 256;
    bucket_scatter_kernel<<<scatter_grid, 256, 0, stream>>>(
        atom_bins.data_ptr<int16_t>(),
        bin_cursors.data_ptr<int>(),
        sorted_idx.data_ptr<int>(),
        A);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return sorted_idx;
}

// -----------------------------------------------------------------------------
// Zero-divide 2D Type-2 Pack & Type-1 Unpack Kernels
// -----------------------------------------------------------------------------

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
// Fused Forward Kernel <W in {4, 8}> with Per-Warp Ping-Pong SMEM & Warp Pre-Combine
//
// 128 threads = 4 warps = (128 / W) atoms per CTA (16 for W=8, 32 for W=4).
//   - Lockstep dual-axis compute_es_pair_lanes<W>: q==0 (out) & q==1 (in) in parallel!
//   - When CTA output span <= (32 - W) (>99% of CTAs), pre-combines identical-u_floor
//     atoms in registers inside each warp, accumulates into warp-private SMEM slices
//     s_spread[pair][slot][warp_id][comp][cell] (8 KB ping-pong), and synchronizes
//     ONLY ONCE per 2 batch rows (0.5 barriers/batch)!
// -----------------------------------------------------------------------------

template <int W>
__global__ __launch_bounds__(128, 8) void nufft_fwd_interp_spread_kernel(
    const float2* __restrict__ f_in,        // [b_cur, 2, nf_in]
    const float* __restrict__ p,            // [A, 5]
    const int* __restrict__ sorted_out_idx, // [A] or nullptr
    float* __restrict__ grid_out_f,         // [b_cur, 2, nf_out, 2]
    int b_cur,
    int A,
    int no,
    int ni,
    int nf_out,
    int nf_in,
    double inv_n_speed_o,
    double inv_n_speed_i,
    int b_per_block,
    int b_tile) {
    static_assert(W == 4 || W == 8, "ES width W must be 4 or 8");
    constexpr int kLogW = (W == 8) ? 3 : 2;
    constexpr int kAtomsPerBlock = kBlockThreads / W;
    constexpr int kLeftRad = (W == 8) ? 3 : 1;
    constexpr unsigned kSubMaskBase = (W == 8) ? 0xffu : 0x0fu;

    const int b_start = static_cast<int>(blockIdx.y) * b_per_block;
    const int b_end = min(b_cur, b_start + b_per_block);
    if (b_start >= b_end) {
        return;  // uniform across entire CTA
    }

    // Union span (min_u/max_u) with ping-pong per-warp SMEM so static SMEM is EXACTLY
    // 8192 bytes (8.000 KB, zero 1 KB rounding waste -> 8 KB more L1 cache per SM!).
    __shared__ union {
        struct {
            int min_u;
            int max_u;
        } span;
        float spread[2][2][kWarpsPerCta][4][kSmemCells];
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> kLogW;
    const int q = lane & (W - 1);
    const int base_lane = g * W;
    const unsigned smask = kSubMaskBase << base_lane;

    const int slot = static_cast<int>(blockIdx.x) * kAtomsPerBlock + (tid >> kLogW);
    const int a = (slot < A) ? (sorted_out_idx ? sorted_out_idx[slot] : slot) : -1;

    float gi_lo = 0.0f, gi_hi = 0.0f;
    float spread0_re = 0.0f, spread0_im = 0.0f, spread1_re = 0.0f, spread1_im = 0.0f;
    float wi = 0.0f;
    float pi0_re = 0.0f, pi0_im = 0.0f, pi1_re = 0.0f, pi1_im = 0.0f;
    int idx_i = 0, idx_o = 0;
    int u_floor_o = 0;
    bool active = false;

    if (a >= 0) {
        const float* pa = p + int64_t(a) * 5;
        const float amp = __ldg(pa);
        if (amp != 0.0f) {
            active = true;
            int u_floor_i_unused = 0;
            float wo = 0.0f;
            float go_lo = 0.0f, go_hi = 0.0f;
            float po0_re = 0.0f, po0_im = 0.0f, po1_re = 0.0f, po1_im = 0.0f;
            compute_es_pair_lanes<W>(
                pa, inv_n_speed_o, no, nf_out, inv_n_speed_i, ni, nf_in,
                q, base_lane, smask,
                u_floor_o, idx_o, wo, po0_re, po0_im, po1_re, po1_im, go_lo, go_hi,
                u_floor_i_unused, idx_i, wi, pi0_re, pi0_im, pi1_re, pi1_im, gi_lo, gi_hi);

            const float aw0 = (amp * go_lo) * wo;
            const float aw1 = (amp * go_hi) * wo;
            spread0_re = aw0 * po0_re;
            spread0_im = aw0 * po0_im;
            spread1_re = aw1 * po1_re;
            spread1_im = aw1 * po1_im;
        }
    }

    // Determine CTA-wide output spread span (all 128 threads participate!)
    if (tid == 0) {
        smem.span.min_u = nf_out;
        smem.span.max_u = -1;
    }
    __syncthreads();
    if (active && q == 0) {
        atomicMin(&smem.span.min_u, u_floor_o);
        atomicMax(&smem.span.max_u, u_floor_o);
    }
    __syncthreads();

    const int min_u = smem.span.min_u;
    const int max_u = smem.span.max_u;
    if (max_u < 0) {
        return;  // uniform across entire CTA: zero active atoms
    }
    const bool use_smem = ((max_u - min_u) <= (kSmemCells - W));

    const int b_tile_mask = b_tile - 1;
    const int64_t in_stride = int64_t(nf_in) << 1;
    const int64_t out_stride_f = int64_t(nf_out) << 2;

    if (use_smem) {
        // Fence reads of smem.span before repurposing the union as smem.spread
        __syncthreads();
        // CTA-uniform stagger so all 128 threads collaborate on the same (b0, b1)!
        const int stagger_seed = static_cast<int>(blockIdx.x) * 7;
        const int cell_key = active ? ((u_floor_o - min_u) + q) : -1;
        const int flush_comp = warp_id;            // 0..3
        const int flush_cell = lane;               // 0..31
        const int flush_band = flush_comp >> 1;    // 0..1
        const int flush_reim = flush_comp & 1;     // 0..1
        const int flush_gbin = ((min_u - kLeftRad) + flush_cell + nf_out) & (nf_out - 1);
        const int flush_off =
            ((flush_band * nf_out + flush_gbin) << 1) + flush_reim;

        // Zero both ping-pong pairs once before loop (1 barrier per 2 batches thereafter!)
        #pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            #pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
                #pragma unroll
                for (int w = 0; w < kWarpsPerCta; ++w) {
                    smem.spread[pr][sl][w][flush_comp][flush_cell] = 0.0f;
                }
            }
        }
        __syncthreads();

        int cur_pair = 0;
        for (int tile0 = b_start; tile0 < b_end; tile0 += b_tile) {
            const int tile_len = min(b_tile, b_end - tile0);
            int off =
                (tile_len == b_tile) ? (stagger_seed & b_tile_mask) : (stagger_seed % tile_len);
            int step = 0;

            for (; step + 1 < tile_len; step += 2) {
                const int b0 = tile0 + off;
                if (++off == tile_len) off = 0;
                const int b1 = tile0 + off;
                if (++off == tile_len) off = 0;

                float h0 = 0.0f;
                float h1 = 0.0f;
                if (active) {
                    const int64_t r0 = int64_t(b0) * in_stride + idx_i;
                    const int64_t r1 = int64_t(b1) * in_stride + idx_i;
                    const float2 a0 = __ldg(f_in + r0);
                    const float2 a1 = __ldg(f_in + r0 + nf_in);
                    const float2 c0 = __ldg(f_in + r1);
                    const float2 c1 = __ldg(f_in + r1 + nf_in);

                    h0 = fmaf(
                        gi_lo,
                        fmaf(subwarp_sum<W>(a0.x * wi, smask), pi0_re,
                             -subwarp_sum<W>(a0.y * wi, smask) * pi0_im),
                        gi_hi *
                            fmaf(subwarp_sum<W>(a1.x * wi, smask), pi1_re,
                                 -subwarp_sum<W>(a1.y * wi, smask) * pi1_im));

                    h1 = fmaf(
                        gi_lo,
                        fmaf(subwarp_sum<W>(c0.x * wi, smask), pi0_re,
                             -subwarp_sum<W>(c0.y * wi, smask) * pi0_im),
                        gi_hi *
                            fmaf(subwarp_sum<W>(c1.x * wi, smask), pi1_re,
                                 -subwarp_sum<W>(c1.y * wi, smask) * pi1_im));
                }

                // Unconditional warp-converged register pre-combine + per-warp SMEM add
                warp_precombine_and_smem_add<W>(
                    cell_key,
                    h0 * spread0_re, h0 * spread0_im, h0 * spread1_re, h0 * spread1_im,
                    smem.spread[cur_pair][0][warp_id]);
                warp_precombine_and_smem_add<W>(
                    cell_key,
                    h1 * spread0_re, h1 * spread0_im, h1 * spread1_re, h1 * spread1_im,
                    smem.spread[cur_pair][1][warp_id]);

                // Single barrier fences cur_pair writes AND prior (1 - cur_pair) zeroing!
                __syncthreads();
                const float v0 = smem.spread[cur_pair][0][0][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][0][1][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][0][2][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][0][3][flush_comp][flush_cell];
                const float v1 = smem.spread[cur_pair][1][0][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][1][1][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][1][2][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][1][3][flush_comp][flush_cell];
                #pragma unroll
                for (int w = 0; w < kWarpsPerCta; ++w) {
                    smem.spread[cur_pair][0][w][flush_comp][flush_cell] = 0.0f;
                    smem.spread[cur_pair][1][w][flush_comp][flush_cell] = 0.0f;
                }
                if (v0 != 0.0f) {
                    atomicAdd(&grid_out_f[int64_t(b0) * out_stride_f + flush_off], v0);
                }
                if (v1 != 0.0f) {
                    atomicAdd(&grid_out_f[int64_t(b1) * out_stride_f + flush_off], v1);
                }
                cur_pair ^= 1;
            }

            if (step < tile_len) {
                const int b = tile0 + off;
                float h = 0.0f;
                if (active) {
                    const int64_t r = int64_t(b) * in_stride + idx_i;
                    const float2 a0 = __ldg(f_in + r);
                    const float2 a1 = __ldg(f_in + r + nf_in);
                    h = fmaf(
                        gi_lo,
                        fmaf(subwarp_sum<W>(a0.x * wi, smask), pi0_re,
                             -subwarp_sum<W>(a0.y * wi, smask) * pi0_im),
                        gi_hi *
                            fmaf(subwarp_sum<W>(a1.x * wi, smask), pi1_re,
                                 -subwarp_sum<W>(a1.y * wi, smask) * pi1_im));
                }

                warp_precombine_and_smem_add<W>(
                    cell_key,
                    h * spread0_re, h * spread0_im, h * spread1_re, h * spread1_im,
                    smem.spread[cur_pair][0][warp_id]);

                __syncthreads();
                const float v0 = smem.spread[cur_pair][0][0][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][0][1][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][0][2][flush_comp][flush_cell] +
                                 smem.spread[cur_pair][0][3][flush_comp][flush_cell];
                #pragma unroll
                for (int w = 0; w < kWarpsPerCta; ++w) {
                    smem.spread[cur_pair][0][w][flush_comp][flush_cell] = 0.0f;
                }
                if (v0 != 0.0f) {
                    atomicAdd(&grid_out_f[int64_t(b) * out_stride_f + flush_off], v0);
                }
                cur_pair ^= 1;
            }
        }
    } else {
        // Direct global fallback for the < 1% of CTAs straddling wide bin boundaries
        if (!active) {
            return;
        }
        const int64_t out_band1_f = int64_t(nf_out) << 1;
        const int stagger_seed = static_cast<int>(blockIdx.x) * 7 + warp_id * 3 + g;

        for (int tile0 = b_start; tile0 < b_end; tile0 += b_tile) {
            const int tile_len = min(b_tile, b_end - tile0);
            int off =
                (tile_len == b_tile) ? (stagger_seed & b_tile_mask) : (stagger_seed % tile_len);
            int step = 0;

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

                const float h0 = fmaf(
                    gi_lo,
                    fmaf(subwarp_sum<W>(a0.x * wi, smask), pi0_re,
                         -subwarp_sum<W>(a0.y * wi, smask) * pi0_im),
                    gi_hi *
                        fmaf(subwarp_sum<W>(a1.x * wi, smask), pi1_re,
                             -subwarp_sum<W>(a1.y * wi, smask) * pi1_im));

                const float h1 = fmaf(
                    gi_lo,
                    fmaf(subwarp_sum<W>(c0.x * wi, smask), pi0_re,
                         -subwarp_sum<W>(c0.y * wi, smask) * pi0_im),
                    gi_hi *
                        fmaf(subwarp_sum<W>(c1.x * wi, smask), pi1_re,
                             -subwarp_sum<W>(c1.y * wi, smask) * pi1_im));

                const int64_t o0 = int64_t(b0) * out_stride_f + (int64_t(idx_o) << 1);
                atomicAdd(&grid_out_f[o0], h0 * spread0_re);
                atomicAdd(&grid_out_f[o0 + 1], h0 * spread0_im);
                atomicAdd(&grid_out_f[o0 + out_band1_f], h0 * spread1_re);
                atomicAdd(&grid_out_f[o0 + out_band1_f + 1], h0 * spread1_im);

                const int64_t o1 = int64_t(b1) * out_stride_f + (int64_t(idx_o) << 1);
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
                const float h = fmaf(
                    gi_lo,
                    fmaf(subwarp_sum<W>(a0.x * wi, smask), pi0_re,
                         -subwarp_sum<W>(a0.y * wi, smask) * pi0_im),
                    gi_hi *
                        fmaf(subwarp_sum<W>(a1.x * wi, smask), pi1_re,
                             -subwarp_sum<W>(a1.y * wi, smask) * pi1_im));

                const int64_t o = int64_t(b) * out_stride_f + (int64_t(idx_o) << 1);
                atomicAdd(&grid_out_f[o], h * spread0_re);
                atomicAdd(&grid_out_f[o + 1], h * spread0_im);
                atomicAdd(&grid_out_f[o + out_band1_f], h * spread1_re);
                atomicAdd(&grid_out_f[o + out_band1_f + 1], h * spread1_im);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Zero-Spill Fused Backward Kernel <W in {4, 8}, ComputeDx, ComputeDp>
//
// Sorted by u_floor_in so all atoms in a CTA:
//   1. Gather F_in and Fd_in from the SAME L1 cache sector!
//   2. Pre-combine identical-u_floor grid_dx spreads in warp registers, accumulate
//      into per-warp ping-pong SMEM (8 KB, 1 barrier per 2 batches) -> 16x-32x fewer
//      global atomic transactions with zero cross-warp SMEM contention!
//   3. Finish output axis (G, dg_dco, dg_dso) + grid_dx spread BEFORE loading F_in/Fd_in,
//      cutting peak live registers by ~18 regs -> <= 64 regs with ZERO stack spills!
// -----------------------------------------------------------------------------

template <int W, bool ComputeDx, bool ComputeDp, bool UseSmem>
__device__ __forceinline__ void bwd_process_one_b(
    int b,
    int cell_key,
    float (*s_warp)[kSmemCells],
    const float2* __restrict__ f_out,
    const float2* __restrict__ fd_out,
    const float2* __restrict__ f_in,
    const float2* __restrict__ fd_in,
    float* __restrict__ grid_dx_f,
    int nf_out,
    int nf_in,
    int idx_o,
    int idx_i,
    int q,
    unsigned smask,
    bool active_atom,
    float amp,
    float go_lo,
    float go_hi,
    float gi_lo,
    float gi_hi,
    float wo,
    float wi,
    float po0_re,
    float po0_im,
    float po1_re,
    float po1_im,
    float pi0_re,
    float pi0_im,
    float pi1_re,
    float pi1_im,
    float co_mid0,
    float co_mid1,
    float ci_mid0,
    float ci_mid1,
    float& acc_amp,
    float& acc_co,
    float& acc_so,
    float& acc_ci,
    float& acc_si) {
    const bool nonzero_amp = active_atom && (amp != 0.0f);

    float g_ba = 0.0f;
    float dg_dco = 0.0f;
    float dg_dso = 0.0f;
    float sr0 = 0.0f, si0 = 0.0f, sr1 = 0.0f, si1 = 0.0f;

    // Stage 1: Output axis (F_out -> G; Fd_out -> dg_dco, dg_dso) BEFORE computing sr0..si1
    // so all output-axis temporaries (fo0/1, to0/1, fdo0/1, tdo0/1, row_o) die first!
    if (active_atom) {
        const int64_t row_o = (int64_t(b) * nf_out << 1) + idx_o;
        const float2 fo0 = __ldg(f_out + row_o);
        const float2 fo1 = __ldg(f_out + row_o + nf_out);

        const float to0_re = subwarp_sum<W>(fo0.x * wo, smask);
        const float to0_im = subwarp_sum<W>(fo0.y * wo, smask);
        const float to1_re = subwarp_sum<W>(fo1.x * wo, smask);
        const float to1_im = subwarp_sum<W>(fo1.y * wo, smask);
        const float so0_re = fmaf(to0_re, po0_re, -to0_im * po0_im);
        const float so1_re = fmaf(to1_re, po1_re, -to1_im * po1_im);
        g_ba = fmaf(go_lo, so0_re, go_hi * so1_re);

        if constexpr (ComputeDp) {
            if (nonzero_amp) {
                const float2 fdo0 = __ldg(fd_out + row_o);
                const float2 fdo1 = __ldg(fd_out + row_o + nf_out);

                const float tdo0_re = subwarp_sum<W>(fdo0.x * wo, smask);
                const float tdo0_im = subwarp_sum<W>(fdo0.y * wo, smask);
                const float tdo1_re = subwarp_sum<W>(fdo1.x * wo, smask);
                const float tdo1_im = subwarp_sum<W>(fdo1.y * wo, smask);

                if (q == 0) {
                    const float uo0_re = fmaf(-co_mid0, to0_im, 2.0f * tdo0_re);
                    const float uo0_im = fmaf(co_mid0, to0_re, 2.0f * tdo0_im);
                    const float uo1_re = fmaf(-co_mid1, to1_im, 2.0f * tdo1_re);
                    const float uo1_im = fmaf(co_mid1, to1_re, 2.0f * tdo1_im);
                    const float dso0_da = fmaf(po0_re, uo0_re, -po0_im * uo0_im);
                    const float dso1_da = fmaf(po1_re, uo1_re, -po1_im * uo1_im);
                    dg_dco = fmaf(go_lo, dso0_da, go_hi * dso1_da);
                    dg_dso = fmaf(go_hi, so0_re, -go_lo * so1_re);
                }
            }
        }

        if constexpr (ComputeDx) {
            if (nonzero_amp) {
                const float g_aw = (g_ba * amp) * wi;
                const float s0 = g_aw * gi_lo;
                const float s1 = g_aw * gi_hi;
                sr0 = s0 * pi0_re;
                si0 = s0 * pi0_im;
                sr1 = s1 * pi1_re;
                si1 = s1 * pi1_im;
                if constexpr (!UseSmem) {
                    const int64_t dx0 = (int64_t(b) * nf_in << 2) + (int64_t(idx_i) << 1);
                    const int64_t dx_b1 = int64_t(nf_in) << 1;
                    atomicAdd(&grid_dx_f[dx0], sr0);
                    atomicAdd(&grid_dx_f[dx0 + 1], si0);
                    atomicAdd(&grid_dx_f[dx0 + dx_b1], sr1);
                    atomicAdd(&grid_dx_f[dx0 + dx_b1 + 1], si1);
                }
            }
        }
    }

    // Unconditional warp-converged pre-combine + per-warp SMEM spread (frees sr0..si1 before Stage 2!)
    if constexpr (ComputeDx && UseSmem) {
        warp_precombine_and_smem_add<W>(cell_key, sr0, si0, sr1, si1, s_warp);
    }

    // Stage 2: Input axis (F_in -> H -> acc_amp/co/so; Fd_in -> acc_ci/si).
    // Only (g_ba, dg_dco, dg_dso) survive from Stage 1!
    if constexpr (ComputeDp) {
        if (active_atom) {
            const int64_t row_i = (int64_t(b) * nf_in << 1) + idx_i;
            const float2 fi0 = __ldg(f_in + row_i);
            const float2 fi1 = __ldg(f_in + row_i + nf_in);

            const float ti0_re = subwarp_sum<W>(fi0.x * wi, smask);
            const float ti0_im = subwarp_sum<W>(fi0.y * wi, smask);
            const float ti1_re = subwarp_sum<W>(fi1.x * wi, smask);
            const float ti1_im = subwarp_sum<W>(fi1.y * wi, smask);
            const float si0_re = fmaf(ti0_re, pi0_re, -ti0_im * pi0_im);
            const float si1_re = fmaf(ti1_re, pi1_re, -ti1_im * pi1_im);
            const float h_ba = fmaf(gi_lo, si0_re, gi_hi * si1_re);

            if (q == 0) {
                acc_amp = fmaf(h_ba, g_ba, acc_amp);
                if (nonzero_amp) {
                    acc_co = fmaf(h_ba, dg_dco, acc_co);
                    acc_so = fmaf(h_ba, dg_dso, acc_so);
                }
            }

            if (nonzero_amp) {
                const float2 fdi0 = __ldg(fd_in + row_i);
                const float2 fdi1 = __ldg(fd_in + row_i + nf_in);

                const float tdi0_re = subwarp_sum<W>(fdi0.x * wi, smask);
                const float tdi0_im = subwarp_sum<W>(fdi0.y * wi, smask);
                const float tdi1_re = subwarp_sum<W>(fdi1.x * wi, smask);
                const float tdi1_im = subwarp_sum<W>(fdi1.y * wi, smask);

                if (q == 0) {
                    const float ui0_re = fmaf(-ci_mid0, ti0_im, 2.0f * tdi0_re);
                    const float ui0_im = fmaf(ci_mid0, ti0_re, 2.0f * tdi0_im);
                    const float ui1_re = fmaf(-ci_mid1, ti1_im, 2.0f * tdi1_re);
                    const float ui1_im = fmaf(ci_mid1, ti1_re, 2.0f * tdi1_im);
                    const float dsi0_da = fmaf(pi0_re, ui0_re, -pi0_im * ui0_im);
                    const float dsi1_da = fmaf(pi1_re, ui1_re, -pi1_im * ui1_im);
                    const float dh_dci = fmaf(gi_lo, dsi0_da, gi_hi * dsi1_da);
                    const float dh_dsi = fmaf(gi_hi, si0_re, -gi_lo * si1_re);

                    acc_ci = fmaf(g_ba, dh_dci, acc_ci);
                    acc_si = fmaf(g_ba, dh_dsi, acc_si);
                }
            }
        }
    }
}

template <int W, bool ComputeDx, bool ComputeDp>
__global__ __launch_bounds__(128, 8) void nufft_bwd_fused_kernel(
    const float2* __restrict__ f_out,        // [b_cur, 2, nf_out]
    const float2* __restrict__ fd_out,       // [b_cur, 2, nf_out] when ComputeDp else nullptr
    const float2* __restrict__ f_in,         // [b_cur, 2, nf_in]  when ComputeDp else nullptr
    const float2* __restrict__ fd_in,        // [b_cur, 2, nf_in]  when ComputeDp else nullptr
    const float* __restrict__ p,             // [A, 5]
    const int* __restrict__ sorted_in_idx,   // [A] or nullptr
    float* __restrict__ grid_dx_f,           // [b_cur, 2, nf_in, 2] when ComputeDx else nullptr
    float* __restrict__ grad_p,              // [A, 5] when ComputeDp else nullptr
    int b_cur,
    int A,
    int no,
    int ni,
    int nf_out,
    int nf_in,
    double inv_n_speed_o,
    double inv_n_speed_i,
    float co_mid0,
    float co_mid1,
    float ci_mid0,
    float ci_mid1,
    float dalpha_dco,
    float dalpha_dci,
    int b_per_block,
    int b_tile,
    bool accum_direct,
    bool use_atomic_gp) {
    static_assert(W == 4 || W == 8, "ES width W must be 4 or 8");
    constexpr int kLogW = (W == 8) ? 3 : 2;
    constexpr int kAtomsPerBlock = kBlockThreads / W;
    constexpr int kLeftRad = (W == 8) ? 3 : 1;
    constexpr unsigned kSubMaskBase = (W == 8) ? 0xffu : 0x0fu;

    const int b_start = static_cast<int>(blockIdx.y) * b_per_block;
    const int b_end = min(b_cur, b_start + b_per_block);
    if (b_start >= b_end) {
        return;  // uniform across entire CTA
    }

    // Union span (min_u/max_u) with ping-pong per-warp SMEM (EXACTLY 8192 bytes when
    // ComputeDx == true; stripped completely by NVCC when ComputeDx == false).
    __shared__ union {
        struct {
            int min_u;
            int max_u;
        } span;
        float spread[2][2][kWarpsPerCta][4][kSmemCells];
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> kLogW;
    const int q = lane & (W - 1);
    const int base_lane = g * W;
    const unsigned smask = kSubMaskBase << base_lane;

    float amp = 0.0f;
    float go_lo = 0.0f, go_hi = 0.0f, gi_lo = 0.0f, gi_hi = 0.0f;
    float wo = 0.0f, wi = 0.0f;
    float po0_re = 0.0f, po0_im = 0.0f, po1_re = 0.0f, po1_im = 0.0f;
    float pi0_re = 0.0f, pi0_im = 0.0f, pi1_re = 0.0f, pi1_im = 0.0f;
    int idx_o = 0, idx_i = 0;
    int u_floor_i = 0;

    bool active_atom = false;
    {
        const int slot = static_cast<int>(blockIdx.x) * kAtomsPerBlock + (tid >> kLogW);
        if (slot < A) {
            const int a = sorted_in_idx ? sorted_in_idx[slot] : slot;
            const float* pa = p + int64_t(a) * 5;
            amp = __ldg(pa);
            if (ComputeDp || amp != 0.0f) {
                active_atom = true;
                int u_floor_o_unused = 0;
                compute_es_pair_lanes<W>(
                    pa, inv_n_speed_o, no, nf_out, inv_n_speed_i, ni, nf_in,
                    q, base_lane, smask,
                    u_floor_o_unused, idx_o, wo, po0_re, po0_im, po1_re, po1_im, go_lo, go_hi,
                    u_floor_i, idx_i, wi, pi0_re, pi0_im, pi1_re, pi1_im, gi_lo, gi_hi);
            }
        }
    }

    const bool will_spread = ComputeDx && active_atom && (amp != 0.0f);

    // Determine CTA-wide input spread span when ComputeDx is enabled
    int min_u = 0;
    bool use_smem = false;
    if constexpr (ComputeDx) {
        if (tid == 0) {
            smem.span.min_u = nf_in;
            smem.span.max_u = -1;
        }
        __syncthreads();
        if (will_spread && q == 0) {
            atomicMin(&smem.span.min_u, u_floor_i);
            atomicMax(&smem.span.max_u, u_floor_i);
        }
        __syncthreads();
        min_u = smem.span.min_u;
        const int max_u = smem.span.max_u;
        if constexpr (!ComputeDp) {
            if (max_u < 0) {
                return;  // uniform across entire CTA: zero active atoms
            }
        }
        use_smem = (max_u >= 0) && ((max_u - min_u) <= (kSmemCells - W));
    }

    float acc_amp = 0.0f;
    float acc_co = 0.0f;
    float acc_so = 0.0f;
    float acc_ci = 0.0f;
    float acc_si = 0.0f;

    const int b_tile_mask = b_tile - 1;

    if (ComputeDx && use_smem) {
        if constexpr (ComputeDx) {
            // Fence reads of smem.span before repurposing the union as smem.spread
            __syncthreads();
            // CTA-uniform stagger so all 128 threads collaborate on the same (b0, b1)!
            const int stagger_seed = static_cast<int>(blockIdx.x) * 7;
            const int cell_key = will_spread ? ((u_floor_i - min_u) + q) : -1;
            const int flush_comp = warp_id;
            const int flush_cell = lane;
            const int flush_band = flush_comp >> 1;
            const int flush_reim = flush_comp & 1;
            const int flush_gbin = ((min_u - kLeftRad) + flush_cell + nf_in) & (nf_in - 1);
            const int flush_off =
                ((flush_band * nf_in + flush_gbin) << 1) + flush_reim;

            #pragma unroll
            for (int pr = 0; pr < 2; ++pr) {
                #pragma unroll
                for (int sl = 0; sl < 2; ++sl) {
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerCta; ++w) {
                        smem.spread[pr][sl][w][flush_comp][flush_cell] = 0.0f;
                    }
                }
            }
            __syncthreads();

            int cur_pair = 0;
            for (int tile0 = b_start; tile0 < b_end; tile0 += b_tile) {
                const int tile_len = min(b_tile, b_end - tile0);
                int off =
                    (tile_len == b_tile) ? (stagger_seed & b_tile_mask) : (stagger_seed % tile_len);
                int step = 0;

                for (; step + 1 < tile_len; step += 2) {
                    const int b0 = tile0 + off;
                    if (++off == tile_len) off = 0;
                    bwd_process_one_b<W, ComputeDx, ComputeDp, /*UseSmem=*/true>(
                        b0, cell_key, smem.spread[cur_pair][0][warp_id],
                        f_out, fd_out, f_in, fd_in, grid_dx_f,
                        nf_out, nf_in, idx_o, idx_i, q, smask, active_atom, amp,
                        go_lo, go_hi, gi_lo, gi_hi, wo, wi, po0_re, po0_im, po1_re, po1_im,
                        pi0_re, pi0_im, pi1_re, pi1_im, co_mid0, co_mid1, ci_mid0, ci_mid1,
                        acc_amp, acc_co, acc_so, acc_ci, acc_si);

                    const int b1 = tile0 + off;
                    if (++off == tile_len) off = 0;
                    bwd_process_one_b<W, ComputeDx, ComputeDp, /*UseSmem=*/true>(
                        b1, cell_key, smem.spread[cur_pair][1][warp_id],
                        f_out, fd_out, f_in, fd_in, grid_dx_f,
                        nf_out, nf_in, idx_o, idx_i, q, smask, active_atom, amp,
                        go_lo, go_hi, gi_lo, gi_hi, wo, wi, po0_re, po0_im, po1_re, po1_im,
                        pi0_re, pi0_im, pi1_re, pi1_im, co_mid0, co_mid1, ci_mid0, ci_mid1,
                        acc_amp, acc_co, acc_so, acc_ci, acc_si);

                    // Single barrier fences cur_pair writes AND prior (1 - cur_pair) zeroing!
                    __syncthreads();
                    const float v0 = smem.spread[cur_pair][0][0][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][0][1][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][0][2][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][0][3][flush_comp][flush_cell];
                    const float v1 = smem.spread[cur_pair][1][0][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][1][1][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][1][2][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][1][3][flush_comp][flush_cell];
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerCta; ++w) {
                        smem.spread[cur_pair][0][w][flush_comp][flush_cell] = 0.0f;
                        smem.spread[cur_pair][1][w][flush_comp][flush_cell] = 0.0f;
                    }
                    if (v0 != 0.0f) {
                        atomicAdd(&grid_dx_f[(int64_t(b0) * nf_in << 2) + flush_off], v0);
                    }
                    if (v1 != 0.0f) {
                        atomicAdd(&grid_dx_f[(int64_t(b1) * nf_in << 2) + flush_off], v1);
                    }
                    cur_pair ^= 1;
                }

                if (step < tile_len) {
                    const int b = tile0 + off;
                    bwd_process_one_b<W, ComputeDx, ComputeDp, /*UseSmem=*/true>(
                        b, cell_key, smem.spread[cur_pair][0][warp_id],
                        f_out, fd_out, f_in, fd_in, grid_dx_f,
                        nf_out, nf_in, idx_o, idx_i, q, smask, active_atom, amp,
                        go_lo, go_hi, gi_lo, gi_hi, wo, wi, po0_re, po0_im, po1_re, po1_im,
                        pi0_re, pi0_im, pi1_re, pi1_im, co_mid0, co_mid1, ci_mid0, ci_mid1,
                        acc_amp, acc_co, acc_so, acc_ci, acc_si);

                    __syncthreads();
                    const float v0 = smem.spread[cur_pair][0][0][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][0][1][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][0][2][flush_comp][flush_cell] +
                                     smem.spread[cur_pair][0][3][flush_comp][flush_cell];
                    #pragma unroll
                    for (int w = 0; w < kWarpsPerCta; ++w) {
                        smem.spread[cur_pair][0][w][flush_comp][flush_cell] = 0.0f;
                    }
                    if (v0 != 0.0f) {
                        atomicAdd(&grid_dx_f[(int64_t(b) * nf_in << 2) + flush_off], v0);
                    }
                    cur_pair ^= 1;
                }
            }
        }
    } else {
        if (!active_atom) {
            return;
        }
        const int stagger_seed = static_cast<int>(blockIdx.x) * 7 + warp_id * 3 + g;

        for (int tile0 = b_start; tile0 < b_end; tile0 += b_tile) {
            const int tile_len = min(b_tile, b_end - tile0);
            int off =
                (tile_len == b_tile) ? (stagger_seed & b_tile_mask) : (stagger_seed % tile_len);
            for (int step = 0; step < tile_len; ++step) {
                const int b = tile0 + off;
                if (++off == tile_len) off = 0;
                bwd_process_one_b<W, ComputeDx, ComputeDp, /*UseSmem=*/false>(
                    b, -1, nullptr, f_out, fd_out, f_in, fd_in, grid_dx_f,
                    nf_out, nf_in, idx_o, idx_i, q, smask, active_atom, amp,
                    go_lo, go_hi, gi_lo, gi_hi, wo, wi, po0_re, po0_im, po1_re, po1_im,
                    pi0_re, pi0_im, pi1_re, pi1_im, co_mid0, co_mid1, ci_mid0, ci_mid1,
                    acc_amp, acc_co, acc_so, acc_ci, acc_si);
            }
        }
    }

    if constexpr (ComputeDp) {
        const int slot = static_cast<int>(blockIdx.x) * kAtomsPerBlock + (tid >> kLogW);
        if (slot < A && q == 0) {
            const int a = sorted_in_idx ? sorted_in_idx[slot] : slot;
            const bool nz = (amp != 0.0f);
            const float f_amp = acc_amp;
            const float f_co = nz ? (amp * dalpha_dco * acc_co) : 0.0f;
            const float f_so = nz ? (amp * acc_so) : 0.0f;
            const float f_ci = nz ? (amp * dalpha_dci * acc_ci) : 0.0f;
            const float f_si = nz ? (amp * acc_si) : 0.0f;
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

template <int W>
inline int choose_nufft_grid_b(int A, int b_cur, int sm_count) {
    constexpr int kAtomsPerBlock = kBlockThreads / W;
    const int grid_a = (A + kAtomsPerBlock - 1) / kAtomsPerBlock;
    const int target_blocks = std::max(192, 4 * sm_count);
    if (grid_a >= target_blocks || b_cur <= 16) {
        return 1;
    }
    const int max_b_splits = (b_cur + 15) / 16;
    const int desired = std::max(1, (target_blocks + grid_a - 1) / std::max(1, grid_a));
    return std::min(max_b_splits, desired);
}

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
    int b_micro = static_cast<int>(raw_b);
    if (b_micro >= 16) {
        b_micro &= ~15;
    }
    return std::max(1, std::min(B, b_micro));
}

inline int choose_nufft_b_tile(int b_cur, int max_n, const DeviceHwInfo& hw) {
    constexpr int kL2LargeBytes = 64 * 1024 * 1024;
    if (max_n > 8192 && b_cur > 64 && hw.l2_cache_bytes < kL2LargeBytes) {
        return 32;
    }
    return 64;
}

template <int W>
inline void launch_nufft_forward_impl(
    const at::Tensor& x_hat,
    const at::Tensor& p,
    at::Tensor& y_hat,
    int no,
    int ni,
    cudaStream_t stream) {
    constexpr int kAtomsPerBlock = kBlockThreads / W;

    const int B = static_cast<int>(x_hat.size(0));
    const int A = static_cast<int>(p.size(0));
    const int dev_idx = x_hat.device().index();

    c10::cuda::CUDAGuard device_guard(x_hat.device());
    c10::cuda::CUDAStreamGuard stream_guard(wrap_cuda_stream(stream, dev_idx));
    const DeviceHwInfo hw = get_device_hw_info(dev_idx);

    const int nf_in = nufft_grid_size(ni);
    const int nf_out = nufft_grid_size(no);
    const double inv_n_speed_i = split_fourier_inv_speed(ni) / static_cast<double>(ni);
    const double inv_n_speed_o = split_fourier_inv_speed(no) / static_cast<double>(no);

    auto f32_opts = x_hat.options().dtype(torch::kFloat32);
    auto c64_opts = x_hat.options().dtype(torch::kComplexFloat);

    at::Tensor inv_psi_in = get_cached_inv_psi<W>(dev_idx, ni, nf_in, f32_opts, stream);
    at::Tensor inv_psi_out =
        (no == ni) ? inv_psi_in : get_cached_inv_psi<W>(dev_idx, no, nf_out, f32_opts, stream);

    const float* x_ptr = x_hat.data_ptr<float>();
    const float* p_ptr = p.data_ptr<float>();
    float* y_ptr = y_hat.data_ptr<float>();

    // Coarse-bin sort by output center c_o for SMEM spread coalescing
    at::Tensor sorted_out = build_coarse_sorted_atoms(
        p_ptr, A, /*c_col=*/1, nf_out, inv_n_speed_o, x_hat.options(), stream);
    const int* sorted_out_ptr = sorted_out.defined() ? sorted_out.data_ptr<int>() : nullptr;

    const int64_t bytes_per_b = 16LL * (static_cast<int64_t>(nf_in) + nf_out);
    const int b_micro = choose_nufft_b_micro(B, bytes_per_b, hw);
    const int max_n = std::max(no, ni);
    const int grid_a = (A + kAtomsPerBlock - 1) / kAtomsPerBlock;

    for (int b0 = 0; b0 < B; b0 += b_micro) {
        const int b_cur = std::min(b_micro, B - b0);
        const int b_tile = choose_nufft_b_tile(b_cur, max_n, hw);

        at::Tensor f_in = run_type2_fft</*WithDeriv=*/false>(
            x_ptr + int64_t(b0) * ni, inv_psi_in, b_cur, ni, nf_in, c64_opts, stream);

        at::Tensor grid_out = at::empty({b_cur, 2, nf_out}, c64_opts);
        C10_CUDA_CHECK(cudaMemsetAsync(
            grid_out.data_ptr(), 0,
            static_cast<size_t>(b_cur) * 2 * nf_out * sizeof(float2), stream));

        const int grid_b = choose_nufft_grid_b<W>(A, b_cur, hw.sm_count);
        const int b_per_block = (b_cur + grid_b - 1) / grid_b;

        nufft_fwd_interp_spread_kernel<W><<<dim3(grid_a, grid_b), kBlockThreads, 0, stream>>>(
            reinterpret_cast<const float2*>(f_in.data_ptr()),
            p_ptr,
            sorted_out_ptr,
            reinterpret_cast<float*>(grid_out.data_ptr()),
            b_cur,
            A,
            no,
            ni,
            nf_out,
            nf_in,
            inv_n_speed_o,
            inv_n_speed_i,
            b_per_block,
            b_tile);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        f_in.reset();

        run_type1_ifft_unpack(
            grid_out, inv_psi_out, y_ptr + int64_t(b0) * no, b_cur, no, nf_out, stream);
    }
}

template <int W>
inline void launch_nufft_backward_impl(
    const at::Tensor& x_hat,
    const at::Tensor& dy_hat,
    const at::Tensor& p,
    at::Tensor& dx_hat,
    at::Tensor& grad_p,
    int no,
    int ni,
    bool compute_dx,
    bool compute_dp,
    cudaStream_t stream) {
    constexpr int kAtomsPerBlock = kBlockThreads / W;

    const int B = static_cast<int>(x_hat.size(0));
    const int A = static_cast<int>(p.size(0));
    const int dev_idx = x_hat.device().index();

    c10::cuda::CUDAGuard device_guard(x_hat.device());
    c10::cuda::CUDAStreamGuard stream_guard(wrap_cuda_stream(stream, dev_idx));
    const DeviceHwInfo hw = get_device_hw_info(dev_idx);

    const int nf_in = nufft_grid_size(ni);
    const int nf_out = nufft_grid_size(no);
    const double inv_n_speed_i = split_fourier_inv_speed(ni) / static_cast<double>(ni);
    const double inv_n_speed_o = split_fourier_inv_speed(no) / static_cast<double>(no);

    const int Lo = no >> 2;
    const int Li = ni >> 2;
    const float co_mid0 = static_cast<float>(2 * (Lo >> 1) + 1);
    const float co_mid1 = static_cast<float>(2 * (Lo + (Lo >> 1)) + 1);
    const float ci_mid0 = static_cast<float>(2 * (Li >> 1) + 1);
    const float ci_mid1 = static_cast<float>(2 * (Li + (Li >> 1)) + 1);
    const float dalpha_dco = static_cast<float>(kPi * inv_n_speed_o);
    const float dalpha_dci = static_cast<float>(kPi * inv_n_speed_i);

    auto f32_opts = x_hat.options().dtype(torch::kFloat32);
    auto c64_opts = x_hat.options().dtype(torch::kComplexFloat);

    at::Tensor inv_psi_in = get_cached_inv_psi<W>(dev_idx, ni, nf_in, f32_opts, stream);
    at::Tensor inv_psi_out =
        (no == ni) ? inv_psi_in : get_cached_inv_psi<W>(dev_idx, no, nf_out, f32_opts, stream);

    const float* x_ptr = x_hat.data_ptr<float>();
    const float* dy_ptr = dy_hat.data_ptr<float>();
    const float* p_ptr = p.data_ptr<float>();
    float* dx_ptr = compute_dx ? dx_hat.data_ptr<float>() : nullptr;
    float* gp_ptr = compute_dp ? grad_p.data_ptr<float>() : nullptr;

    // Coarse-bin sort by input center c_i for L1 F_in/Fd_in reuse + SMEM grid_dx coalescing
    at::Tensor sorted_in = build_coarse_sorted_atoms(
        p_ptr, A, /*c_col=*/3, nf_in, inv_n_speed_i, x_hat.options(), stream);
    const int* sorted_in_ptr = sorted_in.defined() ? sorted_in.data_ptr<int>() : nullptr;

    const int64_t bytes_per_b =
        (compute_dp ? 32LL : 16LL) * nf_out +
        ((compute_dp ? 32LL : 0LL) + (compute_dx ? 16LL : 0LL)) * nf_in;
    const int b_micro = choose_nufft_b_micro(B, bytes_per_b, hw);
    const int max_n = std::max(no, ni);

    const int grid_a = (A + kAtomsPerBlock - 1) / kAtomsPerBlock;
    const int grid_b_max = choose_nufft_grid_b<W>(A, b_micro, hw.sm_count);
    const bool use_atomic_gp = compute_dp && (grid_b_max > 1);

    if (use_atomic_gp) {
        C10_CUDA_CHECK(cudaMemsetAsync(
            gp_ptr, 0, static_cast<size_t>(A) * 5 * sizeof(float), stream));
    }

    for (int b0 = 0; b0 < B; b0 += b_micro) {
        const int b_cur = std::min(b_micro, B - b0);
        const int b_tile = choose_nufft_b_tile(b_cur, max_n, hw);
        const bool accum_direct = (b0 > 0);

        at::Tensor f_both;
        at::Tensor f_out_all;
        at::Tensor f_in_all;
        const float2* fo_ptr = nullptr;
        const float2* fdo_ptr = nullptr;
        const float2* fi_ptr = nullptr;
        const float2* fdi_ptr = nullptr;

        if (compute_dp && nf_out == nf_in) {
            f_both = run_type2_dual_fft(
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
            const int64_t plane = int64_t(b_cur) * 2 * nf_in;
            fo_ptr = reinterpret_cast<const float2*>(f_both.data_ptr());
            fdo_ptr = fo_ptr + plane;
            fi_ptr = fo_ptr + 2 * plane;
            fdi_ptr = fo_ptr + 3 * plane;
        } else {
            f_out_all = compute_dp
                ? run_type2_fft</*WithDeriv=*/true>(
                      dy_ptr + int64_t(b0) * no, inv_psi_out, b_cur, no, nf_out, c64_opts, stream)
                : run_type2_fft</*WithDeriv=*/false>(
                      dy_ptr + int64_t(b0) * no, inv_psi_out, b_cur, no, nf_out, c64_opts, stream);
            fo_ptr = reinterpret_cast<const float2*>(f_out_all.data_ptr());
            if (compute_dp) {
                fdo_ptr = fo_ptr + int64_t(b_cur) * 2 * nf_out;
                f_in_all = run_type2_fft</*WithDeriv=*/true>(
                    x_ptr + int64_t(b0) * ni, inv_psi_in, b_cur, ni, nf_in, c64_opts, stream);
                fi_ptr = reinterpret_cast<const float2*>(f_in_all.data_ptr());
                fdi_ptr = fi_ptr + int64_t(b_cur) * 2 * nf_in;
            }
        }

        at::Tensor grid_dx;
        if (compute_dx) {
            grid_dx = at::empty({b_cur, 2, nf_in}, c64_opts);
            C10_CUDA_CHECK(cudaMemsetAsync(
                grid_dx.data_ptr(), 0,
                static_cast<size_t>(b_cur) * 2 * nf_in * sizeof(float2), stream));
        }

        const int grid_b = choose_nufft_grid_b<W>(A, b_cur, hw.sm_count);
        const int b_per_block = (b_cur + grid_b - 1) / grid_b;
        const dim3 grid(grid_a, grid_b);

        float* dx_grid_f = compute_dx ? reinterpret_cast<float*>(grid_dx.data_ptr()) : nullptr;

        if (compute_dx && compute_dp) {
            nufft_bwd_fused_kernel<W, true, true><<<grid, kBlockThreads, 0, stream>>>(
                fo_ptr, fdo_ptr, fi_ptr, fdi_ptr, p_ptr, sorted_in_ptr, dx_grid_f, gp_ptr,
                b_cur, A, no, ni, nf_out, nf_in, inv_n_speed_o, inv_n_speed_i,
                co_mid0, co_mid1, ci_mid0, ci_mid1, dalpha_dco, dalpha_dci,
                b_per_block, b_tile, accum_direct, use_atomic_gp);
        } else if (compute_dx) {
            nufft_bwd_fused_kernel<W, true, false><<<grid, kBlockThreads, 0, stream>>>(
                fo_ptr, nullptr, nullptr, nullptr, p_ptr, sorted_in_ptr, dx_grid_f, nullptr,
                b_cur, A, no, ni, nf_out, nf_in, inv_n_speed_o, inv_n_speed_i,
                co_mid0, co_mid1, ci_mid0, ci_mid1, dalpha_dco, dalpha_dci,
                b_per_block, b_tile, false, false);
        } else {
            nufft_bwd_fused_kernel<W, false, true><<<grid, kBlockThreads, 0, stream>>>(
                fo_ptr, fdo_ptr, fi_ptr, fdi_ptr, p_ptr, sorted_in_ptr, nullptr, gp_ptr,
                b_cur, A, no, ni, nf_out, nf_in, inv_n_speed_o, inv_n_speed_i,
                co_mid0, co_mid1, ci_mid0, ci_mid1, dalpha_dco, dalpha_dci,
                b_per_block, b_tile, accum_direct, use_atomic_gp);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        f_both.reset();
        f_out_all.reset();
        f_in_all.reset();

        if (compute_dx) {
            run_type1_ifft_unpack(
                grid_dx, inv_psi_in, dx_ptr + int64_t(b0) * ni, b_cur, ni, nf_in, stream);
        }
    }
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

    if (prec == PrecisionMode::FP32_EXACT) {
        nufft_detail::launch_nufft_forward_impl<8>(x_hat, p, y_hat, no, ni, stream);
    } else {
        nufft_detail::launch_nufft_forward_impl<4>(x_hat, p, y_hat, no, ni, stream);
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

    if (prec == PrecisionMode::FP32_EXACT) {
        nufft_detail::launch_nufft_backward_impl<8>(
            x_hat, dy_hat, p, dx_hat, grad_p, no, ni, compute_dx, compute_dp, stream);
    } else {
        nufft_detail::launch_nufft_backward_impl<4>(
            x_hat, dy_hat, p, dx_hat, grad_p, no, ni, compute_dx, compute_dp, stream);
    }
}

}  // namespace torchcst::split_fourier
