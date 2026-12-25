#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "arch_traits.cuh"
#include "hopper_blackwell_mma.cuh"

namespace torchcst {
namespace split_fourier {

namespace spectral_weight_detail {

// -----------------------------------------------------------------------------
// Host utilities (zero host-device sync -> 100% CUDA Graph capturable)
// -----------------------------------------------------------------------------

inline int get_device_sm_count(int dev) {
    static std::atomic<int> cache[64];
    if (dev >= 0 && dev < 64) {
        int cached = cache[dev].load(std::memory_order_relaxed);
        if (cached > 0) {
            return cached;
        }
        int sm_count = 0;
        if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sm_count > 0) {
            cache[dev].store(sm_count, std::memory_order_relaxed);
            return sm_count;
        }
        return 64;
    }
    int sm_count = 64;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    return sm_count > 0 ? sm_count : 64;
}

inline int choose_fwd_split_k(
    int grid_m,
    int grid_n,
    int atoms,
    int64_t numel,
    size_t elem_bytes,
    int sm_count,
    int sm_arch
) {
    const int num_tiles = grid_m * grid_n;
    const int target_ctas = 2 * sm_count;
    const bool small_matrix = (numel <= 128LL * 128LL);
    const int min_atoms_per_slice = small_matrix ? 32 : 64;
    const int hard_cap = small_matrix ? 24 : 16;
    const int64_t l2_budget = sm_l2_workspace_budget_bytes(sm_arch);
    const int64_t slice_bytes = std::max<int64_t>(1, numel * static_cast<int64_t>(elem_bytes));
    const int mem_cap = static_cast<int>(std::max<int64_t>(1, l2_budget / slice_bytes));
    const int atom_cap = std::max(1, (atoms + min_atoms_per_slice - 1) / min_atoms_per_slice);
    const int max_split_k = std::min(atoms, std::min(hard_cap, std::min(mem_cap, atom_cap)));
    if (num_tiles >= target_ctas || max_split_k <= 1) {
        return 1;
    }
    const int needed = (target_ctas + num_tiles - 1) / num_tiles;
    return std::min(max_split_k, std::max(1, needed));
}

inline int choose_bwd_split_t(int grid_a, int num_tiles_o, int num_tiles_i, int sm_count) {
    const int base_ctas = 2 * grid_a;
    const int max_tiles = std::max(num_tiles_o, num_tiles_i);
    // Allow Split-T across the longer axis for rectangular shapes (idle slices early-zero-return).
    const int max_split_t = std::min(8, max_tiles);
    if (base_ctas >= 4 * sm_count || max_split_t <= 1) {
        return 1;
    }
    const int target_ctas = 6 * sm_count;
    const int needed = (target_ctas + base_ctas - 1) / base_ctas;
    int split_t = std::min(max_split_t, std::max(1, needed));
    if (split_t < max_split_t) {
        const int tps = (max_tiles + split_t - 1) / split_t;
        if (tps > 1) {
            const int s_up = (max_tiles + (tps - 1) - 1) / (tps - 1);
            if (s_up <= max_split_t && base_ctas * s_up <= 10 * sm_count) {
                split_t = s_up;
            }
        }
    }
    const int tps = (max_tiles + split_t - 1) / split_t;
    split_t = (max_tiles + tps - 1) / tps;
    return std::max(1, std::min(max_split_t, split_t));
}

// -----------------------------------------------------------------------------
// BF16 bit-packing and vectorized output store helpers
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &v, sizeof(uint32_t));
    return out;
#else
    __nv_bfloat16 h0 = __float2bfloat16_rn(a);
    __nv_bfloat16 h1 = __float2bfloat16_rn(b);
    uint16_t u0, u1;
    memcpy(&u0, &h0, sizeof(uint16_t));
    memcpy(&u1, &h1, sizeof(uint16_t));
    return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
#endif
}

__device__ __forceinline__ uint16_t bf16_raw_u16(__nv_bfloat16 v) {
    uint16_t u;
    memcpy(&u, &v, sizeof(uint16_t));
    return u;
}

template <typename OutT>
__device__ __forceinline__ void store_out_pair(
    OutT* __restrict__ row_ptr, int c0, int ni, float v0, float v1
) {
    if (c0 + 1 < ni) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            *reinterpret_cast<uint32_t*>(row_ptr + c0) = pack_bf16x2(v0, v1);
        } else {
            *reinterpret_cast<float2*>(row_ptr + c0) = make_float2(v0, v1);
        }
    } else if (c0 < ni) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            row_ptr[c0] = __float2bfloat16_rn(v0);
        } else {
            row_ptr[c0] = v0;
        }
    }
}

template <typename OutT>
__device__ __forceinline__ void store_out_quad(
    OutT* __restrict__ row_ptr, int c0, int ni, float v0, float v1, float v2, float v3
) {
    if (c0 + 3 < ni) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
            *reinterpret_cast<uint2*>(row_ptr + c0) =
                make_uint2(pack_bf16x2(v0, v1), pack_bf16x2(v2, v3));
        } else {
            *reinterpret_cast<float4*>(row_ptr + c0) = make_float4(v0, v1, v2, v3);
        }
    } else {
        const float vals[4] = {v0, v1, v2, v3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (c0 + k < ni) {
                if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                    row_ptr[c0 + k] = __float2bfloat16_rn(vals[k]);
                } else {
                    row_ptr[c0 + k] = vals[k];
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Deterministic fixed-order Split-K / Split-T slice reduction kernels
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(256, 4) void reduce_split_k_slices_f4_kernel(
    const float* __restrict__ partials,
    float* __restrict__ out,
    int64_t num_vec4,
    int num_slices
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_vec4) return;
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float4 acc = p4[idx];
    for (int s = 1; s < num_slices; ++s) {
        const float4 v = p4[static_cast<int64_t>(s) * num_vec4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    reinterpret_cast<float4*>(out)[idx] = acc;
}

__global__ __launch_bounds__(256, 4) void reduce_split_k_slices_f4_to_bf16_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out,
    int64_t num_vec4,
    int num_slices
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_vec4) return;
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float4 acc = p4[idx];
    for (int s = 1; s < num_slices; ++s) {
        const float4 v = p4[static_cast<int64_t>(s) * num_vec4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    const uint32_t lo = pack_bf16x2(acc.x, acc.y);
    const uint32_t hi = pack_bf16x2(acc.z, acc.w);
    reinterpret_cast<uint2*>(out)[idx] = make_uint2(lo, hi);
}

__global__ __launch_bounds__(256, 4) void reduce_split_k_slices_to_bf16_kernel(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out,
    int64_t numel,
    int num_slices
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    float acc = partials[idx];
    for (int s = 1; s < num_slices; ++s) {
        acc += partials[static_cast<int64_t>(s) * numel + idx];
    }
    out[idx] = __float2bfloat16_rn(acc);
}

template <typename scalar_t>
__global__ __launch_bounds__(256, 4) void reduce_split_k_slices_kernel(
    const scalar_t* __restrict__ partials,
    scalar_t* __restrict__ out,
    int64_t numel,
    int num_slices
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    scalar_t acc = partials[idx];
    for (int s = 1; s < num_slices; ++s) {
        acc += partials[static_cast<int64_t>(s) * numel + idx];
    }
    out[idx] = acc;
}

template <typename scalar_t>
inline void launch_reduce_split_slices(
    const scalar_t* partials,
    scalar_t* out,
    int64_t numel,
    int num_slices,
    cudaStream_t stream
) {
    if (numel <= 0 || num_slices <= 1) return;
    if constexpr (std::is_same_v<scalar_t, float>) {
        if ((numel & 3) == 0 &&
            (reinterpret_cast<uintptr_t>(partials) & 15u) == 0u &&
            (reinterpret_cast<uintptr_t>(out) & 15u) == 0u) {
            const int64_t num_vec4 = numel >> 2;
            const int threads = (num_vec4 <= 4096) ? 64 : 256;
            const unsigned int blocks = static_cast<unsigned int>((num_vec4 + threads - 1) / threads);
            reduce_split_k_slices_f4_kernel<<<blocks, threads, 0, stream>>>(
                partials, out, num_vec4, num_slices
            );
            return;
        }
    }
    const int threads = (numel <= 4096) ? 64 : 256;
    const unsigned int blocks = static_cast<unsigned int>((numel + threads - 1) / threads);
    reduce_split_k_slices_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        partials, out, numel, num_slices
    );
}

inline void launch_reduce_split_slices_to_bf16(
    const float* partials,
    __nv_bfloat16* out,
    int64_t numel,
    int num_slices,
    cudaStream_t stream
) {
    if (numel <= 0 || num_slices <= 0) return;
    if ((numel & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(partials) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out) & 7u) == 0u) {
        const int64_t num_vec4 = numel >> 2;
        const int threads = (num_vec4 <= 4096) ? 64 : 256;
        const unsigned int blocks = static_cast<unsigned int>((num_vec4 + threads - 1) / threads);
        reduce_split_k_slices_f4_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
            partials, out, num_vec4, num_slices
        );
        return;
    }
    const int threads = (numel <= 4096) ? 64 : 256;
    const unsigned int blocks = static_cast<unsigned int>((numel + threads - 1) / threads);
    reduce_split_k_slices_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        partials, out, numel, num_slices
    );
}

// -----------------------------------------------------------------------------
// Precomputed SoA per-atom spectral metadata (15 planes x 128B-aligned stride)
// Computed ONCE per launch with 64-thread blocks on 1:64-FP64 GPUs so ALL
// FP32/TF32/BF16/WGMMA/TCGen05 forward & backward inner loops execute with
// ZERO FP64 instructions, ZERO s_meta SMEM in forward, and 2 barriers/K-tile!
// -----------------------------------------------------------------------------

enum SpectralMetaPlane : int {
    kTauHiO = 0,
    kTauLoO = 1,
    kCosStepO = 2,
    kSinStepO = 3,
    kAmpGLoO = 4,
    kAmpGHiO = 5,
    kTauHiI = 6,
    kTauLoI = 7,
    kCosStepI = 8,
    kSinStepI = 9,
    kGLoI = 10,
    kGHiI = 11,
    kAmp = 12,
    kGLoO = 13,
    kGHiO = 14,
    kNumSpectralMetaPlanes = 15,
};

struct SpectralMetaSoA {
    const float* __restrict__ data;
    int64_t stride;  // multiple of 32 floats (128B aligned per plane)

    __device__ __forceinline__ float load(int plane, int a) const {
        return data[static_cast<int64_t>(plane) * stride + a];
    }
};

struct SpectralBwdKSmem {
    float tau_hi;
    float tau_lo;
    float cos_step;
    float sin_step;
    float g_lo;
    float g_hi;
};

struct SpectralBwdOutSmem {
    float amp;
    float tau_hi;
    float tau_lo;
    float cos_step;
    float sin_step;
    float cos4_step;
    float sin4_step;
    float g_lo;
    float g_hi;
};

__global__ __launch_bounds__(128, 4) void precompute_spectral_atom_phases_kernel(
    const float* __restrict__ p,
    float* __restrict__ meta,
    int64_t stride,
    int atoms,
    int no,
    int ni,
    double inv_ho,
    double inv_hi
) {
    const int a = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= atoms) return;

    const float* rp = &p[static_cast<int64_t>(a) * 5];
    const float amp = rp[0];
    const float co = rp[1];
    const float so = rp[2];
    const float ci = rp[3];
    const float si = rp[4];

    // Output axis FP64 range reduction ONCE per atom.
    {
        const double x0 = static_cast<double>(co) * inv_ho;
        const double inv_n = 1.0 / static_cast<double>(no);
        const double tau_d = (0.5 * inv_n) * x0;
        const double tau_red = tau_d - rint(tau_d);
        const float tau_hi = static_cast<float>(tau_red);
        const float tau_lo = static_cast<float>(tau_red - static_cast<double>(tau_hi));
        const double step_turns = inv_n * x0;
        const double step_red = (step_turns - rint(step_turns)) * kTwoPi;
        float sin_step, cos_step, g_lo, g_hi;
        sincosf(static_cast<float>(step_red), &sin_step, &cos_step);
        split_fourier_band_gains(so, no, g_lo, g_hi);

        meta[static_cast<int64_t>(kTauHiO) * stride + a] = tau_hi;
        meta[static_cast<int64_t>(kTauLoO) * stride + a] = tau_lo;
        meta[static_cast<int64_t>(kCosStepO) * stride + a] = cos_step;
        meta[static_cast<int64_t>(kSinStepO) * stride + a] = sin_step;
        meta[static_cast<int64_t>(kAmpGLoO) * stride + a] = amp * g_lo;
        meta[static_cast<int64_t>(kAmpGHiO) * stride + a] = amp * g_hi;
        meta[static_cast<int64_t>(kAmp) * stride + a] = amp;
        meta[static_cast<int64_t>(kGLoO) * stride + a] = g_lo;
        meta[static_cast<int64_t>(kGHiO) * stride + a] = g_hi;
    }

    // Input axis FP64 range reduction ONCE per atom.
    {
        const double x0 = static_cast<double>(ci) * inv_hi;
        const double inv_n = 1.0 / static_cast<double>(ni);
        const double tau_d = (0.5 * inv_n) * x0;
        const double tau_red = tau_d - rint(tau_d);
        const float tau_hi = static_cast<float>(tau_red);
        const float tau_lo = static_cast<float>(tau_red - static_cast<double>(tau_hi));
        const double step_turns = inv_n * x0;
        const double step_red = (step_turns - rint(step_turns)) * kTwoPi;
        float sin_step, cos_step, g_lo, g_hi;
        sincosf(static_cast<float>(step_red), &sin_step, &cos_step);
        split_fourier_band_gains(si, ni, g_lo, g_hi);

        meta[static_cast<int64_t>(kTauHiI) * stride + a] = tau_hi;
        meta[static_cast<int64_t>(kTauLoI) * stride + a] = tau_lo;
        meta[static_cast<int64_t>(kCosStepI) * stride + a] = cos_step;
        meta[static_cast<int64_t>(kSinStepI) * stride + a] = sin_step;
        meta[static_cast<int64_t>(kGLoI) * stride + a] = g_lo;
        meta[static_cast<int64_t>(kGHiI) * stride + a] = g_hi;
    }
}

inline at::Tensor precompute_spectral_meta(
    const at::Tensor& p_c,
    int atoms,
    int no,
    int ni,
    double inv_ho,
    double inv_hi,
    int sm_arch,
    cudaStream_t stream,
    SpectralMetaSoA& out_view
) {
    const int64_t stride = (static_cast<int64_t>(atoms) + 31) & ~int64_t{31};
    at::Tensor meta_buf = at::empty({kNumSpectralMetaPlanes, stride}, p_c.options());
    const int threads = sm_precompute_block_size(sm_arch, atoms);
    const unsigned int blocks = static_cast<unsigned int>((atoms + threads - 1) / threads);
    precompute_spectral_atom_phases_kernel<<<blocks, threads, 0, stream>>>(
        p_c.data_ptr<float>(),
        meta_buf.data_ptr<float>(),
        stride,
        atoms,
        no,
        ni,
        inv_ho,
        inv_hi
    );
    out_view.data = meta_buf.data_ptr<float>();
    out_view.stride = stride;
    return meta_buf;
}

// Pure-FP32 exact phase initialization at frequency k_base (ZERO FP64 ops!).
__device__ __forceinline__ void spectral_phase_init_f32(
    float tau_hi,
    float tau_lo,
    int k_base,
    float& cos0,
    float& sin0
) {
    const float m = static_cast<float>(2 * k_base + 1);
    const float q = rintf(m * tau_hi);
    const float rem_hi = fmaf(m, tau_hi, -q);
    float rem = fmaf(m, tau_lo, rem_hi);
    rem -= rintf(rem);
    constexpr float kTwoPiF = 6.28318530717958647692f;
    sincosf(rem * kTwoPiF, &sin0, &cos0);
}

// Warp-uniform pairwise butterfly pack: even lane writes (row rl, pair 2p..2p+1),
// odd lane writes (row rl+1, pair 2p..2p+1) as a single 32-bit bf16x2 store!
__device__ __forceinline__ uint32_t shfl_pack_bf16_pair_row(
    float v0, float v1, int lane_odd
) {
    const float mine_other = lane_odd ? v0 : v1;
    const float peer_val = __shfl_xor_sync(0xffffffffu, mine_other, 1);
    const float lo = lane_odd ? peer_val : v0;
    const float hi = lane_odd ? v1 : peer_val;
    return pack_bf16x2(lo, hi);
}

// Cooperatively loads BA (16 or 32) atoms into stage-specialized backward SMEM once per CTA
// and precomputes the 4-frequency phasor step (cos4_step, sin4_step) for zero-hoist epilogues.
template <int BA>
__device__ __forceinline__ void load_bwd_meta_tile(
    SpectralMetaSoA meta,
    SpectralBwdKSmem s_k[BA],
    SpectralBwdOutSmem s_out[BA],
    int a_base,
    int atoms,
    bool is_stage2,
    int tid
) {
    if (tid < BA) {
        const int ag = a_base + tid;
        if (ag < atoms) {
            SpectralBwdKSmem mk{};
            SpectralBwdOutSmem mo{};
            mo.amp = meta.load(kAmp, ag);
            if (!is_stage2) {
                mk.tau_hi = meta.load(kTauHiI, ag);
                mk.tau_lo = meta.load(kTauLoI, ag);
                mk.cos_step = meta.load(kCosStepI, ag);
                mk.sin_step = meta.load(kSinStepI, ag);
                mk.g_lo = meta.load(kGLoI, ag);
                mk.g_hi = meta.load(kGHiI, ag);

                mo.tau_hi = meta.load(kTauHiO, ag);
                mo.tau_lo = meta.load(kTauLoO, ag);
                mo.cos_step = meta.load(kCosStepO, ag);
                mo.sin_step = meta.load(kSinStepO, ag);
                mo.g_lo = meta.load(kGLoO, ag);
                mo.g_hi = meta.load(kGHiO, ag);
            } else {
                mk.tau_hi = meta.load(kTauHiO, ag);
                mk.tau_lo = meta.load(kTauLoO, ag);
                mk.cos_step = meta.load(kCosStepO, ag);
                mk.sin_step = meta.load(kSinStepO, ag);
                mk.g_lo = meta.load(kGLoO, ag);
                mk.g_hi = meta.load(kGHiO, ag);

                mo.tau_hi = meta.load(kTauHiI, ag);
                mo.tau_lo = meta.load(kTauLoI, ag);
                mo.cos_step = meta.load(kCosStepI, ag);
                mo.sin_step = meta.load(kSinStepI, ag);
                mo.g_lo = meta.load(kGLoI, ag);
                mo.g_hi = meta.load(kGHiI, ag);
            }
            const float dr2 = fmaf(mo.cos_step, mo.cos_step, -mo.sin_step * mo.sin_step);
            const float di2 = 2.0f * mo.cos_step * mo.sin_step;
            mo.cos4_step = fmaf(dr2, dr2, -di2 * di2);
            mo.sin4_step = 2.0f * dr2 * di2;
            s_k[tid] = mk;
            s_out[tid] = mo;
        } else {
            s_k[tid] = SpectralBwdKSmem{};
            s_out[tid] = SpectralBwdOutSmem{};
        }
    }
}

// Pure-FP32 in-register backward reduction across N_TILES MMA frequency bins
// (kf0 + 4*ns for ns = 0..N_TILES-1) with a SINGLE sincosf init at kf0!
template <int N_TILES>
__device__ __forceinline__ void reduce_spectral_atom_tiles_f32(
    const SpectralBwdOutSmem& so,
    int kf0,
    int out_half,
    int out_quarter,
    float omega_unit_out,
    bool is_stage2,
    const float u_e[N_TILES],
    const float u_o[N_TILES],
    float& acc_da,
    float& acc_dc,
    float& acc_ds
) {
    if (kf0 >= out_half) return;
    const float gl = so.g_lo;
    const float gh = so.g_hi;
    const float dgl = gh;
    const float dgh = -gl;
    const float dr4 = so.cos4_step;
    const float di4 = so.sin4_step;
    float cr, ci;
    spectral_phase_init_f32(so.tau_hi, so.tau_lo, kf0, cr, ci);
    #pragma unroll
    for (int ns = 0; ns < N_TILES; ++ns) {
        const int kf = kf0 + ns * 4;
        if (kf < out_half) {
            const float g = (kf < out_quarter) ? gl : gh;
            const float dg = (kf < out_quarter) ? dgl : dgh;
            const float dot_cs = fmaf(cr, u_e[ns], ci * u_o[ns]);
            const float cross_cs = fmaf(cr, u_o[ns], -ci * u_e[ns]);
            const float wk = static_cast<float>(2 * kf + 1) * omega_unit_out;
            if (!is_stage2) acc_da = fmaf(g, dot_cs, acc_da);
            acc_ds = fmaf(dg, dot_cs, acc_ds);
            acc_dc = fmaf(wk * g, cross_cs, acc_dc);
        }
        if (ns + 1 < N_TILES) {
            complex_step(cr, ci, dr4, di4);
        }
    }
}

// FP64 helpers (for float64 reference/oracle path only)
__device__ __forceinline__ void band_gains_f64(double s, int n, double& g_lo, double& g_hi) {
    double sn, cs;
    sincos(s, &sn, &cs);
    const double scale = sqrt(2.0 / static_cast<double>(n));
    g_lo = scale * (cs + sn);
    g_hi = scale * (cs - sn);
}

__device__ __forceinline__ void phase_base_and_step_f64(
    double c, double inv_speed, int n, int k_base,
    double& cos0, double& sin0, double& cos_step, double& sin_step
) {
    const double x0 = c * inv_speed;
    const double inv_n = 1.0 / static_cast<double>(n);
    const double base_turns = (static_cast<double>(2 * k_base + 1) * (0.5 * inv_n)) * x0;
    const double base_red = (base_turns - rint(base_turns)) * kTwoPi;
    const double step_turns = inv_n * x0;
    const double step_red = (step_turns - rint(step_turns)) * kTwoPi;
    sincos(base_red, &sin0, &cos0);
    sincos(step_red, &sin_step, &cos_step);
}

__device__ __forceinline__ void complex_step_f64(double& cr, double& ci, double dr, double di) {
    const double nr = fma(cr, dr, -ci * di);
    const double ni = fma(cr, di, ci * dr);
    cr = nr;
    ci = ni;
}

// =============================================================================
// FORWARD KERNEL 1A: FP32_EXACT Zero-FP64 Register-Blocked Tiled GEMM
// =============================================================================

template <int BM, int BN, int BK, int TM, int TN>
__global__ __launch_bounds__((BM / TM) * (BN / TN), (BM == 64 && BN == 64) ? 4 : 8)
void spectral_weight_fwd_exact_f32_kernel(
    SpectralMetaSoA meta,
    float* __restrict__ w_out,
    int atoms,
    int no,
    int ni,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 && BN == 32) || (BM == 64 && BN == 64), "exact f32 supports 32x32 or 64x64");
    static_assert(BK == 16 && TM == 4 && TN == 4, "fixed BK=16, TM=4, TN=4");
    constexpr int THREADS_N = BN / TN;

    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms) * (slice + 1)) / split_k);
    float* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

    int bm_idx = 0;
    int bn_idx = 0;
    swizzle_cta_2d(
        static_cast<int>(blockIdx.x), grid_m, grid_n, ArchTraits::kL2SwizzleGroupM, bm_idx, bn_idx
    );
    const int row_block = bm_idx * BM;
    const int col_block = bn_idx * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid / THREADS_N;
    const int tx = tid % THREADS_N;
    const int r_off = ty * TM;
    const int c_off = tx * TN;

    const int no_half = no >> 1;
    const int no_quarter = no >> 2;
    const int ni_half = ni >> 1;
    const int ni_quarter = ni >> 2;

    alignas(16) __shared__ float sA[BK][BM + 4];
    alignas(16) __shared__ float sB[BK][BN + 4];

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    }

    for (int a0 = a_start; a0 < a_end; a0 += BK) {
        if constexpr (BM == 64 && BN == 64) {
            if (tid < 128) {
                const int a_loc = tid & 15;
                const int f_grp = tid >> 4;
                const int ag = a0 + a_loc;
                const int k_start = (row_block >> 1) + f_grp * 4;
                if (ag < a_end && k_start < no_half) {
                    const float th = meta.load(kTauHiO, ag);
                    const float tl = meta.load(kTauLoO, ag);
                    const float dr = meta.load(kCosStepO, ag);
                    const float di = meta.load(kSinStepO, ag);
                    const float gl = meta.load(kAmpGLoO, ag);
                    const float gh = meta.load(kAmpGHiO, ag);
                    float cr, ci;
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int k = k_start + dk;
                        const int rl = f_grp * 8 + dk * 2;
                        if (k < no_half) {
                            const float g = (k < no_quarter) ? gl : gh;
                            sA[a_loc][rl] = g * cr;
                            sA[a_loc][rl + 1] = g * ci;
                        } else {
                            sA[a_loc][rl] = 0.0f;
                            sA[a_loc][rl + 1] = 0.0f;
                        }
                        if (dk < 3) complex_step(cr, ci, dr, di);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) sA[a_loc][f_grp * 8 + r] = 0.0f;
                }
            } else {
                const int t2 = tid - 128;
                const int a_loc = t2 & 15;
                const int f_grp = t2 >> 4;
                const int ag = a0 + a_loc;
                const int k_start = (col_block >> 1) + f_grp * 4;
                if (ag < a_end && k_start < ni_half) {
                    const float th = meta.load(kTauHiI, ag);
                    const float tl = meta.load(kTauLoI, ag);
                    const float dr = meta.load(kCosStepI, ag);
                    const float di = meta.load(kSinStepI, ag);
                    const float gl = meta.load(kGLoI, ag);
                    const float gh = meta.load(kGHiI, ag);
                    float cr, ci;
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int k = k_start + dk;
                        const int cl = f_grp * 8 + dk * 2;
                        if (k < ni_half) {
                            const float g = (k < ni_quarter) ? gl : gh;
                            sB[a_loc][cl] = g * cr;
                            sB[a_loc][cl + 1] = g * ci;
                        } else {
                            sB[a_loc][cl] = 0.0f;
                            sB[a_loc][cl + 1] = 0.0f;
                        }
                        if (dk < 3) complex_step(cr, ci, dr, di);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) sB[a_loc][f_grp * 8 + c] = 0.0f;
                }
            }
        } else {
            const int a_loc = tid & 15;
            const int f_grp = tid >> 4;
            const int ag = a0 + a_loc;
            const int ko_start = (row_block >> 1) + f_grp * 4;
            const int ki_start = (col_block >> 1) + f_grp * 4;
            if (ag < a_end && ko_start < no_half) {
                const float th = meta.load(kTauHiO, ag);
                const float tl = meta.load(kTauLoO, ag);
                const float dr = meta.load(kCosStepO, ag);
                const float di = meta.load(kSinStepO, ag);
                const float gl = meta.load(kAmpGLoO, ag);
                const float gh = meta.load(kAmpGHiO, ag);
                float cr, ci;
                spectral_phase_init_f32(th, tl, ko_start, cr, ci);
                #pragma unroll
                for (int dk = 0; dk < 4; ++dk) {
                    const int k = ko_start + dk;
                    const int rl = f_grp * 8 + dk * 2;
                    if (k < no_half) {
                        const float g = (k < no_quarter) ? gl : gh;
                        sA[a_loc][rl] = g * cr;
                        sA[a_loc][rl + 1] = g * ci;
                    } else {
                        sA[a_loc][rl] = 0.0f;
                        sA[a_loc][rl + 1] = 0.0f;
                    }
                    if (dk < 3) complex_step(cr, ci, dr, di);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) sA[a_loc][f_grp * 8 + r] = 0.0f;
            }
            if (ag < a_end && ki_start < ni_half) {
                const float th = meta.load(kTauHiI, ag);
                const float tl = meta.load(kTauLoI, ag);
                const float dr = meta.load(kCosStepI, ag);
                const float di = meta.load(kSinStepI, ag);
                const float gl = meta.load(kGLoI, ag);
                const float gh = meta.load(kGHiI, ag);
                float cr, ci;
                spectral_phase_init_f32(th, tl, ki_start, cr, ci);
                #pragma unroll
                for (int dk = 0; dk < 4; ++dk) {
                    const int k = ki_start + dk;
                    const int cl = f_grp * 8 + dk * 2;
                    if (k < ni_half) {
                        const float g = (k < ni_quarter) ? gl : gh;
                        sB[a_loc][cl] = g * cr;
                        sB[a_loc][cl + 1] = g * ci;
                    } else {
                        sB[a_loc][cl] = 0.0f;
                        sB[a_loc][cl + 1] = 0.0f;
                    }
                    if (dk < 3) complex_step(cr, ci, dr, di);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 8; ++c) sB[a_loc][f_grp * 8 + c] = 0.0f;
            }
        }
        __syncthreads();

        const int k_lim = (a0 + BK <= a_end) ? BK : (a_end - a0);
        for (int k = 0; k < k_lim; ++k) {
            const float4 av = *reinterpret_cast<const float4*>(&sA[k][r_off]);
            const float4 bv = *reinterpret_cast<const float4*>(&sB[k][c_off]);
            const float a_reg[4] = {av.x, av.y, av.z, av.w};
            const float b_reg[4] = {bv.x, bv.y, bv.z, bv.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ro = row_block + r_off + i;
        if (ro < no) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int ci = col_block + c_off + j;
                if (ci < ni) {
                    w_slice[static_cast<int64_t>(ro) * ni + ci] = acc[i][j];
                }
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 1B: FP64 Reference Tiled GEMM (for torch.float64 inputs)
// =============================================================================

template <int BM, int BN, int BK, int TM, int TN>
__global__ void spectral_weight_fwd_exact_f64_kernel(
    const double* __restrict__ p,
    double* __restrict__ w_out,
    int atoms,
    int no,
    int ni,
    double inv_ho,
    double inv_hi,
    int grid_m,
    int grid_n,
    int split_k
) {
    constexpr int THREADS_M = BM / TM;
    constexpr int THREADS_N = BN / TN;
    constexpr int NUM_THREADS = THREADS_M * THREADS_N;
    constexpr int THREADS_PER_ATOM = NUM_THREADS / BK;
    constexpr int FREQS_PER_THREAD_M = (BM / 2) / THREADS_PER_ATOM;
    constexpr int FREQS_PER_THREAD_N = (BN / 2) / THREADS_PER_ATOM;

    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms) * (slice + 1)) / split_k);
    double* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

    int bm_idx = 0;
    int bn_idx = 0;
    swizzle_cta_2d(
        static_cast<int>(blockIdx.x), grid_m, grid_n, ArchTraits::kL2SwizzleGroupM, bm_idx, bn_idx
    );
    const int row_block = bm_idx * BM;
    const int col_block = bn_idx * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int ty = tid / THREADS_N;
    const int tx = tid % THREADS_N;
    const int r_off = ty * TM;
    const int c_off = tx * TN;

    const int a_loc = tid / THREADS_PER_ATOM;
    const int f_grp = tid % THREADS_PER_ATOM;
    const int no_half = no >> 1;
    const int no_quarter = no >> 2;
    const int ni_half = ni >> 1;
    const int ni_quarter = ni >> 2;

    alignas(16) __shared__ double s_p[BK][5];
    alignas(16) __shared__ double sA[BK][BM + 4];
    alignas(16) __shared__ double sB[BK][BN + 4];

    double acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0;
    }

    for (int a0 = a_start; a0 < a_end; a0 += BK) {
        for (int idx = tid; idx < BK * 5; idx += NUM_THREADS) {
            const int al = idx / 5;
            const int col = idx % 5;
            const int ag = a0 + al;
            s_p[al][col] = (ag < a_end) ? p[static_cast<int64_t>(ag) * 5 + col] : 0.0;
        }
        __syncthreads();

        const bool valid_atom = (a0 + a_loc) < a_end;
        {
            const int k_base_m = (row_block >> 1) + f_grp * FREQS_PER_THREAD_M;
            if (valid_atom) {
                double g_lo, g_hi;
                band_gains_f64(s_p[a_loc][2], no, g_lo, g_hi);
                g_lo *= s_p[a_loc][0];
                g_hi *= s_p[a_loc][0];
                double cr, ci, dr, di;
                phase_base_and_step_f64(s_p[a_loc][1], inv_ho, no, k_base_m, cr, ci, dr, di);
                #pragma unroll
                for (int dk = 0; dk < FREQS_PER_THREAD_M; ++dk) {
                    const int k = k_base_m + dk;
                    const int rl = (f_grp * FREQS_PER_THREAD_M + dk) * 2;
                    if (k < no_half) {
                        const double g = (k < no_quarter) ? g_lo : g_hi;
                        sA[a_loc][rl] = g * cr;
                        sA[a_loc][rl + 1] = g * ci;
                    } else {
                        sA[a_loc][rl] = 0.0;
                        sA[a_loc][rl + 1] = 0.0;
                    }
                    if (dk + 1 < FREQS_PER_THREAD_M) complex_step_f64(cr, ci, dr, di);
                }
            } else {
                #pragma unroll
                for (int dk = 0; dk < FREQS_PER_THREAD_M; ++dk) {
                    const int rl = (f_grp * FREQS_PER_THREAD_M + dk) * 2;
                    sA[a_loc][rl] = 0.0;
                    sA[a_loc][rl + 1] = 0.0;
                }
            }
        }
        {
            const int k_base_n = (col_block >> 1) + f_grp * FREQS_PER_THREAD_N;
            if (valid_atom) {
                double g_lo, g_hi;
                band_gains_f64(s_p[a_loc][4], ni, g_lo, g_hi);
                double cr, ci, dr, di;
                phase_base_and_step_f64(s_p[a_loc][3], inv_hi, ni, k_base_n, cr, ci, dr, di);
                #pragma unroll
                for (int dk = 0; dk < FREQS_PER_THREAD_N; ++dk) {
                    const int k = k_base_n + dk;
                    const int cl = (f_grp * FREQS_PER_THREAD_N + dk) * 2;
                    if (k < ni_half) {
                        const double g = (k < ni_quarter) ? g_lo : g_hi;
                        sB[a_loc][cl] = g * cr;
                        sB[a_loc][cl + 1] = g * ci;
                    } else {
                        sB[a_loc][cl] = 0.0;
                        sB[a_loc][cl + 1] = 0.0;
                    }
                    if (dk + 1 < FREQS_PER_THREAD_N) complex_step_f64(cr, ci, dr, di);
                }
            } else {
                #pragma unroll
                for (int dk = 0; dk < FREQS_PER_THREAD_N; ++dk) {
                    const int cl = (f_grp * FREQS_PER_THREAD_N + dk) * 2;
                    sB[a_loc][cl] = 0.0;
                    sB[a_loc][cl + 1] = 0.0;
                }
            }
        }
        __syncthreads();

        const int k_lim = (a0 + BK <= a_end) ? BK : (a_end - a0);
        for (int k = 0; k < k_lim; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                const double av = sA[k][r_off + i];
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = fma(av, sB[k][c_off + j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ro = row_block + r_off + i;
        if (ro < no) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int ci = col_block + c_off + j;
                if (ci < ni) w_slice[static_cast<int64_t>(ro) * ni + ci] = acc[i][j];
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 2: TF32 Tensor Core (Hopper WGMMA m64n64k8 + sm_80+ m16n8k8)
// Supports ALL 4 tile shapes: 32x32, 32x64, 64x32, 64x64 (<= 64 regs on mma.sync!)
// =============================================================================

template <int BM, int BN>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? ArchTraits::kFwd64MinBlocks : 8)
void spectral_weight_fwd_tf32_kernel(
    SpectralMetaSoA meta,
    float* __restrict__ w_out,
    int atoms,
    int no,
    int ni,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64), "TF32 supports 32/64 x 32/64");
    constexpr int BK = 16;
    constexpr int FREQS_M = BM / 8;  // 4 or 8
    constexpr int FREQS_N = BN / 8;  // 4 or 8

    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms) * (slice + 1)) / split_k);

    int bm_idx = 0;
    int bn_idx = 0;
    swizzle_cta_2d(
        static_cast<int>(blockIdx.x), grid_m, grid_n, ArchTraits::kL2SwizzleGroupM, bm_idx, bn_idx
    );

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    if constexpr (BM == 64 && BN == 64) {
        const int row_block = bm_idx * BM;
        const int col_block = bn_idx * BN;
        const int no_half = no >> 1;
        const int no_quarter = no >> 2;
        const int ni_half = ni >> 1;
        const int ni_quarter = ni >> 2;
        float* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

        alignas(128) __shared__ uint32_t sA_wg[8][4][8][4];
        alignas(128) __shared__ uint32_t sB_wg[8][4][8][4];

        float acc[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

        const int a_loc = tid & 15;
        const int k_blk = a_loc >> 2;
        const int k_in = a_loc & 3;

        for (int a0 = a_start; a0 < a_end; a0 += BK) {
            const int ag = a0 + a_loc;
            const bool valid_atom = ag < a_end;
            if (tid < 64) {
                const int f_grp = tid >> 4;
                const int k_start = (row_block >> 1) + f_grp * 8;
                if (valid_atom && k_start < no_half) {
                    const float th = meta.load(kTauHiO, ag);
                    const float tl = meta.load(kTauLoO, ag);
                    const float dr = meta.load(kCosStepO, ag);
                    const float di = meta.load(kSinStepO, ag);
                    const float gl = meta.load(kAmpGLoO, ag);
                    const float gh = meta.load(kAmpGHiO, ag);
                    float cr, ci;
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 8; ++dk) {
                        const int k = k_start + dk;
                        const int rl = f_grp * 16 + dk * 2;
                        const float g = (k < no_quarter) ? gl : gh;
                        sA_wg[rl >> 3][k_blk][rl & 7][k_in] = (k < no_half) ? tf32_from_float(g * cr) : 0u;
                        sA_wg[(rl + 1) >> 3][k_blk][(rl + 1) & 7][k_in] = (k < no_half) ? tf32_from_float(g * ci) : 0u;
                        if (dk < 7) complex_step(cr, ci, dr, di);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int rl = f_grp * 16 + r;
                        sA_wg[rl >> 3][k_blk][rl & 7][k_in] = 0u;
                    }
                }
            } else {
                const int f_grp = (tid - 64) >> 4;
                const int k_start = (col_block >> 1) + f_grp * 8;
                if (valid_atom && k_start < ni_half) {
                    const float th = meta.load(kTauHiI, ag);
                    const float tl = meta.load(kTauLoI, ag);
                    const float dr = meta.load(kCosStepI, ag);
                    const float di = meta.load(kSinStepI, ag);
                    const float gl = meta.load(kGLoI, ag);
                    const float gh = meta.load(kGHiI, ag);
                    float cr, ci;
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 8; ++dk) {
                        const int k = k_start + dk;
                        const int cl = f_grp * 16 + dk * 2;
                        const float g = (k < ni_quarter) ? gl : gh;
                        sB_wg[cl >> 3][k_blk][cl & 7][k_in] = (k < ni_half) ? tf32_from_float(g * cr) : 0u;
                        sB_wg[(cl + 1) >> 3][k_blk][(cl + 1) & 7][k_in] = (k < ni_half) ? tf32_from_float(g * ci) : 0u;
                        if (dk < 7) complex_step(cr, ci, dr, di);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const int cl = f_grp * 16 + c;
                        sB_wg[cl >> 3][k_blk][cl & 7][k_in] = 0u;
                    }
                }
            }
            __syncthreads();

            const uint64_t desc_a0 = make_gmma_smem_desc(&sA_wg[0][0][0][0], 512u, 128u, 0u);
            const uint64_t desc_b0 = make_gmma_smem_desc(&sB_wg[0][0][0][0], 512u, 128u, 0u);
            const uint64_t desc_a1 = make_gmma_smem_desc(&sA_wg[0][2][0][0], 512u, 128u, 0u);
            const uint64_t desc_b1 = make_gmma_smem_desc(&sB_wg[0][2][0][0], 512u, 128u, 0u);

            wgmma_fence();
            wgmma_m64n64k8_tf32_ss(acc, desc_a0, desc_b0, 1);
            wgmma_m64n64k8_tf32_ss(acc, desc_a1, desc_b1, 1);
            wgmma_commit_group();
            wgmma_wait_group<0>();
            __syncthreads();
        }

        const int r0 = row_block + warp_id * 16 + g_id;
        const int r1 = r0 + 8;
        float* __restrict__ row0_ptr = (r0 < no) ? (w_slice + static_cast<int64_t>(r0) * ni) : nullptr;
        float* __restrict__ row1_ptr = (r1 < no) ? (w_slice + static_cast<int64_t>(r1) * ni) : nullptr;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            const int c0 = col_block + nb * 8 + 2 * t_in_g;
            if (row0_ptr != nullptr) {
                store_out_pair<float>(row0_ptr, c0, ni, acc[4 * nb + 0], acc[4 * nb + 1]);
            }
            if (row1_ptr != nullptr) {
                store_out_pair<float>(row1_ptr, c0, ni, acc[4 * nb + 2], acc[4 * nb + 3]);
            }
        }
        return;
    }
#endif

    constexpr int STRIDE = 20;
    constexpr int WM_TILES = BM / 32;  // 1 or 2
    constexpr int WN_TILES = BN / 16;  // 2 or 4

    alignas(16) __shared__ uint32_t sA[BM][STRIDE];
    alignas(16) __shared__ uint32_t sB[BN][STRIDE];

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            acc[ms][ns][0] = 0.0f; acc[ms][ns][1] = 0.0f;
            acc[ms][ns][2] = 0.0f; acc[ms][ns][3] = 0.0f;
        }
    }

    // Hoist single-axis parameters ONCE per thread (warp-uniform is_b) -> <= 64 regs!
    const bool is_b = (tid >= 64);
    const int a_loc = tid & 15;
    const int f_grp = (tid & 63) >> 4;
    const int n_freqs = is_b ? FREQS_N : FREQS_M;
    const int row_loc_base = f_grp * (n_freqs * 2);
    const int k_start = ((is_b ? (bn_idx * BN) : (bm_idx * BM)) >> 1) + f_grp * n_freqs;
    const int half_lim = (is_b ? ni : no) >> 1;
    const int quarter_lim = (is_b ? ni : no) >> 2;
    uint32_t* s_dst_base = (is_b ? &sB[0][0] : &sA[0][0]) + row_loc_base * STRIDE + a_loc;
    const float* meta_cur =
        meta.data + static_cast<int64_t>(is_b ? 6 : 0) * meta.stride + a_start + a_loc;

    for (int a0 = a_start; a0 < a_end; a0 += BK, meta_cur += BK) {
        const bool active = ((a0 + a_loc) < a_end) && (k_start < half_lim);
        if (active) {
            const float th = meta_cur[0 * meta.stride];
            const float tl = meta_cur[1 * meta.stride];
            const float dr = meta_cur[2 * meta.stride];
            const float di = meta_cur[3 * meta.stride];
            const float gl = meta_cur[4 * meta.stride];
            const float gh = meta_cur[5 * meta.stride];
            float cr, ci;
            spectral_phase_init_f32(th, tl, k_start, cr, ci);
            #pragma unroll
            for (int dk = 0; dk < n_freqs; ++dk) {
                const int k = k_start + dk;
                const float g = (k < quarter_lim) ? gl : gh;
                s_dst_base[(dk * 2 + 0) * STRIDE] = (k < half_lim) ? tf32_from_float(g * cr) : 0u;
                s_dst_base[(dk * 2 + 1) * STRIDE] = (k < half_lim) ? tf32_from_float(g * ci) : 0u;
                if (dk + 1 < n_freqs) complex_step(cr, ci, dr, di);
            }
        } else {
            #pragma unroll
            for (int r = 0; r < n_freqs * 2; ++r) {
                s_dst_base[r * STRIDE] = 0u;
            }
        }
        __syncthreads();

        const int wm = warp_id >> 1;
        const int wn = warp_id & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 8;
            uint32_t b_frag[WN_TILES][2];
            #pragma unroll
            for (int ns = 0; ns < WN_TILES; ++ns) {
                const int c_base = wn * (BN / 2) + ns * 8;
                ldmatrix_x2(b_frag[ns], &sB[c_base + (lane & 7)][k_off + ((lane >> 3) & 1) * 4]);
            }
            #pragma unroll
            for (int ms = 0; ms < WM_TILES; ++ms) {
                uint32_t a_frag[4];
                const int r_base = wm * (BM / 2) + ms * 16;
                ldmatrix_x4(a_frag, &sA[r_base + (lane & 15)][k_off + (lane >> 4) * 4]);
                #pragma unroll
                for (int ns = 0; ns < WN_TILES; ++ns) {
                    mma_m16n8k8_tf32(acc[ms][ns], a_frag, b_frag[ns], acc[ms][ns]);
                }
            }
        }
#else
        #pragma unroll
        for (int ms = 0; ms < WM_TILES; ++ms) {
            const int r0 = wm * (BM / 2) + ms * 16 + g_id;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ns = 0; ns < WN_TILES; ++ns) {
                const int c0 = wn * (BN / 2) + ns * 8 + 2 * t_in_g;
                const int c1 = c0 + 1;
                for (int k = 0; k < BK; ++k) {
                    const float a0v = __uint_as_float(sA[r0][k]);
                    const float a1v = __uint_as_float(sA[r1][k]);
                    const float b0v = __uint_as_float(sB[c0][k]);
                    const float b1v = __uint_as_float(sB[c1][k]);
                    acc[ms][ns][0] = fmaf(a0v, b0v, acc[ms][ns][0]);
                    acc[ms][ns][1] = fmaf(a0v, b1v, acc[ms][ns][1]);
                    acc[ms][ns][2] = fmaf(a1v, b0v, acc[ms][ns][2]);
                    acc[ms][ns][3] = fmaf(a1v, b1v, acc[ms][ns][3]);
                }
            }
        }
#endif
        __syncthreads();
    }

    int ep_bm = 0;
    int ep_bn = 0;
    swizzle_cta_2d(
        static_cast<int>(blockIdx.x), grid_m, grid_n, ArchTraits::kL2SwizzleGroupM, ep_bm, ep_bn
    );
    const int row_block = ep_bm * BM;
    const int col_block = ep_bn * BN;
    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;
    float* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        const int r0 = row_block + wm * (BM / 2) + ms * 16 + g_id;
        const int r1 = r0 + 8;
        float* __restrict__ row0_ptr = (r0 < no) ? (w_slice + static_cast<int64_t>(r0) * ni) : nullptr;
        float* __restrict__ row1_ptr = (r1 < no) ? (w_slice + static_cast<int64_t>(r1) * ni) : nullptr;
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            const int c0 = col_block + wn * (BN / 2) + ns * 8 + 2 * t_in_g;
            if (row0_ptr != nullptr) {
                store_out_pair<float>(row0_ptr, c0, ni, acc[ms][ns][0], acc[ms][ns][1]);
            }
            if (row1_ptr != nullptr) {
                store_out_pair<float>(row1_ptr, c0, ni, acc[ms][ns][2], acc[ms][ns][3]);
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 3: BF16 Tensor Core (Hopper WGMMA m64n64k16 + sm_80+ m16n8k16)
// Supports ALL 4 tile shapes (32x32, 32x64, 64x32, 64x64), direct FP32 or BF16
// output epilogue (OutT), and <= 64 regs on mma.sync (8 blocks/SM occupancy)!
// =============================================================================

template <int BM, int BN, typename OutT>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? ArchTraits::kFwd64MinBlocks : 8)
void spectral_weight_fwd_bf16_kernel(
    SpectralMetaSoA meta,
    OutT* __restrict__ w_out,
    int atoms,
    int no,
    int ni,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64), "BF16 supports 32/64 x 32/64");
    constexpr int BK = 16;
    constexpr int FREQS_M = BM / 8;  // 4 or 8
    constexpr int FREQS_N = BN / 8;  // 4 or 8

    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms) * (slice + 1)) / split_k);

    int bm_idx = 0;
    int bn_idx = 0;
    swizzle_cta_2d(
        static_cast<int>(blockIdx.x), grid_m, grid_n, ArchTraits::kL2SwizzleGroupM, bm_idx, bn_idx
    );

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane_odd = lane & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    if constexpr (BM == 64 && BN == 64) {
        const int row_block = bm_idx * BM;
        const int col_block = bn_idx * BN;
        const int no_half = no >> 1;
        const int no_quarter = no >> 2;
        const int ni_half = ni >> 1;
        const int ni_quarter = ni >> 2;
        OutT* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

        alignas(128) __shared__ uint32_t sA_wg[8][2][8][4];
        alignas(128) __shared__ uint32_t sB_wg[8][2][8][4];

        float acc[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

        const int a_loc = tid & 15;
        const int k_blk = a_loc >> 3;
        const int k_in_u32 = (a_loc >> 1) & 3;

        for (int a0 = a_start; a0 < a_end; a0 += BK) {
            const int ag = a0 + a_loc;
            const bool valid_atom = ag < a_end;
            if (tid < 64) {
                const int f_grp = tid >> 4;
                const int k_start = (row_block >> 1) + f_grp * 8;
                const bool active = valid_atom && (k_start < no_half);
                float cr = 0.0f, ci = 0.0f, dr = 1.0f, di = 0.0f, gl = 0.0f, gh = 0.0f;
                if (active) {
                    const float th = meta.load(kTauHiO, ag);
                    const float tl = meta.load(kTauLoO, ag);
                    dr = meta.load(kCosStepO, ag);
                    di = meta.load(kSinStepO, ag);
                    gl = meta.load(kAmpGLoO, ag);
                    gh = meta.load(kAmpGHiO, ag);
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                }
                #pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    const int k = k_start + dk;
                    const int rl = f_grp * 16 + dk * 2;
                    const float g = (k < no_quarter) ? gl : gh;
                    const bool ok = active && (k < no_half);
                    const float v0 = ok ? (g * cr) : 0.0f;
                    const float v1 = ok ? (g * ci) : 0.0f;
                    const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    const int r_dst = rl + lane_odd;
                    sA_wg[r_dst >> 3][k_blk][r_dst & 7][k_in_u32] = packed;
                    if (dk < 7 && active) complex_step(cr, ci, dr, di);
                }
            } else {
                const int f_grp = (tid - 64) >> 4;
                const int k_start = (col_block >> 1) + f_grp * 8;
                const bool active = valid_atom && (k_start < ni_half);
                float cr = 0.0f, ci = 0.0f, dr = 1.0f, di = 0.0f, gl = 0.0f, gh = 0.0f;
                if (active) {
                    const float th = meta.load(kTauHiI, ag);
                    const float tl = meta.load(kTauLoI, ag);
                    dr = meta.load(kCosStepI, ag);
                    di = meta.load(kSinStepI, ag);
                    gl = meta.load(kGLoI, ag);
                    gh = meta.load(kGHiI, ag);
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                }
                #pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    const int k = k_start + dk;
                    const int cl = f_grp * 16 + dk * 2;
                    const float g = (k < ni_quarter) ? gl : gh;
                    const bool ok = active && (k < ni_half);
                    const float v0 = ok ? (g * cr) : 0.0f;
                    const float v1 = ok ? (g * ci) : 0.0f;
                    const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    const int c_dst = cl + lane_odd;
                    sB_wg[c_dst >> 3][k_blk][c_dst & 7][k_in_u32] = packed;
                    if (dk < 7 && active) complex_step(cr, ci, dr, di);
                }
            }
            __syncthreads();

            const uint64_t desc_a = make_gmma_smem_desc(&sA_wg[0][0][0][0], 256u, 128u, 0u);
            const uint64_t desc_b = make_gmma_smem_desc(&sB_wg[0][0][0][0], 256u, 128u, 0u);
            wgmma_fence();
            wgmma_m64n64k16_bf16_ss<0, 0>(acc, desc_a, desc_b, 1);
            wgmma_commit_group();
            wgmma_wait_group<0>();
            __syncthreads();
        }

        const int r0 = row_block + warp_id * 16 + g_id;
        const int r1 = r0 + 8;
        OutT* __restrict__ row0_ptr = (r0 < no) ? (w_slice + static_cast<int64_t>(r0) * ni) : nullptr;
        OutT* __restrict__ row1_ptr = (r1 < no) ? (w_slice + static_cast<int64_t>(r1) * ni) : nullptr;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            const int c0 = col_block + nb * 8 + 2 * t_in_g;
            if (row0_ptr != nullptr) {
                store_out_pair<OutT>(row0_ptr, c0, ni, acc[4 * nb + 0], acc[4 * nb + 1]);
            }
            if (row1_ptr != nullptr) {
                store_out_pair<OutT>(row1_ptr, c0, ni, acc[4 * nb + 2], acc[4 * nb + 3]);
            }
        }
        return;
    }
#endif

    constexpr int STRIDE_U32 = 12;
    constexpr int WM_TILES = BM / 32;  // 1 or 2
    constexpr int WN_TILES = BN / 16;  // 2 or 4

    alignas(16) __shared__ uint32_t sA[BM][STRIDE_U32];
    alignas(16) __shared__ uint32_t sB[BN][STRIDE_U32];

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            acc[ms][ns][0] = 0.0f; acc[ms][ns][1] = 0.0f;
            acc[ms][ns][2] = 0.0f; acc[ms][ns][3] = 0.0f;
        }
    }

    // Hoist single-axis parameters ONCE per thread (warp-uniform is_b) -> <= 64 regs!
    const bool is_b = (tid >= 64);
    const int a_loc = tid & 15;
    const int f_grp = (tid & 63) >> 4;
    const int n_freqs = is_b ? FREQS_N : FREQS_M;
    const int row_loc_base = f_grp * (n_freqs * 2);
    const int k_start = ((is_b ? (bn_idx * BN) : (bm_idx * BM)) >> 1) + f_grp * n_freqs;
    const int half_lim = (is_b ? ni : no) >> 1;
    const int quarter_lim = (is_b ? ni : no) >> 2;
    uint32_t* s_dst_base =
        (is_b ? &sB[0][0] : &sA[0][0]) + (row_loc_base + lane_odd) * STRIDE_U32 + (a_loc >> 1);
    const float* meta_cur =
        meta.data + static_cast<int64_t>(is_b ? 6 : 0) * meta.stride + a_start + a_loc;

    for (int a0 = a_start; a0 < a_end; a0 += BK, meta_cur += BK) {
        const bool active = ((a0 + a_loc) < a_end) && (k_start < half_lim);
        float cr = 0.0f, ci = 0.0f, dr = 1.0f, di = 0.0f, gl = 0.0f, gh = 0.0f;
        if (active) {
            const float th = meta_cur[0 * meta.stride];
            const float tl = meta_cur[1 * meta.stride];
            dr = meta_cur[2 * meta.stride];
            di = meta_cur[3 * meta.stride];
            gl = meta_cur[4 * meta.stride];
            gh = meta_cur[5 * meta.stride];
            spectral_phase_init_f32(th, tl, k_start, cr, ci);
        }
        #pragma unroll
        for (int dk = 0; dk < n_freqs; ++dk) {
            const int k = k_start + dk;
            const float g = (k < quarter_lim) ? gl : gh;
            const bool ok = active && (k < half_lim);
            const float v0 = ok ? (g * cr) : 0.0f;
            const float v1 = ok ? (g * ci) : 0.0f;
            s_dst_base[(dk * 2) * STRIDE_U32] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
            if (dk + 1 < n_freqs && active) complex_step(cr, ci, dr, di);
        }
        __syncthreads();

        const int wm = warp_id >> 1;
        const int wn = warp_id & 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t b_frag[WN_TILES][2];
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            const int c_base = wn * (BN / 2) + ns * 8;
            ldmatrix_x2(b_frag[ns], &sB[c_base + (lane & 7)][((lane >> 3) & 1) * 4]);
        }
        #pragma unroll
        for (int ms = 0; ms < WM_TILES; ++ms) {
            uint32_t a_frag[4];
            const int r_base = wm * (BM / 2) + ms * 16;
            ldmatrix_x4(a_frag, &sA[r_base + (lane & 15)][(lane >> 4) * 4]);
            #pragma unroll
            for (int ns = 0; ns < WN_TILES; ++ns) {
                mma_m16n8k16_bf16(acc[ms][ns], a_frag, b_frag[ns], acc[ms][ns]);
            }
        }
#else
        #pragma unroll
        for (int ms = 0; ms < WM_TILES; ++ms) {
            const int r0 = wm * (BM / 2) + ms * 16 + g_id;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ns = 0; ns < WN_TILES; ++ns) {
                const int c0 = wn * (BN / 2) + ns * 8 + 2 * t_in_g;
                const int c1 = c0 + 1;
                for (int kp = 0; kp < 8; ++kp) {
                    __nv_bfloat162 va0, va1, vb0, vb1;
                    memcpy(&va0, &sA[r0][kp], 4);
                    memcpy(&va1, &sA[r1][kp], 4);
                    memcpy(&vb0, &sB[c0][kp], 4);
                    memcpy(&vb1, &sB[c1][kp], 4);
                    float2 fa0 = __bfloat1622float2(va0);
                    float2 fa1 = __bfloat1622float2(va1);
                    float2 fb0 = __bfloat1622float2(vb0);
                    float2 fb1 = __bfloat1622float2(vb1);
                    acc[ms][ns][0] = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, acc[ms][ns][0]));
                    acc[ms][ns][1] = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, acc[ms][ns][1]));
                    acc[ms][ns][2] = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, acc[ms][ns][2]));
                    acc[ms][ns][3] = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, acc[ms][ns][3]));
                }
            }
        }
#endif
        __syncthreads();
    }

    int ep_bm = 0;
    int ep_bn = 0;
    swizzle_cta_2d(
        static_cast<int>(blockIdx.x), grid_m, grid_n, ArchTraits::kL2SwizzleGroupM, ep_bm, ep_bn
    );
    const int row_block = ep_bm * BM;
    const int col_block = ep_bn * BN;
    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;
    OutT* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        const int r0 = row_block + wm * (BM / 2) + ms * 16 + g_id;
        const int r1 = r0 + 8;
        OutT* __restrict__ row0_ptr = (r0 < no) ? (w_slice + static_cast<int64_t>(r0) * ni) : nullptr;
        OutT* __restrict__ row1_ptr = (r1 < no) ? (w_slice + static_cast<int64_t>(r1) * ni) : nullptr;
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            const int c0 = col_block + wn * (BN / 2) + ns * 8 + 2 * t_in_g;
            if (row0_ptr != nullptr) {
                store_out_pair<OutT>(row0_ptr, c0, ni, acc[ms][ns][0], acc[ms][ns][1]);
            }
            if (row1_ptr != nullptr) {
                store_out_pair<OutT>(row1_ptr, c0, ni, acc[ms][ns][2], acc[ms][ns][3]);
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 4: Datacenter Blackwell sm_100a TCGen05 / TMEM Fast Path
// ZERO FP64, ZERO s_meta SMEM, BM = 128, BN = 64, BK = 16
// Supports direct FP32 or BF16 output epilogue (OutT) via STG.128 / STG.64!
// =============================================================================

template <bool USE_BF16, typename OutT = float>
__global__ __launch_bounds__(128, 4) void spectral_weight_fwd_tcgen05_kernel(
    SpectralMetaSoA meta,
    OutT* __restrict__ w_out,
    int atoms,
    int no,
    int ni,
    int grid_m,
    int grid_n,
    int split_k
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 16;

    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms) * (slice + 1)) / split_k);
    OutT* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

    int bm_idx = 0;
    int bn_idx = 0;
    swizzle_cta_2d(
        static_cast<int>(blockIdx.x), grid_m, grid_n, ArchTraits::kL2SwizzleGroupM, bm_idx, bn_idx
    );
    const int row_block = bm_idx * BM;
    const int col_block = bn_idx * BN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane_odd = lane & 1;
    const int no_half = no >> 1;
    const int no_quarter = no >> 2;
    const int ni_half = ni >> 1;
    const int ni_quarter = ni >> 2;

#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    alignas(16) __shared__ uint32_t s_tmem_addr;
    alignas(8) __shared__ uint64_t s_mbar;

    constexpr int K_CHUNKS = USE_BF16 ? 2 : 4;
    alignas(128) __shared__ uint32_t sA_tc[16][K_CHUNKS][8][4];
    alignas(128) __shared__ uint32_t sB_tc[8][K_CHUNKS][8][4];

    if (warp_id == 0) {
        tmem_alloc(&s_tmem_addr, 64);
        tmem_relinquish_alloc_permit();
        if (lane == 0) {
            mbarrier_init(&s_mbar, 1u);
        }
    }
    __syncthreads();
    const uint32_t tmem_base = s_tmem_addr;

    constexpr uint32_t kIdesc = USE_BF16
        ? ((1u << 4) | (1u << 7) | (1u << 10) | (8u << 17) | (8u << 24))
        : ((1u << 4) | (2u << 7) | (2u << 10) | (8u << 17) | (8u << 24));

    uint32_t phase = 0u;
    int first_mma = 1;
    const int a_loc = tid & 15;
    const int f_grp = tid >> 4;
    const int k_blk = USE_BF16 ? (a_loc >> 3) : (a_loc >> 2);
    const int k_in = USE_BF16 ? ((a_loc >> 1) & 3) : (a_loc & 3);

    for (int a0 = a_start; a0 < a_end; a0 += BK) {
        const int ag = a0 + a_loc;
        const bool valid_atom = ag < a_end;

        {
            const int k_start = (row_block >> 1) + f_grp * 8;
            const bool active = valid_atom && (k_start < no_half);
            float cr = 0.0f, ci = 0.0f, dr = 1.0f, di = 0.0f, gl = 0.0f, gh = 0.0f;
            if (active) {
                const float th = meta.load(kTauHiO, ag);
                const float tl = meta.load(kTauLoO, ag);
                dr = meta.load(kCosStepO, ag);
                di = meta.load(kSinStepO, ag);
                gl = meta.load(kAmpGLoO, ag);
                gh = meta.load(kAmpGHiO, ag);
                spectral_phase_init_f32(th, tl, k_start, cr, ci);
            }
            #pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const int k = k_start + dk;
                const int rl = f_grp * 16 + dk * 2;
                const float g = (k < no_quarter) ? gl : gh;
                const bool ok = active && (k < no_half);
                const float v0 = ok ? (g * cr) : 0.0f;
                const float v1 = ok ? (g * ci) : 0.0f;
                if constexpr (USE_BF16) {
                    const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    const int r_dst = rl + lane_odd;
                    sA_tc[r_dst >> 3][k_blk][r_dst & 7][k_in] = packed;
                } else {
                    sA_tc[rl >> 3][k_blk][rl & 7][k_in] = tf32_from_float(v0);
                    sA_tc[(rl + 1) >> 3][k_blk][(rl + 1) & 7][k_in] = tf32_from_float(v1);
                }
                if (dk < 7 && active) complex_step(cr, ci, dr, di);
            }
        }
        {
            const int k_start = (col_block >> 1) + f_grp * 4;
            const bool active = valid_atom && (k_start < ni_half);
            float cr = 0.0f, ci = 0.0f, dr = 1.0f, di = 0.0f, gl = 0.0f, gh = 0.0f;
            if (active) {
                const float th = meta.load(kTauHiI, ag);
                const float tl = meta.load(kTauLoI, ag);
                dr = meta.load(kCosStepI, ag);
                di = meta.load(kSinStepI, ag);
                gl = meta.load(kGLoI, ag);
                gh = meta.load(kGHiI, ag);
                spectral_phase_init_f32(th, tl, k_start, cr, ci);
            }
            #pragma unroll
            for (int dk = 0; dk < 4; ++dk) {
                const int k = k_start + dk;
                const int cl = f_grp * 8 + dk * 2;
                const float g = (k < ni_quarter) ? gl : gh;
                const bool ok = active && (k < ni_half);
                const float v0 = ok ? (g * cr) : 0.0f;
                const float v1 = ok ? (g * ci) : 0.0f;
                if constexpr (USE_BF16) {
                    const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    const int c_dst = cl + lane_odd;
                    sB_tc[c_dst >> 3][k_blk][c_dst & 7][k_in] = packed;
                } else {
                    sB_tc[cl >> 3][k_blk][cl & 7][k_in] = tf32_from_float(v0);
                    sB_tc[(cl + 1) >> 3][k_blk][(cl + 1) & 7][k_in] = tf32_from_float(v1);
                }
                if (dk < 3 && active) complex_step(cr, ci, dr, di);
            }
        }
        __syncthreads();
        tcgen05_fence_after();

        if (warp_id == 0 && elect_one_sync()) {
            if constexpr (USE_BF16) {
                const uint64_t desc_a = make_tcgen05_smem_desc(&sA_tc[0][0][0][0], 256u, 128u, 0u);
                const uint64_t desc_b = make_tcgen05_smem_desc(&sB_tc[0][0][0][0], 256u, 128u, 0u);
                tcgen05_mma_ss_bf16(tmem_base, desc_a, desc_b, kIdesc, first_mma ? 0 : 1);
            } else {
                const uint64_t desc_a0 = make_tcgen05_smem_desc(&sA_tc[0][0][0][0], 512u, 128u, 0u);
                const uint64_t desc_b0 = make_tcgen05_smem_desc(&sB_tc[0][0][0][0], 512u, 128u, 0u);
                const uint64_t desc_a1 = make_tcgen05_smem_desc(&sA_tc[0][2][0][0], 512u, 128u, 0u);
                const uint64_t desc_b1 = make_tcgen05_smem_desc(&sB_tc[0][2][0][0], 512u, 128u, 0u);
                tcgen05_mma_ss_tf32(tmem_base, desc_a0, desc_b0, kIdesc, first_mma ? 0 : 1);
                tcgen05_mma_ss_tf32(tmem_base, desc_a1, desc_b1, kIdesc, 1);
            }
            tcgen05_commit(&s_mbar);
        }
        mbarrier_wait_parity(&s_mbar, phase);
        phase ^= 1u;
        first_mma = 0;
        __syncthreads();
    }

    tcgen05_fence_after();
    const int ro = row_block + warp_id * 32 + lane;
    OutT* __restrict__ row_ptr = (ro < no) ? (w_slice + static_cast<int64_t>(ro) * ni) : nullptr;
    #pragma unroll
    for (int col = 0; col < BN; col += 4) {
        float vals[4];
        tmem_ld_32x32b_x4(vals, tmem_base + static_cast<uint32_t>(col));
        tcgen05_wait_ld();
        if (row_ptr != nullptr) {
            store_out_quad<OutT>(row_ptr, col_block + col, ni, vals[0], vals[1], vals[2], vals[3]);
        }
    }
    tcgen05_fence_before();
    __syncthreads();
    if (warp_id == 0) {
        tmem_dealloc(tmem_base, 64);
    }
#else
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;
    constexpr int STRIDE = USE_BF16 ? 12 : 20;
    alignas(16) __shared__ uint32_t sA_fb[64][STRIDE];
    alignas(16) __shared__ uint32_t sB_fb[64][STRIDE];
    const int a_loc = tid & 15;
    const int p_col = a_loc >> 1;

    for (int m_half = 0; m_half < 2; ++m_half) {
        const int r_blk = row_block + m_half * 64;
        if (r_blk >= no) continue;
        float acc[2][4][4];
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                acc[ms][ns][0] = 0.0f; acc[ms][ns][1] = 0.0f;
                acc[ms][ns][2] = 0.0f; acc[ms][ns][3] = 0.0f;
            }
        }
        for (int a0 = a_start; a0 < a_end; a0 += BK) {
            const int ag = a0 + a_loc;
            const bool valid_atom = ag < a_end;
            if (tid < 64) {
                const int f_grp = tid >> 4;
                const int k_start = (r_blk >> 1) + f_grp * 8;
                const bool active = valid_atom && (k_start < no_half);
                float cr = 0.0f, ci = 0.0f, dr = 1.0f, di = 0.0f, gl = 0.0f, gh = 0.0f;
                if (active) {
                    const float th = meta.load(kTauHiO, ag);
                    const float tl = meta.load(kTauLoO, ag);
                    dr = meta.load(kCosStepO, ag);
                    di = meta.load(kSinStepO, ag);
                    gl = meta.load(kAmpGLoO, ag);
                    gh = meta.load(kAmpGHiO, ag);
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                }
                #pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    const int k = k_start + dk;
                    const int rl = f_grp * 16 + dk * 2;
                    const float g = (k < no_quarter) ? gl : gh;
                    const bool ok = active && (k < no_half);
                    const float v0 = ok ? (g * cr) : 0.0f;
                    const float v1 = ok ? (g * ci) : 0.0f;
                    if constexpr (USE_BF16) {
                        sA_fb[rl + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    } else {
                        sA_fb[rl][a_loc] = tf32_from_float(v0);
                        sA_fb[rl + 1][a_loc] = tf32_from_float(v1);
                    }
                    if (dk < 7 && active) complex_step(cr, ci, dr, di);
                }
            } else {
                const int f_grp = (tid - 64) >> 4;
                const int k_start = (col_block >> 1) + f_grp * 8;
                const bool active = valid_atom && (k_start < ni_half);
                float cr = 0.0f, ci = 0.0f, dr = 1.0f, di = 0.0f, gl = 0.0f, gh = 0.0f;
                if (active) {
                    const float th = meta.load(kTauHiI, ag);
                    const float tl = meta.load(kTauLoI, ag);
                    dr = meta.load(kCosStepI, ag);
                    di = meta.load(kSinStepI, ag);
                    gl = meta.load(kGLoI, ag);
                    gh = meta.load(kGHiI, ag);
                    spectral_phase_init_f32(th, tl, k_start, cr, ci);
                }
                #pragma unroll
                for (int dk = 0; dk < 8; ++dk) {
                    const int k = k_start + dk;
                    const int cl = f_grp * 16 + dk * 2;
                    const float g = (k < ni_quarter) ? gl : gh;
                    const bool ok = active && (k < ni_half);
                    const float v0 = ok ? (g * cr) : 0.0f;
                    const float v1 = ok ? (g * ci) : 0.0f;
                    if constexpr (USE_BF16) {
                        sB_fb[cl + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    } else {
                        sB_fb[cl][a_loc] = tf32_from_float(v0);
                        sB_fb[cl + 1][a_loc] = tf32_from_float(v1);
                    }
                    if (dk < 7 && active) complex_step(cr, ci, dr, di);
                }
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (USE_BF16) {
                uint32_t b_frag[4][2];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    ldmatrix_x2(b_frag[ns], &sB_fb[wn * 32 + ns * 8 + (lane & 7)][((lane >> 3) & 1) * 4]);
                }
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    uint32_t a_frag[4];
                    ldmatrix_x4(a_frag, &sA_fb[wm * 32 + ms * 16 + (lane & 15)][(lane >> 4) * 4]);
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        mma_m16n8k16_bf16(acc[ms][ns], a_frag, b_frag[ns], acc[ms][ns]);
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int k_off = ks * 8;
                    uint32_t b_frag[4][2];
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        ldmatrix_x2(b_frag[ns], &sB_fb[wn * 32 + ns * 8 + (lane & 7)][k_off + ((lane >> 3) & 1) * 4]);
                    }
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms) {
                        uint32_t a_frag[4];
                        ldmatrix_x4(a_frag, &sA_fb[wm * 32 + ms * 16 + (lane & 15)][k_off + (lane >> 4) * 4]);
                        #pragma unroll
                        for (int ns = 0; ns < 4; ++ns) {
                            mma_m16n8k8_tf32(acc[ms][ns], a_frag, b_frag[ns], acc[ms][ns]);
                        }
                    }
                }
            }
#else
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r0 = wm * 32 + ms * 16 + g_id;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    const int c0 = wn * 32 + ns * 8 + 2 * t_in_g;
                    const int c1 = c0 + 1;
                    if constexpr (USE_BF16) {
                        for (int kp = 0; kp < 8; ++kp) {
                            __nv_bfloat162 va0, va1, vb0, vb1;
                            memcpy(&va0, &sA_fb[r0][kp], 4);
                            memcpy(&va1, &sA_fb[r1][kp], 4);
                            memcpy(&vb0, &sB_fb[c0][kp], 4);
                            memcpy(&vb1, &sB_fb[c1][kp], 4);
                            float2 fa0 = __bfloat1622float2(va0);
                            float2 fa1 = __bfloat1622float2(va1);
                            float2 fb0 = __bfloat1622float2(vb0);
                            float2 fb1 = __bfloat1622float2(vb1);
                            acc[ms][ns][0] = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, acc[ms][ns][0]));
                            acc[ms][ns][1] = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, acc[ms][ns][1]));
                            acc[ms][ns][2] = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, acc[ms][ns][2]));
                            acc[ms][ns][3] = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, acc[ms][ns][3]));
                        }
                    } else {
                        for (int k = 0; k < BK; ++k) {
                            const float a0v = __uint_as_float(sA_fb[r0][k]);
                            const float a1v = __uint_as_float(sA_fb[r1][k]);
                            const float b0v = __uint_as_float(sB_fb[c0][k]);
                            const float b1v = __uint_as_float(sB_fb[c1][k]);
                            acc[ms][ns][0] = fmaf(a0v, b0v, acc[ms][ns][0]);
                            acc[ms][ns][1] = fmaf(a0v, b1v, acc[ms][ns][1]);
                            acc[ms][ns][2] = fmaf(a1v, b0v, acc[ms][ns][2]);
                            acc[ms][ns][3] = fmaf(a1v, b1v, acc[ms][ns][3]);
                        }
                    }
                }
            }
#endif
            __syncthreads();
        }

        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int r0 = r_blk + wm * 32 + ms * 16 + g_id;
            const int r1 = r0 + 8;
            OutT* __restrict__ row0_ptr = (r0 < no) ? (w_slice + static_cast<int64_t>(r0) * ni) : nullptr;
            OutT* __restrict__ row1_ptr = (r1 < no) ? (w_slice + static_cast<int64_t>(r1) * ni) : nullptr;
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int c0 = col_block + wn * 32 + ns * 8 + 2 * t_in_g;
                if (row0_ptr != nullptr) {
                    store_out_pair<OutT>(row0_ptr, c0, ni, acc[ms][ns][0], acc[ms][ns][1]);
                }
                if (row1_ptr != nullptr) {
                    store_out_pair<OutT>(row1_ptr, c0, ni, acc[ms][ns][2], acc[ms][ns][3]);
                }
            }
        }
    }
#endif
}

// =============================================================================
// BACKWARD KERNEL 1A: FP32_EXACT Zero-FP64 Zero-Atomic Tiled Backward
// BOUT = 64 (128 threads), 0B stack / 0B register spills (direct dw_hat -> sDW
// write before sF build + stage-specialized s_k/s_out SMEM read only in epilogue)!
// =============================================================================

__global__ __launch_bounds__(128, 4) void spectral_weight_bwd_exact_f32_kernel(
    SpectralMetaSoA meta,
    const float* __restrict__ dw_hat,
    float* __restrict__ grad_p_out,
    int atoms,
    int no,
    int ni,
    float omega_unit_o,
    float omega_unit_i,
    int split_t
) {
    constexpr int BA = 16;
    constexpr int BOUT = 64;
    constexpr int BK = 16;

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    const int tid = static_cast<int>(threadIdx.x);
    const int out_dim = is_stage2 ? ni : no;
    const int k_dim = is_stage2 ? no : ni;
    const int num_out_tiles = (out_dim + BOUT - 1) / BOUT;

    if (slice_id >= num_out_tiles) {
        if (tid < BA && (a_base + tid) < atoms) {
            float* row_out =
                &grad_p_out[(static_cast<int64_t>(slice_id) * atoms + (a_base + tid)) * 5];
            if (!is_stage2) {
                row_out[0] = 0.0f;
                row_out[1] = 0.0f;
                row_out[2] = 0.0f;
            } else {
                row_out[3] = 0.0f;
                row_out[4] = 0.0f;
            }
        }
        return;
    }

    const int ty = tid >> 3;
    const int tx = tid & 7;
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw_hat) & 15u) == 0u);

    __shared__ SpectralBwdKSmem s_k[BA];
    __shared__ SpectralBwdOutSmem s_out[BA];
    alignas(16) __shared__ float sF[BA][BK + 1];
    alignas(16) __shared__ float sDW[BOUT][BK + 1];

    load_bwd_meta_tile<BA>(meta, s_k, s_out, a_base, atoms, is_stage2, tid);
    __syncthreads();

    float acc_da = 0.0f;
    float acc_dc = 0.0f;
    float acc_ds = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            // 1. Write dw_hat directly into sDW BEFORE sF build (zero live dw_buf regs across sF!).
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                const int rg0 = out_base + r_base;
                const float4 v0 = (cg < ni && rg0 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw_hat[static_cast<int64_t>(rg0) * ni + cg]
                                        )
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sDW[r_base][q_vec * 4 + 0] = v0.x;
                sDW[r_base][q_vec * 4 + 1] = v0.y;
                sDW[r_base][q_vec * 4 + 2] = v0.z;
                sDW[r_base][q_vec * 4 + 3] = v0.w;

                const int rg1 = rg0 + 32;
                const float4 v1 = (cg < ni && rg1 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw_hat[static_cast<int64_t>(rg1) * ni + cg]
                                        )
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sDW[r_base + 32][q_vec * 4 + 0] = v1.x;
                sDW[r_base + 32][q_vec * 4 + 1] = v1.y;
                sDW[r_base + 32][q_vec * 4 + 2] = v1.z;
                sDW[r_base + 32][q_vec * 4 + 3] = v1.w;
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                const int cg = k0 + c_loc;
                const float* row_ptr = dw_hat + static_cast<int64_t>(out_base + r_init) * ni + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    sDW[r_init + it * 8][c_loc] =
                        (rg < no && cg < ni) ? row_ptr[static_cast<int64_t>(it * 8) * ni] : 0.0f;
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                const float* col_ptr = dw_hat + static_cast<int64_t>(k0 + r_init) * ni + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    sDW[c_loc][r_init + it * 2] =
                        (rg < no && cg < ni) ? col_ptr[static_cast<int64_t>(it * 2) * ni] : 0.0f;
                }
            }

            // 2. 32 threads fill sF[16][16].
            if (tid < 32) {
                const int al = tid >> 1;
                const int fg = tid & 1;
                const int kf_start = (k0 >> 1) + fg * 4;
                const int k_half = k_dim >> 1;
                const int k_quarter = k_dim >> 2;
                if ((a_base + al) < atoms && kf_start < k_half) {
                    const SpectralBwdKSmem& mk = s_k[al];
                    float cr, ci;
                    spectral_phase_init_f32(mk.tau_hi, mk.tau_lo, kf_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int kf = kf_start + dk;
                        const int kl = fg * 8 + dk * 2;
                        if (kf < k_half) {
                            const float g = (kf < k_quarter) ? mk.g_lo : mk.g_hi;
                            sF[al][kl] = g * cr;
                            sF[al][kl + 1] = g * ci;
                        } else {
                            sF[al][kl] = 0.0f;
                            sF[al][kl + 1] = 0.0f;
                        }
                        if (dk < 3) complex_step(cr, ci, mk.cos_step, mk.sin_step);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sF[al][fg * 8 + i] = 0.0f;
                }
            }
            __syncthreads();

            const int r_base = tx * 8;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                const float fv = sF[ty][k];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    u[j] = fmaf(fv, sDW[r_base + j][k], u[j]);
                }
            }
            __syncthreads();
        }

        if ((a_base + ty) < atoms) {
            const int out_half = out_dim >> 1;
            const int kf0 = (out_base >> 1) + tx * 4;
            if (kf0 < out_half) {
                const SpectralBwdOutSmem& so = s_out[ty];
                float cr, ci;
                spectral_phase_init_f32(so.tau_hi, so.tau_lo, kf0, cr, ci);
                const int out_quarter = out_dim >> 2;
                const float omega_unit_out = is_stage2 ? omega_unit_i : omega_unit_o;
                const float g_lo_o = so.g_lo;
                const float g_hi_o = so.g_hi;
                const float dg_lo_o = g_hi_o;
                const float dg_hi_o = -g_lo_o;
                #pragma unroll
                for (int dk = 0; dk < 4; ++dk) {
                    const int kf = kf0 + dk;
                    if (kf < out_half) {
                        const float g = (kf < out_quarter) ? g_lo_o : g_hi_o;
                        const float dg = (kf < out_quarter) ? dg_lo_o : dg_hi_o;
                        const float ue = u[2 * dk];
                        const float uo = u[2 * dk + 1];
                        const float dot_cs = fmaf(cr, ue, ci * uo);
                        const float cross_cs = fmaf(cr, uo, -ci * ue);
                        const float wk = static_cast<float>(2 * kf + 1) * omega_unit_out;
                        if (!is_stage2) acc_da = fmaf(g, dot_cs, acc_da);
                        acc_ds = fmaf(dg, dot_cs, acc_ds);
                        acc_dc = fmaf(wk * g, cross_cs, acc_dc);
                    }
                    if (dk < 3) complex_step(cr, ci, so.cos_step, so.sin_step);
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 4; offset >= 1; offset >>= 1) {
        if (!is_stage2) acc_da += __shfl_xor_sync(0xffffffffu, acc_da, offset);
        acc_dc += __shfl_xor_sync(0xffffffffu, acc_dc, offset);
        acc_ds += __shfl_xor_sync(0xffffffffu, acc_ds, offset);
    }

    const int a_glob = a_base + ty;
    if (tx == 0 && a_glob < atoms) {
        const float amp = s_out[ty].amp;
        float* row_out = &grad_p_out[(static_cast<int64_t>(slice_id) * atoms + a_glob) * 5];
        if (!is_stage2) {
            row_out[0] = acc_da;
            row_out[1] = amp * acc_dc;
            row_out[2] = amp * acc_ds;
        } else {
            row_out[3] = amp * acc_dc;
            row_out[4] = amp * acc_ds;
        }
    }
}

// =============================================================================
// BACKWARD KERNEL 1B: FP64 Reference Tiled Backward (for torch.float64 inputs)
// =============================================================================

__global__ void spectral_weight_bwd_exact_f64_kernel(
    const double* __restrict__ p,
    const double* __restrict__ dw_hat,
    double* __restrict__ grad_p_out,
    int atoms,
    int no,
    int ni,
    double inv_ho,
    double inv_hi,
    int split_t
) {
    constexpr int BA = 16;
    constexpr int BOUT = 32;
    constexpr int BK = 16;

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    double* __restrict__ grad_p_slice =
        grad_p_out + static_cast<int64_t>(slice_id) * static_cast<int64_t>(atoms) * 5;

    const int tid = static_cast<int>(threadIdx.x);
    const int out_dim = is_stage2 ? ni : no;
    const int k_dim = is_stage2 ? no : ni;
    const int num_out_tiles = (out_dim + BOUT - 1) / BOUT;

    if (slice_id >= num_out_tiles) {
        if (tid < BA && (a_base + tid) < atoms) {
            double* row_out = &grad_p_slice[static_cast<int64_t>(a_base + tid) * 5];
            if (!is_stage2) {
                row_out[0] = 0.0;
                row_out[1] = 0.0;
                row_out[2] = 0.0;
            } else {
                row_out[3] = 0.0;
                row_out[4] = 0.0;
            }
        }
        return;
    }

    const int ty = tid >> 3;
    const int tx = tid & 7;

    alignas(16) __shared__ double s_p[BA][5];
    alignas(16) __shared__ double sF[BA][BK + 1];
    alignas(16) __shared__ double sDW[BOUT][BK + 1];

    if (tid < BA * 5) {
        const int al = tid / 5;
        const int col = tid % 5;
        const int ag = a_base + al;
        s_p[al][col] = (ag < atoms) ? p[static_cast<int64_t>(ag) * 5 + col] : 0.0;
    }
    __syncthreads();

    const double inv_h_out = is_stage2 ? inv_hi : inv_ho;
    const double inv_h_k = is_stage2 ? inv_ho : inv_hi;
    const int out_half = out_dim >> 1;
    const int out_quarter = out_dim >> 2;
    const int k_half = k_dim >> 1;
    const int k_quarter = k_dim >> 2;
    const double omega_unit_out = (kPi / static_cast<double>(out_dim)) * inv_h_out;

    const int a_glob = a_base + ty;
    const bool valid_a = a_glob < atoms;
    const double amp = s_p[ty][0];
    const double c_out = is_stage2 ? s_p[ty][3] : s_p[ty][1];
    const double s_out = is_stage2 ? s_p[ty][4] : s_p[ty][2];

    double g_lo_o = 0.0, g_hi_o = 0.0;
    if (valid_a) band_gains_f64(s_out, out_dim, g_lo_o, g_hi_o);
    const double dg_lo_o = g_hi_o;
    const double dg_hi_o = -g_lo_o;

    double acc_da = 0.0, acc_dc = 0.0, acc_ds = 0.0;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            {
                const int al = ty;
                const int kf = (k0 >> 1) + tx;
                if ((a_base + al) < atoms && kf < k_half) {
                    const double ck = is_stage2 ? s_p[al][1] : s_p[al][3];
                    const double sk = is_stage2 ? s_p[al][2] : s_p[al][4];
                    double gl, gh, cr, ci, dr, di;
                    band_gains_f64(sk, k_dim, gl, gh);
                    phase_base_and_step_f64(ck, inv_h_k, k_dim, kf, cr, ci, dr, di);
                    const double g = (kf < k_quarter) ? gl : gh;
                    sF[al][2 * tx] = g * cr;
                    sF[al][2 * tx + 1] = g * ci;
                } else {
                    sF[al][2 * tx] = 0.0;
                    sF[al][2 * tx + 1] = 0.0;
                }
            }

            if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int r_loc = r_init + it * 8;
                    const int rg = out_base + r_loc;
                    const int cg = k0 + c_loc;
                    sDW[r_loc][c_loc] = (rg < no && cg < ni)
                                            ? dw_hat[static_cast<int64_t>(rg) * ni + cg]
                                            : 0.0;
                }
            } else {
                const int c_loc = tid & 31;
                const int r_init = tid >> 5;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int r_loc = r_init + it * 4;
                    const int rg = k0 + r_loc;
                    const int cg = out_base + c_loc;
                    sDW[c_loc][r_loc] = (rg < no && cg < ni)
                                            ? dw_hat[static_cast<int64_t>(rg) * ni + cg]
                                            : 0.0;
                }
            }
            __syncthreads();

            const int r_base = tx * 4;
            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                const double fv = sF[ty][k];
                u0 = fma(fv, sDW[r_base + 0][k], u0);
                u1 = fma(fv, sDW[r_base + 1][k], u1);
                u2 = fma(fv, sDW[r_base + 2][k], u2);
                u3 = fma(fv, sDW[r_base + 3][k], u3);
            }
            __syncthreads();
        }

        if (valid_a) {
            const int kf0 = (out_base >> 1) + tx * 2;
            if (kf0 < out_half) {
                double cr, ci, dr, di;
                phase_base_and_step_f64(c_out, inv_h_out, out_dim, kf0, cr, ci, dr, di);
                {
                    const double g = (kf0 < out_quarter) ? g_lo_o : g_hi_o;
                    const double dg = (kf0 < out_quarter) ? dg_lo_o : dg_hi_o;
                    const double dot_cs = fma(cr, u0, ci * u1);
                    const double cross_cs = fma(cr, u1, -ci * u0);
                    const double wk = static_cast<double>(2 * kf0 + 1) * omega_unit_out;
                    if (!is_stage2) acc_da = fma(g, dot_cs, acc_da);
                    acc_ds = fma(dg, dot_cs, acc_ds);
                    acc_dc = fma(wk * g, cross_cs, acc_dc);
                }
                const int kf1 = kf0 + 1;
                if (kf1 < out_half) {
                    complex_step_f64(cr, ci, dr, di);
                    const double g = (kf1 < out_quarter) ? g_lo_o : g_hi_o;
                    const double dg = (kf1 < out_quarter) ? dg_lo_o : dg_hi_o;
                    const double dot_cs = fma(cr, u2, ci * u3);
                    const double cross_cs = fma(cr, u3, -ci * u2);
                    const double wk = static_cast<double>(2 * kf1 + 1) * omega_unit_out;
                    if (!is_stage2) acc_da = fma(g, dot_cs, acc_da);
                    acc_ds = fma(dg, dot_cs, acc_ds);
                    acc_dc = fma(wk * g, cross_cs, acc_dc);
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 4; offset >= 1; offset >>= 1) {
        if (!is_stage2) acc_da += __shfl_xor_sync(0xffffffffu, acc_da, offset);
        acc_dc += __shfl_xor_sync(0xffffffffu, acc_dc, offset);
        acc_ds += __shfl_xor_sync(0xffffffffu, acc_ds, offset);
    }

    if (tx == 0 && valid_a) {
        double* row_out = &grad_p_slice[static_cast<int64_t>(a_glob) * 5];
        if (!is_stage2) {
            row_out[0] = acc_da;
            row_out[1] = amp * acc_dc;
            row_out[2] = amp * acc_ds;
        } else {
            row_out[3] = amp * acc_dc;
            row_out[4] = amp * acc_ds;
        }
    }
}

// =============================================================================
// BACKWARD KERNEL 2: TF32 Tensor Core Zero-FP64 Zero-Atomic Backward
// BA = 16 (1x4 warps) or BA = 32 (2x2 warps), BOUT = 64, 8 blocks/SM, 0B spills!
// =============================================================================

template <int BA>
__global__ __launch_bounds__(128, 8) void spectral_weight_bwd_tf32_kernel(
    SpectralMetaSoA meta,
    const float* __restrict__ dw_hat,
    float* __restrict__ grad_p_out,
    int atoms,
    int no,
    int ni,
    float omega_unit_o,
    float omega_unit_i,
    int split_t
) {
    static_assert(BA == 16 || BA == 32, "TF32 backward supports BA=16 or BA=32");
    constexpr int BOUT = 64;
    constexpr int BK = 16;
    constexpr int STRIDE = 20;
    constexpr int WARPS_M = BA / 16;                   // 1 or 2
    constexpr int WARPS_N = 4 / WARPS_M;               // 4 or 2
    constexpr int N_TILES_PER_WARP = (BOUT / WARPS_N) / 8;  // 2 or 4

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    float* __restrict__ grad_p_slice =
        grad_p_out + static_cast<int64_t>(slice_id) * static_cast<int64_t>(atoms) * 5;

    const int tid = static_cast<int>(threadIdx.x);
    const int out_dim = is_stage2 ? ni : no;
    const int k_dim = is_stage2 ? no : ni;
    const int num_out_tiles = (out_dim + BOUT - 1) / BOUT;

    if (slice_id >= num_out_tiles) {
        if (tid < BA && (a_base + tid) < atoms) {
            float* row_out = &grad_p_slice[static_cast<int64_t>(a_base + tid) * 5];
            if (!is_stage2) {
                row_out[0] = 0.0f;
                row_out[1] = 0.0f;
                row_out[2] = 0.0f;
            } else {
                row_out[3] = 0.0f;
                row_out[4] = 0.0f;
            }
        }
        return;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int wm = warp_id / WARPS_N;
    const int wn = warp_id % WARPS_N;
    const int a_warp_base = wm * 16;
    const int out_warp_base = wn * (BOUT / WARPS_N);
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw_hat) & 15u) == 0u);

    __shared__ SpectralBwdKSmem s_k[BA];
    __shared__ SpectralBwdOutSmem s_out[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[WARPS_N][BA][3];

    load_bwd_meta_tile<BA>(meta, s_k, s_out, a_base, atoms, is_stage2, tid);
    __syncthreads();

    const int out_half = out_dim >> 1;
    const int out_quarter = out_dim >> 2;
    const int k_half = k_dim >> 1;
    const int k_quarter = k_dim >> 2;
    const float omega_unit_out = is_stage2 ? omega_unit_i : omega_unit_o;

    const int a0_loc = a_warp_base + g_id;
    const int a1_loc = a_warp_base + g_id + 8;
    const bool valid_a0 = (a_base + a0_loc) < atoms;
    const bool valid_a1 = (a_base + a1_loc) < atoms;

    float da0 = 0.0f, dc0 = 0.0f, ds0 = 0.0f;
    float da1 = 0.0f, dc1 = 0.0f, ds1 = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[N_TILES_PER_WARP][4];
        #pragma unroll
        for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
            acc[ns][0] = 0.0f; acc[ns][1] = 0.0f;
            acc[ns][2] = 0.0f; acc[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            union {
                float4 v[2];
                float f[8];
            } dw_buf;
            if (!is_stage2 && dw_align16) {
                dw_buf.v[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                dw_buf.v[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                if (cg < ni) {
                    const int rg0 = out_base + r_base;
                    const int rg1 = rg0 + 32;
                    if (rg0 < no) {
                        dw_buf.v[0] = *reinterpret_cast<const float4*>(
                            &dw_hat[static_cast<int64_t>(rg0) * ni + cg]
                        );
                    }
                    if (rg1 < no) {
                        dw_buf.v[1] = *reinterpret_cast<const float4*>(
                            &dw_hat[static_cast<int64_t>(rg1) * ni + cg]
                        );
                    }
                }
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                const int cg = k0 + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    dw_buf.f[it] =
                        (rg < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    dw_buf.f[it] =
                        (rg < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            }

            if (tid < BA * 2) {
                const int al = tid >> 1;
                const int fg = tid & 1;
                const int kf_start = (k0 >> 1) + fg * 4;
                if ((a_base + al) < atoms && kf_start < k_half) {
                    const SpectralBwdKSmem& mk = s_k[al];
                    float cr, ci;
                    spectral_phase_init_f32(mk.tau_hi, mk.tau_lo, kf_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int kf = kf_start + dk;
                        const int kl = fg * 8 + dk * 2;
                        const float g = (kf < k_quarter) ? mk.g_lo : mk.g_hi;
                        sF[al][kl] = (kf < k_half) ? tf32_from_float(g * cr) : 0u;
                        sF[al][kl + 1] = (kf < k_half) ? tf32_from_float(g * ci) : 0u;
                        if (dk < 3) complex_step(cr, ci, mk.cos_step, mk.sin_step);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sF[al][fg * 8 + i] = 0u;
                }
            }

            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                sDW[r_base][q_vec * 4 + 0] = tf32_from_float(dw_buf.v[0].x);
                sDW[r_base][q_vec * 4 + 1] = tf32_from_float(dw_buf.v[0].y);
                sDW[r_base][q_vec * 4 + 2] = tf32_from_float(dw_buf.v[0].z);
                sDW[r_base][q_vec * 4 + 3] = tf32_from_float(dw_buf.v[0].w);
                sDW[r_base + 32][q_vec * 4 + 0] = tf32_from_float(dw_buf.v[1].x);
                sDW[r_base + 32][q_vec * 4 + 1] = tf32_from_float(dw_buf.v[1].y);
                sDW[r_base + 32][q_vec * 4 + 2] = tf32_from_float(dw_buf.v[1].z);
                sDW[r_base + 32][q_vec * 4 + 3] = tf32_from_float(dw_buf.v[1].w);
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    sDW[r_init + it * 8][c_loc] = tf32_from_float(dw_buf.f[it]);
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    sDW[c_loc][r_init + it * 2] = tf32_from_float(dw_buf.f[it]);
                }
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks * 8;
                uint32_t a_frag[4];
                ldmatrix_x4(a_frag, &sF[a_warp_base + (lane & 15)][k_off + (lane >> 4) * 4]);
                #pragma unroll
                for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                    uint32_t b_frag[2];
                    ldmatrix_x2(
                        b_frag,
                        &sDW[out_warp_base + ns * 8 + (lane & 7)][k_off + ((lane >> 3) & 1) * 4]
                    );
                    mma_m16n8k8_tf32(acc[ns], a_frag, b_frag, acc[ns]);
                }
            }
#else
            #pragma unroll
            for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                const int c0 = out_warp_base + ns * 8 + 2 * t_in_g;
                const int c1 = c0 + 1;
                for (int k = 0; k < BK; ++k) {
                    const float fa0 = __uint_as_float(sF[a0_loc][k]);
                    const float fa1 = __uint_as_float(sF[a1_loc][k]);
                    const float fb0 = __uint_as_float(sDW[c0][k]);
                    const float fb1 = __uint_as_float(sDW[c1][k]);
                    acc[ns][0] = fmaf(fa0, fb0, acc[ns][0]);
                    acc[ns][1] = fmaf(fa0, fb1, acc[ns][1]);
                    acc[ns][2] = fmaf(fa1, fb0, acc[ns][2]);
                    acc[ns][3] = fmaf(fa1, fb1, acc[ns][3]);
                }
            }
#endif
            __syncthreads();
        }

        const int kf0 = ((out_base + out_warp_base) >> 1) + t_in_g;
        if (valid_a0) {
            float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
            #pragma unroll
            for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                u_e[ns] = acc[ns][0];
                u_o[ns] = acc[ns][1];
            }
            reduce_spectral_atom_tiles_f32<N_TILES_PER_WARP>(
                s_out[a0_loc], kf0, out_half, out_quarter, omega_unit_out, is_stage2,
                u_e, u_o, da0, dc0, ds0
            );
        }
        if (valid_a1) {
            float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
            #pragma unroll
            for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                u_e[ns] = acc[ns][2];
                u_o[ns] = acc[ns][3];
            }
            reduce_spectral_atom_tiles_f32<N_TILES_PER_WARP>(
                s_out[a1_loc], kf0, out_half, out_quarter, omega_unit_out, is_stage2,
                u_e, u_o, da1, dc1, ds1
            );
        }
    }

    #pragma unroll
    for (int offset = 2; offset >= 1; offset >>= 1) {
        if (!is_stage2) {
            da0 += __shfl_xor_sync(0xffffffffu, da0, offset);
            da1 += __shfl_xor_sync(0xffffffffu, da1, offset);
        }
        dc0 += __shfl_xor_sync(0xffffffffu, dc0, offset);
        ds0 += __shfl_xor_sync(0xffffffffu, ds0, offset);
        dc1 += __shfl_xor_sync(0xffffffffu, dc1, offset);
        ds1 += __shfl_xor_sync(0xffffffffu, ds1, offset);
    }

    if (t_in_g == 0) {
        s_red[wn][a0_loc][0] = da0;
        s_red[wn][a0_loc][1] = dc0;
        s_red[wn][a0_loc][2] = ds0;
        s_red[wn][a1_loc][0] = da1;
        s_red[wn][a1_loc][1] = dc1;
        s_red[wn][a1_loc][2] = ds1;
    }
    __syncthreads();

    if (tid < BA && (a_base + tid) < atoms) {
        const float amp = s_out[tid].amp;
        float* row_out = &grad_p_slice[static_cast<int64_t>(a_base + tid) * 5];
        float sum_da = 0.0f, sum_dc = 0.0f, sum_ds = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            if (!is_stage2) sum_da += s_red[w][tid][0];
            sum_dc += s_red[w][tid][1];
            sum_ds += s_red[w][tid][2];
        }
        if (!is_stage2) {
            row_out[0] = sum_da;
            row_out[1] = amp * sum_dc;
            row_out[2] = amp * sum_ds;
        } else {
            row_out[3] = amp * sum_dc;
            row_out[4] = amp * sum_ds;
        }
    }
}

// =============================================================================
// BACKWARD KERNEL 3: BF16 Tensor Core Zero-FP64 Zero-Atomic Backward
// BA = 16 (1x4 warps) or BA = 32 (2x2 warps), native DwT = __nv_bfloat16
// LDG.64->STS.64 zero-cvt loads, 8 blocks/SM occupancy, 0B register spills!
// =============================================================================

template <int BA, typename DwT>
__global__ __launch_bounds__(128, 8) void spectral_weight_bwd_bf16_kernel(
    SpectralMetaSoA meta,
    const DwT* __restrict__ dw_hat,
    float* __restrict__ grad_p_out,
    int atoms,
    int no,
    int ni,
    float omega_unit_o,
    float omega_unit_i,
    int split_t
) {
    static_assert(BA == 16 || BA == 32, "BF16 backward supports BA=16 or BA=32");
    constexpr int BOUT = 64;
    constexpr int BK = 16;
    constexpr int STRIDE = 12;
    constexpr int WARPS_M = BA / 16;                   // 1 or 2
    constexpr int WARPS_N = 4 / WARPS_M;               // 4 or 2
    constexpr int N_TILES_PER_WARP = (BOUT / WARPS_N) / 8;  // 2 or 4

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    float* __restrict__ grad_p_slice =
        grad_p_out + static_cast<int64_t>(slice_id) * static_cast<int64_t>(atoms) * 5;

    const int tid = static_cast<int>(threadIdx.x);
    const int out_dim = is_stage2 ? ni : no;
    const int k_dim = is_stage2 ? no : ni;
    const int num_out_tiles = (out_dim + BOUT - 1) / BOUT;

    if (slice_id >= num_out_tiles) {
        if (tid < BA && (a_base + tid) < atoms) {
            float* row_out = &grad_p_slice[static_cast<int64_t>(a_base + tid) * 5];
            if (!is_stage2) {
                row_out[0] = 0.0f;
                row_out[1] = 0.0f;
                row_out[2] = 0.0f;
            } else {
                row_out[3] = 0.0f;
                row_out[4] = 0.0f;
            }
        }
        return;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int wm = warp_id / WARPS_N;
    const int wn = warp_id % WARPS_N;
    const int a_warp_base = wm * 16;
    const int out_warp_base = wn * (BOUT / WARPS_N);
    const bool dw_aligned = std::is_same_v<DwT, __nv_bfloat16>
                                ? ((reinterpret_cast<uintptr_t>(dw_hat) & 7u) == 0u)
                                : ((reinterpret_cast<uintptr_t>(dw_hat) & 15u) == 0u);

    __shared__ SpectralBwdKSmem s_k[BA];
    __shared__ SpectralBwdOutSmem s_out[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[WARPS_N][BA][3];

    load_bwd_meta_tile<BA>(meta, s_k, s_out, a_base, atoms, is_stage2, tid);
    __syncthreads();

    const int out_half = out_dim >> 1;
    const int out_quarter = out_dim >> 2;
    const int k_half = k_dim >> 1;
    const int k_quarter = k_dim >> 2;
    const float omega_unit_out = is_stage2 ? omega_unit_i : omega_unit_o;

    const int a0_loc = a_warp_base + g_id;
    const int a1_loc = a_warp_base + g_id + 8;
    const bool valid_a0 = (a_base + a0_loc) < atoms;
    const bool valid_a1 = (a_base + a1_loc) < atoms;

    float da0 = 0.0f, dc0 = 0.0f, ds0 = 0.0f;
    float da1 = 0.0f, dc1 = 0.0f, ds1 = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[N_TILES_PER_WARP][4];
        #pragma unroll
        for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
            acc[ns][0] = 0.0f; acc[ns][1] = 0.0f;
            acc[ns][2] = 0.0f; acc[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            union {
                uint2 u2[2];
                uint32_t u32[4];
                float4 v[2];
                float f[8];
            } dw_buf;
            if constexpr (std::is_same_v<DwT, __nv_bfloat16>) {
                if (!is_stage2 && dw_aligned) {
                    dw_buf.u2[0] = make_uint2(0u, 0u);
                    dw_buf.u2[1] = make_uint2(0u, 0u);
                    const int q_vec = tid & 3;
                    const int r_base = tid >> 2;
                    const int cg = k0 + q_vec * 4;
                    if (cg < ni) {
                        const int rg0 = out_base + r_base;
                        const int rg1 = rg0 + 32;
                        if (rg0 < no) {
                            dw_buf.u2[0] = *reinterpret_cast<const uint2*>(
                                &dw_hat[static_cast<int64_t>(rg0) * ni + cg]
                            );
                        }
                        if (rg1 < no) {
                            dw_buf.u2[1] = *reinterpret_cast<const uint2*>(
                                &dw_hat[static_cast<int64_t>(rg1) * ni + cg]
                            );
                        }
                    }
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    const int cg0 = k0 + 2 * p_idx;
                    const int cg1 = cg0 + 1;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int rg = out_base + r_init + it * 16;
                        const uint16_t b0 = (rg < no && cg0 < ni)
                                                ? bf16_raw_u16(dw_hat[static_cast<int64_t>(rg) * ni + cg0])
                                                : 0u;
                        const uint16_t b1 = (rg < no && cg1 < ni)
                                                ? bf16_raw_u16(dw_hat[static_cast<int64_t>(rg) * ni + cg1])
                                                : 0u;
                        dw_buf.u32[it] =
                            static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                    }
                } else {
                    const int c_loc = tid & 63;
                    const int p_init = tid >> 6;
                    const int cg = out_base + c_loc;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int p_idx = p_init + it * 2;
                        const int rg0 = k0 + 2 * p_idx;
                        const int rg1 = rg0 + 1;
                        const uint16_t b0 = (rg0 < no && cg < ni)
                                                ? bf16_raw_u16(dw_hat[static_cast<int64_t>(rg0) * ni + cg])
                                                : 0u;
                        const uint16_t b1 = (rg1 < no && cg < ni)
                                                ? bf16_raw_u16(dw_hat[static_cast<int64_t>(rg1) * ni + cg])
                                                : 0u;
                        dw_buf.u32[it] =
                            static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                    }
                }
            } else {
                if (!is_stage2 && dw_aligned) {
                    dw_buf.v[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    dw_buf.v[1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const int q_vec = tid & 3;
                    const int r_base = tid >> 2;
                    const int cg = k0 + q_vec * 4;
                    if (cg < ni) {
                        const int rg0 = out_base + r_base;
                        const int rg1 = rg0 + 32;
                        if (rg0 < no) {
                            dw_buf.v[0] = *reinterpret_cast<const float4*>(
                                &dw_hat[static_cast<int64_t>(rg0) * ni + cg]
                            );
                        }
                        if (rg1 < no) {
                            dw_buf.v[1] = *reinterpret_cast<const float4*>(
                                &dw_hat[static_cast<int64_t>(rg1) * ni + cg]
                            );
                        }
                    }
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    const int cg0 = k0 + 2 * p_idx;
                    const int cg1 = cg0 + 1;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int rg = out_base + r_init + it * 16;
                        dw_buf.f[2 * it + 0] =
                            (rg < no && cg0 < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg0] : 0.0f;
                        dw_buf.f[2 * it + 1] =
                            (rg < no && cg1 < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg1] : 0.0f;
                    }
                } else {
                    const int c_loc = tid & 63;
                    const int p_init = tid >> 6;
                    const int cg = out_base + c_loc;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int p_idx = p_init + it * 2;
                        const int rg0 = k0 + 2 * p_idx;
                        const int rg1 = rg0 + 1;
                        dw_buf.f[2 * it + 0] =
                            (rg0 < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg0) * ni + cg] : 0.0f;
                        dw_buf.f[2 * it + 1] =
                            (rg1 < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg1) * ni + cg] : 0.0f;
                    }
                }
            }

            if (tid < BA * 2) {
                const int al = tid >> 1;
                const int fg = tid & 1;
                const int kf_start = (k0 >> 1) + fg * 4;
                if ((a_base + al) < atoms && kf_start < k_half) {
                    const SpectralBwdKSmem& mk = s_k[al];
                    float cr, ci;
                    spectral_phase_init_f32(mk.tau_hi, mk.tau_lo, kf_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int kf = kf_start + dk;
                        const int p_idx = fg * 4 + dk;
                        if (kf < k_half) {
                            const float g = (kf < k_quarter) ? mk.g_lo : mk.g_hi;
                            sF[al][p_idx] = pack_bf16x2(g * cr, g * ci);
                        } else {
                            sF[al][p_idx] = 0u;
                        }
                        if (dk < 3) complex_step(cr, ci, mk.cos_step, mk.sin_step);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sF[al][fg * 4 + i] = 0u;
                }
            }

            if constexpr (std::is_same_v<DwT, __nv_bfloat16>) {
                if (!is_stage2 && dw_aligned) {
                    const int q_vec = tid & 3;
                    const int r_base = tid >> 2;
                    *reinterpret_cast<uint2*>(&sDW[r_base][q_vec * 2]) = dw_buf.u2[0];
                    *reinterpret_cast<uint2*>(&sDW[r_base + 32][q_vec * 2]) = dw_buf.u2[1];
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) sDW[r_init + it * 16][p_idx] = dw_buf.u32[it];
                } else {
                    const int c_loc = tid & 63;
                    const int p_init = tid >> 6;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) sDW[c_loc][p_init + it * 2] = dw_buf.u32[it];
                }
            } else {
                if (!is_stage2 && dw_aligned) {
                    const int q_vec = tid & 3;
                    const int r_base = tid >> 2;
                    *reinterpret_cast<uint2*>(&sDW[r_base][q_vec * 2]) = make_uint2(
                        pack_bf16x2(dw_buf.v[0].x, dw_buf.v[0].y),
                        pack_bf16x2(dw_buf.v[0].z, dw_buf.v[0].w)
                    );
                    *reinterpret_cast<uint2*>(&sDW[r_base + 32][q_vec * 2]) = make_uint2(
                        pack_bf16x2(dw_buf.v[1].x, dw_buf.v[1].y),
                        pack_bf16x2(dw_buf.v[1].z, dw_buf.v[1].w)
                    );
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        sDW[r_init + it * 16][p_idx] =
                            pack_bf16x2(dw_buf.f[2 * it + 0], dw_buf.f[2 * it + 1]);
                    }
                } else {
                    const int c_loc = tid & 63;
                    const int p_init = tid >> 6;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        sDW[c_loc][p_init + it * 2] =
                            pack_bf16x2(dw_buf.f[2 * it + 0], dw_buf.f[2 * it + 1]);
                    }
                }
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint32_t a_frag[4];
            ldmatrix_x4(a_frag, &sF[a_warp_base + (lane & 15)][(lane >> 4) * 4]);
            #pragma unroll
            for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                uint32_t b_frag[2];
                ldmatrix_x2(
                    b_frag,
                    &sDW[out_warp_base + ns * 8 + (lane & 7)][((lane >> 3) & 1) * 4]
                );
                mma_m16n8k16_bf16(acc[ns], a_frag, b_frag, acc[ns]);
            }
#else
            #pragma unroll
            for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                const int c0 = out_warp_base + ns * 8 + 2 * t_in_g;
                const int c1 = c0 + 1;
                for (int kp = 0; kp < 8; ++kp) {
                    __nv_bfloat162 va0, va1, vb0, vb1;
                    memcpy(&va0, &sF[a0_loc][kp], 4);
                    memcpy(&va1, &sF[a1_loc][kp], 4);
                    memcpy(&vb0, &sDW[c0][kp], 4);
                    memcpy(&vb1, &sDW[c1][kp], 4);
                    float2 fa0 = __bfloat1622float2(va0);
                    float2 fa1 = __bfloat1622float2(va1);
                    float2 fb0 = __bfloat1622float2(vb0);
                    float2 fb1 = __bfloat1622float2(vb1);
                    acc[ns][0] = fmaf(fa0.x, fb0.x, fmaf(fa0.y, fb0.y, acc[ns][0]));
                    acc[ns][1] = fmaf(fa0.x, fb1.x, fmaf(fa0.y, fb1.y, acc[ns][1]));
                    acc[ns][2] = fmaf(fa1.x, fb0.x, fmaf(fa1.y, fb0.y, acc[ns][2]));
                    acc[ns][3] = fmaf(fa1.x, fb1.x, fmaf(fa1.y, fb1.y, acc[ns][3]));
                }
            }
#endif
            __syncthreads();
        }

        const int kf0 = ((out_base + out_warp_base) >> 1) + t_in_g;
        if (valid_a0) {
            float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
            #pragma unroll
            for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                u_e[ns] = acc[ns][0];
                u_o[ns] = acc[ns][1];
            }
            reduce_spectral_atom_tiles_f32<N_TILES_PER_WARP>(
                s_out[a0_loc], kf0, out_half, out_quarter, omega_unit_out, is_stage2,
                u_e, u_o, da0, dc0, ds0
            );
        }
        if (valid_a1) {
            float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
            #pragma unroll
            for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                u_e[ns] = acc[ns][2];
                u_o[ns] = acc[ns][3];
            }
            reduce_spectral_atom_tiles_f32<N_TILES_PER_WARP>(
                s_out[a1_loc], kf0, out_half, out_quarter, omega_unit_out, is_stage2,
                u_e, u_o, da1, dc1, ds1
            );
        }
    }

    #pragma unroll
    for (int offset = 2; offset >= 1; offset >>= 1) {
        if (!is_stage2) {
            da0 += __shfl_xor_sync(0xffffffffu, da0, offset);
            da1 += __shfl_xor_sync(0xffffffffu, da1, offset);
        }
        dc0 += __shfl_xor_sync(0xffffffffu, dc0, offset);
        ds0 += __shfl_xor_sync(0xffffffffu, ds0, offset);
        dc1 += __shfl_xor_sync(0xffffffffu, dc1, offset);
        ds1 += __shfl_xor_sync(0xffffffffu, ds1, offset);
    }

    if (t_in_g == 0) {
        s_red[wn][a0_loc][0] = da0;
        s_red[wn][a0_loc][1] = dc0;
        s_red[wn][a0_loc][2] = ds0;
        s_red[wn][a1_loc][0] = da1;
        s_red[wn][a1_loc][1] = dc1;
        s_red[wn][a1_loc][2] = ds1;
    }
    __syncthreads();

    if (tid < BA && (a_base + tid) < atoms) {
        const float amp = s_out[tid].amp;
        float* row_out = &grad_p_slice[static_cast<int64_t>(a_base + tid) * 5];
        float sum_da = 0.0f, sum_dc = 0.0f, sum_ds = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS_N; ++w) {
            if (!is_stage2) sum_da += s_red[w][tid][0];
            sum_dc += s_red[w][tid][1];
            sum_ds += s_red[w][tid][2];
        }
        if (!is_stage2) {
            row_out[0] = sum_da;
            row_out[1] = amp * sum_dc;
            row_out[2] = amp * sum_ds;
        } else {
            row_out[3] = amp * sum_dc;
            row_out[4] = amp * sum_ds;
        }
    }
}

}  // namespace spectral_weight_detail

// =============================================================================
// Public Launch Entry Points (100% deterministic, zero atomics, Round-4 Turbo)
// =============================================================================

inline void launch_spectral_weight_forward(
    const at::Tensor& p,
    at::Tensor& w_hat,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream
) {
    TORCH_CHECK(p.is_cuda() && p.dim() == 2 && p.size(1) == 5, "p must be CUDA [A, 5]");
    TORCH_CHECK(
        w_hat.is_cuda() && w_hat.is_contiguous() && w_hat.dim() == 2 &&
            w_hat.size(0) == no && w_hat.size(1) == ni,
        "w_hat must be contiguous CUDA [no, ni]"
    );
    const bool p_is_f64 = (p.scalar_type() == at::kDouble);
    const bool w_is_bf16 = (w_hat.scalar_type() == at::kBFloat16);
    TORCH_CHECK(
        (p_is_f64 && w_hat.scalar_type() == at::kDouble) ||
            (p.scalar_type() == at::kFloat && (w_hat.scalar_type() == at::kFloat || w_is_bf16)),
        "spectral_weight requires (float32, float32|bfloat16) or (float64, float64)"
    );
    TORCH_CHECK(
        no >= 8 && (no % 4 == 0) && ni >= 8 && (ni % 4 == 0),
        "no and ni must be multiples of 4 >= 8"
    );

    const int atoms = static_cast<int>(p.size(0));
    const int64_t numel = static_cast<int64_t>(no) * static_cast<int64_t>(ni);
    if (atoms == 0) {
        const size_t out_bytes =
            static_cast<size_t>(numel) * static_cast<size_t>(w_hat.element_size());
        C10_CUDA_CHECK(cudaMemsetAsync(w_hat.data_ptr(), 0, out_bytes, stream));
        return;
    }

    const at::Tensor p_c = p.is_contiguous() ? p : p.contiguous();
    const double inv_ho = split_fourier_inv_speed(no);
    const double inv_hi = split_fourier_inv_speed(ni);
    const int dev = p.get_device();
    const int sm_count = spectral_weight_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);

    if (p_is_f64) {
        const bool use_small_tile = (no <= 128 && ni <= 128) || (std::min(no, ni) <= 64);
        const int bm = use_small_tile ? 32 : 64;
        const int bn = use_small_tile ? 32 : 64;
        const int grid_m = (no + bm - 1) / bm;
        const int grid_n = (ni + bn - 1) / bn;
        const int split_k = spectral_weight_detail::choose_fwd_split_k(
            grid_m, grid_n, atoms, numel, sizeof(double), sm_count, sm_arch
        );
        at::Tensor partials;
        double* w_dst = w_hat.data_ptr<double>();
        if (split_k > 1) {
            partials = at::empty({split_k, no, ni}, w_hat.options());
            w_dst = partials.data_ptr<double>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (use_small_tile) {
            spectral_weight_detail::spectral_weight_fwd_exact_f64_kernel<32, 32, 16, 4, 4>
                <<<grid, 64, 0, stream>>>(
                    p_c.data_ptr<double>(), w_dst,
                    atoms, no, ni, inv_ho, inv_hi, grid_m, grid_n, split_k
                );
        } else {
            spectral_weight_detail::spectral_weight_fwd_exact_f64_kernel<64, 64, 16, 4, 4>
                <<<grid, 256, 0, stream>>>(
                    p_c.data_ptr<double>(), w_dst,
                    atoms, no, ni, inv_ho, inv_hi, grid_m, grid_n, split_k
                );
        }
        if (split_k > 1) {
            spectral_weight_detail::launch_reduce_split_slices(
                partials.data_ptr<double>(), w_hat.data_ptr<double>(), numel, split_k, stream
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    spectral_weight_detail::SpectralMetaSoA meta{};
    [[maybe_unused]] at::Tensor meta_buf = spectral_weight_detail::precompute_spectral_meta(
        p_c, atoms, no, ni, inv_ho, inv_hi, sm_arch, stream, meta
    );

#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    if (prec != PrecisionMode::FP32_EXACT && no >= 256 && ni >= 256 && sm_arch == 1000) {
        const int grid_m = (no + 127) / 128;
        const int grid_n = (ni + 63) / 64;
        const int split_k = spectral_weight_detail::choose_fwd_split_k(
            grid_m, grid_n, atoms, numel, sizeof(float), sm_count, sm_arch
        );
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (prec == PrecisionMode::BF16 && w_is_bf16 && split_k == 1) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_hat.data_ptr<at::BFloat16>());
            spectral_weight_detail::spectral_weight_fwd_tcgen05_kernel<true, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, no, ni, grid_m, grid_n, 1);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        at::Tensor partials;
        float* w_dst = nullptr;
        if (split_k > 1 || w_is_bf16) {
            partials = at::empty({split_k, no, ni}, p_c.options());
            w_dst = partials.data_ptr<float>();
        } else {
            w_dst = w_hat.data_ptr<float>();
        }
        if (prec == PrecisionMode::BF16) {
            spectral_weight_detail::spectral_weight_fwd_tcgen05_kernel<true, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else {
            spectral_weight_detail::spectral_weight_fwd_tcgen05_kernel<false, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        }
        if (w_is_bf16) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_hat.data_ptr<at::BFloat16>());
            spectral_weight_detail::launch_reduce_split_slices_to_bf16(
                partials.data_ptr<float>(), w_bf16, numel, split_k, stream
            );
        } else if (split_k > 1) {
            spectral_weight_detail::launch_reduce_split_slices(
                partials.data_ptr<float>(), w_hat.data_ptr<float>(), numel, split_k, stream
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }
#endif

    if (prec == PrecisionMode::FP32_EXACT) {
        const bool use_small_tile = (no <= 128 && ni <= 128) || (std::min(no, ni) <= 64);
        const int bm = use_small_tile ? 32 : 64;
        const int bn = use_small_tile ? 32 : 64;
        const int grid_m = (no + bm - 1) / bm;
        const int grid_n = (ni + bn - 1) / bn;
        const int split_k = spectral_weight_detail::choose_fwd_split_k(
            grid_m, grid_n, atoms, numel, sizeof(float), sm_count, sm_arch
        );
        at::Tensor partials;
        float* w_dst = nullptr;
        if (split_k > 1 || w_is_bf16) {
            partials = at::empty({split_k, no, ni}, p_c.options());
            w_dst = partials.data_ptr<float>();
        } else {
            w_dst = w_hat.data_ptr<float>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (use_small_tile) {
            spectral_weight_detail::spectral_weight_fwd_exact_f32_kernel<32, 32, 16, 4, 4>
                <<<grid, 64, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else {
            spectral_weight_detail::spectral_weight_fwd_exact_f32_kernel<64, 64, 16, 4, 4>
                <<<grid, 256, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        }
        if (w_is_bf16) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_hat.data_ptr<at::BFloat16>());
            spectral_weight_detail::launch_reduce_split_slices_to_bf16(
                partials.data_ptr<float>(), w_bf16, numel, split_k, stream
            );
        } else if (split_k > 1) {
            spectral_weight_detail::launch_reduce_split_slices(
                partials.data_ptr<float>(), w_hat.data_ptr<float>(), numel, split_k, stream
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Per-axis rectangular tile selection for TF32 / BF16 (zero wasted rows/cols!).
    const int bm = (no <= 128) ? 32 : 64;
    const int bn = (ni <= 128) ? 32 : 64;
    const int grid_m = (no + bm - 1) / bm;
    const int grid_n = (ni + bn - 1) / bn;
    const int split_k = spectral_weight_detail::choose_fwd_split_k(
        grid_m, grid_n, atoms, numel, sizeof(float), sm_count, sm_arch
    );
    const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));

    if (prec == PrecisionMode::BF16 && w_is_bf16 && split_k == 1) {
        auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_hat.data_ptr<at::BFloat16>());
        if (bm == 32 && bn == 32) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<32, 32, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, no, ni, grid_m, grid_n, 1);
        } else if (bm == 32 && bn == 64) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<32, 64, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, no, ni, grid_m, grid_n, 1);
        } else if (bm == 64 && bn == 32) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<64, 32, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, no, ni, grid_m, grid_n, 1);
        } else {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<64, 64, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, no, ni, grid_m, grid_n, 1);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    at::Tensor partials;
    float* w_dst = nullptr;
    if (split_k > 1 || w_is_bf16) {
        partials = at::empty({split_k, no, ni}, p_c.options());
        w_dst = partials.data_ptr<float>();
    } else {
        w_dst = w_hat.data_ptr<float>();
    }

    if (prec == PrecisionMode::TF32) {
        if (bm == 32 && bn == 32) {
            spectral_weight_detail::spectral_weight_fwd_tf32_kernel<32, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else if (bm == 32 && bn == 64) {
            spectral_weight_detail::spectral_weight_fwd_tf32_kernel<32, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else if (bm == 64 && bn == 32) {
            spectral_weight_detail::spectral_weight_fwd_tf32_kernel<64, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else {
            spectral_weight_detail::spectral_weight_fwd_tf32_kernel<64, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        }
    } else {
        if (bm == 32 && bn == 32) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<32, 32, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else if (bm == 32 && bn == 64) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<32, 64, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else if (bm == 64 && bn == 32) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<64, 32, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<64, 64, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        }
    }
    if (w_is_bf16) {
        auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_hat.data_ptr<at::BFloat16>());
        spectral_weight_detail::launch_reduce_split_slices_to_bf16(
            partials.data_ptr<float>(), w_bf16, numel, split_k, stream
        );
    } else if (split_k > 1) {
        spectral_weight_detail::launch_reduce_split_slices(
            partials.data_ptr<float>(), w_hat.data_ptr<float>(), numel, split_k, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline void launch_spectral_weight_backward(
    const at::Tensor& p,
    const at::Tensor& dw_hat,
    at::Tensor& grad_p,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream
) {
    TORCH_CHECK(p.is_cuda() && p.dim() == 2 && p.size(1) == 5, "p must be CUDA [A, 5]");
    TORCH_CHECK(
        dw_hat.is_cuda() && dw_hat.dim() == 2 && dw_hat.size(0) == no && dw_hat.size(1) == ni,
        "dw_hat must be CUDA [no, ni]"
    );
    TORCH_CHECK(
        grad_p.is_cuda() && grad_p.is_contiguous() && grad_p.dim() == 2 &&
            grad_p.size(0) == p.size(0) && grad_p.size(1) == 5,
        "grad_p must be contiguous CUDA [A, 5]"
    );
    const bool p_is_f64 = (p.scalar_type() == at::kDouble);
    const bool dw_is_bf16 = (dw_hat.scalar_type() == at::kBFloat16);
    TORCH_CHECK(
        (p_is_f64 && dw_hat.scalar_type() == at::kDouble && grad_p.scalar_type() == at::kDouble) ||
            (p.scalar_type() == at::kFloat && grad_p.scalar_type() == at::kFloat &&
             (dw_hat.scalar_type() == at::kFloat || dw_is_bf16)),
        "spectral_weight backward requires (float32, float32|bfloat16, float32) or all float64"
    );
    TORCH_CHECK(
        no >= 8 && (no % 4 == 0) && ni >= 8 && (ni % 4 == 0),
        "no and ni must be multiples of 4 >= 8"
    );

    const int atoms = static_cast<int>(p.size(0));
    if (atoms == 0) {
        return;
    }

    const at::Tensor p_c = p.is_contiguous() ? p : p.contiguous();
    const at::Tensor dw_c = dw_hat.is_contiguous() ? dw_hat : dw_hat.contiguous();
    const double inv_ho = split_fourier_inv_speed(no);
    const double inv_hi = split_fourier_inv_speed(ni);

    const int dev = p.get_device();
    const int sm_count = spectral_weight_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);
    const int64_t grad_numel = static_cast<int64_t>(atoms) * 5;

    if (p_is_f64) {
        constexpr int BA_F64 = 16;
        constexpr int BOUT_F64 = 32;
        const int grid_a = (atoms + BA_F64 - 1) / BA_F64;
        const int num_tiles_o = (no + BOUT_F64 - 1) / BOUT_F64;
        const int num_tiles_i = (ni + BOUT_F64 - 1) / BOUT_F64;
        const int split_t = spectral_weight_detail::choose_bwd_split_t(
            grid_a, num_tiles_o, num_tiles_i, sm_count
        );
        const dim3 grid(static_cast<unsigned int>(grid_a), static_cast<unsigned int>(2 * split_t));
        at::Tensor partials;
        double* gp_dst = grad_p.data_ptr<double>();
        if (split_t > 1) {
            partials = at::empty({split_t, atoms, 5}, grad_p.options());
            gp_dst = partials.data_ptr<double>();
        }
        spectral_weight_detail::spectral_weight_bwd_exact_f64_kernel
            <<<grid, 128, 0, stream>>>(
                p_c.data_ptr<double>(), dw_c.data_ptr<double>(), gp_dst,
                atoms, no, ni, inv_ho, inv_hi, split_t
            );
        if (split_t > 1) {
            spectral_weight_detail::launch_reduce_split_slices(
                partials.data_ptr<double>(), grad_p.data_ptr<double>(), grad_numel, split_t, stream
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    constexpr int BOUT_F32 = 64;
    const int num_tiles_o = (no + BOUT_F32 - 1) / BOUT_F32;
    const int num_tiles_i = (ni + BOUT_F32 - 1) / BOUT_F32;
    const int grid_a32 = (atoms + 31) / 32;
    const int max_ctas32 = 2 * grid_a32 * std::min(8, std::max(num_tiles_o, num_tiles_i));
    const bool use_ba32 =
        (prec != PrecisionMode::FP32_EXACT) && (atoms > 512) && (max_ctas32 >= sm_count);
    const int ba = use_ba32 ? 32 : 16;
    const int grid_a = (atoms + ba - 1) / ba;
    const int split_t = spectral_weight_detail::choose_bwd_split_t(
        grid_a, num_tiles_o, num_tiles_i, sm_count
    );
    const dim3 grid(static_cast<unsigned int>(grid_a), static_cast<unsigned int>(2 * split_t));

    spectral_weight_detail::SpectralMetaSoA meta{};
    [[maybe_unused]] at::Tensor meta_buf = spectral_weight_detail::precompute_spectral_meta(
        p_c, atoms, no, ni, inv_ho, inv_hi, sm_arch, stream, meta
    );
    const float omega_unit_o = static_cast<float>((kPi / static_cast<double>(no)) * inv_ho);
    const float omega_unit_i = static_cast<float>((kPi / static_cast<double>(ni)) * inv_hi);

    at::Tensor partials;
    float* gp_dst = grad_p.data_ptr<float>();
    if (split_t > 1) {
        partials = at::empty({split_t, atoms, 5}, grad_p.options());
        gp_dst = partials.data_ptr<float>();
    }

    if (prec == PrecisionMode::BF16) {
        if (dw_is_bf16) {
            const auto* dw_bf16 =
                reinterpret_cast<const __nv_bfloat16*>(dw_c.data_ptr<at::BFloat16>());
            if (use_ba32) {
                spectral_weight_detail::spectral_weight_bwd_bf16_kernel<32, __nv_bfloat16>
                    <<<grid, 128, 0, stream>>>(
                        meta, dw_bf16, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
                    );
            } else {
                spectral_weight_detail::spectral_weight_bwd_bf16_kernel<16, __nv_bfloat16>
                    <<<grid, 128, 0, stream>>>(
                        meta, dw_bf16, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
                    );
            }
        } else {
            const float* dw_ptr = dw_c.data_ptr<float>();
            if (use_ba32) {
                spectral_weight_detail::spectral_weight_bwd_bf16_kernel<32, float>
                    <<<grid, 128, 0, stream>>>(
                        meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
                    );
            } else {
                spectral_weight_detail::spectral_weight_bwd_bf16_kernel<16, float>
                    <<<grid, 128, 0, stream>>>(
                        meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
                    );
            }
        }
    } else {
        at::Tensor dw_f32 = dw_is_bf16 ? dw_c.to(at::kFloat) : dw_c;
        const float* dw_ptr = dw_f32.data_ptr<float>();
        if (prec == PrecisionMode::FP32_EXACT) {
            spectral_weight_detail::spectral_weight_bwd_exact_f32_kernel
                <<<grid, 128, 0, stream>>>(
                    meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
                );
        } else if (use_ba32) {
            spectral_weight_detail::spectral_weight_bwd_tf32_kernel<32>
                <<<grid, 128, 0, stream>>>(
                    meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
                );
        } else {
            spectral_weight_detail::spectral_weight_bwd_tf32_kernel<16>
                <<<grid, 128, 0, stream>>>(
                    meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
                );
        }
    }
    if (split_t > 1) {
        spectral_weight_detail::launch_reduce_split_slices(
            partials.data_ptr<float>(), grad_p.data_ptr<float>(), grad_numel, split_t, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace split_fourier
}  // namespace torchcst
