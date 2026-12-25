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
    // Allow Split-T across the longer axis for rectangular shapes (idle slices early-zero-return).
    const int max_split_t = std::min(8, std::max(num_tiles_o, num_tiles_i));
    if (base_ctas >= sm_count || max_split_t <= 1) {
        return 1;
    }
    const int target_ctas = 2 * sm_count;
    const int needed = (target_ctas + base_ctas - 1) / base_ctas;
    return std::min(max_split_t, std::max(1, needed));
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

struct SpectralBwdAtomSmem {
    float amp;
    float tau_hi_o;
    float tau_lo_o;
    float cos_step_o;
    float sin_step_o;
    float g_lo_o;
    float g_hi_o;
    float tau_hi_i;
    float tau_lo_i;
    float cos_step_i;
    float sin_step_i;
    float g_lo_i;
    float g_hi_i;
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

// Cooperatively loads 16 atoms from SoA into backward SMEM once per CTA.
__device__ __forceinline__ void load_bwd_meta_tile_16(
    SpectralMetaSoA meta,
    SpectralBwdAtomSmem s_meta[16],
    int a_base,
    int atoms,
    int tid
) {
    if (tid < 16) {
        const int ag = a_base + tid;
        if (ag < atoms) {
            SpectralBwdAtomSmem m{};
            m.amp = meta.load(kAmp, ag);
            m.tau_hi_o = meta.load(kTauHiO, ag);
            m.tau_lo_o = meta.load(kTauLoO, ag);
            m.cos_step_o = meta.load(kCosStepO, ag);
            m.sin_step_o = meta.load(kSinStepO, ag);
            m.g_lo_o = meta.load(kGLoO, ag);
            m.g_hi_o = meta.load(kGHiO, ag);
            m.tau_hi_i = meta.load(kTauHiI, ag);
            m.tau_lo_i = meta.load(kTauLoI, ag);
            m.cos_step_i = meta.load(kCosStepI, ag);
            m.sin_step_i = meta.load(kSinStepI, ag);
            m.g_lo_i = meta.load(kGLoI, ag);
            m.g_hi_i = meta.load(kGHiI, ag);
            s_meta[tid] = m;
        } else {
            s_meta[tid] = SpectralBwdAtomSmem{};
        }
    }
}

// Pure-FP32 in-register backward reduction for MMA accumulator pair (kf0, kf0 + 4)
// using hoisted 4-step phasor (dr4, di4).
__device__ __forceinline__ void reduce_spectral_atom_pair_f32(
    float tau_hi,
    float tau_lo,
    float dr4,
    float di4,
    float gl,
    float gh,
    int kf0,
    int out_half,
    int out_quarter,
    float omega_unit_out,
    bool is_stage2,
    float u0_e,
    float u0_o,
    float u1_e,
    float u1_o,
    float& acc_da,
    float& acc_dc,
    float& acc_ds
) {
    if (kf0 >= out_half) return;
    const float dgl = gh;
    const float dgh = -gl;
    float cr, ci;
    spectral_phase_init_f32(tau_hi, tau_lo, kf0, cr, ci);
    {
        const float g = (kf0 < out_quarter) ? gl : gh;
        const float dg = (kf0 < out_quarter) ? dgl : dgh;
        const float dot_cs = fmaf(cr, u0_e, ci * u0_o);
        const float cross_cs = fmaf(cr, u0_o, -ci * u0_e);
        const float wk = static_cast<float>(2 * kf0 + 1) * omega_unit_out;
        if (!is_stage2) acc_da = fmaf(g, dot_cs, acc_da);
        acc_ds = fmaf(dg, dot_cs, acc_ds);
        acc_dc = fmaf(wk * g, cross_cs, acc_dc);
    }
    const int kf1 = kf0 + 4;
    if (kf1 < out_half) {
        complex_step(cr, ci, dr4, di4);
        const float g = (kf1 < out_quarter) ? gl : gh;
        const float dg = (kf1 < out_quarter) ? dgl : dgh;
        const float dot_cs = fmaf(cr, u1_e, ci * u1_o);
        const float cross_cs = fmaf(cr, u1_o, -ci * u1_e);
        const float wk = static_cast<float>(2 * kf1 + 1) * omega_unit_out;
        if (!is_stage2) acc_da = fmaf(g, dot_cs, acc_da);
        acc_ds = fmaf(dg, dot_cs, acc_ds);
        acc_dc = fmaf(wk * g, cross_cs, acc_dc);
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
// Supports ALL 4 tile shapes: 32x32, 32x64, 64x32, 64x64!
// =============================================================================

template <int BM, int BN>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? 4 : 6)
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
    float* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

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
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int no_half = no >> 1;
    const int no_quarter = no >> 2;
    const int ni_half = ni >> 1;
    const int ni_quarter = ni >> 2;

#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    if constexpr (BM == 64 && BN == 64) {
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
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            const int c0 = col_block + nb * 8 + 2 * t_in_g;
            const int c1 = c0 + 1;
            if (r0 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r0) * ni + c0] = acc[4 * nb + 0];
                if (c1 < ni) w_slice[static_cast<int64_t>(r0) * ni + c1] = acc[4 * nb + 1];
            }
            if (r1 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r1) * ni + c0] = acc[4 * nb + 2];
                if (c1 < ni) w_slice[static_cast<int64_t>(r1) * ni + c1] = acc[4 * nb + 3];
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

    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            acc[ms][ns][0] = 0.0f; acc[ms][ns][1] = 0.0f;
            acc[ms][ns][2] = 0.0f; acc[ms][ns][3] = 0.0f;
        }
    }

    const int a_loc = tid & 15;

    for (int a0 = a_start; a0 < a_end; a0 += BK) {
        const int ag = a0 + a_loc;
        const bool valid_atom = ag < a_end;
        if (tid < 64) {
            const int f_grp = tid >> 4;
            const int k_start = (row_block >> 1) + f_grp * FREQS_M;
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
                for (int dk = 0; dk < FREQS_M; ++dk) {
                    const int k = k_start + dk;
                    const int rl = (f_grp * FREQS_M + dk) * 2;
                    const float g = (k < no_quarter) ? gl : gh;
                    sA[rl][a_loc] = (k < no_half) ? tf32_from_float(g * cr) : 0u;
                    sA[rl + 1][a_loc] = (k < no_half) ? tf32_from_float(g * ci) : 0u;
                    if (dk + 1 < FREQS_M) complex_step(cr, ci, dr, di);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < FREQS_M * 2; ++r) {
                    sA[f_grp * FREQS_M * 2 + r][a_loc] = 0u;
                }
            }
        } else {
            const int f_grp = (tid - 64) >> 4;
            const int k_start = (col_block >> 1) + f_grp * FREQS_N;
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
                for (int dk = 0; dk < FREQS_N; ++dk) {
                    const int k = k_start + dk;
                    const int cl = (f_grp * FREQS_N + dk) * 2;
                    const float g = (k < ni_quarter) ? gl : gh;
                    sB[cl][a_loc] = (k < ni_half) ? tf32_from_float(g * cr) : 0u;
                    sB[cl + 1][a_loc] = (k < ni_half) ? tf32_from_float(g * ci) : 0u;
                    if (dk + 1 < FREQS_N) complex_step(cr, ci, dr, di);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < FREQS_N * 2; ++c) {
                    sB[f_grp * FREQS_N * 2 + c][a_loc] = 0u;
                }
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 8;
            uint32_t a_frag[WM_TILES][4];
            uint32_t b_frag[WN_TILES][2];
            #pragma unroll
            for (int ms = 0; ms < WM_TILES; ++ms) {
                const int r_base = wm * (BM / 2) + ms * 16;
                ldmatrix_x4(a_frag[ms], &sA[r_base + (lane & 15)][k_off + (lane >> 4) * 4]);
            }
            #pragma unroll
            for (int ns = 0; ns < WN_TILES; ++ns) {
                const int c_base = wn * (BN / 2) + ns * 8;
                ldmatrix_x2(b_frag[ns], &sB[c_base + (lane & 7)][k_off + ((lane >> 3) & 1) * 4]);
            }
            #pragma unroll
            for (int ms = 0; ms < WM_TILES; ++ms) {
                #pragma unroll
                for (int ns = 0; ns < WN_TILES; ++ns) {
                    mma_m16n8k8_tf32(acc[ms][ns], a_frag[ms], b_frag[ns], acc[ms][ns]);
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

    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        const int r0 = row_block + wm * (BM / 2) + ms * 16 + g_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            const int c0 = col_block + wn * (BN / 2) + ns * 8 + 2 * t_in_g;
            const int c1 = c0 + 1;
            if (r0 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r0) * ni + c0] = acc[ms][ns][0];
                if (c1 < ni) w_slice[static_cast<int64_t>(r0) * ni + c1] = acc[ms][ns][1];
            }
            if (r1 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r1) * ni + c0] = acc[ms][ns][2];
                if (c1 < ni) w_slice[static_cast<int64_t>(r1) * ni + c1] = acc[ms][ns][3];
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 3: BF16 Tensor Core (Hopper WGMMA m64n64k16 + sm_80+ m16n8k16)
// Supports ALL 4 tile shapes: 32x32, 32x64, 64x32, 64x64!
// =============================================================================

template <int BM, int BN>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? 4 : 6)
void spectral_weight_fwd_bf16_kernel(
    SpectralMetaSoA meta,
    float* __restrict__ w_out,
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
    float* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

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
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int no_half = no >> 1;
    const int no_quarter = no >> 2;
    const int ni_half = ni >> 1;
    const int ni_quarter = ni >> 2;

#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    if constexpr (BM == 64 && BN == 64) {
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
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            const int c0 = col_block + nb * 8 + 2 * t_in_g;
            const int c1 = c0 + 1;
            if (r0 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r0) * ni + c0] = acc[4 * nb + 0];
                if (c1 < ni) w_slice[static_cast<int64_t>(r0) * ni + c1] = acc[4 * nb + 1];
            }
            if (r1 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r1) * ni + c0] = acc[4 * nb + 2];
                if (c1 < ni) w_slice[static_cast<int64_t>(r1) * ni + c1] = acc[4 * nb + 3];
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

    const int wm = warp_id >> 1;
    const int wn = warp_id & 1;

    float acc[WM_TILES][WN_TILES][4];
    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            acc[ms][ns][0] = 0.0f; acc[ms][ns][1] = 0.0f;
            acc[ms][ns][2] = 0.0f; acc[ms][ns][3] = 0.0f;
        }
    }

    const int a_loc = tid & 15;
    const int p_col = a_loc >> 1;

    for (int a0 = a_start; a0 < a_end; a0 += BK) {
        const int ag = a0 + a_loc;
        const bool valid_atom = ag < a_end;
        if (tid < 64) {
            const int f_grp = tid >> 4;
            const int k_start = (row_block >> 1) + f_grp * FREQS_M;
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
            for (int dk = 0; dk < FREQS_M; ++dk) {
                const int k = k_start + dk;
                const int rl = (f_grp * FREQS_M + dk) * 2;
                const float g = (k < no_quarter) ? gl : gh;
                const bool ok = active && (k < no_half);
                const float v0 = ok ? (g * cr) : 0.0f;
                const float v1 = ok ? (g * ci) : 0.0f;
                sA[rl + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                if (dk + 1 < FREQS_M && active) complex_step(cr, ci, dr, di);
            }
        } else {
            const int f_grp = (tid - 64) >> 4;
            const int k_start = (col_block >> 1) + f_grp * FREQS_N;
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
            for (int dk = 0; dk < FREQS_N; ++dk) {
                const int k = k_start + dk;
                const int cl = (f_grp * FREQS_N + dk) * 2;
                const float g = (k < ni_quarter) ? gl : gh;
                const bool ok = active && (k < ni_half);
                const float v0 = ok ? (g * cr) : 0.0f;
                const float v1 = ok ? (g * ci) : 0.0f;
                sB[cl + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                if (dk + 1 < FREQS_N && active) complex_step(cr, ci, dr, di);
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t a_frag[WM_TILES][4];
        uint32_t b_frag[WN_TILES][2];
        #pragma unroll
        for (int ms = 0; ms < WM_TILES; ++ms) {
            const int r_base = wm * (BM / 2) + ms * 16;
            ldmatrix_x4(a_frag[ms], &sA[r_base + (lane & 15)][(lane >> 4) * 4]);
        }
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            const int c_base = wn * (BN / 2) + ns * 8;
            ldmatrix_x2(b_frag[ns], &sB[c_base + (lane & 7)][((lane >> 3) & 1) * 4]);
        }
        #pragma unroll
        for (int ms = 0; ms < WM_TILES; ++ms) {
            #pragma unroll
            for (int ns = 0; ns < WN_TILES; ++ns) {
                mma_m16n8k16_bf16(acc[ms][ns], a_frag[ms], b_frag[ns], acc[ms][ns]);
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

    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        const int r0 = row_block + wm * (BM / 2) + ms * 16 + g_id;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ns = 0; ns < WN_TILES; ++ns) {
            const int c0 = col_block + wn * (BN / 2) + ns * 8 + 2 * t_in_g;
            const int c1 = c0 + 1;
            if (r0 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r0) * ni + c0] = acc[ms][ns][0];
                if (c1 < ni) w_slice[static_cast<int64_t>(r0) * ni + c1] = acc[ms][ns][1];
            }
            if (r1 < no) {
                if (c0 < ni) w_slice[static_cast<int64_t>(r1) * ni + c0] = acc[ms][ns][2];
                if (c1 < ni) w_slice[static_cast<int64_t>(r1) * ni + c1] = acc[ms][ns][3];
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 4: Datacenter Blackwell sm_100a TCGen05 / TMEM Fast Path
// ZERO FP64, ZERO s_meta SMEM, BM = 128, BN = 64, BK = 16
// =============================================================================

template <bool USE_BF16>
__global__ __launch_bounds__(128, 4) void spectral_weight_fwd_tcgen05_kernel(
    SpectralMetaSoA meta,
    float* __restrict__ w_out,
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
    float* __restrict__ w_slice = w_out + static_cast<int64_t>(slice) * no * ni;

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
    #pragma unroll
    for (int col = 0; col < BN; col += 4) {
        float vals[4];
        tmem_ld_32x32b_x4(vals, tmem_base + static_cast<uint32_t>(col));
        tcgen05_wait_ld();
        if (ro < no) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ci = col_block + col + k;
                if (ci < ni) w_slice[static_cast<int64_t>(ro) * ni + ci] = vals[k];
            }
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
                uint32_t a_frag[2][4];
                uint32_t b_frag[4][2];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    ldmatrix_x4(a_frag[ms], &sA_fb[wm * 32 + ms * 16 + (lane & 15)][(lane >> 4) * 4]);
                }
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    ldmatrix_x2(b_frag[ns], &sB_fb[wn * 32 + ns * 8 + (lane & 7)][((lane >> 3) & 1) * 4]);
                }
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        mma_m16n8k16_bf16(acc[ms][ns], a_frag[ms], b_frag[ns], acc[ms][ns]);
                    }
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int k_off = ks * 8;
                    uint32_t a_frag[2][4];
                    uint32_t b_frag[4][2];
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms) {
                        ldmatrix_x4(a_frag[ms], &sA_fb[wm * 32 + ms * 16 + (lane & 15)][k_off + (lane >> 4) * 4]);
                    }
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        ldmatrix_x2(b_frag[ns], &sB_fb[wn * 32 + ns * 8 + (lane & 7)][k_off + ((lane >> 3) & 1) * 4]);
                    }
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms) {
                        #pragma unroll
                        for (int ns = 0; ns < 4; ++ns) {
                            mma_m16n8k8_tf32(acc[ms][ns], a_frag[ms], b_frag[ns], acc[ms][ns]);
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
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int c0 = col_block + wn * 32 + ns * 8 + 2 * t_in_g;
                const int c1 = c0 + 1;
                if (r0 < no) {
                    if (c0 < ni) w_slice[static_cast<int64_t>(r0) * ni + c0] = acc[ms][ns][0];
                    if (c1 < ni) w_slice[static_cast<int64_t>(r0) * ni + c1] = acc[ms][ns][1];
                }
                if (r1 < no) {
                    if (c0 < ni) w_slice[static_cast<int64_t>(r1) * ni + c0] = acc[ms][ns][2];
                    if (c1 < ni) w_slice[static_cast<int64_t>(r1) * ni + c1] = acc[ms][ns][3];
                }
            }
        }
    }
#endif
}

// =============================================================================
// BACKWARD KERNEL 1A: FP32_EXACT Zero-FP64 Zero-Atomic Tiled Backward
// BOUT = 64 (128 threads), LDG.128 prefetch overlapping sF trig compute!
// =============================================================================

__global__ __launch_bounds__(128, 6) void spectral_weight_bwd_exact_f32_kernel(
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

    const int ty = tid >> 3;
    const int tx = tid & 7;
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw_hat) & 15u) == 0u);

    __shared__ SpectralBwdAtomSmem s_meta[BA];
    alignas(16) __shared__ float sF[BA][BK + 1];
    alignas(16) __shared__ float sDW[BOUT][BK + 1];

    load_bwd_meta_tile_16(meta, s_meta, a_base, atoms, tid);
    __syncthreads();

    const int out_half = out_dim >> 1;
    const int out_quarter = out_dim >> 2;
    const int k_half = k_dim >> 1;
    const int k_quarter = k_dim >> 2;
    const float omega_unit_out = is_stage2 ? omega_unit_i : omega_unit_o;

    const int a_glob = a_base + ty;
    const bool valid_a = a_glob < atoms;
    const SpectralBwdAtomSmem m_ty = s_meta[ty];
    const float amp = m_ty.amp;
    const float tau_hi_out = is_stage2 ? m_ty.tau_hi_i : m_ty.tau_hi_o;
    const float tau_lo_out = is_stage2 ? m_ty.tau_lo_i : m_ty.tau_lo_o;
    const float dr_out = is_stage2 ? m_ty.cos_step_i : m_ty.cos_step_o;
    const float di_out = is_stage2 ? m_ty.sin_step_i : m_ty.sin_step_o;
    const float g_lo_o = is_stage2 ? m_ty.g_lo_i : m_ty.g_lo_o;
    const float g_hi_o = is_stage2 ? m_ty.g_hi_i : m_ty.g_hi_o;
    const float dg_lo_o = g_hi_o;
    const float dg_hi_o = -g_lo_o;

    float acc_da = 0.0f;
    float acc_dc = 0.0f;
    float acc_ds = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            float4 dw_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dw_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float dw_r[8];
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                if (cg < ni) {
                    const int rg0 = out_base + r_base;
                    const int rg1 = rg0 + 32;
                    if (rg0 < no) {
                        dw_v0 = *reinterpret_cast<const float4*>(&dw_hat[static_cast<int64_t>(rg0) * ni + cg]);
                    }
                    if (rg1 < no) {
                        dw_v1 = *reinterpret_cast<const float4*>(&dw_hat[static_cast<int64_t>(rg1) * ni + cg]);
                    }
                }
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                const int cg = k0 + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    dw_r[it] = (rg < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    dw_r[it] = (rg < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            }

            if (tid < 32) {
                const int al = tid >> 1;
                const int fg = tid & 1;
                const int kf_start = (k0 >> 1) + fg * 4;
                if ((a_base + al) < atoms && kf_start < k_half) {
                    const SpectralBwdAtomSmem mk = s_meta[al];
                    const float th = is_stage2 ? mk.tau_hi_o : mk.tau_hi_i;
                    const float tl = is_stage2 ? mk.tau_lo_o : mk.tau_lo_i;
                    const float dr = is_stage2 ? mk.cos_step_o : mk.cos_step_i;
                    const float di = is_stage2 ? mk.sin_step_o : mk.sin_step_i;
                    const float gl = is_stage2 ? mk.g_lo_o : mk.g_lo_i;
                    const float gh = is_stage2 ? mk.g_hi_o : mk.g_hi_i;
                    float cr, ci;
                    spectral_phase_init_f32(th, tl, kf_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int kf = kf_start + dk;
                        const int kl = fg * 8 + dk * 2;
                        if (kf < k_half) {
                            const float g = (kf < k_quarter) ? gl : gh;
                            sF[al][kl] = g * cr;
                            sF[al][kl + 1] = g * ci;
                        } else {
                            sF[al][kl] = 0.0f;
                            sF[al][kl + 1] = 0.0f;
                        }
                        if (dk < 3) complex_step(cr, ci, dr, di);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sF[al][fg * 8 + i] = 0.0f;
                }
            }

            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                sDW[r_base][q_vec * 4 + 0] = dw_v0.x;
                sDW[r_base][q_vec * 4 + 1] = dw_v0.y;
                sDW[r_base][q_vec * 4 + 2] = dw_v0.z;
                sDW[r_base][q_vec * 4 + 3] = dw_v0.w;
                sDW[r_base + 32][q_vec * 4 + 0] = dw_v1.x;
                sDW[r_base + 32][q_vec * 4 + 1] = dw_v1.y;
                sDW[r_base + 32][q_vec * 4 + 2] = dw_v1.z;
                sDW[r_base + 32][q_vec * 4 + 3] = dw_v1.w;
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                #pragma unroll
                for (int it = 0; it < 8; ++it) sDW[r_init + it * 8][c_loc] = dw_r[it];
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                #pragma unroll
                for (int it = 0; it < 8; ++it) sDW[c_loc][r_init + it * 2] = dw_r[it];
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

        if (valid_a) {
            const int kf0 = (out_base >> 1) + tx * 4;
            if (kf0 < out_half) {
                float cr, ci;
                spectral_phase_init_f32(tau_hi_out, tau_lo_out, kf0, cr, ci);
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
                    if (dk < 3) complex_step(cr, ci, dr_out, di_out);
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
        float* row_out = &grad_p_slice[static_cast<int64_t>(a_glob) * 5];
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
// 128 threads (4 warps), BOUT = 64, LDG.128 prefetch overlapping sF, hoisted dr4!
// =============================================================================

__global__ __launch_bounds__(128, 6) void spectral_weight_bwd_tf32_kernel(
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
    constexpr int STRIDE = 20;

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
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw_hat) & 15u) == 0u);

    __shared__ SpectralBwdAtomSmem s_meta[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[4][BA][3];

    load_bwd_meta_tile_16(meta, s_meta, a_base, atoms, tid);
    __syncthreads();

    const int out_half = out_dim >> 1;
    const int out_quarter = out_dim >> 2;
    const int k_half = k_dim >> 1;
    const int k_quarter = k_dim >> 2;
    const float omega_unit_out = is_stage2 ? omega_unit_i : omega_unit_o;

    const int a0_loc = g_id;
    const int a1_loc = g_id + 8;
    const bool valid_a0 = (a_base + a0_loc) < atoms;
    const bool valid_a1 = (a_base + a1_loc) < atoms;

    const SpectralBwdAtomSmem m0 = s_meta[a0_loc];
    const SpectralBwdAtomSmem m1 = s_meta[a1_loc];

    const float th0 = is_stage2 ? m0.tau_hi_i : m0.tau_hi_o;
    const float tl0 = is_stage2 ? m0.tau_lo_i : m0.tau_lo_o;
    const float dr0 = is_stage2 ? m0.cos_step_i : m0.cos_step_o;
    const float di0 = is_stage2 ? m0.sin_step_i : m0.sin_step_o;
    const float dr0_2 = fmaf(dr0, dr0, -di0 * di0);
    const float di0_2 = 2.0f * dr0 * di0;
    const float dr0_4 = fmaf(dr0_2, dr0_2, -di0_2 * di0_2);
    const float di0_4 = 2.0f * dr0_2 * di0_2;
    const float gl0 = is_stage2 ? m0.g_lo_i : m0.g_lo_o;
    const float gh0 = is_stage2 ? m0.g_hi_i : m0.g_hi_o;

    const float th1 = is_stage2 ? m1.tau_hi_i : m1.tau_hi_o;
    const float tl1 = is_stage2 ? m1.tau_lo_i : m1.tau_lo_o;
    const float dr1 = is_stage2 ? m1.cos_step_i : m1.cos_step_o;
    const float di1 = is_stage2 ? m1.sin_step_i : m1.sin_step_o;
    const float dr1_2 = fmaf(dr1, dr1, -di1 * di1);
    const float di1_2 = 2.0f * dr1 * di1;
    const float dr1_4 = fmaf(dr1_2, dr1_2, -di1_2 * di1_2);
    const float di1_4 = 2.0f * dr1_2 * di1_2;
    const float gl1 = is_stage2 ? m1.g_lo_i : m1.g_lo_o;
    const float gh1 = is_stage2 ? m1.g_hi_i : m1.g_hi_o;

    float da0 = 0.0f, dc0 = 0.0f, ds0 = 0.0f;
    float da1 = 0.0f, dc1 = 0.0f, ds1 = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            float4 dw_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dw_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float dw_r[8];
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                if (cg < ni) {
                    const int rg0 = out_base + r_base;
                    const int rg1 = rg0 + 32;
                    if (rg0 < no) {
                        dw_v0 = *reinterpret_cast<const float4*>(&dw_hat[static_cast<int64_t>(rg0) * ni + cg]);
                    }
                    if (rg1 < no) {
                        dw_v1 = *reinterpret_cast<const float4*>(&dw_hat[static_cast<int64_t>(rg1) * ni + cg]);
                    }
                }
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                const int cg = k0 + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    dw_r[it] = (rg < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    dw_r[it] = (rg < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            }

            if (tid < 32) {
                const int al = tid >> 1;
                const int fg = tid & 1;
                const int kf_start = (k0 >> 1) + fg * 4;
                if ((a_base + al) < atoms && kf_start < k_half) {
                    const SpectralBwdAtomSmem mk = s_meta[al];
                    const float th = is_stage2 ? mk.tau_hi_o : mk.tau_hi_i;
                    const float tl = is_stage2 ? mk.tau_lo_o : mk.tau_lo_i;
                    const float dr = is_stage2 ? mk.cos_step_o : mk.cos_step_i;
                    const float di = is_stage2 ? mk.sin_step_o : mk.sin_step_i;
                    const float gl = is_stage2 ? mk.g_lo_o : mk.g_lo_i;
                    const float gh = is_stage2 ? mk.g_hi_o : mk.g_hi_i;
                    float cr, ci;
                    spectral_phase_init_f32(th, tl, kf_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int kf = kf_start + dk;
                        const int kl = fg * 8 + dk * 2;
                        const float g = (kf < k_quarter) ? gl : gh;
                        sF[al][kl] = (kf < k_half) ? tf32_from_float(g * cr) : 0u;
                        sF[al][kl + 1] = (kf < k_half) ? tf32_from_float(g * ci) : 0u;
                        if (dk < 3) complex_step(cr, ci, dr, di);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sF[al][fg * 8 + i] = 0u;
                }
            }

            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                sDW[r_base][q_vec * 4 + 0] = tf32_from_float(dw_v0.x);
                sDW[r_base][q_vec * 4 + 1] = tf32_from_float(dw_v0.y);
                sDW[r_base][q_vec * 4 + 2] = tf32_from_float(dw_v0.z);
                sDW[r_base][q_vec * 4 + 3] = tf32_from_float(dw_v0.w);
                sDW[r_base + 32][q_vec * 4 + 0] = tf32_from_float(dw_v1.x);
                sDW[r_base + 32][q_vec * 4 + 1] = tf32_from_float(dw_v1.y);
                sDW[r_base + 32][q_vec * 4 + 2] = tf32_from_float(dw_v1.z);
                sDW[r_base + 32][q_vec * 4 + 3] = tf32_from_float(dw_v1.w);
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                #pragma unroll
                for (int it = 0; it < 8; ++it) sDW[r_init + it * 8][c_loc] = tf32_from_float(dw_r[it]);
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                #pragma unroll
                for (int it = 0; it < 8; ++it) sDW[c_loc][r_init + it * 2] = tf32_from_float(dw_r[it]);
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks * 8;
                uint32_t a_frag[4];
                ldmatrix_x4(a_frag, &sF[lane & 15][k_off + (lane >> 4) * 4]);
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    uint32_t b_frag[2];
                    ldmatrix_x2(
                        b_frag,
                        &sDW[warp_id * 16 + ns * 8 + (lane & 7)][k_off + ((lane >> 3) & 1) * 4]
                    );
                    mma_m16n8k8_tf32(acc[ns], a_frag, b_frag, acc[ns]);
                }
            }
#else
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int c0 = warp_id * 16 + ns * 8 + 2 * t_in_g;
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

        const int kf0 = ((out_base + warp_id * 16) >> 1) + t_in_g;
        if (valid_a0) {
            reduce_spectral_atom_pair_f32(
                th0, tl0, dr0_4, di0_4, gl0, gh0, kf0, out_half, out_quarter,
                omega_unit_out, is_stage2,
                acc[0][0], acc[0][1], acc[1][0], acc[1][1],
                da0, dc0, ds0
            );
        }
        if (valid_a1) {
            reduce_spectral_atom_pair_f32(
                th1, tl1, dr1_4, di1_4, gl1, gh1, kf0, out_half, out_quarter,
                omega_unit_out, is_stage2,
                acc[0][2], acc[0][3], acc[1][2], acc[1][3],
                da1, dc1, ds1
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
        s_red[warp_id][a0_loc][0] = da0;
        s_red[warp_id][a0_loc][1] = dc0;
        s_red[warp_id][a0_loc][2] = ds0;
        s_red[warp_id][a1_loc][0] = da1;
        s_red[warp_id][a1_loc][1] = dc1;
        s_red[warp_id][a1_loc][2] = ds1;
    }
    __syncthreads();

    if (tid < BA && (a_base + tid) < atoms) {
        const float amp = s_meta[tid].amp;
        float* row_out = &grad_p_slice[static_cast<int64_t>(a_base + tid) * 5];
        const float sum_dc = s_red[0][tid][1] + s_red[1][tid][1] + s_red[2][tid][1] + s_red[3][tid][1];
        const float sum_ds = s_red[0][tid][2] + s_red[1][tid][2] + s_red[2][tid][2] + s_red[3][tid][2];
        if (!is_stage2) {
            row_out[0] = s_red[0][tid][0] + s_red[1][tid][0] + s_red[2][tid][0] + s_red[3][tid][0];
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
// 128 threads (4 warps), BOUT = 64, LDG.128 prefetch overlapping sF, hoisted dr4!
// =============================================================================

__global__ __launch_bounds__(128, 6) void spectral_weight_bwd_bf16_kernel(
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
    constexpr int STRIDE = 12;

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
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw_hat) & 15u) == 0u);

    __shared__ SpectralBwdAtomSmem s_meta[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[4][BA][3];

    load_bwd_meta_tile_16(meta, s_meta, a_base, atoms, tid);
    __syncthreads();

    const int out_half = out_dim >> 1;
    const int out_quarter = out_dim >> 2;
    const int k_half = k_dim >> 1;
    const int k_quarter = k_dim >> 2;
    const float omega_unit_out = is_stage2 ? omega_unit_i : omega_unit_o;

    const int a0_loc = g_id;
    const int a1_loc = g_id + 8;
    const bool valid_a0 = (a_base + a0_loc) < atoms;
    const bool valid_a1 = (a_base + a1_loc) < atoms;

    const SpectralBwdAtomSmem m0 = s_meta[a0_loc];
    const SpectralBwdAtomSmem m1 = s_meta[a1_loc];

    const float th0 = is_stage2 ? m0.tau_hi_i : m0.tau_hi_o;
    const float tl0 = is_stage2 ? m0.tau_lo_i : m0.tau_lo_o;
    const float dr0 = is_stage2 ? m0.cos_step_i : m0.cos_step_o;
    const float di0 = is_stage2 ? m0.sin_step_i : m0.sin_step_o;
    const float dr0_2 = fmaf(dr0, dr0, -di0 * di0);
    const float di0_2 = 2.0f * dr0 * di0;
    const float dr0_4 = fmaf(dr0_2, dr0_2, -di0_2 * di0_2);
    const float di0_4 = 2.0f * dr0_2 * di0_2;
    const float gl0 = is_stage2 ? m0.g_lo_i : m0.g_lo_o;
    const float gh0 = is_stage2 ? m0.g_hi_i : m0.g_hi_o;

    const float th1 = is_stage2 ? m1.tau_hi_i : m1.tau_hi_o;
    const float tl1 = is_stage2 ? m1.tau_lo_i : m1.tau_lo_o;
    const float dr1 = is_stage2 ? m1.cos_step_i : m1.cos_step_o;
    const float di1 = is_stage2 ? m1.sin_step_i : m1.sin_step_o;
    const float dr1_2 = fmaf(dr1, dr1, -di1 * di1);
    const float di1_2 = 2.0f * dr1 * di1;
    const float dr1_4 = fmaf(dr1_2, dr1_2, -di1_2 * di1_2);
    const float di1_4 = 2.0f * dr1_2 * di1_2;
    const float gl1 = is_stage2 ? m1.g_lo_i : m1.g_lo_o;
    const float gh1 = is_stage2 ? m1.g_hi_i : m1.g_hi_o;

    float da0 = 0.0f, dc0 = 0.0f, ds0 = 0.0f;
    float da1 = 0.0f, dc1 = 0.0f, ds1 = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            float4 dw_v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 dw_v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float dw_r0[4], dw_r1[4];
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                if (cg < ni) {
                    const int rg0 = out_base + r_base;
                    const int rg1 = rg0 + 32;
                    if (rg0 < no) {
                        dw_v0 = *reinterpret_cast<const float4*>(&dw_hat[static_cast<int64_t>(rg0) * ni + cg]);
                    }
                    if (rg1 < no) {
                        dw_v1 = *reinterpret_cast<const float4*>(&dw_hat[static_cast<int64_t>(rg1) * ni + cg]);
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
                    dw_r0[it] = (rg < no && cg0 < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg0] : 0.0f;
                    dw_r1[it] = (rg < no && cg1 < ni) ? dw_hat[static_cast<int64_t>(rg) * ni + cg1] : 0.0f;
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
                    dw_r0[it] = (rg0 < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg0) * ni + cg] : 0.0f;
                    dw_r1[it] = (rg1 < no && cg < ni) ? dw_hat[static_cast<int64_t>(rg1) * ni + cg] : 0.0f;
                }
            }

            if (tid < 32) {
                const int al = tid >> 1;
                const int fg = tid & 1;
                const int kf_start = (k0 >> 1) + fg * 4;
                if ((a_base + al) < atoms && kf_start < k_half) {
                    const SpectralBwdAtomSmem mk = s_meta[al];
                    const float th = is_stage2 ? mk.tau_hi_o : mk.tau_hi_i;
                    const float tl = is_stage2 ? mk.tau_lo_o : mk.tau_lo_i;
                    const float dr = is_stage2 ? mk.cos_step_o : mk.cos_step_i;
                    const float di = is_stage2 ? mk.sin_step_o : mk.sin_step_i;
                    const float gl = is_stage2 ? mk.g_lo_o : mk.g_lo_i;
                    const float gh = is_stage2 ? mk.g_hi_o : mk.g_hi_i;
                    float cr, ci;
                    spectral_phase_init_f32(th, tl, kf_start, cr, ci);
                    #pragma unroll
                    for (int dk = 0; dk < 4; ++dk) {
                        const int kf = kf_start + dk;
                        const int p_idx = fg * 4 + dk;
                        if (kf < k_half) {
                            const float g = (kf < k_quarter) ? gl : gh;
                            sF[al][p_idx] = pack_bf16x2(g * cr, g * ci);
                        } else {
                            sF[al][p_idx] = 0u;
                        }
                        if (dk < 3) complex_step(cr, ci, dr, di);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) sF[al][fg * 4 + i] = 0u;
                }
            }

            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                sDW[r_base][q_vec * 2 + 0] = pack_bf16x2(dw_v0.x, dw_v0.y);
                sDW[r_base][q_vec * 2 + 1] = pack_bf16x2(dw_v0.z, dw_v0.w);
                sDW[r_base + 32][q_vec * 2 + 0] = pack_bf16x2(dw_v1.x, dw_v1.y);
                sDW[r_base + 32][q_vec * 2 + 1] = pack_bf16x2(dw_v1.z, dw_v1.w);
            } else if (!is_stage2) {
                const int p_idx = tid & 7;
                const int r_init = tid >> 3;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    sDW[r_init + it * 16][p_idx] = pack_bf16x2(dw_r0[it], dw_r1[it]);
                }
            } else {
                const int c_loc = tid & 63;
                const int p_init = tid >> 6;
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    sDW[c_loc][p_init + it * 2] = pack_bf16x2(dw_r0[it], dw_r1[it]);
                }
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            uint32_t a_frag[4];
            ldmatrix_x4(a_frag, &sF[lane & 15][(lane >> 4) * 4]);
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                uint32_t b_frag[2];
                ldmatrix_x2(
                    b_frag,
                    &sDW[warp_id * 16 + ns * 8 + (lane & 7)][((lane >> 3) & 1) * 4]
                );
                mma_m16n8k16_bf16(acc[ns], a_frag, b_frag, acc[ns]);
            }
#else
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int c0 = warp_id * 16 + ns * 8 + 2 * t_in_g;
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

        const int kf0 = ((out_base + warp_id * 16) >> 1) + t_in_g;
        if (valid_a0) {
            reduce_spectral_atom_pair_f32(
                th0, tl0, dr0_4, di0_4, gl0, gh0, kf0, out_half, out_quarter,
                omega_unit_out, is_stage2,
                acc[0][0], acc[0][1], acc[1][0], acc[1][1],
                da0, dc0, ds0
            );
        }
        if (valid_a1) {
            reduce_spectral_atom_pair_f32(
                th1, tl1, dr1_4, di1_4, gl1, gh1, kf0, out_half, out_quarter,
                omega_unit_out, is_stage2,
                acc[0][2], acc[0][3], acc[1][2], acc[1][3],
                da1, dc1, ds1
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
        s_red[warp_id][a0_loc][0] = da0;
        s_red[warp_id][a0_loc][1] = dc0;
        s_red[warp_id][a0_loc][2] = ds0;
        s_red[warp_id][a1_loc][0] = da1;
        s_red[warp_id][a1_loc][1] = dc1;
        s_red[warp_id][a1_loc][2] = ds1;
    }
    __syncthreads();

    if (tid < BA && (a_base + tid) < atoms) {
        const float amp = s_meta[tid].amp;
        float* row_out = &grad_p_slice[static_cast<int64_t>(a_base + tid) * 5];
        const float sum_dc = s_red[0][tid][1] + s_red[1][tid][1] + s_red[2][tid][1] + s_red[3][tid][1];
        const float sum_ds = s_red[0][tid][2] + s_red[1][tid][2] + s_red[2][tid][2] + s_red[3][tid][2];
        if (!is_stage2) {
            row_out[0] = s_red[0][tid][0] + s_red[1][tid][0] + s_red[2][tid][0] + s_red[3][tid][0];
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
// Public Launch Entry Points (100% deterministic, zero atomics, v3 Turbo)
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
    TORCH_CHECK(p.scalar_type() == w_hat.scalar_type(), "p and w_hat must share dtype");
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

    if (p_c.scalar_type() == at::kDouble) {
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

    TORCH_CHECK(p_c.scalar_type() == at::kFloat, "spectral_weight requires float32 or float64");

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
        at::Tensor partials;
        float* w_dst = w_hat.data_ptr<float>();
        if (split_k > 1) {
            partials = at::empty({split_k, no, ni}, w_hat.options());
            w_dst = partials.data_ptr<float>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (prec == PrecisionMode::BF16) {
            spectral_weight_detail::spectral_weight_fwd_tcgen05_kernel<true>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else {
            spectral_weight_detail::spectral_weight_fwd_tcgen05_kernel<false>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        }
        if (split_k > 1) {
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
        float* w_dst = w_hat.data_ptr<float>();
        if (split_k > 1) {
            partials = at::empty({split_k, no, ni}, w_hat.options());
            w_dst = partials.data_ptr<float>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (use_small_tile) {
            spectral_weight_detail::spectral_weight_fwd_exact_f32_kernel<32, 32, 16, 4, 4>
                <<<grid, 64, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else {
            spectral_weight_detail::spectral_weight_fwd_exact_f32_kernel<64, 64, 16, 4, 4>
                <<<grid, 256, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        }
        if (split_k > 1) {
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
    at::Tensor partials;
    float* w_dst = w_hat.data_ptr<float>();
    if (split_k > 1) {
        partials = at::empty({split_k, no, ni}, w_hat.options());
        w_dst = partials.data_ptr<float>();
    }
    const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));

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
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<32, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else if (bm == 32 && bn == 64) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<32, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else if (bm == 64 && bn == 32) {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<64, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        } else {
            spectral_weight_detail::spectral_weight_fwd_bf16_kernel<64, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, no, ni, grid_m, grid_n, split_k);
        }
    }
    if (split_k > 1) {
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
    TORCH_CHECK(
        p.scalar_type() == dw_hat.scalar_type() && p.scalar_type() == grad_p.scalar_type(),
        "p, dw_hat, and grad_p must share dtype"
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

    constexpr int BA = 16;
    const int grid_a = (atoms + BA - 1) / BA;
    const int dev = p.get_device();
    const int sm_count = spectral_weight_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);
    const int64_t grad_numel = static_cast<int64_t>(atoms) * 5;

    if (p_c.scalar_type() == at::kDouble) {
        constexpr int BOUT_F64 = 32;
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

    TORCH_CHECK(p_c.scalar_type() == at::kFloat, "spectral_weight requires float32 or float64");

    constexpr int BOUT_F32 = 64;
    const int num_tiles_o = (no + BOUT_F32 - 1) / BOUT_F32;
    const int num_tiles_i = (ni + BOUT_F32 - 1) / BOUT_F32;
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

    const float* dw_ptr = dw_c.data_ptr<float>();
    at::Tensor partials;
    float* gp_dst = grad_p.data_ptr<float>();
    if (split_t > 1) {
        partials = at::empty({split_t, atoms, 5}, grad_p.options());
        gp_dst = partials.data_ptr<float>();
    }

    if (prec == PrecisionMode::FP32_EXACT) {
        spectral_weight_detail::spectral_weight_bwd_exact_f32_kernel
            <<<grid, 128, 0, stream>>>(
                meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
            );
    } else if (prec == PrecisionMode::TF32) {
        spectral_weight_detail::spectral_weight_bwd_tf32_kernel
            <<<grid, 128, 0, stream>>>(
                meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
            );
    } else {
        spectral_weight_detail::spectral_weight_bwd_bf16_kernel
            <<<grid, 128, 0, stream>>>(
                meta, dw_ptr, gp_dst, atoms, no, ni, omega_unit_o, omega_unit_i, split_t
            );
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
