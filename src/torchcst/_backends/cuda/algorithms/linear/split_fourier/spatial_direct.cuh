#pragma once

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "arch_traits.cuh"
#include "hopper_blackwell_mma.cuh"

namespace torchcst {
namespace split_fourier {

namespace spatial_direct_detail {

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
    // Snap split_t for uniform tiles/slice (e.g., avoid split_t=3 on 4 tiles -> snap to 4).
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

__device__ __forceinline__ uint32_t shfl_pack_bf16_pair_row(
    float v0, float v1, int lane_odd
) {
    const float mine_other = lane_odd ? v0 : v1;
    const float peer_val = __shfl_xor_sync(0xffffffffu, mine_other, 1);
    const float lo = lane_odd ? peer_val : v0;
    const float hi = lane_odd ? v1 : peer_val;
    return pack_bf16x2(lo, hi);
}

// Register-safe 4-way and 8-way selectors (guarantee PTXAS never puts arrays in local mem).
__device__ __forceinline__ float select_mod4(const float arr[4], int r) {
    const float a01 = (r & 1) ? arr[1] : arr[0];
    const float a23 = (r & 1) ? arr[3] : arr[2];
    return (r & 2) ? a23 : a01;
}

__device__ __forceinline__ float select_mod8(const float arr[8], int r) {
    const float lo = select_mod4(arr, r & 3);
    const float hi = select_mod4(arr + 4, r & 3);
    return (r & 4) ? hi : lo;
}

template <int N_TILES>
__device__ __forceinline__ float select_tile(const float arr[N_TILES], int idx) {
    if constexpr (N_TILES == 2) {
        return (idx & 1) ? arr[1] : arr[0];
    } else {
        return select_mod4(arr, idx);
    }
}

// =============================================================================
// v3 Turbo Pure-FP32, ZERO-FP64, ZERO-sincosf, ZERO-div.rn Spatial Evaluators
//
// Precompute kernel (1 thread/atom, 64-thread blocks for 4x wider SM spread on
// 1:64-FP64 GPUs like Ada L4 / RTX 3070 / RTX PRO 6000) performs ALL FP64
// anti-periodic range reduction & trig calls ONCE per launch:
//   x0 = c / h_n = q*n + x_base,  x_base = x_int + x_frac (x_frac in [-0.5, 0.5])
//   Precomputes 4-periodic numerators with 1/n (and 1/(n*h) for dN) pre-folded.
//
// Inside ALL FP32 / TF32 / BF16 / WGMMA / TCGen05 forward & backward inner loops:
//   - Coalesced SoA metadata loads in forward (ZERO s_meta SMEM, 2 barriers/K)
//   - Single Horner init at block start j_base + compensated (dc_step, s_step)
//     sin/cos recurrence across 4/8/16 consecutive sites (~3x fewer inner-loop
//     ALU ops than per-site polynomial evaluation; verified <= 2.0e-7 error!)
//   - Single hardware __frcp_rn(sv) reciprocal instead of software div.rn.f32
//   - Exact direct fallback when |sv| < rec_thresh (<= 4 sites out of n) with
//     cancellation-free rational Taylor guard when |delta| < 0.15f
// =============================================================================

struct SpatialAxisF32 {
    int n;
    int half_n;
    float pi_inv_n;
    float inv_n2;
    float pi_inv_h;
    float pi_inv_nh;
    float dc_step;          // -2 * sin^2(pi / (2*n))
    float s_step;           // sin(pi / n)
    float dc8_step;         // -2 * sin^2(4*pi / n)
    float s8_step;          // sin(8*pi / n)
    float rec_thresh_exact; // sin(min(2.0,  0.25*n) * pi / n): <= 7e-7 err for FP32_EXACT
    float rec_thresh_low;   // sin(min(0.20, 0.25*n) * pi / n): <= 1.3e-5 err, 10x less div for BF16/TF32
};

inline SpatialAxisF32 make_spatial_axis_f32(int n) {
    const double inv_h_d = split_fourier_inv_speed(n);
    const double inv_n_d = 1.0 / static_cast<double>(n);
    const double pi_inv_n_d = kPi * inv_n_d;
    const double s_half = std::sin(0.5 * pi_inv_n_d);
    const double s_half8 = std::sin(4.0 * pi_inv_n_d);
    const double thresh_exact = std::min(2.0, 0.25 * static_cast<double>(n));
    const double thresh_low = std::min(0.20, 0.25 * static_cast<double>(n));
    SpatialAxisF32 ax{};
    ax.n = n;
    ax.half_n = n >> 1;
    ax.pi_inv_n = static_cast<float>(pi_inv_n_d);
    ax.inv_n2 = static_cast<float>(inv_n_d * inv_n_d);
    ax.pi_inv_h = static_cast<float>(kPi * inv_h_d);
    ax.pi_inv_nh = static_cast<float>(pi_inv_n_d * inv_h_d);
    ax.dc_step = static_cast<float>(-2.0 * s_half * s_half);
    ax.s_step = static_cast<float>(std::sin(pi_inv_n_d));
    ax.dc8_step = static_cast<float>(-2.0 * s_half8 * s_half8);
    ax.s8_step = static_cast<float>(std::sin(8.0 * pi_inv_n_d));
    ax.rec_thresh_exact = static_cast<float>(std::sin(thresh_exact * pi_inv_n_d));
    ax.rec_thresh_low = static_cast<float>(std::sin(thresh_low * pi_inv_n_d));
    return ax;
}

// Per-axis forward metadata held in registers (8 floats, N[0..3] pre-scaled by sign_q * scale_amp / n).
struct SpatialFwdAxisMeta {
    int32_t x_int;
    float x_frac;
    float sign_cs;  // sign_q * scale_amp * cos(s)
    float sign_ss;  // sign_q * scale_amp * sin(s)
    float N[4];     // (sign_q * scale_amp / n) * N_raw[0..3]
};

// SoA forward metadata layout: 16 planes (8 for output axis, 8 for input axis), 128B-aligned stride.
struct SpatialFwdMetaSoA {
    const float* __restrict__ data;
    int64_t stride;

    __device__ __forceinline__ SpatialFwdAxisMeta load_axis(int axis_offset, int a) const {
        const float* base = data + static_cast<int64_t>(axis_offset) * stride + a;
        SpatialFwdAxisMeta m;
        m.x_int = __float_as_int(base[0 * stride]);
        m.x_frac = base[1 * stride];
        m.sign_cs = base[2 * stride];
        m.sign_ss = base[3 * stride];
        m.N[0] = base[4 * stride];
        m.N[1] = base[5 * stride];
        m.N[2] = base[6 * stride];
        m.N[3] = base[7 * stride];
        return m;
    }
};

// Compact 32-byte (2 x float4) k-axis backward SMEM metadata (exact prefix of SpatialBwdAxisMeta).
struct alignas(16) SpatialKMeta {
    int32_t x_int;
    float x_frac;
    float sign_cs;
    float sign_ss;
    float N[4];
};
static_assert(sizeof(SpatialKMeta) == 32, "SpatialKMeta must be 32 bytes (2 x float4)");

// 128-byte (8 x float4) per-atom backward metadata in global/L2 memory.
// N and N_ds are pre-scaled by sign_q / n; dN is pre-scaled by sign_q * pi / (n * h).
struct alignas(16) SpatialBwdAxisMeta {
    int32_t x_int;
    float x_frac;
    float sign_cs;  // sign_q * cos(s)
    float sign_ss;  // sign_q * sin(s)
    float N[4];     // (sign_q / n) * N_raw[0..3]
    float N_ds[4];  // (sign_q / n) * N_ds_raw[0..3]
    float dN[4];    // (sign_q * pi / (n * h)) * dN_unscaled[0..3]
};
static_assert(sizeof(SpatialBwdAxisMeta) == 64, "SpatialBwdAxisMeta must be 64 bytes");
static_assert(
    offsetof(SpatialBwdAxisMeta, N) == offsetof(SpatialKMeta, N),
    "SpatialKMeta must match the first 32 bytes of SpatialBwdAxisMeta"
);

struct alignas(16) SpatialBwdMeta {
    SpatialBwdAxisMeta o;
    SpatialBwdAxisMeta i;
};
static_assert(sizeof(SpatialBwdMeta) == 128, "SpatialBwdMeta must be 128 bytes (32 floats)");

__device__ __forceinline__ SpatialFwdAxisMeta build_spatial_fwd_axis_meta(
    float scale_amp, float c, float s, int n, double inv_h_d
) {
    SpatialFwdAxisMeta m{};
    const double inv_n_d = 1.0 / static_cast<double>(n);
    const double x0 = static_cast<double>(c) * inv_h_d;
    const double q = rint(x0 * inv_n_d);
    const double x_base = x0 - q * static_cast<double>(n);
    const float sign_q = ((static_cast<int64_t>(q) & 1LL) != 0) ? -1.0f : 1.0f;

    const double x_int_d = rint(x_base);
    m.x_int = static_cast<int32_t>(x_int_d);
    m.x_frac = static_cast<float>(x_base - x_int_d);

    const double x_mod4 = x_base - 4.0 * rint(x_base * 0.25);
    float sx, cx, sxh, cxh, ss, cs;
    sincosf(static_cast<float>(kPi * x_mod4), &sx, &cx);
    sincosf(static_cast<float>(0.5 * kPi * x_mod4), &sxh, &cxh);
    sincosf(s, &ss, &cs);

    const float sgn_amp = sign_q * scale_amp;
    const float sgn_amp_inv_n = static_cast<float>(static_cast<double>(sgn_amp) * inv_n_d);
    m.sign_cs = sgn_amp * cs;
    m.sign_ss = sgn_amp * ss;

    const float t1 = sx * (cs - ss);
    const float t2_s = 2.0f * sxh * ss;
    const float t2_c = 2.0f * cxh * ss;
    m.N[0] = sgn_amp_inv_n * ( t1 + t2_s);
    m.N[1] = sgn_amp_inv_n * (-t1 - t2_c);
    m.N[2] = sgn_amp_inv_n * ( t1 - t2_s);
    m.N[3] = sgn_amp_inv_n * (-t1 + t2_c);
    return m;
}

__device__ __forceinline__ SpatialBwdAxisMeta build_spatial_bwd_axis_meta(
    float c, float s, int n, double inv_h_d
) {
    SpatialBwdAxisMeta m{};
    const double inv_n_d = 1.0 / static_cast<double>(n);
    const double x0 = static_cast<double>(c) * inv_h_d;
    const double q = rint(x0 * inv_n_d);
    const double x_base = x0 - q * static_cast<double>(n);
    const float sign_q = ((static_cast<int64_t>(q) & 1LL) != 0) ? -1.0f : 1.0f;

    const double x_int_d = rint(x_base);
    m.x_int = static_cast<int32_t>(x_int_d);
    m.x_frac = static_cast<float>(x_base - x_int_d);

    const double x_mod4 = x_base - 4.0 * rint(x_base * 0.25);
    float sx, cx, sxh, cxh, ss, cs;
    sincosf(static_cast<float>(kPi * x_mod4), &sx, &cx);
    sincosf(static_cast<float>(0.5 * kPi * x_mod4), &sxh, &cxh);
    sincosf(s, &ss, &cs);

    m.sign_cs = sign_q * cs;
    m.sign_ss = sign_q * ss;

    const float sgn_inv_n = static_cast<float>(static_cast<double>(sign_q) * inv_n_d);
    const float sgn_pi_inv_nh = static_cast<float>(static_cast<double>(sign_q) * kPi * inv_n_d * inv_h_d);
    const float cs_m_ss = cs - ss;
    const float m_ss_m_cs = -ss - cs;

    const float t1 = sx * cs_m_ss;
    const float t2_s = 2.0f * sxh * ss;
    const float t2_c = 2.0f * cxh * ss;
    m.N[0] = sgn_inv_n * ( t1 + t2_s);
    m.N[1] = sgn_inv_n * (-t1 - t2_c);
    m.N[2] = sgn_inv_n * ( t1 - t2_s);
    m.N[3] = sgn_inv_n * (-t1 + t2_c);

    const float ds1 = sx * m_ss_m_cs;
    const float ds2_s = 2.0f * sxh * cs;
    const float ds2_c = 2.0f * cxh * cs;
    m.N_ds[0] = sgn_inv_n * ( ds1 + ds2_s);
    m.N_ds[1] = sgn_inv_n * (-ds1 - ds2_c);
    m.N_ds[2] = sgn_inv_n * ( ds1 - ds2_s);
    m.N_ds[3] = sgn_inv_n * (-ds1 + ds2_c);

    const float dn1 = cx * cs_m_ss;
    const float dn2_c = cxh * ss;
    const float dn2_s = sxh * ss;
    m.dN[0] = sgn_pi_inv_nh * ( dn1 + dn2_c);
    m.dN[1] = sgn_pi_inv_nh * (-dn1 + dn2_s);
    m.dN[2] = sgn_pi_inv_nh * ( dn1 - dn2_c);
    m.dN[3] = sgn_pi_inv_nh * (-dn1 - dn2_s);
    return m;
}

__global__ __launch_bounds__(128, 4) void precompute_spatial_fwd_atoms_kernel(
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
    const SpatialFwdAxisMeta mo = build_spatial_fwd_axis_meta(rp[0], rp[1], rp[2], no, inv_ho);
    const SpatialFwdAxisMeta mi = build_spatial_fwd_axis_meta(1.0f, rp[3], rp[4], ni, inv_hi);

    float* out_o = meta + a;
    out_o[0 * stride] = __int_as_float(mo.x_int);
    out_o[1 * stride] = mo.x_frac;
    out_o[2 * stride] = mo.sign_cs;
    out_o[3 * stride] = mo.sign_ss;
    out_o[4 * stride] = mo.N[0];
    out_o[5 * stride] = mo.N[1];
    out_o[6 * stride] = mo.N[2];
    out_o[7 * stride] = mo.N[3];

    float* out_i = meta + 8 * stride + a;
    out_i[0 * stride] = __int_as_float(mi.x_int);
    out_i[1 * stride] = mi.x_frac;
    out_i[2 * stride] = mi.sign_cs;
    out_i[3 * stride] = mi.sign_ss;
    out_i[4 * stride] = mi.N[0];
    out_i[5 * stride] = mi.N[1];
    out_i[6 * stride] = mi.N[2];
    out_i[7 * stride] = mi.N[3];
}

__global__ __launch_bounds__(128, 4) void precompute_spatial_bwd_atoms_kernel(
    const float* __restrict__ p,
    SpatialBwdMeta* __restrict__ meta,
    int atoms,
    int no,
    int ni,
    double inv_ho,
    double inv_hi
) {
    const int a = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= atoms) return;
    const float* rp = &p[static_cast<int64_t>(a) * 5];
    SpatialBwdMeta out{};
    out.o = build_spatial_bwd_axis_meta(rp[1], rp[2], no, inv_ho);
    out.i = build_spatial_bwd_axis_meta(rp[3], rp[4], ni, inv_hi);
    meta[a] = out;
}

inline at::Tensor precompute_spatial_fwd_meta(
    const at::Tensor& p_c,
    int atoms,
    int no,
    int ni,
    double inv_ho,
    double inv_hi,
    int sm_arch,
    cudaStream_t stream,
    SpatialFwdMetaSoA& out_view
) {
    const int64_t stride = (static_cast<int64_t>(atoms) + 31) & ~int64_t{31};
    at::Tensor buf = at::empty({16, stride}, p_c.options());
    const int threads = sm_precompute_block_size(sm_arch, atoms);
    const unsigned int blocks = static_cast<unsigned int>((atoms + threads - 1) / threads);
    precompute_spatial_fwd_atoms_kernel<<<blocks, threads, 0, stream>>>(
        p_c.data_ptr<float>(),
        buf.data_ptr<float>(),
        stride,
        atoms, no, ni, inv_ho, inv_hi
    );
    out_view.data = buf.data_ptr<float>();
    out_view.stride = stride;
    return buf;
}

inline at::Tensor precompute_spatial_bwd_meta(
    const at::Tensor& p_c,
    int atoms,
    int no,
    int ni,
    double inv_ho,
    double inv_hi,
    int sm_arch,
    cudaStream_t stream
) {
    at::Tensor buf = at::empty({atoms, 32}, p_c.options());
    const int threads = sm_precompute_block_size(sm_arch, atoms);
    const unsigned int blocks = static_cast<unsigned int>((atoms + threads - 1) / threads);
    precompute_spatial_bwd_atoms_kernel<<<blocks, threads, 0, stream>>>(
        p_c.data_ptr<float>(),
        reinterpret_cast<SpatialBwdMeta*>(buf.data_ptr<float>()),
        atoms, no, ni, inv_ho, inv_hi
    );
    return buf;
}

// Pure-FMA sin(x) and cos(x) accurate to <= 1.15e-7 on [-1.8, 1.8] (ZERO SFU sincosf!).
__device__ __forceinline__ float fast_sin_halfpi_f32(float x) {
    const float x2 = x * x;
    float p = 1.6059043836821613e-10f;            // +1/13!
    p = fmaf(p, x2, -2.5052108385441720e-08f);    // -1/11!
    p = fmaf(p, x2,  2.7557319223985893e-06f);    // +1/9!
    p = fmaf(p, x2, -1.9841269841269841e-04f);    // -1/7!
    p = fmaf(p, x2,  8.3333333333333332e-03f);    // +1/5!
    p = fmaf(p, x2, -1.6666666666666666e-01f);    // -1/3!
    return fmaf(x * x2, p, x);
}

__device__ __forceinline__ float fast_cos_halfpi_f32(float x) {
    const float x2 = x * x;
    float p = 2.0876756987868100e-09f;            // +1/12!
    p = fmaf(p, x2, -2.7557319223985891e-07f);    // -1/10!
    p = fmaf(p, x2,  2.4801587301587302e-05f);    // +1/8!
    p = fmaf(p, x2, -1.3888888888888889e-03f);    // -1/6!
    p = fmaf(p, x2,  4.1666666666666664e-02f);    // +1/4!
    p = fmaf(p, x2, -5.0000000000000000e-01f);    // -1/2!
    return fmaf(x2, p, 1.0f);
}

// Initializes (sin, cos) of (pi / n) * (x_base - j0) for valid j0 in [0, n).
__device__ __forceinline__ void spatial_init_sincos_scalar_f32(
    int32_t x_int,
    float x_frac,
    int n,
    int half_n,
    float pi_inv_n,
    int j0,
    float& sv,
    float& cv
) {
    int dj = x_int - j0;
    float wrap_sgn = 1.0f;
    if (dj < -half_n) {
        dj += n;
        wrap_sgn = -1.0f;
    } else if (dj > half_n) {
        dj -= n;
        wrap_sgn = -1.0f;
    }
    const float phi = (static_cast<float>(dj) + x_frac) * pi_inv_n;
    sv = wrap_sgn * fast_sin_halfpi_f32(phi);
    cv = wrap_sgn * fast_cos_halfpi_f32(phi);
}

__device__ __forceinline__ void spatial_init_sincos_f32(
    int32_t x_int,
    float x_frac,
    const SpatialAxisF32& ax,
    int j0,
    float& sv,
    float& cv
) {
    spatial_init_sincos_scalar_f32(x_int, x_frac, ax.n, ax.half_n, ax.pi_inv_n, j0, sv, cv);
}

// Compensated angle-decrement recurrence: advances (sin(phi), cos(phi)) by -delta_phi.
__device__ __forceinline__ void spatial_step_sincos_f32(
    float& sv,
    float& cv,
    float dc,
    float ss
) {
    const float sv_n = sv + fmaf(dc, sv, -ss * cv);
    const float cv_n = cv + fmaf(dc, cv,  ss * sv);
    sv = sv_n;
    cv = cv_n;
}

// Pure-FP32 direct single-site forward evaluator (used for cold near-singularity fallback).
__device__ __forceinline__ float eval_spatial_site_fwd_f32(
    const SpatialFwdAxisMeta& m,
    const SpatialAxisF32& ax,
    int j,
    int r_mod4
) {
    int dj = m.x_int - j;
    float wrap_sgn = 1.0f;
    if (dj < -ax.half_n) {
        dj += ax.n;
        wrap_sgn = -1.0f;
    } else if (dj > ax.half_n) {
        dj -= ax.n;
        wrap_sgn = -1.0f;
    }
    const float delta = static_cast<float>(dj) + m.x_frac;
    if (fabsf(delta) >= 0.15f) {
        const float phi = delta * ax.pi_inv_n;
        const float sv = wrap_sgn * fast_sin_halfpi_f32(phi);
        return select_mod4(m.N, r_mod4) * __frcp_rn(sv);
    }
    constexpr float kPiF = 3.14159265358979323846f;
    const float u = kPiF * delta;
    const float u2 = u * u;
    const float v2 = u2 * ax.inv_n2;
    const float B = 1.0f - v2 * (1.0f / 6.0f - v2 * (1.0f / 120.0f - v2 * (1.0f / 5040.0f)));
    const float A1 = 1.0f - u2 * (1.0f / 6.0f - u2 * (1.0f / 120.0f - u2 * (1.0f / 5040.0f)));
    const float A2 = u2 * (0.125f - u2 * (1.0f / 128.0f - u2 * (1.0f / 5120.0f - u2 * (1.0f / 294912.0f))));
    return wrap_sgn * fmaf(A1, m.sign_cs, A2 * m.sign_ss) * __frcp_rn(B);
}

// Fast-path recurrence evaluator for FP32_EXACT / WGMMA / TCGen05.
__device__ __forceinline__ float eval_spatial_site_fwd_rec_f32(
    const SpatialFwdAxisMeta& m,
    const SpatialAxisF32& ax,
    float rec_thresh,
    int j,
    int r_mod4,
    float sv
) {
    if (fabsf(sv) >= rec_thresh) {
        return select_mod4(m.N, r_mod4) * __frcp_rn(sv);
    }
    return eval_spatial_site_fwd_f32(m, ax, j, r_mod4);
}

// Ultra-low-register cold evaluator: reloads x_int/x_frac/sign_cs/sign_ss from L1 SoA only on < 0.5% cold hits!
__device__ __forceinline__ float eval_spatial_site_fwd_cold_f32(
    const float* __restrict__ meta_col,
    int64_t stride,
    int n,
    int half_n,
    float pi_inv_n,
    float inv_n2,
    int j,
    float N_j
) {
    const int32_t x_int = __float_as_int(meta_col[0 * stride]);
    const float x_frac = meta_col[1 * stride];
    int dj = x_int - j;
    float wrap_sgn = 1.0f;
    if (dj < -half_n) {
        dj += n;
        wrap_sgn = -1.0f;
    } else if (dj > half_n) {
        dj -= n;
        wrap_sgn = -1.0f;
    }
    const float delta = static_cast<float>(dj) + x_frac;
    if (fabsf(delta) >= 0.15f) {
        const float sv = wrap_sgn * fast_sin_halfpi_f32(delta * pi_inv_n);
        return N_j * __frcp_rn(sv);
    }
    const float sign_cs = meta_col[2 * stride];
    const float sign_ss = meta_col[3 * stride];
    constexpr float kPiF = 3.14159265358979323846f;
    const float u = kPiF * delta;
    const float u2 = u * u;
    const float v2 = u2 * inv_n2;
    const float B = 1.0f - v2 * (1.0f / 6.0f - v2 * (1.0f / 120.0f - v2 * (1.0f / 5040.0f)));
    const float A1 = 1.0f - u2 * (1.0f / 6.0f - u2 * (1.0f / 120.0f - u2 * (1.0f / 5040.0f)));
    const float A2 = u2 * (0.125f - u2 * (1.0f / 128.0f - u2 * (1.0f / 5120.0f - u2 * (1.0f / 294912.0f))));
    return wrap_sgn * fmaf(A1, sign_cs, A2 * sign_ss) * __frcp_rn(B);
}

__device__ __forceinline__ float eval_spatial_site_fwd_fast_f32(
    const float* __restrict__ meta_col,
    int64_t stride,
    bool is_b,
    const SpatialAxisF32& ax_o,
    const SpatialAxisF32& ax_i,
    float rec_thresh,
    int j,
    float N_j,
    float sv
) {
    if (fabsf(sv) >= rec_thresh) {
        return N_j * __frcp_rn(sv);
    }
    const int n = is_b ? ax_i.n : ax_o.n;
    const int half_n = is_b ? ax_i.half_n : ax_o.half_n;
    const float pi_inv_n = is_b ? ax_i.pi_inv_n : ax_o.pi_inv_n;
    const float inv_n2 = is_b ? ax_i.inv_n2 : ax_o.inv_n2;
    return eval_spatial_site_fwd_cold_f32(meta_col, stride, n, half_n, pi_inv_n, inv_n2, j, N_j);
}

// Pure-FP32 direct single-site value from compact 32B SMEM SpatialKMeta (cold branch only).
__device__ __forceinline__ float eval_spatial_site_k_cold_f32(
    const SpatialKMeta& m,
    int n,
    int half_n,
    float pi_inv_n,
    float inv_n2,
    int j,
    float N_j
) {
    int dj = m.x_int - j;
    float wrap_sgn = 1.0f;
    if (dj < -half_n) {
        dj += n;
        wrap_sgn = -1.0f;
    } else if (dj > half_n) {
        dj -= n;
        wrap_sgn = -1.0f;
    }
    const float delta = static_cast<float>(dj) + m.x_frac;
    if (fabsf(delta) >= 0.15f) {
        const float sv = wrap_sgn * fast_sin_halfpi_f32(delta * pi_inv_n);
        return N_j * __frcp_rn(sv);
    }
    constexpr float kPiF = 3.14159265358979323846f;
    const float u = kPiF * delta;
    const float u2 = u * u;
    const float v2 = u2 * inv_n2;
    const float B = 1.0f - v2 * (1.0f / 6.0f - v2 * (1.0f / 120.0f - v2 * (1.0f / 5040.0f)));
    const float A1 = 1.0f - u2 * (1.0f / 6.0f - u2 * (1.0f / 120.0f - u2 * (1.0f / 5040.0f)));
    const float A2 = u2 * (0.125f - u2 * (1.0f / 128.0f - u2 * (1.0f / 5120.0f - u2 * (1.0f / 294912.0f))));
    return wrap_sgn * fmaf(A1, m.sign_cs, A2 * m.sign_ss) * __frcp_rn(B);
}

__device__ __forceinline__ float eval_spatial_site_k_rec_f32(
    const SpatialKMeta& m,
    bool is_stage2,
    const SpatialAxisF32& ax_o,
    const SpatialAxisF32& ax_i,
    float rec_thresh,
    int j,
    float N_j,
    float sv
) {
    if (fabsf(sv) >= rec_thresh) {
        return N_j * __frcp_rn(sv);
    }
    const int n = is_stage2 ? ax_o.n : ax_i.n;
    const int half_n = is_stage2 ? ax_o.half_n : ax_i.half_n;
    const float pi_inv_n = is_stage2 ? ax_o.pi_inv_n : ax_i.pi_inv_n;
    const float inv_n2 = is_stage2 ? ax_o.inv_n2 : ax_i.inv_n2;
    return eval_spatial_site_k_cold_f32(m, n, half_n, pi_inv_n, inv_n2, j, N_j);
}

// Low-register Pure-FP32 direct single-site value + derivatives (cold near-singularity fallback).
// Sequential T1/dT1 then T2/dT2 evaluation cuts peak live temporaries from ~14 -> 6 regs!
__device__ __forceinline__ void eval_spatial_site_bwd_cold_f32(
    const SpatialBwdAxisMeta& m,
    int n,
    int half_n,
    float pi_inv_n,
    float inv_n2,
    float pi_inv_h,
    float pi_inv_nh,
    int j,
    int r_mod4,
    float& f_out,
    float& dfdc_out,
    float& dfds_out
) {
    constexpr float kPiF = 3.14159265358979323846f;
    int dj = m.x_int - j;
    float wrap_sgn = 1.0f;
    if (dj < -half_n) {
        dj += n;
        wrap_sgn = -1.0f;
    } else if (dj > half_n) {
        dj -= n;
        wrap_sgn = -1.0f;
    }
    const float delta = static_cast<float>(dj) + m.x_frac;
    if (fabsf(delta) >= 0.15f) {
        const float phi = delta * pi_inv_n;
        const float sv = wrap_sgn * fast_sin_halfpi_f32(phi);
        const float cv = wrap_sgn * fast_cos_halfpi_f32(phi);
        const float inv_sv = __frcp_rn(sv);
        const float f = m.N[r_mod4] * inv_sv;
        f_out = f;
        dfds_out = m.N_ds[r_mod4] * inv_sv;
        dfdc_out = fmaf(-f, pi_inv_nh * cv, m.dN[r_mod4]) * inv_sv;
        return;
    }
    const float u = kPiF * delta;
    const float u2 = u * u;
    const float v2 = u2 * inv_n2;
    const float B = 1.0f - v2 * (1.0f / 6.0f - v2 * (1.0f / 120.0f - v2 * (1.0f / 5040.0f)));
    const float invB = __frcp_rn(B);
    const float dB_invB =
        inv_n2 * u * (-1.0f / 3.0f + v2 * (1.0f / 30.0f - v2 * (1.0f / 840.0f))) * invB;
    const float w_cs = wrap_sgn * m.sign_cs;
    const float w_ss = wrap_sgn * m.sign_ss;

    // Term 1: T1 = A1 / B, dT1 = (dA1 - T1 * dB) / B
    const float A1 = 1.0f - u2 * (1.0f / 6.0f - u2 * (1.0f / 120.0f - u2 * (1.0f / 5040.0f)));
    const float dA1 = u * (-1.0f / 3.0f + u2 * (1.0f / 30.0f - u2 * (1.0f / 840.0f)));
    const float T1 = A1 * invB;
    const float dT1 = fmaf(-T1, dB_invB, dA1 * invB);
    const float f_acc = T1 * w_cs;
    const float ds_acc = -T1 * w_ss;
    const float dc_acc = dT1 * w_cs;

    // Term 2: T2 = A2 / B, dT2 = (dA2 - T2 * dB) / B
    const float A2 =
        u2 * (0.125f - u2 * (1.0f / 128.0f - u2 * (1.0f / 5120.0f - u2 * (1.0f / 294912.0f))));
    const float dA2 =
        u * (0.25f - u2 * (1.0f / 32.0f - u2 * (3.0f / 2560.0f - u2 * (1.0f / 36864.0f))));
    const float T2 = A2 * invB;
    const float dT2 = fmaf(-T2, dB_invB, dA2 * invB);
    f_out = fmaf(T2, w_ss, f_acc);
    dfds_out = fmaf(T2, w_cs, ds_acc);
    dfdc_out = fmaf(dT2, w_ss, dc_acc) * pi_inv_h;
}

__device__ __forceinline__ void eval_spatial_site_bwd_rec_f32(
    const SpatialBwdAxisMeta& m,
    bool is_stage2,
    const SpatialAxisF32& ax_o,
    const SpatialAxisF32& ax_i,
    float rec_thresh,
    int j,
    int r_mod4,
    float sv,
    float cv,
    float& f_out,
    float& dfdc_out,
    float& dfds_out
) {
    const float pi_inv_nh = is_stage2 ? ax_i.pi_inv_nh : ax_o.pi_inv_nh;
    if (fabsf(sv) >= rec_thresh) {
        const float inv_sv = __frcp_rn(sv);
        const float f = m.N[r_mod4] * inv_sv;
        f_out = f;
        dfds_out = m.N_ds[r_mod4] * inv_sv;
        dfdc_out = fmaf(-f, pi_inv_nh * cv, m.dN[r_mod4]) * inv_sv;
        return;
    }
    const int n = is_stage2 ? ax_i.n : ax_o.n;
    const int half_n = is_stage2 ? ax_i.half_n : ax_o.half_n;
    const float pi_inv_n = is_stage2 ? ax_i.pi_inv_n : ax_o.pi_inv_n;
    const float inv_n2 = is_stage2 ? ax_i.inv_n2 : ax_o.inv_n2;
    const float pi_inv_h = is_stage2 ? ax_i.pi_inv_h : ax_o.pi_inv_h;
    eval_spatial_site_bwd_cold_f32(
        m, n, half_n, pi_inv_n, inv_n2, pi_inv_h, pi_inv_nh, j, r_mod4, f_out, dfdc_out, dfds_out
    );
}

template <int BA>
__device__ __forceinline__ void load_spatial_k_meta_tile(
    const SpatialBwdMeta* __restrict__ meta,
    SpatialKMeta s_k[BA],
    int a_base,
    int atoms,
    bool is_stage2,
    int tid
) {
    if (tid < BA * 2) {
        const int al = tid >> 1;
        const int v_idx = tid & 1;
        const int ag = a_base + al;
        float4* dst = reinterpret_cast<float4*>(&s_k[al]);
        if (ag < atoms) {
            const SpatialBwdAxisMeta& src_ax = is_stage2 ? meta[ag].o : meta[ag].i;
            dst[v_idx] = reinterpret_cast<const float4*>(&src_ax)[v_idx];
        } else {
            dst[v_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// Single Horner init at j0 + compensated (dc1, s1) and (dc8, s8) rotations across N_TILES pairs
// with a SINGLE inline eval_spatial_site_bwd_rec_f32 call (0B stack, 0B register spills!).
template <int N_TILES>
__device__ __forceinline__ void reduce_spatial_atom_tiles_f32(
    const SpatialBwdAxisMeta& atom,
    bool is_stage2,
    const SpatialAxisF32& ax_o,
    const SpatialAxisF32& ax_i,
    float rec_thresh,
    int j0,
    const float u_e[N_TILES],
    const float u_o[N_TILES],
    float& acc_da,
    float& acc_dc,
    float& acc_ds
) {
    const int out_n = is_stage2 ? ax_i.n : ax_o.n;
    if (j0 >= out_n) return;
    const int r0 = j0 & 3;

    float sv_b, cv_b;
    spatial_init_sincos_scalar_f32(
        atom.x_int,
        atom.x_frac,
        out_n,
        is_stage2 ? ax_i.half_n : ax_o.half_n,
        is_stage2 ? ax_i.pi_inv_n : ax_o.pi_inv_n,
        j0,
        sv_b,
        cv_b
    );
    #pragma unroll 1
    for (int ns = 0; ns < N_TILES; ++ns) {
        float sv = sv_b;
        float cv = cv_b;
        #pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int j = j0 + ns * 8 + sub;
            if (j < out_n) {
                const float u_val =
                    sub ? select_tile<N_TILES>(u_o, ns) : select_tile<N_TILES>(u_e, ns);
                float f, dfc, dfs;
                eval_spatial_site_bwd_rec_f32(
                    atom, is_stage2, ax_o, ax_i, rec_thresh, j, r0 + sub, sv, cv, f, dfc, dfs
                );
                if (!is_stage2) acc_da = fmaf(f, u_val, acc_da);
                acc_dc = fmaf(dfc, u_val, acc_dc);
                acc_ds = fmaf(dfs, u_val, acc_ds);
            }
            if (sub == 0) {
                spatial_step_sincos_f32(
                    sv,
                    cv,
                    is_stage2 ? ax_i.dc_step : ax_o.dc_step,
                    is_stage2 ? ax_i.s_step : ax_o.s_step
                );
            }
        }
        if (ns + 1 < N_TILES) {
            spatial_step_sincos_f32(
                sv_b,
                cv_b,
                is_stage2 ? ax_i.dc8_step : ax_o.dc8_step,
                is_stage2 ? ax_i.s8_step : ax_o.s8_step
            );
        }
    }
}

// =============================================================================
// FP64 Reference Spatial Evaluators (for torch.float64 inputs only)
// =============================================================================

struct SpatialAxisF64 {
    int n;
    double inv_n_d;
    double inv_h_d;
    double pi_inv_n_d;
    double inv_n2;
    double pi_inv_h;
    double dc_step;
    double s_step;
};

inline SpatialAxisF64 make_spatial_axis_f64(int n) {
    SpatialAxisF64 st{};
    st.n = n;
    st.inv_n_d = 1.0 / static_cast<double>(n);
    st.inv_h_d = split_fourier_inv_speed(n);
    st.pi_inv_n_d = kPi * st.inv_n_d;
    st.inv_n2 = st.inv_n_d * st.inv_n_d;
    st.pi_inv_h = kPi * st.inv_h_d;
    const double s_half = std::sin(0.5 * st.pi_inv_n_d);
    st.dc_step = -2.0 * s_half * s_half;
    st.s_step = std::sin(st.pi_inv_n_d);
    return st;
}

struct SpatialAtomF64 {
    double x_base;
    double amp;
    double sign_q;
    double cs;
    double ss;
    double N[4];
    double N_ds[4];
    double dN[4];
};

__device__ __forceinline__ SpatialAtomF64 make_spatial_atom_f64(
    double amp, double c, double s, const SpatialAxisF64& st
) {
    SpatialAtomF64 a{};
    a.amp = amp;
    const double x0 = c * st.inv_h_d;
    const double q = rint(x0 * st.inv_n_d);
    a.x_base = x0 - q * static_cast<double>(st.n);
    a.sign_q = ((static_cast<int64_t>(q) & 1LL) != 0) ? -1.0 : 1.0;

    const double x_frac = a.x_base - 4.0 * rint(a.x_base * 0.25);
    double sx, cx, sxh, cxh;
    sincos(kPi * x_frac, &sx, &cx);
    sincos(0.5 * kPi * x_frac, &sxh, &cxh);
    sincos(s, &a.ss, &a.cs);

    const double cs_m_ss = a.cs - a.ss;
    const double m_ss_m_cs = -a.ss - a.cs;
    const double t1 = sx * cs_m_ss;
    const double t2_s = 2.0 * sxh * a.ss;
    const double t2_c = 2.0 * cxh * a.ss;
    a.N[0] = a.sign_q * ( t1 + t2_s);
    a.N[1] = a.sign_q * (-t1 - t2_c);
    a.N[2] = a.sign_q * ( t1 - t2_s);
    a.N[3] = a.sign_q * (-t1 + t2_c);

    const double ds1 = sx * m_ss_m_cs;
    const double ds2_s = 2.0 * sxh * a.cs;
    const double ds2_c = 2.0 * cxh * a.cs;
    a.N_ds[0] = a.sign_q * ( ds1 + ds2_s);
    a.N_ds[1] = a.sign_q * (-ds1 - ds2_c);
    a.N_ds[2] = a.sign_q * ( ds1 - ds2_s);
    a.N_ds[3] = a.sign_q * (-ds1 + ds2_c);

    const double dn1 = cx * cs_m_ss;
    const double sgn_pi = a.sign_q * kPi;
    a.dN[0] = sgn_pi * ( dn1 + cxh * a.ss);
    a.dN[1] = sgn_pi * (-dn1 + sxh * a.ss);
    a.dN[2] = sgn_pi * ( dn1 - cxh * a.ss);
    a.dN[3] = sgn_pi * (-dn1 - sxh * a.ss);
    return a;
}

__device__ __forceinline__ void eval_singularity_f64(
    const SpatialAtomF64& atom,
    const SpatialAxisF64& st,
    int j,
    double& f_out,
    double& dfdc_out,
    double& dfds_out
) {
    const double d = atom.x_base - static_cast<double>(j);
    const double m = rint(d * st.inv_n_d);
    const double delta = d - m * static_cast<double>(st.n);
    const double sign_tot = ((static_cast<int64_t>(m) & 1LL) != 0) ? -atom.sign_q : atom.sign_q;
    if (fabs(delta) < 0.01) {
        const double u = kPi * delta;
        const double u2 = u * u;
        const double v2 = u2 * st.inv_n2;
        const double B = 1.0 - v2 * (1.0 / 6.0 - v2 * (1.0 / 120.0 - v2 / 5040.0));
        const double dB = st.inv_n2 * u * (-1.0 / 3.0 + v2 * (1.0 / 30.0 - v2 / 840.0));
        const double A1 = 1.0 - u2 * (1.0 / 6.0 - u2 * (1.0 / 120.0 - u2 / 5040.0));
        const double dA1 = u * (-1.0 / 3.0 + u2 * (1.0 / 30.0 - u2 / 840.0));
        const double A2 = u2 * (0.125 - u2 * (1.0 / 128.0 - u2 * (1.0 / 5120.0 - u2 / 294912.0)));
        const double dA2 = u * (0.25 - u2 * (1.0 / 32.0 - u2 * (3.0 / 2560.0 - u2 / 36864.0)));
        const double invB = 1.0 / B;
        const double invB2 = invB * invB;
        const double T1 = A1 * invB;
        const double T2 = A2 * invB;
        const double dT1 = (dA1 * B - A1 * dB) * invB2;
        const double dT2 = (dA2 * B - A2 * dB) * invB2;
        f_out = sign_tot * (T1 * atom.cs + T2 * atom.ss);
        dfds_out = sign_tot * (-T1 * atom.ss + T2 * atom.cs);
        dfdc_out = sign_tot * (dT1 * atom.cs + dT2 * atom.ss) * st.pi_inv_h;
        return;
    }
    const double u = kPi * delta;
    const double v = u * st.inv_n_d;
    double su, cu, suh, cuh, sv, cv;
    sincos(u, &su, &cu);
    sincos(0.5 * u, &suh, &cuh);
    sincos(v, &sv, &cv);
    const double invD = 1.0 / (static_cast<double>(st.n) * sv);
    const double N = su * (atom.cs - atom.ss) + 2.0 * suh * atom.ss;
    const double N_ds = su * (-atom.ss - atom.cs) + 2.0 * suh * atom.cs;
    const double dN = kPi * (cu * (atom.cs - atom.ss) + cuh * atom.ss);
    const double f = sign_tot * N * invD;
    f_out = f;
    dfds_out = sign_tot * N_ds * invD;
    dfdc_out = (sign_tot * dN - f * (kPi * cv)) * invD * st.inv_h_d;
}

__device__ __forceinline__ void eval_spatial_quad_f64(
    const SpatialAtomF64& atom,
    const SpatialAxisF64& st,
    int j0,
    double scale,
    double out4[4]
) {
    if (j0 >= st.n) {
        out4[0] = out4[1] = out4[2] = out4[3] = 0.0;
        return;
    }
    double sv, cv;
    sincos(st.pi_inv_n_d * (atom.x_base - static_cast<double>(j0)), &sv, &cv);
    #pragma unroll
    for (int jt = 0; jt < 4; ++jt) {
        const int j = j0 + jt;
        if (j < st.n) {
            const double D = static_cast<double>(st.n) * sv;
            double f, dummy1, dummy2;
            if (fabs(D) >= 2.2) f = atom.N[jt] / D;
            else eval_singularity_f64(atom, st, j, f, dummy1, dummy2);
            out4[jt] = scale * f;
        } else {
            out4[jt] = 0.0;
        }
        if (jt < 3) {
            const double sv_n = sv + fma(st.dc_step, sv, -st.s_step * cv);
            const double cv_n = cv + fma(st.dc_step, cv, st.s_step * sv);
            sv = sv_n; cv = cv_n;
        }
    }
}

__device__ __forceinline__ void eval_spatial_quad_bwd_f64(
    const SpatialAtomF64& atom,
    const SpatialAxisF64& st,
    int j0,
    double f4[4],
    double dfc4[4],
    double dfs4[4]
) {
    double sv, cv;
    sincos(st.pi_inv_n_d * (atom.x_base - static_cast<double>(j0)), &sv, &cv);
    #pragma unroll
    for (int jt = 0; jt < 4; ++jt) {
        const int j = j0 + jt;
        if (j < st.n) {
            const double D = static_cast<double>(st.n) * sv;
            if (fabs(D) >= 2.2) {
                const double invD = 1.0 / D;
                const double f = atom.N[jt] * invD;
                f4[jt] = f;
                dfs4[jt] = atom.N_ds[jt] * invD;
                dfc4[jt] = (atom.dN[jt] - f * (kPi * cv)) * invD * st.inv_h_d;
            } else {
                eval_singularity_f64(atom, st, j, f4[jt], dfc4[jt], dfs4[jt]);
            }
        } else {
            f4[jt] = dfc4[jt] = dfs4[jt] = 0.0;
        }
        if (jt < 3) {
            const double sv_n = sv + fma(st.dc_step, sv, -st.s_step * cv);
            const double cv_n = cv + fma(st.dc_step, cv, st.s_step * sv);
            sv = sv_n; cv = cv_n;
        }
    }
}

// =============================================================================
// FORWARD KERNEL 1A: FP32_EXACT Zero-FP64 Zero-sincosf Spatial GEMM
// Coalesced SoA loads + 8-step compensated recurrence -> 2 barriers/K-tile!
// =============================================================================

template <int BM, int BN, int BK, int TM, int TN>
__global__ __launch_bounds__((BM / TM) * (BN / TN), (BM == 64 && BN == 64) ? 4 : 8)
void spatial_direct_fwd_exact_f32_kernel(
    SpatialFwdMetaSoA meta,
    float* __restrict__ w_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 && BN == 32) || (BM == 64 && BN == 64), "exact f32 supports 32x32 or 64x64");
    static_assert(BK == 16 && TM == 4 && TN == 4, "fixed BK=16, TM=4, TN=4");
    constexpr int THREADS_N = BN / TN;

    const int no = ax_o.n;
    const int ni = ax_i.n;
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
                const int s_grp = tid >> 4;
                const int ag = a0 + a_loc;
                const int j_base = row_block + s_grp * 8;
                if (ag < a_end && j_base < no) {
                    const SpatialFwdAxisMeta mo = meta.load_axis(0, ag);
                    float sv, cv;
                    spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, j_base, sv, cv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int j = j_base + k;
                        sA[a_loc][s_grp * 8 + k] =
                            (j < no)
                                ? eval_spatial_site_fwd_rec_f32(
                                      mo, ax_o, ax_o.rec_thresh_exact, j, k & 3, sv
                                  )
                                : 0.0f;
                        if (k < 7) spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sA[a_loc][s_grp * 8 + k] = 0.0f;
                }
            } else {
                const int t2 = tid - 128;
                const int a_loc = t2 & 15;
                const int s_grp = t2 >> 4;
                const int ag = a0 + a_loc;
                const int j_base = col_block + s_grp * 8;
                if (ag < a_end && j_base < ni) {
                    const SpatialFwdAxisMeta mi = meta.load_axis(8, ag);
                    float sv, cv;
                    spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, j_base, sv, cv);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int j = j_base + k;
                        sB[a_loc][s_grp * 8 + k] =
                            (j < ni)
                                ? eval_spatial_site_fwd_rec_f32(
                                      mi, ax_i, ax_i.rec_thresh_exact, j, k & 3, sv
                                  )
                                : 0.0f;
                        if (k < 7) spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) sB[a_loc][s_grp * 8 + k] = 0.0f;
                }
            }
        } else {
            const int a_loc = tid & 15;
            const int s_grp = tid >> 4;
            const int ag = a0 + a_loc;
            const int jo_base = row_block + s_grp * 8;
            const int ji_base = col_block + s_grp * 8;
            if (ag < a_end && jo_base < no) {
                const SpatialFwdAxisMeta mo = meta.load_axis(0, ag);
                float sv, cv;
                spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, jo_base, sv, cv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int j = jo_base + k;
                    sA[a_loc][s_grp * 8 + k] =
                        (j < no)
                            ? eval_spatial_site_fwd_rec_f32(
                                  mo, ax_o, ax_o.rec_thresh_exact, j, k & 3, sv
                              )
                            : 0.0f;
                    if (k < 7) spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) sA[a_loc][s_grp * 8 + k] = 0.0f;
            }
            if (ag < a_end && ji_base < ni) {
                const SpatialFwdAxisMeta mi = meta.load_axis(8, ag);
                float sv, cv;
                spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, ji_base, sv, cv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int j = ji_base + k;
                    sB[a_loc][s_grp * 8 + k] =
                        (j < ni)
                            ? eval_spatial_site_fwd_rec_f32(
                                  mi, ax_i, ax_i.rec_thresh_exact, j, k & 3, sv
                              )
                            : 0.0f;
                    if (k < 7) spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) sB[a_loc][s_grp * 8 + k] = 0.0f;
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
                if (ci < ni) w_slice[static_cast<int64_t>(ro) * ni + ci] = acc[i][j];
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 1B: FP64 Reference Tiled Spatial GEMM
// =============================================================================

template <int BM, int BN, int BK, int TM, int TN>
__global__ void spatial_direct_fwd_exact_f64_kernel(
    const double* __restrict__ p,
    double* __restrict__ w_out,
    int atoms,
    SpatialAxisF64 step_o,
    SpatialAxisF64 step_i,
    int grid_m,
    int grid_n,
    int split_k
) {
    constexpr int THREADS_M = BM / TM;
    constexpr int THREADS_N = BN / TN;
    constexpr int NUM_THREADS = THREADS_M * THREADS_N;
    constexpr int THREADS_PER_ATOM = NUM_THREADS / BK;
    constexpr int QUADS_PER_THREAD_M = (BM / 4) / THREADS_PER_ATOM;
    constexpr int QUADS_PER_THREAD_N = (BN / 4) / THREADS_PER_ATOM;

    const int no = step_o.n;
    const int ni = step_i.n;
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
    const int q_grp = tid % THREADS_PER_ATOM;

    __shared__ SpatialAtomF64 s_ao[BK];
    __shared__ SpatialAtomF64 s_ai[BK];
    alignas(16) __shared__ double sA[BK][BM + 4];
    alignas(16) __shared__ double sB[BK][BN + 4];

    double acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0;
    }

    for (int a0 = a_start; a0 < a_end; a0 += BK) {
        if (tid < BK) {
            const int ag = a0 + tid;
            if (ag < a_end) {
                const double* rp = &p[static_cast<int64_t>(ag) * 5];
                s_ao[tid] = make_spatial_atom_f64(rp[0], rp[1], rp[2], step_o);
            }
        } else if (tid < 2 * BK) {
            const int al = tid - BK;
            const int ag = a0 + al;
            if (ag < a_end) {
                const double* rp = &p[static_cast<int64_t>(ag) * 5];
                s_ai[al] = make_spatial_atom_f64(1.0, rp[3], rp[4], step_i);
            }
        }
        __syncthreads();

        if (a0 + a_loc < a_end) {
            const SpatialAtomF64 ao = s_ao[a_loc];
            #pragma unroll
            for (int dq = 0; dq < QUADS_PER_THREAD_M; ++dq) {
                const int rl = (q_grp * QUADS_PER_THREAD_M + dq) * 4;
                double vals[4];
                eval_spatial_quad_f64(ao, step_o, row_block + rl, ao.amp, vals);
                #pragma unroll
                for (int k = 0; k < 4; ++k) sA[a_loc][rl + k] = vals[k];
            }
            const SpatialAtomF64 ai = s_ai[a_loc];
            #pragma unroll
            for (int dq = 0; dq < QUADS_PER_THREAD_N; ++dq) {
                const int cl = (q_grp * QUADS_PER_THREAD_N + dq) * 4;
                double vals[4];
                eval_spatial_quad_f64(ai, step_i, col_block + cl, 1.0, vals);
                #pragma unroll
                for (int k = 0; k < 4; ++k) sB[a_loc][cl + k] = vals[k];
            }
        } else {
            #pragma unroll
            for (int dq = 0; dq < QUADS_PER_THREAD_M; ++dq) {
                const int rl = (q_grp * QUADS_PER_THREAD_M + dq) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) sA[a_loc][rl + k] = 0.0;
            }
            #pragma unroll
            for (int dq = 0; dq < QUADS_PER_THREAD_N; ++dq) {
                const int cl = (q_grp * QUADS_PER_THREAD_N + dq) * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) sB[a_loc][cl + k] = 0.0;
            }
        }
        __syncthreads();

        const int k_lim = (a0 + BK <= a_end) ? BK : (a_end - a0);
        for (int k = 0; k < k_lim; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                const double av = sA[k][r_off + i];
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fma(av, sB[k][c_off + j], acc[i][j]);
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
// FORWARD KERNEL 2: TF32 Tensor Core Zero-FP64 Zero-sincosf Spatial GEMM
// Supports ALL 4 tile shapes: 32x32, 32x64, 64x32, 64x64 (<= 64 regs on mma.sync!)
// =============================================================================

template <int BM, int BN>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? ArchTraits::kFwd64MinBlocks : 8)
void spatial_direct_fwd_tf32_kernel(
    SpatialFwdMetaSoA meta,
    float* __restrict__ w_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64), "TF32 supports 32/64 x 32/64");
    constexpr int BK = 16;
    constexpr int QUADS_M = BM / 16;  // 2 or 4
    constexpr int QUADS_N = BN / 16;  // 2 or 4

    const int no = ax_o.n;
    const int ni = ax_i.n;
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
                const int s_grp = tid >> 4;
                const int j_base = row_block + s_grp * 16;
                if (valid_atom && j_base < no) {
                    const SpatialFwdAxisMeta mo = meta.load_axis(0, ag);
                    float sv, cv;
                    spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, j_base, sv, cv);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const int r = s_grp * 16 + k;
                        const int j = j_base + k;
                        const float v = (j < no)
                                            ? eval_spatial_site_fwd_rec_f32(
                                                  mo, ax_o, ax_o.rec_thresh_low, j, k & 3, sv
                                              )
                                            : 0.0f;
                        sA_wg[r >> 3][k_blk][r & 7][k_in] = tf32_from_float(v);
                        if (k < 15) spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const int r = s_grp * 16 + k;
                        sA_wg[r >> 3][k_blk][r & 7][k_in] = 0u;
                    }
                }
            } else {
                const int s_grp = (tid - 64) >> 4;
                const int j_base = col_block + s_grp * 16;
                if (valid_atom && j_base < ni) {
                    const SpatialFwdAxisMeta mi = meta.load_axis(8, ag);
                    float sv, cv;
                    spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, j_base, sv, cv);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const int c = s_grp * 16 + k;
                        const int j = j_base + k;
                        const float v = (j < ni)
                                            ? eval_spatial_site_fwd_rec_f32(
                                                  mi, ax_i, ax_i.rec_thresh_low, j, k & 3, sv
                                              )
                                            : 0.0f;
                        sB_wg[c >> 3][k_blk][c & 7][k_in] = tf32_from_float(v);
                        if (k < 15) spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const int c = s_grp * 16 + k;
                        sB_wg[c >> 3][k_blk][c & 7][k_in] = 0u;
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
    const int s_grp = (tid & 63) >> 4;
    const int n_quads = is_b ? QUADS_N : QUADS_M;
    const int row_loc_base = s_grp * (n_quads * 4);
    const int j_base = (is_b ? (bn_idx * BN) : (bm_idx * BM)) + row_loc_base;
    const int dim_lim = is_b ? ni : no;
    const float ax_dc = is_b ? ax_i.dc_step : ax_o.dc_step;
    const float ax_ss = is_b ? ax_i.s_step : ax_o.s_step;
    const float ax_thresh = is_b ? ax_i.rec_thresh_low : ax_o.rec_thresh_low;
    uint32_t* s_dst_base = (is_b ? &sB[0][0] : &sA[0][0]) + row_loc_base * STRIDE + a_loc;
    const float* meta_cur =
        meta.data + static_cast<int64_t>(is_b ? 8 : 0) * meta.stride + a_start + a_loc;

    for (int a0 = a_start; a0 < a_end; a0 += BK, meta_cur += BK) {
        const bool active = ((a0 + a_loc) < a_end) && (j_base < dim_lim);
        float sv = 0.0f, cv = 1.0f;
        float N0 = 0.0f, N1 = 0.0f, N2 = 0.0f, N3 = 0.0f;
        if (active) {
            const int32_t x_int = __float_as_int(meta_cur[0 * meta.stride]);
            const float x_frac = meta_cur[1 * meta.stride];
            if (is_b) {
                spatial_init_sincos_f32(x_int, x_frac, ax_i, j_base, sv, cv);
            } else {
                spatial_init_sincos_f32(x_int, x_frac, ax_o, j_base, sv, cv);
            }
            N0 = meta_cur[4 * meta.stride];
            N1 = meta_cur[5 * meta.stride];
            N2 = meta_cur[6 * meta.stride];
            N3 = meta_cur[7 * meta.stride];
        }
        #pragma unroll 1
        for (int q = 0; q < n_quads; ++q) {
            const int j_q = j_base + q * 4;
            uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            if (active && j_q < dim_lim) {
                u0 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 0, N0, sv
                ));
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                u1 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 1, N1, sv
                ));
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                u2 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 2, N2, sv
                ));
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                u3 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 3, N3, sv
                ));
                if (q + 1 < n_quads) {
                    spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                }
            }
            s_dst_base[(q * 4 + 0) * STRIDE] = u0;
            s_dst_base[(q * 4 + 1) * STRIDE] = u1;
            s_dst_base[(q * 4 + 2) * STRIDE] = u2;
            s_dst_base[(q * 4 + 3) * STRIDE] = u3;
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
// FORWARD KERNEL 3: BF16 Tensor Core Zero-FP64 Zero-sincosf Spatial GEMM
// Supports ALL 4 tile shapes (32x32, 32x64, 64x32, 64x64), direct FP32 or BF16
// output epilogue (OutT), and <= 64 regs on mma.sync (8 blocks/SM occupancy)!
// =============================================================================

template <int BM, int BN, typename OutT>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? ArchTraits::kFwd64MinBlocks : 8)
void spatial_direct_fwd_bf16_kernel(
    SpatialFwdMetaSoA meta,
    OutT* __restrict__ w_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64), "BF16 supports 32/64 x 32/64");
    constexpr int BK = 16;
    constexpr int QUADS_M = BM / 16;  // 2 or 4
    constexpr int QUADS_N = BN / 16;  // 2 or 4

    const int no = ax_o.n;
    const int ni = ax_i.n;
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
                const int s_grp = tid >> 4;
                const int j_base = row_block + s_grp * 16;
                const bool active = valid_atom && (j_base < no);
                SpatialFwdAxisMeta mo{};
                float sv = 0.0f, cv = 1.0f;
                if (active) {
                    mo = meta.load_axis(0, ag);
                    spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, j_base, sv, cv);
                }
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int r = s_grp * 16 + dp * 2;
                    const int j = j_base + dp * 2;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (active) {
                        if (j < no) {
                            v0 = eval_spatial_site_fwd_rec_f32(
                                mo, ax_o, ax_o.rec_thresh_low, j, (dp * 2) & 3, sv
                            );
                        }
                        spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                        if (j + 1 < no) {
                            v1 = eval_spatial_site_fwd_rec_f32(
                                mo, ax_o, ax_o.rec_thresh_low, j + 1, (dp * 2 + 1) & 3, sv
                            );
                        }
                        if (dp < 7) spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                    }
                    const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    const int r_dst = r + lane_odd;
                    sA_wg[r_dst >> 3][k_blk][r_dst & 7][k_in_u32] = packed;
                }
            } else {
                const int s_grp = (tid - 64) >> 4;
                const int j_base = col_block + s_grp * 16;
                const bool active = valid_atom && (j_base < ni);
                SpatialFwdAxisMeta mi{};
                float sv = 0.0f, cv = 1.0f;
                if (active) {
                    mi = meta.load_axis(8, ag);
                    spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, j_base, sv, cv);
                }
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int c = s_grp * 16 + dp * 2;
                    const int j = j_base + dp * 2;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (active) {
                        if (j < ni) {
                            v0 = eval_spatial_site_fwd_rec_f32(
                                mi, ax_i, ax_i.rec_thresh_low, j, (dp * 2) & 3, sv
                            );
                        }
                        spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                        if (j + 1 < ni) {
                            v1 = eval_spatial_site_fwd_rec_f32(
                                mi, ax_i, ax_i.rec_thresh_low, j + 1, (dp * 2 + 1) & 3, sv
                            );
                        }
                        if (dp < 7) spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                    }
                    const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    const int c_dst = c + lane_odd;
                    sB_wg[c_dst >> 3][k_blk][c_dst & 7][k_in_u32] = packed;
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
    const int s_grp = (tid & 63) >> 4;
    const int n_quads = is_b ? QUADS_N : QUADS_M;
    const int row_loc_base = s_grp * (n_quads * 4);
    const int j_base = (is_b ? (bn_idx * BN) : (bm_idx * BM)) + row_loc_base;
    const int dim_lim = is_b ? ni : no;
    const float ax_dc = is_b ? ax_i.dc_step : ax_o.dc_step;
    const float ax_ss = is_b ? ax_i.s_step : ax_o.s_step;
    const float ax_thresh = is_b ? ax_i.rec_thresh_low : ax_o.rec_thresh_low;
    uint32_t* s_dst_base =
        (is_b ? &sB[0][0] : &sA[0][0]) + (row_loc_base + lane_odd) * STRIDE_U32 + (a_loc >> 1);
    const float* meta_cur =
        meta.data + static_cast<int64_t>(is_b ? 8 : 0) * meta.stride + a_start + a_loc;

    for (int a0 = a_start; a0 < a_end; a0 += BK, meta_cur += BK) {
        const bool active = ((a0 + a_loc) < a_end) && (j_base < dim_lim);
        float sv = 0.0f, cv = 1.0f;
        float N0 = 0.0f, N1 = 0.0f, N2 = 0.0f, N3 = 0.0f;
        if (active) {
            const int32_t x_int = __float_as_int(meta_cur[0 * meta.stride]);
            const float x_frac = meta_cur[1 * meta.stride];
            if (is_b) {
                spatial_init_sincos_f32(x_int, x_frac, ax_i, j_base, sv, cv);
            } else {
                spatial_init_sincos_f32(x_int, x_frac, ax_o, j_base, sv, cv);
            }
            N0 = meta_cur[4 * meta.stride];
            N1 = meta_cur[5 * meta.stride];
            N2 = meta_cur[6 * meta.stride];
            N3 = meta_cur[7 * meta.stride];
        }
        #pragma unroll 1
        for (int q = 0; q < n_quads; ++q) {
            const int j_q = j_base + q * 4;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (active && j_q < dim_lim) {
                v0 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 0, N0, sv
                );
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                v1 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 1, N1, sv
                );
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                v2 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 2, N2, sv
                );
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                v3 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, meta.stride, is_b, ax_o, ax_i, ax_thresh, j_q + 3, N3, sv
                );
                if (q + 1 < n_quads) {
                    spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                }
            }
            s_dst_base[(q * 4 + 0) * STRIDE_U32] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
            s_dst_base[(q * 4 + 2) * STRIDE_U32] = shfl_pack_bf16_pair_row(v2, v3, lane_odd);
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
// FORWARD KERNEL 4: Datacenter Blackwell sm_100a TCGen05 / TMEM Spatial GEMM
// ZERO FP64, ZERO sincosf, ZERO s_meta SMEM; BM = 128, BN = 64, BK = 16
// Supports direct FP32 or BF16 output epilogue (OutT) via STG.128 / STG.64!
// =============================================================================

template <bool USE_BF16, typename OutT = float>
__global__ __launch_bounds__(128, 4) void spatial_direct_fwd_tcgen05_kernel(
    SpatialFwdMetaSoA meta,
    OutT* __restrict__ w_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int grid_m,
    int grid_n,
    int split_k
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 16;

    const int no = ax_o.n;
    const int ni = ax_i.n;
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
    const int s_grp = tid >> 4;
    const int k_blk = USE_BF16 ? (a_loc >> 3) : (a_loc >> 2);
    const int k_in = USE_BF16 ? ((a_loc >> 1) & 3) : (a_loc & 3);
    const int jo_base = row_block + s_grp * 16;
    const int ji_base = col_block + s_grp * 8;

    for (int a0 = a_start; a0 < a_end; a0 += BK) {
        const int ag = a0 + a_loc;
        const bool valid_atom = ag < a_end;
        const bool active_o = valid_atom && (jo_base < no);
        const bool active_i = valid_atom && (ji_base < ni);
        SpatialFwdAxisMeta mo{};
        SpatialFwdAxisMeta mi{};
        float svo = 0.0f, cvo = 1.0f;
        float svi = 0.0f, cvi = 1.0f;
        if (active_o) {
            mo = meta.load_axis(0, ag);
            spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, jo_base, svo, cvo);
        }
        if (active_i) {
            mi = meta.load_axis(8, ag);
            spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, ji_base, svi, cvi);
        }
        #pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
            const int r = s_grp * 16 + dp * 2;
            const int j = jo_base + dp * 2;
            float v0 = 0.0f, v1 = 0.0f;
            if (active_o) {
                if (j < no) {
                    v0 = eval_spatial_site_fwd_rec_f32(
                        mo, ax_o, ax_o.rec_thresh_low, j, (dp * 2) & 3, svo
                    );
                }
                spatial_step_sincos_f32(svo, cvo, ax_o.dc_step, ax_o.s_step);
                if (j + 1 < no) {
                    v1 = eval_spatial_site_fwd_rec_f32(
                        mo, ax_o, ax_o.rec_thresh_low, j + 1, (dp * 2 + 1) & 3, svo
                    );
                }
                if (dp < 7) spatial_step_sincos_f32(svo, cvo, ax_o.dc_step, ax_o.s_step);
            }
            if constexpr (USE_BF16) {
                const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                const int r_dst = r + lane_odd;
                sA_tc[r_dst >> 3][k_blk][r_dst & 7][k_in] = packed;
            } else {
                sA_tc[r >> 3][k_blk][r & 7][k_in] = tf32_from_float(v0);
                sA_tc[(r + 1) >> 3][k_blk][(r + 1) & 7][k_in] = tf32_from_float(v1);
            }
        }
        #pragma unroll
        for (int dp = 0; dp < 4; ++dp) {
            const int c = s_grp * 8 + dp * 2;
            const int j = ji_base + dp * 2;
            float v0 = 0.0f, v1 = 0.0f;
            if (active_i) {
                if (j < ni) {
                    v0 = eval_spatial_site_fwd_rec_f32(
                        mi, ax_i, ax_i.rec_thresh_low, j, (dp * 2) & 3, svi
                    );
                }
                spatial_step_sincos_f32(svi, cvi, ax_i.dc_step, ax_i.s_step);
                if (j + 1 < ni) {
                    v1 = eval_spatial_site_fwd_rec_f32(
                        mi, ax_i, ax_i.rec_thresh_low, j + 1, (dp * 2 + 1) & 3, svi
                    );
                }
                if (dp < 3) spatial_step_sincos_f32(svi, cvi, ax_i.dc_step, ax_i.s_step);
            }
            if constexpr (USE_BF16) {
                const uint32_t packed = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                const int c_dst = c + lane_odd;
                sB_tc[c_dst >> 3][k_blk][c_dst & 7][k_in] = packed;
            } else {
                sB_tc[c >> 3][k_blk][c & 7][k_in] = tf32_from_float(v0);
                sB_tc[(c + 1) >> 3][k_blk][(c + 1) & 7][k_in] = tf32_from_float(v1);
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
                const int s_grp = tid >> 4;
                const int j_base = r_blk + s_grp * 16;
                const bool active = valid_atom && (j_base < no);
                SpatialFwdAxisMeta mo{};
                float sv = 0.0f, cv = 1.0f;
                if (active) {
                    mo = meta.load_axis(0, ag);
                    spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, j_base, sv, cv);
                }
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int r = s_grp * 16 + dp * 2;
                    const int j = j_base + dp * 2;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (active) {
                        if (j < no) {
                            v0 = eval_spatial_site_fwd_rec_f32(
                                mo, ax_o, ax_o.rec_thresh_low, j, (dp * 2) & 3, sv
                            );
                        }
                        spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                        if (j + 1 < no) {
                            v1 = eval_spatial_site_fwd_rec_f32(
                                mo, ax_o, ax_o.rec_thresh_low, j + 1, (dp * 2 + 1) & 3, sv
                            );
                        }
                        if (dp < 7) spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                    }
                    if constexpr (USE_BF16) {
                        sA_fb[r + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    } else {
                        sA_fb[r][a_loc] = tf32_from_float(v0);
                        sA_fb[r + 1][a_loc] = tf32_from_float(v1);
                    }
                }
            } else {
                const int s_grp = (tid - 64) >> 4;
                const int j_base = col_block + s_grp * 16;
                const bool active = valid_atom && (j_base < ni);
                SpatialFwdAxisMeta mi{};
                float sv = 0.0f, cv = 1.0f;
                if (active) {
                    mi = meta.load_axis(8, ag);
                    spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, j_base, sv, cv);
                }
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int c = s_grp * 16 + dp * 2;
                    const int j = j_base + dp * 2;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (active) {
                        if (j < ni) {
                            v0 = eval_spatial_site_fwd_rec_f32(
                                mi, ax_i, ax_i.rec_thresh_low, j, (dp * 2) & 3, sv
                            );
                        }
                        spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                        if (j + 1 < ni) {
                            v1 = eval_spatial_site_fwd_rec_f32(
                                mi, ax_i, ax_i.rec_thresh_low, j + 1, (dp * 2 + 1) & 3, sv
                            );
                        }
                        if (dp < 7) spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                    }
                    if constexpr (USE_BF16) {
                        sB_fb[c + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
                    } else {
                        sB_fb[c][a_loc] = tf32_from_float(v0);
                        sB_fb[c + 1][a_loc] = tf32_from_float(v1);
                    }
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
// BACKWARD KERNEL 1A: FP32_EXACT Zero-FP64 Zero-sincosf Zero-Atomic Backward
// BOUT = 64 (128 threads), 0B stack / 0B register spills, compact 32B s_k SMEM,
// direct dw -> sDW write before sF build, zero SpatialAxisF32& refs!
// =============================================================================

__global__ __launch_bounds__(128, 4) void spatial_direct_bwd_exact_f32_kernel(
    const float* __restrict__ p,
    const SpatialBwdMeta* __restrict__ meta,
    const float* __restrict__ dw,
    float* __restrict__ grad_p_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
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
    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int out_dim = is_stage2 ? ni : no;
    const int k_dim = is_stage2 ? no : ni;
    const int num_out_tiles = (out_dim + BOUT - 1) / BOUT;

    // Fast deterministic zero-store early exit for rectangular Split-T idle slices.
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
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u);

    __shared__ SpatialKMeta s_k[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ float sF[BA][BK + 1];
    alignas(16) __shared__ float sDW[BOUT][BK + 1];

    load_spatial_k_meta_tile<BA>(meta, s_k, a_base, atoms, is_stage2, tid);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms) ? p[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    float acc_da = 0.0f, acc_dc = 0.0f, acc_ds = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            // 1. Write dw directly into sDW BEFORE sF build (zero live dw_buf regs across sF!).
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                const int rg0 = out_base + r_base;
                const float4 v0 = (cg < ni && rg0 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg0) * ni + cg]
                                        )
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sDW[r_base][q_vec * 4 + 0] = v0.x;
                sDW[r_base][q_vec * 4 + 1] = v0.y;
                sDW[r_base][q_vec * 4 + 2] = v0.z;
                sDW[r_base][q_vec * 4 + 3] = v0.w;

                const int rg1 = rg0 + 32;
                const float4 v1 = (cg < ni && rg1 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg1) * ni + cg]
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
                const float* row_ptr = dw + static_cast<int64_t>(out_base + r_init) * ni + cg;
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
                const float* col_ptr = dw + static_cast<int64_t>(k0 + r_init) * ni + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    sDW[c_loc][r_init + it * 2] =
                        (rg < no && cg < ni) ? col_ptr[static_cast<int64_t>(it * 2) * ni] : 0.0f;
                }
            }

            // 2. 64 threads fill sF[16][16] via 4-step recurrence (zero SpatialAxisF32& refs!).
            if (tid < 64) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int k_loc0 = q * 4;
                const int j_base = k0 + k_loc0;
                if ((a_base + al) < atoms && j_base < k_dim) {
                    const SpatialKMeta& mk = s_k[al];
                    const int k_half_n = is_stage2 ? ax_o.half_n : ax_i.half_n;
                    const float k_pi_inv_n = is_stage2 ? ax_o.pi_inv_n : ax_i.pi_inv_n;
                    const float k_dc = is_stage2 ? ax_o.dc_step : ax_i.dc_step;
                    const float k_ss = is_stage2 ? ax_o.s_step : ax_i.s_step;
                    const float k_thresh =
                        is_stage2 ? ax_o.rec_thresh_exact : ax_i.rec_thresh_exact;
                    float sv, cv;
                    spatial_init_sincos_scalar_f32(
                        mk.x_int, mk.x_frac, k_dim, k_half_n, k_pi_inv_n, j_base, sv, cv
                    );
                    sF[al][k_loc0 + 0] = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 0, mk.N[0], sv
                    );
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    sF[al][k_loc0 + 1] = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 1, mk.N[1], sv
                    );
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    sF[al][k_loc0 + 2] = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 2, mk.N[2], sv
                    );
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    sF[al][k_loc0 + 3] = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 3, mk.N[3], sv
                    );
                } else {
                    sF[al][k_loc0 + 0] = 0.0f;
                    sF[al][k_loc0 + 1] = 0.0f;
                    sF[al][k_loc0 + 2] = 0.0f;
                    sF[al][k_loc0 + 3] = 0.0f;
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

        const int a_glob = a_base + ty;
        if (a_glob < atoms) {
            const int j0 = out_base + tx * 8;
            if (j0 < out_dim) {
                const SpatialBwdAxisMeta& mo_ty = is_stage2 ? meta[a_glob].i : meta[a_glob].o;
                const float out_thresh =
                    is_stage2 ? ax_i.rec_thresh_exact : ax_o.rec_thresh_exact;
                float sv, cv;
                spatial_init_sincos_scalar_f32(
                    mo_ty.x_int,
                    mo_ty.x_frac,
                    out_dim,
                    is_stage2 ? ax_i.half_n : ax_o.half_n,
                    is_stage2 ? ax_i.pi_inv_n : ax_o.pi_inv_n,
                    j0,
                    sv,
                    cv
                );
                #pragma unroll 1
                for (int q = 0; q < 8; ++q) {
                    const int j = j0 + q;
                    if (j < out_dim) {
                        const float uq = select_mod8(u, q);
                        float f, dfc, dfs;
                        eval_spatial_site_bwd_rec_f32(
                            mo_ty, is_stage2, ax_o, ax_i, out_thresh, j, q & 3, sv, cv, f, dfc, dfs
                        );
                        if (!is_stage2) acc_da = fmaf(f, uq, acc_da);
                        acc_dc = fmaf(dfc, uq, acc_dc);
                        acc_ds = fmaf(dfs, uq, acc_ds);
                    }
                    if (q < 7) {
                        spatial_step_sincos_f32(
                            sv,
                            cv,
                            is_stage2 ? ax_i.dc_step : ax_o.dc_step,
                            is_stage2 ? ax_i.s_step : ax_o.s_step
                        );
                    }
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
        float* row_out = &grad_p_out[(static_cast<int64_t>(slice_id) * atoms + a_glob) * 5];
        const float amp = s_amp[ty];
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
// BACKWARD KERNEL 1B: FP64 Reference Spatial Backward
// =============================================================================

__global__ void spatial_direct_bwd_exact_f64_kernel(
    const double* __restrict__ p,
    const double* __restrict__ dw,
    double* __restrict__ grad_p_out,
    int atoms,
    SpatialAxisF64 step_o,
    SpatialAxisF64 step_i,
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
    const SpatialAxisF64 st_out = is_stage2 ? step_i : step_o;
    const SpatialAxisF64 st_k = is_stage2 ? step_o : step_i;
    const int no = step_o.n;
    const int ni = step_i.n;
    const int out_dim = st_out.n;
    const int k_dim = st_k.n;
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

    __shared__ SpatialAtomF64 s_out[BA];
    __shared__ SpatialAtomF64 s_k[BA];
    alignas(16) __shared__ double sF[BA][BK + 1];
    alignas(16) __shared__ double sDW[BOUT][BK + 1];

    if (tid < BA) {
        const int ag = a_base + tid;
        if (ag < atoms) {
            const double* rp = &p[static_cast<int64_t>(ag) * 5];
            s_out[tid] = is_stage2
                             ? make_spatial_atom_f64(rp[0], rp[3], rp[4], step_i)
                             : make_spatial_atom_f64(rp[0], rp[1], rp[2], step_o);
        }
    } else if (tid < 2 * BA) {
        const int al = tid - BA;
        const int ag = a_base + al;
        if (ag < atoms) {
            const double* rp = &p[static_cast<int64_t>(ag) * 5];
            s_k[al] = is_stage2
                          ? make_spatial_atom_f64(1.0, rp[1], rp[2], step_o)
                          : make_spatial_atom_f64(1.0, rp[3], rp[4], step_i);
        }
    }
    __syncthreads();

    const int a_glob = a_base + ty;
    const bool valid_a = a_glob < atoms;
    double acc_da = 0.0, acc_dc = 0.0, acc_ds = 0.0;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            if (tid < 64) {
                const int al = tid >> 2;
                const int q = tid & 3;
                if ((a_base + al) < atoms) {
                    double vals[4];
                    eval_spatial_quad_f64(s_k[al], st_k, k0 + q * 4, 1.0, vals);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sF[al][q * 4 + k] = vals[k];
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sF[al][q * 4 + k] = 0.0;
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
                                            ? dw[static_cast<int64_t>(rg) * ni + cg]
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
                                            ? dw[static_cast<int64_t>(rg) * ni + cg]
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
            const int j0 = out_base + tx * 4;
            if (j0 < out_dim) {
                double f4[4], dfc4[4], dfs4[4];
                eval_spatial_quad_bwd_f64(s_out[ty], st_out, j0, f4, dfc4, dfs4);
                if (!is_stage2) {
                    acc_da = fma(f4[0], u0, fma(f4[1], u1, fma(f4[2], u2, fma(f4[3], u3, acc_da))));
                }
                acc_dc = fma(dfc4[0], u0, fma(dfc4[1], u1, fma(dfc4[2], u2, fma(dfc4[3], u3, acc_dc))));
                acc_ds = fma(dfs4[0], u0, fma(dfs4[1], u1, fma(dfs4[2], u2, fma(dfs4[3], u3, acc_ds))));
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
        const double amp = s_out[ty].amp;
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
// BACKWARD KERNEL 2: TF32 Tensor Core Zero-FP64 Zero-sincosf Spatial Backward
// BA = 16 (1x4 warps) or BA = 32 (2x2 warps), BOUT = 64, compact 32B s_k SMEM,
// direct dw -> sDW write before sF, 8 blocks/SM occupancy, 0B stack / 0B spills!
// =============================================================================

template <int BA>
__global__ __launch_bounds__(128, 8) void spatial_direct_bwd_tf32_kernel(
    const float* __restrict__ p,
    const SpatialBwdMeta* __restrict__ meta,
    const float* __restrict__ dw,
    float* __restrict__ grad_p_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int split_t
) {
    static_assert(BA == 16 || BA == 32, "TF32 backward supports BA=16 or BA=32");
    constexpr int BOUT = 64;
    constexpr int BK = 16;
    constexpr int STRIDE = 20;
    constexpr int WARPS_M = BA / 16;                        // 1 or 2
    constexpr int WARPS_N = 4 / WARPS_M;                    // 4 or 2
    constexpr int N_TILES_PER_WARP = (BOUT / WARPS_N) / 8;  // 2 or 4

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    const int tid = static_cast<int>(threadIdx.x);
    const int no = ax_o.n;
    const int ni = ax_i.n;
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

    __shared__ SpatialKMeta s_k[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[WARPS_N][BA][3];

    load_spatial_k_meta_tile<BA>(meta, s_k, a_base, atoms, is_stage2, tid);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms) ? p[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u);

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[N_TILES_PER_WARP][4];
        #pragma unroll
        for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
            acc[ns][0] = 0.0f; acc[ns][1] = 0.0f;
            acc[ns][2] = 0.0f; acc[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            // 1. Write dw directly into sDW BEFORE sF build (zero live dw_buf regs across sF!).
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                const int rg0 = out_base + r_base;
                const float4 v0 = (cg < ni && rg0 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg0) * ni + cg]
                                        )
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sDW[r_base][q_vec * 4 + 0] = tf32_from_float(v0.x);
                sDW[r_base][q_vec * 4 + 1] = tf32_from_float(v0.y);
                sDW[r_base][q_vec * 4 + 2] = tf32_from_float(v0.z);
                sDW[r_base][q_vec * 4 + 3] = tf32_from_float(v0.w);

                const int rg1 = rg0 + 32;
                const float4 v1 = (cg < ni && rg1 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg1) * ni + cg]
                                        )
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sDW[r_base + 32][q_vec * 4 + 0] = tf32_from_float(v1.x);
                sDW[r_base + 32][q_vec * 4 + 1] = tf32_from_float(v1.y);
                sDW[r_base + 32][q_vec * 4 + 2] = tf32_from_float(v1.z);
                sDW[r_base + 32][q_vec * 4 + 3] = tf32_from_float(v1.w);
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                const int cg = k0 + c_loc;
                const float* row_ptr = dw + static_cast<int64_t>(out_base + r_init) * ni + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    const float v =
                        (rg < no && cg < ni) ? row_ptr[static_cast<int64_t>(it * 8) * ni] : 0.0f;
                    sDW[r_init + it * 8][c_loc] = tf32_from_float(v);
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                const float* col_ptr = dw + static_cast<int64_t>(k0 + r_init) * ni + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    const float v =
                        (rg < no && cg < ni) ? col_ptr[static_cast<int64_t>(it * 2) * ni] : 0.0f;
                    sDW[c_loc][r_init + it * 2] = tf32_from_float(v);
                }
            }

            // 2. Fill sF[BA][16] via 4-step recurrence (128/128 threads active for BA=32!).
            if (tid < BA * 4) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int k_loc0 = q * 4;
                const int j_base = k0 + k_loc0;
                if ((a_base + al) < atoms && j_base < k_dim) {
                    const SpatialKMeta& mk = s_k[al];
                    const int k_half_n = is_stage2 ? ax_o.half_n : ax_i.half_n;
                    const float k_pi_inv_n = is_stage2 ? ax_o.pi_inv_n : ax_i.pi_inv_n;
                    const float k_dc = is_stage2 ? ax_o.dc_step : ax_i.dc_step;
                    const float k_ss = is_stage2 ? ax_o.s_step : ax_i.s_step;
                    const float k_thresh =
                        is_stage2 ? ax_o.rec_thresh_low : ax_i.rec_thresh_low;
                    float sv, cv;
                    spatial_init_sincos_scalar_f32(
                        mk.x_int, mk.x_frac, k_dim, k_half_n, k_pi_inv_n, j_base, sv, cv
                    );
                    sF[al][k_loc0 + 0] = tf32_from_float(eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 0, mk.N[0], sv
                    ));
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    sF[al][k_loc0 + 1] = tf32_from_float(eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 1, mk.N[1], sv
                    ));
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    sF[al][k_loc0 + 2] = tf32_from_float(eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 2, mk.N[2], sv
                    ));
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    sF[al][k_loc0 + 3] = tf32_from_float(eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 3, mk.N[3], sv
                    ));
                } else {
                    sF[al][k_loc0 + 0] = 0u;
                    sF[al][k_loc0 + 1] = 0u;
                    sF[al][k_loc0 + 2] = 0u;
                    sF[al][k_loc0 + 3] = 0u;
                }
            }
            __syncthreads();

            const int warp_id = tid >> 5;
            const int lane = tid & 31;
            const int a_warp_base = (warp_id / WARPS_N) * 16;
            const int out_warp_base = (warp_id % WARPS_N) * (BOUT / WARPS_N);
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
            const int g_id = lane >> 2;
            const int t_in_g = lane & 3;
            const int a0_loc = a_warp_base + g_id;
            const int a1_loc = a_warp_base + g_id + 8;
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

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int g_id = lane >> 2;
        const int t_in_g = lane & 3;
        const int a_warp_base = (warp_id / WARPS_N) * 16;
        const int wn = warp_id % WARPS_N;
        const int out_warp_base = wn * (BOUT / WARPS_N);
        const int a0_loc = a_warp_base + g_id;
        const int a0_glob = a_base + a0_loc;
        const int j0 = out_base + out_warp_base + 2 * t_in_g;
        const float out_thresh = is_stage2 ? ax_i.rec_thresh_exact : ax_o.rec_thresh_exact;

        {
            float da = 0.0f, dc = 0.0f, ds = 0.0f;
            if (a0_glob < atoms) {
                float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
                #pragma unroll
                for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                    u_e[ns] = acc[ns][0];
                    u_o[ns] = acc[ns][1];
                }
                const SpatialBwdAxisMeta& mo0 = is_stage2 ? meta[a0_glob].i : meta[a0_glob].o;
                reduce_spatial_atom_tiles_f32<N_TILES_PER_WARP>(
                    mo0, is_stage2, ax_o, ax_i, out_thresh, j0, u_e, u_o, da, dc, ds
                );
            }
            #pragma unroll
            for (int offset = 2; offset >= 1; offset >>= 1) {
                if (!is_stage2) da += __shfl_xor_sync(0xffffffffu, da, offset);
                dc += __shfl_xor_sync(0xffffffffu, dc, offset);
                ds += __shfl_xor_sync(0xffffffffu, ds, offset);
            }
            if (t_in_g == 0) {
                if (tile_idx == slice_id) {
                    if (!is_stage2) s_red[wn][a0_loc][0] = da;
                    s_red[wn][a0_loc][1] = dc;
                    s_red[wn][a0_loc][2] = ds;
                } else {
                    if (!is_stage2) s_red[wn][a0_loc][0] += da;
                    s_red[wn][a0_loc][1] += dc;
                    s_red[wn][a0_loc][2] += ds;
                }
            }
        }
        {
            float da = 0.0f, dc = 0.0f, ds = 0.0f;
            const int a1_glob = a0_glob + 8;
            if (a1_glob < atoms) {
                float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
                #pragma unroll
                for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                    u_e[ns] = acc[ns][2];
                    u_o[ns] = acc[ns][3];
                }
                const SpatialBwdAxisMeta& mo1 = is_stage2 ? meta[a1_glob].i : meta[a1_glob].o;
                reduce_spatial_atom_tiles_f32<N_TILES_PER_WARP>(
                    mo1, is_stage2, ax_o, ax_i, out_thresh, j0, u_e, u_o, da, dc, ds
                );
            }
            #pragma unroll
            for (int offset = 2; offset >= 1; offset >>= 1) {
                if (!is_stage2) da += __shfl_xor_sync(0xffffffffu, da, offset);
                dc += __shfl_xor_sync(0xffffffffu, dc, offset);
                ds += __shfl_xor_sync(0xffffffffu, ds, offset);
            }
            if (t_in_g == 0) {
                const int a1_loc = a0_loc + 8;
                if (tile_idx == slice_id) {
                    if (!is_stage2) s_red[wn][a1_loc][0] = da;
                    s_red[wn][a1_loc][1] = dc;
                    s_red[wn][a1_loc][2] = ds;
                } else {
                    if (!is_stage2) s_red[wn][a1_loc][0] += da;
                    s_red[wn][a1_loc][1] += dc;
                    s_red[wn][a1_loc][2] += ds;
                }
            }
        }
    }
    __syncthreads();

    if (tid < BA && (a_base + tid) < atoms) {
        const float amp = s_amp[tid];
        float* row_out =
            &grad_p_out[(static_cast<int64_t>(slice_id) * atoms + (a_base + tid)) * 5];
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
// BACKWARD KERNEL 3: BF16 Tensor Core Zero-FP64 Zero-sincosf Spatial Backward
// BA = 16 (1x4 warps) or BA = 32 (2x2 warps), native DwT = __nv_bfloat16
// direct LDG.64->STS.64 zero-cvt loads before sF, 8 blocks/SM, 0B stack/spills!
// =============================================================================

template <int BA, typename DwT>
__global__ __launch_bounds__(128, 8) void spatial_direct_bwd_bf16_kernel(
    const float* __restrict__ p,
    const SpatialBwdMeta* __restrict__ meta,
    const DwT* __restrict__ dw,
    float* __restrict__ grad_p_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int split_t
) {
    static_assert(BA == 16 || BA == 32, "BF16 backward supports BA=16 or BA=32");
    constexpr int BOUT = 64;
    constexpr int BK = 16;
    constexpr int STRIDE = 12;
    constexpr int WARPS_M = BA / 16;                        // 1 or 2
    constexpr int WARPS_N = 4 / WARPS_M;                    // 4 or 2
    constexpr int N_TILES_PER_WARP = (BOUT / WARPS_N) / 8;  // 2 or 4

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    const int tid = static_cast<int>(threadIdx.x);
    const int no = ax_o.n;
    const int ni = ax_i.n;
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

    __shared__ SpatialKMeta s_k[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[WARPS_N][BA][3];

    load_spatial_k_meta_tile<BA>(meta, s_k, a_base, atoms, is_stage2, tid);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms) ? p[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    const bool dw_aligned = std::is_same_v<DwT, __nv_bfloat16>
                                ? ((reinterpret_cast<uintptr_t>(dw) & 7u) == 0u)
                                : ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u);

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[N_TILES_PER_WARP][4];
        #pragma unroll
        for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
            acc[ns][0] = 0.0f; acc[ns][1] = 0.0f;
            acc[ns][2] = 0.0f; acc[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            // 1. Write dw directly into sDW BEFORE sF build (zero live dw_buf regs across sF!).
            if constexpr (std::is_same_v<DwT, __nv_bfloat16>) {
                if (!is_stage2 && dw_aligned) {
                    const int q_vec = tid & 3;
                    const int r_base = tid >> 2;
                    const int cg = k0 + q_vec * 4;
                    const int rg0 = out_base + r_base;
                    const uint2 u0 = (cg < ni && rg0 < no)
                                         ? *reinterpret_cast<const uint2*>(
                                               &dw[static_cast<int64_t>(rg0) * ni + cg]
                                           )
                                         : make_uint2(0u, 0u);
                    const int rg1 = rg0 + 32;
                    const uint2 u1 = (cg < ni && rg1 < no)
                                         ? *reinterpret_cast<const uint2*>(
                                               &dw[static_cast<int64_t>(rg1) * ni + cg]
                                           )
                                         : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sDW[r_base][q_vec * 2]) = u0;
                    *reinterpret_cast<uint2*>(&sDW[r_base + 32][q_vec * 2]) = u1;
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    const int cg0 = k0 + 2 * p_idx;
                    const DwT* row_ptr = dw + static_cast<int64_t>(out_base + r_init) * ni + cg0;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int rg = out_base + r_init + it * 16;
                        uint32_t packed = 0u;
                        if (rg < no && cg0 < ni) {
                            const DwT* rp = row_ptr + static_cast<int64_t>(it * 16) * ni;
                            const uint16_t b0 = bf16_raw_u16(rp[0]);
                            const uint16_t b1 = (cg0 + 1 < ni) ? bf16_raw_u16(rp[1]) : 0u;
                            packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                        }
                        sDW[r_init + it * 16][p_idx] = packed;
                    }
                } else {
                    const int c_loc = tid & 63;
                    const int p_init = tid >> 6;
                    const int cg = out_base + c_loc;
                    const DwT* col_ptr = dw + static_cast<int64_t>(k0 + 2 * p_init) * ni + cg;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int p_idx = p_init + it * 2;
                        const int rg0 = k0 + 2 * p_idx;
                        uint32_t packed = 0u;
                        if (rg0 < no && cg < ni) {
                            const uint16_t b0 = bf16_raw_u16(col_ptr[0]);
                            const uint16_t b1 = bf16_raw_u16(col_ptr[ni]);
                            packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                        }
                        sDW[c_loc][p_idx] = packed;
                        col_ptr += static_cast<int64_t>(4) * ni;
                    }
                }
            } else {
                if (!is_stage2 && dw_aligned) {
                    const int q_vec = tid & 3;
                    const int r_base = tid >> 2;
                    const int cg = k0 + q_vec * 4;
                    const int rg0 = out_base + r_base;
                    const float4 v0 = (cg < ni && rg0 < no)
                                          ? *reinterpret_cast<const float4*>(
                                                &dw[static_cast<int64_t>(rg0) * ni + cg]
                                            )
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<uint2*>(&sDW[r_base][q_vec * 2]) =
                        make_uint2(pack_bf16x2(v0.x, v0.y), pack_bf16x2(v0.z, v0.w));

                    const int rg1 = rg0 + 32;
                    const float4 v1 = (cg < ni && rg1 < no)
                                          ? *reinterpret_cast<const float4*>(
                                                &dw[static_cast<int64_t>(rg1) * ni + cg]
                                            )
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<uint2*>(&sDW[r_base + 32][q_vec * 2]) =
                        make_uint2(pack_bf16x2(v1.x, v1.y), pack_bf16x2(v1.z, v1.w));
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    const int cg0 = k0 + 2 * p_idx;
                    const float* row_ptr = dw + static_cast<int64_t>(out_base + r_init) * ni + cg0;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int rg = out_base + r_init + it * 16;
                        float d0 = 0.0f, d1 = 0.0f;
                        if (rg < no && cg0 < ni) {
                            const float* rp = row_ptr + static_cast<int64_t>(it * 16) * ni;
                            d0 = rp[0];
                            d1 = (cg0 + 1 < ni) ? rp[1] : 0.0f;
                        }
                        sDW[r_init + it * 16][p_idx] = pack_bf16x2(d0, d1);
                    }
                } else {
                    const int c_loc = tid & 63;
                    const int p_init = tid >> 6;
                    const int cg = out_base + c_loc;
                    const float* col_ptr = dw + static_cast<int64_t>(k0 + 2 * p_init) * ni + cg;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int p_idx = p_init + it * 2;
                        const int rg0 = k0 + 2 * p_idx;
                        float d0 = 0.0f, d1 = 0.0f;
                        if (rg0 < no && cg < ni) {
                            d0 = col_ptr[0];
                            d1 = col_ptr[ni];
                        }
                        sDW[c_loc][p_idx] = pack_bf16x2(d0, d1);
                        col_ptr += static_cast<int64_t>(4) * ni;
                    }
                }
            }

            // 2. Fill sF[BA][8] via 4-step recurrence (128/128 threads active for BA=32!).
            if (tid < BA * 4) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int j_base = k0 + q * 4;
                if ((a_base + al) < atoms && j_base < k_dim) {
                    const SpatialKMeta& mk = s_k[al];
                    const int k_half_n = is_stage2 ? ax_o.half_n : ax_i.half_n;
                    const float k_pi_inv_n = is_stage2 ? ax_o.pi_inv_n : ax_i.pi_inv_n;
                    const float k_dc = is_stage2 ? ax_o.dc_step : ax_i.dc_step;
                    const float k_ss = is_stage2 ? ax_o.s_step : ax_i.s_step;
                    const float k_thresh =
                        is_stage2 ? ax_o.rec_thresh_low : ax_i.rec_thresh_low;
                    float sv, cv;
                    spatial_init_sincos_scalar_f32(
                        mk.x_int, mk.x_frac, k_dim, k_half_n, k_pi_inv_n, j_base, sv, cv
                    );
                    const float v0 = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 0, mk.N[0], sv
                    );
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    const float v1 = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 1, mk.N[1], sv
                    );
                    const uint32_t p0 = pack_bf16x2(v0, v1);
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    const float v2 = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 2, mk.N[2], sv
                    );
                    spatial_step_sincos_f32(sv, cv, k_dc, k_ss);
                    const float v3 = eval_spatial_site_k_rec_f32(
                        mk, is_stage2, ax_o, ax_i, k_thresh, j_base + 3, mk.N[3], sv
                    );
                    *reinterpret_cast<uint2*>(&sF[al][q * 2]) =
                        make_uint2(p0, pack_bf16x2(v2, v3));
                } else {
                    *reinterpret_cast<uint2*>(&sF[al][q * 2]) = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            const int warp_id = tid >> 5;
            const int lane = tid & 31;
            const int a_warp_base = (warp_id / WARPS_N) * 16;
            const int out_warp_base = (warp_id % WARPS_N) * (BOUT / WARPS_N);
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
            const int g_id = lane >> 2;
            const int t_in_g = lane & 3;
            const int a0_loc = a_warp_base + g_id;
            const int a1_loc = a_warp_base + g_id + 8;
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

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int g_id = lane >> 2;
        const int t_in_g = lane & 3;
        const int a_warp_base = (warp_id / WARPS_N) * 16;
        const int wn = warp_id % WARPS_N;
        const int out_warp_base = wn * (BOUT / WARPS_N);
        const int a0_loc = a_warp_base + g_id;
        const int a0_glob = a_base + a0_loc;
        const int j0 = out_base + out_warp_base + 2 * t_in_g;
        const float out_thresh = is_stage2 ? ax_i.rec_thresh_low : ax_o.rec_thresh_low;

        {
            float da = 0.0f, dc = 0.0f, ds = 0.0f;
            if (a0_glob < atoms) {
                float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
                #pragma unroll
                for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                    u_e[ns] = acc[ns][0];
                    u_o[ns] = acc[ns][1];
                }
                const SpatialBwdAxisMeta& mo0 = is_stage2 ? meta[a0_glob].i : meta[a0_glob].o;
                reduce_spatial_atom_tiles_f32<N_TILES_PER_WARP>(
                    mo0, is_stage2, ax_o, ax_i, out_thresh, j0, u_e, u_o, da, dc, ds
                );
            }
            #pragma unroll
            for (int offset = 2; offset >= 1; offset >>= 1) {
                if (!is_stage2) da += __shfl_xor_sync(0xffffffffu, da, offset);
                dc += __shfl_xor_sync(0xffffffffu, dc, offset);
                ds += __shfl_xor_sync(0xffffffffu, ds, offset);
            }
            if (t_in_g == 0) {
                if (tile_idx == slice_id) {
                    if (!is_stage2) s_red[wn][a0_loc][0] = da;
                    s_red[wn][a0_loc][1] = dc;
                    s_red[wn][a0_loc][2] = ds;
                } else {
                    if (!is_stage2) s_red[wn][a0_loc][0] += da;
                    s_red[wn][a0_loc][1] += dc;
                    s_red[wn][a0_loc][2] += ds;
                }
            }
        }
        {
            float da = 0.0f, dc = 0.0f, ds = 0.0f;
            const int a1_glob = a0_glob + 8;
            if (a1_glob < atoms) {
                float u_e[N_TILES_PER_WARP], u_o[N_TILES_PER_WARP];
                #pragma unroll
                for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
                    u_e[ns] = acc[ns][2];
                    u_o[ns] = acc[ns][3];
                }
                const SpatialBwdAxisMeta& mo1 = is_stage2 ? meta[a1_glob].i : meta[a1_glob].o;
                reduce_spatial_atom_tiles_f32<N_TILES_PER_WARP>(
                    mo1, is_stage2, ax_o, ax_i, out_thresh, j0, u_e, u_o, da, dc, ds
                );
            }
            #pragma unroll
            for (int offset = 2; offset >= 1; offset >>= 1) {
                if (!is_stage2) da += __shfl_xor_sync(0xffffffffu, da, offset);
                dc += __shfl_xor_sync(0xffffffffu, dc, offset);
                ds += __shfl_xor_sync(0xffffffffu, ds, offset);
            }
            if (t_in_g == 0) {
                const int a1_loc = a0_loc + 8;
                if (tile_idx == slice_id) {
                    if (!is_stage2) s_red[wn][a1_loc][0] = da;
                    s_red[wn][a1_loc][1] = dc;
                    s_red[wn][a1_loc][2] = ds;
                } else {
                    if (!is_stage2) s_red[wn][a1_loc][0] += da;
                    s_red[wn][a1_loc][1] += dc;
                    s_red[wn][a1_loc][2] += ds;
                }
            }
        }
    }
    __syncthreads();

    if (tid < BA && (a_base + tid) < atoms) {
        const float amp = s_amp[tid];
        float* row_out =
            &grad_p_out[(static_cast<int64_t>(slice_id) * atoms + (a_base + tid)) * 5];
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

}  // namespace spatial_direct_detail

// =============================================================================
// Public Launch Entry Points (100% deterministic, zero atomics, Round-4 Turbo)
// =============================================================================

inline void launch_spatial_direct_forward(
    const at::Tensor& p,
    at::Tensor& w,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream
) {
    TORCH_CHECK(p.is_cuda() && p.dim() == 2 && p.size(1) == 5, "p must be CUDA [A, 5]");
    TORCH_CHECK(
        w.is_cuda() && w.is_contiguous() && w.dim() == 2 &&
            w.size(0) == no && w.size(1) == ni,
        "w must be contiguous CUDA [no, ni]"
    );
    const bool p_is_f64 = (p.scalar_type() == at::kDouble);
    const bool w_is_bf16 = (w.scalar_type() == at::kBFloat16);
    TORCH_CHECK(
        (p_is_f64 && w.scalar_type() == at::kDouble) ||
            (p.scalar_type() == at::kFloat && (w.scalar_type() == at::kFloat || w_is_bf16)),
        "spatial_direct requires (float32, float32|bfloat16) or (float64, float64)"
    );
    TORCH_CHECK(
        no >= 8 && (no % 4 == 0) && ni >= 8 && (ni % 4 == 0),
        "no and ni must be multiples of 4 >= 8"
    );

    const int atoms = static_cast<int>(p.size(0));
    const int64_t numel = static_cast<int64_t>(no) * static_cast<int64_t>(ni);
    if (atoms == 0) {
        const size_t out_bytes =
            static_cast<size_t>(numel) * static_cast<size_t>(w.element_size());
        C10_CUDA_CHECK(cudaMemsetAsync(w.data_ptr(), 0, out_bytes, stream));
        return;
    }

    const at::Tensor p_c = p.is_contiguous() ? p : p.contiguous();
    const int dev = p.get_device();
    const int sm_count = spatial_direct_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);

    if (p_is_f64) {
        const bool use_small_tile = (no <= 128 && ni <= 128) || (std::min(no, ni) <= 64);
        const int bm = use_small_tile ? 32 : 64;
        const int bn = use_small_tile ? 32 : 64;
        const int grid_m = (no + bm - 1) / bm;
        const int grid_n = (ni + bn - 1) / bn;
        const int split_k = spatial_direct_detail::choose_fwd_split_k(
            grid_m, grid_n, atoms, numel, sizeof(double), sm_count, sm_arch
        );
        at::Tensor partials;
        double* w_dst = w.data_ptr<double>();
        if (split_k > 1) {
            partials = at::empty({split_k, no, ni}, w.options());
            w_dst = partials.data_ptr<double>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        const auto step_o = spatial_direct_detail::make_spatial_axis_f64(no);
        const auto step_i = spatial_direct_detail::make_spatial_axis_f64(ni);
        const double* p_ptr = p_c.data_ptr<double>();
        if (use_small_tile) {
            spatial_direct_detail::spatial_direct_fwd_exact_f64_kernel<32, 32, 16, 4, 4>
                <<<grid, 64, 0, stream>>>(p_ptr, w_dst, atoms, step_o, step_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_exact_f64_kernel<64, 64, 16, 4, 4>
                <<<grid, 256, 0, stream>>>(p_ptr, w_dst, atoms, step_o, step_i, grid_m, grid_n, split_k);
        }
        if (split_k > 1) {
            spatial_direct_detail::launch_reduce_split_slices(
                partials.data_ptr<double>(), w.data_ptr<double>(), numel, split_k, stream
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    const double inv_ho = split_fourier_inv_speed(no);
    const double inv_hi = split_fourier_inv_speed(ni);
    spatial_direct_detail::SpatialFwdMetaSoA meta{};
    [[maybe_unused]] at::Tensor meta_buf = spatial_direct_detail::precompute_spatial_fwd_meta(
        p_c, atoms, no, ni, inv_ho, inv_hi, sm_arch, stream, meta
    );
    const auto ax_o = spatial_direct_detail::make_spatial_axis_f32(no);
    const auto ax_i = spatial_direct_detail::make_spatial_axis_f32(ni);

#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    if (prec != PrecisionMode::FP32_EXACT && no >= 256 && ni >= 256 && sm_arch == 1000) {
        const int grid_m = (no + 127) / 128;
        const int grid_n = (ni + 63) / 64;
        const int split_k = spatial_direct_detail::choose_fwd_split_k(
            grid_m, grid_n, atoms, numel, sizeof(float), sm_count, sm_arch
        );
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (prec == PrecisionMode::BF16 && w_is_bf16 && split_k == 1) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w.data_ptr<at::BFloat16>());
            spatial_direct_detail::spatial_direct_fwd_tcgen05_kernel<true, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, ax_o, ax_i, grid_m, grid_n, 1);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        at::Tensor partials;
        float* w_dst = nullptr;
        if (split_k > 1 || w_is_bf16) {
            partials = at::empty({split_k, no, ni}, p_c.options());
            w_dst = partials.data_ptr<float>();
        } else {
            w_dst = w.data_ptr<float>();
        }
        if (prec == PrecisionMode::BF16) {
            spatial_direct_detail::spatial_direct_fwd_tcgen05_kernel<true, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_tcgen05_kernel<false, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        }
        if (w_is_bf16) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w.data_ptr<at::BFloat16>());
            spatial_direct_detail::launch_reduce_split_slices_to_bf16(
                partials.data_ptr<float>(), w_bf16, numel, split_k, stream
            );
        } else if (split_k > 1) {
            spatial_direct_detail::launch_reduce_split_slices(
                partials.data_ptr<float>(), w.data_ptr<float>(), numel, split_k, stream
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
        const int split_k = spatial_direct_detail::choose_fwd_split_k(
            grid_m, grid_n, atoms, numel, sizeof(float), sm_count, sm_arch
        );
        at::Tensor partials;
        float* w_dst = nullptr;
        if (split_k > 1 || w_is_bf16) {
            partials = at::empty({split_k, no, ni}, p_c.options());
            w_dst = partials.data_ptr<float>();
        } else {
            w_dst = w.data_ptr<float>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (use_small_tile) {
            spatial_direct_detail::spatial_direct_fwd_exact_f32_kernel<32, 32, 16, 4, 4>
                <<<grid, 64, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_exact_f32_kernel<64, 64, 16, 4, 4>
                <<<grid, 256, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        }
        if (w_is_bf16) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w.data_ptr<at::BFloat16>());
            spatial_direct_detail::launch_reduce_split_slices_to_bf16(
                partials.data_ptr<float>(), w_bf16, numel, split_k, stream
            );
        } else if (split_k > 1) {
            spatial_direct_detail::launch_reduce_split_slices(
                partials.data_ptr<float>(), w.data_ptr<float>(), numel, split_k, stream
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
    const int split_k = spatial_direct_detail::choose_fwd_split_k(
        grid_m, grid_n, atoms, numel, sizeof(float), sm_count, sm_arch
    );
    const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));

    // Direct zero-copy fused BF16 epilogue when split_k == 1 (eliminates w.to(bf16)!).
    if (prec == PrecisionMode::BF16 && w_is_bf16 && split_k == 1) {
        auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        if (bm == 32 && bn == 32) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<32, 32, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, ax_o, ax_i, grid_m, grid_n, 1);
        } else if (bm == 32 && bn == 64) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<32, 64, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, ax_o, ax_i, grid_m, grid_n, 1);
        } else if (bm == 64 && bn == 32) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<64, 32, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, ax_o, ax_i, grid_m, grid_n, 1);
        } else {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<64, 64, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(meta, w_bf16, atoms, ax_o, ax_i, grid_m, grid_n, 1);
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
        w_dst = w.data_ptr<float>();
    }

    if (prec == PrecisionMode::TF32) {
        if (bm == 32 && bn == 32) {
            spatial_direct_detail::spatial_direct_fwd_tf32_kernel<32, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else if (bm == 32 && bn == 64) {
            spatial_direct_detail::spatial_direct_fwd_tf32_kernel<32, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else if (bm == 64 && bn == 32) {
            spatial_direct_detail::spatial_direct_fwd_tf32_kernel<64, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_tf32_kernel<64, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        }
    } else {
        if (bm == 32 && bn == 32) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<32, 32, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else if (bm == 32 && bn == 64) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<32, 64, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else if (bm == 64 && bn == 32) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<64, 32, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<64, 64, float>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        }
    }
    if (w_is_bf16) {
        auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        spatial_direct_detail::launch_reduce_split_slices_to_bf16(
            partials.data_ptr<float>(), w_bf16, numel, split_k, stream
        );
    } else if (split_k > 1) {
        spatial_direct_detail::launch_reduce_split_slices(
            partials.data_ptr<float>(), w.data_ptr<float>(), numel, split_k, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline void launch_spatial_direct_backward(
    const at::Tensor& p,
    const at::Tensor& dw,
    at::Tensor& grad_p,
    int no,
    int ni,
    PrecisionMode prec,
    cudaStream_t stream
) {
    TORCH_CHECK(p.is_cuda() && p.dim() == 2 && p.size(1) == 5, "p must be CUDA [A, 5]");
    TORCH_CHECK(
        dw.is_cuda() && dw.dim() == 2 && dw.size(0) == no && dw.size(1) == ni,
        "dw must be CUDA [no, ni]"
    );
    TORCH_CHECK(
        grad_p.is_cuda() && grad_p.is_contiguous() && grad_p.dim() == 2 &&
            grad_p.size(0) == p.size(0) && grad_p.size(1) == 5,
        "grad_p must be contiguous CUDA [A, 5]"
    );
    const bool p_is_f64 = (p.scalar_type() == at::kDouble);
    const bool dw_is_bf16 = (dw.scalar_type() == at::kBFloat16);
    TORCH_CHECK(
        (p_is_f64 && dw.scalar_type() == at::kDouble && grad_p.scalar_type() == at::kDouble) ||
            (p.scalar_type() == at::kFloat && grad_p.scalar_type() == at::kFloat &&
             (dw.scalar_type() == at::kFloat || dw_is_bf16)),
        "spatial_direct backward requires (float32, float32|bfloat16, float32) or all float64"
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
    const at::Tensor dw_c = dw.is_contiguous() ? dw : dw.contiguous();

    const int dev = p.get_device();
    const int sm_count = spatial_direct_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);
    const int64_t grad_numel = static_cast<int64_t>(atoms) * 5;

    if (p_is_f64) {
        constexpr int BA_F64 = 16;
        constexpr int BOUT_F64 = 32;
        const int grid_a = (atoms + BA_F64 - 1) / BA_F64;
        const int num_tiles_o = (no + BOUT_F64 - 1) / BOUT_F64;
        const int num_tiles_i = (ni + BOUT_F64 - 1) / BOUT_F64;
        const int split_t = spatial_direct_detail::choose_bwd_split_t(
            grid_a, num_tiles_o, num_tiles_i, sm_count
        );
        const dim3 grid(static_cast<unsigned int>(grid_a), static_cast<unsigned int>(2 * split_t));
        const auto step_o = spatial_direct_detail::make_spatial_axis_f64(no);
        const auto step_i = spatial_direct_detail::make_spatial_axis_f64(ni);
        at::Tensor partials;
        double* gp_dst = grad_p.data_ptr<double>();
        if (split_t > 1) {
            partials = at::empty({split_t, atoms, 5}, grad_p.options());
            gp_dst = partials.data_ptr<double>();
        }
        spatial_direct_detail::spatial_direct_bwd_exact_f64_kernel
            <<<grid, 128, 0, stream>>>(
                p_c.data_ptr<double>(), dw_c.data_ptr<double>(), gp_dst,
                atoms, step_o, step_i, split_t
            );
        if (split_t > 1) {
            spatial_direct_detail::launch_reduce_split_slices(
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
    const int split_t = spatial_direct_detail::choose_bwd_split_t(
        grid_a, num_tiles_o, num_tiles_i, sm_count
    );
    const dim3 grid(static_cast<unsigned int>(grid_a), static_cast<unsigned int>(2 * split_t));

    const double inv_ho = split_fourier_inv_speed(no);
    const double inv_hi = split_fourier_inv_speed(ni);
    at::Tensor meta_buf = spatial_direct_detail::precompute_spatial_bwd_meta(
        p_c, atoms, no, ni, inv_ho, inv_hi, sm_arch, stream
    );
    const auto* meta_ptr =
        reinterpret_cast<const spatial_direct_detail::SpatialBwdMeta*>(meta_buf.data_ptr<float>());
    const auto ax_o = spatial_direct_detail::make_spatial_axis_f32(no);
    const auto ax_i = spatial_direct_detail::make_spatial_axis_f32(ni);

    const float* p_ptr = p_c.data_ptr<float>();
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
                spatial_direct_detail::spatial_direct_bwd_bf16_kernel<32, __nv_bfloat16>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_bf16, gp_dst, atoms, ax_o, ax_i, split_t
                    );
            } else {
                spatial_direct_detail::spatial_direct_bwd_bf16_kernel<16, __nv_bfloat16>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_bf16, gp_dst, atoms, ax_o, ax_i, split_t
                    );
            }
        } else {
            const float* dw_ptr = dw_c.data_ptr<float>();
            if (use_ba32) {
                spatial_direct_detail::spatial_direct_bwd_bf16_kernel<32, float>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t
                    );
            } else {
                spatial_direct_detail::spatial_direct_bwd_bf16_kernel<16, float>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t
                    );
            }
        }
    } else {
        at::Tensor dw_f32 = dw_is_bf16 ? dw_c.to(at::kFloat) : dw_c;
        const float* dw_ptr = dw_f32.data_ptr<float>();
        if (prec == PrecisionMode::FP32_EXACT) {
            spatial_direct_detail::spatial_direct_bwd_exact_f32_kernel
                <<<grid, 128, 0, stream>>>(
                    p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t
                );
        } else if (use_ba32) {
            spatial_direct_detail::spatial_direct_bwd_tf32_kernel<32>
                <<<grid, 128, 0, stream>>>(
                    p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t
                );
        } else {
            spatial_direct_detail::spatial_direct_bwd_tf32_kernel<16>
                <<<grid, 128, 0, stream>>>(
                    p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t
                );
        }
    }
    if (split_t > 1) {
        spatial_direct_detail::launch_reduce_split_slices(
            partials.data_ptr<float>(), grad_p.data_ptr<float>(), grad_numel, split_t, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace split_fourier
}  // namespace torchcst
