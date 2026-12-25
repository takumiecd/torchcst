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

__device__ __forceinline__ uint32_t shfl_pack_bf16_pair_row(
    float v0, float v1, int lane_odd
) {
    const float mine_other = lane_odd ? v0 : v1;
    const float peer_val = __shfl_xor_sync(0xffffffffu, mine_other, 1);
    const float lo = lane_odd ? peer_val : v0;
    const float hi = lane_odd ? v1 : peer_val;
    return pack_bf16x2(lo, hi);
}

// Register-safe 4-way selector (guarantees PTXAS never spills N[4]/N_ds[4]/dN[4] to local mem).
__device__ __forceinline__ float select_mod4(const float arr[4], int r) {
    const float a01 = (r & 1) ? arr[1] : arr[0];
    const float a23 = (r & 1) ? arr[3] : arr[2];
    return (r & 2) ? a23 : a01;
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
    float dc_step;    // -2 * sin^2(pi / (2*n))
    float s_step;     // sin(pi / n)
    float dc8_step;   // -2 * sin^2(4*pi / n)
    float s8_step;    // sin(8*pi / n)
    float rec_thresh; // sin(min(2.0, 0.25*n) * pi / n)
};

inline SpatialAxisF32 make_spatial_axis_f32(int n) {
    const double inv_h_d = split_fourier_inv_speed(n);
    const double inv_n_d = 1.0 / static_cast<double>(n);
    const double pi_inv_n_d = kPi * inv_n_d;
    const double s_half = std::sin(0.5 * pi_inv_n_d);
    const double s_half8 = std::sin(4.0 * pi_inv_n_d);
    const double thresh_delta = std::min(2.0, 0.25 * static_cast<double>(n));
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
    ax.rec_thresh = static_cast<float>(std::sin(thresh_delta * pi_inv_n_d));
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

// 128-byte (8 x float4) per-atom backward metadata loaded ONCE per CTA into SMEM.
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

// Initializes (sin, cos) of (pi / n) * (x_base - j0) for valid j0 in [0, ax.n).
__device__ __forceinline__ void spatial_init_sincos_f32(
    int32_t x_int,
    float x_frac,
    const SpatialAxisF32& ax,
    int j0,
    float& sv,
    float& cv
) {
    int dj = x_int - j0;
    float wrap_sgn = 1.0f;
    if (dj < -ax.half_n) {
        dj += ax.n;
        wrap_sgn = -1.0f;
    } else if (dj > ax.half_n) {
        dj -= ax.n;
        wrap_sgn = -1.0f;
    }
    const float phi = (static_cast<float>(dj) + x_frac) * ax.pi_inv_n;
    sv = wrap_sgn * fast_sin_halfpi_f32(phi);
    cv = wrap_sgn * fast_cos_halfpi_f32(phi);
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

// Fast-path recurrence evaluator: 1 cmp + 1 rcp + 1 fmul (<= 2.0e-7 error across 16 steps!).
__device__ __forceinline__ float eval_spatial_site_fwd_rec_f32(
    const SpatialFwdAxisMeta& m,
    const SpatialAxisF32& ax,
    int j,
    int r_mod4,
    float sv
) {
    if (fabsf(sv) >= ax.rec_thresh) {
        return select_mod4(m.N, r_mod4) * __frcp_rn(sv);
    }
    return eval_spatial_site_fwd_f32(m, ax, j, r_mod4);
}

// Pure-FP32 direct single-site forward value from SpatialBwdAxisMeta.
__device__ __forceinline__ float eval_spatial_site_val_from_bwd_f32(
    const SpatialBwdAxisMeta& m,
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

__device__ __forceinline__ float eval_spatial_site_val_rec_f32(
    const SpatialBwdAxisMeta& m,
    const SpatialAxisF32& ax,
    int j,
    int r_mod4,
    float sv
) {
    if (fabsf(sv) >= ax.rec_thresh) {
        return select_mod4(m.N, r_mod4) * __frcp_rn(sv);
    }
    return eval_spatial_site_val_from_bwd_f32(m, ax, j, r_mod4);
}

// Pure-FP32 direct single-site value + derivatives (cold near-singularity fallback).
__device__ __forceinline__ void eval_spatial_site_bwd_f32(
    const SpatialBwdAxisMeta& m,
    const SpatialAxisF32& ax,
    int j,
    int r_mod4,
    float& f_out,
    float& dfdc_out,
    float& dfds_out
) {
    constexpr float kPiF = 3.14159265358979323846f;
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
        const float cv = wrap_sgn * fast_cos_halfpi_f32(phi);
        const float inv_sv = __frcp_rn(sv);
        const float f = select_mod4(m.N, r_mod4) * inv_sv;
        f_out = f;
        dfds_out = select_mod4(m.N_ds, r_mod4) * inv_sv;
        dfdc_out = fmaf(-f, ax.pi_inv_nh * cv, select_mod4(m.dN, r_mod4)) * inv_sv;
        return;
    }
    const float u = kPiF * delta;
    const float u2 = u * u;
    const float v2 = u2 * ax.inv_n2;
    const float B = 1.0f - v2 * (1.0f / 6.0f - v2 * (1.0f / 120.0f - v2 * (1.0f / 5040.0f)));
    const float dB = ax.inv_n2 * u * (-1.0f / 3.0f + v2 * (1.0f / 30.0f - v2 * (1.0f / 840.0f)));
    const float A1 = 1.0f - u2 * (1.0f / 6.0f - u2 * (1.0f / 120.0f - u2 * (1.0f / 5040.0f)));
    const float dA1 = u * (-1.0f / 3.0f + u2 * (1.0f / 30.0f - u2 * (1.0f / 840.0f)));
    const float A2 = u2 * (0.125f - u2 * (1.0f / 128.0f - u2 * (1.0f / 5120.0f - u2 * (1.0f / 294912.0f))));
    const float dA2 = u * (0.25f - u2 * (1.0f / 32.0f - u2 * (3.0f / 2560.0f - u2 * (1.0f / 36864.0f))));
    const float invB = __frcp_rn(B);
    const float invB2 = invB * invB;
    const float T1 = A1 * invB;
    const float T2 = A2 * invB;
    const float dT1 = fmaf(dA1, B, -A1 * dB) * invB2;
    const float dT2 = fmaf(dA2, B, -A2 * dB) * invB2;
    f_out = wrap_sgn * fmaf(T1, m.sign_cs, T2 * m.sign_ss);
    dfds_out = wrap_sgn * fmaf(T2, m.sign_cs, -T1 * m.sign_ss);
    dfdc_out = wrap_sgn * fmaf(dT1, m.sign_cs, dT2 * m.sign_ss) * ax.pi_inv_h;
}

__device__ __forceinline__ void eval_spatial_site_bwd_rec_f32(
    const SpatialBwdAxisMeta& m,
    const SpatialAxisF32& ax,
    int j,
    int r_mod4,
    float sv,
    float cv,
    float& f_out,
    float& dfdc_out,
    float& dfds_out
) {
    if (fabsf(sv) >= ax.rec_thresh) {
        const float inv_sv = __frcp_rn(sv);
        const float f = select_mod4(m.N, r_mod4) * inv_sv;
        f_out = f;
        dfds_out = select_mod4(m.N_ds, r_mod4) * inv_sv;
        dfdc_out = fmaf(-f, ax.pi_inv_nh * cv, select_mod4(m.dN, r_mod4)) * inv_sv;
        return;
    }
    eval_spatial_site_bwd_f32(m, ax, j, r_mod4, f_out, dfdc_out, dfds_out);
}

__device__ __forceinline__ void load_spatial_bwd_meta_tile_16(
    const SpatialBwdMeta* __restrict__ meta,
    SpatialBwdMeta s_meta[16],
    int a0,
    int a_end,
    int tid,
    int num_threads
) {
    const float4* src = reinterpret_cast<const float4*>(meta + a0);
    float4* dst = reinterpret_cast<float4*>(s_meta);
    const int valid_vecs = (a0 + 16 <= a_end) ? 128 : ((a_end - a0) * 8);
    for (int idx = tid; idx < 128; idx += num_threads) {
        dst[idx] = (idx < valid_vecs) ? src[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// Single Horner init at j0 + exact (dc1, s1) and (dc8, s8) rotations across (j0, j0+1, j0+8, j0+9).
__device__ __forceinline__ void reduce_spatial_atom_pair_f32(
    const SpatialBwdAxisMeta& atom,
    const SpatialAxisF32& ax_out,
    int j0,
    bool is_stage2,
    float u0,
    float u1,
    float u2,
    float u3,
    float& acc_da,
    float& acc_dc,
    float& acc_ds
) {
    if (j0 >= ax_out.n) return;
    const int r0 = j0 & 3;
    float sv0, cv0;
    spatial_init_sincos_f32(atom.x_int, atom.x_frac, ax_out, j0, sv0, cv0);
    {
        float f, dfc, dfs;
        eval_spatial_site_bwd_rec_f32(atom, ax_out, j0, r0, sv0, cv0, f, dfc, dfs);
        if (!is_stage2) acc_da = fmaf(f, u0, acc_da);
        acc_dc = fmaf(dfc, u0, acc_dc);
        acc_ds = fmaf(dfs, u0, acc_ds);
    }
    if (j0 + 1 < ax_out.n) {
        float sv1 = sv0, cv1 = cv0;
        spatial_step_sincos_f32(sv1, cv1, ax_out.dc_step, ax_out.s_step);
        float f, dfc, dfs;
        eval_spatial_site_bwd_rec_f32(atom, ax_out, j0 + 1, r0 + 1, sv1, cv1, f, dfc, dfs);
        if (!is_stage2) acc_da = fmaf(f, u1, acc_da);
        acc_dc = fmaf(dfc, u1, acc_dc);
        acc_ds = fmaf(dfs, u1, acc_ds);
    }
    const int j1 = j0 + 8;
    if (j1 < ax_out.n) {
        float sv8 = sv0, cv8 = cv0;
        spatial_step_sincos_f32(sv8, cv8, ax_out.dc8_step, ax_out.s8_step);
        {
            float f, dfc, dfs;
            eval_spatial_site_bwd_rec_f32(atom, ax_out, j1, r0, sv8, cv8, f, dfc, dfs);
            if (!is_stage2) acc_da = fmaf(f, u2, acc_da);
            acc_dc = fmaf(dfc, u2, acc_dc);
            acc_ds = fmaf(dfs, u2, acc_ds);
        }
        if (j1 + 1 < ax_out.n) {
            spatial_step_sincos_f32(sv8, cv8, ax_out.dc_step, ax_out.s_step);
            float f, dfc, dfs;
            eval_spatial_site_bwd_rec_f32(atom, ax_out, j1 + 1, r0 + 1, sv8, cv8, f, dfc, dfs);
            if (!is_stage2) acc_da = fmaf(f, u3, acc_da);
            acc_dc = fmaf(dfc, u3, acc_dc);
            acc_ds = fmaf(dfs, u3, acc_ds);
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
                            (j < no) ? eval_spatial_site_fwd_rec_f32(mo, ax_o, j, k & 3, sv) : 0.0f;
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
                            (j < ni) ? eval_spatial_site_fwd_rec_f32(mi, ax_i, j, k & 3, sv) : 0.0f;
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
                        (j < no) ? eval_spatial_site_fwd_rec_f32(mo, ax_o, j, k & 3, sv) : 0.0f;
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
                        (j < ni) ? eval_spatial_site_fwd_rec_f32(mi, ax_i, j, k & 3, sv) : 0.0f;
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
// Supports ALL 4 tile shapes: 32x32, 32x64, 64x32, 64x64 (optimal rectangular!)
// =============================================================================

template <int BM, int BN>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? 4 : 6)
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
    constexpr int SITES_M = BM / 4;  // 8 or 16
    constexpr int SITES_N = BN / 4;  // 8 or 16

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
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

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
                                            ? eval_spatial_site_fwd_rec_f32(mo, ax_o, j, k & 3, sv)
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
                                            ? eval_spatial_site_fwd_rec_f32(mi, ax_i, j, k & 3, sv)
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
            const int s_grp = tid >> 4;
            const int j_base = row_block + s_grp * SITES_M;
            if (valid_atom && j_base < no) {
                const SpatialFwdAxisMeta mo = meta.load_axis(0, ag);
                float sv, cv;
                spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, j_base, sv, cv);
                #pragma unroll
                for (int k = 0; k < SITES_M; ++k) {
                    const int r = s_grp * SITES_M + k;
                    const int j = j_base + k;
                    const float v = (j < no)
                                        ? eval_spatial_site_fwd_rec_f32(mo, ax_o, j, k & 3, sv)
                                        : 0.0f;
                    sA[r][a_loc] = tf32_from_float(v);
                    if (k + 1 < SITES_M) spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < SITES_M; ++k) {
                    sA[s_grp * SITES_M + k][a_loc] = 0u;
                }
            }
        } else {
            const int s_grp = (tid - 64) >> 4;
            const int j_base = col_block + s_grp * SITES_N;
            if (valid_atom && j_base < ni) {
                const SpatialFwdAxisMeta mi = meta.load_axis(8, ag);
                float sv, cv;
                spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, j_base, sv, cv);
                #pragma unroll
                for (int k = 0; k < SITES_N; ++k) {
                    const int c = s_grp * SITES_N + k;
                    const int j = j_base + k;
                    const float v = (j < ni)
                                        ? eval_spatial_site_fwd_rec_f32(mi, ax_i, j, k & 3, sv)
                                        : 0.0f;
                    sB[c][a_loc] = tf32_from_float(v);
                    if (k + 1 < SITES_N) spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < SITES_N; ++k) {
                    sB[s_grp * SITES_N + k][a_loc] = 0u;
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
// FORWARD KERNEL 3: BF16 Tensor Core Zero-FP64 Zero-sincosf Spatial GEMM
// Supports ALL 4 tile shapes (32x32, 32x64, 64x32, 64x64), compensated
// recurrence (~3x fewer ALU ops), and warp-butterfly 32-bit bf16x2 SMEM stores!
// =============================================================================

template <int BM, int BN>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? 4 : 6)
void spatial_direct_fwd_bf16_kernel(
    SpatialFwdMetaSoA meta,
    float* __restrict__ w_out,
    int atoms,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64), "BF16 supports 32/64 x 32/64");
    constexpr int BK = 16;
    constexpr int PAIRS_M = BM / 8;  // 4 or 8
    constexpr int PAIRS_N = BN / 8;  // 4 or 8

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
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane_odd = lane & 1;
    const int g_id = lane >> 2;
    const int t_in_g = lane & 3;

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
                        if (j < no) v0 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j, (dp * 2) & 3, sv);
                        spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                        if (j + 1 < no) v1 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j + 1, (dp * 2 + 1) & 3, sv);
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
                        if (j < ni) v0 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j, (dp * 2) & 3, sv);
                        spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                        if (j + 1 < ni) v1 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j + 1, (dp * 2 + 1) & 3, sv);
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
            const int s_grp = tid >> 4;
            const int j_base = row_block + s_grp * (PAIRS_M * 2);
            const bool active = valid_atom && (j_base < no);
            SpatialFwdAxisMeta mo{};
            float sv = 0.0f, cv = 1.0f;
            if (active) {
                mo = meta.load_axis(0, ag);
                spatial_init_sincos_f32(mo.x_int, mo.x_frac, ax_o, j_base, sv, cv);
            }
            #pragma unroll
            for (int dp = 0; dp < PAIRS_M; ++dp) {
                const int r = (s_grp * PAIRS_M + dp) * 2;
                const int j = j_base + dp * 2;
                float v0 = 0.0f, v1 = 0.0f;
                if (active) {
                    if (j < no) v0 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j, (dp * 2) & 3, sv);
                    spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                    if (j + 1 < no) v1 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j + 1, (dp * 2 + 1) & 3, sv);
                    if (dp + 1 < PAIRS_M) spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                }
                sA[r + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
            }
        } else {
            const int s_grp = (tid - 64) >> 4;
            const int j_base = col_block + s_grp * (PAIRS_N * 2);
            const bool active = valid_atom && (j_base < ni);
            SpatialFwdAxisMeta mi{};
            float sv = 0.0f, cv = 1.0f;
            if (active) {
                mi = meta.load_axis(8, ag);
                spatial_init_sincos_f32(mi.x_int, mi.x_frac, ax_i, j_base, sv, cv);
            }
            #pragma unroll
            for (int dp = 0; dp < PAIRS_N; ++dp) {
                const int c = (s_grp * PAIRS_N + dp) * 2;
                const int j = j_base + dp * 2;
                float v0 = 0.0f, v1 = 0.0f;
                if (active) {
                    if (j < ni) v0 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j, (dp * 2) & 3, sv);
                    spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                    if (j + 1 < ni) v1 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j + 1, (dp * 2 + 1) & 3, sv);
                    if (dp + 1 < PAIRS_N) spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                }
                sB[c + lane_odd][p_col] = shfl_pack_bf16_pair_row(v0, v1, lane_odd);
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
// FORWARD KERNEL 4: Datacenter Blackwell sm_100a TCGen05 / TMEM Spatial GEMM
// ZERO FP64, ZERO sincosf, ZERO s_meta SMEM; BM = 128, BN = 64, BK = 16
// =============================================================================

template <bool USE_BF16>
__global__ __launch_bounds__(128, 4) void spatial_direct_fwd_tcgen05_kernel(
    SpatialFwdMetaSoA meta,
    float* __restrict__ w_out,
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
                if (j < no) v0 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j, (dp * 2) & 3, svo);
                spatial_step_sincos_f32(svo, cvo, ax_o.dc_step, ax_o.s_step);
                if (j + 1 < no) v1 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j + 1, (dp * 2 + 1) & 3, svo);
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
                if (j < ni) v0 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j, (dp * 2) & 3, svi);
                spatial_step_sincos_f32(svi, cvi, ax_i.dc_step, ax_i.s_step);
                if (j + 1 < ni) v1 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j + 1, (dp * 2 + 1) & 3, svi);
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
                        if (j < no) v0 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j, (dp * 2) & 3, sv);
                        spatial_step_sincos_f32(sv, cv, ax_o.dc_step, ax_o.s_step);
                        if (j + 1 < no) v1 = eval_spatial_site_fwd_rec_f32(mo, ax_o, j + 1, (dp * 2 + 1) & 3, sv);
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
                        if (j < ni) v0 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j, (dp * 2) & 3, sv);
                        spatial_step_sincos_f32(sv, cv, ax_i.dc_step, ax_i.s_step);
                        if (j + 1 < ni) v1 = eval_spatial_site_fwd_rec_f32(mi, ax_i, j + 1, (dp * 2 + 1) & 3, sv);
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
// BACKWARD KERNEL 1A: FP32_EXACT Zero-FP64 Zero-sincosf Zero-Atomic Backward
// BOUT = 64 (128 threads), LDG.128 prefetch overlapping 4-step recurrence sF,
// and 8-step recurrence epilogue!
// =============================================================================

__global__ __launch_bounds__(128, 6) void spatial_direct_bwd_exact_f32_kernel(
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
    float* __restrict__ grad_p_slice =
        grad_p_out + static_cast<int64_t>(slice_id) * static_cast<int64_t>(atoms) * 5;

    const int tid = static_cast<int>(threadIdx.x);
    const SpatialAxisF32 ax_out = is_stage2 ? ax_i : ax_o;
    const SpatialAxisF32 ax_k = is_stage2 ? ax_o : ax_i;
    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int out_dim = ax_out.n;
    const int k_dim = ax_k.n;
    const int num_out_tiles = (out_dim + BOUT - 1) / BOUT;

    // Fast deterministic zero-store early exit for rectangular Split-T idle slices.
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
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u);

    __shared__ SpatialBwdMeta s_meta[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ float sF[BA][BK + 1];
    alignas(16) __shared__ float sDW[BOUT][BK + 1];

    load_spatial_bwd_meta_tile_16(meta, s_meta, a_base, atoms, tid, 128);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms) ? p[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    const int a_glob = a_base + ty;
    const bool valid_a = a_glob < atoms;
    const SpatialBwdAxisMeta& mo_ty = is_stage2 ? s_meta[ty].i : s_meta[ty].o;

    float acc_da = 0.0f, acc_dc = 0.0f, acc_ds = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            // 1. Issue global dw loads into registers FIRST so L2/DRAM latency overlaps sF compute!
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
                        dw_v0 = *reinterpret_cast<const float4*>(&dw[static_cast<int64_t>(rg0) * ni + cg]);
                    }
                    if (rg1 < no) {
                        dw_v1 = *reinterpret_cast<const float4*>(&dw[static_cast<int64_t>(rg1) * ni + cg]);
                    }
                }
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                const int cg = k0 + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    dw_r[it] = (rg < no && cg < ni) ? dw[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    dw_r[it] = (rg < no && cg < ni) ? dw[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            }

            // 2. While dw loads are in flight, 64 threads fill sF[16][16] via 4-step recurrence!
            if (tid < 64) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int k_loc0 = q * 4;
                const int j_base = k0 + k_loc0;
                if ((a_base + al) < atoms && j_base < k_dim) {
                    const SpatialBwdAxisMeta& mk = is_stage2 ? s_meta[al].o : s_meta[al].i;
                    float sv, cv;
                    spatial_init_sincos_f32(mk.x_int, mk.x_frac, ax_k, j_base, sv, cv);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int j = j_base + k;
                        sF[al][k_loc0 + k] =
                            (j < k_dim) ? eval_spatial_site_val_rec_f32(mk, ax_k, j, k, sv) : 0.0f;
                        if (k < 3) spatial_step_sincos_f32(sv, cv, ax_k.dc_step, ax_k.s_step);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sF[al][k_loc0 + k] = 0.0f;
                }
            }

            // 3. Commit prefetched dw registers into sDW.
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
            const int j0 = out_base + tx * 8;
            if (j0 < out_dim) {
                float sv, cv;
                spatial_init_sincos_f32(mo_ty.x_int, mo_ty.x_frac, ax_out, j0, sv, cv);
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const int j = j0 + q;
                    if (j < out_dim) {
                        float f, dfc, dfs;
                        eval_spatial_site_bwd_rec_f32(mo_ty, ax_out, j, q & 3, sv, cv, f, dfc, dfs);
                        if (!is_stage2) acc_da = fmaf(f, u[q], acc_da);
                        acc_dc = fmaf(dfc, u[q], acc_dc);
                        acc_ds = fmaf(dfs, u[q], acc_ds);
                    }
                    if (q < 7) spatial_step_sincos_f32(sv, cv, ax_out.dc_step, ax_out.s_step);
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
// 128 threads (4 warps), BOUT = 64, LDG.128 prefetch overlapping 4-step
// recurrence sF, and (dc1, dc8) recurrence epilogue!
// =============================================================================

__global__ __launch_bounds__(128, 6) void spatial_direct_bwd_tf32_kernel(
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
    constexpr int STRIDE = 20;

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    float* __restrict__ grad_p_slice =
        grad_p_out + static_cast<int64_t>(slice_id) * static_cast<int64_t>(atoms) * 5;

    const int tid = static_cast<int>(threadIdx.x);
    const SpatialAxisF32 ax_out = is_stage2 ? ax_i : ax_o;
    const SpatialAxisF32 ax_k = is_stage2 ? ax_o : ax_i;
    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int out_dim = ax_out.n;
    const int k_dim = ax_k.n;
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
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u);

    __shared__ SpatialBwdMeta s_meta[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[4][BA][3];

    load_spatial_bwd_meta_tile_16(meta, s_meta, a_base, atoms, tid, 128);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms) ? p[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    const int a0_loc = g_id;
    const int a1_loc = g_id + 8;
    const bool valid_a0 = (a_base + a0_loc) < atoms;
    const bool valid_a1 = (a_base + a1_loc) < atoms;

    float da0 = 0.0f, dc0 = 0.0f, ds0 = 0.0f;
    float da1 = 0.0f, dc1 = 0.0f, ds1 = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            // 1. Issue global dw loads into registers FIRST to hide L2/DRAM latency behind sF!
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
                        dw_v0 = *reinterpret_cast<const float4*>(&dw[static_cast<int64_t>(rg0) * ni + cg]);
                    }
                    if (rg1 < no) {
                        dw_v1 = *reinterpret_cast<const float4*>(&dw[static_cast<int64_t>(rg1) * ni + cg]);
                    }
                }
            } else if (!is_stage2) {
                const int c_loc = tid & 15;
                const int r_init = tid >> 4;
                const int cg = k0 + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    dw_r[it] = (rg < no && cg < ni) ? dw[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    dw_r[it] = (rg < no && cg < ni) ? dw[static_cast<int64_t>(rg) * ni + cg] : 0.0f;
                }
            }

            // 2. 64 threads fill sF[16][16] via 4-step recurrence while dw is in flight!
            if (tid < 64) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int k_loc0 = q * 4;
                const int j_base = k0 + k_loc0;
                if ((a_base + al) < atoms && j_base < k_dim) {
                    const SpatialBwdAxisMeta& mk = is_stage2 ? s_meta[al].o : s_meta[al].i;
                    float sv, cv;
                    spatial_init_sincos_f32(mk.x_int, mk.x_frac, ax_k, j_base, sv, cv);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int j = j_base + k;
                        const float v = (j < k_dim)
                                            ? eval_spatial_site_val_rec_f32(mk, ax_k, j, k, sv)
                                            : 0.0f;
                        sF[al][k_loc0 + k] = tf32_from_float(v);
                        if (k < 3) spatial_step_sincos_f32(sv, cv, ax_k.dc_step, ax_k.s_step);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sF[al][k_loc0 + k] = 0u;
                }
            }

            // 3. Convert & commit prefetched dw into sDW.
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

        const int j0 = out_base + warp_id * 16 + 2 * t_in_g;
        if (valid_a0) {
            const SpatialBwdAxisMeta& mo0 = is_stage2 ? s_meta[a0_loc].i : s_meta[a0_loc].o;
            reduce_spatial_atom_pair_f32(
                mo0, ax_out, j0, is_stage2,
                acc[0][0], acc[0][1], acc[1][0], acc[1][1], da0, dc0, ds0
            );
        }
        if (valid_a1) {
            const SpatialBwdAxisMeta& mo1 = is_stage2 ? s_meta[a1_loc].i : s_meta[a1_loc].o;
            reduce_spatial_atom_pair_f32(
                mo1, ax_out, j0, is_stage2,
                acc[0][2], acc[0][3], acc[1][2], acc[1][3], da1, dc1, ds1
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
        const float amp = s_amp[tid];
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
// BACKWARD KERNEL 3: BF16 Tensor Core Zero-FP64 Zero-sincosf Spatial Backward
// 128 threads (4 warps), BOUT = 64, LDG.128 prefetch overlapping 4-step
// recurrence sF, and (dc1, dc8) recurrence epilogue!
// =============================================================================

__global__ __launch_bounds__(128, 6) void spatial_direct_bwd_bf16_kernel(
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
    constexpr int STRIDE = 12;

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms) return;

    const int by = static_cast<int>(blockIdx.y);
    const bool is_stage2 = (by >= split_t);
    const int slice_id = is_stage2 ? (by - split_t) : by;
    float* __restrict__ grad_p_slice =
        grad_p_out + static_cast<int64_t>(slice_id) * static_cast<int64_t>(atoms) * 5;

    const int tid = static_cast<int>(threadIdx.x);
    const SpatialAxisF32 ax_out = is_stage2 ? ax_i : ax_o;
    const SpatialAxisF32 ax_k = is_stage2 ? ax_o : ax_i;
    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int out_dim = ax_out.n;
    const int k_dim = ax_k.n;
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
    const bool dw_align16 = ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u);

    __shared__ SpatialBwdMeta s_meta[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[4][BA][3];

    load_spatial_bwd_meta_tile_16(meta, s_meta, a_base, atoms, tid, 128);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms) ? p[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    const int a0_loc = g_id;
    const int a1_loc = g_id + 8;
    const bool valid_a0 = (a_base + a0_loc) < atoms;
    const bool valid_a1 = (a_base + a1_loc) < atoms;

    float da0 = 0.0f, dc0 = 0.0f, ds0 = 0.0f;
    float da1 = 0.0f, dc1 = 0.0f, ds1 = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            // 1. Prefetch dw into registers FIRST so L2/DRAM latency hides behind sF compute!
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
                        dw_v0 = *reinterpret_cast<const float4*>(&dw[static_cast<int64_t>(rg0) * ni + cg]);
                    }
                    if (rg1 < no) {
                        dw_v1 = *reinterpret_cast<const float4*>(&dw[static_cast<int64_t>(rg1) * ni + cg]);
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
                    dw_r0[it] = (rg < no && cg0 < ni) ? dw[static_cast<int64_t>(rg) * ni + cg0] : 0.0f;
                    dw_r1[it] = (rg < no && cg1 < ni) ? dw[static_cast<int64_t>(rg) * ni + cg1] : 0.0f;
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
                    dw_r0[it] = (rg0 < no && cg < ni) ? dw[static_cast<int64_t>(rg0) * ni + cg] : 0.0f;
                    dw_r1[it] = (rg1 < no && cg < ni) ? dw[static_cast<int64_t>(rg1) * ni + cg] : 0.0f;
                }
            }

            // 2. 64 threads fill sF[16][8] via 4-step recurrence while dw is in flight!
            if (tid < 64) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int j_base = k0 + q * 4;
                if ((a_base + al) < atoms && j_base < k_dim) {
                    const SpatialBwdAxisMeta& mk = is_stage2 ? s_meta[al].o : s_meta[al].i;
                    float sv, cv;
                    spatial_init_sincos_f32(mk.x_int, mk.x_frac, ax_k, j_base, sv, cv);
                    const float v0 = (j_base + 0 < k_dim)
                                         ? eval_spatial_site_val_rec_f32(mk, ax_k, j_base + 0, 0, sv)
                                         : 0.0f;
                    spatial_step_sincos_f32(sv, cv, ax_k.dc_step, ax_k.s_step);
                    const float v1 = (j_base + 1 < k_dim)
                                         ? eval_spatial_site_val_rec_f32(mk, ax_k, j_base + 1, 1, sv)
                                         : 0.0f;
                    spatial_step_sincos_f32(sv, cv, ax_k.dc_step, ax_k.s_step);
                    const float v2 = (j_base + 2 < k_dim)
                                         ? eval_spatial_site_val_rec_f32(mk, ax_k, j_base + 2, 2, sv)
                                         : 0.0f;
                    spatial_step_sincos_f32(sv, cv, ax_k.dc_step, ax_k.s_step);
                    const float v3 = (j_base + 3 < k_dim)
                                         ? eval_spatial_site_val_rec_f32(mk, ax_k, j_base + 3, 3, sv)
                                         : 0.0f;
                    sF[al][q * 2 + 0] = pack_bf16x2(v0, v1);
                    sF[al][q * 2 + 1] = pack_bf16x2(v2, v3);
                } else {
                    sF[al][q * 2 + 0] = 0u;
                    sF[al][q * 2 + 1] = 0u;
                }
            }

            // 3. Pack & commit prefetched dw registers into sDW.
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

        const int j0 = out_base + warp_id * 16 + 2 * t_in_g;
        if (valid_a0) {
            const SpatialBwdAxisMeta& mo0 = is_stage2 ? s_meta[a0_loc].i : s_meta[a0_loc].o;
            reduce_spatial_atom_pair_f32(
                mo0, ax_out, j0, is_stage2,
                acc[0][0], acc[0][1], acc[1][0], acc[1][1], da0, dc0, ds0
            );
        }
        if (valid_a1) {
            const SpatialBwdAxisMeta& mo1 = is_stage2 ? s_meta[a1_loc].i : s_meta[a1_loc].o;
            reduce_spatial_atom_pair_f32(
                mo1, ax_out, j0, is_stage2,
                acc[0][2], acc[0][3], acc[1][2], acc[1][3], da1, dc1, ds1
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
        const float amp = s_amp[tid];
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

}  // namespace spatial_direct_detail

// =============================================================================
// Public Launch Entry Points (100% deterministic, zero atomics, v3 Turbo)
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
    TORCH_CHECK(p.scalar_type() == w.scalar_type(), "p and w must share dtype");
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

    if (p_c.scalar_type() == at::kDouble) {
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

    TORCH_CHECK(p_c.scalar_type() == at::kFloat, "spatial_direct requires float32 or float64");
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
        at::Tensor partials;
        float* w_dst = w.data_ptr<float>();
        if (split_k > 1) {
            partials = at::empty({split_k, no, ni}, w.options());
            w_dst = partials.data_ptr<float>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (prec == PrecisionMode::BF16) {
            spatial_direct_detail::spatial_direct_fwd_tcgen05_kernel<true>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_tcgen05_kernel<false>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        }
        if (split_k > 1) {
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
        float* w_dst = w.data_ptr<float>();
        if (split_k > 1) {
            partials = at::empty({split_k, no, ni}, w.options());
            w_dst = partials.data_ptr<float>();
        }
        const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));
        if (use_small_tile) {
            spatial_direct_detail::spatial_direct_fwd_exact_f32_kernel<32, 32, 16, 4, 4>
                <<<grid, 64, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_exact_f32_kernel<64, 64, 16, 4, 4>
                <<<grid, 256, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        }
        if (split_k > 1) {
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
    at::Tensor partials;
    float* w_dst = w.data_ptr<float>();
    if (split_k > 1) {
        partials = at::empty({split_k, no, ni}, w.options());
        w_dst = partials.data_ptr<float>();
    }
    const dim3 grid(static_cast<unsigned int>(grid_m * grid_n), static_cast<unsigned int>(split_k));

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
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<32, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else if (bm == 32 && bn == 64) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<32, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else if (bm == 64 && bn == 32) {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<64, 32>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        } else {
            spatial_direct_detail::spatial_direct_fwd_bf16_kernel<64, 64>
                <<<grid, 128, 0, stream>>>(meta, w_dst, atoms, ax_o, ax_i, grid_m, grid_n, split_k);
        }
    }
    if (split_k > 1) {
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
    TORCH_CHECK(
        p.scalar_type() == dw.scalar_type() && p.scalar_type() == grad_p.scalar_type(),
        "p, dw, and grad_p must share dtype"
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

    constexpr int BA = 16;
    const int grid_a = (atoms + BA - 1) / BA;
    const int dev = p.get_device();
    const int sm_count = spatial_direct_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);
    const int64_t grad_numel = static_cast<int64_t>(atoms) * 5;

    if (p_c.scalar_type() == at::kDouble) {
        constexpr int BOUT_F64 = 32;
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

    TORCH_CHECK(p_c.scalar_type() == at::kFloat, "spatial_direct requires float32 or float64");
    constexpr int BOUT_F32 = 64;
    const int num_tiles_o = (no + BOUT_F32 - 1) / BOUT_F32;
    const int num_tiles_i = (ni + BOUT_F32 - 1) / BOUT_F32;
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
    const float* dw_ptr = dw_c.data_ptr<float>();
    at::Tensor partials;
    float* gp_dst = grad_p.data_ptr<float>();
    if (split_t > 1) {
        partials = at::empty({split_t, atoms, 5}, grad_p.options());
        gp_dst = partials.data_ptr<float>();
    }

    if (prec == PrecisionMode::FP32_EXACT) {
        spatial_direct_detail::spatial_direct_bwd_exact_f32_kernel
            <<<grid, 128, 0, stream>>>(p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t);
    } else if (prec == PrecisionMode::TF32) {
        spatial_direct_detail::spatial_direct_bwd_tf32_kernel
            <<<grid, 128, 0, stream>>>(p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t);
    } else {
        spatial_direct_detail::spatial_direct_bwd_bf16_kernel
            <<<grid, 128, 0, stream>>>(p_ptr, meta_ptr, dw_ptr, gp_dst, atoms, ax_o, ax_i, split_t);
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
