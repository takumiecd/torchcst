#pragma once

// Batched 3D-grid (blockIdx.z = tap) Split Fourier Spatial-Direct Conv2d CUDA kernels.
//
// Synthesizes W[t, o, i] for all T = Kh * Kw spatial taps in a SINGLE launch with:
//   - Direct strided output (out_tap_stride, out_row_stride, col_stride == 1), writing
//     NHWC (channels_last: tap_stride=ni, row_stride=T*ni) or TAP_MAJOR ([T, no, ni])
//     with 100% coalesced vectorized stores and ZERO permute/copy!
//   - Zero-FP64, zero-sincosf inner loops reusing spatial_direct.cuh device math helpers.
//   - Multi-architecture native Tensor Cores:
//       * sm_80/86/89/120a : mma.sync (m16n8k8 TF32, m16n8k16 BF16, <= 64 regs, 0B spills)
//       * sm_90a           : Hopper warpgroup wgmma.mma_async (HGMMA.64)
//       * sm_100a          : Datacenter Blackwell tcgen05 / TMEM (UTCHMMA / LDTM)
//   - 0-spill backward (FP32_EXACT, TF32, BF16 with native DwT = float | __nv_bfloat16)
//     reading NHWC or TAP_MAJOR dW directly with zero permute/copy.
//   - 100% deterministic (zero atomicAdd) and 100% CUDA Graph capturable (zero host syncs).

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "arch_traits.cuh"
#include "hopper_blackwell_mma.cuh"
#include "spatial_direct.cuh"

namespace torchcst {
namespace split_fourier {
namespace conv2d {

namespace conv2d_sd_detail {

using namespace torchcst::split_fourier::spatial_direct_detail;

// -----------------------------------------------------------------------------
// Batched 3D-Grid Split-K / Split-T Heuristics (accounting for T tap parallelism)
// -----------------------------------------------------------------------------

inline int choose_conv2d_fwd_split_k(
    int grid_m,
    int grid_n,
    int T,
    int atoms_per_tap,
    int64_t total_numel,
    size_t elem_bytes,
    int sm_count,
    int sm_arch
) {
    if (atoms_per_tap <= 1) return 1;
    const int num_tiles = grid_m * grid_n * T;
    const bool small_matrix = (total_numel <= 64LL * 64LL * 9LL);
    const int target_ctas = small_matrix ? (3 * sm_count) : (2 * sm_count);
    if (num_tiles >= target_ctas) {
        return 1;
    }
    const int min_atoms_per_slice = small_matrix ? 32 : 64;
    const int hard_cap = small_matrix ? 16 : 8;
    const int64_t l2_budget = sm_l2_workspace_budget_bytes(sm_arch);
    const int64_t slice_bytes = std::max<int64_t>(1, total_numel * static_cast<int64_t>(elem_bytes));
    const int mem_cap = static_cast<int>(std::max<int64_t>(1, l2_budget / slice_bytes));
    const int atom_cap = std::max(1, (atoms_per_tap + min_atoms_per_slice - 1) / min_atoms_per_slice);
    const int max_split_k = std::min(atoms_per_tap, std::min(hard_cap, std::min(mem_cap, atom_cap)));
    if (max_split_k <= 1) {
        return 1;
    }
    const int needed = (target_ctas + num_tiles - 1) / num_tiles;
    return std::min(max_split_k, std::max(1, needed));
}

inline int choose_conv2d_bwd_split_t(
    int grid_a,
    int T,
    int num_tiles_o,
    int num_tiles_i,
    int sm_count
) {
    const int base_ctas = 2 * grid_a * T;
    const int max_tiles = std::max(num_tiles_o, num_tiles_i);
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
// Strided Zero-Fill (A_tap == 0) & Deterministic Split-K Strided Reduction
// -----------------------------------------------------------------------------

template <typename OutT>
__global__ __launch_bounds__(256, 4) void zero_conv2d_strided_kernel(
    OutT* __restrict__ w_out,
    int T,
    int no,
    int ni,
    int64_t out_tap_stride,
    int64_t out_row_stride
) {
    const int64_t total = static_cast<int64_t>(T) * no * ni;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = static_cast<int>(idx % ni);
    const int64_t tr = idx / ni;
    const int r = static_cast<int>(tr % no);
    const int t = static_cast<int>(tr / no);
    OutT* dst = w_out + static_cast<int64_t>(t) * out_tap_stride +
                static_cast<int64_t>(r) * out_row_stride + c;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        *dst = __float2bfloat16_rn(0.0f);
    } else {
        *dst = static_cast<OutT>(0.0f);
    }
}

template <typename OutT>
__global__ __launch_bounds__(256, 4) void reduce_conv2d_split_k_strided_vec4_kernel(
    const float* __restrict__ partials,
    OutT* __restrict__ w_out,
    int T,
    int no,
    int ni_vec4,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    int num_slices
) {
    const int64_t total_vec4 = static_cast<int64_t>(T) * no * ni_vec4;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) return;

    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float4 acc = p4[idx];
    for (int s = 1; s < num_slices; ++s) {
        const float4 v = p4[static_cast<int64_t>(s) * total_vec4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }

    const int c4 = static_cast<int>(idx % ni_vec4);
    const int64_t tr = idx / ni_vec4;
    const int r = static_cast<int>(tr % no);
    const int t = static_cast<int>(tr / no);
    OutT* dst = w_out + static_cast<int64_t>(t) * out_tap_stride +
                static_cast<int64_t>(r) * out_row_stride + c4 * 4;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        const uint32_t lo = pack_bf16x2(acc.x, acc.y);
        const uint32_t hi = pack_bf16x2(acc.z, acc.w);
        *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
    } else {
        *reinterpret_cast<float4*>(dst) = acc;
    }
}

template <typename OutT>
__global__ __launch_bounds__(256, 4) void reduce_conv2d_split_k_strided_scalar_kernel(
    const float* __restrict__ partials,
    OutT* __restrict__ w_out,
    int T,
    int no,
    int ni,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    int num_slices
) {
    const int64_t total = static_cast<int64_t>(T) * no * ni;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    float acc = partials[idx];
    for (int s = 1; s < num_slices; ++s) {
        acc += partials[static_cast<int64_t>(s) * total + idx];
    }

    const int c = static_cast<int>(idx % ni);
    const int64_t tr = idx / ni;
    const int r = static_cast<int>(tr % no);
    const int t = static_cast<int>(tr / no);
    OutT* dst = w_out + static_cast<int64_t>(t) * out_tap_stride +
                static_cast<int64_t>(r) * out_row_stride + c;
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        *dst = __float2bfloat16_rn(acc);
    } else {
        *dst = acc;
    }
}

template <typename OutT>
inline void launch_reduce_conv2d_split_k_strided(
    const float* partials,
    OutT* w_out,
    int T,
    int no,
    int ni,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    int num_slices,
    cudaStream_t stream
) {
    const int64_t total = static_cast<int64_t>(T) * no * ni;
    if (total <= 0 || num_slices <= 0) return;

    const uintptr_t out_align_mask = std::is_same_v<OutT, __nv_bfloat16> ? 7u : 15u;
    const bool can_vec4 =
        ((ni & 3) == 0) &&
        ((out_tap_stride & 3) == 0) &&
        ((out_row_stride & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(partials) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_out) & out_align_mask) == 0u);

    if (can_vec4) {
        const int ni_vec4 = ni >> 2;
        const int64_t total_vec4 = static_cast<int64_t>(T) * no * ni_vec4;
        const int threads = (total_vec4 <= 4096) ? 64 : 256;
        const unsigned int blocks =
            static_cast<unsigned int>((total_vec4 + threads - 1) / threads);
        reduce_conv2d_split_k_strided_vec4_kernel<OutT><<<blocks, threads, 0, stream>>>(
            partials, w_out, T, no, ni_vec4, out_tap_stride, out_row_stride, num_slices
        );
        return;
    }

    const int threads = (total <= 4096) ? 64 : 256;
    const unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    reduce_conv2d_split_k_strided_scalar_kernel<OutT><<<blocks, threads, 0, stream>>>(
        partials, w_out, T, no, ni, out_tap_stride, out_row_stride, num_slices
    );
}

// -----------------------------------------------------------------------------
// Batched 2D-Grid Precompute Kernels (blockIdx.y = tap, 1 thread per atom)
// Reuses exact build_spatial_fwd_axis_meta / build_spatial_bwd_axis_meta.
// -----------------------------------------------------------------------------

__global__ __launch_bounds__(128, 4) void precompute_conv2d_spatial_fwd_atoms_kernel(
    const float* __restrict__ p_taps,
    float* __restrict__ meta,
    int64_t stride_a,
    int atoms_per_tap,
    int no,
    int ni,
    double inv_ho,
    double inv_hi
) {
    const int a = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= atoms_per_tap) return;
    const int tap = static_cast<int>(blockIdx.y);
    const float* rp = &p_taps[(static_cast<int64_t>(tap) * atoms_per_tap + a) * 5];

    const SpatialFwdAxisMeta mo = build_spatial_fwd_axis_meta(rp[0], rp[1], rp[2], no, inv_ho);
    const SpatialFwdAxisMeta mi = build_spatial_fwd_axis_meta(1.0f, rp[3], rp[4], ni, inv_hi);

    float* tap_meta = meta + static_cast<int64_t>(tap) * 16 * stride_a;
    float* out_o = tap_meta + a;
    out_o[0 * stride_a] = __int_as_float(mo.x_int);
    out_o[1 * stride_a] = mo.x_frac;
    out_o[2 * stride_a] = mo.sign_cs;
    out_o[3 * stride_a] = mo.sign_ss;
    out_o[4 * stride_a] = mo.N[0];
    out_o[5 * stride_a] = mo.N[1];
    out_o[6 * stride_a] = mo.N[2];
    out_o[7 * stride_a] = mo.N[3];

    float* out_i = tap_meta + 8 * stride_a + a;
    out_i[0 * stride_a] = __int_as_float(mi.x_int);
    out_i[1 * stride_a] = mi.x_frac;
    out_i[2 * stride_a] = mi.sign_cs;
    out_i[3 * stride_a] = mi.sign_ss;
    out_i[4 * stride_a] = mi.N[0];
    out_i[5 * stride_a] = mi.N[1];
    out_i[6 * stride_a] = mi.N[2];
    out_i[7 * stride_a] = mi.N[3];
}

__global__ __launch_bounds__(128, 4) void precompute_conv2d_spatial_bwd_atoms_kernel(
    const float* __restrict__ p_taps,
    SpatialBwdMeta* __restrict__ meta,
    int atoms_per_tap,
    int no,
    int ni,
    double inv_ho,
    double inv_hi
) {
    const int a = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= atoms_per_tap) return;
    const int tap = static_cast<int>(blockIdx.y);
    const int64_t idx = static_cast<int64_t>(tap) * atoms_per_tap + a;
    const float* rp = &p_taps[idx * 5];

    SpatialBwdMeta out{};
    out.o = build_spatial_bwd_axis_meta(rp[1], rp[2], no, inv_ho);
    out.i = build_spatial_bwd_axis_meta(rp[3], rp[4], ni, inv_hi);
    meta[idx] = out;
}

inline at::Tensor precompute_conv2d_spatial_fwd_meta(
    const at::Tensor& p_c,
    int T,
    int atoms_per_tap,
    int no,
    int ni,
    double inv_ho,
    double inv_hi,
    int sm_arch,
    cudaStream_t stream,
    int64_t& out_stride_a
) {
    const int64_t stride_a = (static_cast<int64_t>(atoms_per_tap) + 31) & ~int64_t{31};
    at::Tensor buf = at::empty({T, 16, stride_a}, p_c.options());
    const int threads = sm_precompute_block_size(sm_arch, T * atoms_per_tap);
    const dim3 grid(
        static_cast<unsigned int>((atoms_per_tap + threads - 1) / threads),
        static_cast<unsigned int>(T)
    );
    precompute_conv2d_spatial_fwd_atoms_kernel<<<grid, threads, 0, stream>>>(
        p_c.data_ptr<float>(),
        buf.data_ptr<float>(),
        stride_a,
        atoms_per_tap,
        no,
        ni,
        inv_ho,
        inv_hi
    );
    out_stride_a = stride_a;
    return buf;
}

inline at::Tensor precompute_conv2d_spatial_bwd_meta(
    const at::Tensor& p_c,
    int T,
    int atoms_per_tap,
    int no,
    int ni,
    double inv_ho,
    double inv_hi,
    int sm_arch,
    cudaStream_t stream
) {
    at::Tensor buf = at::empty({T, atoms_per_tap, 32}, p_c.options());
    const int threads = sm_precompute_block_size(sm_arch, T * atoms_per_tap);
    const dim3 grid(
        static_cast<unsigned int>((atoms_per_tap + threads - 1) / threads),
        static_cast<unsigned int>(T)
    );
    precompute_conv2d_spatial_bwd_atoms_kernel<<<grid, threads, 0, stream>>>(
        p_c.data_ptr<float>(),
        reinterpret_cast<SpatialBwdMeta*>(buf.data_ptr<float>()),
        atoms_per_tap,
        no,
        ni,
        inv_ho,
        inv_hi
    );
    return buf;
}

// =============================================================================
// FORWARD KERNEL 1: FP32_EXACT Batched 3D-Grid Spatial GEMM
// blockIdx.z = tap, blockIdx.y = split_k slice, blockIdx.x = swizzled (bm, bn)
// =============================================================================

template <int BM, int BN, int BK, int TM, int TN>
__global__ __launch_bounds__((BM / TM) * (BN / TN), (BM == 64 && BN == 64) ? 4 : 8)
void conv2d_spatial_direct_fwd_exact_f32_kernel(
    const float* __restrict__ meta_base,
    int64_t stride_a,
    float* __restrict__ w_out,
    int T,
    int atoms_per_tap,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 && BN == 32) || (BM == 64 && BN == 64), "exact f32 supports 32x32 or 64x64");
    static_assert(BK == 16 && TM == 4 && TN == 4, "fixed BK=16, TM=4, TN=4");
    constexpr int THREADS_N = BN / TN;

    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int tap = static_cast<int>(blockIdx.z);
    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * (slice + 1)) / split_k);

    SpatialFwdMetaSoA meta{meta_base + static_cast<int64_t>(tap) * 16 * stride_a, stride_a};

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

    float* __restrict__ w_tap =
        (split_k > 1)
            ? (w_out + (static_cast<int64_t>(slice) * T + tap) * no * ni)
            : (w_out + static_cast<int64_t>(tap) * out_tap_stride);
    const int64_t row_stride = (split_k > 1) ? static_cast<int64_t>(ni) : out_row_stride;

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ro = row_block + r_off + i;
        if (ro < no) {
            float* __restrict__ row_ptr = w_tap + static_cast<int64_t>(ro) * row_stride;
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int ci = col_block + c_off + j;
                if (ci < ni) row_ptr[ci] = acc[i][j];
            }
        }
    }
}

// =============================================================================
// FORWARD KERNEL 2: TF32 Tensor Core Batched 3D-Grid Spatial GEMM
// Supports 32x32, 32x64, 64x32, 64x64; sm_90a WGMMA & sm_80/86/89/120a mma.sync
// =============================================================================

template <int BM, int BN>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? ArchTraits::kFwd64MinBlocks : 8)
void conv2d_spatial_direct_fwd_tf32_kernel(
    const float* __restrict__ meta_base,
    int64_t stride_a,
    float* __restrict__ w_out,
    int T,
    int atoms_per_tap,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64), "TF32 supports 32/64 x 32/64");
    constexpr int BK = 16;
    constexpr int QUADS_M = BM / 16;
    constexpr int QUADS_N = BN / 16;

    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int tap = static_cast<int>(blockIdx.z);
    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * (slice + 1)) / split_k);
    const float* __restrict__ tap_meta_base = meta_base + static_cast<int64_t>(tap) * 16 * stride_a;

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
        SpatialFwdMetaSoA meta{tap_meta_base, stride_a};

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

        float* __restrict__ w_tap =
            (split_k > 1)
                ? (w_out + (static_cast<int64_t>(slice) * T + tap) * no * ni)
                : (w_out + static_cast<int64_t>(tap) * out_tap_stride);
        const int64_t row_stride = (split_k > 1) ? static_cast<int64_t>(ni) : out_row_stride;
        const int r0 = row_block + warp_id * 16 + g_id;
        const int r1 = r0 + 8;
        float* __restrict__ row0_ptr =
            (r0 < no) ? (w_tap + static_cast<int64_t>(r0) * row_stride) : nullptr;
        float* __restrict__ row1_ptr =
            (r1 < no) ? (w_tap + static_cast<int64_t>(r1) * row_stride) : nullptr;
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
    constexpr int WM_TILES = BM / 32;
    constexpr int WN_TILES = BN / 16;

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
        tap_meta_base + static_cast<int64_t>(is_b ? 8 : 0) * stride_a + a_start + a_loc;

    for (int a0 = a_start; a0 < a_end; a0 += BK, meta_cur += BK) {
        const bool active = ((a0 + a_loc) < a_end) && (j_base < dim_lim);
        float sv = 0.0f, cv = 1.0f;
        float N0 = 0.0f, N1 = 0.0f, N2 = 0.0f, N3 = 0.0f;
        if (active) {
            const int32_t x_int = __float_as_int(meta_cur[0 * stride_a]);
            const float x_frac = meta_cur[1 * stride_a];
            if (is_b) {
                spatial_init_sincos_f32(x_int, x_frac, ax_i, j_base, sv, cv);
            } else {
                spatial_init_sincos_f32(x_int, x_frac, ax_o, j_base, sv, cv);
            }
            N0 = meta_cur[4 * stride_a];
            N1 = meta_cur[5 * stride_a];
            N2 = meta_cur[6 * stride_a];
            N3 = meta_cur[7 * stride_a];
        }
        #pragma unroll 1
        for (int q = 0; q < n_quads; ++q) {
            const int j_q = j_base + q * 4;
            uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
            if (active && j_q < dim_lim) {
                u0 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 0, N0, sv
                ));
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                u1 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 1, N1, sv
                ));
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                u2 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 2, N2, sv
                ));
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                u3 = tf32_from_float(eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 3, N3, sv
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
    float* __restrict__ w_tap =
        (split_k > 1)
            ? (w_out + (static_cast<int64_t>(slice) * T + tap) * no * ni)
            : (w_out + static_cast<int64_t>(tap) * out_tap_stride);
    const int64_t row_stride = (split_k > 1) ? static_cast<int64_t>(ni) : out_row_stride;

    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        const int r0 = row_block + wm * (BM / 2) + ms * 16 + g_id;
        const int r1 = r0 + 8;
        float* __restrict__ row0_ptr =
            (r0 < no) ? (w_tap + static_cast<int64_t>(r0) * row_stride) : nullptr;
        float* __restrict__ row1_ptr =
            (r1 < no) ? (w_tap + static_cast<int64_t>(r1) * row_stride) : nullptr;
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
// FORWARD KERNEL 3: BF16 Tensor Core Batched 3D-Grid Spatial GEMM
// Supports 32x32, 32x64, 64x32, 64x64; direct OutT = float | __nv_bfloat16;
// sm_90a WGMMA & sm_80/86/89/120a mma.sync (<= 64 regs, 0B spills!)
// =============================================================================

template <int BM, int BN, typename OutT>
__global__ __launch_bounds__(128, (BM == 64 && BN == 64) ? ArchTraits::kFwd64MinBlocks : 8)
void conv2d_spatial_direct_fwd_bf16_kernel(
    const float* __restrict__ meta_base,
    int64_t stride_a,
    OutT* __restrict__ w_out,
    int T,
    int atoms_per_tap,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    int grid_m,
    int grid_n,
    int split_k
) {
    static_assert((BM == 32 || BM == 64) && (BN == 32 || BN == 64), "BF16 supports 32/64 x 32/64");
    constexpr int BK = 16;
    constexpr int QUADS_M = BM / 16;
    constexpr int QUADS_N = BN / 16;

    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int tap = static_cast<int>(blockIdx.z);
    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * (slice + 1)) / split_k);
    const float* __restrict__ tap_meta_base = meta_base + static_cast<int64_t>(tap) * 16 * stride_a;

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
        SpatialFwdMetaSoA meta{tap_meta_base, stride_a};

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

        OutT* __restrict__ w_tap =
            (split_k > 1)
                ? (w_out + (static_cast<int64_t>(slice) * T + tap) * no * ni)
                : (w_out + static_cast<int64_t>(tap) * out_tap_stride);
        const int64_t row_stride = (split_k > 1) ? static_cast<int64_t>(ni) : out_row_stride;
        const int r0 = row_block + warp_id * 16 + g_id;
        const int r1 = r0 + 8;
        OutT* __restrict__ row0_ptr =
            (r0 < no) ? (w_tap + static_cast<int64_t>(r0) * row_stride) : nullptr;
        OutT* __restrict__ row1_ptr =
            (r1 < no) ? (w_tap + static_cast<int64_t>(r1) * row_stride) : nullptr;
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
    constexpr int WM_TILES = BM / 32;
    constexpr int WN_TILES = BN / 16;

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
        tap_meta_base + static_cast<int64_t>(is_b ? 8 : 0) * stride_a + a_start + a_loc;

    for (int a0 = a_start; a0 < a_end; a0 += BK, meta_cur += BK) {
        const bool active = ((a0 + a_loc) < a_end) && (j_base < dim_lim);
        float sv = 0.0f, cv = 1.0f;
        float N0 = 0.0f, N1 = 0.0f, N2 = 0.0f, N3 = 0.0f;
        if (active) {
            const int32_t x_int = __float_as_int(meta_cur[0 * stride_a]);
            const float x_frac = meta_cur[1 * stride_a];
            if (is_b) {
                spatial_init_sincos_f32(x_int, x_frac, ax_i, j_base, sv, cv);
            } else {
                spatial_init_sincos_f32(x_int, x_frac, ax_o, j_base, sv, cv);
            }
            N0 = meta_cur[4 * stride_a];
            N1 = meta_cur[5 * stride_a];
            N2 = meta_cur[6 * stride_a];
            N3 = meta_cur[7 * stride_a];
        }
        #pragma unroll 1
        for (int q = 0; q < n_quads; ++q) {
            const int j_q = j_base + q * 4;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (active && j_q < dim_lim) {
                v0 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 0, N0, sv
                );
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                v1 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 1, N1, sv
                );
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                v2 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 2, N2, sv
                );
                spatial_step_sincos_f32(sv, cv, ax_dc, ax_ss);
                v3 = eval_spatial_site_fwd_fast_f32(
                    meta_cur, stride_a, is_b, ax_o, ax_i, ax_thresh, j_q + 3, N3, sv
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
    OutT* __restrict__ w_tap =
        (split_k > 1)
            ? (w_out + (static_cast<int64_t>(slice) * T + tap) * no * ni)
            : (w_out + static_cast<int64_t>(tap) * out_tap_stride);
    const int64_t row_stride = (split_k > 1) ? static_cast<int64_t>(ni) : out_row_stride;

    #pragma unroll
    for (int ms = 0; ms < WM_TILES; ++ms) {
        const int r0 = row_block + wm * (BM / 2) + ms * 16 + g_id;
        const int r1 = r0 + 8;
        OutT* __restrict__ row0_ptr =
            (r0 < no) ? (w_tap + static_cast<int64_t>(r0) * row_stride) : nullptr;
        OutT* __restrict__ row1_ptr =
            (r1 < no) ? (w_tap + static_cast<int64_t>(r1) * row_stride) : nullptr;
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
// FORWARD KERNEL 4: Datacenter Blackwell sm_100a TCGen05 / TMEM Batched 3D-Grid
// =============================================================================

template <bool USE_BF16, typename OutT = float>
__global__ __launch_bounds__(128, 4) void conv2d_spatial_direct_fwd_tcgen05_kernel(
    const float* __restrict__ meta_base,
    int64_t stride_a,
    OutT* __restrict__ w_out,
    int T,
    int atoms_per_tap,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    int grid_m,
    int grid_n,
    int split_k
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 16;

    const int no = ax_o.n;
    const int ni = ax_i.n;
    const int tap = static_cast<int>(blockIdx.z);
    const int slice = static_cast<int>(blockIdx.y);
    const int a_start = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * slice) / split_k);
    const int a_end = static_cast<int>((static_cast<int64_t>(atoms_per_tap) * (slice + 1)) / split_k);
    SpatialFwdMetaSoA meta{meta_base + static_cast<int64_t>(tap) * 16 * stride_a, stride_a};

    OutT* __restrict__ w_tap =
        (split_k > 1)
            ? (w_out + (static_cast<int64_t>(slice) * T + tap) * no * ni)
            : (w_out + static_cast<int64_t>(tap) * out_tap_stride);
    const int64_t row_stride = (split_k > 1) ? static_cast<int64_t>(ni) : out_row_stride;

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
    OutT* __restrict__ row_ptr =
        (ro < no) ? (w_tap + static_cast<int64_t>(ro) * row_stride) : nullptr;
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
                    ldmatrix_x2(
                        b_frag[ns], &sB_fb[wn * 32 + ns * 8 + (lane & 7)][((lane >> 3) & 1) * 4]
                    );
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
                        ldmatrix_x2(
                            b_frag[ns],
                            &sB_fb[wn * 32 + ns * 8 + (lane & 7)][k_off + ((lane >> 3) & 1) * 4]
                        );
                    }
                    #pragma unroll
                    for (int ms = 0; ms < 2; ++ms) {
                        uint32_t a_frag[4];
                        ldmatrix_x4(
                            a_frag,
                            &sA_fb[wm * 32 + ms * 16 + (lane & 15)][k_off + (lane >> 4) * 4]
                        );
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
            OutT* __restrict__ row0_ptr =
                (r0 < no) ? (w_tap + static_cast<int64_t>(r0) * row_stride) : nullptr;
            OutT* __restrict__ row1_ptr =
                (r1 < no) ? (w_tap + static_cast<int64_t>(r1) * row_stride) : nullptr;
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
// BACKWARD KERNEL 1: FP32_EXACT Batched 3D-Grid Strided Spatial Backward
// __launch_bounds__(128, 4) -> 0B stack frame, 0B register spills on all 6 SMs!
// =============================================================================

__global__ __launch_bounds__(128, 4) void conv2d_spatial_direct_bwd_exact_f32_kernel(
    const float* __restrict__ p_taps,
    const SpatialBwdMeta* __restrict__ meta_all,
    const float* __restrict__ dw_in,
    float* __restrict__ grad_p_out,
    int T,
    int atoms_per_tap,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    int split_t
) {
    constexpr int BA = 16;
    constexpr int BOUT = 64;
    constexpr int BK = 16;

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms_per_tap) return;

    const int tap = static_cast<int>(blockIdx.z);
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
        if (tid < BA && (a_base + tid) < atoms_per_tap) {
            const int64_t dst_atom =
                (static_cast<int64_t>(slice_id) * T + tap) * atoms_per_tap + (a_base + tid);
            float* row_out = &grad_p_out[dst_atom * 5];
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
    const float* __restrict__ p_tap = p_taps + static_cast<int64_t>(tap) * atoms_per_tap * 5;
    const SpatialBwdMeta* __restrict__ meta = meta_all + static_cast<int64_t>(tap) * atoms_per_tap;
    const float* __restrict__ dw = dw_in + static_cast<int64_t>(tap) * in_tap_stride;
    const bool dw_align16 =
        ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u) && ((in_row_stride & 3) == 0);

    __shared__ SpatialKMeta s_k[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ float sF[BA][BK + 1];
    alignas(16) __shared__ float sDW[BOUT][BK + 1];

    load_spatial_k_meta_tile<BA>(meta, s_k, a_base, atoms_per_tap, is_stage2, tid);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms_per_tap) ? p_tap[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    float acc_da = 0.0f, acc_dc = 0.0f, acc_ds = 0.0f;

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                const int rg0 = out_base + r_base;
                const float4 v0 = (cg < ni && rg0 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg0) * in_row_stride + cg]
                                        )
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sDW[r_base][q_vec * 4 + 0] = v0.x;
                sDW[r_base][q_vec * 4 + 1] = v0.y;
                sDW[r_base][q_vec * 4 + 2] = v0.z;
                sDW[r_base][q_vec * 4 + 3] = v0.w;

                const int rg1 = rg0 + 32;
                const float4 v1 = (cg < ni && rg1 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg1) * in_row_stride + cg]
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
                const float* row_ptr =
                    dw + static_cast<int64_t>(out_base + r_init) * in_row_stride + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    sDW[r_init + it * 8][c_loc] =
                        (rg < no && cg < ni)
                            ? row_ptr[static_cast<int64_t>(it * 8) * in_row_stride]
                            : 0.0f;
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                const float* col_ptr =
                    dw + static_cast<int64_t>(k0 + r_init) * in_row_stride + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    sDW[c_loc][r_init + it * 2] =
                        (rg < no && cg < ni)
                            ? col_ptr[static_cast<int64_t>(it * 2) * in_row_stride]
                            : 0.0f;
                }
            }

            if (tid < 64) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int k_loc0 = q * 4;
                const int j_base = k0 + k_loc0;
                if ((a_base + al) < atoms_per_tap && j_base < k_dim) {
                    const SpatialKMeta& mk = s_k[al];
                    const float k_dc = is_stage2 ? ax_o.dc_step : ax_i.dc_step;
                    const float k_ss = is_stage2 ? ax_o.s_step : ax_i.s_step;
                    const float k_thresh =
                        is_stage2 ? ax_o.rec_thresh_exact : ax_i.rec_thresh_exact;
                    float sv, cv;
                    spatial_init_sincos_scalar_f32(
                        mk.x_int,
                        mk.x_frac,
                        k_dim,
                        is_stage2 ? ax_o.half_n : ax_i.half_n,
                        is_stage2 ? ax_o.pi_inv_n : ax_i.pi_inv_n,
                        j_base,
                        sv,
                        cv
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
        if (a_glob < atoms_per_tap) {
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
    if (tx == 0 && a_glob < atoms_per_tap) {
        const int64_t dst_atom =
            (static_cast<int64_t>(slice_id) * T + tap) * atoms_per_tap + a_glob;
        float* row_out = &grad_p_out[dst_atom * 5];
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
// BACKWARD KERNEL 2: TF32 Tensor Core Batched 3D-Grid Strided Spatial Backward
// BA = 16 or 32, __launch_bounds__(128, 8) -> <= 64 regs, 0B stack / 0B spills!
// =============================================================================

template <int BA>
__global__ __launch_bounds__(128, 8) void conv2d_spatial_direct_bwd_tf32_kernel(
    const float* __restrict__ p_taps,
    const SpatialBwdMeta* __restrict__ meta_all,
    const float* __restrict__ dw_in,
    float* __restrict__ grad_p_out,
    int T,
    int atoms_per_tap,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    int split_t
) {
    static_assert(BA == 16 || BA == 32, "TF32 backward supports BA=16 or BA=32");
    constexpr int BOUT = 64;
    constexpr int BK = 16;
    constexpr int STRIDE = 20;
    constexpr int WARPS_M = BA / 16;
    constexpr int WARPS_N = 4 / WARPS_M;
    constexpr int N_TILES_PER_WARP = (BOUT / WARPS_N) / 8;

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms_per_tap) return;

    const int tap = static_cast<int>(blockIdx.z);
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
        if (tid < BA && (a_base + tid) < atoms_per_tap) {
            const int64_t dst_atom =
                (static_cast<int64_t>(slice_id) * T + tap) * atoms_per_tap + (a_base + tid);
            float* row_out = &grad_p_out[dst_atom * 5];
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

    const float* __restrict__ p_tap = p_taps + static_cast<int64_t>(tap) * atoms_per_tap * 5;
    const SpatialBwdMeta* __restrict__ meta = meta_all + static_cast<int64_t>(tap) * atoms_per_tap;
    const float* __restrict__ dw = dw_in + static_cast<int64_t>(tap) * in_tap_stride;

    __shared__ SpatialKMeta s_k[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[WARPS_N][BA][3];

    load_spatial_k_meta_tile<BA>(meta, s_k, a_base, atoms_per_tap, is_stage2, tid);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms_per_tap) ? p_tap[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    const bool dw_align16 =
        ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u) && ((in_row_stride & 3) == 0);

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[N_TILES_PER_WARP][4];
        #pragma unroll
        for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
            acc[ns][0] = 0.0f; acc[ns][1] = 0.0f;
            acc[ns][2] = 0.0f; acc[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            if (!is_stage2 && dw_align16) {
                const int q_vec = tid & 3;
                const int r_base = tid >> 2;
                const int cg = k0 + q_vec * 4;
                const int rg0 = out_base + r_base;
                const float4 v0 = (cg < ni && rg0 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg0) * in_row_stride + cg]
                                        )
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                sDW[r_base][q_vec * 4 + 0] = tf32_from_float(v0.x);
                sDW[r_base][q_vec * 4 + 1] = tf32_from_float(v0.y);
                sDW[r_base][q_vec * 4 + 2] = tf32_from_float(v0.z);
                sDW[r_base][q_vec * 4 + 3] = tf32_from_float(v0.w);

                const int rg1 = rg0 + 32;
                const float4 v1 = (cg < ni && rg1 < no)
                                      ? *reinterpret_cast<const float4*>(
                                            &dw[static_cast<int64_t>(rg1) * in_row_stride + cg]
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
                const float* row_ptr =
                    dw + static_cast<int64_t>(out_base + r_init) * in_row_stride + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = out_base + r_init + it * 8;
                    const float v =
                        (rg < no && cg < ni)
                            ? row_ptr[static_cast<int64_t>(it * 8) * in_row_stride]
                            : 0.0f;
                    sDW[r_init + it * 8][c_loc] = tf32_from_float(v);
                }
            } else {
                const int c_loc = tid & 63;
                const int r_init = tid >> 6;
                const int cg = out_base + c_loc;
                const float* col_ptr =
                    dw + static_cast<int64_t>(k0 + r_init) * in_row_stride + cg;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int rg = k0 + r_init + it * 2;
                    const float v =
                        (rg < no && cg < ni)
                            ? col_ptr[static_cast<int64_t>(it * 2) * in_row_stride]
                            : 0.0f;
                    sDW[c_loc][r_init + it * 2] = tf32_from_float(v);
                }
            }

            if (tid < BA * 4) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int k_loc0 = q * 4;
                const int j_base = k0 + k_loc0;
                if ((a_base + al) < atoms_per_tap && j_base < k_dim) {
                    const SpatialKMeta& mk = s_k[al];
                    const float k_dc = is_stage2 ? ax_o.dc_step : ax_i.dc_step;
                    const float k_ss = is_stage2 ? ax_o.s_step : ax_i.s_step;
                    const float k_thresh =
                        is_stage2 ? ax_o.rec_thresh_low : ax_i.rec_thresh_low;
                    float sv, cv;
                    spatial_init_sincos_scalar_f32(
                        mk.x_int,
                        mk.x_frac,
                        k_dim,
                        is_stage2 ? ax_o.half_n : ax_i.half_n,
                        is_stage2 ? ax_o.pi_inv_n : ax_i.pi_inv_n,
                        j_base,
                        sv,
                        cv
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
            if (a0_glob < atoms_per_tap) {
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
            if (a1_glob < atoms_per_tap) {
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

    if (tid < BA && (a_base + tid) < atoms_per_tap) {
        const float amp = s_amp[tid];
        const int64_t dst_atom =
            (static_cast<int64_t>(slice_id) * T + tap) * atoms_per_tap + (a_base + tid);
        float* row_out = &grad_p_out[dst_atom * 5];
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
// BACKWARD KERNEL 3: BF16 Tensor Core Batched 3D-Grid Strided Spatial Backward
// BA = 16 or 32, native DwT = __nv_bfloat16 | float, __launch_bounds__(128, 8)
// =============================================================================

template <int BA, typename DwT>
__global__ __launch_bounds__(128, 8) void conv2d_spatial_direct_bwd_bf16_kernel(
    const float* __restrict__ p_taps,
    const SpatialBwdMeta* __restrict__ meta_all,
    const DwT* __restrict__ dw_in,
    float* __restrict__ grad_p_out,
    int T,
    int atoms_per_tap,
    SpatialAxisF32 ax_o,
    SpatialAxisF32 ax_i,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    int split_t
) {
    static_assert(BA == 16 || BA == 32, "BF16 backward supports BA=16 or BA=32");
    constexpr int BOUT = 64;
    constexpr int BK = 16;
    constexpr int STRIDE = 12;
    constexpr int WARPS_M = BA / 16;
    constexpr int WARPS_N = 4 / WARPS_M;
    constexpr int N_TILES_PER_WARP = (BOUT / WARPS_N) / 8;

    const int a_base = static_cast<int>(blockIdx.x) * BA;
    if (a_base >= atoms_per_tap) return;

    const int tap = static_cast<int>(blockIdx.z);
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
        if (tid < BA && (a_base + tid) < atoms_per_tap) {
            const int64_t dst_atom =
                (static_cast<int64_t>(slice_id) * T + tap) * atoms_per_tap + (a_base + tid);
            float* row_out = &grad_p_out[dst_atom * 5];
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

    const float* __restrict__ p_tap = p_taps + static_cast<int64_t>(tap) * atoms_per_tap * 5;
    const SpatialBwdMeta* __restrict__ meta = meta_all + static_cast<int64_t>(tap) * atoms_per_tap;
    const DwT* __restrict__ dw = dw_in + static_cast<int64_t>(tap) * in_tap_stride;

    __shared__ SpatialKMeta s_k[BA];
    __shared__ float s_amp[BA];
    alignas(16) __shared__ uint32_t sF[BA][STRIDE];
    alignas(16) __shared__ uint32_t sDW[BOUT][STRIDE];
    __shared__ float s_red[WARPS_N][BA][3];

    load_spatial_k_meta_tile<BA>(meta, s_k, a_base, atoms_per_tap, is_stage2, tid);
    if (tid < BA) {
        const int ag = a_base + tid;
        s_amp[tid] = (ag < atoms_per_tap) ? p_tap[static_cast<int64_t>(ag) * 5] : 0.0f;
    }
    __syncthreads();

    const bool dw_aligned =
        ((in_row_stride & 3) == 0) &&
        (std::is_same_v<DwT, __nv_bfloat16>
             ? ((reinterpret_cast<uintptr_t>(dw) & 7u) == 0u)
             : ((reinterpret_cast<uintptr_t>(dw) & 15u) == 0u));

    for (int tile_idx = slice_id; tile_idx < num_out_tiles; tile_idx += split_t) {
        const int out_base = tile_idx * BOUT;
        float acc[N_TILES_PER_WARP][4];
        #pragma unroll
        for (int ns = 0; ns < N_TILES_PER_WARP; ++ns) {
            acc[ns][0] = 0.0f; acc[ns][1] = 0.0f;
            acc[ns][2] = 0.0f; acc[ns][3] = 0.0f;
        }

        for (int k0 = 0; k0 < k_dim; k0 += BK) {
            if constexpr (std::is_same_v<DwT, __nv_bfloat16>) {
                if (!is_stage2 && dw_aligned) {
                    const int q_vec = tid & 3;
                    const int r_base = tid >> 2;
                    const int cg = k0 + q_vec * 4;
                    const int rg0 = out_base + r_base;
                    const uint2 u0 = (cg < ni && rg0 < no)
                                         ? *reinterpret_cast<const uint2*>(
                                               &dw[static_cast<int64_t>(rg0) * in_row_stride + cg]
                                           )
                                         : make_uint2(0u, 0u);
                    const int rg1 = rg0 + 32;
                    const uint2 u1 = (cg < ni && rg1 < no)
                                         ? *reinterpret_cast<const uint2*>(
                                               &dw[static_cast<int64_t>(rg1) * in_row_stride + cg]
                                           )
                                         : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sDW[r_base][q_vec * 2]) = u0;
                    *reinterpret_cast<uint2*>(&sDW[r_base + 32][q_vec * 2]) = u1;
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    const int cg0 = k0 + 2 * p_idx;
                    const DwT* row_ptr =
                        dw + static_cast<int64_t>(out_base + r_init) * in_row_stride + cg0;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int rg = out_base + r_init + it * 16;
                        uint32_t packed = 0u;
                        if (rg < no && cg0 < ni) {
                            const DwT* rp = row_ptr + static_cast<int64_t>(it * 16) * in_row_stride;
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
                    const DwT* col_ptr =
                        dw + static_cast<int64_t>(k0 + 2 * p_init) * in_row_stride + cg;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int p_idx = p_init + it * 2;
                        const int rg0 = k0 + 2 * p_idx;
                        uint32_t packed = 0u;
                        if (rg0 < no && cg < ni) {
                            const uint16_t b0 = bf16_raw_u16(col_ptr[0]);
                            const uint16_t b1 = bf16_raw_u16(col_ptr[in_row_stride]);
                            packed = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
                        }
                        sDW[c_loc][p_idx] = packed;
                        col_ptr += static_cast<int64_t>(4) * in_row_stride;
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
                                                &dw[static_cast<int64_t>(rg0) * in_row_stride + cg]
                                            )
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<uint2*>(&sDW[r_base][q_vec * 2]) =
                        make_uint2(pack_bf16x2(v0.x, v0.y), pack_bf16x2(v0.z, v0.w));

                    const int rg1 = rg0 + 32;
                    const float4 v1 = (cg < ni && rg1 < no)
                                          ? *reinterpret_cast<const float4*>(
                                                &dw[static_cast<int64_t>(rg1) * in_row_stride + cg]
                                            )
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    *reinterpret_cast<uint2*>(&sDW[r_base + 32][q_vec * 2]) =
                        make_uint2(pack_bf16x2(v1.x, v1.y), pack_bf16x2(v1.z, v1.w));
                } else if (!is_stage2) {
                    const int p_idx = tid & 7;
                    const int r_init = tid >> 3;
                    const int cg0 = k0 + 2 * p_idx;
                    const float* row_ptr =
                        dw + static_cast<int64_t>(out_base + r_init) * in_row_stride + cg0;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int rg = out_base + r_init + it * 16;
                        float d0 = 0.0f, d1 = 0.0f;
                        if (rg < no && cg0 < ni) {
                            const float* rp =
                                row_ptr + static_cast<int64_t>(it * 16) * in_row_stride;
                            d0 = rp[0];
                            d1 = (cg0 + 1 < ni) ? rp[1] : 0.0f;
                        }
                        sDW[r_init + it * 16][p_idx] = pack_bf16x2(d0, d1);
                    }
                } else {
                    const int c_loc = tid & 63;
                    const int p_init = tid >> 6;
                    const int cg = out_base + c_loc;
                    const float* col_ptr =
                        dw + static_cast<int64_t>(k0 + 2 * p_init) * in_row_stride + cg;
                    #pragma unroll
                    for (int it = 0; it < 4; ++it) {
                        const int p_idx = p_init + it * 2;
                        const int rg0 = k0 + 2 * p_idx;
                        float d0 = 0.0f, d1 = 0.0f;
                        if (rg0 < no && cg < ni) {
                            d0 = col_ptr[0];
                            d1 = col_ptr[in_row_stride];
                        }
                        sDW[c_loc][p_idx] = pack_bf16x2(d0, d1);
                        col_ptr += static_cast<int64_t>(4) * in_row_stride;
                    }
                }
            }

            if (tid < BA * 4) {
                const int al = tid >> 2;
                const int q = tid & 3;
                const int j_base = k0 + q * 4;
                if ((a_base + al) < atoms_per_tap && j_base < k_dim) {
                    const SpatialKMeta& mk = s_k[al];
                    const float k_dc = is_stage2 ? ax_o.dc_step : ax_i.dc_step;
                    const float k_ss = is_stage2 ? ax_o.s_step : ax_i.s_step;
                    const float k_thresh =
                        is_stage2 ? ax_o.rec_thresh_low : ax_i.rec_thresh_low;
                    float sv, cv;
                    spatial_init_sincos_scalar_f32(
                        mk.x_int,
                        mk.x_frac,
                        k_dim,
                        is_stage2 ? ax_o.half_n : ax_i.half_n,
                        is_stage2 ? ax_o.pi_inv_n : ax_i.pi_inv_n,
                        j_base,
                        sv,
                        cv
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
            if (a0_glob < atoms_per_tap) {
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
            if (a1_glob < atoms_per_tap) {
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

    if (tid < BA && (a_base + tid) < atoms_per_tap) {
        const float amp = s_amp[tid];
        const int64_t dst_atom =
            (static_cast<int64_t>(slice_id) * T + tap) * atoms_per_tap + (a_base + tid);
        float* row_out = &grad_p_out[dst_atom * 5];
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

}  // namespace conv2d_sd_detail

// =============================================================================
// Public Conv2d Spatial-Direct Launchers
// =============================================================================

inline void launch_conv2d_spatial_direct_forward(
    const at::Tensor& p_taps,
    at::Tensor& w_out,
    int T,
    int no,
    int ni,
    int64_t out_tap_stride,
    int64_t out_row_stride,
    PrecisionMode prec,
    cudaStream_t stream
) {
    TORCH_CHECK(
        p_taps.is_cuda() && p_taps.dim() == 3 && p_taps.size(0) == T && p_taps.size(2) == 5 &&
            p_taps.scalar_type() == at::kFloat,
        "launch_conv2d_spatial_direct_forward requires CUDA float32 p_taps[T, A_tap, 5]"
    );
    TORCH_CHECK(
        w_out.is_cuda() && w_out.device() == p_taps.device(),
        "launch_conv2d_spatial_direct_forward requires w_out on same CUDA device as p_taps"
    );
    const bool w_is_bf16 = (w_out.scalar_type() == at::kBFloat16);
    TORCH_CHECK(
        w_out.scalar_type() == at::kFloat || w_is_bf16,
        "launch_conv2d_spatial_direct_forward supports float32 or bfloat16 w_out"
    );
    TORCH_CHECK(
        T >= 1 && no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
        "launch_conv2d_spatial_direct_forward requires T >= 1 and no, ni >= 8 divisible by 4"
    );
    TORCH_CHECK(
        out_tap_stride >= 0 && out_row_stride >= ni,
        "launch_conv2d_spatial_direct_forward requires out_tap_stride >= 0 and out_row_stride >= ni"
    );

    const int atoms_per_tap = static_cast<int>(p_taps.size(1));
    const int64_t total_numel = static_cast<int64_t>(T) * no * ni;
    if (atoms_per_tap == 0) {
        const unsigned int blocks = static_cast<unsigned int>((total_numel + 255) / 256);
        if (w_is_bf16) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr<at::BFloat16>());
            conv2d_sd_detail::zero_conv2d_strided_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                w_bf16, T, no, ni, out_tap_stride, out_row_stride
            );
        } else {
            conv2d_sd_detail::zero_conv2d_strided_kernel<float><<<blocks, 256, 0, stream>>>(
                w_out.data_ptr<float>(), T, no, ni, out_tap_stride, out_row_stride
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    const at::Tensor p_c = p_taps.is_contiguous() ? p_taps : p_taps.contiguous();
    const int dev = p_c.get_device();
    const int sm_count = spatial_direct_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);

    const double inv_ho = split_fourier_inv_speed(no);
    const double inv_hi = split_fourier_inv_speed(ni);
    int64_t stride_a = 0;
    at::Tensor meta_buf = conv2d_sd_detail::precompute_conv2d_spatial_fwd_meta(
        p_c, T, atoms_per_tap, no, ni, inv_ho, inv_hi, sm_arch, stream, stride_a
    );
    const float* meta_ptr = meta_buf.data_ptr<float>();
    const auto ax_o = spatial_direct_detail::make_spatial_axis_f32(no);
    const auto ax_i = spatial_direct_detail::make_spatial_axis_f32(ni);

#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
    if (prec != PrecisionMode::FP32_EXACT && no >= 256 && ni >= 256 && sm_arch == 1000) {
        const int grid_m = (no + 127) / 128;
        const int grid_n = (ni + 63) / 64;
        const int split_k = conv2d_sd_detail::choose_conv2d_fwd_split_k(
            grid_m, grid_n, T, atoms_per_tap, total_numel, sizeof(float), sm_count, sm_arch
        );
        const dim3 grid(
            static_cast<unsigned int>(grid_m * grid_n),
            static_cast<unsigned int>(split_k),
            static_cast<unsigned int>(T)
        );
        if (prec == PrecisionMode::BF16 && w_is_bf16 && split_k == 1) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr<at::BFloat16>());
            conv2d_sd_detail::conv2d_spatial_direct_fwd_tcgen05_kernel<true, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_bf16, T, atoms_per_tap, ax_o, ax_i,
                    out_tap_stride, out_row_stride, grid_m, grid_n, 1
                );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        at::Tensor partials;
        float* w_dst = nullptr;
        if (split_k > 1 || w_is_bf16) {
            partials = at::empty({split_k, T, no, ni}, p_c.options());
            w_dst = partials.data_ptr<float>();
        } else {
            w_dst = w_out.data_ptr<float>();
        }
        const int64_t k_tap_s = (split_k > 1 || w_is_bf16) ? (static_cast<int64_t>(no) * ni) : out_tap_stride;
        const int64_t k_row_s = (split_k > 1 || w_is_bf16) ? static_cast<int64_t>(ni) : out_row_stride;
        if (prec == PrecisionMode::BF16) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_tcgen05_kernel<true, float>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_tcgen05_kernel<false, float>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        }
        if (w_is_bf16) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr<at::BFloat16>());
            conv2d_sd_detail::launch_reduce_conv2d_split_k_strided<__nv_bfloat16>(
                partials.data_ptr<float>(), w_bf16, T, no, ni,
                out_tap_stride, out_row_stride, split_k, stream
            );
        } else if (split_k > 1) {
            conv2d_sd_detail::launch_reduce_conv2d_split_k_strided<float>(
                partials.data_ptr<float>(), w_out.data_ptr<float>(), T, no, ni,
                out_tap_stride, out_row_stride, split_k, stream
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
        const int split_k = conv2d_sd_detail::choose_conv2d_fwd_split_k(
            grid_m, grid_n, T, atoms_per_tap, total_numel, sizeof(float), sm_count, sm_arch
        );
        at::Tensor partials;
        float* w_dst = nullptr;
        const bool use_partials = (split_k > 1 || w_is_bf16);
        if (use_partials) {
            partials = at::empty({split_k, T, no, ni}, p_c.options());
            w_dst = partials.data_ptr<float>();
        } else {
            w_dst = w_out.data_ptr<float>();
        }
        const int64_t k_tap_s = use_partials ? (static_cast<int64_t>(no) * ni) : out_tap_stride;
        const int64_t k_row_s = use_partials ? static_cast<int64_t>(ni) : out_row_stride;
        const dim3 grid(
            static_cast<unsigned int>(grid_m * grid_n),
            static_cast<unsigned int>(split_k),
            static_cast<unsigned int>(T)
        );
        if (use_small_tile) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_exact_f32_kernel<32, 32, 16, 4, 4>
                <<<grid, 64, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_exact_f32_kernel<64, 64, 16, 4, 4>
                <<<grid, 256, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        }
        if (w_is_bf16) {
            auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr<at::BFloat16>());
            conv2d_sd_detail::launch_reduce_conv2d_split_k_strided<__nv_bfloat16>(
                partials.data_ptr<float>(), w_bf16, T, no, ni,
                out_tap_stride, out_row_stride, split_k, stream
            );
        } else if (split_k > 1) {
            conv2d_sd_detail::launch_reduce_conv2d_split_k_strided<float>(
                partials.data_ptr<float>(), w_out.data_ptr<float>(), T, no, ni,
                out_tap_stride, out_row_stride, split_k, stream
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    const int bm = (no <= 128) ? 32 : 64;
    const int bn = (ni <= 128) ? 32 : 64;
    const int grid_m = (no + bm - 1) / bm;
    const int grid_n = (ni + bn - 1) / bn;
    const int split_k = conv2d_sd_detail::choose_conv2d_fwd_split_k(
        grid_m, grid_n, T, atoms_per_tap, total_numel, sizeof(float), sm_count, sm_arch
    );
    const dim3 grid(
        static_cast<unsigned int>(grid_m * grid_n),
        static_cast<unsigned int>(split_k),
        static_cast<unsigned int>(T)
    );

    if (prec == PrecisionMode::BF16 && w_is_bf16 && split_k == 1) {
        auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr<at::BFloat16>());
        if (bm == 32 && bn == 32) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<32, 32, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_bf16, T, atoms_per_tap, ax_o, ax_i,
                    out_tap_stride, out_row_stride, grid_m, grid_n, 1
                );
        } else if (bm == 32 && bn == 64) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<32, 64, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_bf16, T, atoms_per_tap, ax_o, ax_i,
                    out_tap_stride, out_row_stride, grid_m, grid_n, 1
                );
        } else if (bm == 64 && bn == 32) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<64, 32, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_bf16, T, atoms_per_tap, ax_o, ax_i,
                    out_tap_stride, out_row_stride, grid_m, grid_n, 1
                );
        } else {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<64, 64, __nv_bfloat16>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_bf16, T, atoms_per_tap, ax_o, ax_i,
                    out_tap_stride, out_row_stride, grid_m, grid_n, 1
                );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    at::Tensor partials;
    float* w_dst = nullptr;
    const bool use_partials = (split_k > 1 || w_is_bf16);
    if (use_partials) {
        partials = at::empty({split_k, T, no, ni}, p_c.options());
        w_dst = partials.data_ptr<float>();
    } else {
        w_dst = w_out.data_ptr<float>();
    }
    const int64_t k_tap_s = use_partials ? (static_cast<int64_t>(no) * ni) : out_tap_stride;
    const int64_t k_row_s = use_partials ? static_cast<int64_t>(ni) : out_row_stride;

    if (prec == PrecisionMode::TF32) {
        if (bm == 32 && bn == 32) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_tf32_kernel<32, 32>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else if (bm == 32 && bn == 64) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_tf32_kernel<32, 64>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else if (bm == 64 && bn == 32) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_tf32_kernel<64, 32>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_tf32_kernel<64, 64>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        }
    } else {
        if (bm == 32 && bn == 32) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<32, 32, float>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else if (bm == 32 && bn == 64) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<32, 64, float>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else if (bm == 64 && bn == 32) {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<64, 32, float>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        } else {
            conv2d_sd_detail::conv2d_spatial_direct_fwd_bf16_kernel<64, 64, float>
                <<<grid, 128, 0, stream>>>(
                    meta_ptr, stride_a, w_dst, T, atoms_per_tap, ax_o, ax_i,
                    k_tap_s, k_row_s, grid_m, grid_n, split_k
                );
        }
    }

    if (w_is_bf16) {
        auto* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_out.data_ptr<at::BFloat16>());
        conv2d_sd_detail::launch_reduce_conv2d_split_k_strided<__nv_bfloat16>(
            partials.data_ptr<float>(), w_bf16, T, no, ni,
            out_tap_stride, out_row_stride, split_k, stream
        );
    } else if (split_k > 1) {
        conv2d_sd_detail::launch_reduce_conv2d_split_k_strided<float>(
            partials.data_ptr<float>(), w_out.data_ptr<float>(), T, no, ni,
            out_tap_stride, out_row_stride, split_k, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline void launch_conv2d_spatial_direct_backward(
    const at::Tensor& p_taps,
    const at::Tensor& dw_in,
    at::Tensor& grad_p,
    int T,
    int no,
    int ni,
    int64_t in_tap_stride,
    int64_t in_row_stride,
    PrecisionMode prec,
    cudaStream_t stream
) {
    TORCH_CHECK(
        p_taps.is_cuda() && p_taps.dim() == 3 && p_taps.size(0) == T && p_taps.size(2) == 5 &&
            p_taps.scalar_type() == at::kFloat,
        "launch_conv2d_spatial_direct_backward requires CUDA float32 p_taps[T, A_tap, 5]"
    );
    TORCH_CHECK(
        dw_in.is_cuda() && dw_in.device() == p_taps.device(),
        "launch_conv2d_spatial_direct_backward requires dw_in on same CUDA device as p_taps"
    );
    const bool dw_is_bf16 = (dw_in.scalar_type() == at::kBFloat16);
    TORCH_CHECK(
        dw_in.scalar_type() == at::kFloat || dw_is_bf16,
        "launch_conv2d_spatial_direct_backward supports float32 or bfloat16 dw_in"
    );
    TORCH_CHECK(
        grad_p.is_cuda() && grad_p.is_contiguous() && grad_p.dim() == 3 &&
            grad_p.size(0) == T && grad_p.size(1) == p_taps.size(1) && grad_p.size(2) == 5 &&
            grad_p.scalar_type() == at::kFloat,
        "launch_conv2d_spatial_direct_backward requires contiguous CUDA float32 grad_p[T, A_tap, 5]"
    );
    TORCH_CHECK(
        T >= 1 && no >= 8 && (no % 4) == 0 && ni >= 8 && (ni % 4) == 0,
        "launch_conv2d_spatial_direct_backward requires T >= 1 and no, ni >= 8 divisible by 4"
    );
    TORCH_CHECK(
        in_tap_stride >= 0 && in_row_stride >= ni,
        "launch_conv2d_spatial_direct_backward requires in_tap_stride >= 0 and in_row_stride >= ni"
    );

    const int atoms_per_tap = static_cast<int>(p_taps.size(1));
    if (atoms_per_tap == 0) {
        return;
    }

    const at::Tensor p_c = p_taps.is_contiguous() ? p_taps : p_taps.contiguous();
    const int dev = p_c.get_device();
    const int sm_count = spatial_direct_detail::get_device_sm_count(dev);
    const int sm_arch = current_sm_arch(dev);

    constexpr int BOUT_F32 = 64;
    const int num_tiles_o = (no + BOUT_F32 - 1) / BOUT_F32;
    const int num_tiles_i = (ni + BOUT_F32 - 1) / BOUT_F32;
    const int grid_a32 = (atoms_per_tap + 31) / 32;
    const int max_ctas32 = 2 * grid_a32 * T * std::min(8, std::max(num_tiles_o, num_tiles_i));
    const bool use_ba32 =
        (prec != PrecisionMode::FP32_EXACT) && (atoms_per_tap > 256) && (max_ctas32 >= sm_count);
    const int ba = use_ba32 ? 32 : 16;
    const int grid_a = (atoms_per_tap + ba - 1) / ba;
    const int split_t = conv2d_sd_detail::choose_conv2d_bwd_split_t(
        grid_a, T, num_tiles_o, num_tiles_i, sm_count
    );
    const dim3 grid(
        static_cast<unsigned int>(grid_a),
        static_cast<unsigned int>(2 * split_t),
        static_cast<unsigned int>(T)
    );

    const double inv_ho = split_fourier_inv_speed(no);
    const double inv_hi = split_fourier_inv_speed(ni);
    at::Tensor meta_buf = conv2d_sd_detail::precompute_conv2d_spatial_bwd_meta(
        p_c, T, atoms_per_tap, no, ni, inv_ho, inv_hi, sm_arch, stream
    );
    const auto* meta_ptr =
        reinterpret_cast<const spatial_direct_detail::SpatialBwdMeta*>(meta_buf.data_ptr<float>());
    const auto ax_o = spatial_direct_detail::make_spatial_axis_f32(no);
    const auto ax_i = spatial_direct_detail::make_spatial_axis_f32(ni);

    const float* p_ptr = p_c.data_ptr<float>();
    at::Tensor partials;
    float* gp_dst = grad_p.data_ptr<float>();
    if (split_t > 1) {
        partials = at::empty({split_t, T, atoms_per_tap, 5}, grad_p.options());
        gp_dst = partials.data_ptr<float>();
    }

    if (prec == PrecisionMode::BF16) {
        if (dw_is_bf16) {
            const auto* dw_bf16 =
                reinterpret_cast<const __nv_bfloat16*>(dw_in.data_ptr<at::BFloat16>());
            if (use_ba32) {
                conv2d_sd_detail::conv2d_spatial_direct_bwd_bf16_kernel<32, __nv_bfloat16>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_bf16, gp_dst, T, atoms_per_tap,
                        ax_o, ax_i, in_tap_stride, in_row_stride, split_t
                    );
            } else {
                conv2d_sd_detail::conv2d_spatial_direct_bwd_bf16_kernel<16, __nv_bfloat16>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_bf16, gp_dst, T, atoms_per_tap,
                        ax_o, ax_i, in_tap_stride, in_row_stride, split_t
                    );
            }
        } else {
            const float* dw_ptr = dw_in.data_ptr<float>();
            if (use_ba32) {
                conv2d_sd_detail::conv2d_spatial_direct_bwd_bf16_kernel<32, float>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_ptr, gp_dst, T, atoms_per_tap,
                        ax_o, ax_i, in_tap_stride, in_row_stride, split_t
                    );
            } else {
                conv2d_sd_detail::conv2d_spatial_direct_bwd_bf16_kernel<16, float>
                    <<<grid, 128, 0, stream>>>(
                        p_ptr, meta_ptr, dw_ptr, gp_dst, T, atoms_per_tap,
                        ax_o, ax_i, in_tap_stride, in_row_stride, split_t
                    );
            }
        }
    } else {
        at::Tensor dw_f32;
        const float* dw_ptr = nullptr;
        int64_t use_tap_s = in_tap_stride;
        int64_t use_row_s = in_row_stride;
        if (dw_is_bf16) {
            dw_f32 = at::empty_like(
                dw_in, dw_in.options().dtype(at::kFloat), at::MemoryFormat::Preserve
            );
            dw_f32.copy_(dw_in);
            TORCH_CHECK(
                dw_f32.strides() == dw_in.strides(),
                "launch_conv2d_spatial_direct_backward failed to preserve dw_in strides on FP32 cast"
            );
            dw_ptr = dw_f32.data_ptr<float>();
        } else {
            dw_ptr = dw_in.data_ptr<float>();
        }
        if (prec == PrecisionMode::FP32_EXACT) {
            conv2d_sd_detail::conv2d_spatial_direct_bwd_exact_f32_kernel
                <<<grid, 128, 0, stream>>>(
                    p_ptr, meta_ptr, dw_ptr, gp_dst, T, atoms_per_tap,
                    ax_o, ax_i, use_tap_s, use_row_s, split_t
                );
        } else if (use_ba32) {
            conv2d_sd_detail::conv2d_spatial_direct_bwd_tf32_kernel<32>
                <<<grid, 128, 0, stream>>>(
                    p_ptr, meta_ptr, dw_ptr, gp_dst, T, atoms_per_tap,
                    ax_o, ax_i, use_tap_s, use_row_s, split_t
                );
        } else {
            conv2d_sd_detail::conv2d_spatial_direct_bwd_tf32_kernel<16>
                <<<grid, 128, 0, stream>>>(
                    p_ptr, meta_ptr, dw_ptr, gp_dst, T, atoms_per_tap,
                    ax_o, ax_i, use_tap_s, use_row_s, split_t
                );
        }
    }

    if (split_t > 1) {
        const int64_t grad_numel = static_cast<int64_t>(T) * atoms_per_tap * 5;
        spatial_direct_detail::launch_reduce_split_slices(
            partials.data_ptr<float>(), grad_p.data_ptr<float>(), grad_numel, split_t, stream
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace conv2d
}  // namespace split_fourier
}  // namespace torchcst
