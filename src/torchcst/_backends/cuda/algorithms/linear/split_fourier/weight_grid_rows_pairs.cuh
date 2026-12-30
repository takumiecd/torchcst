#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include "arch_traits.cuh"
#include "half_bin_transform.cuh"
#include "weight_grid_columns.cuh"

namespace torchcst::split_fourier::weight_grid_detail::pruned_rows {

using Z = pruned::Z;

template <int R, int B, bool Adj>
struct RowPair {
    static_assert(
        (R == 3 || R == 6 || R == 9 || R == 12 || R == 18 || R == 24) &&
        (B == 8 || B == 16));
    static constexpr int kR = R;
    static constexpr int kB = B;
    static constexpr int N = R * B * B;
    static constexpr int U = R / 3;
    static constexpr int J = R * B;
    static constexpr int K = B * B;
    static constexpr int Out = 2 * N / 3;
    static constexpr int Sign = Adj ? -1 : 1;
    static constexpr int Stride = J + 1;
    // Pad PlaneSize so PlaneSize % 16 == 8 float2s, keeping plane 0 and plane 1
    // in disjoint 8-byte SMEM bank halves when interleaved half-warps access both.
    static constexpr int PlaneSize = B * Stride + ((B * Stride) % 16 == 0 ? 8 : 0);
    static constexpr int TotalSmem = 2 * PlaneSize;
    static constexpr int RawHalf = J > K ? J : K;
    static constexpr int THalf = ((RawHalf + 31) / 32) * 32;
    static constexpr int Threads = 2 * THalf;
    static_assert(Threads % 32 == 0 && Threads <= 768);
    static_assert(Out <= PlaneSize);

    __device__ __forceinline__ static void outer(
        const Z* src, Z* dst, const Z* w, Z* sm_p, bool is_minus, int j) {
        if (j >= J) return;
        Z x[B];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if constexpr (Adj) {
                const Z z = sm_p[i * Stride + j];
                x[i] = (i == 0 ? z : pruned::tw<-1>(z, w[i * J + j]));
            } else {
                Z v = src[j + i * J];
                if (is_minus) v.y = -v.y;
                x[i] = v;
            }
        }
        pruned::small<B, Sign>(x);
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if constexpr (Adj) {
                Z v = x[i];
                if (is_minus) v.y = -v.y;
                dst[j + i * J] = v;
            } else {
                sm_p[i * Stride + j] = (i == 0 ? x[i] : pruned::tw<1>(x[i], w[i * J + j]));
            }
        }
    }

    __device__ __forceinline__ static void outer_interleaved(
        const Z* row_src, Z* row_dst, const Z* w, Z* sm, int t_flat) {
        if (t_flat >= 2 * J) return;
        const int j = t_flat >> 1;
        const int pl = t_flat & 1;
        Z* sm_p = sm + pl * PlaneSize;
        Z x[B];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if constexpr (Adj) {
                const Z z = sm_p[i * Stride + j];
                x[i] = (i == 0 ? z : pruned::tw<-1>(z, w[i * J + j]));
            } else {
                Z v = row_src[2 * (j + i * J) + pl];
                if (pl == 1) v.y = -v.y;
                x[i] = v;
            }
        }
        pruned::small<B, Sign>(x);
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if constexpr (Adj) {
                Z v = x[i];
                if (pl == 1) v.y = -v.y;
                row_dst[2 * (j + i * J) + pl] = v;
            } else {
                sm_p[i * Stride + j] = (i == 0 ? x[i] : pruned::tw<1>(x[i], w[i * J + j]));
            }
        }
    }

    __device__ __forceinline__ static void middle(const Z* w, Z* sm_p, int t) {
        if (t >= J) return;
        const int r = t % R;
        const int a = t / R;
        Z* base = sm_p + a * Stride + r;
        Z x[B];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            const Z z = base[i * R];
            x[i] = (Adj && i != 0 ? pruned::tw<-1>(z, w[N + i * R + r]) : z);
        }
        pruned::small<B, Sign>(x);
#pragma unroll
        for (int i = 0; i < B; ++i) {
            base[i * R] = (!Adj && i != 0 ? pruned::tw<1>(x[i], w[N + i * R + r]) : x[i]);
        }
    }
};

// Fused pruned horizontal +sign DFT + plus/minus pair combination + deconvolution scaling.
// Eliminates the full [8, rows, mi] spectrum tensor and weight_grid_pairs launch.
// Grid: (no / 4, 4) when bc_offset < 0 (all 8 planes), or (no / 4, 1) when bc_offset >= 0
// (2 planes for a single (b, c) quadrant).
template <class C, class OutT>
__global__ void __launch_bounds__(C::Threads)
    fused_rows_pairs_fwd(
        const Z* __restrict__ mid,
        const float* __restrict__ scales,
        const Z* __restrict__ w,
        OutT* __restrict__ packed,
        int no,
        int ni,
        int rows,
        bool cropped,
        int bc_offset,
        bool packed_is_quad) {
    extern __shared__ float2 sm[];
    const int ko = blockIdx.x;
    const int bc = bc_offset >= 0 ? bc_offset : static_cast<int>(blockIdx.y);
    const int b = bc >> 1;
    const int c = bc & 1;
    const int qo = ko - no / 8;
    const int row = cropped ? ko : (qo < 0 ? qo + rows : qo);
    const int plane = threadIdx.x / C::THalf;
    const int t = threadIdx.x - plane * C::THalf;
    Z* sm_p = sm + plane * C::PlaneSize;

    if (bc_offset >= 0) {
        // Streaming 2-plane mode: mid is interleaved [rows, N, 2] complex64.
        const Z* row_src = mid + static_cast<int64_t>(row) * (2 * C::N);
        C::outer_interleaved(row_src, nullptr, w, sm, threadIdx.x);
    } else {
        const int p_idx = 2 * static_cast<int>(blockIdx.y) + plane;
        const int64_t plane_elems = static_cast<int64_t>(rows) * C::N;
        const Z* src = mid + p_idx * plane_elems + static_cast<int64_t>(row) * C::N;
        C::outer(src, nullptr, w, sm_p, plane == 1, t);
    }
    __syncthreads();
    C::middle(w, sm_p, t);
    __syncthreads();

    // Store hi/lo in-place into x[0]/x[1] before syncing to avoid holding a
    // separate hi[U]+lo[U] array live alongside x[3][U] at Threads=768 (U=8).
    Z x[3][C::U];
    if (t < C::K) {
        const int a = t % C::kB;
        const int bb = t / C::kB;
        const Z* base = sm_p + a * C::Stride + bb * C::kR;
        constexpr float h = 0.8660254037844386468f;
        const Z* wt = w + C::N + C::J;
#pragma unroll
        for (int s = 0; s < 3; ++s) {
#pragma unroll
            for (int p = 0; p < C::U; ++p) x[s][p] = base[3 * p + s];
        }
#pragma unroll
        for (int s = 0; s < 3; ++s) pruned::small<C::U, 1>(x[s]);
#pragma unroll
        for (int f = 0; f < C::U; ++f) {
            const Z z0 = x[0][f];
            const Z z1 = f == 0 ? x[1][f] : pruned::tw<1>(x[1][f], wt[f]);
            const Z z2 = f == 0 ? x[2][f] : pruned::tw<1>(x[2][f], wt[C::U + f]);
            const Z u = pruned::add(z1, z2);
            const Z v = pruned::rotate<-1>(pruned::sub(z1, z2));
            const Z a0 = {fmaf(-0.5f, u.x, z0.x), fmaf(-0.5f, u.y, z0.y)};
            x[0][f] = {fmaf(h, v.x, a0.x), fmaf(h, v.y, a0.y)};
            x[1][f] = pruned::add(z0, u);
        }
    }
    __syncthreads();
    if (t < C::K) {
#pragma unroll
        for (int f = 0; f < C::U; ++f) {
            const int k = t + C::K * f;
            sm_p[k] = x[0][f];
            sm_p[k + C::N / 3] = x[1][f];
        }
    }
    __syncthreads();

    const int o = packed_is_quad ? ko : (b * (no / 4) + ko);
    const int i_off = packed_is_quad ? 0 : (c * (ni / 4));
    const int row_stride = packed_is_quad ? (ni / 2) : ni;
    const float so = scales[ko];
    const float* si = scales + no / 4;
    OutT* cos_row = packed + static_cast<int64_t>(2 * o) * row_stride;
    OutT* sin_row = packed + static_cast<int64_t>(2 * o + 1) * row_stride;
    for (int k = threadIdx.x; k < C::Out; k += C::Threads) {
        const Z plus = sm[k];
        const Z minus_c = sm[C::PlaneSize + k];
        const float sc = so * si[k];
        // minus = conj(minus_c) = (minus_c.x, -minus_c.y)
        detail::store_pair_from_float2<OutT>(
            cos_row, i_off + k, (plus.x + minus_c.x) * sc, (plus.y + minus_c.y) * sc);
        detail::store_pair_from_float2<OutT>(
            sin_row, i_off + k, (plus.y - minus_c.y) * sc, (minus_c.x - plus.x) * sc);
    }
}

__device__ __forceinline__ Z load_bwd_freq(
    const float* cos_row,
    const float* sin_row,
    int i_off,
    int ki,
    float so,
    const float* si,
    int plane) {
    const float sc = so * si[ki];
    const float2 cr = detail::load_pair_as_float2<float>(cos_row, i_off + ki);
    const float2 sr = detail::load_pair_as_float2<float>(sin_row, i_off + ki);
    if (plane == 0) {
        return {(cr.x - sr.y) * sc, (sr.x + cr.y) * sc};
    }
    // conj(d_minus)
    return {(cr.x + sr.y) * sc, (cr.y - sr.x) * sc};
}

// Fused adjoint pair unpacking + deconvolution scaling + pruned horizontal -sign DFT.
// Only two __syncthreads() per CTA; writes contiguous [8, rows, mi] (bc_offset < 0)
// or [2, rows, mi] (bc_offset >= 0) directly. When packed_is_quad is true, packed is
// the contiguous [no/2, ni/2] (b, c) quadrant rather than the full [no, ni] matrix.
template <class C>
__global__ void __launch_bounds__(C::Threads)
    fused_rows_pairs_bwd(
        const float* __restrict__ packed,
        const float* __restrict__ scales,
        const Z* __restrict__ w,
        Z* __restrict__ d_mid,
        int no,
        int ni,
        int rows,
        bool cropped,
        int bc_offset,
        bool packed_is_quad) {
    extern __shared__ float2 sm[];
    const int ko = blockIdx.x;
    const int bc = bc_offset >= 0 ? bc_offset : static_cast<int>(blockIdx.y);
    const int b = bc >> 1;
    const int c = bc & 1;
    const int qo = ko - no / 8;
    const int row = cropped ? ko : (qo < 0 ? qo + rows : qo);
    const int plane = threadIdx.x / C::THalf;
    const int t = threadIdx.x - plane * C::THalf;
    Z* sm_p = sm + plane * C::PlaneSize;

    if (t < C::K) {
        const int a = t % C::kB;
        const int bb = t / C::kB;
        Z* base = sm_p + a * C::Stride + bb * C::kR;
        constexpr float h = 0.8660254037844386468f;
        const int o = packed_is_quad ? ko : (b * (no / 4) + ko);
        const int i_off = packed_is_quad ? 0 : (c * (ni / 4));
        const int row_stride = packed_is_quad ? (ni / 2) : ni;
        const float so = scales[ko];
        const float* si = scales + no / 4;
        const float* cos_row = packed + static_cast<int64_t>(2 * o) * row_stride;
        const float* sin_row = packed + static_cast<int64_t>(2 * o + 1) * row_stride;
        const Z* wt = w + C::N + C::J;

        Z x[3][C::U];
#pragma unroll
        for (int f = 0; f < C::U; ++f) {
            const int k = t + C::K * f;
            const Z high = load_bwd_freq(cos_row, sin_row, i_off, k, so, si, plane);
            const Z low = load_bwd_freq(cos_row, sin_row, i_off, k + C::N / 3, so, si, plane);
            x[0][f] = pruned::add(low, high);
            const Z u = {fmaf(-0.5f, high.x, low.x), fmaf(-0.5f, high.y, low.y)};
            const Z v = pruned::rotate<1>(high);
            const Z a1 = {fmaf(h, v.x, u.x), fmaf(h, v.y, u.y)};
            const Z a2 = {fmaf(-h, v.x, u.x), fmaf(-h, v.y, u.y)};
            x[1][f] = f == 0 ? a1 : pruned::tw<-1>(a1, wt[f]);
            x[2][f] = f == 0 ? a2 : pruned::tw<-1>(a2, wt[C::U + f]);
        }
#pragma unroll
        for (int s = 0; s < 3; ++s) pruned::small<C::U, -1>(x[s]);
#pragma unroll
        for (int s = 0; s < 3; ++s) {
#pragma unroll
            for (int p = 0; p < C::U; ++p) base[3 * p + s] = x[s][p];
        }
    }
    __syncthreads();
    C::middle(w, sm_p, t);
    __syncthreads();
    if (bc_offset >= 0) {
        // Streaming 2-plane mode: write interleaved [rows, N, 2] complex64 coalesced.
        Z* row_dst = d_mid + static_cast<int64_t>(row) * (2 * C::N);
        C::outer_interleaved(nullptr, row_dst, w, sm, threadIdx.x);
    } else {
        const int p_idx = 2 * static_cast<int>(blockIdx.y) + plane;
        const int64_t plane_elems = static_cast<int64_t>(rows) * C::N;
        Z* dst = d_mid + p_idx * plane_elems + static_cast<int64_t>(row) * C::N;
        C::outer(nullptr, dst, w, sm_p, plane == 1, t);
    }
}

inline at::Tensor make_roots(
    int ni, const at::TensorOptions& options, cudaStream_t stream) {
    return pruned::make_roots(3 * ni / 8, options, stream);
}

template <int R, int B, class OutT>
inline void launch_fwd_with_roots(
    const at::Tensor& mid,
    const at::Tensor& scales,
    const at::Tensor& roots,
    at::Tensor& packed,
    int no,
    int ni,
    int rows,
    bool cropped,
    int bc_offset,
    cudaStream_t stream,
    bool packed_is_quad = false) {
    using C = RowPair<R, B, false>;
    constexpr int bytes = sizeof(Z) * C::TotalSmem;
    static_assert(bytes <= 99 * 1024);
    if constexpr (bytes > 48 * 1024) {
        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, fused_rows_pairs_fwd<C, OutT>));
        if (attrs.maxDynamicSharedSizeBytes < bytes) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fused_rows_pairs_fwd<C, OutT>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                bytes));
        }
    }
    const auto* w = reinterpret_cast<const Z*>(roots.data_ptr<c10::complex<float>>());
    const dim3 blocks(no / 4, bc_offset >= 0 ? 1 : 4);
    fused_rows_pairs_fwd<C, OutT><<<blocks, C::Threads, bytes, stream>>>(
        reinterpret_cast<const Z*>(mid.data_ptr<c10::complex<float>>()),
        scales.data_ptr<float>(),
        w,
        packed.data_ptr<OutT>(),
        no,
        ni,
        rows,
        cropped,
        bc_offset,
        packed_is_quad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int R, int B, class OutT>
inline void launch_fwd(
    const at::Tensor& mid,
    const at::Tensor& scales,
    at::Tensor& packed,
    int no,
    int ni,
    int rows,
    bool cropped,
    cudaStream_t stream) {
    at::Tensor roots = make_roots(ni, mid.options(), stream);
    launch_fwd_with_roots<R, B, OutT>(
        mid, scales, roots, packed, no, ni, rows, cropped, -1, stream);
}

template <int R, int B>
inline void launch_bwd_with_roots(
    const at::Tensor& packed,
    const at::Tensor& scales,
    const at::Tensor& roots,
    at::Tensor& d_mid,
    int no,
    int ni,
    int rows,
    bool cropped,
    int bc_offset,
    cudaStream_t stream,
    bool packed_is_quad = false) {
    using C = RowPair<R, B, true>;
    constexpr int bytes = sizeof(Z) * C::TotalSmem;
    static_assert(bytes <= 99 * 1024);
    if constexpr (bytes > 48 * 1024) {
        cudaFuncAttributes attrs{};
        C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, fused_rows_pairs_bwd<C>));
        if (attrs.maxDynamicSharedSizeBytes < bytes) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                fused_rows_pairs_bwd<C>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                bytes));
        }
    }
    const auto* w = reinterpret_cast<const Z*>(roots.data_ptr<c10::complex<float>>());
    const dim3 blocks(no / 4, bc_offset >= 0 ? 1 : 4);
    fused_rows_pairs_bwd<C><<<blocks, C::Threads, bytes, stream>>>(
        packed.data_ptr<float>(),
        scales.data_ptr<float>(),
        w,
        reinterpret_cast<Z*>(d_mid.data_ptr<c10::complex<float>>()),
        no,
        ni,
        rows,
        cropped,
        bc_offset,
        packed_is_quad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int R, int B>
inline void launch_bwd(
    const at::Tensor& packed,
    const at::Tensor& scales,
    at::Tensor& d_mid,
    int no,
    int ni,
    int rows,
    bool cropped,
    cudaStream_t stream) {
    at::Tensor roots = make_roots(ni, d_mid.options(), stream);
    launch_bwd_with_roots<R, B>(
        packed, scales, roots, d_mid, no, ni, rows, cropped, -1, stream);
}

inline int required_smem_bytes(int ni) {
    switch (ni) {
        case 512:   return sizeof(Z) * RowPair<3, 8, false>::TotalSmem;
        case 1024:  return sizeof(Z) * RowPair<6, 8, false>::TotalSmem;
        case 1536:  return sizeof(Z) * RowPair<9, 8, false>::TotalSmem;
        case 2048:  return sizeof(Z) * RowPair<12, 8, false>::TotalSmem;
        case 3072:  return sizeof(Z) * RowPair<18, 8, false>::TotalSmem;
        case 4096:  return sizeof(Z) * RowPair<6, 16, false>::TotalSmem;
        case 6144:  return sizeof(Z) * RowPair<9, 16, false>::TotalSmem;
        case 8192:  return sizeof(Z) * RowPair<12, 16, false>::TotalSmem;
        case 12288: return sizeof(Z) * RowPair<18, 16, false>::TotalSmem;
        case 16384: return sizeof(Z) * RowPair<24, 16, false>::TotalSmem;
        default:    return 0;
    }
}

inline bool enabled(int ni) {
    const int bytes = required_smem_bytes(ni);
    if (bytes == 0) return false;
    return at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin >= bytes;
}

template <class OutT>
inline void dispatch_fwd_pair(
    const at::Tensor& mid,
    const at::Tensor& scales,
    const at::Tensor& roots,
    at::Tensor& packed,
    int no,
    int ni,
    int rows,
    bool cropped,
    int bc,
    cudaStream_t stream,
    bool packed_is_quad = false) {
    switch (ni) {
        case 512:   launch_fwd_with_roots<3, 8, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 1024:  launch_fwd_with_roots<6, 8, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 1536:  launch_fwd_with_roots<9, 8, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 2048:  launch_fwd_with_roots<12, 8, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 3072:  launch_fwd_with_roots<18, 8, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 4096:  launch_fwd_with_roots<6, 16, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 6144:  launch_fwd_with_roots<9, 16, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 8192:  launch_fwd_with_roots<12, 16, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 12288: launch_fwd_with_roots<18, 16, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 16384: launch_fwd_with_roots<24, 16, OutT>(mid, scales, roots, packed, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        default: TORCH_INTERNAL_ASSERT(false, "unsupported fused row width");
    }
}

inline void dispatch_bwd_pair(
    const at::Tensor& packed,
    const at::Tensor& scales,
    const at::Tensor& roots,
    at::Tensor& d_mid,
    int no,
    int ni,
    int rows,
    bool cropped,
    int bc,
    cudaStream_t stream,
    bool packed_is_quad = false) {
    switch (ni) {
        case 512:   launch_bwd_with_roots<3, 8>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 1024:  launch_bwd_with_roots<6, 8>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 1536:  launch_bwd_with_roots<9, 8>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 2048:  launch_bwd_with_roots<12, 8>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 3072:  launch_bwd_with_roots<18, 8>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 4096:  launch_bwd_with_roots<6, 16>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 6144:  launch_bwd_with_roots<9, 16>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 8192:  launch_bwd_with_roots<12, 16>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 12288: launch_bwd_with_roots<18, 16>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        case 16384: launch_bwd_with_roots<24, 16>(packed, scales, roots, d_mid, no, ni, rows, cropped, bc, stream, packed_is_quad); break;
        default: TORCH_INTERNAL_ASSERT(false, "unsupported fused row width");
    }
}

template <class OutT>
inline void dispatch_fwd(
    const at::Tensor& mid,
    const at::Tensor& scales,
    at::Tensor& packed,
    int no,
    int ni,
    int rows,
    bool cropped,
    cudaStream_t stream) {
    switch (ni) {
        case 512:   launch_fwd<3, 8, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 1024:  launch_fwd<6, 8, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 1536:  launch_fwd<9, 8, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 2048:  launch_fwd<12, 8, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 3072:  launch_fwd<18, 8, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 4096:  launch_fwd<6, 16, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 6144:  launch_fwd<9, 16, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 8192:  launch_fwd<12, 16, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 12288: launch_fwd<18, 16, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        case 16384: launch_fwd<24, 16, OutT>(mid, scales, packed, no, ni, rows, cropped, stream); break;
        default: TORCH_INTERNAL_ASSERT(false, "unsupported fused row width");
    }
}

inline void dispatch_bwd(
    const at::Tensor& packed,
    const at::Tensor& scales,
    at::Tensor& d_mid,
    int no,
    int ni,
    int rows,
    bool cropped,
    cudaStream_t stream) {
    switch (ni) {
        case 512:   launch_bwd<3, 8>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 1024:  launch_bwd<6, 8>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 1536:  launch_bwd<9, 8>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 2048:  launch_bwd<12, 8>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 3072:  launch_bwd<18, 8>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 4096:  launch_bwd<6, 16>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 6144:  launch_bwd<9, 16>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 8192:  launch_bwd<12, 16>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 12288: launch_bwd<18, 16>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        case 16384: launch_bwd<24, 16>(packed, scales, d_mid, no, ni, rows, cropped, stream); break;
        default: TORCH_INTERNAL_ASSERT(false, "unsupported fused row width");
    }
}

}  // namespace torchcst::split_fourier::weight_grid_detail::pruned_rows
