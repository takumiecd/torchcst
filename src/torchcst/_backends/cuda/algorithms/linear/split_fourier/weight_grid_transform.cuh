#pragma once

#include <ATen/ATen.h>
#include <ATen/ops/fft_fft2.h>
#include <ATen/ops/fft_ifft2.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "half_bin_transform.cuh"
#include "weight_grid_spread_tiled.cuh"

namespace torchcst::split_fourier::weight_grid_detail {

// Each band contains n/4 frequencies k. After shifting its center frequency
// into the atom phase, k-n/8 occupies the central half of the n/2 point FFT.
// Deconvolve the normalized Kaiser-Bessel window once per retained frequency.
// Its transform at q/M is W*sinh(t)/(I0(beta)*t), t²=beta²-(pi*W*q/M)².
// The two axis factors include the net 1/sqrt(no*ni) normalization below.
__global__ void weight_grid_scales(float* scales, int no, int ni) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (no / 4) + (ni / 4)) return;
    const bool out = j < no / 4;
    const int n = out ? no : ni;
    const int q = (out ? j : j - no / 4) - n / 8;
    constexpr double i0_beta_over_width = atom_detail::kI0Beta / atom_detail::kWidth;
    constexpr double pi_width = kPi * atom_detail::kWidth;
    const double arg = pi_width * q / (n / 2);
    const double t = sqrt(atom_detail::kBeta * atom_detail::kBeta - arg * arg);
    scales[j] = static_cast<float>(i0_beta_over_width * t / (sinh(t) * sqrt(double(n))));
}

// The two signs of the input frequency store the sums of exp(i*(O+I))
// and exp(i*(O-I)). Their real/imaginary parts recover the four products
// of cos/sin. The 1/2 in the product identities cancels sqrt(2)*sqrt(2)
// from the orthonormal half-bin basis. The adjoint writes each sampled
// grid entry exactly once, with complex derivatives paired as real vectors.
template <bool Adjoint>
__global__ void weight_grid_pairs(
    const float* __restrict__ scales,
    float2* __restrict__ spectrum,
    float2* __restrict__ pairs,
    int no,
    int ni) {
    const int mo = no / 2;
    const int mi = ni / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mi) return;

    const int c = i >= ni / 4;
    const int ki = i - c * (ni / 4);
    const int qi = ki - ni / 8;
    const int ip = qi < 0 ? qi + mi : qi;
    const int im = qi > 0 ? mi - qi : -qi;
    const float si = scales[no / 4 + ki];
    const int64_t plane = static_cast<int64_t>(mo) * mi;

    for (int o = blockIdx.y; o < mo; o += gridDim.y) {
        const int b = o >= no / 4;
        const int ko = o - b * (no / 4);
        const int qo = ko - no / 8;
        const int row = qo < 0 ? qo + mo : qo;
        const int64_t base = (4 * b + 2 * c) * plane + static_cast<int64_t>(row) * mi;
        const int64_t top = static_cast<int64_t>(2 * o) * mi + i;
        const float scale = scales[ko] * si;

        if constexpr (Adjoint) {
            const float2 cos_row = pairs[top];
            const float2 sin_row = pairs[top + mi];
            spectrum[base + ip] = make_float2(
                (cos_row.x - sin_row.y) * scale, (sin_row.x + cos_row.y) * scale);
            spectrum[base + plane + im] = make_float2(
                (cos_row.x + sin_row.y) * scale, (sin_row.x - cos_row.y) * scale);
        } else {
            const float2 plus = spectrum[base + ip];
            const float2 minus = spectrum[base + plane + im];
            pairs[top] = make_float2(
                (plus.x + minus.x) * scale, (plus.y - minus.y) * scale);
            pairs[top + mi] = make_float2(
                (plus.y + minus.y) * scale, (minus.x - plus.x) * scale);
        }
    }
}

template <bool Adjoint>
inline void launch_weight_grid_pairs(
    at::Tensor& spectrum, at::Tensor& packed, int no, int ni, cudaStream_t stream) {
    constexpr int threads = 128;
    const int count = no / 4 + ni / 4;
    auto scales = at::empty({count}, packed.options());
    weight_grid_scales<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        scales.data_ptr<float>(), no, ni);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 blocks((ni / 2 + threads - 1) / threads, std::min(no / 2, 65535));
    weight_grid_pairs<Adjoint><<<blocks, threads, 0, stream>>>(
        scales.data_ptr<float>(),
        reinterpret_cast<float2*>(spectrum.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(packed.data_ptr<float>()), no, ni);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Specialization for the profiled power-of-two FFNs. A single 8-plane
// complex grid doubles as the temporary storage for a pruned separable FFT.
// Upper and lower half-rows in the grid are disjoint; stream ordering of
// consecutive kernels supplies the only cross-block synchronization needed.
// No FFT plans, stream handles, pointers, or workspaces survive the call.
namespace pruned {

inline bool supported(int no, int ni) {
    const auto ok = [](int n) {
        return n >= 256 && n <= 4096 && !(n & (n - 1));
    };
    return ok(no) && ok(ni);
}

// Map the linear index into a rectangular [mi/2, mo] transposed view to
// the second half of every physical row of length mi. half is a power of 2.
__device__ __forceinline__ int slot(int i, int half) {
    return i + (i & -half) + half;
}

// Rows have two layouts. In the native one they are contiguous. In the
// transposed view contiguous sections have length mi/2 and skip mi/2.
// Positive FFT keeps k=0..M/2-1, q=sign*(k-M/4) modulo M. Its adjoint
// expands with zeros and takes the unnormalized negative FFT.
template <int LogM, bool Adjoint>
__global__ void row_fft(float2* grid, int mo, int mi, bool vertical) {
    constexpr int M = 1 << LogM;
    constexpr int log_r = LogM - 5;
    constexpr int R = 1 << log_r;
    constexpr int T = M >= 1024 ? 256 : 128;
    constexpr int sign = Adjoint ? -1 : 1;
    constexpr int L = R == 64 ? 2 : 1;
    constexpr int lanes = R / L;
    static_assert(LogM >= 7 && LogM <= 11, "unsupported row length");
    __shared__ float re[R][33], im[R][33];

    const int tid = threadIdx.x;
    const int channel = blockIdx.y;
    const int origin = blockIdx.x * M;
    const bool neg = !vertical && (channel & 1);
    grid += channel * mo * mi;

    #pragma unroll
    for (int j = tid; j < M; j += T) {
        const int k = Adjoint ? (((neg ? -j : j) + M / 4) & (M - 1)) : j;
        const int idx = origin + k;
        float2 v = make_float2(0.f, 0.f);
        if (!Adjoint || k < M / 2) {
            v = grid[vertical ? slot(idx, mi / 2) : idx];
        }
        re[j >> 5][j & 31] = v.x;
        im[j >> 5][j & 31] = v.y;
    }
    __syncthreads();

    // j = j0 + 32*j1. Transform j1 first and apply the Cooley-Tukey
    // twiddle before the shared-memory exchange. Each column belongs to
    // one (sub)warp. The bit-reversed column schedule avoids bank overlap.
    const int j1 = tid & (lanes - 1);
    #pragma unroll 1
    for (int t = tid / lanes; t < 32; t += T / lanes) {
        const int j0 = detail::bitrev<5>(t);
        float vr[L], vi[L];
        #pragma unroll
        for (int r = 0; r < L; ++r) {
            vr[r] = re[j1 + r * lanes][j0];
            vi[r] = im[j1 + r * lanes][j0];
        }
        if constexpr (R == 64) {
            detail::warp_radix_r_32_fft<2, 1, sign>(vr, vi, j1);
        } else {
            detail::warp_fft_dif<R, sign>(vr[0], vi[0], j1);
        }
        __syncwarp();
        #pragma unroll
        for (int r = 0; r < L; ++r) {
            const int k1 = detail::bitrev<(R == 64 ? 5 : log_r)>(j1) * L + r;
            float s, c;
            sincospif(static_cast<float>(sign * 2 * k1 * j0) / M, &s, &c);
            re[k1][j0] = fmaf(vr[r], c, -vi[r] * s);
            im[k1][j0] = fmaf(vr[r], s, vi[r] * c);
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int k1 = tid >> 5; k1 < R; k1 += T / 32) {
        const int lane = tid & 31;
        float vr = re[k1][lane];
        float vi = im[k1][lane];
        detail::warp_fft_dif<32, sign>(vr, vi, lane);
        re[k1][lane] = vr;
        im[k1][lane] = vi;
    }
    __syncthreads();

    // m = k1 + R*k0. DIF leaves k0 bit-reversed along the warp.
    #pragma unroll
    for (int k = tid; k < (Adjoint ? M : M / 2); k += T) {
        const int q = k - M / 4;
        const int m = Adjoint ? k : ((neg ? -q : q) & (M - 1));
        const int k1 = m & (R - 1);
        const int k0 = detail::bitrev<5>(m >> log_r);
        const int idx = origin + k;
        grid[vertical ? slot(idx, mi / 2) : idx] = make_float2(re[k1][k0], im[k1][k0]);
    }
}

// Move [mo, mi/2] from the first half of each row to the padded transpose
// [mi/2, mo] in the unused second half. Reverse this operation in backward.
template <bool Adjoint>
__global__ void transpose_retained(float2* grid, int mo, int mi) {
    __shared__ float2 tile[32][33];
    const int xo = blockIdx.y * 32;
    const int xi = blockIdx.x * 32;
    const int x = threadIdx.x;
    grid += blockIdx.z * mo * mi;
    #pragma unroll
    for (int y = threadIdx.y; y < 32; y += 8) {
        const int src = (xo + y) * mi + xi + x;
        const int dst = slot((xi + y) * mo + xo + x, mi / 2);
        tile[y][x] = grid[Adjoint ? dst : src];
    }
    __syncthreads();
    #pragma unroll
    for (int y = threadIdx.y; y < 32; y += 8) {
        const int src = (xo + y) * mi + xi + x;
        const int dst = slot((xi + y) * mo + xo + x, mi / 2);
        grid[Adjoint ? src : dst] = tile[x][y];
    }
}

// Fold the two signs into a 2x2 real submatrix during the final transpose.
// Only [mi/2, mo/2] entries of the intermediate transpose are significant.
template <bool Adjoint>
__global__ void combine(
    float2* __restrict__ grid, float2* __restrict__ packed,
    const float* __restrict__ scale, int mo, int mi) {
    __shared__ float4 tile[32][33];
    const int plane = mo * mi;
    const int xo = blockIdx.y * 32;
    const int xi = blockIdx.x * 32;
    const int x = threadIdx.x;
    grid += (2 * blockIdx.z) * plane;
    packed += (blockIdx.z / 2) * plane + (blockIdx.z % 2) * (mi / 2);
    #pragma unroll
    for (int y = threadIdx.y; y < 32; y += 8) {
        if constexpr (Adjoint) {
            const int idx = 2 * (xo + y) * mi + xi + x;
            const float2 cr = packed[idx], sr = packed[idx + mi];
            const float f = scale[xo + y] * scale[mo / 2 + xi + x];
            tile[y][x] = make_float4(
                f * (cr.x - sr.y), f * (sr.x + cr.y),
                f * (cr.x + sr.y), f * (sr.x - cr.y));
        } else {
            const int idx = slot((xi + y) * mo + xo + x, mi / 2);
            const float2 a = grid[idx], b = grid[idx + plane];
            const float f = scale[xo + x] * scale[mo / 2 + xi + y];
            tile[y][x] = make_float4(
                f * (a.x + b.x), f * (a.y - b.y),
                f * (a.y + b.y), f * (b.x - a.x));
        }
    }
    __syncthreads();
    #pragma unroll
    for (int y = threadIdx.y; y < 32; y += 8) {
        const float4 a = tile[x][y];
        if constexpr (Adjoint) {
            const int idx = slot((xi + y) * mo + xo + x, mi / 2);
            grid[idx] = make_float2(a.x, a.y);
            grid[idx + plane] = make_float2(a.z, a.w);
        } else {
            const int idx = 2 * (xo + y) * mi + xi + x;
            packed[idx] = make_float2(a.x, a.y);
            packed[idx + mi] = make_float2(a.z, a.w);
        }
    }
}

template <bool Adjoint>
inline void transform_axis(
    float2* g, int mo, int mi, bool vertical, cudaStream_t stream) {
    const dim3 blocks(vertical ? mi / 2 : mo, 8);
    switch (vertical ? mo : mi) {
        case 128:  row_fft<7, Adjoint><<<blocks, 128, 0, stream>>>(g, mo, mi, vertical); break;
        case 256:  row_fft<8, Adjoint><<<blocks, 128, 0, stream>>>(g, mo, mi, vertical); break;
        case 512:  row_fft<9, Adjoint><<<blocks, 128, 0, stream>>>(g, mo, mi, vertical); break;
        case 1024: row_fft<10, Adjoint><<<blocks, 256, 0, stream>>>(g, mo, mi, vertical); break;
        case 2048: row_fft<11, Adjoint><<<blocks, 256, 0, stream>>>(g, mo, mi, vertical); break;
        default: TORCH_CHECK(false, "unsupported pruned grid size");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Adjoint>
inline void run(
    at::Tensor& grid, at::Tensor& packed, int no, int ni, cudaStream_t stream) {
    const int mo = no / 2, mi = ni / 2;
    float2* g = reinterpret_cast<float2*>(grid.data_ptr<c10::complex<float>>());
    float2* w = reinterpret_cast<float2*>(packed.data_ptr<float>());
    auto scale = at::empty({mo / 2 + mi / 2}, packed.options());
    weight_grid_scales<<<(mo / 2 + mi / 2 + 127) / 128, 128, 0, stream>>>(
        scale.data_ptr<float>(), no, ni);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 trans_blocks(mi / 64, mo / 32, 8);
    const dim3 combine_blocks(mi / 64, mo / 64, 4);
    const dim3 threads(32, 8);
    if constexpr (Adjoint) {
        combine<true><<<combine_blocks, threads, 0, stream>>>(g, w, scale.data_ptr<float>(), mo, mi);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        transform_axis<true>(g, mo, mi, true, stream);
        transpose_retained<true><<<trans_blocks, threads, 0, stream>>>(g, mo, mi);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        transform_axis<true>(g, mo, mi, false, stream);
    } else {
        transform_axis<false>(g, mo, mi, false, stream);
        transpose_retained<false><<<trans_blocks, threads, 0, stream>>>(g, mo, mi);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        transform_axis<false>(g, mo, mi, true, stream);
        combine<false><<<combine_blocks, threads, 0, stream>>>(g, w, scale.data_ptr<float>(), mo, mi);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace pruned

// The caller binds the current device and stream. For shapes outside the
// specialization ATen owns the cuFFT plans and temporary workspace.
inline at::Tensor synthesize_weight(
    const at::Tensor& p, int no, int ni, cudaStream_t stream) {
    if (p.size(0) == 0) return at::zeros({no, ni}, p.options());
    auto grid = at::zeros({8, no / 2, ni / 2}, p.options().dtype(at::kComplexFloat));
    spread_tiled8(p, grid, no, ni, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    at::Tensor packed;
    if (pruned::supported(no, ni)) {
        packed = at::empty({no, ni}, p.options());
        pruned::run<false>(grid, packed, no, ni, stream);
        grid.reset();
    } else {
        auto spectrum = at::fft_ifft2(
            grid, std::nullopt, {-2, -1}, c10::string_view("forward")).contiguous();
        grid.reset();
        packed = at::empty({no, ni}, p.options());
        launch_weight_grid_pairs<false>(spectrum, packed, no, ni, stream);
    }

    auto w = at::empty({no, ni}, p.options());
    spectral_weight_to_spatial(packed, w, stream);
    return w;
}

inline at::Tensor differentiate_weight(
    const at::Tensor& p, at::Tensor dw, int no, int ni, cudaStream_t stream) {
    if (p.size(0) == 0) return at::empty_like(p);
    auto packed = at::empty({no, ni}, p.options());
    spatial_weight_to_spectral(dw, packed, stream);
    dw.reset();

    at::Tensor grid;
    if (pruned::supported(no, ni)) {
        // Each inverse 1-D transform supplies zeroes for its discarded
        // frequencies. No explicit grid zero fill is needed here.
        grid = at::empty({8, no / 2, ni / 2}, p.options().dtype(at::kComplexFloat));
        pruned::run<true>(grid, packed, no, ni, stream);
        packed.reset();
    } else {
        auto spectrum = at::zeros({8, no / 2, ni / 2}, p.options().dtype(at::kComplexFloat));
        launch_weight_grid_pairs<true>(spectrum, packed, no, ni, stream);
        packed.reset();
        // Both transforms are unnormalized, so the negative-sign FFT here is
        // the real-inner-product adjoint of the positive-sign FFT in forward.
        grid = at::fft_fft2(spectrum, std::nullopt, {-2, -1}).contiguous();
    }

    auto grad_p = at::empty_like(p);
    gather(p, grid, grad_p, no, ni, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

}  // namespace torchcst::split_fourier::weight_grid_detail
