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
namespace fused {

inline bool supported(int no, int ni) {
    const auto ok = [](int n) {
        return n >= 512 && n <= 4096 && !(n & (n - 1));
    };
    return ok(no) && ok(ni);
}

// Map the linear index into a rectangular [mi/2, mo] transposed view to
// the second half of every physical row of length mi. half is a power of 2.
__device__ __forceinline__ int slot(int i, int half) {
    return i + (i & -half) + half;
}

// Unnormalized C2C in shared memory. Natural inputs go to [j/32,j%32],
// and natural output m is at [m%R,bitrev5(m/R)]. One CTA owns each row.
template <int LogM, int sign>
__device__ __forceinline__ void fft_smem(float re[][33], float im[][33]) {
    constexpr int M = 1 << LogM;
    constexpr int log_r = LogM - 5;
    constexpr int R = 1 << log_r;
    constexpr int T = M >= 1024 ? 256 : 128;
    constexpr int L = R == 64 ? 2 : 1;
    constexpr int lanes = R / L;
    const int tid = threadIdx.x;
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
    fft_smem<LogM, sign>(re, im);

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

template <bool Adjoint>
inline void transform_axis(
    float2* g, int mo, int mi, bool vertical, cudaStream_t stream) {
    const dim3 blocks(vertical ? mi / 2 : mo, 8);
    switch (vertical ? mo : mi) {
        case 256:  row_fft<8, Adjoint><<<blocks, 128, 0, stream>>>(g, mo, mi, vertical); break;
        case 512:  row_fft<9, Adjoint><<<blocks, 128, 0, stream>>>(g, mo, mi, vertical); break;
        case 1024: row_fft<10, Adjoint><<<blocks, 256, 0, stream>>>(g, mo, mi, vertical); break;
        case 2048: row_fft<11, Adjoint><<<blocks, 256, 0, stream>>>(g, mo, mi, vertical); break;
        default: TORCH_CHECK(false, "unsupported pruned grid size");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// In the pair case a CTA handles both cos(I) and sin(I) for a fixed I.
// Let a=exp(i(O+I)), b=exp(i(O-I)). Pack the output cos/sin coefficients
// as complex numbers (a+b) and -i*(a-b), including Kaiser deconvolution.
// The adjoint writes both grid entries once, from the same CTA.
template <int M, bool Adjoint, bool Pair>
__device__ __forceinline__ void spectral_io(
    float2* spec, const float* scale, int mi, int k, float2* z) {
    if constexpr (Pair) {
        const int i = blockIdx.x;
        const int c = i >= mi / 2, b = k >= M / 2;
        const int ki = i - c * (mi / 2), ko = k - b * (M / 2);
        const int plane = M * mi;
        const int at = (4 * b + 2 * c) * plane + slot(ki * M + ko, mi / 2);
        const float f = scale[ko] * scale[M / 2 + ki];
        if constexpr (Adjoint) {
            spec[at] = make_float2(
                f * (z[0].x - z[1].y), f * (z[0].y + z[1].x));
            spec[at + plane] = make_float2(
                f * (z[0].x + z[1].y), f * (z[0].y - z[1].x));
        } else {
            const float2 a = spec[at], bval = spec[at + plane];
            z[0] = make_float2(f * (a.x + bval.x), f * (a.y + bval.y));
            z[1] = make_float2(f * (a.y - bval.y), f * (bval.x - a.x));
        }
    } else {
        const int at = blockIdx.x * M + k;
        if constexpr (Adjoint) spec[at] = z[0];
        else z[0] = spec[at];
    }
}

template <int M, bool Adjoint, int Tracks>
__device__ __forceinline__ void spatial_io(float* x, int j, float2* z) {
    const float norm = sqrtf(1.f / M);
    float s, c;
    sincospif((Adjoint ? 1.f : -1.f) * j / (2 * M), &s, &c);
    #pragma unroll
    for (int t = 0; t < Tracks; ++t) {
        const int at = t * 2 * M + j;
        if constexpr (Adjoint) z[t] = make_float2(x[at], x[at + M]);
        const float u = norm * fmaf(z[t].x, c, -z[t].y * s);
        const float v = norm * fmaf(z[t].x, s, z[t].y * c);
        if constexpr (Adjoint) {
            z[t] = make_float2(u, v);
        } else {
            x[at] = u;
            x[at + M] = v;
        }
    }
}

// Half-bin inverse (or its adjoint). The pair form consumes a pruned grid
// and emits [ni, no] directly. The scalar form handles the long ni axis.
// All global accesses within a warp are contiguous in both directions.
template <int LogM, bool Adjoint, bool Pair>
__global__ void half_rows(
    float2* __restrict__ spec, float* __restrict__ spatial,
    const float* __restrict__ scale, int mi) {
    constexpr int M = 1 << LogM;
    constexpr int log_r = LogM - 5;
    constexpr int R = 1 << log_r;
    constexpr int T = M >= 1024 ? 256 : 128;
    constexpr int tracks = Pair ? 2 : 1;
    constexpr int sign = Adjoint ? 1 : -1;
    __shared__ float re[tracks][R][33], im[tracks][R][33];
    spatial += blockIdx.x * tracks * (2 * M);

    // Even spectral k maps to m=k/2. Odd k maps to M-1-floor(k/2)
    // with a conjugation. Iterate natural k to coalesce the grid reads.
    #pragma unroll 1
    for (int k = threadIdx.x; k < M; k += T) {
        float2 z[tracks];
        if constexpr (Adjoint) spatial_io<M, true, tracks>(spatial, k, z);
        else spectral_io<M, false, Pair>(spec, scale, mi, k, z);
        const int j = Adjoint ? k : ((k & 1) ? M - 1 - k / 2 : k / 2);
        #pragma unroll
        for (int t = 0; t < tracks; ++t) {
            re[t][j >> 5][j & 31] = z[t].x;
            im[t][j >> 5][j & 31] = !Adjoint && (k & 1) ? -z[t].y : z[t].y;
        }
    }
    #pragma unroll
    for (int t = 0; t < tracks; ++t) {
        fft_smem<LogM, sign>(re[t], im[t]);
    }
    #pragma unroll 1
    for (int k = threadIdx.x; k < M; k += T) {
        const int m = Adjoint ? ((k & 1) ? M - 1 - k / 2 : k / 2) : k;
        const int r = m & (R - 1);
        const int col = detail::bitrev<5>(m >> log_r);
        float2 z[tracks];
        #pragma unroll
        for (int t = 0; t < tracks; ++t) {
            const float v = im[t][r][col];
            z[t] = make_float2(re[t][r][col], Adjoint && (k & 1) ? -v : v);
        }
        if constexpr (Adjoint) spectral_io<M, true, Pair>(spec, scale, mi, k, z);
        else spatial_io<M, false, tracks>(spatial, k, z);
    }
}

template <bool Adjoint>
inline void axis_out(
    float2* g, float* intermediate, const float* scale, int mo, int mi, cudaStream_t stream) {
    switch (mo) {
        case 256:  half_rows<8, Adjoint, true><<<mi, 128, 0, stream>>>(g, intermediate, scale, mi); break;
        case 512:  half_rows<9, Adjoint, true><<<mi, 128, 0, stream>>>(g, intermediate, scale, mi); break;
        case 1024: half_rows<10, Adjoint, true><<<mi, 256, 0, stream>>>(g, intermediate, scale, mi); break;
        case 2048: half_rows<11, Adjoint, true><<<mi, 256, 0, stream>>>(g, intermediate, scale, mi); break;
        default: TORCH_CHECK(false, "unsupported half-bin grid size");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool Adjoint>
inline void axis_in(
    at::Tensor& spectral, at::Tensor& spatial, int no, int ni, cudaStream_t stream) {
    if (ni <= 1024) {
        if constexpr (Adjoint) {
            detail::launch_spatial_to_spectral_typed<float, float>(spatial, spectral, stream);
        } else {
            detail::launch_spectral_to_spatial_typed<float, float>(spectral, spatial, stream);
        }
        return;
    }
    float2* g = reinterpret_cast<float2*>(spectral.data_ptr<float>());
    float* x = spatial.data_ptr<float>();
    if (ni == 2048) {
        half_rows<10, Adjoint, false><<<no, 256, 0, stream>>>(g, x, nullptr, 0);
    } else {
        half_rows<11, Adjoint, false><<<no, 256, 0, stream>>>(g, x, nullptr, 0);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void transpose_weight(
    const float* __restrict__ src, float* __restrict__ dst) {
    __shared__ float tile[32][33];
    const int x = threadIdx.x;
    const int r = 32 * blockIdx.y;
    const int c = 32 * blockIdx.x;
    #pragma unroll
    for (int y = threadIdx.y; y < 32; y += 8) {
        tile[y][x] = src[(r + y) * (32 * gridDim.x) + c + x];
    }
    __syncthreads();
    #pragma unroll
    for (int y = threadIdx.y; y < 32; y += 8) {
        dst[(c + y) * (32 * gridDim.y) + r + x] = tile[x][y];
    }
}

inline at::Tensor transpose(const at::Tensor& src, cudaStream_t stream) {
    auto dst = at::empty({src.size(1), src.size(0)}, src.options());
    const dim3 threads(32, 8), blocks(src.size(1) / 32, src.size(0) / 32);
    transpose_weight<<<blocks, threads, 0, stream>>>(src.data_ptr<float>(), dst.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}

template <bool Adjoint>
inline void run(
    at::Tensor& grid, at::Tensor& intermediate, int no, int ni, cudaStream_t stream) {
    const int mo = no / 2, mi = ni / 2;
    float2* g = reinterpret_cast<float2*>(grid.data_ptr<c10::complex<float>>());
    float* w = intermediate.data_ptr<float>();
    auto scale = at::empty({mo / 2 + mi / 2}, intermediate.options());
    weight_grid_scales<<<(mo / 2 + mi / 2 + 127) / 128, 128, 0, stream>>>(
        scale.data_ptr<float>(), no, ni);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const dim3 trans_blocks(mi / 64, mo / 32, 8);

    const dim3 threads(32, 8);
    if constexpr (Adjoint) {
        axis_out<true>(g, w, scale.data_ptr<float>(), mo, mi, stream);
        transform_axis<true>(g, mo, mi, true, stream);
        transpose_retained<true><<<trans_blocks, threads, 0, stream>>>(g, mo, mi);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        transform_axis<true>(g, mo, mi, false, stream);
    } else {
        transform_axis<false>(g, mo, mi, false, stream);
        transpose_retained<false><<<trans_blocks, threads, 0, stream>>>(g, mo, mi);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        transform_axis<false>(g, mo, mi, true, stream);
        axis_out<false>(g, w, scale.data_ptr<float>(), mo, mi, stream);
    }
}

}  // namespace fused

// The caller binds the current device and stream. On other shapes the
// original ATen fallback owns the cuFFT plans and workspace.
inline at::Tensor synthesize_weight(
    const at::Tensor& p, int no, int ni, cudaStream_t stream) {
    if (p.size(0) == 0) return at::zeros({no, ni}, p.options());
    auto grid = at::empty({8, no / 2, ni / 2}, p.options().dtype(at::kComplexFloat));
    spread_tiled8(p, grid, no, ni, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (fused::supported(no, ni)) {
        auto intermediate = at::empty({ni, no}, p.options());
        fused::run<false>(grid, intermediate, no, ni, stream);
        grid.reset();
        auto transposed = fused::transpose(intermediate, stream);
        intermediate.reset();
        auto w = at::empty({no, ni}, p.options());
        fused::axis_in<false>(transposed, w, no, ni, stream);
        return w;
    }
    auto spectrum = at::fft_ifft2(
        grid, std::nullopt, {-2, -1}, c10::string_view("forward")).contiguous();
    grid.reset();
    auto packed = at::empty({no, ni}, p.options());
    launch_weight_grid_pairs<false>(spectrum, packed, no, ni, stream);
    spectrum.reset();
    auto w = at::empty({no, ni}, p.options());
    spectral_weight_to_spatial(packed, w, stream);
    return w;
}

inline at::Tensor differentiate_weight(
    const at::Tensor& p, at::Tensor dw, int no, int ni, cudaStream_t stream) {
    if (p.size(0) == 0) return at::empty_like(p);
    auto packed = at::empty({no, ni}, p.options());
    at::Tensor grid;
    if (fused::supported(no, ni)) {
        fused::axis_in<true>(packed, dw, no, ni, stream);
        dw.reset();
        auto intermediate = fused::transpose(packed, stream);
        packed.reset();
        // The reverse 1-D FFTs supply zeroes for their discarded frequencies.
        grid = at::empty({8, no / 2, ni / 2}, p.options().dtype(at::kComplexFloat));
        fused::run<true>(grid, intermediate, no, ni, stream);
    } else {
        spatial_weight_to_spectral(dw, packed, stream);
        dw.reset();
        auto spectrum = at::zeros({8, no / 2, ni / 2}, p.options().dtype(at::kComplexFloat));
        launch_weight_grid_pairs<true>(spectrum, packed, no, ni, stream);
        packed.reset();
        grid = at::fft_fft2(spectrum, std::nullopt, {-2, -1}).contiguous();
    }

    auto grad_p = at::empty_like(p);
    gather(p, grid, grad_p, no, ni, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

}  // namespace torchcst::split_fourier::weight_grid_detail
