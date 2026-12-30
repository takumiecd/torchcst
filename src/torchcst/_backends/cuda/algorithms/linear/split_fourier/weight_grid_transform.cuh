#pragma once

#include <ATen/ATen.h>
#include <ATen/ops/fft_fft2.h>
#include <ATen/ops/fft_ifft2.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

#include "half_bin_transform.cuh"
#include "weight_grid_columns.cuh"
#include "weight_grid_gather.cuh"
#include "weight_grid_rows_pairs.cuh"
#include "weight_grid_spread_tiled.cuh"

namespace torchcst::split_fourier::weight_grid_detail {

// Each band contains n/4 frequencies k. After shifting its center frequency
// into the atom phase, k-n/8 occupies the central n/4 bins of the M point FFT.
// Deconvolve the normalized Kaiser-Bessel window once per retained frequency.
// Its transform at q/M is W*sinh(t)/(I0(beta)*t), t²=beta²-(pi*W*q/M)².
// The two axis factors include the net 1/sqrt(no*ni) normalization below.
template <bool Compact>
__global__ void weight_grid_scales(float* scales, int no, int ni) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (no / 4) + (ni / 4)) return;
    const bool out = j < no / 4;
    const int n = out ? no : ni;
    const int q = (out ? j : j - no / 4) - n / 8;
    using Window = atom_detail::Window<Compact>;
    constexpr double i0_beta_over_width = Window::i0 / atom_detail::kWidth;
    constexpr double pi_width = kPi * atom_detail::kWidth;
    const double arg = pi_width * q / atom_detail::grid_extent<Compact>(n);
    const double t = sqrt(Window::beta * Window::beta - arg * arg);
    scales[j] = static_cast<float>(i0_beta_over_width * t / (sinh(t) * sqrt(double(n))));
}

// The two signs of the input frequency store the sums of exp(i*(O+I))
// and exp(i*(O-I)). Their real/imaginary parts recover the four products
// of cos/sin. The 1/2 in the product identities cancels sqrt(2)*sqrt(2)
// from the orthonormal half-bin basis. The adjoint writes each sampled
// grid entry exactly once, with complex derivatives paired as real vectors.
template <bool Adjoint, bool Compact, class T>
__global__ void weight_grid_pairs(
    const float* __restrict__ scales,
    float2* __restrict__ spectrum,
    T* __restrict__ pairs,
    int no,
    int ni,
    bool cropped) {
    // The pair matrix always has no rows and ni/2 float2 columns.
    // The FFT planes alone use the reduced lattice extents.
    const int fo = no / 2;
    const int fi = ni / 2;
    const int mo = Compact && cropped ? no / 4 : atom_detail::grid_extent<Compact>(no);
    const int mi = atom_detail::grid_extent<Compact>(ni);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= fi) return;

    const int c = i >= ni / 4;
    const int ki = i - c * (ni / 4);
    const int qi = ki - ni / 8;
    const int ip = qi < 0 ? qi + mi : qi;
    const int im = qi > 0 ? mi - qi : -qi;
    const float si = scales[no / 4 + ki];
    const int64_t plane = static_cast<int64_t>(mo) * mi;

    for (int o = blockIdx.y; o < fo; o += gridDim.y) {
        const int b = o >= no / 4;
        const int ko = o - b * (no / 4);
        const int qo = ko - no / 8;
        // Pruned rows are already ordered from -no/8 through no/8 - 1.
        const int row = Compact && cropped ? ko : (qo < 0 ? qo + mo : qo);
        const int64_t base = (4 * b + 2 * c) * plane + static_cast<int64_t>(row) * mi;
        const int64_t top = static_cast<int64_t>(2 * o) * fi + i;
        const float scale = scales[ko] * si;

        if constexpr (Adjoint) {
            const float2 cos_row = detail::load_pair_as_float2(pairs, top);
            const float2 sin_row = detail::load_pair_as_float2(pairs, top + fi);
            spectrum[base + ip] = make_float2(
                (cos_row.x - sin_row.y) * scale, (sin_row.x + cos_row.y) * scale);
            spectrum[base + plane + im] = make_float2(
                (cos_row.x + sin_row.y) * scale, (sin_row.x - cos_row.y) * scale);
            if constexpr (Compact) {
                // M=3L. Each active row owns its omitted columns. Only
                // the first L rows also own an entire omitted row. For
                // negative frequencies the column gap starts at L+1.
                constexpr float2 zero{0.0f, 0.0f};
                const int gap = ki + ni / 8;
                if (ki < ni / 8) {
                    spectrum[base + gap] = zero;
                    spectrum[base + plane + gap + 1] = zero;
                }
                if (!cropped && ko < no / 8) {
                    const int64_t blank = (4 * b + 2 * c) * plane
                        + static_cast<int64_t>(ko + no / 8) * mi;
                    spectrum[blank + ip] = zero;
                    spectrum[blank + plane + im] = zero;
                    if (ki < ni / 8) {
                        spectrum[blank + gap] = zero;
                        spectrum[blank + plane + gap + 1] = zero;
                    }
                }
            }
        } else {
            const float2 plus = spectrum[base + ip];
            const float2 minus = spectrum[base + plane + im];
            detail::store_pair_from_float2(pairs, top,
                (plus.x + minus.x) * scale, (plus.y - minus.y) * scale);
            detail::store_pair_from_float2(pairs, top + fi,
                (plus.y + minus.y) * scale, (minus.x - plus.x) * scale);
        }
    }
}

struct WeightGridScalesKey {
    int dev_idx;
    int compact;
    int no;
    int ni;
    bool operator==(const WeightGridScalesKey& o) const {
        return dev_idx == o.dev_idx && compact == o.compact && no == o.no && ni == o.ni;
    }
};

struct WeightGridScalesKeyHash {
    size_t operator()(const WeightGridScalesKey& k) const {
        size_t h = static_cast<size_t>(k.dev_idx) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<size_t>(k.compact) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.no) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ni) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct WeightGridScalesEntry {
    at::Tensor tensor;
    cudaStream_t creator_stream = nullptr;
    cudaEvent_t ready_event = nullptr;
    bool is_ready = false;
};

struct WeightGridScalesCache {
    std::mutex mu;
    std::unordered_map<WeightGridScalesKey, WeightGridScalesEntry, WeightGridScalesKeyHash> entries;
};

inline WeightGridScalesCache& weight_grid_scales_cache() {
    static WeightGridScalesCache* cache = new WeightGridScalesCache();
    return *cache;
}

template <bool Compact>
inline at::Tensor compute_weight_grid_scales(
    int no, int ni, const at::TensorOptions& options, cudaStream_t stream) {
    WeightGridScalesCache* cache = &weight_grid_scales_cache();
    int dev_idx = options.device().index();
    if (dev_idx < 0) {
        C10_CUDA_CHECK(cudaGetDevice(&dev_idx));
    }
    const WeightGridScalesKey key{dev_idx, Compact ? 1 : 0, no, ni};

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);

    {
        std::lock_guard<std::mutex> lock(cache->mu);
        auto it = cache->entries.find(key);
        if (it != cache->entries.end()) {
            WeightGridScalesEntry& entry = it->second;
            if (!entry.is_ready && !is_capturing && entry.ready_event != nullptr) {
                if (cudaEventQuery(entry.ready_event) == cudaSuccess) {
                    entry.is_ready = true;
                    cudaEventDestroy(entry.ready_event);
                    entry.ready_event = nullptr;
                } else if (stream != entry.creator_stream) {
                    C10_CUDA_CHECK(cudaStreamWaitEvent(stream, entry.ready_event, 0));
                }
            }
            if (entry.is_ready || stream == entry.creator_stream || !is_capturing) {
                return entry.tensor;
            }
        }
    }

    constexpr int threads = 128;
    const int count = no / 4 + ni / 4;
    auto scales = at::empty({count}, options.dtype(at::kFloat));
    weight_grid_scales<Compact><<<(count + threads - 1) / threads, threads, 0, stream>>>(
        scales.data_ptr<float>(), no, ni);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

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
                key, WeightGridScalesEntry{scales, stream, ev, ev == nullptr}).second;
            if (!inserted && ev != nullptr) {
                cudaEventDestroy(ev);
            }
        } else if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    return scales;
}

template <bool Adjoint, bool Compact>
inline void launch_weight_grid_pairs(
    at::Tensor& spectrum, at::Tensor& packed, int no, int ni, cudaStream_t stream) {
    constexpr int threads = 128;
    at::Tensor scales = compute_weight_grid_scales<Compact>(no, ni, packed.options(), stream);

    const dim3 blocks((ni / 2 + threads - 1) / threads, std::min(no / 2, 65535));
    auto* grid = reinterpret_cast<float2*>(spectrum.data_ptr<c10::complex<float>>());
    const bool cropped = Compact && spectrum.size(1) == no / 4;
    if constexpr (Compact && !Adjoint) {
        if (packed.scalar_type() == at::kBFloat16) {
            weight_grid_pairs<false, true><<<blocks, threads, 0, stream>>>(
                scales.data_ptr<float>(), grid, packed.data_ptr<at::BFloat16>(), no, ni, cropped);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
    weight_grid_pairs<Adjoint, Compact><<<blocks, threads, 0, stream>>>(
        scales.data_ptr<float>(), grid, packed.data_ptr<float>(), no, ni, cropped);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Stream one (b, c) pair (2 of the 8 complex planes) at a time on large
// pruned grids (>= 512K cells, i.e. D >= 1024 FFN projections). This cuts
// grid + mid transient memory by 4x (240 MiB -> 60 MiB at D=2048) so both
// active pair buffers fit inside Ada's 96 MiB L2 cache while preserving
// full SM occupancy.
inline bool stream_pairs_enabled(int mo, int mi) {
    return static_cast<int64_t>(mo) * mi >= 512LL * 1024;
}

// The caller binds the current device and stream. ATen owns the cuFFT
// plans and workspace. Neither complex grid survives a weight evaluation.
template <bool Compact>
inline at::Tensor synthesize_weight(
    const at::Tensor& p, int no, int ni, cudaStream_t stream,
    c10::ScalarType dtype, bool spectral = false) {
    const auto weight_options = p.options().dtype(dtype);
    if (p.size(0) == 0) return at::zeros({no, ni}, weight_options);
    const int mo = atom_detail::grid_extent<Compact>(no);
    const int mi = atom_detail::grid_extent<Compact>(ni);

    auto packed = at::empty({no, ni}, spectral ? weight_options : p.options());
    bool streamed = false;
    if constexpr (Compact) {
        const bool vert_pruned = pruned::enabled(no, ni);
        const bool horiz_pruned = pruned_rows::enabled(ni);
        if (vert_pruned && horiz_pruned && stream_pairs_enabled(mo, mi)) {
            TiledSpreadPairState spread_st =
                prepare_spread_tiled8_pair<true>(p, no, ni, stream);
            if (spread_st.valid) {
                const auto cplx_opts = p.options().dtype(at::kComplexFloat);
                // Interleave the 2 active planes per cell as [rows, mi, 2] complex64
                // (= [rows, mi] float4) for 128-bit STG/LDG and half the L1/L2 lines.
                at::Tensor grid_pair = at::empty({mo, mi, 2}, cplx_opts);
                at::Tensor mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
                at::Tensor v_roots = pruned::make_roots(mo, cplx_opts, stream);
                at::Tensor h_roots = pruned_rows::make_roots(ni, cplx_opts, stream);
                at::Tensor scales =
                    compute_weight_grid_scales<true>(no, ni, p.options(), stream);
                for (int bc = 0; bc < 4; ++bc) {
                    emit_spread_tiled8_pair(spread_st, grid_pair, bc, stream);
                    if (bc == 3) spread_st.scratch.reset();
                    pruned::transform_vertical_into<false>(
                        grid_pair, mid_pair, v_roots, mo, 2 * mi, 1, stream);
                    if (packed.scalar_type() == at::kBFloat16) {
                        pruned_rows::dispatch_fwd_pair<at::BFloat16>(
                            mid_pair, scales, h_roots, packed, no, ni, no / 4, true, bc, stream);
                    } else {
                        pruned_rows::dispatch_fwd_pair<float>(
                            mid_pair, scales, h_roots, packed, no, ni, no / 4, true, bc, stream);
                    }
                }
                streamed = true;
            }
        }
    }

    if (!streamed) {
        auto grid = at::empty({8, mo, mi}, p.options().dtype(at::kComplexFloat));
        spread_tiled8<Compact>(p, grid, no, ni, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if constexpr (Compact) {
            const bool vert_pruned = pruned::enabled(no, ni);
            if (pruned_rows::enabled(ni)) {
                auto mid = vert_pruned
                    ? pruned::transform_vertical<false>(std::move(grid), mo, mi, stream)
                    : at::fft_ifft(grid, std::nullopt, -2, c10::string_view("forward"))
                          .contiguous();
                grid.reset();
                at::Tensor scales =
                    compute_weight_grid_scales<true>(no, ni, p.options(), stream);
                const int rows = vert_pruned ? no / 4 : mo;
                if (packed.scalar_type() == at::kBFloat16) {
                    pruned_rows::dispatch_fwd<at::BFloat16>(
                        mid, scales, packed, no, ni, rows, vert_pruned, stream);
                } else {
                    pruned_rows::dispatch_fwd<float>(
                        mid, scales, packed, no, ni, rows, vert_pruned, stream);
                }
                mid.reset();
            } else {
                auto spectrum = vert_pruned
                    ? pruned::transform<false>(std::move(grid), mo, mi, stream)
                    : at::fft_ifft2(grid, std::nullopt, {-2, -1}, c10::string_view("forward"))
                          .contiguous();
                grid.reset();
                launch_weight_grid_pairs<false, true>(spectrum, packed, no, ni, stream);
                spectrum.reset();
            }
        } else {
            auto spectrum =
                at::fft_ifft2(grid, std::nullopt, {-2, -1}, c10::string_view("forward"))
                    .contiguous();
            grid.reset();
            launch_weight_grid_pairs<false, false>(spectrum, packed, no, ni, stream);
            spectrum.reset();
        }
    }

    // The spectral plan feeds the pair matrix directly to GEMM.
    // In both bases only the GEMM operand is rounded to the selected dtype.
    if (spectral) return packed;
    auto w = at::empty({no, ni}, weight_options);
    spectral_weight_to_spatial(packed, w, stream);
    return w;
}

template <bool Compact>
inline at::Tensor differentiate_weight(
    const at::Tensor& p, at::Tensor dw, int no, int ni, cudaStream_t stream,
    bool spectral = false) {
    if (p.size(0) == 0) return at::empty_like(p);
    at::Tensor packed;
    if (spectral) {
        packed = std::move(dw);
    } else {
        packed = at::empty({no, ni}, p.options());
        spatial_weight_to_spectral(dw, packed, stream);
        dw.reset();
    }

    const int mo = atom_detail::grid_extent<Compact>(no);
    const int mi = atom_detail::grid_extent<Compact>(ni);
    if constexpr (Compact) {
        const bool vert_pruned = pruned::enabled(no, ni);
        const bool horiz_pruned = pruned_rows::enabled(ni);
        if (vert_pruned && horiz_pruned && stream_pairs_enabled(mo, mi)) {
            at::Tensor grad_p = at::empty_like(p);
            const auto cplx_opts = p.options().dtype(at::kComplexFloat);
            gather_order::GatherOrderState g_st =
                gather_order::prepare_gather_order<true>(p, grad_p, no, ni, stream);
            at::Tensor d_mid_pair = at::empty({no / 4, mi, 2}, cplx_opts);
            at::Tensor grid_pair = at::empty({mo, mi, 2}, cplx_opts);
            at::Tensor h_roots = pruned_rows::make_roots(ni, cplx_opts, stream);
            at::Tensor v_roots = pruned::make_roots(mo, cplx_opts, stream);
            at::Tensor scales =
                compute_weight_grid_scales<true>(no, ni, p.options(), stream);
            for (int bc = 0; bc < 4; ++bc) {
                pruned_rows::dispatch_bwd_pair(
                    packed, scales, h_roots, d_mid_pair, no, ni, no / 4, true, bc, stream);
                pruned::transform_vertical_into<true>(
                    d_mid_pair, grid_pair, v_roots, mo, 2 * mi, 1, stream);
                gather_order::gather_pair_with_order<true>(
                    p, grid_pair, grad_p, g_st, bc, stream);
            }
            return grad_p;
        }
    }

    at::Tensor grid;
    if constexpr (Compact) {
        const bool vert_pruned = pruned::enabled(no, ni);
        if (pruned_rows::enabled(ni)) {
            at::Tensor scales = compute_weight_grid_scales<true>(no, ni, p.options(), stream);
            const int rows = vert_pruned ? no / 4 : mo;
            auto d_mid = vert_pruned
                ? at::empty({8, rows, mi}, p.options().dtype(at::kComplexFloat))
                : at::zeros({8, rows, mi}, p.options().dtype(at::kComplexFloat));
            pruned_rows::dispatch_bwd(packed, scales, d_mid, no, ni, rows, vert_pruned, stream);
            packed.reset();
            grid = vert_pruned
                ? pruned::transform_vertical<true>(std::move(d_mid), mo, mi, stream)
                : at::fft_fft(d_mid, std::nullopt, -2).contiguous();
            d_mid.reset();
        } else {
            auto spectrum = at::empty(
                {8, vert_pruned ? no / 4 : mo, mi}, p.options().dtype(at::kComplexFloat));
            launch_weight_grid_pairs<true, true>(spectrum, packed, no, ni, stream);
            packed.reset();
            grid = vert_pruned
                ? pruned::transform<true>(std::move(spectrum), mo, mi, stream)
                : at::fft_fft2(spectrum, std::nullopt, {-2, -1}).contiguous();
            spectrum.reset();
        }
    } else {
        auto spectrum = at::zeros({8, mo, mi}, p.options().dtype(at::kComplexFloat));
        launch_weight_grid_pairs<true, false>(spectrum, packed, no, ni, stream);
        packed.reset();
        // Both transforms are unnormalized, so the negative-sign FFT here is
        // the real-inner-product adjoint of the positive-sign FFT in forward.
        grid = at::fft_fft2(spectrum, std::nullopt, {-2, -1}).contiguous();
        spectrum.reset();
    }

    auto grad_p = at::empty_like(p);
    gather_order::gather_by_tile<Compact>(p, grid, grad_p, no, ni, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_p;
}

}  // namespace torchcst::split_fourier::weight_grid_detail
