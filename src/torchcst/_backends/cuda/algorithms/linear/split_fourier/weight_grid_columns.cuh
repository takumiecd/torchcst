#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/fft_fft.h>
#include <ATen/ops/fft_ifft.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <optional>
#include <unordered_map>

#include "arch_traits.cuh"

namespace torchcst::split_fourier::weight_grid_detail::pruned {

// The positive-sign FFT of the M=3n/8 output axis only needs frequencies
// [-M/3,M/3). Store them in this order so that pair row k reads row k.
// Backward is the conjugate transpose of exactly this restriction.
// The grid is complex without Hermitian symmetry. All eight planes remain.
//
// With N=R*B^2 and W(n)=exp(2*pi*i/n), factor n=j+RB*u, j=r+R*v and
// q=a+B*b+B^2*c. The three butterfly stages compute
//   X[a,j]   = W(N)^(a*j)  sum_u x[j+RB*u] W(B)^(a*u)
//   Z[a,b,r] = W(RB)^(b*r) sum_v X[a,r+R*v] W(B)^(b*v)
//   y[q]     =             sum_r Z[a,b,r] W(R)^(c*r).
// In the last stage c=f+R*g/3. Pruning the g=1 output avoids both its
// writes and all horizontal FFTs for that omitted third of the rows.
using Z = float2;
__device__ __forceinline__ Z add(Z a, Z b) {
    return {a.x + b.x, a.y + b.y};
}
__device__ __forceinline__ Z sub(Z a, Z b) {
    return {a.x - b.x, a.y - b.y};
}
__device__ __forceinline__ Z mul(Z a, Z b) {
    return {fmaf(-a.y, b.y, a.x * b.x), fmaf(a.y, b.x, a.x * b.y)};
}
template <int Sign> __device__ __forceinline__ Z rotate(Z a) {
    return {-Sign * a.y, Sign * a.x};
}
template <int Sign> __device__ __forceinline__ Z tw(Z a, Z w) {
    return mul(a, {w.x, Sign * w.y});
}

// W16^j, j=0..7. The branch index is known after unrolling.
template <int S> __device__ __forceinline__ Z w16(Z v, int j) {
    constexpr float h = 0.7071067811865475244f;
    constexpr float c = 0.9238795325112867561f, s = 0.3826834323650897717f;
    switch (j) {
        case 0:
            return v;
        case 1:
            return mul(v, {c, S * s});
        case 2:
            return {h * (v.x - S * v.y), h * (S * v.x + v.y)};
        case 3:
            return mul(v, {s, S * c});
        case 4:
            return rotate<S>(v);
        case 5:
            return mul(v, {-s, S * c});
        case 6:
            return {-h * (v.x + S * v.y), h * (S * v.x - v.y)};
        default:
            return mul(v, {-c, S * s});
    }
}

template <int N, int S> __device__ __forceinline__ void small(Z* x) {
    if constexpr (N == 1) {
        return;
    } else if constexpr (N == 2) {
        const Z a = x[0], b = x[1];
        x[0] = add(a, b);
        x[1] = sub(a, b);
    } else if constexpr (N == 3) {
        constexpr float h = 0.8660254037844386468f;
        const Z u = add(x[1], x[2]), v = rotate<S>(sub(x[1], x[2]));
        const Z a = {fmaf(-0.5f, u.x, x[0].x), fmaf(-0.5f, u.y, x[0].y)};
        x[0] = add(x[0], u);
        x[1] = {fmaf(h, v.x, a.x), fmaf(h, v.y, a.y)};
        x[2] = {fmaf(-h, v.x, a.x), fmaf(-h, v.y, a.y)};
    } else if constexpr (N == 6) {
        Z e[3] = {x[0], x[2], x[4]};
        Z o[3] = {x[1], x[3], x[5]};
        small<3, S>(e);
        small<3, S>(o);
        constexpr float h = 0.8660254037844386468f;
        const Z y0 = o[0];
        const Z y1 = mul(o[1], {0.5f, S * h});
        const Z y2 = mul(o[2], {-0.5f, S * h});
        x[0] = add(e[0], y0);
        x[3] = sub(e[0], y0);
        x[1] = add(e[1], y1);
        x[4] = sub(e[1], y1);
        x[2] = add(e[2], y2);
        x[5] = sub(e[2], y2);
    } else {
        static_assert(N == 4 || N == 8 || N == 16);
        Z e[N / 2], o[N / 2];
#pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            e[j] = x[2 * j];
            o[j] = x[2 * j + 1];
        }
        small<N / 2, S>(e);
        small<N / 2, S>(o);
#pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            const Z y = w16<S>(o[j], j * (16 / N));
            x[j] = add(e[j], y);
            x[j + N / 2] = sub(e[j], y);
        }
    }
}

// N = R*B*B. Input row n=j+RB*u, j=r+R*v. Output row q=a+B*b+B²*c.
// Cols=4 columns per CTA give a full 32-byte sector at every visited row for
// widths <= 8192; on >= 200 KiB opt-in SMEM GPUs (B300/B200/H100), Cols=4
// extends to 12288 (144.5 KiB) and 16384 (192.5 KiB) while Cols=8 covers 4096
// (97.0 KiB) and 6144 (145.0 KiB). On <= 99 KiB GPUs (SM89/SM120a), Cols=2
// keeps 12288 (72.3 KiB) and 16384 (96.3 KiB) single-pass.
// Shared storage is [a][j][lane]. A padding row per a avoids bank
// conflicts at fixed (r,b) while traversing a in the last stage.
template <int R, int B, bool Adj, int Cols = 4> struct Column {
    static_assert(
        (R == 3 || R == 6 || R == 9 || R == 12 || R == 18 || R == 24) &&
        (B == 8 || B == 16));
    static_assert(Cols == 2 || Cols == 4 || Cols == 8);
    static constexpr int kCols = Cols;
    static constexpr int N = R * B * B, U = R / 3, J = R * B, K = B * B;
    static constexpr int Sign = Adj ? -1 : 1;
    static constexpr int In = Adj ? 2 * N / 3 : N, Out = Adj ? N : 2 * N / 3;
    static constexpr int Size = Cols * (J + 1) * B;
    static constexpr int Torig = Cols * J, Tcrop = Cols * K;
    static constexpr int Threads =
        (Torig <= 768 && Cols <= 4)
            ? (B == 8 ? (Torig > Tcrop ? Torig : Tcrop) : (Torig > Tcrop / 2 ? Torig : Tcrop / 2))
            : (Torig == 1152 ? 576 : 512);
    static_assert(Threads % 32 == 0 && Threads <= 768);

    __device__ __forceinline__ static void outer(const Z* src, Z* dst, const Z* w, Z* sm,
                                                 int stride, int t) {
        if (t >= Torig) return;
        const int lane = t % Cols, j = t / Cols;
        Z x[B];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if constexpr (Adj) {
                const Z z = sm[i * (J + 1) * Cols + t];
                x[i] = (i == 0 ? z : tw<-1>(z, w[i * J + j]));
            } else {
                x[i] = src[static_cast<int64_t>(j + i * J) * stride + lane];
            }
        }
        small<B, Sign>(x);
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if constexpr (Adj)
                dst[static_cast<int64_t>(j + i * J) * stride + lane] = x[i];
            else
                sm[i * (J + 1) * Cols + t] = (i == 0 ? x[i] : tw<1>(x[i], w[i * J + j]));
        }
    }

    __device__ __forceinline__ static void middle(const Z* w, Z* sm, int t) {
        if (t >= Torig) return;
        const int r = (t / Cols) % R, a = t / (Cols * R);
        Z* base = sm + (a * (J + 1) + r) * Cols + t % Cols;
        Z x[B];
// Each thread reads and writes only its own B entries here.
#pragma unroll
        for (int i = 0; i < B; ++i) {
            const Z z = base[i * Cols * R];
            x[i] = (Adj && i != 0 ? tw<-1>(z, w[N + i * R + r]) : z);
        }
        small<B, Sign>(x);
#pragma unroll
        for (int i = 0; i < B; ++i)
            base[i * Cols * R] = (!Adj && i != 0 ? tw<1>(x[i], w[N + i * R + r]) : x[i]);
    }

    // R=3U, r=3p+s, c=f+gU. Only g=0 and g=2 survive. Combine
    // their exact two radix-3 outputs, or apply that 2x3 map's
    // conjugate transpose in the reverse pass. No gap initialization.
    __device__ __forceinline__ static void edge(const Z* src, Z* dst, const Z* w, Z* sm, int stride,
                                                int t) {
        if (t >= Tcrop) return;
        const int lane = t % Cols, ab = t / Cols, a = ab % B, b = ab / B;
        Z* base = sm + (a * (J + 1) + b * R) * Cols + lane;
        constexpr float h = 0.8660254037844386468f;
        Z x[3][U];
        const Z* wt = w + N + J;
        if constexpr (Adj) {
#pragma unroll
            for (int f = 0; f < U; ++f) {
                const int k = ab + K * f;
                const Z high = src[static_cast<int64_t>(k) * stride + lane];
                const Z low = src[static_cast<int64_t>(k + N / 3) * stride + lane];
                x[0][f] = add(low, high);
                const Z u = {fmaf(-0.5f, high.x, low.x), fmaf(-0.5f, high.y, low.y)};
                const Z v = rotate<1>(high);
                const Z a1 = {fmaf(h, v.x, u.x), fmaf(h, v.y, u.y)};
                const Z a2 = {fmaf(-h, v.x, u.x), fmaf(-h, v.y, u.y)};
                x[1][f] = f == 0 ? a1 : tw<-1>(a1, wt[f]);
                x[2][f] = f == 0 ? a2 : tw<-1>(a2, wt[U + f]);
            }
        } else {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
#pragma unroll
                for (int p = 0; p < U; ++p)
                    x[s][p] = base[(3 * p + s) * Cols];
            }
        }
#pragma unroll
        for (int s = 0; s < 3; ++s)
            small<U, Sign>(x[s]);
        if constexpr (Adj) {
#pragma unroll
            for (int s = 0; s < 3; ++s) {
#pragma unroll
                for (int p = 0; p < U; ++p)
                    base[(3 * p + s) * Cols] = x[s][p];
            }
        } else {
#pragma unroll
            for (int f = 0; f < U; ++f) {
                const Z z0 = x[0][f];
                const Z z1 = f == 0 ? x[1][f] : tw<1>(x[1][f], wt[f]);
                const Z z2 = f == 0 ? x[2][f] : tw<1>(x[2][f], wt[U + f]);
                const Z u = add(z1, z2), v = rotate<-1>(sub(z1, z2));
                const Z a0 = {fmaf(-0.5f, u.x, z0.x), fmaf(-0.5f, u.y, z0.y)};
                const Z high = {fmaf(h, v.x, a0.x), fmaf(h, v.y, a0.y)};
                const int k = ab + K * f;
                dst[static_cast<int64_t>(k) * stride + lane] = high;
                dst[static_cast<int64_t>(k + N / 3) * stride + lane] = add(z0, u);
            }
        }
    }
};

template <class C, bool Adj>
__global__ void __launch_bounds__(C::Threads)
    columns(const Z* __restrict__ src, Z* __restrict__ dst, const Z* __restrict__ w, int cols) {
    extern __shared__ float2 sm[];
    const Z* in = src + static_cast<int64_t>(blockIdx.y) * C::In * cols + C::kCols * blockIdx.x;
    Z* out = dst + static_cast<int64_t>(blockIdx.y) * C::Out * cols + C::kCols * blockIdx.x;
    const int t = threadIdx.x;
    if constexpr (Adj) {
        if constexpr (C::Threads >= C::Tcrop) {
            C::edge(in, out, w, sm, cols, t);
        } else {
#pragma unroll
            for (int i = t; i < C::Tcrop; i += C::Threads) {
                C::edge(in, out, w, sm, cols, i);
            }
        }
    } else {
        if constexpr (C::Threads >= C::Torig) {
            C::outer(in, out, w, sm, cols, t);
        } else {
#pragma unroll
            for (int i = t; i < C::Torig; i += C::Threads) {
                C::outer(in, out, w, sm, cols, i);
            }
        }
    }
    __syncthreads();
    if constexpr (C::Threads >= C::Torig) {
        C::middle(w, sm, t);
    } else {
#pragma unroll
        for (int i = t; i < C::Torig; i += C::Threads) {
            C::middle(w, sm, i);
        }
    }
    __syncthreads();
    if constexpr (Adj) {
        if constexpr (C::Threads >= C::Torig) {
            C::outer(in, out, w, sm, cols, t);
        } else {
#pragma unroll
            for (int i = t; i < C::Torig; i += C::Threads) {
                C::outer(in, out, w, sm, cols, i);
            }
        }
    } else {
        if constexpr (C::Threads >= C::Tcrop) {
            C::edge(in, out, w, sm, cols, t);
        } else {
#pragma unroll
            for (int i = t; i < C::Tcrop; i += C::Threads) {
                C::edge(in, out, w, sm, cols, i);
            }
        }
    }
}

// Compute N + RB + 2R/3 roots on stream. Cached per (device, rows) outside
// CUDA Graph capture so zero FP64 sincos kernels run after first warmup.
static __global__ void phases(Z* out, int n, int j, int r) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int u = r / 3;
    if (i >= n + j + 2 * u) return;
    // Three row-major outer products of integer ranges, skipping the
    // all-ones row in the third. Conjugation is folded into tw<Sign>.
    const int k = i < n ? i : (i < n + j ? i - n : i - n - j + u);
    const int stride = i < n ? j : (i < n + j ? r : u);
    const int length = i < n ? n : (i < n + j ? j : r);
    const double phase =
        6.283185307179586476925286766559 * double((k / stride) * (k % stride)) / length;
    double s, c;
    sincos(phase, &s, &c);
    out[i] = {static_cast<float>(c), static_cast<float>(s)};
}

struct PrunedRootsKey {
    int dev_idx;
    int rows;
    bool operator==(const PrunedRootsKey& o) const {
        return dev_idx == o.dev_idx && rows == o.rows;
    }
};

struct PrunedRootsKeyHash {
    size_t operator()(const PrunedRootsKey& k) const {
        return (static_cast<size_t>(k.dev_idx) * 1315423911ULL) ^
               static_cast<size_t>(k.rows);
    }
};

struct PrunedRootsEntry {
    at::Tensor tensor;
    cudaStream_t creator_stream = nullptr;
    cudaEvent_t ready_event = nullptr;
    bool is_ready = false;
};

struct PrunedRootsCache {
    std::mutex mu;
    std::unordered_map<PrunedRootsKey, PrunedRootsEntry, PrunedRootsKeyHash> entries;
};

inline at::Tensor make_roots(
    int rows, const at::TensorOptions& options, cudaStream_t stream) {
    static PrunedRootsCache* cache = new PrunedRootsCache();
    int dev_idx = options.device().index();
    if (dev_idx < 0) {
        C10_CUDA_CHECK(cudaGetDevice(&dev_idx));
    }
    const PrunedRootsKey key{dev_idx, rows};

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);

    {
        std::lock_guard<std::mutex> lock(cache->mu);
        auto it = cache->entries.find(key);
        if (it != cache->entries.end()) {
            PrunedRootsEntry& entry = it->second;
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

    int r = 0, b = 0;
    switch (rows) {
        case 192:  r = 3;  b = 8;  break;
        case 384:  r = 6;  b = 8;  break;
        case 576:  r = 9;  b = 8;  break;
        case 768:  r = 12; b = 8;  break;
        case 1152: r = 18; b = 8;  break;
        case 1536: r = 6;  b = 16; break;
        case 2304: r = 9;  b = 16; break;
        case 3072: r = 12; b = 16; break;
        case 4608: r = 18; b = 16; break;
        case 6144: r = 24; b = 16; break;
        default:
            TORCH_INTERNAL_ASSERT(false, "unsupported compact FFT column length");
    }
    const int n = r * b * b;
    const int j = r * b;
    const int u = r / 3;
    const int length = n + j + 2 * u;
    at::Tensor roots = at::empty({length}, options.dtype(at::kComplexFloat));
    auto* w = reinterpret_cast<Z*>(roots.data_ptr<c10::complex<float>>());
    phases<<<(length + 127) / 128, 128, 0, stream>>>(w, n, j, r);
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
                key, PrunedRootsEntry{roots, stream, ev, ev == nullptr}).second;
            if (!inserted && ev != nullptr) {
                cudaEventDestroy(ev);
            }
        } else if (ev != nullptr) {
            cudaEventDestroy(ev);
        }
    }
    return roots;
}

template <int R, int B, bool Adj, int Cols = 4>
inline void launch_planes(
    const at::Tensor& x,
    at::Tensor& y,
    const at::Tensor& roots,
    int cols,
    int num_planes,
    cudaStream_t stream) {
    using C = Column<R, B, Adj, Cols>;
    constexpr int bytes = sizeof(Z) * C::Size;
    static_assert(bytes <= 228 * 1024);
    if constexpr (bytes > 48 * 1024) {
        static std::atomic<uint64_t> smem_configured{0ULL};
        C10_CUDA_CHECK(ensure_dynamic_smem_bitmask(
            smem_configured, columns<C, Adj>, bytes, x.device().index()));
    }
    const auto* w = reinterpret_cast<const Z*>(roots.data_ptr<c10::complex<float>>());
    const auto* src = reinterpret_cast<const Z*>(x.data_ptr<c10::complex<float>>());
    auto* dst = reinterpret_cast<Z*>(y.data_ptr<c10::complex<float>>());
    const dim3 blocks(cols / Cols, num_planes);
    columns<C, Adj><<<blocks, C::Threads, bytes, stream>>>(src, dst, w, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int R, int B, bool Adj, int Cols = 4>
inline void launch(const at::Tensor& x, at::Tensor& y, int cols, cudaStream_t stream) {
    using C = Column<R, B, Adj, Cols>;
    at::Tensor roots = make_roots(C::N, x.options(), stream);
    launch_planes<R, B, Adj, Cols>(x, y, roots, cols, 8, stream);
}

// Enable pruned vertical FFT on SM >= 8.0 (Ampere, Ada, Hopper, Blackwell B200/B300,
// RTX PRO 6000 SM120a) for every (no, ni) pair whose axes have compiled mixed-radix
// kernels (512..16384): covers 4D/3D FFN shapes up to 8B (D=4096, FFN=12288/16384),
// 3B (D=3072, FFN=8192/12288), D x D Attention Q/K/V/O, and fused QKV projections.
inline bool supported_dim(int n) {
    return n == 512 || n == 1024 || n == 1536 || n == 2048 || n == 3072 ||
           n == 4096 || n == 6144 || n == 8192 || n == 12288 || n == 16384;
}

inline int required_smem_bytes(int no) {
    switch (no) {
        case 512:   return sizeof(Z) * Column<3, 8, false, 4>::Size;
        case 1024:  return sizeof(Z) * Column<6, 8, false, 4>::Size;
        case 1536:  return sizeof(Z) * Column<9, 8, false, 4>::Size;
        case 2048:  return sizeof(Z) * Column<12, 8, false, 4>::Size;
        case 3072:  return sizeof(Z) * Column<18, 8, false, 4>::Size;
        case 4096:  return sizeof(Z) * Column<6, 16, false, 4>::Size;
        case 6144:  return sizeof(Z) * Column<9, 16, false, 4>::Size;
        case 8192:  return sizeof(Z) * Column<12, 16, false, 4>::Size;
        case 12288: return sizeof(Z) * Column<18, 16, false, 2>::Size;
        case 16384: return sizeof(Z) * Column<24, 16, false, 2>::Size;
        default:    return 0;
    }
}

inline bool enabled(int no, int ni) {
    if (!supported_dim(no) || !supported_dim(ni) || current_sm_arch() < 800) return false;
    const int bytes = required_smem_bytes(no);
    if (bytes == 0) return false;
    return current_max_optin_smem_bytes() >= bytes;
}

template <bool Adj>
inline void transform_vertical_into(
    const at::Tensor& input,
    at::Tensor& output,
    const at::Tensor& roots,
    int rows,
    int cols,
    int num_planes,
    cudaStream_t stream) {
    const int optin_smem = current_max_optin_smem_bytes(input.device().index());
    const bool wide_smem = (optin_smem >= 200 * 1024);
    switch (rows) {
        case 192:
            launch_planes<3, 8, Adj, 4>(input, output, roots, cols, num_planes, stream);
            break;
        case 384:
            launch_planes<6, 8, Adj, 4>(input, output, roots, cols, num_planes, stream);
            break;
        case 576:
            launch_planes<9, 8, Adj, 4>(input, output, roots, cols, num_planes, stream);
            break;
        case 768:
            launch_planes<12, 8, Adj, 4>(input, output, roots, cols, num_planes, stream);
            break;
        case 1152:
            launch_planes<18, 8, Adj, 4>(input, output, roots, cols, num_planes, stream);
            break;
        case 1536:
            if (wide_smem && (cols % 8) == 0) {
                launch_planes<6, 16, Adj, 8>(input, output, roots, cols, num_planes, stream);
            } else {
                launch_planes<6, 16, Adj, 4>(input, output, roots, cols, num_planes, stream);
            }
            break;
        case 2304:
            if (wide_smem && (cols % 8) == 0) {
                launch_planes<9, 16, Adj, 8>(input, output, roots, cols, num_planes, stream);
            } else {
                launch_planes<9, 16, Adj, 4>(input, output, roots, cols, num_planes, stream);
            }
            break;
        case 3072:
            launch_planes<12, 16, Adj, 4>(input, output, roots, cols, num_planes, stream);
            break;
        case 4608:
            if (wide_smem && (cols % 4) == 0) {
                launch_planes<18, 16, Adj, 4>(input, output, roots, cols, num_planes, stream);
            } else {
                launch_planes<18, 16, Adj, 2>(input, output, roots, cols, num_planes, stream);
            }
            break;
        case 6144:
            if (wide_smem && (cols % 4) == 0) {
                launch_planes<24, 16, Adj, 4>(input, output, roots, cols, num_planes, stream);
            } else {
                launch_planes<24, 16, Adj, 2>(input, output, roots, cols, num_planes, stream);
            }
            break;
        default:
            TORCH_INTERNAL_ASSERT(false, "unsupported compact FFT column length");
    }
}

template <bool Adj>
inline at::Tensor transform_vertical(at::Tensor input, int rows, int cols, cudaStream_t stream) {
    auto output = at::empty({8, Adj ? rows : 2 * rows / 3, cols}, input.options());
    at::Tensor roots = make_roots(rows, input.options(), stream);
    transform_vertical_into<Adj>(input, output, roots, rows, cols, 8, stream);
    input.reset();
    return output;
}

template <bool Adj>
inline at::Tensor transform(at::Tensor input, int rows, int cols, cudaStream_t stream) {
    // Forward: restrict vertical outputs, then transform the retained rows.
    // Adjoint: reverse that order. Both one-dimensional FFTs are unscaled.
    if constexpr (Adj) input = at::fft_fft(input, std::nullopt, -1).contiguous();
    auto output = transform_vertical<Adj>(std::move(input), rows, cols, stream);
    if constexpr (Adj) return output;
    return at::fft_ifft(output, std::nullopt, -1, c10::string_view("forward")).contiguous();
}

} // namespace torchcst::split_fourier::weight_grid_detail::pruned
