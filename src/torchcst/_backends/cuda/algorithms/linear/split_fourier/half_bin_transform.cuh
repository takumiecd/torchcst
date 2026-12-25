#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <optional>
#include <string_view>

#include "arch_traits.cuh"

namespace torchcst {
namespace split_fourier {

// =============================================================================
// Exact Orthonormal Half-Bin Fourier Transform U_n and U_n^T (v3 Fused Epilogue)
// =============================================================================
// Mathematical contract (M = N / 2, omega_k = (2*k + 1) * pi / N, N even >= 4):
//
//   Forward (spatial_to_spectral / half_bin_fwd): x_hat = x @ U_N^T
//     x_hat[b, 2*k]     = sqrt(2/N) * sum_{j=0}^{N-1} x[b, j] * cos(omega_k * j)
//     x_hat[b, 2*k + 1] = sqrt(2/N) * sum_{j=0}^{N-1} x[b, j] * sin(omega_k * j)
//     Supports FP32/BF16/FP16 input x AND fused FP32 or BF16 output epilogue x_hat!
//
//   Inverse (spectral_to_spatial / half_bin_inv): y = x_hat @ U_N
//     y[b, j] = sqrt(2/N) * sum_{k=0}^{M-1} (x_hat[b, 2*k] * cos(omega_k * j)
//                                          + x_hat[b, 2*k + 1] * sin(omega_k * j))
//     Supports FP32 or BF16 input x_hat AND fused FP32/BF16/FP16 output y!
//
//   2D Weight transforms (square or rectangular [no, ni], fused FP32 or BF16 out):
//     spectral_weight_to_spatial: W      = U_{no}^T @ W_hat @ U_{ni}
//     spatial_weight_to_spectral: dW_hat = U_{no}   @ dW    @ U_{ni}^T
//
// Half-size complex reduction identity (2x fewer FLOPs & SMEM for ALL even N):
//   Since e^{+i * omega_k * (j + M)} = i * (-1)^k * e^{+i * omega_k * j}:
//     Define a[j] = (x[j] + i * x[j + M]) * e^{+i * pi * j / N}  for j = 0..M-1.
//     Let A[m] = sum_{j=0}^{M-1} a[j] * e^{+i * 2*pi * m * j / M} (length-M DFT).
//     Then for every m in [0, M-1]:
//       if m < (M + 1) / 2:  Y[2*m]             = sqrt(2/N) * A[m]
//       else:                Y[2*(M - 1 - m)+1] = sqrt(2/N) * conj(A[m])
//   Because every step is unitary, the inverse (spectral_to_spatial) is the
//   exact adjoint: unpack Y -> A[0..M-1], run length-M negative-exponent DFT,
//   multiply by sqrt(2/N) * e^{-i * pi * j / N}, and unpack (Re, Im) -> (y[j], y[j+M]).
// =============================================================================

namespace detail {

constexpr float kInvSqrt2F = 0.70710678118654752440f;

template <int Bits>
__device__ __forceinline__ int bitrev(int x) {
    return static_cast<int>(__brev(static_cast<unsigned int>(x)) >> (32 - Bits));
}

template <typename T>
__device__ __forceinline__ float load_as_float(const T* ptr) {
    return static_cast<float>(*ptr);
}

template <>
__device__ __forceinline__ float load_as_float<at::BFloat16>(const at::BFloat16* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(ptr));
#else
    return static_cast<float>(*ptr);
#endif
}

template <typename T>
__device__ __forceinline__ void store_from_float(T* ptr, float v) {
    *ptr = static_cast<T>(v);
}

template <>
__device__ __forceinline__ void store_from_float<at::BFloat16>(at::BFloat16* ptr, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    *reinterpret_cast<__nv_bfloat16*>(ptr) = __float2bfloat16_rn(v);
#else
    *ptr = static_cast<at::BFloat16>(v);
#endif
}

template <typename T>
__device__ __forceinline__ float2 load_pair_as_float2(const T* row_ptr, int k) {
    return make_float2(
        load_as_float(row_ptr + 2 * k),
        load_as_float(row_ptr + 2 * k + 1));
}

template <>
__device__ __forceinline__ float2 load_pair_as_float2<float>(const float* row_ptr, int k) {
    return reinterpret_cast<const float2*>(row_ptr)[k];
}

template <>
__device__ __forceinline__ float2 load_pair_as_float2<at::BFloat16>(
    const at::BFloat16* row_ptr, int k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(row_ptr)[k];
    return __bfloat1622float2(v);
#else
    return make_float2(
        static_cast<float>(row_ptr[2 * k]),
        static_cast<float>(row_ptr[2 * k + 1]));
#endif
}

template <typename T>
__device__ __forceinline__ void store_pair_from_float2(
    T* row_ptr, int k, float v0, float v1) {
    store_from_float(row_ptr + 2 * k, v0);
    store_from_float(row_ptr + 2 * k + 1, v1);
}

template <>
__device__ __forceinline__ void store_pair_from_float2<float>(
    float* row_ptr, int k, float v0, float v1) {
    reinterpret_cast<float2*>(row_ptr)[k] = make_float2(v0, v1);
}

template <>
__device__ __forceinline__ void store_pair_from_float2<at::BFloat16>(
    at::BFloat16* row_ptr, int k, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    reinterpret_cast<__nv_bfloat162*>(row_ptr)[k] = __floats2bfloat162_rn(v0, v1);
#else
    row_ptr[2 * k] = static_cast<at::BFloat16>(v0);
    row_ptr[2 * k + 1] = static_cast<at::BFloat16>(v1);
#endif
}

// -----------------------------------------------------------------------------
// Warp-level Decimation-in-Frequency (DIF) butterfly of length Len in {4,8,16,32}
// Sign = +1 for forward (+i * 2*pi*m*j / Len), Sign = -1 for inverse (-i).
// Input: natural-order a[j] in lane j = lane_id & (Len - 1).
// Output: bit-reversed X[bitrev<LogLen>(j)] in lane j.
// All 32 lanes of the warp must participate (no early return before calling).
// -----------------------------------------------------------------------------
template <int Len, int Sign>
__device__ __forceinline__ void warp_fft_dif(float& re, float& im, int j) {
    static_assert(Len == 4 || Len == 8 || Len == 16 || Len == 32,
                  "warp_fft_dif supports power-of-2 sub-warp lengths 4..32");
    static_assert(Sign == 1 || Sign == -1, "Sign must be +1 or -1");
#pragma unroll
    for (int half = Len >> 1; half >= 1; half >>= 1) {
        float other_re = __shfl_xor_sync(0xFFFFFFFFu, re, half, Len);
        float other_im = __shfl_xor_sync(0xFFFFFFFFu, im, half, Len);
        bool is_upper = ((j & half) == 0);
        float nr = is_upper ? (re + other_re) : (other_re - re);
        float ni = is_upper ? (im + other_im) : (other_im - im);
        if (!is_upper && half > 1) {
            int t = j & (half - 1);
            if (t != 0) {
                float angle = static_cast<float>(Sign) *
                              (static_cast<float>(kPi) / static_cast<float>(half)) *
                              static_cast<float>(t);
                float st, ct;
                sincosf(angle, &st, &ct);
                float tr = fmaf(nr, ct, -ni * st);
                float ti = fmaf(nr, st, ni * ct);
                nr = tr;
                ni = ti;
            }
        }
        re = nr;
        im = ni;
    }
}

// In-register DIF length-R FFT (R in {2, 4, 8}) with zero trig calls.
// Output v[q] holds DFT bin m1 = bitrev<LogR>(q).
template <int R, int Sign>
__device__ __forceinline__ void local_fft_dif(float vr[R], float vi[R]) {
    static_assert(R == 2 || R == 4 || R == 8, "local_fft_dif supports R in {2, 4, 8}");
    static_assert(Sign == 1 || Sign == -1, "Sign must be +1 or -1");
    if constexpr (R == 2) {
        float u0r = vr[0] + vr[1], u0i = vi[0] + vi[1];
        float d0r = vr[0] - vr[1], d0i = vi[0] - vi[1];
        vr[0] = u0r; vi[0] = u0i;
        vr[1] = d0r; vi[1] = d0i;
    } else if constexpr (R == 4) {
        float a0r = vr[0] + vr[2], a0i = vi[0] + vi[2];
        float a2r = vr[0] - vr[2], a2i = vi[0] - vi[2];
        float a1r = vr[1] + vr[3], a1i = vi[1] + vi[3];
        float d1r = vr[1] - vr[3], d1i = vi[1] - vi[3];
        float a3r = static_cast<float>(-Sign) * d1i;
        float a3i = static_cast<float>(Sign) * d1r;
        vr[0] = a0r + a1r; vi[0] = a0i + a1i;
        vr[1] = a0r - a1r; vi[1] = a0i - a1i;
        vr[2] = a2r + a3r; vi[2] = a2i + a3i;
        vr[3] = a2r - a3r; vi[3] = a2i - a3i;
    } else if constexpr (R == 8) {
        float b0r = vr[0] + vr[4], b0i = vi[0] + vi[4];
        float b4r = vr[0] - vr[4], b4i = vi[0] - vi[4];

        float b1r = vr[1] + vr[5], b1i = vi[1] + vi[5];
        float d1r = vr[1] - vr[5], d1i = vi[1] - vi[5];
        float b5r = kInvSqrt2F * (d1r - static_cast<float>(Sign) * d1i);
        float b5i = kInvSqrt2F * (d1i + static_cast<float>(Sign) * d1r);

        float b2r = vr[2] + vr[6], b2i = vi[2] + vi[6];
        float d2r = vr[2] - vr[6], d2i = vi[2] - vi[6];
        float b6r = static_cast<float>(-Sign) * d2i;
        float b6i = static_cast<float>(Sign) * d2r;

        float b3r = vr[3] + vr[7], b3i = vi[3] + vi[7];
        float d3r = vr[3] - vr[7], d3i = vi[3] - vi[7];
        float b7r = kInvSqrt2F * (-d3r - static_cast<float>(Sign) * d3i);
        float b7i = kInvSqrt2F * (static_cast<float>(Sign) * d3r - d3i);

        float c0r = b0r + b2r, c0i = b0i + b2i;
        float c2r = b0r - b2r, c2i = b0i - b2i;
        float c1r = b1r + b3r, c1i = b1i + b3i;
        float e1r = b1r - b3r, e1i = b1i - b3i;
        float c3r = static_cast<float>(-Sign) * e1i;
        float c3i = static_cast<float>(Sign) * e1r;

        float c4r = b4r + b6r, c4i = b4i + b6i;
        float c6r = b4r - b6r, c6i = b4i - b6i;
        float c5r = b5r + b7r, c5i = b5i + b7i;
        float e5r = b5r - b7r, e5i = b5i - b7i;
        float c7r = static_cast<float>(-Sign) * e5i;
        float c7i = static_cast<float>(Sign) * e5r;

        vr[0] = c0r + c1r; vi[0] = c0i + c1i;
        vr[1] = c0r - c1r; vi[1] = c0i - c1i;
        vr[2] = c2r + c3r; vi[2] = c2i + c3i;
        vr[3] = c2r - c3r; vi[3] = c2i - c3i;
        vr[4] = c4r + c5r; vi[4] = c4i + c5i;
        vr[5] = c4r - c5r; vi[5] = c4i - c5i;
        vr[6] = c6r + c7r; vi[6] = c6i + c7i;
        vr[7] = c6r - c7r; vi[7] = c6i - c7i;
    }
}

// 100% register + warp-shuffle Cooley-Tukey length-(R*32) FFT for R in {2, 4, 8}.
template <int R, int LogR, int Sign>
__device__ __forceinline__ void warp_radix_r_32_fft(
    float vr[R], float vi[R], int j0) {
    constexpr int M = R * 32;
    local_fft_dif<R, Sign>(vr, vi);

#pragma unroll
    for (int q = 1; q < R; ++q) {
        int m1 = bitrev<LogR>(q);
        float ang = static_cast<float>(Sign) *
                    (static_cast<float>(kTwoPi) / static_cast<float>(M)) *
                    static_cast<float>(m1 * j0);
        float st, ct;
        sincosf(ang, &st, &ct);
        float tr = fmaf(vr[q], ct, -vi[q] * st);
        float ti = fmaf(vr[q], st, vi[q] * ct);
        vr[q] = tr;
        vi[q] = ti;
    }

#pragma unroll
    for (int half = 16; half >= 1; half >>= 1) {
        bool is_upper = ((j0 & half) == 0);
        int t = j0 & (half - 1);
        float st = 0.0f, ct = 1.0f;
        bool need_twiddle = (!is_upper && half > 1 && t != 0);
        if (need_twiddle) {
            float angle = static_cast<float>(Sign) *
                          (static_cast<float>(kPi) / static_cast<float>(half)) *
                          static_cast<float>(t);
            sincosf(angle, &st, &ct);
        }
#pragma unroll
        for (int q = 0; q < R; ++q) {
            float other_r = __shfl_xor_sync(0xFFFFFFFFu, vr[q], half, 32);
            float other_i = __shfl_xor_sync(0xFFFFFFFFu, vi[q], half, 32);
            float nr = is_upper ? (vr[q] + other_r) : (other_r - vr[q]);
            float ni = is_upper ? (vi[q] + other_i) : (other_i - vi[q]);
            if (need_twiddle) {
                float tr = fmaf(nr, ct, -ni * st);
                float ti = fmaf(nr, st, ni * ct);
                nr = tr;
                ni = ti;
            }
            vr[q] = nr;
            vi[q] = ni;
        }
    }
}

// =============================================================================
// Row-wise Fused Power-of-2 Kernels: N in {8, 16, 32, 64} (Zero SMEM!)
// =============================================================================

template <typename InT, typename OutT, int N, int LogM>
__global__ void half_bin_fwd_subwarp_kernel(
    const InT* __restrict__ x, OutT* __restrict__ x_hat, int64_t B) {
    constexpr int M = N / 2;
    constexpr int kRowsPerBlock = 128 / M;
    int tid = threadIdx.x;
    int local_row = tid / M;
    int j = tid & (M - 1);
    int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + local_row;
    bool valid = (row < B);

    float re = 0.0f, im = 0.0f;
    if (valid) {
        const InT* x_row = x + row * N;
        float x0 = load_as_float(x_row + j);
        float x1 = load_as_float(x_row + j + M);
        float ang = (static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(j);
        float s, c;
        sincosf(ang, &s, &c);
        re = fmaf(x0, c, -x1 * s);
        im = fmaf(x0, s, x1 * c);
    }

    warp_fft_dif<M, 1>(re, im, j);

    if (valid) {
        int m = bitrev<LogM>(j);
        float scale = sqrtf(2.0f / static_cast<float>(N));
        int k;
        float yr = scale * re;
        float yi = scale * im;
        if (m < (M >> 1)) {
            k = 2 * m;
        } else {
            k = 2 * (M - 1 - m) + 1;
            yi = -yi;
        }
        OutT* out_row = x_hat + row * N;
        store_pair_from_float2<OutT>(out_row, k, yr, yi);
    }
}

template <typename InT, typename OutT, int N, int LogM>
__global__ void half_bin_inv_subwarp_kernel(
    const InT* __restrict__ x_hat, OutT* __restrict__ y, int64_t B) {
    constexpr int M = N / 2;
    constexpr int kRowsPerBlock = 128 / M;
    int tid = threadIdx.x;
    int local_row = tid / M;
    int j = tid & (M - 1);
    int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + local_row;
    bool valid = (row < B);

    float re = 0.0f, im = 0.0f;
    if (valid) {
        const InT* in_row = x_hat + row * N;
        if (j < (M >> 1)) {
            int k = 2 * j;
            float2 pair = load_pair_as_float2<InT>(in_row, k);
            re = pair.x;
            im = pair.y;
        } else {
            int k = 2 * (M - 1 - j) + 1;
            float2 pair = load_pair_as_float2<InT>(in_row, k);
            re = pair.x;
            im = -pair.y;
        }
    }

    warp_fft_dif<M, -1>(re, im, j);

    if (valid) {
        int out_j = bitrev<LogM>(j);
        float scale = sqrtf(2.0f / static_cast<float>(N));
        float ang = -(static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(out_j);
        float s, c;
        sincosf(ang, &s, &c);
        float y0 = scale * fmaf(re, c, -im * s);
        float y1 = scale * fmaf(re, s, im * c);
        OutT* y_row = y + row * N;
        store_from_float(y_row + out_j, y0);
        store_from_float(y_row + out_j + M, y1);
    }
}

// =============================================================================
// Row-wise Fused Power-of-2 Kernels: N in {128, 256} (1 warp/row, Zero SMEM!)
// =============================================================================

template <typename InT, typename OutT, int N, int R, int LogR>
__global__ void half_bin_fwd_warp_reg_kernel(
    const InT* __restrict__ x, OutT* __restrict__ x_hat, int64_t B) {
    constexpr int M = N / 2;
    static_assert(M == R * 32, "M must equal R * 32");
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int j0 = tid & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    bool valid = (row < B);

    float vr[R], vi[R];
    if (valid) {
        const InT* x_row = x + row * N;
#pragma unroll
        for (int q = 0; q < R; ++q) {
            int idx = q * 32 + j0;
            float x0 = load_as_float(x_row + idx);
            float x1 = load_as_float(x_row + idx + M);
            float ang = (static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(idx);
            float s, c;
            sincosf(ang, &s, &c);
            vr[q] = fmaf(x0, c, -x1 * s);
            vi[q] = fmaf(x0, s, x1 * c);
        }
    } else {
#pragma unroll
        for (int q = 0; q < R; ++q) {
            vr[q] = 0.0f;
            vi[q] = 0.0f;
        }
    }

    warp_radix_r_32_fft<R, LogR, 1>(vr, vi, j0);

    if (valid) {
        int m0 = bitrev<5>(j0);
        float scale = sqrtf(2.0f / static_cast<float>(N));
        OutT* out_row = x_hat + row * N;
#pragma unroll
        for (int q = 0; q < R; ++q) {
            int m1 = bitrev<LogR>(q);
            int m = m0 * R + m1;
            int k;
            float yr = scale * vr[q];
            float yi = scale * vi[q];
            if (m < (M >> 1)) {
                k = 2 * m;
            } else {
                k = 2 * (M - 1 - m) + 1;
                yi = -yi;
            }
            store_pair_from_float2<OutT>(out_row, k, yr, yi);
        }
    }
}

template <typename InT, typename OutT, int N, int R, int LogR>
__global__ void half_bin_inv_warp_reg_kernel(
    const InT* __restrict__ x_hat, OutT* __restrict__ y, int64_t B) {
    constexpr int M = N / 2;
    static_assert(M == R * 32, "M must equal R * 32");
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int j0 = tid & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    bool valid = (row < B);

    float vr[R], vi[R];
    if (valid) {
        const InT* in_row = x_hat + row * N;
#pragma unroll
        for (int q = 0; q < R; ++q) {
            int idx = q * 32 + j0;
            if (idx < (M >> 1)) {
                int k = 2 * idx;
                float2 pair = load_pair_as_float2<InT>(in_row, k);
                vr[q] = pair.x;
                vi[q] = pair.y;
            } else {
                int k = 2 * (M - 1 - idx) + 1;
                float2 pair = load_pair_as_float2<InT>(in_row, k);
                vr[q] = pair.x;
                vi[q] = -pair.y;
            }
        }
    } else {
#pragma unroll
        for (int q = 0; q < R; ++q) {
            vr[q] = 0.0f;
            vi[q] = 0.0f;
        }
    }

    warp_radix_r_32_fft<R, LogR, -1>(vr, vi, j0);

    if (valid) {
        int m0 = bitrev<5>(j0);
        float scale = sqrtf(2.0f / static_cast<float>(N));
        OutT* y_row = y + row * N;
#pragma unroll
        for (int q = 0; q < R; ++q) {
            int m1 = bitrev<LogR>(q);
            int out_j = m0 * R + m1;
            float ang = -(static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(out_j);
            float s, c;
            sincosf(ang, &s, &c);
            float y0 = scale * fmaf(vr[q], c, -vi[q] * s);
            float y1 = scale * fmaf(vr[q], s, vi[q] * c);
            store_from_float(y_row + out_j, y0);
            store_from_float(y_row + out_j + M, y1);
        }
    }
}

// =============================================================================
// Row-wise Fused Power-of-2 Kernels: N in {512, 1024} (Coalesced SMEM 2-Step)
// =============================================================================

template <typename InT, typename OutT, int N, int R, int LogR>
__global__ void half_bin_fwd_smem_kernel(
    const InT* __restrict__ x, OutT* __restrict__ x_hat, int64_t B) {
    constexpr int M = N / 2;
    constexpr int kThreads = 128;
    constexpr int kIter = R / 4;
    static_assert(M == R * 32 && (R == 8 || R == 16), "N must be 512 or 1024");

    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= B) return;

    __shared__ float s_re[R * 33];
    __shared__ float s_im[R * 33];

    int tid = threadIdx.x;
    const InT* x_row = x + row * N;

    for (int idx = tid; idx < M; idx += kThreads) {
        float x0 = load_as_float(x_row + idx);
        float x1 = load_as_float(x_row + idx + M);
        float ang = (static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(idx);
        float s, c;
        sincosf(ang, &s, &c);
        int j1 = idx >> 5;
        int j0 = idx & 31;
        s_re[j1 * 33 + j0] = fmaf(x0, c, -x1 * s);
        s_im[j1 * 33 + j0] = fmaf(x0, s, x1 * c);
    }
    __syncthreads();

    int sw_id = tid / R;
    int j1 = tid & (R - 1);
    constexpr int kNumSw = kThreads / R;
    for (int j0 = sw_id; j0 < 32; j0 += kNumSw) {
        float re = s_re[j1 * 33 + j0];
        float im = s_im[j1 * 33 + j0];
        warp_fft_dif<R, 1>(re, im, j1);
        int m1 = bitrev<LogR>(j1);
        if (m1 != 0 && j0 != 0) {
            float ang = (static_cast<float>(kTwoPi) / static_cast<float>(M)) *
                        static_cast<float>(m1 * j0);
            float st, ct;
            sincosf(ang, &st, &ct);
            float tr = fmaf(re, ct, -im * st);
            float ti = fmaf(re, st, im * ct);
            re = tr;
            im = ti;
        }
        s_re[m1 * 33 + j0] = re;
        s_im[m1 * 33 + j0] = im;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int j0 = tid & 31;
    float res_re[kIter], res_im[kIter];
#pragma unroll
    for (int it = 0; it < kIter; ++it) {
        int m1 = warp_id + it * 4;
        float re = s_re[m1 * 33 + j0];
        float im = s_im[m1 * 33 + j0];
        warp_fft_dif<32, 1>(re, im, j0);
        res_re[it] = re;
        res_im[it] = im;
    }
    __syncthreads();

    int m0 = bitrev<5>(j0);
#pragma unroll
    for (int it = 0; it < kIter; ++it) {
        int m1 = warp_id + it * 4;
        int m = m0 * R + m1;
        int k;
        float yr = res_re[it];
        float yi = res_im[it];
        if (m < (M >> 1)) {
            k = 2 * m;
        } else {
            k = 2 * (M - 1 - m) + 1;
            yi = -yi;
        }
        int sidx = k ^ (k >> 5);
        s_re[sidx] = yr;
        s_im[sidx] = yi;
    }
    __syncthreads();

    float scale = sqrtf(2.0f / static_cast<float>(N));
    OutT* out_row = x_hat + row * N;
    for (int k = tid; k < M; k += kThreads) {
        int sidx = k ^ (k >> 5);
        store_pair_from_float2<OutT>(out_row, k, scale * s_re[sidx], scale * s_im[sidx]);
    }
}

template <typename InT, typename OutT, int N, int R, int LogR>
__global__ void half_bin_inv_smem_kernel(
    const InT* __restrict__ x_hat, OutT* __restrict__ y, int64_t B) {
    constexpr int M = N / 2;
    constexpr int kThreads = 128;
    constexpr int kIter = R / 4;
    static_assert(M == R * 32 && (R == 8 || R == 16), "N must be 512 or 1024");

    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= B) return;

    __shared__ float s_re[R * 33];
    __shared__ float s_im[R * 33];

    int tid = threadIdx.x;
    const InT* in_row = x_hat + row * N;

    for (int k = tid; k < M; k += kThreads) {
        float2 pair = load_pair_as_float2<InT>(in_row, k);
        int idx;
        if ((k & 1) == 0) {
            idx = k >> 1;
        } else {
            idx = M - 1 - (k >> 1);
            pair.y = -pair.y;
        }
        int j1 = idx >> 5;
        int j0 = idx & 31;
        s_re[j1 * 33 + j0] = pair.x;
        s_im[j1 * 33 + j0] = pair.y;
    }
    __syncthreads();

    int sw_id = tid / R;
    int j1 = tid & (R - 1);
    constexpr int kNumSw = kThreads / R;
    for (int j0 = sw_id; j0 < 32; j0 += kNumSw) {
        float re = s_re[j1 * 33 + j0];
        float im = s_im[j1 * 33 + j0];
        warp_fft_dif<R, -1>(re, im, j1);
        int m1 = bitrev<LogR>(j1);
        if (m1 != 0 && j0 != 0) {
            float ang = -(static_cast<float>(kTwoPi) / static_cast<float>(M)) *
                        static_cast<float>(m1 * j0);
            float st, ct;
            sincosf(ang, &st, &ct);
            float tr = fmaf(re, ct, -im * st);
            float ti = fmaf(re, st, im * ct);
            re = tr;
            im = ti;
        }
        s_re[m1 * 33 + j0] = re;
        s_im[m1 * 33 + j0] = im;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int j0 = tid & 31;
    float res_re[kIter], res_im[kIter];
#pragma unroll
    for (int it = 0; it < kIter; ++it) {
        int m1 = warp_id + it * 4;
        float re = s_re[m1 * 33 + j0];
        float im = s_im[m1 * 33 + j0];
        warp_fft_dif<32, -1>(re, im, j0);
        res_re[it] = re;
        res_im[it] = im;
    }
    __syncthreads();

    int m0 = bitrev<5>(j0);
#pragma unroll
    for (int it = 0; it < kIter; ++it) {
        int m1 = warp_id + it * 4;
        int out_j = m0 * R + m1;
        int sidx = out_j ^ (out_j >> 5);
        s_re[sidx] = res_re[it];
        s_im[sidx] = res_im[it];
    }
    __syncthreads();

    float scale = sqrtf(2.0f / static_cast<float>(N));
    OutT* y_row = y + row * N;
    for (int idx = tid; idx < M; idx += kThreads) {
        int sidx = idx ^ (idx >> 5);
        float br = s_re[sidx];
        float bi = s_im[sidx];
        float ang = -(static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(idx);
        float st, ct;
        sincosf(ang, &st, &ct);
        float y0 = scale * fmaf(br, ct, -bi * st);
        float y1 = scale * fmaf(br, st, bi * ct);
        store_from_float(y_row + idx, y0);
        store_from_float(y_row + idx + M, y1);
    }
}

// =============================================================================
// Direct Transpose-Fused Column Transform Kernels (Zero tmp.t().contiguous()!)
// Transforms every column of [no, ni] in FP32 SMEM with fused FP32/BF16 epilogue.
// =============================================================================

template <typename OutT, int No, int LogM, bool Forward>
__global__ void half_bin_col_subwarp_kernel(
    const float* __restrict__ in, OutT* __restrict__ out, int64_t ni) {
    constexpr int M = No / 2;
    constexpr int kTileC = 32;
    constexpr int kStride = 33;
    constexpr int kThreads = 128;

    __shared__ float tile[No * kStride];

    int tid = threadIdx.x;
    int64_t c_base = static_cast<int64_t>(blockIdx.x) * kTileC;

    int col_load = tid & 31;
    int64_t gc = c_base + col_load;
    for (int r = tid >> 5; r < No; r += (kThreads >> 5)) {
        tile[r * kStride + col_load] = (gc < ni) ? in[static_cast<int64_t>(r) * ni + gc] : 0.0f;
    }
    __syncthreads();

    int sw_id = tid / M;
    int j = tid & (M - 1);
    constexpr int kNumSw = kThreads / M;
    float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int c = sw_id; c < kTileC; c += kNumSw) {
        bool valid_c = (c_base + c < ni);
        float re = 0.0f, im = 0.0f;
        if (valid_c) {
            if constexpr (Forward) {
                float x0 = tile[j * kStride + c];
                float x1 = tile[(j + M) * kStride + c];
                float ang = (static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(j);
                float s, cs;
                sincosf(ang, &s, &cs);
                re = fmaf(x0, cs, -x1 * s);
                im = fmaf(x0, s, x1 * cs);
            } else {
                if (j < (M >> 1)) {
                    int k = 2 * j;
                    re = tile[(2 * k) * kStride + c];
                    im = tile[(2 * k + 1) * kStride + c];
                } else {
                    int k = 2 * (M - 1 - j) + 1;
                    re = tile[(2 * k) * kStride + c];
                    im = -tile[(2 * k + 1) * kStride + c];
                }
            }
        }

        warp_fft_dif<M, Forward ? 1 : -1>(re, im, j);

        if (valid_c) {
            if constexpr (Forward) {
                int m = bitrev<LogM>(j);
                int k;
                float yr = scale * re;
                float yi = scale * im;
                if (m < (M >> 1)) {
                    k = 2 * m;
                } else {
                    k = 2 * (M - 1 - m) + 1;
                    yi = -yi;
                }
                tile[(2 * k) * kStride + c] = yr;
                tile[(2 * k + 1) * kStride + c] = yi;
            } else {
                int out_j = bitrev<LogM>(j);
                float ang = -(static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(out_j);
                float s, cs;
                sincosf(ang, &s, &cs);
                tile[out_j * kStride + c] = scale * fmaf(re, cs, -im * s);
                tile[(out_j + M) * kStride + c] = scale * fmaf(re, s, im * cs);
            }
        }
    }
    __syncthreads();

    if (gc < ni) {
        for (int r = tid >> 5; r < No; r += (kThreads >> 5)) {
            store_from_float(out + static_cast<int64_t>(r) * ni + gc, tile[r * kStride + col_load]);
        }
    }
}

template <typename OutT, int No, int R, int LogR, int TileC, bool Forward>
__global__ void half_bin_col_warp_reg_kernel(
    const float* __restrict__ in, OutT* __restrict__ out, int64_t ni) {
    constexpr int M = No / 2;
    constexpr int kStride = TileC + 1;
    constexpr int kThreads = 128;
    static_assert(M == R * 32, "M must equal R * 32");
    static_assert(TileC == 16 || TileC == 32, "TileC must be 16 or 32");

    __shared__ float tile[No * kStride];

    int tid = threadIdx.x;
    int64_t c_base = static_cast<int64_t>(blockIdx.x) * TileC;

    int col_load = tid & (TileC - 1);
    int row_init = tid / TileC;
    constexpr int kRowStep = kThreads / TileC;
    int64_t gc = c_base + col_load;
    for (int r = row_init; r < No; r += kRowStep) {
        tile[r * kStride + col_load] = (gc < ni) ? in[static_cast<int64_t>(r) * ni + gc] : 0.0f;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int j0 = tid & 31;
    int m0 = bitrev<5>(j0);
    float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int c = warp_id; c < TileC; c += 4) {
        if (c_base + c >= ni) break;
        float vr[R], vi[R];
        if constexpr (Forward) {
#pragma unroll
            for (int q = 0; q < R; ++q) {
                int idx = q * 32 + j0;
                float x0 = tile[idx * kStride + c];
                float x1 = tile[(idx + M) * kStride + c];
                float ang = (static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(idx);
                float s, cs;
                sincosf(ang, &s, &cs);
                vr[q] = fmaf(x0, cs, -x1 * s);
                vi[q] = fmaf(x0, s, x1 * cs);
            }
        } else {
#pragma unroll
            for (int q = 0; q < R; ++q) {
                int idx = q * 32 + j0;
                if (idx < (M >> 1)) {
                    int k = 2 * idx;
                    vr[q] = tile[(2 * k) * kStride + c];
                    vi[q] = tile[(2 * k + 1) * kStride + c];
                } else {
                    int k = 2 * (M - 1 - idx) + 1;
                    vr[q] = tile[(2 * k) * kStride + c];
                    vi[q] = -tile[(2 * k + 1) * kStride + c];
                }
            }
        }

        warp_radix_r_32_fft<R, LogR, Forward ? 1 : -1>(vr, vi, j0);

        if constexpr (Forward) {
#pragma unroll
            for (int q = 0; q < R; ++q) {
                int m1 = bitrev<LogR>(q);
                int m = m0 * R + m1;
                int k;
                float yr = scale * vr[q];
                float yi = scale * vi[q];
                if (m < (M >> 1)) {
                    k = 2 * m;
                } else {
                    k = 2 * (M - 1 - m) + 1;
                    yi = -yi;
                }
                tile[(2 * k) * kStride + c] = yr;
                tile[(2 * k + 1) * kStride + c] = yi;
            }
        } else {
#pragma unroll
            for (int q = 0; q < R; ++q) {
                int m1 = bitrev<LogR>(q);
                int out_j = m0 * R + m1;
                float ang = -(static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(out_j);
                float s, cs;
                sincosf(ang, &s, &cs);
                tile[out_j * kStride + c] = scale * fmaf(vr[q], cs, -vi[q] * s);
                tile[(out_j + M) * kStride + c] = scale * fmaf(vr[q], s, vi[q] * cs);
            }
        }
    }
    __syncthreads();

    if (gc < ni) {
        for (int r = row_init; r < No; r += kRowStep) {
            store_from_float(out + static_cast<int64_t>(r) * ni + gc, tile[r * kStride + col_load]);
        }
    }
}

template <typename OutT, bool Forward>
__global__ void half_bin_col_n1024_kernel(
    const float* __restrict__ in, OutT* __restrict__ out, int64_t ni) {
    constexpr int No = 1024;
    constexpr int M = 512;
    constexpr int R = 16;
    constexpr int LogR = 4;
    constexpr int kTileC = 8;
    constexpr int kStride = 9;
    constexpr int kThreads = 128;

    __shared__ float tile[No * kStride];
    __shared__ float s_re[R * 33];
    __shared__ float s_im[R * 33];

    int tid = threadIdx.x;
    int64_t c_base = static_cast<int64_t>(blockIdx.x) * kTileC;

    int col_load = tid & 7;
    int row_init = tid >> 3;
    int64_t gc = c_base + col_load;
    for (int r = row_init; r < No; r += (kThreads >> 3)) {
        tile[r * kStride + col_load] = (gc < ni) ? in[static_cast<int64_t>(r) * ni + gc] : 0.0f;
    }
    __syncthreads();

    int sw_id = tid >> 4;
    int j1 = tid & 15;
    int warp_id = tid >> 5;
    int j0 = tid & 31;
    int m0 = bitrev<5>(j0);
    float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int c = 0; c < kTileC; ++c) {
        if (c_base + c >= ni) break;

        if constexpr (Forward) {
            for (int idx = tid; idx < M; idx += kThreads) {
                float x0 = tile[idx * kStride + c];
                float x1 = tile[(idx + M) * kStride + c];
                float ang = (static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(idx);
                float s, cs;
                sincosf(ang, &s, &cs);
                int r1 = idx >> 5;
                int r0 = idx & 31;
                s_re[r1 * 33 + r0] = fmaf(x0, cs, -x1 * s);
                s_im[r1 * 33 + r0] = fmaf(x0, s, x1 * cs);
            }
        } else {
            for (int k = tid; k < M; k += kThreads) {
                float re = tile[(2 * k) * kStride + c];
                float im = tile[(2 * k + 1) * kStride + c];
                int idx;
                if ((k & 1) == 0) {
                    idx = k >> 1;
                } else {
                    idx = M - 1 - (k >> 1);
                    im = -im;
                }
                int r1 = idx >> 5;
                int r0 = idx & 31;
                s_re[r1 * 33 + r0] = re;
                s_im[r1 * 33 + r0] = im;
            }
        }
        __syncthreads();

        for (int r0 = sw_id; r0 < 32; r0 += (kThreads >> 4)) {
            float re = s_re[j1 * 33 + r0];
            float im = s_im[j1 * 33 + r0];
            warp_fft_dif<R, Forward ? 1 : -1>(re, im, j1);
            int m1 = bitrev<LogR>(j1);
            if (m1 != 0 && r0 != 0) {
                float ang = static_cast<float>(Forward ? 1 : -1) *
                            (static_cast<float>(kTwoPi) / static_cast<float>(M)) *
                            static_cast<float>(m1 * r0);
                float st, ct;
                sincosf(ang, &st, &ct);
                float tr = fmaf(re, ct, -im * st);
                float ti = fmaf(re, st, im * ct);
                re = tr;
                im = ti;
            }
            s_re[m1 * 33 + r0] = re;
            s_im[m1 * 33 + r0] = im;
        }
        __syncthreads();

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int m1 = warp_id + it * 4;
            float re = s_re[m1 * 33 + j0];
            float im = s_im[m1 * 33 + j0];
            warp_fft_dif<32, Forward ? 1 : -1>(re, im, j0);
            int m = m0 * R + m1;
            if constexpr (Forward) {
                int k;
                float yr = scale * re;
                float yi = scale * im;
                if (m < (M >> 1)) {
                    k = 2 * m;
                } else {
                    k = 2 * (M - 1 - m) + 1;
                    yi = -yi;
                }
                tile[(2 * k) * kStride + c] = yr;
                tile[(2 * k + 1) * kStride + c] = yi;
            } else {
                float ang = -(static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(m);
                float st, ct;
                sincosf(ang, &st, &ct);
                tile[m * kStride + c] = scale * fmaf(re, ct, -im * st);
                tile[(m + M) * kStride + c] = scale * fmaf(re, st, im * ct);
            }
        }
        __syncthreads();
    }

    if (gc < ni) {
        for (int r = row_init; r < No; r += (kThreads >> 3)) {
            store_from_float(out + static_cast<int64_t>(r) * ni + gc, tile[r * kStride + col_load]);
        }
    }
}

// =============================================================================
// General-N Fallback Pre/Post Twiddle Kernels (non-pow2 N or N > 1024)
// Supports fused FP32 or BF16 output epilogue!
// =============================================================================

template <typename InT>
__global__ void half_bin_fallback_fwd_pack_kernel(
    const InT* __restrict__ x, float2* __restrict__ z, int64_t B, int64_t N) {
    int64_t M = N >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = B * M;
    if (idx >= total) return;
    int64_t b = idx / M;
    int64_t j = idx - b * M;
    const InT* x_row = x + b * N;
    float x0 = load_as_float(x_row + j);
    float x1 = load_as_float(x_row + j + M);
    float ang = static_cast<float>((kPi / static_cast<double>(N)) * static_cast<double>(j));
    float s, c;
    sincosf(ang, &s, &c);
    z[idx] = make_float2(fmaf(x0, c, -x1 * s), fmaf(x0, s, x1 * c));
}

template <typename OutT>
__global__ void half_bin_fallback_fwd_unpack_kernel(
    const float2* __restrict__ A, OutT* __restrict__ x_hat, int64_t B, int64_t N) {
    int64_t M = N >> 1;
    int64_t half_ceil = (M + 1) >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = B * M;
    if (idx >= total) return;
    int64_t b = idx / M;
    int64_t m = idx - b * M;
    float2 v = A[idx];
    int64_t k;
    if (m < half_ceil) {
        k = 2 * m;
    } else {
        k = 2 * (M - 1 - m) + 1;
        v.y = -v.y;
    }
    OutT* out_row = x_hat + b * N;
    store_pair_from_float2<OutT>(out_row, static_cast<int>(k), v.x, v.y);
}

template <typename InT>
__global__ void half_bin_fallback_inv_pack_kernel(
    const InT* __restrict__ x_hat, float2* __restrict__ A, int64_t B, int64_t N) {
    int64_t M = N >> 1;
    int64_t half_ceil = (M + 1) >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = B * M;
    if (idx >= total) return;
    int64_t b = idx / M;
    int64_t m = idx - b * M;
    const InT* in_row = x_hat + b * N;
    if (m < half_ceil) {
        int64_t k = 2 * m;
        A[idx] = load_pair_as_float2<InT>(in_row, static_cast<int>(k));
    } else {
        int64_t k = 2 * (M - 1 - m) + 1;
        float2 pair = load_pair_as_float2<InT>(in_row, static_cast<int>(k));
        A[idx] = make_float2(pair.x, -pair.y);
    }
}

template <typename OutT>
__global__ void half_bin_fallback_inv_unpack_kernel(
    const float2* __restrict__ u, OutT* __restrict__ y, int64_t B, int64_t N) {
    int64_t M = N >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = B * M;
    if (idx >= total) return;
    int64_t b = idx / M;
    int64_t j = idx - b * M;
    float2 v = u[idx];
    float ang = static_cast<float>(-(kPi / static_cast<double>(N)) * static_cast<double>(j));
    float s, c;
    sincosf(ang, &s, &c);
    float y0 = fmaf(v.x, c, -v.y * s);
    float y1 = fmaf(v.x, s, v.y * c);
    OutT* y_row = y + b * N;
    store_from_float(y_row + j, y0);
    store_from_float(y_row + j + M, y1);
}

static __global__ void half_bin_fallback_col_fwd_pack_kernel(
    const float* __restrict__ in, float2* __restrict__ z, int64_t no, int64_t ni) {
    int64_t M = no >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = M * ni;
    if (idx >= total) return;
    int64_t j = idx / ni;
    int64_t col = idx - j * ni;
    float x0 = in[j * ni + col];
    float x1 = in[(j + M) * ni + col];
    float ang = static_cast<float>((kPi / static_cast<double>(no)) * static_cast<double>(j));
    float s, c;
    sincosf(ang, &s, &c);
    z[idx] = make_float2(fmaf(x0, c, -x1 * s), fmaf(x0, s, x1 * c));
}

template <typename OutT>
__global__ void half_bin_fallback_col_fwd_unpack_kernel(
    const float2* __restrict__ A, OutT* __restrict__ out, int64_t no, int64_t ni) {
    int64_t M = no >> 1;
    int64_t half_ceil = (M + 1) >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = M * ni;
    if (idx >= total) return;
    int64_t m = idx / ni;
    int64_t col = idx - m * ni;
    float2 v = A[idx];
    int64_t k;
    if (m < half_ceil) {
        k = 2 * m;
    } else {
        k = 2 * (M - 1 - m) + 1;
        v.y = -v.y;
    }
    store_from_float(out + (2 * k) * ni + col, v.x);
    store_from_float(out + (2 * k + 1) * ni + col, v.y);
}

static __global__ void half_bin_fallback_col_inv_pack_kernel(
    const float* __restrict__ in, float2* __restrict__ A, int64_t no, int64_t ni) {
    int64_t M = no >> 1;
    int64_t half_ceil = (M + 1) >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = M * ni;
    if (idx >= total) return;
    int64_t m = idx / ni;
    int64_t col = idx - m * ni;
    if (m < half_ceil) {
        int64_t k = 2 * m;
        A[idx] = make_float2(in[(2 * k) * ni + col], in[(2 * k + 1) * ni + col]);
    } else {
        int64_t k = 2 * (M - 1 - m) + 1;
        A[idx] = make_float2(in[(2 * k) * ni + col], -in[(2 * k + 1) * ni + col]);
    }
}

template <typename OutT>
__global__ void half_bin_fallback_col_inv_unpack_kernel(
    const float2* __restrict__ u, OutT* __restrict__ out, int64_t no, int64_t ni) {
    int64_t M = no >> 1;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = M * ni;
    if (idx >= total) return;
    int64_t j = idx / ni;
    int64_t col = idx - j * ni;
    float2 v = u[idx];
    float ang = static_cast<float>(-(kPi / static_cast<double>(no)) * static_cast<double>(j));
    float s, c;
    sincosf(ang, &s, &c);
    store_from_float(out + j * ni + col, fmaf(v.x, c, -v.y * s));
    store_from_float(out + (j + M) * ni + col, fmaf(v.x, s, v.y * c));
}

struct ScopedStreamBind {
    std::optional<at::cuda::CUDAStreamGuard> guard;
    ScopedStreamBind(c10::DeviceIndex dev_idx, cudaStream_t stream) {
        auto cur = at::cuda::getCurrentCUDAStream(dev_idx);
        if (stream != cur.stream()) {
            auto target = (stream == nullptr)
                ? at::cuda::getDefaultCUDAStream(dev_idx)
                : at::cuda::getStreamFromExternal(stream, dev_idx);
            guard.emplace(target);
        }
    }
};

inline unsigned int checked_grid_1d(int64_t blocks) {
    TORCH_CHECK(blocks >= 0 && blocks <= 2147483647LL,
                "half_bin_transform grid dimension out of range: ", blocks);
    return static_cast<unsigned int>(blocks);
}

template <typename InT, typename OutT>
inline void launch_spatial_to_spectral_typed(
    const at::Tensor& x, at::Tensor& x_hat, cudaStream_t stream) {
    int64_t B = x.size(0);
    int64_t N = x.size(1);
    if (B == 0) return;

    const InT* x_ptr = x.data_ptr<InT>();
    OutT* out_ptr = x_hat.data_ptr<OutT>();

    switch (N) {
        case 8: {
            unsigned int blocks = checked_grid_1d((B + 31) / 32);
            half_bin_fwd_subwarp_kernel<InT, OutT, 8, 2><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 16: {
            unsigned int blocks = checked_grid_1d((B + 15) / 16);
            half_bin_fwd_subwarp_kernel<InT, OutT, 16, 3><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 32: {
            unsigned int blocks = checked_grid_1d((B + 7) / 8);
            half_bin_fwd_subwarp_kernel<InT, OutT, 32, 4><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 64: {
            unsigned int blocks = checked_grid_1d((B + 3) / 4);
            half_bin_fwd_subwarp_kernel<InT, OutT, 64, 5><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 128: {
            unsigned int blocks = checked_grid_1d((B + 3) / 4);
            half_bin_fwd_warp_reg_kernel<InT, OutT, 128, 2, 1><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 256: {
            unsigned int blocks = checked_grid_1d((B + 3) / 4);
            half_bin_fwd_warp_reg_kernel<InT, OutT, 256, 4, 2><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 512: {
            unsigned int blocks = checked_grid_1d(B);
            half_bin_fwd_smem_kernel<InT, OutT, 512, 8, 3><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 1024: {
            unsigned int blocks = checked_grid_1d(B);
            half_bin_fwd_smem_kernel<InT, OutT, 1024, 16, 4><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        default: {
            int64_t M = N >> 1;
            ScopedStreamBind bind(x.device().index(), stream);
            auto z = at::empty({B, M}, x_hat.options().dtype(at::kComplexFloat));
            constexpr int kThreads = 256;
            unsigned int blocks = checked_grid_1d((B * M + kThreads - 1) / kThreads);
            half_bin_fallback_fwd_pack_kernel<InT><<<blocks, kThreads, 0, stream>>>(
                x_ptr, reinterpret_cast<float2*>(z.data_ptr<c10::complex<float>>()), B, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            auto A = at::fft_ifft(
                z, c10::nullopt, /*dim=*/-1, c10::optional<c10::string_view>("ortho")).contiguous();
            half_bin_fallback_fwd_unpack_kernel<OutT><<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const float2*>(A.data_ptr<c10::complex<float>>()), out_ptr, B, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
}

template <typename InT, typename OutT>
inline void launch_spectral_to_spatial_typed(
    const at::Tensor& x_hat, at::Tensor& y, cudaStream_t stream) {
    int64_t B = x_hat.size(0);
    int64_t N = x_hat.size(1);
    if (B == 0) return;

    const InT* in_ptr = x_hat.data_ptr<InT>();
    OutT* y_ptr = y.data_ptr<OutT>();

    switch (N) {
        case 8: {
            unsigned int blocks = checked_grid_1d((B + 31) / 32);
            half_bin_inv_subwarp_kernel<InT, OutT, 8, 2><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 16: {
            unsigned int blocks = checked_grid_1d((B + 15) / 16);
            half_bin_inv_subwarp_kernel<InT, OutT, 16, 3><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 32: {
            unsigned int blocks = checked_grid_1d((B + 7) / 8);
            half_bin_inv_subwarp_kernel<InT, OutT, 32, 4><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 64: {
            unsigned int blocks = checked_grid_1d((B + 3) / 4);
            half_bin_inv_subwarp_kernel<InT, OutT, 64, 5><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 128: {
            unsigned int blocks = checked_grid_1d((B + 3) / 4);
            half_bin_inv_warp_reg_kernel<InT, OutT, 128, 2, 1><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 256: {
            unsigned int blocks = checked_grid_1d((B + 3) / 4);
            half_bin_inv_warp_reg_kernel<InT, OutT, 256, 4, 2><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 512: {
            unsigned int blocks = checked_grid_1d(B);
            half_bin_inv_smem_kernel<InT, OutT, 512, 8, 3><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 1024: {
            unsigned int blocks = checked_grid_1d(B);
            half_bin_inv_smem_kernel<InT, OutT, 1024, 16, 4><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        default: {
            int64_t M = N >> 1;
            ScopedStreamBind bind(x_hat.device().index(), stream);
            auto A = at::empty({B, M}, x_hat.options().dtype(at::kComplexFloat));
            constexpr int kThreads = 256;
            unsigned int blocks = checked_grid_1d((B * M + kThreads - 1) / kThreads);
            half_bin_fallback_inv_pack_kernel<InT><<<blocks, kThreads, 0, stream>>>(
                in_ptr, reinterpret_cast<float2*>(A.data_ptr<c10::complex<float>>()), B, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            auto u = at::fft_fft(
                A, c10::nullopt, /*dim=*/-1, c10::optional<c10::string_view>("ortho")).contiguous();
            half_bin_fallback_inv_unpack_kernel<OutT><<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<const float2*>(u.data_ptr<c10::complex<float>>()), y_ptr, B, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
    }
}

template <bool Forward, typename OutT>
inline void launch_col_half_bin_typed(
    const at::Tensor& in, at::Tensor& out, cudaStream_t stream) {
    int64_t no = in.size(0);
    int64_t ni = in.size(1);
    if (no == 0 || ni == 0) return;

    const float* in_ptr = in.data_ptr<float>();
    OutT* out_ptr = out.data_ptr<OutT>();

    switch (no) {
        case 8: {
            unsigned int blocks = checked_grid_1d((ni + 31) / 32);
            half_bin_col_subwarp_kernel<OutT, 8, 2, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 16: {
            unsigned int blocks = checked_grid_1d((ni + 31) / 32);
            half_bin_col_subwarp_kernel<OutT, 16, 3, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 32: {
            unsigned int blocks = checked_grid_1d((ni + 31) / 32);
            half_bin_col_subwarp_kernel<OutT, 32, 4, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 64: {
            unsigned int blocks = checked_grid_1d((ni + 31) / 32);
            half_bin_col_subwarp_kernel<OutT, 64, 5, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 128: {
            unsigned int blocks = checked_grid_1d((ni + 31) / 32);
            half_bin_col_warp_reg_kernel<OutT, 128, 2, 1, 32, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 256: {
            unsigned int blocks = checked_grid_1d((ni + 31) / 32);
            half_bin_col_warp_reg_kernel<OutT, 256, 4, 2, 32, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 512: {
            unsigned int blocks = checked_grid_1d((ni + 15) / 16);
            half_bin_col_warp_reg_kernel<OutT, 512, 8, 3, 16, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 1024: {
            unsigned int blocks = checked_grid_1d((ni + 7) / 8);
            half_bin_col_n1024_kernel<OutT, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        default: {
            int64_t M = no >> 1;
            ScopedStreamBind bind(in.device().index(), stream);
            auto buf = at::empty({M, ni}, in.options().dtype(at::kComplexFloat));
            constexpr int kThreads = 256;
            unsigned int blocks = checked_grid_1d((M * ni + kThreads - 1) / kThreads);
            if constexpr (Forward) {
                half_bin_fallback_col_fwd_pack_kernel<<<blocks, kThreads, 0, stream>>>(
                    in_ptr, reinterpret_cast<float2*>(buf.data_ptr<c10::complex<float>>()), no, ni);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                auto A = at::fft_ifft(
                    buf, c10::nullopt, /*dim=*/0, c10::optional<c10::string_view>("ortho")).contiguous();
                half_bin_fallback_col_fwd_unpack_kernel<OutT><<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<const float2*>(A.data_ptr<c10::complex<float>>()), out_ptr, no, ni);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                half_bin_fallback_col_inv_pack_kernel<<<blocks, kThreads, 0, stream>>>(
                    in_ptr, reinterpret_cast<float2*>(buf.data_ptr<c10::complex<float>>()), no, ni);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                auto u = at::fft_fft(
                    buf, c10::nullopt, /*dim=*/0, c10::optional<c10::string_view>("ortho")).contiguous();
                half_bin_fallback_col_inv_unpack_kernel<OutT><<<blocks, kThreads, 0, stream>>>(
                    reinterpret_cast<const float2*>(u.data_ptr<c10::complex<float>>()), out_ptr, no, ni);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            return;
        }
    }
}

template <typename InT>
inline void dispatch_spatial_to_spectral_out(
    const at::Tensor& x, at::Tensor& x_hat, cudaStream_t stream) {
    if (x_hat.scalar_type() == at::kFloat) {
        launch_spatial_to_spectral_typed<InT, float>(x, x_hat, stream);
    } else if (x_hat.scalar_type() == at::kBFloat16) {
        launch_spatial_to_spectral_typed<InT, at::BFloat16>(x, x_hat, stream);
    } else {
        TORCH_CHECK(false, "spatial_to_spectral supports float32 or bfloat16 x_hat");
    }
}

template <typename InT>
inline void dispatch_spectral_to_spatial_out(
    const at::Tensor& x_hat, at::Tensor& y, cudaStream_t stream) {
    if (y.scalar_type() == at::kFloat) {
        launch_spectral_to_spatial_typed<InT, float>(x_hat, y, stream);
    } else if (y.scalar_type() == at::kBFloat16) {
        launch_spectral_to_spatial_typed<InT, at::BFloat16>(x_hat, y, stream);
    } else if (y.scalar_type() == at::kHalf) {
        launch_spectral_to_spatial_typed<InT, at::Half>(x_hat, y, stream);
    } else {
        TORCH_CHECK(false, "spectral_to_spatial supports float32, bfloat16, or float16 y");
    }
}

}  // namespace detail

// =============================================================================
// Public Half-Bin Transform Entry Points (FP32 + Fused BF16 Epilogue)
// =============================================================================

inline void spatial_to_spectral(
    const at::Tensor& x, at::Tensor& x_hat, cudaStream_t stream) {
    TORCH_CHECK(x.is_cuda() && x_hat.is_cuda(),
                "spatial_to_spectral requires CUDA tensors");
    TORCH_CHECK(x.device() == x_hat.device(),
                "spatial_to_spectral inputs must reside on the same CUDA device");
    TORCH_CHECK(x.is_contiguous() && x_hat.is_contiguous(),
                "spatial_to_spectral requires contiguous [B, N] tensors");
    TORCH_CHECK(x.dim() == 2 && x_hat.dim() == 2 && x.sizes() == x_hat.sizes(),
                "spatial_to_spectral requires matching 2D shapes [B, N]");
    int64_t N = x.size(1);
    TORCH_CHECK(N >= 4 && (N % 2) == 0,
                "spatial_to_spectral requires even N >= 4, got ", N);

    c10::cuda::CUDAGuard device_guard(x.device());
    if (x.scalar_type() == at::kFloat) {
        detail::dispatch_spatial_to_spectral_out<float>(x, x_hat, stream);
    } else if (x.scalar_type() == at::kBFloat16) {
        detail::dispatch_spatial_to_spectral_out<at::BFloat16>(x, x_hat, stream);
    } else if (x.scalar_type() == at::kHalf) {
        detail::dispatch_spatial_to_spectral_out<at::Half>(x, x_hat, stream);
    } else {
        TORCH_CHECK(false, "spatial_to_spectral supports float32, bfloat16, or float16 x");
    }
}

inline void spectral_to_spatial(
    const at::Tensor& x_hat, at::Tensor& y, cudaStream_t stream) {
    TORCH_CHECK(x_hat.is_cuda() && y.is_cuda(),
                "spectral_to_spatial requires CUDA tensors");
    TORCH_CHECK(x_hat.device() == y.device(),
                "spectral_to_spatial inputs must reside on the same CUDA device");
    TORCH_CHECK(x_hat.is_contiguous() && y.is_contiguous(),
                "spectral_to_spatial requires contiguous [B, N] tensors");
    TORCH_CHECK(x_hat.dim() == 2 && y.dim() == 2 && x_hat.sizes() == y.sizes(),
                "spectral_to_spatial requires matching 2D shapes [B, N]");
    int64_t N = x_hat.size(1);
    TORCH_CHECK(N >= 4 && (N % 2) == 0,
                "spectral_to_spatial requires even N >= 4, got ", N);

    c10::cuda::CUDAGuard device_guard(x_hat.device());
    if (x_hat.scalar_type() == at::kFloat) {
        detail::dispatch_spectral_to_spatial_out<float>(x_hat, y, stream);
    } else if (x_hat.scalar_type() == at::kBFloat16) {
        detail::dispatch_spectral_to_spatial_out<at::BFloat16>(x_hat, y, stream);
    } else {
        TORCH_CHECK(false, "spectral_to_spatial supports float32 or bfloat16 x_hat");
    }
}

// Explicit convenience aliases matching half_bin_fwd / half_bin_inv naming.
inline void half_bin_fwd(
    const at::Tensor& x, at::Tensor& x_hat, cudaStream_t stream) {
    spatial_to_spectral(x, x_hat, stream);
}

inline void half_bin_inv(
    const at::Tensor& x_hat, at::Tensor& y, cudaStream_t stream) {
    spectral_to_spatial(x_hat, y, stream);
}

// Computes W = U_{no}^T @ W_hat @ U_{ni} (supports square or rectangular [no, ni],
// with fused FP32 or BF16 output epilogue on the final column write!):
//   1) tmp = W_hat @ U_{ni}    (FP32 spectral_to_spatial along rows, dim 1 = ni)
//   2) W   = U_{no}^T @ tmp    (transpose-fused spectral_to_spatial along cols -> FP32 or BF16)
inline void spectral_weight_to_spatial(
    const at::Tensor& w_hat, at::Tensor& w, cudaStream_t stream) {
    TORCH_CHECK(w_hat.is_cuda() && w.is_cuda(),
                "spectral_weight_to_spatial requires CUDA tensors");
    TORCH_CHECK(w_hat.device() == w.device(),
                "spectral_weight_to_spatial inputs must reside on the same CUDA device");
    TORCH_CHECK(w_hat.is_contiguous() && w.is_contiguous(),
                "spectral_weight_to_spatial requires contiguous [no, ni] tensors");
    TORCH_CHECK(w_hat.dim() == 2 && w.dim() == 2 && w_hat.sizes() == w.sizes(),
                "spectral_weight_to_spatial requires matching 2D shapes [no, ni]");
    TORCH_CHECK(w_hat.scalar_type() == at::kFloat,
                "spectral_weight_to_spatial requires float32 w_hat");
    TORCH_CHECK(w.scalar_type() == at::kFloat || w.scalar_type() == at::kBFloat16,
                "spectral_weight_to_spatial supports float32 or bfloat16 w");
    int64_t no = w_hat.size(0);
    int64_t ni = w_hat.size(1);
    TORCH_CHECK(no >= 4 && (no % 2) == 0 && ni >= 4 && (ni % 2) == 0,
                "spectral_weight_to_spatial requires even no, ni >= 4, got [", no, ", ", ni, "]");

    c10::cuda::CUDAGuard device_guard(w_hat.device());
    detail::ScopedStreamBind bind(w_hat.device().index(), stream);
    auto tmp = at::empty({no, ni}, w_hat.options());
    detail::launch_spectral_to_spatial_typed<float, float>(w_hat, tmp, stream);
    if (w.scalar_type() == at::kFloat) {
        detail::launch_col_half_bin_typed<false, float>(tmp, w, stream);
    } else {
        detail::launch_col_half_bin_typed<false, at::BFloat16>(tmp, w, stream);
    }
}

// Computes dW_hat = U_{no} @ dW @ U_{ni}^T (supports square or rectangular [no, ni],
// with fused FP32 or BF16 output epilogue on the final column write!):
//   1) tmp    = dW @ U_{ni}^T  (FP32 spatial_to_spectral along rows, dim 1 = ni)
//   2) dW_hat = U_{no} @ tmp   (transpose-fused spatial_to_spectral along cols -> FP32 or BF16)
inline void spatial_weight_to_spectral(
    const at::Tensor& dw, at::Tensor& dw_hat, cudaStream_t stream) {
    TORCH_CHECK(dw.is_cuda() && dw_hat.is_cuda(),
                "spatial_weight_to_spectral requires CUDA tensors");
    TORCH_CHECK(dw.device() == dw_hat.device(),
                "spatial_weight_to_spectral inputs must reside on the same CUDA device");
    TORCH_CHECK(dw.is_contiguous() && dw_hat.is_contiguous(),
                "spatial_weight_to_spectral requires contiguous [no, ni] tensors");
    TORCH_CHECK(dw.dim() == 2 && dw_hat.dim() == 2 && dw.sizes() == dw_hat.sizes(),
                "spatial_weight_to_spectral requires matching 2D shapes [no, ni]");
    TORCH_CHECK(dw.scalar_type() == at::kFloat,
                "spatial_weight_to_spectral requires float32 dw");
    TORCH_CHECK(dw_hat.scalar_type() == at::kFloat || dw_hat.scalar_type() == at::kBFloat16,
                "spatial_weight_to_spectral supports float32 or bfloat16 dw_hat");
    int64_t no = dw.size(0);
    int64_t ni = dw.size(1);
    TORCH_CHECK(no >= 4 && (no % 2) == 0 && ni >= 4 && (ni % 2) == 0,
                "spatial_weight_to_spectral requires even no, ni >= 4, got [", no, ", ", ni, "]");

    c10::cuda::CUDAGuard device_guard(dw.device());
    detail::ScopedStreamBind bind(dw.device().index(), stream);
    auto tmp = at::empty({no, ni}, dw.options());
    detail::launch_spatial_to_spectral_typed<float, float>(dw, tmp, stream);
    if (dw_hat.scalar_type() == at::kFloat) {
        detail::launch_col_half_bin_typed<true, float>(tmp, dw_hat, stream);
    } else {
        detail::launch_col_half_bin_typed<true, at::BFloat16>(tmp, dw_hat, stream);
    }
}

}  // namespace split_fourier
}  // namespace torchcst
