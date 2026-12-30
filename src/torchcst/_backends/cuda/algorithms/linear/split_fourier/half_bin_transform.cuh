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
// Exact Orthonormal Half-Bin Fourier Transform U_n and U_n^T (v4 High-Occupancy)
// =============================================================================
// Round-4 PTXAS-driven optimizations:
//   1. Exact constant-angle butterflies for half = 2, 4 in warp_fft_dif (zero
//      sincosf for N = 8, 16; 2 fewer sincosf for every N = 32..1024!).
//   2. Single-sincosf + constant complex_step pre/inter/post twiddles for N=128,256
//      (cuts sincosf calls by 3.75x and slashes registers from 124 -> ~50!).
//   3. High-CTA, tiny-SMEM column kernels:
//      - N = 128: TileC=4, 2.5 KiB SMEM, 32 CTAs @ ni=128 (8x more CTAs!)
//      - N = 256: TileC=4, 5.0 KiB SMEM, 64 CTAs @ ni=256 (8x more CTAs, ~50 regs!)
//      - N = 512: 2-step SMEM FFT with TileC=4, 12.3 KiB SMEM, 128 CTAs @ ni=512
//                 (slashes registers from 174 -> ~40 regs, SMEM from 35 -> 12 KiB!)
//      - N = 1024: 2-step SMEM FFT with TileC=4, 24.7 KiB SMEM, 256 CTAs @ ni=1024!
//      - Vectorized 128-bit float4 loads & float4 / 4x-BF16 stores whenever ni % 4 == 0!
//   4. Fused FP32 / BF16 output epilogues preserved across all 1D & 2D paths.
// =============================================================================

namespace detail {

constexpr float kInvSqrt2F = 0.70710678118654752440f;
constexpr float kCosPi8F   = 0.92387953251128675613f;
constexpr float kSinPi8F   = 0.38268343236508977173f;
constexpr float kCosPi128F = 0.99969881869620425012f;
constexpr float kSinPi128F = 0.02454122852291228803f;
constexpr float kCosPi256F = 0.99992470183914450208f;
constexpr float kSinPi256F = 0.01227153828571992608f;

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
__device__ __forceinline__ float2 load_pair_as_float2(const T* row_ptr, int64_t k) {
    return make_float2(
        load_as_float(row_ptr + 2 * k),
        load_as_float(row_ptr + 2 * k + 1));
}

template <>
__device__ __forceinline__ float2 load_pair_as_float2<float>(const float* row_ptr, int64_t k) {
    return reinterpret_cast<const float2*>(row_ptr)[k];
}

template <>
__device__ __forceinline__ float2 load_pair_as_float2<at::BFloat16>(
    const at::BFloat16* row_ptr, int64_t k) {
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
    T* row_ptr, int64_t k, float v0, float v1) {
    store_from_float(row_ptr + 2 * k, v0);
    store_from_float(row_ptr + 2 * k + 1, v1);
}

template <>
__device__ __forceinline__ void store_pair_from_float2<float>(
    float* row_ptr, int64_t k, float v0, float v1) {
    reinterpret_cast<float2*>(row_ptr)[k] = make_float2(v0, v1);
}

template <>
__device__ __forceinline__ void store_pair_from_float2<at::BFloat16>(
    at::BFloat16* row_ptr, int64_t k, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    reinterpret_cast<__nv_bfloat162*>(row_ptr)[k] = __floats2bfloat162_rn(v0, v1);
#else
    row_ptr[2 * k] = static_cast<at::BFloat16>(v0);
    row_ptr[2 * k + 1] = static_cast<at::BFloat16>(v1);
#endif
}

// Vectorized 4-element contiguous store for TileC = 4 column kernels (16B aligned FP32 / 8B BF16).
template <typename OutT>
__device__ __forceinline__ void store_quad_aligned(
    OutT* ptr, float a0, float a1, float a2, float a3);

template <>
__device__ __forceinline__ void store_quad_aligned<float>(
    float* ptr, float a0, float a1, float a2, float a3) {
    *reinterpret_cast<float4*>(ptr) = make_float4(a0, a1, a2, a3);
}

template <>
__device__ __forceinline__ void store_quad_aligned<at::BFloat16>(
    at::BFloat16* ptr, float a0, float a1, float a2, float a3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 lo = __floats2bfloat162_rn(a0, a1);
    __nv_bfloat162 hi = __floats2bfloat162_rn(a2, a3);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&lo);
    packed.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(ptr) = packed;
#else
    ptr[0] = static_cast<at::BFloat16>(a0);
    ptr[1] = static_cast<at::BFloat16>(a1);
    ptr[2] = static_cast<at::BFloat16>(a2);
    ptr[3] = static_cast<at::BFloat16>(a3);
#endif
}

// -----------------------------------------------------------------------------
// Warp-level DIF butterfly of length Len in {4, 8, 16, 32}
// Uses exact compile-time twiddle identities for half = 2, 4 (zero sincosf!).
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
            if (half == 2) {
                if (t == 1) {
                    float tr = static_cast<float>(-Sign) * ni;
                    float ti = static_cast<float>(Sign) * nr;
                    nr = tr;
                    ni = ti;
                }
            } else if (half == 4) {
                if (t == 1) {
                    float tr = kInvSqrt2F * (nr - static_cast<float>(Sign) * ni);
                    float ti = kInvSqrt2F * (ni + static_cast<float>(Sign) * nr);
                    nr = tr;
                    ni = ti;
                } else if (t == 2) {
                    float tr = static_cast<float>(-Sign) * ni;
                    float ti = static_cast<float>(Sign) * nr;
                    nr = tr;
                    ni = ti;
                } else if (t == 3) {
                    float tr = kInvSqrt2F * (-nr - static_cast<float>(Sign) * ni);
                    float ti = kInvSqrt2F * (static_cast<float>(Sign) * nr - ni);
                    nr = tr;
                    ni = ti;
                }
            } else if (t != 0) {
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

// In-register DIF length-R FFT (R in {2, 4}) with zero trig calls.
template <int R, int Sign>
__device__ __forceinline__ void local_fft_dif(float vr[R], float vi[R]) {
    static_assert(R == 2 || R == 4, "local_fft_dif supports R in {2, 4}");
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
    }
}

// Low-register 100% warp-shuffle Cooley-Tukey length-(R*32) FFT for R in {2, 4}.
// Uses ONLY 1 sincosf for all inter-stage twiddles (w2 = w1^2, w3 = w2 * w1)
// and exact constant butterflies for half = 2, 4!
template <int R, int LogR, int Sign>
__device__ __forceinline__ void warp_radix_r_32_fft(
    float vr[R], float vi[R], int j0) {
    static_assert(R == 2 || R == 4, "warp_radix_r_32_fft supports R in {2, 4}");
    constexpr int M = R * 32;
    local_fft_dif<R, Sign>(vr, vi);

    // Inter-stage twiddle W_M^{Sign * m1 * j0}, where m1 = bitrev<LogR>(q).
    // Compute w1 ONCE via 1 sincosf, then derive w2, w3 with pure FMAs!
    if (j0 != 0) {
        float ang1 = static_cast<float>(Sign) *
                     (static_cast<float>(kTwoPi) / static_cast<float>(M)) *
                     static_cast<float>(j0);
        float w1s, w1c;
        sincosf(ang1, &w1s, &w1c);
        if constexpr (R == 2) {
            // q = 1 -> m1 = 1 -> w1
            float tr = fmaf(vr[1], w1c, -vi[1] * w1s);
            float ti = fmaf(vr[1], w1s, vi[1] * w1c);
            vr[1] = tr;
            vi[1] = ti;
        } else if constexpr (R == 4) {
            // bitrev<2>(1) = 2 -> w2; bitrev<2>(2) = 1 -> w1; bitrev<2>(3) = 3 -> w3
            float w2c = fmaf(w1c, w1c, -w1s * w1s);
            float w2s = 2.0f * w1c * w1s;
            float w3c = fmaf(w2c, w1c, -w2s * w1s);
            float w3s = fmaf(w2c, w1s, w2s * w1c);

            float t1r = fmaf(vr[1], w2c, -vi[1] * w2s);
            float t1i = fmaf(vr[1], w2s, vi[1] * w2c);
            vr[1] = t1r; vi[1] = t1i;

            float t2r = fmaf(vr[2], w1c, -vi[2] * w1s);
            float t2i = fmaf(vr[2], w1s, vi[2] * w1c);
            vr[2] = t2r; vi[2] = t2i;

            float t3r = fmaf(vr[3], w3c, -vi[3] * w3s);
            float t3i = fmaf(vr[3], w3s, vi[3] * w3c);
            vr[3] = t3r; vi[3] = t3i;
        }
    }

    // Length-32 warp-shuffle DIF FFT across j0 = 0..31 for all R tracks.
    // half = 16, 8 use 1 shared sincosf; half = 4, 2 use exact constants (0 sincosf!).
#pragma unroll
    for (int half = 16; half >= 1; half >>= 1) {
        bool is_upper = ((j0 & half) == 0);
        int t = j0 & (half - 1);
        float st = 0.0f, ct = 1.0f;
        bool need_twiddle = (!is_upper && half > 1 && t != 0);
        if (need_twiddle) {
            if (half == 2) {
                ct = 0.0f;
                st = static_cast<float>(Sign);
            } else if (half == 4) {
                if (t == 1) {
                    ct = kInvSqrt2F;
                    st = static_cast<float>(Sign) * kInvSqrt2F;
                } else if (t == 2) {
                    ct = 0.0f;
                    st = static_cast<float>(Sign);
                } else {
                    ct = -kInvSqrt2F;
                    st = static_cast<float>(Sign) * kInvSqrt2F;
                }
            } else {
                float angle = static_cast<float>(Sign) *
                              (static_cast<float>(kPi) / static_cast<float>(half)) *
                              static_cast<float>(t);
                sincosf(angle, &st, &ct);
            }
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
    const InT* x_hat, OutT* y, int64_t B) {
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
// Templated on WarpsPerBlock (2 for small B <= 256 to avoid 2-wave tail stalls
// on 46-SM RTX 3070 / 58-SM Ada L4 & double SM utilization on Blackwell; 4 for B > 256).
// Uses 1 sincosf + constant complex_step for pre/post twiddles -> <= 56 regs, 0 spills!
// =============================================================================

template <typename InT, typename OutT, int N, int R, int LogR, int WarpsPerBlock = 4>
__global__ void half_bin_fwd_warp_reg_kernel(
    const InT* __restrict__ x, OutT* __restrict__ x_hat, int64_t B) {
    constexpr int M = N / 2;
    static_assert(M == R * 32 && (R == 2 || R == 4), "N must be 128 or 256");
    static_assert(WarpsPerBlock == 2 || WarpsPerBlock == 4, "WarpsPerBlock must be 2 or 4");
    constexpr float kPreStepC = (R == 2) ? kInvSqrt2F : kCosPi8F;
    constexpr float kPreStepS = (R == 2) ? kInvSqrt2F : kSinPi8F;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int j0 = tid & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WarpsPerBlock + warp_id;
    bool valid = (row < B);

    float vr[R], vi[R];
    if (valid) {
        const InT* x_row = x + row * N;
        float s, c;
        sincosf((static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(j0), &s, &c);
#pragma unroll
        for (int q = 0; q < R; ++q) {
            int idx = q * 32 + j0;
            float x0 = load_as_float(x_row + idx);
            float x1 = load_as_float(x_row + idx + M);
            vr[q] = fmaf(x0, c, -x1 * s);
            vi[q] = fmaf(x0, s, x1 * c);
            if (q + 1 < R) {
                float nc = fmaf(c, kPreStepC, -s * kPreStepS);
                float ns = fmaf(c, kPreStepS, s * kPreStepC);
                c = nc;
                s = ns;
            }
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

template <typename InT, typename OutT, int N, int R, int LogR, int WarpsPerBlock = 4>
__global__ void half_bin_inv_warp_reg_kernel(
    const InT* x_hat, OutT* y, int64_t B) {
    constexpr int M = N / 2;
    static_assert(M == R * 32 && (R == 2 || R == 4), "N must be 128 or 256");
    static_assert(WarpsPerBlock == 2 || WarpsPerBlock == 4, "WarpsPerBlock must be 2 or 4");
    constexpr float kPostStepC = (R == 2) ? kCosPi128F : kCosPi256F;
    constexpr float kPostStepS = (R == 2) ? -kSinPi128F : -kSinPi256F;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int j0 = tid & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WarpsPerBlock + warp_id;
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
        int base_j = m0 * R;
        float scale = sqrtf(2.0f / static_cast<float>(N));
        float s0, c0;
        sincosf(-(static_cast<float>(kPi) / static_cast<float>(N)) * static_cast<float>(base_j),
                &s0, &c0);
        OutT* y_row = y + row * N;
        // Traverse natural m1 = 0 .. R-1 using bitrev<LogR>(m1) to index vr/vi!
        float c = c0, s = s0;
#pragma unroll
        for (int m1 = 0; m1 < R; ++m1) {
            int q = bitrev<LogR>(m1);
            int out_j = base_j + m1;
            float y0 = scale * fmaf(vr[q], c, -vi[q] * s);
            float y1 = scale * fmaf(vr[q], s, vi[q] * c);
            store_from_float(y_row + out_j, y0);
            store_from_float(y_row + out_j + M, y1);
            if (m1 + 1 < R) {
                float nc = fmaf(c, kPostStepC, -s * kPostStepS);
                float ns = fmaf(c, kPostStepS, s * kPostStepC);
                c = nc;
                s = ns;
            }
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
    const InT* x_hat, OutT* y, int64_t B) {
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
// v4 High-Occupancy Direct Transpose-Fused Column Transform Kernels
// =============================================================================
// Redesigned from PTXAS profiles to maximize CTA parallelism & minimize SMEM/regs:
//   - no in {8, 16, 32}: TileC = 16 (stride 17, <= 2.1 KiB SMEM)
//   - no == 64:          TileC = 8  (stride 9,  2.25 KiB SMEM, 32 CTAs @ ni=256)
//   - no == 128:         TileC = 4  (stride 5,  2.5 KiB SMEM,  32 CTAs @ ni=128, ~36 regs!)
//   - no == 256:         TileC = 4  (stride 5,  5.0 KiB SMEM,  64 CTAs @ ni=256, ~50 regs!)
//   - no == 512:         TileC = 4, 2-step SMEM FFT (12.3 KiB SMEM, 128 CTAs @ ni=512, ~40 regs!)
//   - no == 1024:        TileC = 4, 2-step SMEM FFT (24.7 KiB SMEM, 256 CTAs @ ni=1024, ~44 regs!)
// All TileC = 4 kernels use vectorized 128-bit float4 loads and float4 / 4x-bf16 stores
// whenever ni % 4 == 0 (100% of Split Fourier shapes!).

template <typename OutT, int No, int LogM, int TileC, bool Forward>
__global__ void half_bin_col_subwarp_kernel(
    const float* __restrict__ in, OutT* __restrict__ out, int64_t ni) {
    constexpr int M = No / 2;
    constexpr int kStride = TileC + 1;
    constexpr int kThreads = 128;
    static_assert(TileC == 8 || TileC == 16, "TileC must be 8 or 16");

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

    int sw_id = tid / M;
    int j = tid & (M - 1);
    constexpr int kNumSw = kThreads / M;
    float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int c = sw_id; c < TileC; c += kNumSw) {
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
        for (int r = row_init; r < No; r += kRowStep) {
            store_from_float(out + static_cast<int64_t>(r) * ni + gc, tile[r * kStride + col_load]);
        }
    }
}

// Exact involution on [0, No) for power-of-2 No <= 1024 that eliminates 8/16/32-way
// SMEM bank conflicts on power-of-2 row strides while keeping linear loads conflict-free.
__device__ __forceinline__ int swiz_tile_row(int r) {
    return r ^ (r >> 5);
}

// High-occupancy 1-warp-per-column kernel for No in {128, 256}:
//   - TileC = 2 (ni <= 256): 64 threads, stride 3 (1.5 / 3.0 KiB SMEM), 128 CTAs @ ni=256
//     -> eliminates 2-wave tail stall on 46-SM RTX 3070 / 58-SM Ada L4 & doubles Blackwell SMs!
//   - TileC = 4 (ni >  256): 128 threads, stride 5 (2.5 / 5.0 KiB SMEM), 128-bit float4 IO!
template <typename OutT, int No, int R, int LogR, bool Forward, int TileC = 4>
__global__ void half_bin_col_warp_reg_kernel(
    const float* __restrict__ in, OutT* __restrict__ out, int64_t ni) {
    constexpr int M = No / 2;
    constexpr int kTileC = TileC;
    constexpr int kStride = TileC + 1;  // 3 or 5 -> odd => gcd(kStride, 32) == 1!
    constexpr int kThreads = TileC * 32;
    static_assert(M == R * 32 && (R == 2 || R == 4), "No must be 128 or 256");
    static_assert(TileC == 2 || TileC == 4, "TileC must be 2 or 4");
    constexpr float kPreStepC = (R == 2) ? kInvSqrt2F : kCosPi8F;
    constexpr float kPreStepS = (R == 2) ? kInvSqrt2F : kSinPi8F;
    constexpr float kPostStepC = (R == 2) ? kCosPi128F : kCosPi256F;
    constexpr float kPostStepS = (R == 2) ? -kSinPi128F : -kSinPi256F;

    __shared__ float tile[No * kStride];

    int tid = threadIdx.x;
    int64_t c_base = static_cast<int64_t>(blockIdx.x) * kTileC;
    constexpr uintptr_t kInAlignMask = sizeof(float) * kTileC - 1u;
    constexpr uintptr_t kOutAlignMask = sizeof(OutT) * kTileC - 1u;
    bool aligned_in = ((ni & (kTileC - 1)) == 0) && (c_base + kTileC <= ni) &&
                      ((reinterpret_cast<uintptr_t>(in) & kInAlignMask) == 0u);
    bool aligned_out = ((ni & (kTileC - 1)) == 0) && (c_base + kTileC <= ni) &&
                       ((reinterpret_cast<uintptr_t>(out) & kOutAlignMask) == 0u);

    // Coalesced float4 (TileC=4) or float2 (TileC=2) load when aligned.
    if (aligned_in) {
        for (int r = tid; r < No; r += kThreads) {
            float* dst = tile + swiz_tile_row(r) * kStride;
            if constexpr (kTileC == 4) {
                float4 v = *reinterpret_cast<const float4*>(in + static_cast<int64_t>(r) * ni + c_base);
                dst[0] = v.x;
                dst[1] = v.y;
                dst[2] = v.z;
                dst[3] = v.w;
            } else {
                float2 v = *reinterpret_cast<const float2*>(in + static_cast<int64_t>(r) * ni + c_base);
                dst[0] = v.x;
                dst[1] = v.y;
            }
        }
    } else {
        int col_load = tid & (kTileC - 1);
        int row_init = tid / kTileC;
        int64_t gc = c_base + col_load;
        for (int r = row_init; r < No; r += (kThreads / kTileC)) {
            tile[swiz_tile_row(r) * kStride + col_load] =
                (gc < ni) ? in[static_cast<int64_t>(r) * ni + gc] : 0.0f;
        }
    }
    __syncthreads();

    // kTileC warps transform all kTileC columns simultaneously (1 full warp per column, ZERO loop!).
    int warp_id = tid >> 5;
    int j0 = tid & 31;
    if (c_base + warp_id < ni) {
        int c = warp_id;
        float vr[R], vi[R];
        if constexpr (Forward) {
            float s, cs;
            sincosf((static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(j0),
                    &s, &cs);
#pragma unroll
            for (int q = 0; q < R; ++q) {
                int idx = q * 32 + j0;
                float x0 = tile[swiz_tile_row(idx) * kStride + c];
                float x1 = tile[swiz_tile_row(idx + M) * kStride + c];
                vr[q] = fmaf(x0, cs, -x1 * s);
                vi[q] = fmaf(x0, s, x1 * cs);
                if (q + 1 < R) {
                    float nc = fmaf(cs, kPreStepC, -s * kPreStepS);
                    float ns = fmaf(cs, kPreStepS, s * kPreStepC);
                    cs = nc;
                    s = ns;
                }
            }
        } else {
#pragma unroll
            for (int q = 0; q < R; ++q) {
                int idx = q * 32 + j0;
                if (idx < (M >> 1)) {
                    int k = 2 * idx;
                    vr[q] = tile[swiz_tile_row(2 * k) * kStride + c];
                    vi[q] = tile[swiz_tile_row(2 * k + 1) * kStride + c];
                } else {
                    int k = 2 * (M - 1 - idx) + 1;
                    vr[q] = tile[swiz_tile_row(2 * k) * kStride + c];
                    vi[q] = -tile[swiz_tile_row(2 * k + 1) * kStride + c];
                }
            }
        }

        warp_radix_r_32_fft<R, LogR, Forward ? 1 : -1>(vr, vi, j0);

        int m0 = bitrev<5>(j0);
        float scale = sqrtf(2.0f / static_cast<float>(No));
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
                tile[swiz_tile_row(2 * k) * kStride + c] = yr;
                tile[swiz_tile_row(2 * k + 1) * kStride + c] = yi;
            }
        } else {
            int base_j = m0 * R;
            float s, cs;
            sincosf(-(static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(base_j),
                    &s, &cs);
#pragma unroll
            for (int m1 = 0; m1 < R; ++m1) {
                int q = bitrev<LogR>(m1);
                int out_j = base_j + m1;
                tile[swiz_tile_row(out_j) * kStride + c] = scale * fmaf(vr[q], cs, -vi[q] * s);
                tile[swiz_tile_row(out_j + M) * kStride + c] = scale * fmaf(vr[q], s, vi[q] * cs);
                if (m1 + 1 < R) {
                    float nc = fmaf(cs, kPostStepC, -s * kPostStepS);
                    float ns = fmaf(cs, kPostStepS, s * kPostStepC);
                    cs = nc;
                    s = ns;
                }
            }
        }
    }
    __syncthreads();

    // Coalesced float4/4x-BF16 (TileC=4) or float2/2x-BF16 (TileC=2) store back to global memory.
    if (aligned_out) {
        for (int r = tid; r < No; r += kThreads) {
            const float* src = tile + swiz_tile_row(r) * kStride;
            if constexpr (kTileC == 4) {
                store_quad_aligned<OutT>(
                    out + static_cast<int64_t>(r) * ni + c_base,
                    src[0], src[1], src[2], src[3]);
            } else {
                store_pair_from_float2<OutT>(
                    out + static_cast<int64_t>(r) * ni + c_base,
                    0, src[0], src[1]);
            }
        }
    } else {
        int col_load = tid & (kTileC - 1);
        int row_init = tid / kTileC;
        int64_t gc = c_base + col_load;
        if (gc < ni) {
            for (int r = row_init; r < No; r += (kThreads / kTileC)) {
                store_from_float(out + static_cast<int64_t>(r) * ni + gc,
                                 tile[swiz_tile_row(r) * kStride + col_load]);
            }
        }
    }
}

// High-occupancy 2-step SMEM column kernel for No in {512, 1024} (TileC = 4):
//   - No = 512  (R = 8,  LogR = 3): 12.3 KiB SMEM, ~40 regs, 128 CTAs @ ni = 512!
//   - No = 1024 (R = 16, LogR = 4): 24.7 KiB SMEM, ~44 regs, 256 CTAs @ ni = 1024!
// Replaces the 174-register, 35 KiB N=512 kernel with a ~40-register, 12.3 KiB kernel!
template <typename OutT, int No, int R, int LogR, bool Forward>
__global__ void half_bin_col_smem_2step_kernel(
    const float* __restrict__ in, OutT* __restrict__ out, int64_t ni) {
    constexpr int M = No / 2;
    constexpr int kTileC = 4;
    constexpr int kStride = 5;  // odd => zero bank conflicts!
    constexpr int kThreads = 128;
    constexpr int kIter = R / 4;
    static_assert(M == R * 32 && (R == 8 || R == 16), "No must be 512 or 1024");

    __shared__ float tile[No * kStride];
    __shared__ float s_re[R * 33];
    __shared__ float s_im[R * 33];

    int tid = threadIdx.x;
    int64_t c_base = static_cast<int64_t>(blockIdx.x) * kTileC;
    constexpr uintptr_t kOutAlignMask = sizeof(OutT) * 4u - 1u;
    bool aligned_in = ((ni & 3) == 0) && (c_base + 4 <= ni) &&
                      ((reinterpret_cast<uintptr_t>(in) & 15u) == 0u);
    bool aligned_out = ((ni & 3) == 0) && (c_base + 4 <= ni) &&
                       ((reinterpret_cast<uintptr_t>(out) & kOutAlignMask) == 0u);

    if (aligned_in) {
        for (int r = tid; r < No; r += kThreads) {
            float4 v = *reinterpret_cast<const float4*>(in + static_cast<int64_t>(r) * ni + c_base);
            float* dst = tile + swiz_tile_row(r) * kStride;
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
    } else {
        int col_load = tid & 3;
        int row_init = tid >> 2;
        int64_t gc = c_base + col_load;
        for (int r = row_init; r < No; r += (kThreads >> 2)) {
            tile[swiz_tile_row(r) * kStride + col_load] =
                (gc < ni) ? in[static_cast<int64_t>(r) * ni + gc] : 0.0f;
        }
    }
    __syncthreads();

    int sw_id = tid / R;
    int j1 = tid & (R - 1);
    constexpr int kNumSw = kThreads / R;
    int warp_id = tid >> 5;
    int j0 = tid & 31;
    int m0 = bitrev<5>(j0);
    float scale = sqrtf(2.0f / static_cast<float>(No));

    for (int c = 0; c < kTileC; ++c) {
        if (c_base + c >= ni) break;

        // Phase 1: Column -> s_re/s_im with pre-twiddle (fwd) or unpack (inv).
        if constexpr (Forward) {
            for (int idx = tid; idx < M; idx += kThreads) {
                float x0 = tile[swiz_tile_row(idx) * kStride + c];
                float x1 = tile[swiz_tile_row(idx + M) * kStride + c];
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
                float re = tile[swiz_tile_row(2 * k) * kStride + c];
                float im = tile[swiz_tile_row(2 * k + 1) * kStride + c];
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

        // Phase 2: 32 length-R DIF FFTs along j1 + twiddle W_M^{Sign * m1 * r0}.
        for (int r0 = sw_id; r0 < 32; r0 += kNumSw) {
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

        // Phase 3: R length-32 DIF FFTs along j0 -> write back directly to tile[*][c].
#pragma unroll
        for (int it = 0; it < kIter; ++it) {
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
                tile[swiz_tile_row(2 * k) * kStride + c] = yr;
                tile[swiz_tile_row(2 * k + 1) * kStride + c] = yi;
            } else {
                float ang = -(static_cast<float>(kPi) / static_cast<float>(No)) * static_cast<float>(m);
                float st, ct;
                sincosf(ang, &st, &ct);
                tile[swiz_tile_row(m) * kStride + c] = scale * fmaf(re, ct, -im * st);
                tile[swiz_tile_row(m + M) * kStride + c] = scale * fmaf(re, st, im * ct);
            }
        }
        __syncthreads();
    }

    if (aligned_out) {
        for (int r = tid; r < No; r += kThreads) {
            const float* src = tile + swiz_tile_row(r) * kStride;
            store_quad_aligned<OutT>(
                out + static_cast<int64_t>(r) * ni + c_base,
                src[0], src[1], src[2], src[3]);
        }
    } else {
        int col_load = tid & 3;
        int row_init = tid >> 2;
        int64_t gc = c_base + col_load;
        if (gc < ni) {
            for (int r = row_init; r < No; r += (kThreads >> 2)) {
                store_from_float(out + static_cast<int64_t>(r) * ni + gc,
                                 tile[swiz_tile_row(r) * kStride + col_load]);
            }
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
    store_pair_from_float2<OutT>(out_row, k, v.x, v.y);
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
        A[idx] = load_pair_as_float2<InT>(in_row, k);
    } else {
        int64_t k = 2 * (M - 1 - m) + 1;
        float2 pair = load_pair_as_float2<InT>(in_row, k);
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

}  // namespace detail
}  // namespace split_fourier
}  // namespace torchcst

#include "half_bin_large.cuh"

namespace torchcst {
namespace split_fourier {
namespace detail {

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
            if (B <= 256) {
                unsigned int blocks = checked_grid_1d((B + 1) / 2);
                half_bin_fwd_warp_reg_kernel<InT, OutT, 128, 2, 1, 2><<<blocks, 64, 0, stream>>>(x_ptr, out_ptr, B);
            } else {
                unsigned int blocks = checked_grid_1d((B + 3) / 4);
                half_bin_fwd_warp_reg_kernel<InT, OutT, 128, 2, 1, 4><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 256: {
            if (B <= 256) {
                unsigned int blocks = checked_grid_1d((B + 1) / 2);
                half_bin_fwd_warp_reg_kernel<InT, OutT, 256, 4, 2, 2><<<blocks, 64, 0, stream>>>(x_ptr, out_ptr, B);
            } else {
                unsigned int blocks = checked_grid_1d((B + 3) / 4);
                half_bin_fwd_warp_reg_kernel<InT, OutT, 256, 4, 2, 4><<<blocks, 128, 0, stream>>>(x_ptr, out_ptr, B);
            }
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
        case 1536:
            large_hb::launch_half_bin_large<12, 8, true, InT, OutT>(x, x_hat, B, stream);
            return;
        case 2048:
            large_hb::launch_half_bin_large<16, 8, true, InT, OutT>(x, x_hat, B, stream);
            return;
        case 3072:
            large_hb::launch_half_bin_large<6, 16, true, InT, OutT>(x, x_hat, B, stream);
            return;
        case 4096:
            large_hb::launch_half_bin_large<8, 16, true, InT, OutT>(x, x_hat, B, stream);
            return;
        case 6144:
            large_hb::launch_half_bin_large<12, 16, true, InT, OutT>(x, x_hat, B, stream);
            return;
        case 8192:
            large_hb::launch_half_bin_large<16, 16, true, InT, OutT>(x, x_hat, B, stream);
            return;
        case 12288:
            if (large_hb::launch_half_bin_large<24, 16, true, InT, OutT>(x, x_hat, B, stream)) {
                return;
            }
            break;
        case 16384:
            if (large_hb::launch_half_bin_large<32, 16, true, InT, OutT>(x, x_hat, B, stream)) {
                return;
            }
            break;
        default:
            break;
    }
    {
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
            if (B <= 256) {
                unsigned int blocks = checked_grid_1d((B + 1) / 2);
                half_bin_inv_warp_reg_kernel<InT, OutT, 128, 2, 1, 2><<<blocks, 64, 0, stream>>>(in_ptr, y_ptr, B);
            } else {
                unsigned int blocks = checked_grid_1d((B + 3) / 4);
                half_bin_inv_warp_reg_kernel<InT, OutT, 128, 2, 1, 4><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 256: {
            if (B <= 256) {
                unsigned int blocks = checked_grid_1d((B + 1) / 2);
                half_bin_inv_warp_reg_kernel<InT, OutT, 256, 4, 2, 2><<<blocks, 64, 0, stream>>>(in_ptr, y_ptr, B);
            } else {
                unsigned int blocks = checked_grid_1d((B + 3) / 4);
                half_bin_inv_warp_reg_kernel<InT, OutT, 256, 4, 2, 4><<<blocks, 128, 0, stream>>>(in_ptr, y_ptr, B);
            }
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
        case 1536:
            large_hb::launch_half_bin_large<12, 8, false, InT, OutT>(x_hat, y, B, stream);
            return;
        case 2048:
            large_hb::launch_half_bin_large<16, 8, false, InT, OutT>(x_hat, y, B, stream);
            return;
        case 3072:
            large_hb::launch_half_bin_large<6, 16, false, InT, OutT>(x_hat, y, B, stream);
            return;
        case 4096:
            large_hb::launch_half_bin_large<8, 16, false, InT, OutT>(x_hat, y, B, stream);
            return;
        case 6144:
            large_hb::launch_half_bin_large<12, 16, false, InT, OutT>(x_hat, y, B, stream);
            return;
        case 8192:
            large_hb::launch_half_bin_large<16, 16, false, InT, OutT>(x_hat, y, B, stream);
            return;
        case 12288:
            if (large_hb::launch_half_bin_large<24, 16, false, InT, OutT>(x_hat, y, B, stream)) {
                return;
            }
            break;
        case 16384:
            if (large_hb::launch_half_bin_large<32, 16, false, InT, OutT>(x_hat, y, B, stream)) {
                return;
            }
            break;
        default:
            break;
    }
    {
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
            unsigned int blocks = checked_grid_1d((ni + 15) / 16);
            half_bin_col_subwarp_kernel<OutT, 8, 2, 16, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 16: {
            unsigned int blocks = checked_grid_1d((ni + 15) / 16);
            half_bin_col_subwarp_kernel<OutT, 16, 3, 16, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 32: {
            unsigned int blocks = checked_grid_1d((ni + 15) / 16);
            half_bin_col_subwarp_kernel<OutT, 32, 4, 16, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 64: {
            unsigned int blocks = checked_grid_1d((ni + 7) / 8);
            half_bin_col_subwarp_kernel<OutT, 64, 5, 8, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 128: {
            if (ni <= 256) {
                unsigned int blocks = checked_grid_1d((ni + 1) / 2);
                half_bin_col_warp_reg_kernel<OutT, 128, 2, 1, Forward, 2><<<blocks, 64, 0, stream>>>(
                    in_ptr, out_ptr, ni);
            } else {
                unsigned int blocks = checked_grid_1d((ni + 3) / 4);
                half_bin_col_warp_reg_kernel<OutT, 128, 2, 1, Forward, 4><<<blocks, 128, 0, stream>>>(
                    in_ptr, out_ptr, ni);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 256: {
            if (ni <= 256) {
                unsigned int blocks = checked_grid_1d((ni + 1) / 2);
                half_bin_col_warp_reg_kernel<OutT, 256, 4, 2, Forward, 2><<<blocks, 64, 0, stream>>>(
                    in_ptr, out_ptr, ni);
            } else {
                unsigned int blocks = checked_grid_1d((ni + 3) / 4);
                half_bin_col_warp_reg_kernel<OutT, 256, 4, 2, Forward, 4><<<blocks, 128, 0, stream>>>(
                    in_ptr, out_ptr, ni);
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 512: {
            unsigned int blocks = checked_grid_1d((ni + 3) / 4);
            half_bin_col_smem_2step_kernel<OutT, 512, 8, 3, Forward><<<blocks, 128, 0, stream>>>(
                in_ptr, out_ptr, ni);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        case 1024: {
            unsigned int blocks = checked_grid_1d((ni + 3) / 4);
            half_bin_col_smem_2step_kernel<OutT, 1024, 16, 4, Forward><<<blocks, 128, 0, stream>>>(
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

inline void half_bin_fwd(
    const at::Tensor& x, at::Tensor& x_hat, cudaStream_t stream) {
    spatial_to_spectral(x, x_hat, stream);
}

inline void half_bin_inv(
    const at::Tensor& x_hat, at::Tensor& y, cudaStream_t stream) {
    spectral_to_spatial(x_hat, y, stream);
}

// Computes W = U_{no}^T @ W_hat @ U_{ni} (supports square or rectangular [no, ni],
// with fused FP32 or BF16 output epilogue on the final column write).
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
// with fused FP32 or BF16 output epilogue on the final column write).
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
