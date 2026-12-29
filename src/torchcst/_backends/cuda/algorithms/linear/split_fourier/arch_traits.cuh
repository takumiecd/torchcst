#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace torchcst {
namespace split_fourier {

enum class PrecisionMode : int {
    FP32_EXACT = 0,
    TF32 = 1,
    BF16 = 2,
    FP8 = 3,
};

// -----------------------------------------------------------------------------
// Compile-time architecture traits specialized by __CUDA_ARCH__
// -----------------------------------------------------------------------------
// Note: Do NOT pass ArchTraits as a host-to-device template argument across
// __global__ launch boundaries, because host compilation sees the host fallback
// while each -gencode device pass sees its target SM's traits. Use ArchTraits
// inside __device__/__global__ bodies, and use runtime helpers (current_sm_arch,
// sm_max_smem_bytes, sm_l2_swizzle_group_m, ...) on the host.

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
// SM120a+: Workstation / GeForce Blackwell (RTX PRO 6000, RTX 5090).
// 100 KB SMEM/SM, 1536 threads/SM, 1:64 FP64, 96-128 MB L2.
// Has TMA (cp.async.bulk) and warp-level mma.sync, NO TMEM and NO tcgen05.
struct ArchTraits {
    static constexpr int kArch = __CUDA_ARCH__;
    static constexpr int kSmemBytes = 98304;
    static constexpr int kMaxThreadsPerSm = 1536;
    static constexpr int kFp64Ratio = 64;
    static constexpr int kFwd64MinBlocks = 8;
    static constexpr bool kHasCpAsync = true;
    static constexpr bool kHasMmaSync = true;
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTma = true;
    static constexpr bool kHasFp64Mma = false;
    static constexpr int kL2SwizzleGroupM = 12;
};
#elif defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 1000) || (__CUDA_ARCH__ == 1010) || (__CUDA_ARCH__ == 1030))
// SM100a / SM101a / SM103a: Datacenter Blackwell (B200 / GB200 / B300).
// 228 KB SMEM/SM, 2048 threads/SM, TMA + 5th-gen tcgen05/TMEM.
struct ArchTraits {
    static constexpr int kArch = __CUDA_ARCH__;
    static constexpr int kSmemBytes = 229376;
    static constexpr int kMaxThreadsPerSm = 2048;
    static constexpr int kFp64Ratio = 2;
    static constexpr int kFwd64MinBlocks = 8;
    static constexpr bool kHasCpAsync = true;
    static constexpr bool kHasMmaSync = true;
    static constexpr bool kHasWgmma = false;
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM101_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL)
    static constexpr bool kHasTcgen05 = true;
#else
    static constexpr bool kHasTcgen05 = false;
#endif
    static constexpr bool kHasTma = true;
    static constexpr bool kHasFp64Mma = (__CUDA_ARCH__ == 1000);
    static constexpr int kL2SwizzleGroupM = 8;
};
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
// SM90a: Hopper (H100 / H200).
// 228 KB SMEM/SM, 2048 threads/SM, TMA + warpgroup WGMMA.
struct ArchTraits {
    static constexpr int kArch = 900;
    static constexpr int kSmemBytes = 229376;
    static constexpr int kMaxThreadsPerSm = 2048;
    static constexpr int kFp64Ratio = 2;
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    static constexpr int kFwd64MinBlocks = 4;
    static constexpr bool kHasWgmma = true;
#else
    static constexpr int kFwd64MinBlocks = 8;
    static constexpr bool kHasWgmma = false;
#endif
    static constexpr bool kHasCpAsync = true;
    static constexpr bool kHasMmaSync = true;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTma = true;
    static constexpr bool kHasFp64Mma = true;
    static constexpr int kL2SwizzleGroupM = 8;
};
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890)
// SM89: Ada Lovelace (L4 / RTX 4090 / RTX 6000 Ada).
// 100 KB SMEM/SM, 1536 threads/SM, 1:64 FP64, large 48-96 MB L2.
struct ArchTraits {
    static constexpr int kArch = 890;
    static constexpr int kSmemBytes = 98304;
    static constexpr int kMaxThreadsPerSm = 1536;
    static constexpr int kFp64Ratio = 64;
    static constexpr int kFwd64MinBlocks = 8;
    static constexpr bool kHasCpAsync = true;
    static constexpr bool kHasMmaSync = true;
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTma = false;
    static constexpr bool kHasFp64Mma = false;
    static constexpr int kL2SwizzleGroupM = 8;
};
#elif defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ == 860) || (__CUDA_ARCH__ == 870))
// SM86 / SM87: Ampere consumer / workstation / Jetson (RTX 3090 / 3070 / Orin).
// 100 KB SMEM/SM, 1536 threads/SM, 1:64 FP64.
struct ArchTraits {
    static constexpr int kArch = __CUDA_ARCH__;
    static constexpr int kSmemBytes = 98304;
    static constexpr int kMaxThreadsPerSm = 1536;
    static constexpr int kFp64Ratio = 64;
    static constexpr int kFwd64MinBlocks = 8;
    static constexpr bool kHasCpAsync = true;
    static constexpr bool kHasMmaSync = true;
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTma = false;
    static constexpr bool kHasFp64Mma = false;
    static constexpr int kL2SwizzleGroupM = 4;
};
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
// SM80: Ampere datacenter (A100 / A30).
// 164 KB SMEM/SM, 2048 threads/SM, 1:2 FP64.
struct ArchTraits {
    static constexpr int kArch = 800;
    static constexpr int kSmemBytes = 163840;
    static constexpr int kMaxThreadsPerSm = 2048;
    static constexpr int kFp64Ratio = 2;
    static constexpr int kFwd64MinBlocks = 8;
    static constexpr bool kHasCpAsync = true;
    static constexpr bool kHasMmaSync = true;
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTma = false;
    static constexpr bool kHasFp64Mma = true;
    static constexpr int kL2SwizzleGroupM = 4;
};
#else
// Fallback for host compilation pass or pre-Ampere architectures (< SM80).
struct ArchTraits {
#if defined(__CUDA_ARCH__)
    static constexpr int kArch = __CUDA_ARCH__;
#else
    static constexpr int kArch = 0;
#endif
    static constexpr int kSmemBytes = 49152;
    static constexpr int kMaxThreadsPerSm = 1024;
    static constexpr int kFp64Ratio = 32;
    static constexpr int kFwd64MinBlocks = 4;
    static constexpr bool kHasCpAsync = false;
    static constexpr bool kHasMmaSync = false;
    static constexpr bool kHasWgmma = false;
    static constexpr bool kHasTcgen05 = false;
    static constexpr bool kHasTma = false;
    static constexpr bool kHasFp64Mma = false;
    static constexpr int kL2SwizzleGroupM = 4;
};
#endif

// -----------------------------------------------------------------------------
// Host-side SM capability queries
// -----------------------------------------------------------------------------
// Returns SM architecture in __CUDA_ARCH__ scale: major * 100 + minor * 10
// (e.g. 800 for A100, 860 for RTX 3090, 890 for RTX 4090/L4, 900 for H100,
// 1000 for B200, 1200 for RTX PRO 6000 / RTX 5090). Returns 0 on failure.
inline int current_sm_arch(int device_index = -1) {
    if (device_index < 0) {
        if (cudaGetDevice(&device_index) != cudaSuccess) {
            return 0;
        }
    }
    constexpr int kMaxCachedDevices = 64;
    static std::atomic<int> cached_sm[kMaxCachedDevices];
    if (device_index >= 0 && device_index < kMaxCachedDevices) {
        int val = cached_sm[device_index].load(std::memory_order_relaxed);
        if (val != 0) {
            return val;
        }
    }
    int major = 0;
    int minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_index) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device_index) != cudaSuccess) {
        return 0;
    }
    int sm = major * 100 + minor * 10;
    if (device_index >= 0 && device_index < kMaxCachedDevices && sm > 0) {
        cached_sm[device_index].store(sm, std::memory_order_relaxed);
    }
    return sm;
}

inline int normalize_sm_arch(int sm) {
    // Accepts both __CUDA_ARCH__ scale (800, 890, 900, 1000, 1200) and
    // two/three-digit shorthand (80, 89, 90, 100, 120).
    return (sm > 0 && sm < 300) ? (sm * 10) : sm;
}

inline bool sm_supports_tf32(int sm) {
    return normalize_sm_arch(sm) >= 800;
}

inline bool sm_supports_bf16(int sm) {
    return normalize_sm_arch(sm) >= 800;
}

inline bool sm_supports_fp8(int sm) {
    return normalize_sm_arch(sm) >= 890;
}

inline bool sm_supports_tma(int sm) {
    return normalize_sm_arch(sm) >= 900;
}

inline bool sm_supports_wgmma(int sm) {
    return normalize_sm_arch(sm) == 900;
}

inline bool sm_supports_tcgen05(int sm) {
    int n = normalize_sm_arch(sm);
    return n == 1000 || n == 1010 || n == 1030;
}

inline int sm_max_smem_bytes(int sm) {
    int n = normalize_sm_arch(sm);
    if (n >= 1200) return 98304;
    if (n >= 900) return 229376;
    if (n == 800) return 163840;
    if (n >= 860) return 98304;
    return 49152;
}

inline int sm_max_threads_per_sm(int sm) {
    int n = normalize_sm_arch(sm);
    if (n >= 1200) return 1536;
    if (n >= 900) return 2048;
    if (n == 800) return 2048;
    if (n >= 860) return 1536;
    return 1024;
}

inline bool sm_is_low_fp64_ratio(int sm) {
    int n = normalize_sm_arch(sm);
    // SM80 (A100), SM90 (H100), and SM100/101/103 (B200) have 1:2 FP64.
    // SM86/87 (RTX 30xx), SM89 (Ada L4/4090/6000 Ada), and SM120+ (RTX PRO 6000/5090) have 1:64 FP64.
    return !(n == 800 || n == 900 || n == 1000 || n == 1010 || n == 1030);
}

inline int sm_l2_swizzle_group_m(int sm) {
    int n = normalize_sm_arch(sm);
    if (n >= 1200) return 12;
    if (n >= 890) return 8;
    return 4;
}

// Per-device cached max opt-in dynamic shared memory size (bytes).
inline int current_max_optin_smem_bytes(int device_index = -1) {
    if (device_index < 0) {
        if (cudaGetDevice(&device_index) != cudaSuccess) {
            return 49152;
        }
    }
    constexpr int kMaxCachedDevices = 64;
    static std::atomic<int> cached_optin[kMaxCachedDevices];
    if (device_index >= 0 && device_index < kMaxCachedDevices) {
        int val = cached_optin[device_index].load(std::memory_order_relaxed);
        if (val > 0) {
            return val;
        }
    }
    int optin = 0;
    if (cudaDeviceGetAttribute(
            &optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_index) != cudaSuccess ||
        optin <= 0) {
        optin = 49152;
    }
    if (device_index >= 0 && device_index < kMaxCachedDevices) {
        cached_optin[device_index].store(optin, std::memory_order_relaxed);
    }
    return optin;
}

// Per-device atomic bitmask guard for cudaFuncSetAttribute(MaxDynamicSharedMemorySize).
// Each kernel specialization owns its own static std::atomic<uint64_t> mask so
// after the first launch on a device, zero cudaFuncGetAttributes/SetAttribute
// driver calls execute on the hot path.
template <typename KernelFn>
inline cudaError_t ensure_dynamic_smem_bitmask(
    std::atomic<uint64_t>& configured_mask,
    KernelFn* kernel_ptr,
    int bytes,
    int device_index = -1) {
    if (bytes <= 48 * 1024) {
        return cudaSuccess;
    }
    if (device_index < 0) {
        cudaError_t dev_err = cudaGetDevice(&device_index);
        if (dev_err != cudaSuccess) {
            return dev_err;
        }
    }
    if (device_index >= 0 && device_index < 64) {
        const uint64_t bit = 1ULL << static_cast<unsigned>(device_index);
        if ((configured_mask.load(std::memory_order_acquire) & bit) != 0ULL) {
            return cudaSuccess;
        }
        cudaError_t err = cudaFuncSetAttribute(
            kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err == cudaSuccess) {
            configured_mask.fetch_or(bit, std::memory_order_release);
        }
        return err;
    }
    return cudaFuncSetAttribute(
        kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

// Safe L2-resident Split-K partial workspace budget (bytes) to keep reduction
// entirely inside L2 cache across Ada L4 (48 MiB), A100 (40 MiB), H100 (50 MiB),
// B200 / B300 (128+ MiB), RTX PRO 6000 (96-128 MiB), and Ampere consumer (4-6 MiB).
inline int64_t sm_l2_workspace_budget_bytes(int sm) {
    int n = normalize_sm_arch(sm);
    if (n >= 1200) return 48LL << 20;
    if (n >= 1000) return 64LL << 20;
    if (n >= 900) return 24LL << 20;
    if (n == 890) return 16LL << 20;
    if (n == 800) return 16LL << 20;
    if (n >= 860) return 4LL << 20;
    return 2LL << 20;
}

// Block size for 1-thread-per-atom FP64 range-reduction precompute kernels:
// spreading across more SMs (64 threads/block) yields 3-4x faster precompute on
// 1:64-FP64 GPUs (Ada L4, RTX 3070/3090, RTX PRO 6000) for typical A <= 4096.
inline int sm_precompute_block_size(int sm, int atoms) {
    if (atoms <= 2048 || (sm_is_low_fp64_ratio(sm) && atoms <= 4096)) {
        return 64;
    }
    return 128;
}

// -----------------------------------------------------------------------------
// Exact Split Fourier mathematical helpers
// Matches src/torchcst/_backends/torch/kernels/split_fourier.py to FP64 precision.
// -----------------------------------------------------------------------------
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 6.283185307179586476925286766559005768;
constexpr double kInvTwoPi = 0.159154943091895335768883763372514362;

__host__ __device__ inline double split_fourier_speed(int n) {
    double dn = static_cast<double>(n);
    return kPi * sqrt((1.0 - 1.0 / (dn * dn)) / 3.0);
}

__host__ __device__ inline double split_fourier_inv_speed(int n) {
    return 1.0 / split_fourier_speed(n);
}

// Computes initial spectral phase phasor (cos0, sin0) at frequency index k_base
// and per-bin complex recurrence step (cos_step, sin_step) for center c:
//   phi(k) = (2*k + 1) * (pi / n) * (c * inv_speed)
// Performs exact modulo 2*pi range reduction in FP64 via rint() before trig
// evaluation so even |c| = 1e6 preserves sub-ULP phase accuracy while avoiding
// slow FP64 transcendental ops on 1:64-FP64 consumer/workstation GPUs.
__device__ __forceinline__ void spectral_phase_base_and_step(
    float c,
    double inv_speed,
    int n,
    int k_base,
    float& cos0,
    float& sin0,
    float& cos_step,
    float& sin_step) {
    double x0 = static_cast<double>(c) * inv_speed;
    double inv_n = 1.0 / static_cast<double>(n);

    // Angle = (2*k_base + 1) * (pi / n) * x0 = 2*pi * ((2*k_base + 1) * 0.5 / n * x0).
    // Reduce in turns (modulo 1) in FP64 to avoid dividing by irrational 2*pi.
    double base_turns = (static_cast<double>(2 * k_base + 1) * (0.5 * inv_n)) * x0;
    double base_red = (base_turns - rint(base_turns)) * kTwoPi;

    // Step angle = 2 * (pi / n) * x0 = 2*pi * (x0 / n).
    double step_turns = inv_n * x0;
    double step_red = (step_turns - rint(step_turns)) * kTwoPi;

    sincosf(static_cast<float>(base_red), &sin0, &cos0);
    sincosf(static_cast<float>(step_red), &sin_step, &cos_step);
}

// Complex phasor recurrence step: (cr + i*ci) *= (dr + i*di).
__device__ __forceinline__ void complex_step(
    float& cr, float& ci, float dr, float di) {
    float nr = fmaf(cr, dr, -ci * di);
    float ni = fmaf(cr, di, ci * dr);
    cr = nr;
    ci = ni;
}

// Spectral band gains for split_fourier half-bin basis:
//   g_lo = sqrt(2/n) * (cos(s) + sin(s))  for k < n/4
//   g_hi = sqrt(2/n) * (cos(s) - sin(s))  for k >= n/4
// Uses IEEE-accurate sincosf() (not __sincosf) so large |s| remains accurate.
__device__ __forceinline__ void split_fourier_band_gains(
    float s, int n, float& g_lo, float& g_hi) {
    float ss, cs;
    sincosf(s, &ss, &cs);
    float scale = sqrtf(2.0f / static_cast<float>(n));
    g_lo = scale * (cs + ss);
    g_hi = scale * (cs - ss);
}

// Spectral band gains and exact derivatives with respect to s:
//   d/ds [cos(s) + sin(s)] =  cos(s) - sin(s)  => dg_lo =  g_hi
//   d/ds [cos(s) - sin(s)] = -(cos(s) + sin(s)) => dg_hi = -g_lo
__device__ __forceinline__ void split_fourier_band_gains_and_ds(
    float s, int n, float& g_lo, float& g_hi, float& dg_lo, float& dg_hi) {
    split_fourier_band_gains(s, n, g_lo, g_hi);
    dg_lo = g_hi;
    dg_hi = -g_lo;
}

// -----------------------------------------------------------------------------
// L2-friendly 2D CTA rasterization swizzle
// Maps linear block_idx in [0, grid_m * grid_n) bijectively onto (bm, bn),
// traversing groups of group_m M-tiles across all N-tiles to maximize L2 reuse.
// -----------------------------------------------------------------------------
__host__ __device__ __forceinline__ void swizzle_cta_2d(
    int block_idx, int grid_m, int grid_n, int group_m, int& bm, int& bn) {
    if (group_m <= 1 || grid_m <= 1 || grid_n <= 1) {
        bm = block_idx / grid_n;
        bn = block_idx % grid_n;
        return;
    }
    int num_pid_in_group = group_m * grid_n;
    int group_id = block_idx / num_pid_in_group;
    int first_pid_m = group_id * group_m;
    int rem_m = grid_m - first_pid_m;
    int group_size_m = (rem_m < group_m) ? rem_m : group_m;
    int in_group = block_idx % num_pid_in_group;
    bm = first_pid_m + (in_group % group_size_m);
    bn = in_group / group_size_m;
}

}  // namespace split_fourier
}  // namespace torchcst
