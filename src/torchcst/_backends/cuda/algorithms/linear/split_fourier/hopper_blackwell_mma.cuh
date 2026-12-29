#pragma once

#include "arch_traits.cuh"

// -----------------------------------------------------------------------------
// Architecture-specific MMA / TMA / SMEM-swizzle dispatch macros
// -----------------------------------------------------------------------------
// Execution tier summary across NVIDIA SM80 .. SM120a:
//   - SM80 / SM86 / SM89 : cp.async + warp-level mma.sync
//   - SM90a              : TMA (cp.async.bulk) + warpgroup WGMMA
//   - SM100a / SM103a    : TMA (cp.async.bulk) + 5th-gen tcgen05 / TMEM
//   - SM120a (RTX PRO 6000 / RTX 5090):
//       Workstation/GeForce Blackwell has NO TMEM and NO tcgen05!
//       It explicitly uses TMA (cp.async.bulk.shared::cta) + warp-level
//       mma.sync (16x8x16 BF16, 16x8x8 TF32) + ldmatrix, paired with large
//       L2 swizzle groups (kL2SwizzleGroupM = 12) for 96-128 MB L2 & GDDR7.
// -----------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && (                                                                    \
    ((__CUDA_ARCH__ == 1000) && defined(__CUDA_ARCH_FEAT_SM100_ALL)) ||                            \
    ((__CUDA_ARCH__ == 1010) && defined(__CUDA_ARCH_FEAT_SM101_ALL)) ||                            \
    ((__CUDA_ARCH__ == 1030) &&                                                                    \
     (defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))))
#define TORCHCST_SPLIT_FOURIER_HAS_TCGEN05 1
#else
#define TORCHCST_SPLIT_FOURIER_HAS_TCGEN05 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define TORCHCST_SPLIT_FOURIER_HAS_WGMMA 1
#else
#define TORCHCST_SPLIT_FOURIER_HAS_WGMMA 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define TORCHCST_SPLIT_FOURIER_HAS_TMA 1
#else
#define TORCHCST_SPLIT_FOURIER_HAS_TMA 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
#define TORCHCST_SPLIT_FOURIER_SM120_TMA_MMA_SYNC 1
#else
#define TORCHCST_SPLIT_FOURIER_SM120_TMA_MMA_SYNC 0
#endif

namespace torchcst {
namespace split_fourier {

enum class MmaBackend : int {
    FALLBACK_SIMT = 0,
    AMPERE_ADA_MMA_SYNC = 1,    // SM80 / SM86 / SM89: cp.async + mma.sync
    HOPPER_TMA_WGMMA = 2,       // SM90a: TMA + WGMMA
    BLACKWELL_SM100_TCGEN05 = 3,// SM100a / SM103a: TMA + tcgen05/TMEM
    BLACKWELL_SM120_TMA_MMA = 4 // SM120a+: TMA + mma.sync (NO TMEM/tcgen05)
};

#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
constexpr MmaBackend kActiveMmaBackend = MmaBackend::BLACKWELL_SM100_TCGEN05;
#elif TORCHCST_SPLIT_FOURIER_HAS_WGMMA
constexpr MmaBackend kActiveMmaBackend = MmaBackend::HOPPER_TMA_WGMMA;
#elif TORCHCST_SPLIT_FOURIER_SM120_TMA_MMA_SYNC
constexpr MmaBackend kActiveMmaBackend = MmaBackend::BLACKWELL_SM120_TMA_MMA;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
constexpr MmaBackend kActiveMmaBackend = MmaBackend::AMPERE_ADA_MMA_SYNC;
#else
constexpr MmaBackend kActiveMmaBackend = MmaBackend::FALLBACK_SIMT;
#endif

// =============================================================================
// 1. Bank-conflict-free XOR SMEM Swizzle Helpers (128B / 64B / 32B TMA-aligned)
// =============================================================================

// 128-byte swizzle on column index for 32-bit elements (4 elems = 16B chunk,
// 32 elems = 128B full bank cycle). Compatible with float4 and ldmatrix.
__device__ __forceinline__ int smem_swizzle_b32(int row, int col) {
    return col ^ ((row & 7) << 2);
}

// 128-byte swizzle on column index for 16-bit elements (8 elems = 16B chunk,
// 64 elems = 128B full bank cycle). Compatible with bf16/fp16 ldmatrix and TMA 128B.
__device__ __forceinline__ int smem_swizzle_b16(int row, int col) {
    return col ^ ((row & 7) << 3);
}

// Stride-aware 2D linear element index with TMA-compatible 32B/64B/128B XOR swizzle:
//   - StrideElems % 32 == 0 (>= 128B): SWIZZLE_128B -> xor ((row >> 0) & 7) << 2
//   - StrideElems % 16 == 0 (64B)    : SWIZZLE_64B  -> xor ((row >> 1) & 3) << 2
//   - StrideElems %  8 == 0 (32B)    : SWIZZLE_32B  -> xor ((row >> 2) & 1) << 2
// Guarantees zero bank conflicts across 8 consecutive rows and stays strictly
// within [row * StrideElems, (row + 1) * StrideElems).
template <int StrideElems>
__device__ __forceinline__ int smem_swizzle_b32_offset(int row, int col) {
    if constexpr ((StrideElems % 32) == 0) {
        return row * StrideElems + (col ^ ((row & 7) << 2));
    } else if constexpr ((StrideElems % 16) == 0) {
        return row * StrideElems + (col ^ (((row >> 1) & 3) << 2));
    } else if constexpr ((StrideElems % 8) == 0) {
        return row * StrideElems + (col ^ (((row >> 2) & 1) << 2));
    } else {
        return row * StrideElems + col;
    }
}

template <int StrideElems>
__device__ __forceinline__ int smem_swizzle_b16_offset(int row, int col) {
    if constexpr ((StrideElems % 64) == 0) {
        return row * StrideElems + (col ^ ((row & 7) << 3));
    } else if constexpr ((StrideElems % 32) == 0) {
        return row * StrideElems + (col ^ (((row >> 1) & 3) << 3));
    } else if constexpr ((StrideElems % 16) == 0) {
        return row * StrideElems + (col ^ (((row >> 2) & 1) << 3));
    } else {
        return row * StrideElems + col;
    }
}

// =============================================================================
// 2. Ampere+ cp.async Helpers (SM80+)
// =============================================================================

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_src)
        : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16_pred(
    void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes)
        : "memory");
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4;\n"
        :: "r"(smem_addr), "l"(gmem_src)
        : "memory");
#else
    *reinterpret_cast<uint32_t*>(smem_dst) = *reinterpret_cast<const uint32_t*>(gmem_src);
#endif
}

__device__ __forceinline__ void cp_async_ca_4_pred(
    void* smem_dst, const void* gmem_src, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_bytes = pred ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :: "r"(smem_addr), "l"(gmem_src), "r"(src_bytes)
        : "memory");
#else
    *reinterpret_cast<uint32_t*>(smem_dst) =
        pred ? *reinterpret_cast<const uint32_t*>(gmem_src) : 0u;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

// =============================================================================
// 3. Warp-level mma.sync & ldmatrix Primitives (SM80+ / SM120a)
// =============================================================================

__device__ __forceinline__ uint32_t tf32_from_float(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
#else
    return __float_as_uint(x) & 0xFFFFE000u;
#endif
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a;
    (void)b;
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a;
    (void)b;
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(smem_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t r[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(smem_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_addr));
#else
    (void)smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

// FP64 Tensor Core MMA (datacenter SM80 A100, SM90 H100, SM100 B200 only).
__device__ __forceinline__ void mma_m8n8k4_fp64(
    double d[2], double a, double b, const double c[2]) {
#if defined(__CUDA_ARCH__) && \
    ((__CUDA_ARCH__ == 800) || (__CUDA_ARCH__ == 900) || (__CUDA_ARCH__ == 1000))
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=d"(d[0]), "=d"(d[1])
        : "d"(a), "d"(b), "d"(c[0]), "d"(c[1]));
#else
    (void)a;
    (void)b;
    d[0] = c[0];
    d[1] = c[1];
#endif
}

__device__ __forceinline__ void mma_m8n8k4_fp64(
    double d[2], const double a[1], const double b[1], const double c[2]) {
    mma_m8n8k4_fp64(d, a[0], b[0], c);
}

// =============================================================================
// 4. Hopper & Blackwell mbarrier + 1D TMA Bulk Copy (SM90+, SM100+, SM120+)
// =============================================================================

__device__ __forceinline__ bool elect_one_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0u;
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "elect.sync _|p, 0xFFFFFFFF;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred));
    return pred != 0u;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ void mbarrier_init(
    uint64_t* mbar_smem, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_smem));
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;\n"
        :: "r"(mbar_addr), "r"(arrive_count)
        : "memory");
#else
    (void)mbar_smem;
    (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(
    uint64_t* mbar_smem, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_smem));
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
        :: "r"(mbar_addr), "r"(tx_bytes)
        : "memory");
#else
    (void)mbar_smem;
    (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(
    uint64_t* mbar_smem, uint32_t phase_parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_smem));
    constexpr uint32_t kSuspendTicks = 0x989680u;
    uint32_t complete = 0u;
    while (!complete) {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n"
            "selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(complete)
            : "r"(mbar_addr), "r"(phase_parity), "r"(kSuspendTicks)
            : "memory");
    }
#else
    (void)mbar_smem;
    (void)phase_parity;
#endif
}

// 1D asynchronous TMA bulk transfer from global memory to local CTA SMEM.
// Must be issued by a single elected thread; smem_dst, gmem_src, and bytes
// must be 16-byte aligned.
// Note: .shared::cta qualifier for cp.async.bulk was introduced in PTX ISA 8.6
// (CUDA 12.7+ / CUDA 12.6U2) and avoids a unicast syscall fallback on SM120.
// On CUDA 12.6 (PTX 8.5, SM90a only), .shared::cluster emits identical UBLKCP SASS.
__device__ __forceinline__ void tma_load_1d(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar_smem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_smem));
#if defined(__CUDACC_VER_MAJOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 7))
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory");
#else
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];\n"
        :: "r"(dst_addr), "l"(gmem_src), "r"(bytes), "r"(mbar_addr)
        : "memory");
#endif
#else
    (void)smem_dst;
    (void)gmem_src;
    (void)bytes;
    (void)mbar_smem;
#endif
}

// =============================================================================
// 5. Hopper sm_90a WGMMA Primitives
// =============================================================================

__device__ __forceinline__ void wgmma_fence() {
#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit_group() {
#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

// Encodes a 64-bit Hopper GMMA shared-memory matrix descriptor:
//   bits [13: 0]: start_address >> 4
//   bits [29:16]: leading_byte_offset >> 4
//   bits [45:32]: stride_byte_offset >> 4
//   bits [51:49]: matrix_base_offset (0 for swizzle-aligned SMEM base)
//   bits [63:62]: swizzle_type (0=NONE, 1=128B, 2=64B, 3=32B)
__device__ __forceinline__ uint64_t make_gmma_smem_desc(
    const void* smem_ptr,
    uint32_t stride_byte_offset,
    uint32_t leading_byte_offset,
    uint32_t swizzle_type = 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    desc |= static_cast<uint64_t>((leading_byte_offset & 0x3FFFFu) >> 4) << 16;
    desc |= static_cast<uint64_t>((stride_byte_offset & 0x3FFFFu) >> 4) << 32;
    desc |= static_cast<uint64_t>(swizzle_type & 0x3u) << 62;
    return desc;
#else
    (void)smem_ptr;
    (void)stride_byte_offset;
    (void)leading_byte_offset;
    (void)swizzle_type;
    return 0ULL;
#endif
}

template <int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_bf16_ss(
    float d[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1, %35, %36;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TransA), "n"(TransB)
        : "memory");
#else
    (void)d;
    (void)desc_a;
    (void)desc_b;
    (void)scale_d;
#endif
}

// Note: PTX ISA wgmma.mma_async for .tf32.tf32 supports K-major only and does
// NOT accept trailing transpose immediates (only scale_d, imm_scale_a, imm_scale_b).
__device__ __forceinline__ void wgmma_m64n64k8_tf32_ss(
    float d[32], uint64_t desc_a, uint64_t desc_b, int scale_d) {
#if TORCHCST_SPLIT_FOURIER_HAS_WGMMA
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d)
        : "memory");
#else
    (void)d;
    (void)desc_a;
    (void)desc_b;
    (void)scale_d;
#endif
}

// =============================================================================
// 6. Datacenter Blackwell sm_100a / sm_103a TCGen05 / TMEM Primitives (PTX 8.7+)
// =============================================================================
// Strictly compiled ONLY on sm_100a / sm_101a / sm_103a (B200 / GB200 / B300).
// Never emitted on sm_120a (workstation/GeForce Blackwell has no TMEM hardware).

// Encodes a 64-bit Blackwell UMMA/tcgen05 SMEM descriptor (version=1 at bit 46,
// 3-bit swizzle layout type at bits [63:61]: 0=NONE, 2=128B, 4=64B, 6=32B).
__device__ __forceinline__ uint64_t make_tcgen05_smem_desc(
    const void* smem_ptr,
    uint32_t stride_byte_offset,
    uint32_t leading_byte_offset,
    uint32_t swizzle_type = 0u) {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    desc |= static_cast<uint64_t>((leading_byte_offset & 0x3FFFFu) >> 4) << 16;
    desc |= static_cast<uint64_t>((stride_byte_offset & 0x3FFFFu) >> 4) << 32;
    desc |= 1ULL << 46;  // Blackwell descriptor version = 1
    desc |= static_cast<uint64_t>((swizzle_type & 0x3u) << 1) << 61;
    return desc;
#else
    (void)smem_ptr;
    (void)stride_byte_offset;
    (void)leading_byte_offset;
    (void)swizzle_type;
    return 0ULL;
#endif
}

__device__ __forceinline__ void tmem_alloc(
    uint32_t* smem_tmem_addr, int num_cols) {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    uint32_t smem_dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem_addr));
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
        :: "r"(smem_dst), "r"(num_cols)
        : "memory");
#else
    (void)smem_tmem_addr;
    (void)num_cols;
#endif
}

__device__ __forceinline__ void tmem_dealloc(
    uint32_t tmem_addr, int num_cols) {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile(
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
        :: "r"(tmem_addr), "r"(num_cols)
        : "memory");
#else
    (void)tmem_addr;
    (void)num_cols;
#endif
}

__device__ __forceinline__ void tmem_relinquish_alloc_permit() {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile(
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n"
        ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_before() {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_fence_after() {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tcgen05_commit(uint64_t* mbar_smem) {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar_smem));
    asm volatile(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
        :: "r"(mbar_addr)
        : "memory");
#else
    (void)mbar_smem;
#endif
}

__device__ __forceinline__ void tcgen05_mma_ss_bf16(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    int enable_accum) {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n"
        "}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_accum)
        : "memory");
#else
    (void)tmem_d;
    (void)desc_a;
    (void)desc_b;
    (void)idesc;
    (void)enable_accum;
#endif
}

__device__ __forceinline__ void tcgen05_mma_ss_tf32(
    uint32_t tmem_d,
    uint64_t desc_a,
    uint64_t desc_b,
    uint32_t idesc,
    int enable_accum) {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "tcgen05.mma.cta_group::1.kind::tf32 [%0], %1, %2, %3, p;\n"
        "}\n"
        :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(enable_accum)
        : "memory");
#else
    (void)tmem_d;
    (void)desc_a;
    (void)desc_b;
    (void)idesc;
    (void)enable_accum;
#endif
}

__device__ __forceinline__ void tmem_ld_32x32b_x4(float r[4], uint32_t tmem_addr) {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3])
        : "r"(tmem_addr));
#else
    (void)tmem_addr;
    r[0] = r[1] = r[2] = r[3] = 0.0f;
#endif
}

__device__ __forceinline__ void tcgen05_wait_ld() {
#if TORCHCST_SPLIT_FOURIER_HAS_TCGEN05
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
#endif
}

}  // namespace split_fourier
}  // namespace torchcst
