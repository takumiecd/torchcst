#pragma once

#ifdef RADIUS_RATIONAL_WIDE
#include <cuda_bf16.h>
#include <cstdint>
#include "channel_rational.cuh"

namespace radius_cell_mass {

// =============================================================================
// Hyper-Optimized Channel Fourier Conv2d Weight Assembly & Adjoint (v2)
//
// Replaces ~105 launches / ~90 allocations with 3 forward + 3 backward launches:
//   - Small banks (slot 0..3: P in {2, 3, 6, 12}, rank == P): ZERO owners/moments
//     HBM scratch! Exact analytic cell masses scattered/gathered directly to/from
//     L2-resident weight/dW (eliminating 84% of HBM scratch!).
//   - Wide banks (slot 4..7: tile in {8, 16, 32, 64}, P in {24, 48, 96, 192}):
//     ALWAYS rank=17, windows=3, channel_alias==identity. Single 4.25 KiB
//     __constant__ basis table serves all 4 wide banks; device-side d_active_mask
//     skips empty wide banks with ZERO CPU sync (100% CUDA Graph safe!).
//   - Compact 64-byte alignas(16) ChannelAtomGeo + 1-warp-per-atom coalesced
//     scatter and zero-spill backward parameter gradient (0 B local stack!).
//   - Direct WeightLayout (TOI, OIHW, OHWI=channels_last) + fused FP32->BF16
//     output and BF16 dW input (zero apply_tap_weights permute/copy launches!).
// =============================================================================

constexpr int CHANNEL_MAX_FOURIER_BANKS = 14;
constexpr int CHANNEL_WIDE_RANK = 17;
constexpr int CHANNEL_WIDE_PAIR = CHANNEL_WIDE_RANK * CHANNEL_WIDE_RANK;  // 289
constexpr float CHANNEL_PI_F = 3.14159265358979323846f;
constexpr float CHANNEL_HALF_SQRT3 = 0.8660254037844386f;

enum class ChannelWeightLayout : int {
    TOI = 0,   // [T, O, I] contiguous (standalone channel_fourier_weights API)
    OIHW = 1,  // [O, I, kh, kw] contiguous (NCHW F.conv2d filter)
    OHWI = 2,  // [O, I, kh, kw] ChannelsLast ([O, kh, kw, I], I-contiguous!)
};

enum class ChannelPrecisionMode : int {
    FP32_EXACT = 0,
    TF32 = 1,
    BF16 = 2,
};

// Pure-FP32 copy of profile_m8_terms (avoids double constant-table conversions).
__device__ __constant__ float kChannelProfileM8TermsF[8][8] = {
    {8.0f, 252.0f, 2520.0f, 11550.0f, 27720.0f, 36036.0f, 24024.0f, 6435.0f},
    {9.0f, 270.0f, 2475.0f, 9900.0f, 19305.0f, 18018.0f, 6435.0f, 0.0f},
    {10.0f, 275.0f, 2200.0f, 7150.0f, 10010.0f, 5005.0f, 0.0f, 0.0f},
    {11.0f, 264.0f, 1716.0f, 4004.0f, 3003.0f, 0.0f, 0.0f, 0.0f},
    {12.0f, 234.0f, 1092.0f, 1365.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {13.0f, 182.0f, 455.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {14.0f, 105.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
    {15.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
};

// Exact FP64->FP32 cell integration filter: 2 * sin(pi*k/P) / (pi*k/P)
// for slot 0..7 -> P in {2, 3, 6, 12, 24, 48, 96, 192}, k = 1..8.
__device__ __constant__ float kChannelCellFilter[8][8] = {
    {1.27323949f, 0.0f, -0.424413174f, 0.0f, 0.254647911f, 0.0f, -0.181891367f, 0.0f},          // P=2
    {1.65398669f, 0.826993346f, 0.0f, -0.413496673f, -0.330797344f, 0.0f, 0.236283809f, 0.206748337f}, // P=3
    {1.9098593f, 1.65398669f, 1.27323949f, 0.826993346f, 0.381971866f, 0.0f, -0.272837043f, -0.413496673f}, // P=6
    {1.97723186f, 1.9098593f, 1.8006326f, 1.65398669f, 1.47582591f, 1.27323949f, 1.05416143f, 0.826993346f}, // P=12
    {1.99429333f, 1.97723186f, 1.9489907f, 1.9098593f, 1.86023796f, 1.8006326f, 1.7316494f, 1.65398669f}, // P=24
    {1.99857247f, 1.99429333f, 1.98717368f, 1.97723186f, 1.96449327f, 1.9489907f, 1.93076384f, 1.9098593f}, // P=48
    {1.99964309f, 1.99857247f, 1.99678874f, 1.99429333f, 1.99108756f, 1.98717368f, 1.98255408f, 1.97723186f}, // P=96
    {1.99991071f, 1.99964309f, 1.99919689f, 1.99857247f, 1.99776971f, 1.99678874f, 1.99562991f, 1.99429333f}, // P=192
};

// Exact FP64->FP32 wide-bank real Fourier basis for tile=64 (P=192, rank=17).
// Sub-sampling row (s << b_shift) gives exact basis for tile=8 (shift=3),
// tile=16 (shift=2), tile=32 (shift=1), tile=64 (shift=0) to < 3e-8!
__device__ __constant__ float kChannelWideBasis64[64][17] = {
    {1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
    {1.0f, 0.999464571f, 0.0327190831f, 0.997858942f, 0.0654031262f, 0.99518472f, 0.0980171412f, 0.991444886f, 0.130526185f, 0.986643314f, 0.162895471f, 0.980785251f, 0.195090324f, 0.973876953f, 0.227076262f, 0.965925813f, 0.258819044f},
    {1.0f, 0.997858942f, 0.0654031262f, 0.991444886f, 0.130526185f, 0.980785251f, 0.195090324f, 0.965925813f, 0.258819044f, 0.94693011f, 0.321439475f, 0.923879504f, 0.382683426f, 0.896872759f, 0.442288697f, 0.866025388f, 0.5f},
    {1.0f, 0.99518472f, 0.0980171412f, 0.980785251f, 0.195090324f, 0.956940353f, 0.290284663f, 0.923879504f, 0.382683426f, 0.881921291f, 0.471396744f, 0.831469595f, 0.555570245f, 0.773010433f, 0.634393275f, 0.707106769f, 0.707106769f},
    {1.0f, 0.991444886f, 0.130526185f, 0.965925813f, 0.258819044f, 0.923879504f, 0.382683426f, 0.866025388f, 0.5f, 0.793353319f, 0.60876143f, 0.707106769f, 0.707106769f, 0.60876143f, 0.793353319f, 0.5f, 0.866025388f},
    {1.0f, 0.986643314f, 0.162895471f, 0.94693011f, 0.321439475f, 0.881921291f, 0.471396744f, 0.793353319f, 0.60876143f, 0.683592319f, 0.729864061f, 0.555570245f, 0.831469595f, 0.412707031f, 0.910863817f, 0.258819044f, 0.965925813f},
    {1.0f, 0.980785251f, 0.195090324f, 0.923879504f, 0.382683426f, 0.831469595f, 0.555570245f, 0.707106769f, 0.707106769f, 0.555570245f, 0.831469595f, 0.382683426f, 0.923879504f, 0.195090324f, 0.980785251f, 0.0f, 1.0f},
    {1.0f, 0.973876953f, 0.227076262f, 0.896872759f, 0.442288697f, 0.773010433f, 0.634393275f, 0.60876143f, 0.793353319f, 0.412707031f, 0.910863817f, 0.195090324f, 0.980785251f, -0.0327190831f, 0.999464571f, -0.258819044f, 0.965925813f},
    {1.0f, 0.965925813f, 0.258819044f, 0.866025388f, 0.5f, 0.707106769f, 0.707106769f, 0.5f, 0.866025388f, 0.258819044f, 0.965925813f, 0.0f, 1.0f, -0.258819044f, 0.965925813f, -0.5f, 0.866025388f},
    {1.0f, 0.956940353f, 0.290284663f, 0.831469595f, 0.555570245f, 0.634393275f, 0.773010433f, 0.382683426f, 0.923879504f, 0.0980171412f, 0.99518472f, -0.195090324f, 0.980785251f, -0.471396744f, 0.881921291f, -0.707106769f, 0.707106769f},
    {1.0f, 0.94693011f, 0.321439475f, 0.793353319f, 0.60876143f, 0.555570245f, 0.831469595f, 0.258819044f, 0.965925813f, -0.0654031262f, 0.997858942f, -0.382683426f, 0.923879504f, -0.659345806f, 0.751839817f, -0.866025388f, 0.5f},
    {1.0f, 0.935905933f, 0.35225004f, 0.751839817f, 0.659345806f, 0.471396744f, 0.881921291f, 0.130526185f, 0.991444886f, -0.227076262f, 0.973876953f, -0.555570245f, 0.831469595f, -0.812846661f, 0.582477689f, -0.965925813f, 0.258819044f},
    {1.0f, 0.923879504f, 0.382683426f, 0.707106769f, 0.707106769f, 0.382683426f, 0.923879504f, 0.0f, 1.0f, -0.382683426f, 0.923879504f, -0.707106769f, 0.707106769f, -0.923879504f, 0.382683426f, -1.0f, 0.0f},
    {1.0f, 0.910863817f, 0.412707031f, 0.659345806f, 0.751839817f, 0.290284663f, 0.956940353f, -0.130526185f, 0.991444886f, -0.528067827f, 0.849202156f, -0.831469595f, 0.555570245f, -0.986643314f, 0.162895471f, -0.965925813f, -0.258819044f},
    {1.0f, 0.896872759f, 0.442288697f, 0.60876143f, 0.793353319f, 0.195090324f, 0.980785251f, -0.258819044f, 0.965925813f, -0.659345806f, 0.751839817f, -0.923879504f, 0.382683426f, -0.997858942f, -0.0654031262f, -0.866025388f, -0.5f},
    {1.0f, 0.881921291f, 0.471396744f, 0.555570245f, 0.831469595f, 0.0980171412f, 0.99518472f, -0.382683426f, 0.923879504f, -0.773010433f, 0.634393275f, -0.980785251f, 0.195090324f, -0.956940353f, -0.290284663f, -0.707106769f, -0.707106769f},
    {1.0f, 0.866025388f, 0.5f, 0.5f, 0.866025388f, 0.0f, 1.0f, -0.5f, 0.866025388f, -0.866025388f, 0.5f, -1.0f, 0.0f, -0.866025388f, -0.5f, -0.5f, -0.866025388f},
    {1.0f, 0.849202156f, 0.528067827f, 0.442288697f, 0.896872759f, -0.0980171412f, 0.99518472f, -0.60876143f, 0.793353319f, -0.935905933f, 0.35225004f, -0.980785251f, -0.195090324f, -0.729864061f, -0.683592319f, -0.258819044f, -0.965925813f},
    {1.0f, 0.831469595f, 0.555570245f, 0.382683426f, 0.923879504f, -0.195090324f, 0.980785251f, -0.707106769f, 0.707106769f, -0.980785251f, 0.195090324f, -0.923879504f, -0.382683426f, -0.555570245f, -0.831469595f, 0.0f, -1.0f},
    {1.0f, 0.812846661f, 0.582477689f, 0.321439475f, 0.94693011f, -0.290284663f, 0.956940353f, -0.793353319f, 0.60876143f, -0.999464571f, 0.0327190831f, -0.831469595f, -0.555570245f, -0.35225004f, -0.935905933f, 0.258819044f, -0.965925813f},
    {1.0f, 0.793353319f, 0.60876143f, 0.258819044f, 0.965925813f, -0.382683426f, 0.923879504f, -0.866025388f, 0.5f, -0.991444886f, -0.130526185f, -0.707106769f, -0.707106769f, -0.130526185f, -0.991444886f, 0.5f, -0.866025388f},
    {1.0f, 0.773010433f, 0.634393275f, 0.195090324f, 0.980785251f, -0.471396744f, 0.881921291f, -0.923879504f, 0.382683426f, -0.956940353f, -0.290284663f, -0.555570245f, -0.831469595f, 0.0980171412f, -0.99518472f, 0.707106769f, -0.707106769f},
    {1.0f, 0.751839817f, 0.659345806f, 0.130526185f, 0.991444886f, -0.555570245f, 0.831469595f, -0.965925813f, 0.258819044f, -0.896872759f, -0.442288697f, -0.382683426f, -0.923879504f, 0.321439475f, -0.94693011f, 0.866025388f, -0.5f},
    {1.0f, 0.729864061f, 0.683592319f, 0.0654031262f, 0.997858942f, -0.634393275f, 0.773010433f, -0.991444886f, 0.130526185f, -0.812846661f, -0.582477689f, -0.195090324f, -0.980785251f, 0.528067827f, -0.849202156f, 0.965925813f, -0.258819044f},
    {1.0f, 0.707106769f, 0.707106769f, 0.0f, 1.0f, -0.707106769f, 0.707106769f, -1.0f, 0.0f, -0.707106769f, -0.707106769f, 0.0f, -1.0f, 0.707106769f, -0.707106769f, 1.0f, 0.0f},
    {1.0f, 0.683592319f, 0.729864061f, -0.0654031262f, 0.997858942f, -0.773010433f, 0.634393275f, -0.991444886f, -0.130526185f, -0.582477689f, -0.812846661f, 0.195090324f, -0.980785251f, 0.849202156f, -0.528067827f, 0.965925813f, 0.258819044f},
    {1.0f, 0.659345806f, 0.751839817f, -0.130526185f, 0.991444886f, -0.831469595f, 0.555570245f, -0.965925813f, -0.258819044f, -0.442288697f, -0.896872759f, 0.382683426f, -0.923879504f, 0.94693011f, -0.321439475f, 0.866025388f, 0.5f},
    {1.0f, 0.634393275f, 0.773010433f, -0.195090324f, 0.980785251f, -0.881921291f, 0.471396744f, -0.923879504f, -0.382683426f, -0.290284663f, -0.956940353f, 0.555570245f, -0.831469595f, 0.99518472f, -0.0980171412f, 0.707106769f, 0.707106769f},
    {1.0f, 0.60876143f, 0.793353319f, -0.258819044f, 0.965925813f, -0.923879504f, 0.382683426f, -0.866025388f, -0.5f, -0.130526185f, -0.991444886f, 0.707106769f, -0.707106769f, 0.991444886f, 0.130526185f, 0.5f, 0.866025388f},
    {1.0f, 0.582477689f, 0.812846661f, -0.321439475f, 0.94693011f, -0.956940353f, 0.290284663f, -0.793353319f, -0.60876143f, 0.0327190831f, -0.999464571f, 0.831469595f, -0.555570245f, 0.935905933f, 0.35225004f, 0.258819044f, 0.965925813f},
    {1.0f, 0.555570245f, 0.831469595f, -0.382683426f, 0.923879504f, -0.980785251f, 0.195090324f, -0.707106769f, -0.707106769f, 0.195090324f, -0.980785251f, 0.923879504f, -0.382683426f, 0.831469595f, 0.555570245f, 0.0f, 1.0f},
    {1.0f, 0.528067827f, 0.849202156f, -0.442288697f, 0.896872759f, -0.99518472f, 0.0980171412f, -0.60876143f, -0.793353319f, 0.35225004f, -0.935905933f, 0.980785251f, -0.195090324f, 0.683592319f, 0.729864061f, -0.258819044f, 0.965925813f},
    {1.0f, 0.5f, 0.866025388f, -0.5f, 0.866025388f, -1.0f, 0.0f, -0.5f, -0.866025388f, 0.5f, -0.866025388f, 1.0f, 0.0f, 0.5f, 0.866025388f, -0.5f, 0.866025388f},
    {1.0f, 0.471396744f, 0.881921291f, -0.555570245f, 0.831469595f, -0.99518472f, -0.0980171412f, -0.382683426f, -0.923879504f, 0.634393275f, -0.773010433f, 0.980785251f, 0.195090324f, 0.290284663f, 0.956940353f, -0.707106769f, 0.707106769f},
    {1.0f, 0.442288697f, 0.896872759f, -0.60876143f, 0.793353319f, -0.980785251f, -0.195090324f, -0.258819044f, -0.965925813f, 0.751839817f, -0.659345806f, 0.923879504f, 0.382683426f, 0.0654031262f, 0.997858942f, -0.866025388f, 0.5f},
    {1.0f, 0.412707031f, 0.910863817f, -0.659345806f, 0.751839817f, -0.956940353f, -0.290284663f, -0.130526185f, -0.991444886f, 0.849202156f, -0.528067827f, 0.831469595f, 0.555570245f, -0.162895471f, 0.986643314f, -0.965925813f, 0.258819044f},
    {1.0f, 0.382683426f, 0.923879504f, -0.707106769f, 0.707106769f, -0.923879504f, -0.382683426f, 0.0f, -1.0f, 0.923879504f, -0.382683426f, 0.707106769f, 0.707106769f, -0.382683426f, 0.923879504f, -1.0f, 0.0f},
    {1.0f, 0.35225004f, 0.935905933f, -0.751839817f, 0.659345806f, -0.881921291f, -0.471396744f, 0.130526185f, -0.991444886f, 0.973876953f, -0.227076262f, 0.555570245f, 0.831469595f, -0.582477689f, 0.812846661f, -0.965925813f, -0.258819044f},
    {1.0f, 0.321439475f, 0.94693011f, -0.793353319f, 0.60876143f, -0.831469595f, -0.555570245f, 0.258819044f, -0.965925813f, 0.997858942f, -0.0654031262f, 0.382683426f, 0.923879504f, -0.751839817f, 0.659345806f, -0.866025388f, -0.5f},
    {1.0f, 0.290284663f, 0.956940353f, -0.831469595f, 0.555570245f, -0.773010433f, -0.634393275f, 0.382683426f, -0.923879504f, 0.99518472f, 0.0980171412f, 0.195090324f, 0.980785251f, -0.881921291f, 0.471396744f, -0.707106769f, -0.707106769f},
    {1.0f, 0.258819044f, 0.965925813f, -0.866025388f, 0.5f, -0.707106769f, -0.707106769f, 0.5f, -0.866025388f, 0.965925813f, 0.258819044f, 0.0f, 1.0f, -0.965925813f, 0.258819044f, -0.5f, -0.866025388f},
    {1.0f, 0.227076262f, 0.973876953f, -0.896872759f, 0.442288697f, -0.634393275f, -0.773010433f, 0.60876143f, -0.793353319f, 0.910863817f, 0.412707031f, -0.195090324f, 0.980785251f, -0.999464571f, 0.0327190831f, -0.258819044f, -0.965925813f},
    {1.0f, 0.195090324f, 0.980785251f, -0.923879504f, 0.382683426f, -0.555570245f, -0.831469595f, 0.707106769f, -0.707106769f, 0.831469595f, 0.555570245f, -0.382683426f, 0.923879504f, -0.980785251f, -0.195090324f, 0.0f, -1.0f},
    {1.0f, 0.162895471f, 0.986643314f, -0.94693011f, 0.321439475f, -0.471396744f, -0.881921291f, 0.793353319f, -0.60876143f, 0.729864061f, 0.683592319f, -0.555570245f, 0.831469595f, -0.910863817f, -0.412707031f, 0.258819044f, -0.965925813f},
    {1.0f, 0.130526185f, 0.991444886f, -0.965925813f, 0.258819044f, -0.382683426f, -0.923879504f, 0.866025388f, -0.5f, 0.60876143f, 0.793353319f, -0.707106769f, 0.707106769f, -0.793353319f, -0.60876143f, 0.5f, -0.866025388f},
    {1.0f, 0.0980171412f, 0.99518472f, -0.980785251f, 0.195090324f, -0.290284663f, -0.956940353f, 0.923879504f, -0.382683426f, 0.471396744f, 0.881921291f, -0.831469595f, 0.555570245f, -0.634393275f, -0.773010433f, 0.707106769f, -0.707106769f},
    {1.0f, 0.0654031262f, 0.997858942f, -0.991444886f, 0.130526185f, -0.195090324f, -0.980785251f, 0.965925813f, -0.258819044f, 0.321439475f, 0.94693011f, -0.923879504f, 0.382683426f, -0.442288697f, -0.896872759f, 0.866025388f, -0.5f},
    {1.0f, 0.0327190831f, 0.999464571f, -0.997858942f, 0.0654031262f, -0.0980171412f, -0.99518472f, 0.991444886f, -0.130526185f, 0.162895471f, 0.986643314f, -0.980785251f, 0.195090324f, -0.227076262f, -0.973876953f, 0.965925813f, -0.258819044f},
    {1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, -1.0f, 1.0f, 0.0f},
    {1.0f, -0.0327190831f, 0.999464571f, -0.997858942f, -0.0654031262f, 0.0980171412f, -0.99518472f, 0.991444886f, 0.130526185f, -0.162895471f, 0.986643314f, -0.980785251f, -0.195090324f, 0.227076262f, -0.973876953f, 0.965925813f, 0.258819044f},
    {1.0f, -0.0654031262f, 0.997858942f, -0.991444886f, -0.130526185f, 0.195090324f, -0.980785251f, 0.965925813f, 0.258819044f, -0.321439475f, 0.94693011f, -0.923879504f, -0.382683426f, 0.442288697f, -0.896872759f, 0.866025388f, 0.5f},
    {1.0f, -0.0980171412f, 0.99518472f, -0.980785251f, -0.195090324f, 0.290284663f, -0.956940353f, 0.923879504f, 0.382683426f, -0.471396744f, 0.881921291f, -0.831469595f, -0.555570245f, 0.634393275f, -0.773010433f, 0.707106769f, 0.707106769f},
    {1.0f, -0.130526185f, 0.991444886f, -0.965925813f, -0.258819044f, 0.382683426f, -0.923879504f, 0.866025388f, 0.5f, -0.60876143f, 0.793353319f, -0.707106769f, -0.707106769f, 0.793353319f, -0.60876143f, 0.5f, 0.866025388f},
    {1.0f, -0.162895471f, 0.986643314f, -0.94693011f, -0.321439475f, 0.471396744f, -0.881921291f, 0.793353319f, 0.60876143f, -0.729864061f, 0.683592319f, -0.555570245f, -0.831469595f, 0.910863817f, -0.412707031f, 0.258819044f, 0.965925813f},
    {1.0f, -0.195090324f, 0.980785251f, -0.923879504f, -0.382683426f, 0.555570245f, -0.831469595f, 0.707106769f, 0.707106769f, -0.831469595f, 0.555570245f, -0.382683426f, -0.923879504f, 0.980785251f, -0.195090324f, 0.0f, 1.0f},
    {1.0f, -0.227076262f, 0.973876953f, -0.896872759f, -0.442288697f, 0.634393275f, -0.773010433f, 0.60876143f, 0.793353319f, -0.910863817f, 0.412707031f, -0.195090324f, -0.980785251f, 0.999464571f, 0.0327190831f, -0.258819044f, 0.965925813f},
    {1.0f, -0.258819044f, 0.965925813f, -0.866025388f, -0.5f, 0.707106769f, -0.707106769f, 0.5f, 0.866025388f, -0.965925813f, 0.258819044f, 0.0f, -1.0f, 0.965925813f, 0.258819044f, -0.5f, 0.866025388f},
    {1.0f, -0.290284663f, 0.956940353f, -0.831469595f, -0.555570245f, 0.773010433f, -0.634393275f, 0.382683426f, 0.923879504f, -0.99518472f, 0.0980171412f, 0.195090324f, -0.980785251f, 0.881921291f, 0.471396744f, -0.707106769f, 0.707106769f},
    {1.0f, -0.321439475f, 0.94693011f, -0.793353319f, -0.60876143f, 0.831469595f, -0.555570245f, 0.258819044f, 0.965925813f, -0.997858942f, -0.0654031262f, 0.382683426f, -0.923879504f, 0.751839817f, 0.659345806f, -0.866025388f, 0.5f},
    {1.0f, -0.35225004f, 0.935905933f, -0.751839817f, -0.659345806f, 0.881921291f, -0.471396744f, 0.130526185f, 0.991444886f, -0.973876953f, -0.227076262f, 0.555570245f, -0.831469595f, 0.582477689f, 0.812846661f, -0.965925813f, 0.258819044f},
    {1.0f, -0.382683426f, 0.923879504f, -0.707106769f, -0.707106769f, 0.923879504f, -0.382683426f, 0.0f, 1.0f, -0.923879504f, -0.382683426f, 0.707106769f, -0.707106769f, 0.382683426f, 0.923879504f, -1.0f, 0.0f},
    {1.0f, -0.412707031f, 0.910863817f, -0.659345806f, -0.751839817f, 0.956940353f, -0.290284663f, -0.130526185f, 0.991444886f, -0.849202156f, -0.528067827f, 0.831469595f, -0.555570245f, 0.162895471f, 0.986643314f, -0.965925813f, -0.258819044f},
    {1.0f, -0.442288697f, 0.896872759f, -0.60876143f, -0.793353319f, 0.980785251f, -0.195090324f, -0.258819044f, 0.965925813f, -0.751839817f, -0.659345806f, 0.923879504f, -0.382683426f, -0.0654031262f, 0.997858942f, -0.866025388f, -0.5f},
    {1.0f, -0.471396744f, 0.881921291f, -0.555570245f, -0.831469595f, 0.99518472f, -0.0980171412f, -0.382683426f, 0.923879504f, -0.634393275f, -0.773010433f, 0.980785251f, -0.195090324f, -0.290284663f, 0.956940353f, -0.707106769f, -0.707106769f},
};

struct alignas(16) ChannelAtomGeo {
    float c_filt[9];  // cell-integrated profile coeffs c[0..8]
    float delta_i;    // wrapped_i - first_tile_i * tile_sites
    float delta_o;    // wrapped_o - first_tile_o * tile_sites
    float amp;        // physical amplitude
    float radius;     // physical radius
    float jac_a;      // rational dR/da (0 when physical input)
    float jac_q;      // rational dR/dq (0 when physical input)
    uint32_t meta;    // tile_i(7b) | (tile_o(7b)<<7) | (slot(4b)<<14) | (tap(4b)<<18)
};
static_assert(sizeof(ChannelAtomGeo) == 64, "ChannelAtomGeo must be 64 bytes");

struct ChannelWideBankDesc {
    int tile;          // 8, 16, 32, 64
    int b_shift;       // 3, 2, 1, 0
    int ni_t;          // ni / tile
    int no_t;          // no / tile
    int tile_offset;   // prefix sum of taps * ni_t * no_t
    int owner_offset;  // prefix sum of taps * ni_t * no_t * 289
    int slot;          // 4, 5, 6, 7
};

struct ChannelWidePlan {
    ChannelWideBankDesc banks[4];
    int slot_to_owner_offset[4];  // -1 if wide slot (4+w) is excluded
    int slot_to_tile_offset[4];   // -1 if wide slot (4+w) is excluded
    int count;                    // 0..4 active wide banks
    int total_tiles;
    int total_owner_floats;
};

inline bool channel_fourier_sites(int sites) {
    return sites == 16 || sites == 32 || sites == 64 || sites == 96 || sites == 128;
}

inline void check_channel_fourier_chart(int ni, int no, int radius_cap) {
    TORCH_CHECK(channel_fourier_sites(ni) && channel_fourier_sites(no),
        "expected 16, 32, 64, 96 or 128 sites per channel axis");
    TORCH_CHECK(radius_cap > 0 && (radius_cap & (radius_cap - 1)) == 0 &&
        radius_cap <= std::min(ni, no) / 2 && ni % radius_cap == 0 && no % radius_cap == 0,
        "expected a dyadic radius cap dividing both channel tori and at most their half-period");
}

inline void check_channel_atoms_relaxed(const Tensor &p, bool require_ieee_fp32) {
    TORCH_CHECK(p.is_cuda() && p.is_contiguous() && p.scalar_type() == torch::kFloat &&
        p.dim() == 3 && (p.size(0) == 1 || p.size(0) == 9) &&
        p.size(1) > 0 && p.size(1) <= SHARED_MAX_ATOMS && p.size(2) == 4,
        "expected contiguous CUDA FP32 [1 or 9, 1..4096, 4] channel Atoms");
    if (require_ieee_fp32) {
        TORCH_CHECK(!at::globalContext().allowTF32CuBLAS(),
            "channel weights require IEEE FP32 matmul");
    }
}

inline ChannelWidePlan build_channel_wide_plan(
    int ni, int no, int taps, int radius_cap, int host_slot_mask) {
    ChannelWidePlan plan{};
    for (int w = 0; w < 4; ++w) {
        plan.slot_to_owner_offset[w] = -1;
        plan.slot_to_tile_offset[w] = -1;
    }
    for (int w = 0; w < 4; ++w) {
        int tile = 8 << w;
        int slot = 4 + w;
        if (tile > radius_cap) break;
        if (!(host_slot_mask & (1 << slot))) continue;
        int ni_t = ni / tile;
        int no_t = no / tile;
        int tiles = taps * ni_t * no_t;
        ChannelWideBankDesc desc{};
        desc.tile = tile;
        desc.b_shift = 3 - w;
        desc.ni_t = ni_t;
        desc.no_t = no_t;
        desc.tile_offset = plan.total_tiles;
        desc.owner_offset = plan.total_owner_floats;
        desc.slot = slot;
        plan.banks[plan.count++] = desc;
        plan.slot_to_tile_offset[w] = desc.tile_offset;
        plan.slot_to_owner_offset[w] = desc.owner_offset;
        plan.total_tiles += tiles;
        plan.total_owner_floats += tiles * CHANNEL_WIDE_PAIR;
    }
    return plan;
}

// =============================================================================
// Device helpers: weight layout addressing, pure-FP32 profile_m8, 2D folding
// =============================================================================

template <ChannelWeightLayout Layout>
__device__ __forceinline__ int64_t channel_weight_index(
    int tap, int o, int i, int T, int no, int ni) {
    if constexpr (Layout == ChannelWeightLayout::TOI) {
        return (int64_t(tap) * no + o) * ni + i;
    } else if constexpr (Layout == ChannelWeightLayout::OIHW) {
        return (int64_t(o) * ni + i) * T + tap;
    } else {
        return (int64_t(o) * T + tap) * ni + i;
    }
}

template <typename InT>
__device__ __forceinline__ float channel_load_f32(const InT *ptr, int64_t idx) {
    if constexpr (std::is_same<InT, float>::value) {
        return __ldg(ptr + idx);
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return __bfloat162float(__ldg(ptr + idx));
#else
        return 0.0f;
#endif
    }
}

__device__ __forceinline__ int channel_slot_tile_sites(int slot) {
    return (slot <= 1) ? 1 : (1 << (slot - 1));
}

__device__ __forceinline__ int channel_slot_period(int slot) {
    return (slot == 0) ? 2 : (3 * channel_slot_tile_sites(slot));
}

// Force-inlined pure-FP32 M8 profile values multiplied by kChannelCellFilter[slot].
__device__ __forceinline__ void channel_profile_values_m8_f(
    float R, float P, int slot, float *c_filt) {
    const float inv_p = 1.0f / P;
    const float cb = cosf(CHANNEL_PI_F * (R * inv_p));
    const float z = cb * cb;
    const float u = 1.0f - z;
    float zp[9], up[9];
    zp[0] = 1.0f;
    up[0] = 1.0f;
    #pragma unroll
    for (int j = 1; j <= 8; ++j) {
        zp[j] = zp[j - 1] * z;
        up[j] = up[j - 1] * u;
    }
    float zero = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int degree = 8 - k;
        float raw = (k == 0) ? (0.5f * zp[8]) : 0.0f;
        float value = 0.0f;
        #pragma unroll
        for (int j = 1; j <= degree; ++j) {
            value = fmaf(kChannelProfileM8TermsF[k][j - 1], zp[degree - j] * up[j], value);
        }
        raw = fmaf(4.0f / float(8 + k), value, raw);
        if (k == 0) {
            zero = raw;
            c_filt[0] = inv_p;
        } else {
            c_filt[k] = ((raw / zero) * inv_p) * kChannelCellFilter[slot][k - 1];
        }
    }
    c_filt[8] = ((0.25f / zero) * inv_p) * kChannelCellFilter[slot][7];
}

// Force-inlined pure-FP32 M8 profile values + radius derivatives, pre-multiplied by cell filter.
__device__ __forceinline__ void channel_profile_coeffs_m8_f(
    float R, float P, int slot, float *c_filt, float *dr_filt) {
    const float inv_p = 1.0f / P;
    const float angle = CHANNEL_PI_F * (R * inv_p);
    float sb, cb;
    sincosf(angle, &sb, &cb);
    const float z = cb * cb;
    const float u = 1.0f - z;
    const float dz_inv_p = -(2.0f * CHANNEL_PI_F * inv_p * inv_p) * cb * sb;
    float zp[9], up[9];
    zp[0] = 1.0f;
    up[0] = 1.0f;
    #pragma unroll
    for (int j = 1; j <= 8; ++j) {
        zp[j] = zp[j - 1] * z;
        up[j] = up[j - 1] * u;
    }
    float zero = 0.0f, dzero = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int degree = 8 - k;
        float raw = (k == 0) ? (0.5f * zp[8]) : 0.0f;
        float draw = (k == 0) ? (4.0f * zp[7]) : 0.0f;
        float value = 0.0f, slope = 0.0f;
        #pragma unroll
        for (int j = 1; j <= degree; ++j) {
            const int power = degree - j;
            const float coeff = kChannelProfileM8TermsF[k][j - 1];
            value = fmaf(coeff, zp[power] * up[j], value);
            const float dterm = (power ? (float(power) * zp[power - 1] * up[j]) : 0.0f) -
                                float(j) * zp[power] * up[j - 1];
            slope = fmaf(coeff, dterm, slope);
        }
        const float factor = 4.0f / float(8 + k);
        raw = fmaf(factor, value, raw);
        draw = fmaf(factor, slope, draw);
        if (k == 0) {
            zero = raw;
            dzero = draw;
            c_filt[0] = inv_p;
            dr_filt[0] = 0.0f;
        } else {
            const float filt = kChannelCellFilter[slot][k - 1];
            const float inv_zero = 1.0f / zero;
            c_filt[k] = ((raw * inv_zero) * inv_p) * filt;
            dr_filt[k] = (((draw - raw * (dzero * inv_zero)) * inv_zero) * dz_inv_p) * filt;
        }
    }
    const float inv_zero = 1.0f / zero;
    const float filt8 = kChannelCellFilter[slot][7];
    c_filt[8] = ((0.25f * inv_zero) * inv_p) * filt8;
    dr_filt[8] = (((-0.25f * (dzero * inv_zero)) * inv_zero) * dz_inv_p) * filt8;
}

// Fold 3 input-axis neighbors for fixed (mi, mo) in a 3-window wide bank (rank=17).
// Transpose == true:  forward  (owner -> target, i_src = i_t - pi, cos +s3/2*sin for turn=1)
// Transpose == false: backward (target -> owner, i_src = i_t + pi, cos -s3/2*sin for turn=1)
template <bool Transpose>
__device__ __forceinline__ float channel_fold_i_elem(
    const float * __restrict__ src_row_base,  // bank_base + (tap * no_t + o_src) * ni_t * 289
    int i_t,
    int ni_t,
    int mi,
    int mo) {
    const int hi = (mi + 1) >> 1;
    const bool sine_i = (mi != 0) && ((mi & 1) == 0);
    const int mi_comp = sine_i ? (mi - 1) : (mi + 1);

    float sum = __ldg(src_row_base + int64_t(i_t) * CHANNEL_WIDE_PAIR + mi * CHANNEL_WIDE_RANK + mo);
    #pragma unroll
    for (int pi = 1; pi < 3; ++pi) {
        int i_src = Transpose ? (i_t - pi) : (i_t + pi);
        if constexpr (Transpose) {
            if (i_src < 0) i_src += ni_t;
        } else {
            if (i_src >= ni_t) i_src -= ni_t;
        }
        const float *tile = src_row_base + int64_t(i_src) * CHANNEL_WIDE_PAIR;
        const int turn = (hi * pi) % 3;
        const float v = __ldg(tile + mi * CHANNEL_WIDE_RANK + mo);
        if (turn == 0) {
            sum += v;
        } else {
            float phase = (turn == 1) ? CHANNEL_HALF_SQRT3 : -CHANNEL_HALF_SQRT3;
            if ((!sine_i) != Transpose) phase = -phase;
            const float vc = __ldg(tile + mi_comp * CHANNEL_WIDE_RANK + mo);
            sum = fmaf(-0.5f, v, fmaf(phase, vc, sum));
        }
    }
    return sum;
}

// Compute 2D folded value(s) for pair (mi, ho):
//   ho == 0 -> writes out_c (mo = 0), out_s unused
//   ho in 1..8 -> writes out_c (mo = 2*ho - 1) and out_s (mo = 2*ho)
template <bool Transpose>
__device__ __forceinline__ void channel_fold_2d_pair(
    const float * __restrict__ bank_tap_base,  // bank_base + tap * no_t * ni_t * 289
    int o_t,
    int i_t,
    int no_t,
    int ni_t,
    int mi,
    int ho,
    float &out_c,
    float &out_s) {
    const int64_t row_stride = int64_t(ni_t) * CHANNEL_WIDE_PAIR;
    if (ho == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int po = 0; po < 3; ++po) {
            int o_src = Transpose ? (o_t - po) : (o_t + po);
            if constexpr (Transpose) {
                if (o_src < 0) o_src += no_t;
            } else {
                if (o_src >= no_t) o_src -= no_t;
            }
            acc += channel_fold_i_elem<Transpose>(
                bank_tap_base + o_src * row_stride, i_t, ni_t, mi, 0);
        }
        out_c = acc;
        out_s = 0.0f;
        return;
    }

    const int mo_c = 2 * ho - 1;
    const int mo_s = 2 * ho;
    float acc_c = channel_fold_i_elem<Transpose>(
        bank_tap_base + o_t * row_stride, i_t, ni_t, mi, mo_c);
    float acc_s = channel_fold_i_elem<Transpose>(
        bank_tap_base + o_t * row_stride, i_t, ni_t, mi, mo_s);

    #pragma unroll
    for (int po = 1; po < 3; ++po) {
        int o_src = Transpose ? (o_t - po) : (o_t + po);
        if constexpr (Transpose) {
            if (o_src < 0) o_src += no_t;
        } else {
            if (o_src >= no_t) o_src -= no_t;
        }
        const float *row_ptr = bank_tap_base + o_src * row_stride;
        const float fc = channel_fold_i_elem<Transpose>(row_ptr, i_t, ni_t, mi, mo_c);
        const float fs = channel_fold_i_elem<Transpose>(row_ptr, i_t, ni_t, mi, mo_s);
        const int turn = (ho * po) % 3;
        if (turn == 0) {
            acc_c += fc;
            acc_s += fs;
        } else {
            // For Transpose==true:  turn==1 -> (+s3/2 for cos, -s3/2 for sin)
            // For Transpose==false: turn==1 -> (-s3/2 for cos, +s3/2 for sin)
            float sgn = (turn == 1) ? CHANNEL_HALF_SQRT3 : -CHANNEL_HALF_SQRT3;
            if constexpr (!Transpose) sgn = -sgn;
            acc_c = fmaf(-0.5f, fc, fmaf(sgn, fs, acc_c));
            acc_s = fmaf(-0.5f, fs, fmaf(-sgn, fc, acc_s));
        }
    }
    out_c = acc_c;
    out_s = acc_s;
}

// =============================================================================
// Kernel F1: Fused Rational Decode + Geometry + Device Active Mask (1 launch)
// =============================================================================

template <bool DecodeRational>
__global__ void channel_rational_geometry_kernel(
    const float * __restrict__ rows,
    ChannelAtomGeo * __restrict__ geo,
    int * __restrict__ d_active_mask,
    int atoms,
    int tap_atoms,
    int ni,
    int no,
    int radius_cap,
    double low,
    double birth_minus_low,
    double high,
    double log_high,
    double amplitude_max,
    float encoded_low) {
    const int atom = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned lane_bit = 0u;
    if (atom < atoms) {
        const float *p4 = rows + int64_t(atom) * 4;
        float amp = 0.0f, r = 0.0f, co = 0.0f, ci = 0.0f, ja = 0.0f, jq = 0.0f;
        bool ok = true;
        if constexpr (DecodeRational) {
            ok = channel_decode_rational_atom(
                p4, low, birth_minus_low, high, log_high, amplitude_max, encoded_low,
                amp, r, co, ci, ja, jq);
        } else {
            amp = p4[0];
            r = p4[1];
            co = p4[2];
            ci = p4[3];
            ok = (r > 0.0f) && (r <= float(radius_cap)) &&
                 isfinite(amp) && isfinite(r) && isfinite(co) && isfinite(ci);
            CUDA_KERNEL_ASSERT_MSG(ok, "invalid capped radius Atom");
        }
        if (ok) {
            // Exact match to signal_classify<float> on dyadic spacing=1 origin=0 channel axis.
            int tile = 1;
            while (tile < radius_cap && r > float(tile)) tile <<= 1;
            const int count = int(ceilf(2.0f * r / float(tile))) + 1;
            const int slot = (count == 2) ? 0 : __ffs(tile);
            const int period = count * tile;

            const float mu_i = fmodf(ci, float(ni));
            const float mu_o = fmodf(co, float(no));
            const float inv_tile = 1.0f / float(tile);
            const float half_shift = 0.5f * float(count - 1);
            const int first_i = int(floorf((mu_i + 0.5f) * inv_tile - half_shift));
            const int first_o = int(floorf((mu_o + 0.5f) * inv_tile - half_shift));
            const int tile_i = positive_mod(first_i, ni / tile);
            const int tile_o = positive_mod(first_o, no / tile);
            const int tap = atom / tap_atoms;

            ChannelAtomGeo rec{};
            channel_profile_values_m8_f(r, float(period), slot, rec.c_filt);
            rec.delta_i = mu_i - float(first_i * tile);
            rec.delta_o = mu_o - float(first_o * tile);
            rec.amp = amp;
            rec.radius = r;
            rec.jac_a = ja;
            rec.jac_q = jq;
            rec.meta = uint32_t(tile_i) | (uint32_t(tile_o) << 7) |
                       (uint32_t(slot) << 14) | (uint32_t(tap) << 18);
            geo[atom] = rec;
            lane_bit = 1u << slot;
        }
    }
    // Warp-aggregated active-bank bitmask update (1 atomicOr per warp!).
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lane_bit |= __shfl_xor_sync(0xffffffffu, lane_bit, off);
    }
    if ((threadIdx.x & 31) == 0 && lane_bit != 0u) {
        atomicOr(d_active_mask, int(lane_bit));
    }
}

// Build 32-bit sort keys when sort_owners == true (wide owners first, small banks grouped by tap/slot).
__global__ void channel_build_sort_keys_kernel(
    const ChannelAtomGeo * __restrict__ geo,
    int32_t * __restrict__ keys,
    int atoms,
    int ni,
    int no,
    ChannelWidePlan wide_plan) {
    const int atom = blockIdx.x * blockDim.x + threadIdx.x;
    if (atom >= atoms) return;
    const uint32_t meta = __ldg(&geo[atom].meta);
    const int tile_i = int(meta & 0x7Fu);
    const int tile_o = int((meta >> 7) & 0x7Fu);
    const int slot = int((meta >> 14) & 0xFu);
    const int tap = int((meta >> 18) & 0xFu);
    if (slot >= 4) {
        const int w = slot - 4;
        const int tile = 8 << w;
        const int ni_t = ni / tile;
        const int no_t = no / tile;
        const int t_off = wide_plan.slot_to_tile_offset[w];
        keys[atom] = t_off + (tap * no_t + tile_o) * ni_t + tile_i;
    } else {
        keys[atom] = wide_plan.total_tiles + tap * 4 + slot;
    }
}

// =============================================================================
// Kernel F2: 1-Warp-Per-Atom Fused Small-Direct + Wide-Owner Scatter (1 launch)
// =============================================================================

template <ChannelWeightLayout Layout>
__global__ __launch_bounds__(128, 8) void channel_atoms_fused_scatter_kernel(
    const ChannelAtomGeo * __restrict__ geo,
    const int64_t * __restrict__ order,
    float * __restrict__ weight_f32,
    float * __restrict__ owners_wide,
    int atoms,
    int T,
    int ni,
    int no,
    ChannelWidePlan wide_plan) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int pos = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (pos >= atoms) return;

    const int atom = order ? static_cast<int>(order[pos]) : pos;
    // Single 64-byte coalesced L1 load of ChannelAtomGeo across lanes 0..15!
    const float *raw = reinterpret_cast<const float *>(geo + atom);
    const float g_val = (lane < 16) ? __ldg(raw + lane) : 0.0f;

    const float delta_i = __shfl_sync(0xffffffffu, g_val, 9);
    const float delta_o = __shfl_sync(0xffffffffu, g_val, 10);
    const float amp = __shfl_sync(0xffffffffu, g_val, 11);
    const uint32_t meta = __float_as_uint(__shfl_sync(0xffffffffu, g_val, 15));
    if (amp == 0.0f) return;

    const int tile_i = int(meta & 0x7Fu);
    const int tile_o = int((meta >> 7) & 0x7Fu);
    const int slot = int((meta >> 14) & 0xFu);
    const int tap = int((meta >> 18) & 0xFu);

    if (slot < 4) {
        // Small bank (P in {2, 3, 6, 12}): ZERO owners scratch, direct site scatter!
        const int tile_sites = channel_slot_tile_sites(slot);
        const int P = channel_slot_period(slot);
        const float omega = (2.0f * CHANNEL_PI_F) / float(P);

        float cf[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            cf[k] = __shfl_sync(0xffffffffu, g_val, k);
        }

        float mi_val = 0.0f, mo_val = 0.0f;
        int col_i = 0, row_o = 0;
        if (lane < P) {
            float s1i, c1i, s1o, c1o;
            sincosf(omega * (delta_i - float(lane)), &s1i, &c1i);
            sincosf(omega * (delta_o - float(lane)), &s1o, &c1o);
            float cpi = 1.0f, spi = 0.0f;
            float cpo = 1.0f, spo = 0.0f;
            mi_val = cf[0];
            mo_val = cf[0];
            #pragma unroll
            for (int k = 1; k <= 8; ++k) {
                const float nci = fmaf(cpi, c1i, -spi * s1i);
                const float nsi = fmaf(spi, c1i, cpi * s1i);
                cpi = nci;
                spi = nsi;
                mi_val = fmaf(cf[k], cpi, mi_val);

                const float nco = fmaf(cpo, c1o, -spo * s1o);
                const float nso = fmaf(spo, c1o, cpo * s1o);
                cpo = nco;
                spo = nso;
                mo_val = fmaf(cf[k], cpo, mo_val);
            }
            mo_val *= amp;
            col_i = tile_i * tile_sites + lane;
            if (col_i >= ni) col_i -= ni;
            row_o = tile_o * tile_sites + lane;
            if (row_o >= no) row_o -= no;
        }

        for (int o_idx = 0; o_idx < P; ++o_idx) {
            const float mo_cur = __shfl_sync(0xffffffffu, mo_val, o_idx);
            const int r_o = __shfl_sync(0xffffffffu, row_o, o_idx);
            if (lane < P) {
                atomicAdd(
                    weight_f32 + channel_weight_index<Layout>(tap, r_o, col_i, T, no, ni),
                    mo_cur * mi_val);
            }
        }
    } else {
        // Wide bank (slot 4..7, rank == 17, channel_alias == identity):
        // Parallel 17-lane series evaluation + coalesced 17-wide owner atomicAdd!
        const int w = slot - 4;
        const int owner_base = wide_plan.slot_to_owner_offset[w];
        if (owner_base < 0) return;
        const int tile = 8 << w;
        const int ni_t = ni / tile;
        const int no_t = no / tile;
        const float omega = (2.0f * CHANNEL_PI_F) / float(3 * tile);

        const int h = (lane + 1) >> 1;  // 0 for lane 0; 1..8 for lanes 1..16
        const float cf_h = __shfl_sync(0xffffffffu, g_val, (lane < 17) ? h : 0);

        float si_lane = 0.0f, so_lane = 0.0f;
        if (lane == 0) {
            si_lane = amp * cf_h;
            so_lane = cf_h;
        } else if (lane < 17) {
            const bool is_sin = ((lane & 1) == 0);
            float sn_i, cs_i, sn_o, cs_o;
            sincosf((omega * float(h)) * delta_i, &sn_i, &cs_i);
            sincosf((omega * float(h)) * delta_o, &sn_o, &cs_o);
            si_lane = (amp * cf_h) * (is_sin ? sn_i : cs_i);
            so_lane = cf_h * (is_sin ? sn_o : cs_o);
        }

        float *dst = owners_wide + owner_base +
                     int64_t((tap * no_t + tile_o) * ni_t + tile_i) * CHANNEL_WIDE_PAIR;
        #pragma unroll
        for (int mi = 0; mi < CHANNEL_WIDE_RANK; ++mi) {
            const float si_cur = __shfl_sync(0xffffffffu, si_lane, mi);
            if (lane < CHANNEL_WIDE_RANK) {
                atomicAdd(dst + mi * CHANNEL_WIDE_RANK + lane, si_cur * so_lane);
            }
        }
    }
}

// =============================================================================
// Kernel F3: Fused Multi-Bank Wide Fold + Basis Expand -> Target Layout (1 launch)
// =============================================================================

template <ChannelWeightLayout Layout, typename OutT>
__global__ __launch_bounds__(128, 8) void channel_wide_expand_fused_kernel(
    const float * __restrict__ owners_wide,
    const int * __restrict__ d_active_mask,
    float * __restrict__ weight_f32,
    OutT * __restrict__ weight_out,
    int T,
    int ni,
    int no,
    ChannelWidePlan wide_plan) {
    __shared__ float s_M[CHANNEL_WIDE_RANK][CHANNEL_WIDE_RANK + 1];  // 1224 B
    __shared__ float s_T[8][CHANNEL_WIDE_RANK + 1];                  //  576 B

    const int tid = static_cast<int>(threadIdx.x);
    const int nb_i = ni >> 3;
    const int nb_o = no >> 3;
    const int blk = static_cast<int>(blockIdx.x);
    const int i_blk = blk % nb_i;
    const int o_blk = (blk / nb_i) % nb_o;
    const int tap = blk / (nb_i * nb_o);

    const int active_mask = __ldg(d_active_mask);
    float acc = 0.0f;

    for (int bi = 0; bi < wide_plan.count; ++bi) {
        const ChannelWideBankDesc d = wide_plan.banks[bi];
        if (!(active_mask & (1 << d.slot))) continue;

        const int o_px = o_blk << 3;
        const int i_px = i_blk << 3;
        const int o_t = o_px / d.tile;
        const int so_base = o_px - o_t * d.tile;
        const int i_t = i_px / d.tile;
        const int si_base = i_px - i_t * d.tile;
        const float *bank_tap = owners_wide + d.owner_offset +
                                int64_t(tap) * d.no_t * d.ni_t * CHANNEL_WIDE_PAIR;

        // Step 1: On-the-fly 2D 3x3 fold (Transpose=true) into s_M[17][18]
        for (int pair_idx = tid; pair_idx < CHANNEL_WIDE_RANK * 9; pair_idx += 128) {
            const int mi = pair_idx / 9;
            const int ho = pair_idx - mi * 9;
            float fc, fs;
            channel_fold_2d_pair</*Transpose=*/true>(
                bank_tap, o_t, i_t, d.no_t, d.ni_t, mi, ho, fc, fs);
            if (ho == 0) {
                s_M[mi][0] = fc;
            } else {
                s_M[mi][2 * ho - 1] = fc;
                s_M[mi][2 * ho] = fs;
            }
        }
        __syncthreads();

        // Step 2: s_T[loc_o][mi] = sum_{mo=0..16} s_M[mi][mo] * B_o[loc_o][mo]
        for (int idx = tid; idx < 8 * CHANNEL_WIDE_RANK; idx += 128) {
            const int loc_o = idx / CHANNEL_WIDE_RANK;
            const int mi = idx - loc_o * CHANNEL_WIDE_RANK;
            const float *bo = kChannelWideBasis64[(so_base + loc_o) << d.b_shift];
            float sum = 0.0f;
            #pragma unroll
            for (int mo = 0; mo < CHANNEL_WIDE_RANK; ++mo) {
                sum = fmaf(s_M[mi][mo], bo[mo], sum);
            }
            s_T[loc_o][mi] = sum;
        }
        __syncthreads();

        // Step 3: acc += sum_{mi=0..16} s_T[loc_o][mi] * B_i[loc_i][mi]
        if (tid < 64) {
            const int loc_o = tid >> 3;
            const int loc_i = tid & 7;
            const float *bi_row = kChannelWideBasis64[(si_base + loc_i) << d.b_shift];
            float sum = 0.0f;
            #pragma unroll
            for (int mi = 0; mi < CHANNEL_WIDE_RANK; ++mi) {
                sum = fmaf(s_T[loc_o][mi], bi_row[mi], sum);
            }
            acc += sum;
        }
        __syncthreads();
    }

    if (tid < 64) {
        const int o = (o_blk << 3) + (tid >> 3);
        const int i = (i_blk << 3) + (tid & 7);
        const int64_t w_idx = channel_weight_index<Layout>(tap, o, i, T, no, ni);
        const bool has_small = (active_mask & 0x0F) != 0;
        if constexpr (std::is_same<OutT, float>::value) {
            if (has_small) {
                weight_out[w_idx] = weight_f32[w_idx] + acc;
            } else {
                weight_out[w_idx] = acc;
            }
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const float total = has_small ? (weight_f32[w_idx] + acc) : acc;
            weight_out[w_idx] = __float2bfloat16_rn(total);
#endif
        }
    }
}

// =============================================================================
// Kernel B1: Fused Multi-Bank Wide Basis Projection from Target Layout (1 launch)
// =============================================================================

template <ChannelWeightLayout Layout, typename InT>
__global__ __launch_bounds__(128, 8) void channel_wide_project_fused_kernel(
    const InT * __restrict__ dw,
    const int * __restrict__ d_active_mask,
    float * __restrict__ moments_raw,
    int T,
    int ni,
    int no,
    ChannelWidePlan wide_plan) {
    __shared__ float s_dw[8][64];                                    // 2048 B
    __shared__ float s_strip[8][CHANNEL_WIDE_RANK + 1];              //  576 B
    __shared__ float s_M[CHANNEL_WIDE_RANK][CHANNEL_WIDE_RANK + 1];  // 1224 B

    const int blk = static_cast<int>(blockIdx.x);
    int bi = 0;
    while (bi + 1 < wide_plan.count && blk >= wide_plan.banks[bi + 1].tile_offset) ++bi;
    const ChannelWideBankDesc d = wide_plan.banks[bi];

    if (!(__ldg(d_active_mask) & (1 << d.slot))) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int local_tile = blk - d.tile_offset;
    const int i_t = local_tile % d.ni_t;
    const int o_t = (local_tile / d.ni_t) % d.no_t;
    const int tap = local_tile / (d.ni_t * d.no_t);

    for (int idx = tid; idx < CHANNEL_WIDE_PAIR; idx += 128) {
        s_M[idx / CHANNEL_WIDE_RANK][idx % CHANNEL_WIDE_RANK] = 0.0f;
    }
    __syncthreads();

    const int o_base = o_t * d.tile;
    const int i_base = i_t * d.tile;

    for (int so0 = 0; so0 < d.tile; so0 += 8) {
        const int strip_elems = 8 * d.tile;
        for (int idx = tid; idx < strip_elems; idx += 128) {
            const int r = idx / d.tile;
            const int si = idx - r * d.tile;
            s_dw[r][si] = channel_load_f32<InT>(
                dw, channel_weight_index<Layout>(tap, o_base + so0 + r, i_base + si, T, no, ni));
        }
        __syncthreads();

        for (int idx = tid; idx < 8 * CHANNEL_WIDE_RANK; idx += 128) {
            const int r = idx / CHANNEL_WIDE_RANK;
            const int mi = idx - r * CHANNEL_WIDE_RANK;
            float sum = 0.0f;
            for (int si = 0; si < d.tile; ++si) {
                sum = fmaf(s_dw[r][si], kChannelWideBasis64[si << d.b_shift][mi], sum);
            }
            s_strip[r][mi] = sum;
        }
        __syncthreads();

        for (int idx = tid; idx < CHANNEL_WIDE_PAIR; idx += 128) {
            const int mi = idx / CHANNEL_WIDE_RANK;
            const int mo = idx - mi * CHANNEL_WIDE_RANK;
            float sum = s_M[mi][mo];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                sum = fmaf(s_strip[r][mi], kChannelWideBasis64[(so0 + r) << d.b_shift][mo], sum);
            }
            s_M[mi][mo] = sum;
        }
        __syncthreads();
    }

    float *dst = moments_raw + d.owner_offset + int64_t(local_tile) * CHANNEL_WIDE_PAIR;
    for (int idx = tid; idx < CHANNEL_WIDE_PAIR; idx += 128) {
        dst[idx] = s_M[idx / CHANNEL_WIDE_RANK][idx % CHANNEL_WIDE_RANK];
    }
}

// =============================================================================
// Kernel B2: Fused Multi-Bank 2D Wide Fold (Transpose=false, 0 B SMEM, 1 launch)
// =============================================================================

__global__ __launch_bounds__(128, 8) void channel_wide_fold_2d_fused_kernel(
    const float * __restrict__ moments_raw,
    const int * __restrict__ d_active_mask,
    float * __restrict__ moments_folded,
    ChannelWidePlan wide_plan) {
    const int blk = static_cast<int>(blockIdx.x);
    int bi = 0;
    while (bi + 1 < wide_plan.count && blk >= wide_plan.banks[bi + 1].tile_offset) ++bi;
    const ChannelWideBankDesc d = wide_plan.banks[bi];

    if (!(__ldg(d_active_mask) & (1 << d.slot))) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int local_tile = blk - d.tile_offset;
    const int i_t = local_tile % d.ni_t;
    const int o_t = (local_tile / d.ni_t) % d.no_t;
    const int tap = local_tile / (d.ni_t * d.no_t);

    const float *bank_tap = moments_raw + d.owner_offset +
                            int64_t(tap) * d.no_t * d.ni_t * CHANNEL_WIDE_PAIR;
    float *dst = moments_folded + d.owner_offset + int64_t(local_tile) * CHANNEL_WIDE_PAIR;

    for (int pair_idx = tid; pair_idx < CHANNEL_WIDE_RANK * 9; pair_idx += 128) {
        const int mi = pair_idx / 9;
        const int ho = pair_idx - mi * 9;
        float fc, fs;
        channel_fold_2d_pair</*Transpose=*/false>(
            bank_tap, o_t, i_t, d.no_t, d.ni_t, mi, ho, fc, fs);
        if (ho == 0) {
            dst[mi * CHANNEL_WIDE_RANK] = fc;
        } else {
            dst[mi * CHANNEL_WIDE_RANK + 2 * ho - 1] = fc;
            dst[mi * CHANNEL_WIDE_RANK + 2 * ho] = fs;
        }
    }
}

// =============================================================================
// Kernel B3: 1-Warp-Per-Atom Zero-Spill Parameter Grad + Optional Rational VJP
// =============================================================================

template <ChannelWeightLayout Layout, typename InT, bool ApplyRationalVjp>
__global__ __launch_bounds__(128, 8) void channel_param_grad_fused_kernel(
    const ChannelAtomGeo * __restrict__ geo,
    const InT * __restrict__ dw,
    const float * __restrict__ moments_folded,
    const int64_t * __restrict__ order,
    float * __restrict__ grad,
    int atoms,
    int T,
    int ni,
    int no,
    ChannelWidePlan wide_plan) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int pos = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (pos >= atoms) return;

    const int atom = order ? static_cast<int>(order[pos]) : pos;
    const float *raw = reinterpret_cast<const float *>(geo + atom);
    const float g_val = (lane < 16) ? __ldg(raw + lane) : 0.0f;

    const float delta_i = __shfl_sync(0xffffffffu, g_val, 9);
    const float delta_o = __shfl_sync(0xffffffffu, g_val, 10);
    const float amp = __shfl_sync(0xffffffffu, g_val, 11);
    const float radius = __shfl_sync(0xffffffffu, g_val, 12);
    const float jac_a = __shfl_sync(0xffffffffu, g_val, 13);
    const float jac_q = __shfl_sync(0xffffffffu, g_val, 14);
    const uint32_t meta = __float_as_uint(__shfl_sync(0xffffffffu, g_val, 15));

    const int tile_i = int(meta & 0x7Fu);
    const int tile_o = int((meta >> 7) & 0x7Fu);
    const int slot = int((meta >> 14) & 0xFu);
    const int tap = int((meta >> 18) & 0xFu);
    const int P = channel_slot_period(slot);
    const float omega = (2.0f * CHANNEL_PI_F) / float(P);

    // Lane 0 computes pure-FP32 profile values & radius derivatives once per atom!
    float c_loc[9] = {}, dr_loc[9] = {};
    if (lane == 0) {
        channel_profile_coeffs_m8_f(radius, float(P), slot, c_loc, dr_loc);
    }

    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (slot < 4) {
        // Small bank (P in {2, 3, 6, 12}): direct gather from L2-resident dW!
        const int tile_sites = channel_slot_tile_sites(slot);
        float cf[9], drf[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            cf[k] = __shfl_sync(0xffffffffu, c_loc[k], 0);
            drf[k] = __shfl_sync(0xffffffffu, dr_loc[k], 0);
        }

        float ci_v = 0.0f, ci_r = 0.0f, ci_c = 0.0f;
        float co_v = 0.0f, co_r = 0.0f, co_c = 0.0f;
        int col_i = 0, row_o = 0;
        if (lane < P) {
            float s1i, c1i, s1o, c1o;
            sincosf(omega * (delta_i - float(lane)), &s1i, &c1i);
            sincosf(omega * (delta_o - float(lane)), &s1o, &c1o);
            float cpi = 1.0f, spi = 0.0f;
            float cpo = 1.0f, spo = 0.0f;
            ci_v = cf[0];
            co_v = cf[0];
            #pragma unroll
            for (int k = 1; k <= 8; ++k) {
                const float freq = omega * float(k);
                const float nci = fmaf(cpi, c1i, -spi * s1i);
                const float nsi = fmaf(spi, c1i, cpi * s1i);
                cpi = nci;
                spi = nsi;
                ci_v = fmaf(cf[k], cpi, ci_v);
                ci_r = fmaf(drf[k], cpi, ci_r);
                ci_c = fmaf(-freq * cf[k], spi, ci_c);

                const float nco = fmaf(cpo, c1o, -spo * s1o);
                const float nso = fmaf(spo, c1o, cpo * s1o);
                cpo = nco;
                spo = nso;
                co_v = fmaf(cf[k], cpo, co_v);
                co_r = fmaf(drf[k], cpo, co_r);
                co_c = fmaf(-freq * cf[k], spo, co_c);
            }
            col_i = tile_i * tile_sites + lane;
            if (col_i >= ni) col_i -= ni;
            row_o = tile_o * tile_sites + lane;
            if (row_o >= no) row_o -= no;
        }

        for (int o_idx = 0; o_idx < P; ++o_idx) {
            const float cov = __shfl_sync(0xffffffffu, co_v, o_idx);
            const float cor = __shfl_sync(0xffffffffu, co_r, o_idx);
            const float coc = __shfl_sync(0xffffffffu, co_c, o_idx);
            const int r_o = __shfl_sync(0xffffffffu, row_o, o_idx);

            float av = 0.0f, ar = 0.0f, ac = 0.0f;
            if (lane < P) {
                const float entry = channel_load_f32<InT>(
                    dw, channel_weight_index<Layout>(tap, r_o, col_i, T, no, ni));
                av = entry * ci_v;
                ar = entry * ci_r;
                ac = entry * ci_c;
            }
            // P <= 12 <= 16: 4 butterfly shuffles sum lanes 0..15 into lane 0!
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                av += __shfl_xor_sync(0xffffffffu, av, off);
                ar += __shfl_xor_sync(0xffffffffu, ar, off);
                ac += __shfl_xor_sync(0xffffffffu, ac, off);
            }
            if (lane == 0) {
                sum[0] = fmaf(cov, av, sum[0]);
                sum[1] = fmaf(cor, av, fmaf(cov, ar, sum[1]));
                sum[2] = fmaf(coc, av, sum[2]);
                sum[3] = fmaf(cov, ac, sum[3]);
            }
        }
    } else {
        // Wide bank (slot 4..7, rank == 17): ZERO local arrays, 100% coalesced reads!
        const int w = slot - 4;
        const int owner_base = wide_plan.slot_to_owner_offset[w];
        const int tile = 8 << w;
        const int ni_t = ni / tile;
        const int no_t = no / tile;

        // Broadcast c_loc[0..8] and dr_loc[0..8] to lane's harmonic h = (lane + 1) >> 1
        const int h = (lane + 1) >> 1;
        float c_h = 0.0f, dr_h = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const float ck = __shfl_sync(0xffffffffu, c_loc[k], 0);
            const float dk = __shfl_sync(0xffffffffu, dr_loc[k], 0);
            if (h == k) {
                c_h = ck;
                dr_h = dk;
            }
        }

        float ci_v = 0.0f, ci_r = 0.0f, ci_c = 0.0f;
        float co_v = 0.0f, co_r = 0.0f, co_c = 0.0f;
        if (lane == 0) {
            ci_v = c_h;
            co_v = c_h;
        } else if (lane < CHANNEL_WIDE_RANK) {
            const bool is_sin = ((lane & 1) == 0);
            const float freq = omega * float(h);
            float sn_i, cs_i, sn_o, cs_o;
            sincosf(freq * delta_i, &sn_i, &cs_i);
            sincosf(freq * delta_o, &sn_o, &cs_o);
            if (!is_sin) {
                ci_v = c_h * cs_i;
                ci_r = dr_h * cs_i;
                ci_c = -freq * c_h * sn_i;
                co_v = c_h * cs_o;
                co_r = dr_h * cs_o;
                co_c = -freq * c_h * sn_o;
            } else {
                ci_v = c_h * sn_i;
                ci_r = dr_h * sn_i;
                ci_c = freq * c_h * cs_i;
                co_v = c_h * sn_o;
                co_r = dr_h * sn_o;
                co_c = freq * c_h * cs_o;
            }
        }

        const float *tile_ptr = moments_folded + owner_base +
                                int64_t((tap * no_t + tile_o) * ni_t + tile_i) * CHANNEL_WIDE_PAIR;
        #pragma unroll
        for (int mi = 0; mi < CHANNEL_WIDE_RANK; ++mi) {
            const float civ = __shfl_sync(0xffffffffu, ci_v, mi);
            const float cir = __shfl_sync(0xffffffffu, ci_r, mi);
            const float cic = __shfl_sync(0xffffffffu, ci_c, mi);

            const float entry = (lane < CHANNEL_WIDE_RANK)
                                    ? __ldg(tile_ptr + mi * CHANNEL_WIDE_RANK + lane)
                                    : 0.0f;
            float av = entry * co_v;
            float ar = entry * co_r;
            float ac = entry * co_c;

            // Exact 17-lane reduction: butterfly lanes 0..15 + lane 16 into lane 0!
            const float av16 = __shfl_sync(0xffffffffu, av, 16);
            const float ar16 = __shfl_sync(0xffffffffu, ar, 16);
            const float ac16 = __shfl_sync(0xffffffffu, ac, 16);
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                av += __shfl_xor_sync(0xffffffffu, av, off);
                ar += __shfl_xor_sync(0xffffffffu, ar, off);
                ac += __shfl_xor_sync(0xffffffffu, ac, off);
            }
            if (lane == 0) {
                av += av16;
                ar += ar16;
                ac += ac16;
                // accum = sum_o tile[mi, o] * co[o] -> row=accum (output), col=ci (input)
                sum[0] = fmaf(av, civ, sum[0]);
                sum[1] = fmaf(ar, civ, fmaf(av, cir, sum[1]));
                sum[2] = fmaf(ac, civ, sum[2]);
                sum[3] = fmaf(av, cic, sum[3]);
            }
        }
    }

    if (lane == 0) {
        const float d0 = sum[0];
        const float d1 = amp * sum[1];
        const float d2 = amp * sum[2];
        const float d3 = amp * sum[3];
        float *out = grad + int64_t(atom) * 4;
        if constexpr (ApplyRationalVjp) {
            out[0] = fmaf(d1, jac_a, d0);
            out[1] = d1 * jac_q;
            out[2] = d2;
            out[3] = d3;
        } else {
            out[0] = d0;
            out[1] = d1;
            out[2] = d2;
            out[3] = d3;
        }
    }
}

// =============================================================================
// Host Dispatch Helpers & Entry Points
// =============================================================================

template <ChannelWeightLayout Layout, typename OutT>
inline void launch_channel_forward_layout(
    const ChannelAtomGeo *geo_ptr,
    const int64_t *order_ptr,
    const int *d_mask_ptr,
    float *weight_f32_ptr,
    OutT *weight_out_ptr,
    float *owners_ptr,
    int atoms,
    int T,
    int ni,
    int no,
    const ChannelWidePlan &wide_plan,
    cudaStream_t stream) {
    // Kernel F2: 1 warp per atom (4 atoms per 128-thread CTA)
    const int atom_blocks = (atoms + 3) / 4;
    channel_atoms_fused_scatter_kernel<Layout><<<atom_blocks, THREADS, 0, stream>>>(
        geo_ptr, order_ptr, weight_f32_ptr, owners_ptr, atoms, T, ni, no, wide_plan);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Kernel F3: Fused wide expand (+ BF16 conversion when OutT == __nv_bfloat16)
    if (wide_plan.count > 0 || !std::is_same<OutT, float>::value) {
        const int expand_blocks = T * (no >> 3) * (ni >> 3);
        channel_wide_expand_fused_kernel<Layout, OutT><<<expand_blocks, THREADS, 0, stream>>>(
            owners_ptr, d_mask_ptr, weight_f32_ptr, weight_out_ptr, T, ni, no, wide_plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <ChannelWeightLayout Layout, typename InT, bool ApplyRationalVjp>
inline void launch_channel_backward_layout(
    const ChannelAtomGeo *geo_ptr,
    const int *d_mask_ptr,
    const InT *dw_ptr,
    const int64_t *order_ptr,
    float *grad_ptr,
    int atoms,
    int T,
    int ni,
    int no,
    const ChannelWidePlan &wide_plan,
    const at::TensorOptions &f32_opts,
    cudaStream_t stream) {
    Tensor moments_folded;
    const float *moments_folded_ptr = nullptr;
    if (wide_plan.count > 0) {
        Tensor moments_raw = torch::empty({wide_plan.total_owner_floats}, f32_opts);
        moments_folded = torch::empty({wide_plan.total_owner_floats}, f32_opts);
        channel_wide_project_fused_kernel<Layout, InT>
            <<<wide_plan.total_tiles, THREADS, 0, stream>>>(
                dw_ptr, d_mask_ptr, moments_raw.data_ptr<float>(), T, ni, no, wide_plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        channel_wide_fold_2d_fused_kernel<<<wide_plan.total_tiles, THREADS, 0, stream>>>(
            moments_raw.data_ptr<float>(), d_mask_ptr, moments_folded.data_ptr<float>(), wide_plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        moments_folded_ptr = moments_folded.data_ptr<float>();
    }

    const int atom_blocks = (atoms + 3) / 4;
    channel_param_grad_fused_kernel<Layout, InT, ApplyRationalVjp>
        <<<atom_blocks, THREADS, 0, stream>>>(
            geo_ptr, dw_ptr, moments_folded_ptr, order_ptr, grad_ptr, atoms, T, ni, no, wide_plan);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <bool DecodeRational>
inline std::tuple<Tensor, Tensor, Tensor, int> channel_fourier_forward_impl(
    const Tensor &input_rows,
    int ni,
    int no,
    int kh,
    int kw,
    double low,
    double birth,
    int radius_cap,
    double amplitude_max,
    bool sorted,
    bool active_only,
    ChannelWeightLayout layout_mode,
    ChannelPrecisionMode prec_mode) {
    check_channel_atoms_relaxed(input_rows, prec_mode == ChannelPrecisionMode::FP32_EXACT);
    check_channel_fourier_chart(ni, no, radius_cap);
    if constexpr (DecodeRational) {
        TORCH_CHECK(radius_cap >= 1 && radius_cap <= 64 &&
            0.5 <= low && low <= birth && birth <= radius_cap &&
            0.0 < amplitude_max && amplitude_max <= 32.0,
            "invalid channel rational radius bounds");
    }
    const int T = static_cast<int>(input_rows.size(0));
    const int tap_atoms = static_cast<int>(input_rows.size(1));
    const int atoms = T * tap_atoms;
    TORCH_CHECK(kh * kw == T, "kernel_size does not match tap count");

    c10::cuda::CUDAGuard guard(input_rows.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto f32_opts = input_rows.options().dtype(torch::kFloat32);

    // Allocate geo[atoms + 1, 16]: rows 0..atoms-1 hold ChannelAtomGeo, row atoms holds d_active_mask.
    Tensor geo = torch::empty({atoms + 1, 16}, f32_opts);
    auto *geo_ptr = reinterpret_cast<ChannelAtomGeo *>(geo.data_ptr<float>());
    auto *d_mask_ptr = reinterpret_cast<int *>(geo.data_ptr<float>() + int64_t(atoms) * 16);
    C10_CUDA_CHECK(cudaMemsetAsync(d_mask_ptr, 0, sizeof(int), stream));

    // Kernel F1: fused rational decode + compact geometry + device active mask
    const float encoded_low = DecodeRational ? channel_encoded_low(low) : 0.0f;
    const double log_high = DecodeRational ? std::log(double(radius_cap)) : 0.0;
    channel_rational_geometry_kernel<DecodeRational><<<(atoms + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
        input_rows.data_ptr<float>(),
        geo_ptr,
        d_mask_ptr,
        atoms,
        tap_atoms,
        ni,
        no,
        radius_cap,
        low,
        birth - low,
        double(radius_cap),
        log_high,
        amplitude_max,
        encoded_low);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int host_slot_mask = 0xFF;
    if (active_only) {
        host_slot_mask = geo.narrow(0, atoms, 1).narrow(1, 0, 1).view(torch::kInt32).item<int>();
    }
    const ChannelWidePlan wide_plan = build_channel_wide_plan(ni, no, T, radius_cap, host_slot_mask);

    Tensor order = torch::empty({0}, input_rows.options().dtype(torch::kLong));
    if (sorted) {
        Tensor keys = torch::empty({atoms}, input_rows.options().dtype(torch::kInt32));
        channel_build_sort_keys_kernel<<<(atoms + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
            geo_ptr, keys.data_ptr<int32_t>(), atoms, ni, no, wide_plan);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto sorted_pair = at::sort(keys, /*stable=*/true, 0, false);
        order = std::get<1>(sorted_pair);
    }

    Tensor owners_wide;
    float *owners_ptr = nullptr;
    if (wide_plan.total_owner_floats > 0) {
        owners_wide = torch::empty({wide_plan.total_owner_floats}, f32_opts);
        owners_ptr = owners_wide.data_ptr<float>();
        C10_CUDA_CHECK(cudaMemsetAsync(
            owners_ptr, 0, size_t(wide_plan.total_owner_floats) * sizeof(float), stream));
    }

    const bool out_bf16 = (prec_mode == ChannelPrecisionMode::BF16);
    Tensor weight_f32;
    Tensor weight_out;
    if (layout_mode == ChannelWeightLayout::TOI) {
        weight_f32 = torch::empty({T, no, ni}, f32_opts);
        weight_out = out_bf16 ? torch::empty({T, no, ni}, f32_opts.dtype(torch::kBFloat16)) : weight_f32;
    } else if (layout_mode == ChannelWeightLayout::OIHW) {
        weight_f32 = torch::empty({no, ni, kh, kw}, f32_opts);
        weight_out = out_bf16 ? torch::empty({no, ni, kh, kw}, f32_opts.dtype(torch::kBFloat16)) : weight_f32;
    } else {
        weight_f32 = torch::empty({no, ni, kh, kw}, f32_opts.memory_format(c10::MemoryFormat::ChannelsLast));
        weight_out = out_bf16
            ? torch::empty({no, ni, kh, kw}, f32_opts.dtype(torch::kBFloat16).memory_format(c10::MemoryFormat::ChannelsLast))
            : weight_f32;
    }
    C10_CUDA_CHECK(cudaMemsetAsync(
        weight_f32.data_ptr<float>(), 0, size_t(T) * no * ni * sizeof(float), stream));

    const int64_t *order_ptr = order.numel() ? order.data_ptr<int64_t>() : nullptr;
    float *wf32_ptr = weight_f32.data_ptr<float>();

    if (out_bf16) {
        auto *wbf16_ptr = reinterpret_cast<__nv_bfloat16 *>(weight_out.data_ptr<at::BFloat16>());
        if (layout_mode == ChannelWeightLayout::TOI) {
            launch_channel_forward_layout<ChannelWeightLayout::TOI, __nv_bfloat16>(
                geo_ptr, order_ptr, d_mask_ptr, wf32_ptr, wbf16_ptr, owners_ptr,
                atoms, T, ni, no, wide_plan, stream);
        } else if (layout_mode == ChannelWeightLayout::OIHW) {
            launch_channel_forward_layout<ChannelWeightLayout::OIHW, __nv_bfloat16>(
                geo_ptr, order_ptr, d_mask_ptr, wf32_ptr, wbf16_ptr, owners_ptr,
                atoms, T, ni, no, wide_plan, stream);
        } else {
            launch_channel_forward_layout<ChannelWeightLayout::OHWI, __nv_bfloat16>(
                geo_ptr, order_ptr, d_mask_ptr, wf32_ptr, wbf16_ptr, owners_ptr,
                atoms, T, ni, no, wide_plan, stream);
        }
    } else {
        if (layout_mode == ChannelWeightLayout::TOI) {
            launch_channel_forward_layout<ChannelWeightLayout::TOI, float>(
                geo_ptr, order_ptr, d_mask_ptr, wf32_ptr, wf32_ptr, owners_ptr,
                atoms, T, ni, no, wide_plan, stream);
        } else if (layout_mode == ChannelWeightLayout::OIHW) {
            launch_channel_forward_layout<ChannelWeightLayout::OIHW, float>(
                geo_ptr, order_ptr, d_mask_ptr, wf32_ptr, wf32_ptr, owners_ptr,
                atoms, T, ni, no, wide_plan, stream);
        } else {
            launch_channel_forward_layout<ChannelWeightLayout::OHWI, float>(
                geo_ptr, order_ptr, d_mask_ptr, wf32_ptr, wf32_ptr, owners_ptr,
                atoms, T, ni, no, wide_plan, stream);
        }
    }

    return {weight_out, geo, order, host_slot_mask};
}

template <bool ApplyRationalVjp>
inline Tensor channel_fourier_grad_impl(
    const Tensor &p,
    const Tensor &dense_in,
    const Tensor &geo,
    const Tensor &order,
    int ni,
    int no,
    int kh,
    int kw,
    int radius_cap,
    int host_slot_mask,
    ChannelPrecisionMode prec_mode) {
    check_channel_atoms_relaxed(p, prec_mode == ChannelPrecisionMode::FP32_EXACT);
    check_channel_fourier_chart(ni, no, radius_cap);
    const int T = static_cast<int>(p.size(0));
    const int tap_atoms = static_cast<int>(p.size(1));
    const int atoms = T * tap_atoms;
    TORCH_CHECK(kh * kw == T, "kernel_size does not match tap count");
    packed_check_tensor(geo, p, {atoms + 1, 16});
    TORCH_CHECK(order.device() == p.device() && order.is_contiguous() &&
        order.scalar_type() == torch::kLong && order.dim() == 1 &&
        (order.numel() == 0 || order.numel() == atoms), "invalid Fourier owner order");
    TORCH_CHECK(host_slot_mask > 0 && host_slot_mask <= 0xFF, "invalid Fourier bank mask");
    TORCH_CHECK(dense_in.defined() && dense_in.device() == p.device() &&
        (dense_in.scalar_type() == torch::kFloat || dense_in.scalar_type() == torch::kBFloat16),
        "expected CUDA float32 or bfloat16 dense cotangent");

    // Detect layout directly without unnecessary transpose/copy!
    Tensor dense = dense_in;
    ChannelWeightLayout layout_mode = ChannelWeightLayout::TOI;
    if (dense.dim() == 3) {
        TORCH_CHECK(dense.size(0) == T && dense.size(1) == no && dense.size(2) == ni,
            "invalid [T, O, I] dense cotangent shape");
        if (!dense.is_contiguous()) dense = dense.contiguous();
        layout_mode = ChannelWeightLayout::TOI;
    } else if (dense.dim() == 4) {
        TORCH_CHECK(dense.size(0) == no && dense.size(1) == ni &&
            dense.size(2) == kh && dense.size(3) == kw,
            "invalid [O, I, kh, kw] dense cotangent shape");
        if (dense.is_contiguous(c10::MemoryFormat::ChannelsLast)) {
            layout_mode = ChannelWeightLayout::OHWI;
        } else if (dense.is_contiguous(c10::MemoryFormat::Contiguous)) {
            layout_mode = ChannelWeightLayout::OIHW;
        } else {
            dense = dense.contiguous(c10::MemoryFormat::ChannelsLast);
            layout_mode = ChannelWeightLayout::OHWI;
        }
    } else {
        TORCH_CHECK(false, "expected 3D [T, O, I] or 4D [O, I, kh, kw] dense cotangent");
    }

    c10::cuda::CUDAGuard guard(p.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    const auto f32_opts = p.options().dtype(torch::kFloat32);
    const ChannelWidePlan wide_plan = build_channel_wide_plan(ni, no, T, radius_cap, host_slot_mask);

    Tensor grad = torch::empty_like(p);
    const auto *geo_ptr = reinterpret_cast<const ChannelAtomGeo *>(geo.data_ptr<float>());
    const auto *d_mask_ptr = reinterpret_cast<const int *>(geo.data_ptr<float>() + int64_t(atoms) * 16);
    const int64_t *order_ptr = order.numel() ? order.data_ptr<int64_t>() : nullptr;
    float *grad_ptr = grad.data_ptr<float>();

    if (dense.scalar_type() == torch::kBFloat16) {
        const auto *dw_ptr = reinterpret_cast<const __nv_bfloat16 *>(dense.data_ptr<at::BFloat16>());
        if (layout_mode == ChannelWeightLayout::TOI) {
            launch_channel_backward_layout<ChannelWeightLayout::TOI, __nv_bfloat16, ApplyRationalVjp>(
                geo_ptr, d_mask_ptr, dw_ptr, order_ptr, grad_ptr, atoms, T, ni, no, wide_plan, f32_opts, stream);
        } else if (layout_mode == ChannelWeightLayout::OIHW) {
            launch_channel_backward_layout<ChannelWeightLayout::OIHW, __nv_bfloat16, ApplyRationalVjp>(
                geo_ptr, d_mask_ptr, dw_ptr, order_ptr, grad_ptr, atoms, T, ni, no, wide_plan, f32_opts, stream);
        } else {
            launch_channel_backward_layout<ChannelWeightLayout::OHWI, __nv_bfloat16, ApplyRationalVjp>(
                geo_ptr, d_mask_ptr, dw_ptr, order_ptr, grad_ptr, atoms, T, ni, no, wide_plan, f32_opts, stream);
        }
    } else {
        const float *dw_ptr = dense.data_ptr<float>();
        if (layout_mode == ChannelWeightLayout::TOI) {
            launch_channel_backward_layout<ChannelWeightLayout::TOI, float, ApplyRationalVjp>(
                geo_ptr, d_mask_ptr, dw_ptr, order_ptr, grad_ptr, atoms, T, ni, no, wide_plan, f32_opts, stream);
        } else if (layout_mode == ChannelWeightLayout::OIHW) {
            launch_channel_backward_layout<ChannelWeightLayout::OIHW, float, ApplyRationalVjp>(
                geo_ptr, d_mask_ptr, dw_ptr, order_ptr, grad_ptr, atoms, T, ni, no, wide_plan, f32_opts, stream);
        } else {
            launch_channel_backward_layout<ChannelWeightLayout::OHWI, float, ApplyRationalVjp>(
                geo_ptr, d_mask_ptr, dw_ptr, order_ptr, grad_ptr, atoms, T, ni, no, wide_plan, f32_opts, stream);
        }
    }
    return grad;
}

// Standalone physical-parameter entry points (preserved signatures, accelerated by v2 kernels).
// Non-inline so external symbols are emitted for host_autograd.cpp linkage!
std::tuple<Tensor, Tensor, Tensor, int> packed_channel_fourier_forward(
    Tensor p, int input_sites, int output_sites, int radius_cap, bool sorted, bool active_only) {
    const int T = static_cast<int>(p.size(0));
    const int k = (T == 9) ? 3 : 1;
    return channel_fourier_forward_impl</*DecodeRational=*/false>(
        p, input_sites, output_sites, k, k, 0.5, 0.5, radius_cap, 32.0,
        sorted, active_only, ChannelWeightLayout::TOI, ChannelPrecisionMode::FP32_EXACT);
}

Tensor packed_channel_fourier_grad(
    Tensor p, Tensor dense, Tensor geometry, Tensor order,
    int input_sites, int output_sites, int radius_cap, int mask) {
    const int T = static_cast<int>(p.size(0));
    const int k = (T == 9) ? 3 : 1;
    return channel_fourier_grad_impl</*ApplyRationalVjp=*/false>(
        p, dense, geometry, order, input_sites, output_sites, k, k, radius_cap, mask,
        ChannelPrecisionMode::FP32_EXACT);
}

// Fused conv2d rational+Fourier direct-layout entry points (3 fwd + 3 bwd launches total!).
std::tuple<Tensor, Tensor, Tensor, int> packed_channel_rational_fourier_conv_forward(
    Tensor rows, int input_sites, int output_sites, int kh, int kw,
    double low, double birth, int radius_cap, double amplitude_max,
    bool sorted, bool active_only, int layout_mode, int prec_mode) {
    TORCH_CHECK(layout_mode >= 0 && layout_mode <= 2, "invalid channel weight layout mode");
    TORCH_CHECK(prec_mode >= 0 && prec_mode <= 2, "invalid channel precision mode");
    return channel_fourier_forward_impl</*DecodeRational=*/true>(
        rows, input_sites, output_sites, kh, kw, low, birth, radius_cap, amplitude_max,
        sorted, active_only,
        static_cast<ChannelWeightLayout>(layout_mode),
        static_cast<ChannelPrecisionMode>(prec_mode));
}

Tensor packed_channel_rational_fourier_conv_grad(
    Tensor rows, Tensor dense, Tensor geometry, Tensor order,
    int input_sites, int output_sites, int kh, int kw,
    int radius_cap, int mask, int prec_mode) {
    TORCH_CHECK(prec_mode >= 0 && prec_mode <= 2, "invalid channel precision mode");
    return channel_fourier_grad_impl</*ApplyRationalVjp=*/true>(
        rows, dense, geometry, order, input_sites, output_sites, kh, kw, radius_cap, mask,
        static_cast<ChannelPrecisionMode>(prec_mode));
}

} // namespace radius_cell_mass
#endif
