# Split Fourier & Channel-Fourier CUDA Conv2d Optimization (Ampere / Ada / Hopper / Blackwell)

**English** | [日本語](split-fourier-channel-conv2d-cuda-20261225.ja.md)

This note records the Phase 2 Conv2d CUDA optimization campaign on branch `kernel/conv2d-cuda` (stacked on PR #187), delivering:

1. **Target A — Multi-Architecture Split Fourier `CSTConv2d` CUDA Backend**: Dedicated extension `split_fourier_conv2d_ext.cu` supporting both `atom_layout="channel_taps"` and `"patch"`, arbitrary `Kh x Kw` (`1x1`, `3x3`, `5x5`, `4x4`, `16x16`), `groups >= 1`, `NCHW` and `channels_last` (`NHWC`), `FP32_EXACT`/`TF32`/`BF16`, zero-copy `1x1` NHWC Linear/Matrix-Free/NUFFT fast paths, default `retain_weight=False` shared-basis backward, 100% CUDA Graph capture, and native multi-tensor compatibility with PR #186 moment-transport optimizers (`CSTAdam`, `CSTAdamW`, `CSTRMSprop`).
2. **Target B — Hyper-Optimized `cuda_channel_fourier_conv2d` (`v1` + `v2`)**: Fuses the rational-radius `cell_mass(ChebyshevSpec(modes=8))` weight synthesis and adjoint from ~105 kernel launches down to **6 compute launches total** (3 forward + 3 backward), eliminates 83.8% of scratch HBM, achieves **0-byte register spill across 190/190 kernels**, adds CUDA-Graph-safe device active-bank masking and direct `OHWI` (`channels_last`) / `OIHW` output, preserves strict IEEE FP32 `v1` compatibility, and introduces opt-in `v2` (`FP32_EXACT`, `TF32`, `BF16`) plans.
3. **Dual-GPU Live Verification & Portability Hardening**: Verified on both **NVIDIA GeForce RTX 3070 (`sm_86`, PyTorch 2.6.0+cu126)** (**717/717 GPU tests PASS**) and **NVIDIA RTX 6000 Ada (`sm_89`, 48 GB / 142 SMs / 96 MiB L2, PyTorch 2.9.1+cu128)** (**699/699 GPU tests PASS**), plus **12/12 6-architecture `nvcc 12.9` native SASS verification** across `sm_80`, `sm_86`, `sm_89`, `sm_90a`, `sm_100a`, and `sm_120a`.

## 1. Key Kernel & Architecture Breakthroughs

### 1.1 Split Fourier `CSTConv2d` CUDA Backend (`conv2d/split_fourier/`)
- **Batched 3D-Grid Spectral Fast GEMM (`conv2d_spectral_fast.cuh`)**:
  - Single-launch 3D-grid dual-axis basis generator (`build_conv2d_spectral_basis_pair_kernel`, `dim3(blocks_a, 2, t_cur)`) reusing Linear's pure-FP32 5-step binary-exponentiation warp generator (zero `sincosf` on lanes 1..31, `STG.E.128` / `STG.E.64`).
  - Batched `cublasGemmStridedBatchedEx` across all $T = K_h K_w$ taps in one cuBLAS call (with direct `cublas_gemm_ex_raw` dispatch when $T = 1$).
  - 2D-grid deterministic backward reduction (`conv2d_spectral_fast_bwd_reduce_kernel`: 47 regs, **0 B spill**, exact `amp == 0` handling) and `<= 8 MiB` bounded scratch streaming.
  - Shared-basis backward (`launch_conv2d_spectral_fast_bwd_shared`) computes `(A_o, F_i)` once per chunk when `retain_weight=False` and reuses them L2-hot across `W_hat`, `U_o`, and `V_i_s`.
- **Batched 2D Half-Bin Transform & Coalesced Layout/Cast Kernels (`conv2d_half_bin.cuh`, `conv2d_layout.cuh`)**:
  - Direct strided output/input (`out_tap_stride`, `out_row_stride`, `col_stride == 1`) writing/reading `NHWC` (`channels_last` `[no, T, ni]`) or `TAP_MAJOR` (`[T, no, ni]`) with zero intermediate permute/copy and batched cuFFT fallback for non-power-of-two or `> 1024` widths.
  - Vectorized 128-bit `float4 <-> uint2` bidirectional casts (`fast_cast_f32_to_bf16` and `fast_cast_bf16_to_f32`) preserving both `NCHW` and `channels_last` strides, eliminating PyTorch's slow `bfloat16_copy_kernel_cuda` (yielding up to **3.44x** faster BF16 steps on small `channels_last` layers).
- **Multi-Arch Spatial Direct (`conv2d_spatial_direct.cuh`) & 1x1 Linear/NUFFT Fast Path (`executor.py`, `algorithm.py`)**:
  - 3D-grid (`blockIdx.z = tap`) forward & 0-spill `exact_f32` backward writing `NHWC` / `TAP_MAJOR` directly, with native `mma.sync` (`sm_80/86/89/120a`), Hopper `wgmma.mma_async` (`sm_90a`, `HGMMA=8`), and Datacenter Blackwell `tcgen05`/TMEM (`sm_100a`, `UTCHMMA=8, LDTM=96, UTCBAR=6`).
  - `1x1` stride-1 padding-0 dilation-1 groups-1 `channels_last` layers flatten `[N, C, H, W] -> [N*H*W, C]` with zero copy and dispatch straight into v5.1 Split Fourier Linear (`spectral_weight`, `spatial_direct`, `matrix_free`, and `nufft` FP32 $W=8$ / BF16 $W=4$).
  - Registered 15 validated plans across `cuda_split_fourier_conv2d` (`v1`) and `cuda_split_fourier_conv2d_nufft` (`v1`) with strict lazy imports (`0` CUDA/Triton/Dynamo/`cpp_extension` modules loaded on package import).
- **Stream-Capture & Portability Hardening**:
  - Fixed `nufft_large_n.cuh::get_cached_inv_psi` with a `cudaStreamIsCapturing` guard so cross-stream CUDA Graph capture never invokes illegal `cudaEventQuery` / external `cudaStreamWaitEvent`.
  - Added `_nvidia_wheel_cufft_ldflags()` (resolving `-L<wheel>/nvidia/cufft/lib -Wl,-rpath,... -l:libcufft.so.11`) and wired `_nvidia_wheel_include_paths()` into `radius_cell_mass/executor.py`, enabling seamless JIT builds on pip-wheel PyTorch 2.9+ / CUDA 12.8+ containers.
  - Warmed `CSTConv2d.execution_declaration()` in `__init__` and enabled zero-copy `channel_tap_rows()` when `layout_version == 0` and `_id_to_row._version == 0`.

### 1.2 Hyper-Optimized `cuda_channel_fourier_conv2d` (`radius_cell_mass/` & `conv2d/channel_algorithm.py`)
- **Launch Reduction (~105 -> 6 Compute Launches, Verified via `torch.profiler`)**:
  - Forward (3 compute kernels): `channel_rational_geometry_kernel` -> `channel_atoms_fused_scatter_kernel` -> `channel_wide_expand_fused_kernel`.
  - Backward (3 compute kernels): `channel_wide_project_fused_kernel` -> `channel_wide_fold_2d_fused_kernel` -> `channel_param_grad_fused_kernel`.
- **Memory, Spill & Precision Upgrades**:
  - Evaluates small banks (`b in {0,1,3,5}`) analytically directly into L2-resident weight/`dW`, cutting HBM scratch by **83.8%**.
  - Unifies all 4 wide banks (`b in {7,9,11,13}`) via a single 4.25 KiB `__constant__ kChannelWideBasis64[64][17]` table with device-side `d_active_mask` skipping (100% CUDA Graph safe across live bank transitions, zero CPU sync).
  - Eliminated 612 B local stack spill in parameter gradient (**190/190 kernels in `pipeline.cu` = 0 B spill**).
  - Direct `OHWI` (`channels_last`) / `OIHW` output (skipping `apply_tap_weights` copy/permute), upgraded `-O2 -> -O3`, preserved `v1` (`CHANNEL_FOURIER`, `CHANNEL_FOURIER_ACTIVE`), and added `v2` (`CHANNEL_FOURIER_V2_FP32`, `CHANNEL_FOURIER_V2_TF32`, `CHANNEL_FOURIER_V2_BF16`).
  - `128x128 3x3` weight fwd+bwd microbenchmark on RTX 3070 (`CUDA Graph`): `0.6594 ms` (`v1_fp32_exact`), `0.6442 ms` (`v2_tf32`), `0.6388 ms` (`v2_bf16`).

## 2. Multi-Architecture Compilation, PTXAS Spill Audit & Native SASS (12 / 12 PASS)

- **PTXAS Spill Audit (`sm_86`, `nvcc 12.9`, `-O3 --ftz=false`)**:
  - `radius_cell_mass/pipeline.cu`: **190 / 190 kernels (100%) compile with 0 bytes spill**.
  - `split_fourier_conv2d_ext.cu`: **397 / 407 kernels compile with 0 bytes spill** (including 100% of `conv2d_spectral_fast`, `conv2d_half_bin`, `conv2d_layout`, `fast_cast_f32_to_bf16`, `fast_cast_bf16_to_f32`, and `exact_f32` backward kernels; the remaining 10 are 64-reg-capped high-occupancy `spatial_direct` MMA variants at minimal 8 B local spill).
- **6-Architecture Native Compilation & SASS (`nvcc 12.9`, 12 / 12 PASS)**:

| Target SM | Generation | `sf_conv2d` | `ch_fourier` | Verified Native SASS (`split_fourier_conv2d_ext.cu`) |
| --- | --- | --- | --- | --- |
| `sm_80` | Ampere (A100) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |
| `sm_86` | Ampere (RTX 3070 / 3090) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |
| `sm_89` | Ada Lovelace (RTX 6000 Ada / L4 / 4090) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |
| `sm_90a` | Hopper (H100 / H200) | PASS | PASS | `HGMMA=8`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=96` |
| `sm_100a` | Datacenter Blackwell (B200 / GB200) | PASS | PASS | `UTCHMMA=8`, `LDTM=96`, `UTCBAR=6`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=96` |
| `sm_120a` | Workstation Blackwell (RTX PRO 6000 / 5090) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |

## 3. Verification Summary

- **Local CPU full regression suite**: **2,405 passed** (`2,354` sandboxed + `51` `test_graph_clock_schema.py`), **0 failed**, strict lazy-import check **PASS** (`0` CUDA/Triton/Dynamo/`cpp_extension` modules loaded), `ruff check` **0 errors**, wheel packaging **PASS** (317 files, all `.cu`/`.cuh` included).
- **NVIDIA GeForce RTX 3070 (`sm_86`, 8 GB, PyTorch 2.6.0+cu126, CUDA 12.6, `nvcc 12.9`)**: **717 passed, 0 failed** (`test_split_fourier_conv2d_cuda.py`, `test_cst_conv_fourier.py`, `test_radius_channel_weight_cuda.py`, `test_cst_conv.py`, `test_split_fourier_cuda.py`).
- **NVIDIA RTX 6000 Ada (`sm_89`, 48 GB / 142 SMs / 96 MiB L2, PyTorch 2.9.1+cu128, CUDA 12.8, `nvcc 12.9`)**: **699 passed, 0 failed** (`test_split_fourier_conv2d_cuda.py`, `test_cst_conv_fourier.py`, `test_radius_channel_weight_cuda.py`, `test_split_fourier_cuda.py`).

## 4. Live Hardware Benchmark Results (RTX 6000 Ada `sm_89` & RTX 3070 `sm_86`)

All CUDA Graph timings capture and replay the complete training step (weight synthesis + forward + MSE loss + backward `dX` & `dP` + optimizer update, with global `allow_tf32=False` and FP64 oracle parity verified on every shape).

### 4.1 Conv2d Suites 1–3 Headline Complete-Step Comparison (`channels_last`, RTX 6000 Ada `sm_89` & RTX 3070 `sm_86`)

On **RTX 6000 Ada (`sm_89`, native Linux)**, **every single tested shape across WideResNet, ResNet-50, ConvNeXt, and ViT beats Dense `nn.Conv2d + AdamW` CUDA Graph**:

| Shape (`channels_last`) | Atoms | Ada 6000 Dense (ms) | Ada 6000 Best FP32 (ms / vs Dense) | Ada 6000 Best BF16 (ms / vs Dense) | RTX 3070 Dense (ms) | RTX 3070 Best CST (ms / vs Dense) |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `wrn_16x32_k3` (`3x3`) | 144 | 0.103 | **0.087** (`auto`, **1.18x**) | **0.067** (`sd_bf16`, **1.54x**); `ch_v2_bf16` **0.096 (1.07x)** | 0.647 | 0.760 (`sd_bf16`, 0.85x; NCHW `sw_tf32` **0.131 / 1.16x**) |
| `wrn_32x64_k3_s2` (`3x3 s2`) | 288 | 0.158 | **0.102** (`sd`, **1.55x**); `ch_v1` **0.130 (1.21x)** | **0.076** (`sd_bf16`, **2.08x**); `ch_v2_bf16` **0.116 (1.36x)** | 1.817 | **0.486** (`sd_bf16`, **3.74x**); `ch_v2_bf16` **0.800 (2.27x)** |
| `wrn_64x64_k3` (`3x3`) | 432 | 0.233 | **0.110** (`sd`, **2.11x**); `ch_v1` **0.169 (1.38x)** | **0.067** (`sd_bf16`, **3.49x**); `ch_v2_bf16` **0.137 (1.71x)** | 2.260 | **0.327** (`ch_v1`, **6.92x**); `sw_bf16` **0.449 (5.04x)** |
| `wrn_64x128_k1_s2` (`1x1 s2`) | 512 | 0.090 | **0.072** (`auto`, **1.26x**) | **0.073** (`sw_bf16`, **1.23x**) | 1.006 | **0.737** (`sd_bf16`, **1.36x**); `ch_v1` **0.880 (1.14x)** |
| `wrn_128x128_k3` (`3x3`) | 576 | 0.345 | **0.133** (`sd`, **2.59x**); `ch_v1` **0.312 (1.11x)** | **0.070** (`sd_bf16`, **4.95x**); `ch_v2_bf16` **0.270 (1.28x)** | 1.598 | **0.316** (`sw_fp32`, **5.05x**); `ch_v2_bf16` **0.929 (1.72x)** |
| `rn50_64x64_k3` (`3x3`) | 576 | 0.295 | **0.174** (`sd`, **1.69x**) | **0.085** (`sd_bf16`, **3.46x**) | 0.479 | **0.212** (`sd_bf16`, **2.26x**); `sd_fp32` **0.304 (1.58x)** |
| `rn50_128x128_k3` (`3x3`) | 864 | 0.363 | **0.149** (`sd`, **2.43x**) | **0.081** (`sd_bf16`, **4.47x**) | 0.621 | **0.343** (`sw_bf16`, **1.81x**); `sw_fp32` **0.375 (1.65x)** |
| `rn50_256x256_k3` (`3x3`) | 1152 | 0.466 | **0.306** (`sd`, **1.52x**) | **0.128** (`sd_bf16`, **3.64x**) | 1.736 | **0.467** (`sd_bf16`, **3.72x**); `sd_fp32` **1.051 (1.65x)** |
| `rn50_512x512_k3` (`3x3`) | 1728 | 0.559 | 0.706 (`sd`, 0.79x; `sw_tf32` **0.496 / 1.13x**) | **0.208** (`sd_bf16`, **2.69x**, 2.0x less VRAM) | 1.327 | **0.755** (`sd_bf16`, **1.76x**, `35.8 vs 71.6 MiB`) |
| `rn50_256x512_k1` (`1x1`) | 2048 | 0.379 | **0.212** (`auto`, **1.79x**) | **0.131** (`sw_bf16`, **2.89x**) | 0.719 | **0.380** (`auto_bf16`, **1.89x**); `auto_fp32` **0.580 (1.24x)** |
| `rn50_512x2048_k1` (`1x1`) | 4096 | 0.401 | **0.344** (`nufft_fp32`, **1.16x**) | **0.261** (`nufft_bf16`, **1.53x**, `36.8 vs 53.2 MiB`) | 0.789 | 0.846 (`nufft_bf16`, 0.93x Dense / **15.70x vs Torch**) |
| `convnext_rgb_3x96_k4s4` (`4x4 s4`) | 384 | 0.122 | 0.125 (`auto`, 0.97x) | **0.105** (`sd_bf16`, **1.16x**) | 0.244 | 0.248 (`auto_fp32`, 0.98x Dense / **23.05x vs Torch**) |
| `vit_rgb_3x768_k16s16` (`16x16 s16`) | 3072 | 0.496 | 0.921 (`sw`, 0.54x; `sw_tf32` **0.467 / 1.06x**) | **0.412** (`sw_bf16`, **1.20x**) | 1.089 | 1.967 (`sw_bf16`, 0.55x Dense / **4.76x vs Torch**) |
| `convnext_96x96_k5_g4` (`5x5 g=4`) | 600 | 0.588 | **0.386** (`sd`, **1.52x**) | **0.202** (`sd_bf16`, **2.91x**) | 1.066 | **0.849** (`sw_fp32`, **1.25x**); `sd_bf16` **0.923 (1.15x)** |
| `convnext_192x768_k1` (`1x1`) | 2048 | 0.382 | **0.233** (`auto`, **1.64x**) | **0.150** (`sw_bf16`, **2.55x**) | 0.855 | **0.411** (`auto_bf16`, **2.08x**); `auto_fp32` **0.657 (1.30x)** |
| `convnext_768x192_k1` (`1x1`) | 2048 | 0.368 | **0.220** (`auto`, **1.67x**) | **0.138** (`sw_bf16`, **2.66x**) | 0.543 | **0.381** (`sw_bf16`, **1.42x**); `auto_bf16` **0.412 (1.32x)** |

*Note on RTX 3070 (`sm_86`) small-shape `wrn_64x64_k3` diagnostic*: A dedicated isolated `torch.profiler` check on `wrn_64x64_k3` (`channels_last`) confirmed that PyTorch fused `AdamW` spends `205.3 us` updating Dense's 36,864 weights (`0.3034 ms` total) vs `< 5 us` for `CSTAdamW` updating 2,160 atom scalars (`0.1673 ms` `sf_sw_fp32` = **1.81x**, `0.1239 ms` `sf_sw_bf16` = **2.45x**); the native Linux RTX 6000 Ada measurements above are free of Windows WSL2 WDDM clock/scheduling variance.

### 4.2 Conv2d Suite 4: Multi-Layer ResNet Stacks (20 & 48 Tables, `128c`, Mixed `3x3 + 1x1`, `channels_last`)

| Stack & Arm | Ada 6000 (ms) | Ada 6000 vs Dense | RTX 3070 (ms) | RTX 3070 vs Dense | Peak Alloc (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `20-layer` `dense_adamw_opt_only_graph` | 0.270 | 1.00x | 0.399 | 1.00x | 26.0 |
| `20-layer` `cst_adamw_opt_only_graph` | **0.006** | **41.64x** | **0.032** | **12.54x** | **1.8** (14.4x less) |
| `20-layer` `cst_rmsprop_opt_only_graph` | **0.004** | **70.41x** | **0.044** | **9.15x** | **1.6** (16.3x less) |
| `20-layer` `dense_adamw_full_graph` | 1.689 | 1.00x | 2.661 | 1.00x | 27.0 |
| `20-layer` `sf_sw_bf16_cst_adamw_full_graph` | **1.177** | **1.44x** | **2.161** | **1.23x** | **19.0** |
| `48-layer` `dense_adamw_opt_only_graph` | 0.494 | 1.00x | 0.811 | 1.00x | 77.3 |
| `48-layer` `cst_adamw_opt_only_graph` | **0.007** | **74.86x** | **0.037** | **21.90x** | **19.1** (4.0x less) |
| `48-layer` `cst_rmsprop_opt_only_graph` | **0.004** | **124.89x** | **0.027** | **30.53x** | **18.7** (4.1x less) |
| `48-layer` `dense_adamw_full_graph` | 3.588 | 1.00x | 6.015 | 1.00x | 78.3 |
| `48-layer` `sf_sw_bf16_cst_adamw_full_graph` | **2.801** | **1.28x** | **5.160** | **1.17x** | **20.1** (3.9x less) |

### 4.3 Live Ada Lovelace (`sm_89`) Verification of Phase 1 Linear, NUFFT & 48-Table Transformer Optimizers

Switching to the RTX 6000 Ada (`sm_89`, 48 GB / 96 MiB L2) also produced full live Ada Lovelace hardware measurements for Phase 1 (`benchmarks/cuda/linear/split_fourier_bench.py` Suites 3 & 4), where **every shape from `128x128` through `8192x8192` — including rectangular `512x2048` / `2048x512` — beat Dense `nn.Linear + AdamW`**:

| Shape / Stack | Batch | Atoms | Dense (ms) | Best CST FP32 (ms / vs Dense) | Best CST BF16 (ms / vs Dense) | Peak Alloc (CST vs Dense) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `128x128` | 32 | 256 | 0.109 | **0.058** (`rmsprop`, **1.88x**) | **0.045** (`sw_bf16`, **2.44x**) | 33.0 vs 16.7 MiB |
| `256x256` | 1536 | 1792 | 0.311 | **0.120** (`rmsprop`, **2.59x**) | **0.082** (`sw_bf16`, **3.79x**) | 48.0 vs 44.8 MiB |
| `512x512` | 1536 | 3584 | 0.386 | 0.417 (`rmsprop`, 0.93x) | **0.153** (`sw_bf16`, **2.52x**) | 72.2 vs 58.3 MiB |
| `512x2048` | 128 | 4096 | 0.298 | **0.253** (`nufft_fp32`, **1.18x**) | **0.199** (`nufft_bf16`, **1.50x**) | **46.6 vs 58.0 MiB** |
| `2048x512` | 128 | 4096 | 0.300 | **0.246** (`nufft_fp32`, **1.22x**) | **0.189** (`nufft_bf16`, **1.58x**) | **47.8 vs 58.1 MiB** |
| `4096x4096` | 64 | 32768 | 0.862 | **0.708** (`nufft_both`, **1.22x**) | **0.452** (`nufft_bf16`, **1.90x**, 269x Torch) | **61.5 vs 404.6 MiB** (6.6x) |
| `8192x8192` | 64 | 65536 | 4.049 | **1.413** (`nufft_eager`, **2.86x**) | **1.068** (`nufft_bf16`, **3.79x**) | **91.3 vs 1,512.8 MiB** (16.6x) |
| `48x(256x256)` Opt Only | 256 | 86016 | 0.495 | **0.013** (`cst_adamw` Graph, **39.37x**); Eager **0.186 (2.65x)** | **0.009** (`cst_rmsprop` Graph, **58.10x**) | **22.6–24.2 vs 64.7 MiB** |

## 5. Reproduction & Evidence Provenance

```bash
# Full Conv2d + Linear GPU regression suite
pytest -q tests/test_split_fourier_conv2d_cuda.py tests/test_cst_conv_fourier.py \
  tests/test_radius_channel_weight_cuda.py tests/test_cst_conv.py tests/test_split_fourier_cuda.py

# Conv2d benchmark suites (WideResNet, ResNet-50, ConvNeXt/ViT, 20 & 48-table stacks)
python -m benchmarks.cuda.conv2d.conv2d_bench --suite all --memory-format channels_last --steps 80 --warmup 15
```

Raw evidence files retained in git-ignored `output/conv2d-v2/` (RTX 3070 `sm_86`) and `output/ada6000-v2/` (RTX 6000 Ada `sm_89`):
- `output/conv2d-v2/src_conv2d_v2.tar.gz` (final Ada 6000 snapshot): SHA-256 `85ec4350371f32c9f332b23f3f56fd3a4543d5006562c60d1d6ceaeeebc67cdc`
- `output/conv2d-v2/results/channel_fourier_profile_rtx3070.json`: SHA-256 `ce841dcef11baadeec890dceba771eb847102b978e850a62089382993483acd3`
- `output/conv2d-v2/results/bench_conv2d_wideresnet_rtx3070_v2.json`: SHA-256 `ad688589a3e918cb800cdb3b96b786d78d8666ae4e7f782df534d0b5d403373c`
- `output/conv2d-v2/results/bench_conv2d_resnet50_rtx3070_v2.json`: SHA-256 `a380743761575ffe08831a9b14e8e8d6e69c5411582e094c4845cbecc50a1cbc`
- `output/conv2d-v2/results/bench_conv2d_convnext_rtx3070_v2.json`: SHA-256 `5e59541a74a1490159c0eca177ee393255be577143346fa394b5f7b3075277c3`
- `output/conv2d-v2/results/bench_conv2d_multilayer_rtx3070_v2.json`: SHA-256 `2912f1c3b293c33bb9755375568551e92553bac7c868de749de9305c1a775631`
- `output/conv2d-v2/results/sass_6arch_conv2d_v2.json`: SHA-256 `c543199f8bab154627026665cc3e23c658ec70dc1c8b5429168ef8ccd3aa1920`
- `output/ada6000-v2/results/bench_conv2d_wideresnet_ada6000.json`: SHA-256 `d2d8201b682be7c252dd2cd80adfa9ae5ccff98a46c2adbdf800b263ae7b132c`
- `output/ada6000-v2/results/bench_conv2d_resnet50_ada6000.json`: SHA-256 `20f5036735c2d8bdd929da3d35714afa9ae9c2d8c3b2e78ea018575e4706a0f7`
- `output/ada6000-v2/results/bench_conv2d_convnext_ada6000.json`: SHA-256 `2e7077dbc6193acb284f3be969fcd729858fe2fd48e150b779da9939b8bb79c3`
- `output/ada6000-v2/results/bench_conv2d_multilayer_ada6000.json`: SHA-256 `2d521ead7393d133d6b2b09c19e0a4bb7a30b6a3ed7af40604126376d33a74c0`
- `output/ada6000-v2/results/bench_linear_moment_opt_ada6000.json`: SHA-256 `d7c00bf3be415d7372db6bfb5996f47532747732e2158f2a91e866c1071a46c4`
- `output/ada6000-v2/results/bench_linear_multilayer_ada6000.json`: SHA-256 `57e93c0c6ce681908ffd22d2e8fc0db2d26b4666ef76c5b4b7d3cede91bdab5d`
