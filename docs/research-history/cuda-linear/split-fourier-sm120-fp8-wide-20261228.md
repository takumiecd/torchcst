# 3B/8B wide 1-pass pruned FFTs and CUDA-Graph-safe dynamic FP8 (E4M3) spectral GEMM on RTX PRO 6000 (SM120a)

English (canonical) | [日本語](split-fourier-sm120-fp8-wide-20261228.ja.md)

This change extends the opt-in `nufft_weight_packed` Split Fourier CUDA path to 3B/8B-class widths (`3072`, `12288`, `16384`) using single-pass shared-memory mixed-radix transforms on SM89/SM120a (`<= 99 KiB` opt-in SMEM) and adds CUDA-Graph-safe dynamic per-tensor FP8 (`E4M3`) spectral GEMM plans (`SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8`, `SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8`) for Ada/Hopper/Blackwell GPUs (`SM >= 8.9`). Default selectors are unchanged.

Because `nufft_weight_packed` multiplies in the orthonormal half-bin Fourier basis `U_n`, spatial channel outliers are delocalized before quantization. Only the spectral GEMM operands (`W_hat`, `X_hat`, `dY_hat`) are quantized to 1-byte `float8_e4m3fn` with device-resident FP32 scales, while Atom parameters `p`, parameter gradients `dP`, `CSTAdam` states, and NUFFT grid transforms remain FP32. On an NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`SM120a`, CUDA 12.9, PyTorch 2.9.1+cu128), full training steps (forward + backward + FP32 `CSTAdam`) fit an **8B-class All-CST SwiGLU stack** (`D=4096, d_ff=12288, L=32`, 23.8× backbone compression) in **`10,922.8 MiB` without gradient checkpointing** (`7,210.9 MiB` with checkpointing) and a **32B-class stack** (`D=6144, d_ff=16384, L=64`, 32.9× compression) in **`20,819.4 MiB`** with checkpointing.

## What changes

1. **Single-pass SMEM pruned vertical/horizontal FFT and large half-bin transforms for `3072`, `12288`, `16384`**:
   - `weight_grid_columns.cuh`: adds `N == 6` to `pruned::small`, templates `Column<R, B, Adj, Cols>` (`Cols = 4` for `512..8192`, `Cols = 2` for `12288` [`R=18, B=16`, `72.25 KiB`] and `16384` [`R=24, B=16`, `96.25 KiB <= 99 KiB`]), widens pointer arithmetic to `int64_t`, and adds `3072`, `12288`, `16384` dispatch.
   - `weight_grid_rows_pairs.cuh`: extends `RowPair<R, B, Adj>` to `R in {18, 24}`, `Threads <= 768`, and `bytes <= 99 KiB` (`12288` = `72.4 KiB`, `16384` = `96.4 KiB`), and eliminates duplicate `hi[U]/lo[U]` register arrays in `fused_rows_pairs_fwd` by storing in-place into `x[0]/x[1]`.
   - `half_bin_large.cuh` & `half_bin_transform.cuh`: adds exact radix-2×12 (`N=24`) and radix-2×16 (`N=32`) small butterflies and dynamic SMEM opt-in launch (`48.1 KiB` for `12288`, `64.1 KiB` for `16384`) so activations at 3B/8B widths stay single-pass without cuFFT fallback.
2. **CUDA-Graph-safe dynamic per-tensor FP8 (`E4M3`) spectral GEMM (`fp8_gemm.cuh`)**:
   - Vectorized `amax` reduction (float bit-pattern `atomicMax`, zero host sync) + `E4M3` quantization (`__nv_cvt_float2_to_fp8x2`) + coalesced 32×32 SMEM tiled transpose and fused transpose+quantize kernels with transparent 16-column zero-padding for arbitrary batch sizes.
   - `cublaslt_fp8_gemm`: strict `TN` column-major `CUDA_R_8F_E4M3 × CUDA_R_8F_E4M3 -> CUDA_R_16BF/CUDA_R_32F` via PyTorch's `at::cuda::getCurrentCUDABlasLtHandle()` and workspace, `CUBLASLT_MATMUL_DESC_FAST_ACCUM=1` (with heuristic fallback), device-resident FP32 scale pointers, and thread-safe algorithm caching.
   - `executor.py`: resolves `libcublasLt` link flags across pip `nvidia-cublas` wheels, conda, and system CUDA; `_SplitFourierPackedGridFn` saves 1-byte `float8_e4m3fn` `x_hat` (and optional `w_hat`) plus 1-element FP32 scales.
   - `recipe.py`, `plans.py`, `algorithm.py`, `__init__.py`: adds `precision="fp8"` strictly scoped to `nufft_weight_packed` and gated to `compute_capability >= (8, 9)` (rejecting Ampere SM80/SM86 cleanly while supporting both FP32 and native BF16 activation I/O with FP32 parameters).

## Blackwell SM120a verification (`sm120_fp8_01`)

Verified on an NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`97,887 MiB`, `SM120a`, `188` SMs, `sharedMemPerBlockOptin = 101,376 B`, CUDA compiler `12.9.86`, PyTorch `2.9.1+cu128`, Python `3.13.11`).

### Independent FP64-oracle accuracy (`batch = 32, atoms = 129`)

| Shape | Plan | Saved `W_hat` | Saved `X_hat` dtype | `Y` rel L2 | `dX` rel L2 | `dP` max rel L2 (5 cols) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `3072×3072` | `packed_noretain_fp32` | 0 | `float32` | `2.23e-6` | `2.23e-6` | `2.89e-6` |
| `3072×3072` | `packed_noretain_bf16io` | 0 | `bfloat16` | `3.32e-3` | `3.75e-3` | `3.33e-3` |
| `3072×3072` | `packed_noretain_fp8` | 0 | `float8_e4m3fn` | `3.77e-2` | `3.79e-2` | `4.17e-2` |
| `12288×4096` | `packed_noretain_fp32` | 0 | `float32` | `2.19e-6` | `2.22e-6` | `2.55e-6` |
| `12288×4096` | `packed_noretain_bf16io` | 0 | `bfloat16` | `3.26e-3` | `4.16e-3` | `3.15e-3` |
| `12288×4096` | `packed_noretain_fp8` | 0 | `float8_e4m3fn` | `3.68e-2` | `3.81e-2` | `3.96e-2` |
| `4096×12288` | `packed_noretain_fp32` | 0 | `float32` | `2.22e-6` | `2.19e-6` | `2.76e-6` |
| `4096×12288` | `packed_noretain_fp8` | 0 | `float8_e4m3fn` | `3.66e-2` | `3.75e-2` | `4.10e-2` |
| `16384×4096` | `packed_noretain_fp32` | 0 | `float32` | `2.25e-6` | `2.20e-6` | `3.04e-6` |
| `16384×4096` | `packed_noretain_bf16io` | 0 | `bfloat16` | `3.83e-3` | `4.13e-3` | `3.04e-3` |
| `16384×4096` | `packed_noretain_fp8` | 0 | `float8_e4m3fn` | `3.86e-2` | `3.71e-2` | `4.19e-2` |
| `4096×16384` | `packed_noretain_fp32` | 0 | `float32` | `2.23e-6` | `2.19e-6` | `2.84e-6` |
| `4096×16384` | `packed_noretain_fp8` | 0 | `float8_e4m3fn` | `3.79e-2` | `3.70e-2` | `4.19e-2` |

`packed_retain_fp8` matched `packed_noretain_fp8` identically on all tested shapes with `saved_w = 1` (`float8_e4m3fn`) vs `saved_w = 0`.

### Full training-step peak VRAM (SwiGLU All-CST stacks, `qk28/vo28/ffn112`, FP32 `CSTAdam`)

| Stack | Dense equiv backbone | CST params | Compression | Precision (`noretain`) | Checkpoint | Peak Alloc MiB | Peak Reserved MiB |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `D=2048, d_ff=8192, L=32`, 1536 tok | `2.15B` | `146.9M` | `14.6×` | BF16-IO | No | `8,389.0` | `8,704.0` |
| `D=2048, d_ff=8192, L=32`, 1536 tok | `2.15B` | `146.9M` | `14.6×` | **FP8** | No | **`7,451.9`** | **`7,574.0`** |
| `D=3072, d_ff=8192, L=32`, 1536 tok | `3.62B` | `220.4M` | `16.4×` | BF16-IO | No | `10,901.6` | `11,678.0` |
| `D=3072, d_ff=8192, L=32`, 1536 tok | `3.62B` | `220.4M` | `16.4×` | **FP8** | No | **`9,678.5`** | **`10,270.0`** |
| `D=4096, d_ff=12288, L=32`, 1024 tok | `6.98B` | `293.9M` | `23.8×` | BF16-IO | No | `12,079.5` | `12,416.0` |
| `D=4096, d_ff=12288, L=32`, 1024 tok | `6.98B` | `293.9M` | `23.8×` | **FP8** | No | **`10,922.8`** | **`11,288.0`** |
| `D=4096, d_ff=12288, L=32`, 1024 tok | `6.98B` | `293.9M` | `23.8×` | **FP8** | Yes | **`7,210.9`** | **`7,742.0`** |
| `D=6144, d_ff=16384, L=64`, 512 tok | `28.99B` | `881.6M` | `32.9×` | **FP8** | Yes | **`20,819.4`** | **`21,854.0`** |

> [!NOTE]
> The shared RTX PRO 6000 had 91–96% concurrent compute utilization from another container during this verification pass (`~88 GiB` VRAM free). Compilation, FP64-oracle accuracy, CUDA Graph replay correctness, and steady-state peak VRAM are deterministic and unaffected; clean isolated latency benchmarks comparing FP8 vs BF16 vs Dense on SM120a and SM89 are intentionally deferred until an idle GPU is available.

## Validation and provenance

- **CPU suite (`tools.kernel_dev test --suite cpu`)**: `2,346 passed, 1,814 skipped, 1,505 deselected` (`0` failures).
- **Declaration checks (`tools.kernel_dev check`)**: PASS.
- **Blackwell SM120a GPU pytest (`--run-slow`)**:
  - `tests/test_split_fourier_compact.py`: **`111 passed`** (`9.37 s`, `0` failures), covering `3072×3072`, `12288×4096`, `4096×12288`, `16384×4096`, `4096×16384` (FP32 & BF16-IO + Graph replay) and all FP8 `E4M3` oracle, 1-byte saved-state, and CUDA Graph replay tests.
  - `tests/test_split_fourier_cuda.py`: **`328 passed`** (`14.15 s`, `0` failures).
  - Total: **`439 / 439` SM120a GPU tests passed**.

```text
sm120_audit_01.json  e22659b9862085ed301565c113fb0f3a60ef72ef9889679db919abaff4dec075
sm120_run_slow.log   550a666aaa4e9725973e78e4f221c14b830edc01d669981d2d592ccdab0463b3
```
