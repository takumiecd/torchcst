# B300 (SM103a) Split-Fourier CUDA Kernels, Fused Orthonormal-Frame `CSTAdamW`, Lazy `AtomState`, and `torch.compile` Integration

English (canonical) | [日本語](split-fourier-b300-sm103a-opt-20261229.ja.md)

This change optimizes the full Split-Fourier training stack (`torchcst` linear kernels, runtime state/dispatch, `torch.compile` / CUDA Graph compatibility, and fused orthonormal-frame `CSTAdamW`) on NVIDIA B300 SXM6 AC (`SM103a`, CUDA `13.0`, PyTorch `2.9.1+cu130`). It merges the `SM120a` FP8 wide-FFT path (`f3a592f7`) and native orthonormal-frame `CSTAdamW` (`e56a62fd`), preserves all mathematical contracts and default selectors, and delivers **1.65×** faster 4B (`1,814 → 1,099 ms/step`) and **2.08×** faster 8B (`3,530 → 1,695 ms/step`, beating 8B Full Dense BF16 at `1,762 ms/step` and 8B Full Dense FP8 at `1,929 ms/step` on 1× B300) end-to-end training steps, with a **60×–82.5×** faster backbone optimizer (`OptCST = 2.81 ms` at 4B, `3.73 ms` at 8B vs Dense `168.5 / 307.8 ms`).

## What changes

### 1. Split-Fourier CUDA kernels & FP8 spectral GEMM (`SM103a` / Blackwell)
- **`hopper_blackwell_mma.cuh`**: Fixes `TCGEN05` (`SM100+` / `SM103a`) feature-guard compilation cleanly under NVCC 13.0.
- **CUDA-Graph-safe static caching & attribute setup**: Caches `v_roots`, `h_roots`, `scales`, and `hb_phases` per `(device, shape)` and replaces repeated `cudaFuncSetAttribute` host calls with lock-free `std::atomic<uint64_t>` bitmasks across `weight_grid_columns.cuh`, `weight_grid_rows_pairs.cuh`, `half_bin_large.cuh`, and `half_bin_transform.cuh`.
- **Single full `[no, ni]` `dW_hat` GEMM & 228 KiB SMEM tuning**: Consolidates split spectral gradient GEMMs into a single `[no, ni]` GEMM, widens `weight_grid_columns.cuh` to `Cols = 4/8` exploiting B300's `228 KiB` opt-in SMEM, upgrades `half_bin_large.cuh` to 128-bit `uint4`/`float4` SMEM staging, and removes redundant reads in `rows_pairs_bwd`.
- **`fp8_gemm.cuh`**: Uses Blackwell-native `CUBLASLT_MATMUL_DESC_FAST_ACCUM = 0` (`SM >= 10.0`), 64 MiB cuBLASLt workspace, top-8 heuristic plan search with thread-local plan cache, 4×4 `__byte_perm` register-tiled transpose, fused `dual_quantize_and_transpose_fp8`, and zero-copy `[B, ni]` `x_hat_t_fp8`.
- **`weight_grid_gather.cuh`**: Fixes `16384×16384` indexing width and introduces a 2-pass parallel block-scan gather.
- **CUDA-Graph-safe dual-stream overlap & `torch.library.custom_op`**: Overlaps spectral `W_hat` materialization with `X_hat` transform safely inside CUDA Graph capture, and adds lazy `torch.library.custom_op` + `PreparedSplitFourierLinear` for `torch.compile(fullgraph=True)` without graph breaks.

### 2. Runtime, `AtomState`, and fused `CSTAdamW`
- **Lazy `AtomState` identity maps**: Defers `_row_to_id` / `_id_to_row` allocation when `layout_version == 0` and uses a single `_ReadParameter` read-lease on the hot forward path.
- **LR-scheduler-safe fast cache & consolidated multi-tensor `CSTAdamW`**: Adds CPython `dict_version`-keyed `_FusedFourierFastCache` invalidation so per-step cosine LR multipliers take effect immediately; caches `CSTAdamW._groups_for_step()`; defaults ordinary CUDA `AdamW` to `fused=True`; supports FSDP2 `Shard(0)` `DTensor.to_local()`.
- **`fused_split_fourier_adam.cu`**: Adds `sm_103a` support, template-specialized `orthonormal_frame=True` kernel, Algorithm 1 (`||w||_2 <= 0.5`) conic polynomial reducing `6 → 2` `sincosf` calls per atom, `float4` SMEM `[128, 5]` staging, and widens `kMaxHeteroTables` to `224` so all 224 CST weight tensors of a 32-layer 4B/8B model step in a **single kernel launch**.

## NVIDIA B300 (`SM103a`) verification

Verified on an NVIDIA B300 SXM6 AC (`SM103a`, compute capability `[10, 3]`, CUDA `13.0`, PyTorch `2.9.1+cu130`, `TRITON_PTXAS_PATH=/opt/share/modules/cuda/13.0.2/bin/ptxas`).

### End-to-end 4B & 8B 4-quadrant training throughput (`32,768` tok/step, `seq_len=1024`, `--compile-ops`)

| Scale | Arm / Precision | Layout (`mb×ga`, `gc`) | Step (ms) | Tok/s | Peak Alloc (GiB) | Peak Res (GiB) | `OptOrd` (ms) | `OptCST` (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B** (`15.96×` comp) | **All-CST FP8** | `32×1, gc=OFF` | **`1,098.57`** | **`29,827.9`** | **`113.70`** | `118.18` | `6.30` | **`2.81`** |
| **4B** (`15.96×` comp) | All-CST BF16 | `32×1, gc=OFF` | `1,182.08` | `27,720.6` | `139.66` | `146.19` | `6.34` | `2.82` |
| **4B** | Full Dense BF16 | `32×1, gc=OFF` | `870.74` | `37,632.5` | `154.42` | `156.77` | `168.52` | — |
| **4B** | Full Dense FP8 (per-tensor, compiled) | `32×1, gc=OFF` | `1,053.28` | `31,110.4` | `149.40` | `153.37` | `159.61` | — |
| **8B** (`23.20×` comp) | **All-CST FP8** | `32×1, gc=OFF` | **`1,694.87`** | **`19,333.7`** | `155.92` | `160.71` | `8.22` | **`3.73`** |
| **8B** (`23.20×` comp) | All-CST BF16 | `32×1, gc=OFF` | `1,900.08` | `17,245.6` | `191.87` | `199.14` | `8.32` | `3.76` |
| **8B** | Full Dense BF16 | `32×1, gc=ON` | `1,761.86` | `18,598.5` | `101.27` | `109.03` | `307.82` | — |
| **8B** | Full Dense FP8 (per-tensor, compiled) | `32×1, gc=ON` | `1,928.90` | `16,987.9` | `101.39` | `109.41` | `302.35` | — |
| **8B** (`23.20×` comp) | **All-CST FP8 (low-VRAM)** | `16×2, gc=ON` | `2,925.94` | `11,199.1` | **`21.04`** | **`28.85`** | `8.21` | `3.73` |
| **8B** | Full Dense BF16 (low-VRAM) | `16×2, gc=ON` | `1,797.26` | `18,232.2` | `107.10` | `111.01` | `306.89` | — |

- Compared to pre-optimization baselines (`4B All-CST FP8`: `1,814.0 ms/step`; `8B All-CST FP8`: `3,529.5 ms/step`), this stack achieves **1.65×** (4B) and **2.08×** (8B) end-to-end speedups.
- At **8B**, All-CST FP8 fits **without gradient checkpointing** (`155.9 GiB` alloc) and beats both Full Dense BF16 (`1,761.9 ms/step`, `gc=ON`) and Full Dense FP8 (`1,928.9 ms/step`, `gc=ON`) in real wall-clock throughput on 1× B300; with `gc=ON` (`16×2`), All-CST FP8 consumes **`21.04 GiB`** vs Dense's **`107.10 GiB`** (**`5.09×` less VRAM**).
- Exact **4B 1,000-step (`32.8M` tok, `524,288` val tok)** FP8 vs BF16 parity on FineWeb-Edu: `4b_b300_all_fp8` = **`4.68335` CE** (`108.13` PPL) vs `4b_b300_all_bf16_524k` = **`4.68343` CE** (`108.14` PPL, `0.00008` CE diff — zero FP8 degradation, beating 4B Full Dense `4.7290` CE).

## Validation and provenance

- **CPU test suite**: **`2,456 passed, 0 failed`**.
- **Declaration checks (`python -m tools.kernel_dev check`)**: **PASS** (`catalog_sha256: 4e2913a7b75dc58b7ba75141203daa82418e38037ee815aa8684dbc0a9d7f6ed`).
- **Real B300 `SM103a` CUDA test suite** (`commit 9c68bb87` + lint-only `f3722138`): **`373 / 373` passed, `0` failed**, including `44` new B300 optimization, FP64-oracle parity, CUDA Graph capture/replay, `torch.compile(fullgraph=True)`, and heterogeneous `CSTAdamW` GradScaler tests (`tests/test_split_fourier_b300_opt.py`, `tests/test_split_fourier_compact.py`, `tests/test_split_fourier_cuda.py`, `tests/test_native_cst_adamw.py`).

```text
bench_4b_mb32_ga1_gc0_compile.json       7243c9882b2e0b6810d43758272cb1170a838e3d6c877c64e4409bc4c5a3734f
bench_4b_dense_fp8_fair_mb32_ga1_gc0.json b3e83d6075001cac2125a9d6103d5dd5f774f5e72294924899d67de7ae4e2b08
bench_8b_cst_mb32_ga1_gc0_compile.json   e94cf2d823b55b80fb81c74e369473dc58e7075a513b31135e67c9df0f67921b
bench_8b_dense_mb32_ga1_gc1_compile.json 41cc0a09d34c24c1b7f27fb17d78769f144b29f950f194b1e39f4e71e50477ea
bench_8b_dense_fp8_fair_mb32_ga1_gc1.json 79a53e693ccbb239544a4608c330a54c642b1edda1c1c53dc6c144d860a9817d
bench_8b_mb16_ga2_gc1_compile.json       d14c0b9b05ad5899036b9d86c25b11775c1d7e003711292588d0a34157a099cf
4b_b300_all_bf16_524k/summary.json       9d0a861d4a7954973ee2461ba062fb71a4af6971ea79f9e6ee78bc3f2b09178f
```
