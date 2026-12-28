# Pruned 2-plane Split Fourier weight grids, zero-W_hat streaming, and native BF16 activation I/O on RTX 6000 Ada

English (canonical) | [日本語](split-fourier-pruned-grid-bf16io-20261228.ja.md)

For large-width Split Fourier projections (`D = 512..2048` FFN `4D x D` / `D x 4D` and Attention `D x D`), use the opt-in `nufft_weight_packed` plan in `bf16` precision (`SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16` when step speed is primary, or `SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16` with `retain_weight=False` when multi-layer memory is primary). The default selector is unchanged.

Compared with the initial full-grid FP32 `nufft_weight` baseline (`kg11`, `14.601 / 13.889 ms` eager at `8192 x 2048` / `2048 x 8192` with `112D` Atoms), `nufft_weight_packed` (`bf16`) reaches **`2.65–2.85 ms`** per single-layer update with native BF16 activation I/O (**5.0–5.5× faster**, within **`1.26–1.56×`** of matched BF16 Dense FFN and **`1.12×`** of matched BF16 Dense `2048 x 2048` Attention). Across a 32-layer `D = 2048` All-CST Transformer stack (192 CST projections, 1.61B-equivalent Dense parameters vs 115.6M CST parameters), `retain_weight=False` with native BF16 activation I/O reduces peak allocated training memory from **`25,219.9 MiB`** (matched BF16 Dense) to **`6,507.9 MiB`** (**`3.88×` smaller**, saving `18.7 GiB`) while keeping all atom parameters, gradients, and `CSTAdam` states in FP32.

## What changes

1. **Compact 3n/8 grids and packed half-bin basis (`nufft_weight_compact`, `nufft_weight_packed`)**:
   - Reduces the NUFFT oversampling grid from `n/2` to `3n/8` (`M = 3n/8`, 8-tap Kaiser–Bessel window) for axes `>= 512` divisible by 64 (`split_fourier_nufft_v1` approximate semantics).
   - `nufft_weight_packed` keeps the synthesized weight directly in the orthonormal half-bin spectral basis `W_hat = U_o W U_i^T` and transforms activations once per projection (`X_hat = X U_i^T`, `Y = (X_hat W_hat^T) U_o`), avoiding 2-D spatial weight transforms.
2. **Pruned vertical/horizontal mixed-radix FFTs and single-pass large half-bin transforms**:
   - Eliminates the omitted middle third of vertical frequencies (`weight_grid_columns.cuh`) and fuses horizontal pruned FFTs with spectral pair assembly (`weight_grid_rows_pairs.cuh`).
   - Adds single-pass shared-memory half-bin transforms (`half_bin_large.cuh`) for `N in {1536, 2048, 3072, 4096, 6144, 8192}` with in-place support (`spectral_to_spatial(y, y)`).
   - Unlocks pruned vertical FFT across all `SM >= 8.0` architectures (Ampere, Ada, Hopper, Blackwell B200/B300, RTX PRO 6000 SM120a) guarded by per-shape opt-in shared memory capacity (`required_smem_bytes(no)`).
3. **2-plane interleaved `float4` streaming, split taps/carriers, and zero-`W_hat` (`retain_weight=False`)**:
   - Streams two complex planes `(b, c)` at a time as interleaved `[mo, mi, 2]` / `[no/4, mi, 2]` (`float4` 128-bit `STG.128`/`LDG.128`), cutting transient complex grid scratch by 4× so active buffers stay L2-resident on Ada.
   - Moves FP64 range reduction and `sincosf` carrier evaluation to a 1-thread-per-atom `AtomPrep` kernel (`prep_atoms_fp64_kernel`) and splits `taps[A, 16]` + `carriers[4, A, 4]` to cut spread memory reads by 37.5%.
   - Supports `retain_weight=False` with strictly zero retained `[no, ni]` weight matrices across layers (`saved_weights == 0`), recomputing transient `W_hat` during backward while sharing `AtomPrep`, FFT roots, and interleaved pair scratch with `dP`.
   - Extends pruned vertical/horizontal FFT and streaming to square `D x D` (`512..2048`) Attention projections.
4. **Native BF16 activation I/O with FP32 atom parameters (`kz41`)**:
   - Adds optional `parameter_dtype` (with `resolved_parameter_dtype` preserving `dataclasses.replace(ctx, dtype=...)` compatibility) to `LinearContext`, mirroring `Conv2dContext`.
   - Allows `bfloat16` activations (`x -> y`, `dy -> dx`) with `float32` atom parameters, `dP`, and `CSTAdam` under Split Fourier `precision="bf16"`, while non-BF16 algorithms and `fp32_exact`/`tf32` recipes continue to reject mismatched dtypes.
   - Writes BF16 `y` and `dx` directly from `cublasGemmEx` and runs in-place BF16 `spectral_to_spatial`, avoiding transient FP32 activation buffers and halving inter-layer activation memory.

## Matched single-layer results (`kz41`, FP32 activation I/O)

Job `kz41` ran on an NVIDIA RTX 6000 Ada Generation (`49,140 MiB`, SM `8.9`, driver `570.86.15`, Python `3.13.11`, PyTorch `2.9.1+cu128`, CUDA `12.8`, CUDART `12090`, Triton `3.5.1`) using the matched FFN harness (`112D` Atoms, `tokens = 1,536`, `CSTAdam` vs fused Dense `Adam`, `lr = 0.001`, zero weight decay). All 144 CUDA Graph replays (`48 x 3` modes) passed with `0` failures and `0` warnings.

### Worst relative L2 error vs FP32 reference (`kz41`, 48 replays per mode)

| Mode | FP32 exact | TF32 | BF16 |
| --- | ---: | ---: | ---: |
| `nufft_weight` (full) | `5.60e-7` | `2.96e-4` | `2.63e-3` |
| `nufft_weight_compact` | `7.30e-7` | `2.96e-4` | `2.63e-3` |
| `nufft_weight_packed` | `6.10e-7` | `2.96e-4` | `2.37e-3` |

### BF16 speed and memory ratios (`kz41`, median of up/down projections)

| Width `D` | Mode | `packed` vs `full` speed | `packed` / matched Dense time | `packed` / `full` max alloc |
| ---: | --- | ---: | ---: | ---: |
| 512 | Eager / Graph | `1.01×` / `1.11×` | `1.20×` / **`1.01×`** | `0.871×` / `0.875×` |
| 1024 | Eager / Graph | `1.51×` / `1.59×` | `1.42×` / `1.38×` | `0.667×` / `0.669×` |
| 1536 | Eager / Graph | `2.28×` / `2.05×` | **`1.18×`** / `1.37×` | `0.561×` / `0.561×` |
| 2048 | Eager / Graph | `2.18×` / **`2.56×`** | `1.51×` / **`1.30×`** | **`0.429×`** / **`0.429×`** |

## Native BF16 activation I/O & 32-layer stack results (`kp41`)

Job `kp41` ran on the same RTX 6000 Ada (`tokens = 1,536`, 5 timed steps after warmup, all outputs/parameters finite).

### Single-layer FP32-IO vs Native BF16-IO (`kp41`, ms per complete step)

| Projection (`no x ni`, Atoms) | Dense BF16-IO (Eager / Graph) | Packed Retain FP32→BF16-IO (Eager) | Packed Retain FP32→BF16-IO (Graph) | Retain / Dense (Graph) | NoRetain BF16-IO (Eager / Graph) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8192 x 2048` (`229,376`) | `1.799 / 1.866` | `2.979 → 2.647` (−11.1%) | `2.917 → 2.701` (−7.4%) | `1.45×` | `3.377 / 3.926` |
| `2048 x 8192` (`229,376`) | `1.724 / 1.831` | `2.852 → 2.590` (−9.2%) | `2.974 → 2.850` (−4.2%) | `1.56×` | `3.740 / 3.881` |
| `6144 x 1536` (`172,032`) | `1.271 / 1.269` | `1.959 → 1.782` (−9.0%) | `1.849 → 1.593` (−13.8%) | **`1.26×`** | `2.171 / 2.026` |
| `1536 x 6144` (`172,032`) | `1.285 / 1.242` | `1.808 → 1.733` (−4.1%) | `1.786 → 1.587` (−11.1%) | **`1.28×`** | `2.156 / 2.208` |
| `2048 x 2048` (`57,344`) | `0.616 / 0.562` | `0.885 → 0.839` (−5.2%) | `0.675 → 0.628` (−7.0%) | **`1.12×`** | `1.002 / 0.776` |

### 32-layer stack (`D = 2048, L = 32, tokens = 1,536`, `kp41`)

| Stack | Arm | Params (MiB) | Step ms | Peak Alloc MiB | Peak Res MiB | Alloc Ratio vs Dense |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32L FFN (`D=2048`) | `dense_bf16_io` | 4,096.5 | 160.8 | 17,025.8 | 21,948.0 | `1.00×` |
| 32L FFN (`D=2048`) | `packed_retain_bf16_io` | 280.5 | 236.5 | 5,987.7 | 7,398.0 | **`2.84×` smaller** |
| 32L FFN (`D=2048`) | `packed_noretain_bf16_io` | 280.5 | 295.7 | **3,976.0** | 5,208.0 | **`4.28×` smaller** |
| 32L All-CST Transformer (`D=2048`) | `dense_bf16_io` | 6,145.0 | 247.7 | 25,219.9 | 27,430.0 | `1.00×` |
| 32L All-CST Transformer (`D=2048`) | `packed_retain_bf16_io` | 441.0 | 370.1 | 9,537.7 | 11,060.0 | **`2.64×` smaller** |
| 32L All-CST Transformer (`D=2048`) | `packed_noretain_bf16_io` | 441.0 | 464.7 | **6,507.9** | 7,924.0 | **`3.88×` smaller** |

4-layer `D = 2048` parity (`retain` vs `noretain`, `saved_weights = 8 vs 0`): FP32-IO `rel_l2_y = 5.66e-4`, `rel_l2_dx = 8.22e-4`, `max_rel_l2_dp = 2.53e-3`; BF16-IO `rel_l2_y = 4.08e-3`, `rel_l2_dx = 4.48e-3`, `max_rel_l2_dp = 7.98e-3`. Note that `kp41` ran the single-layer CUDA Graph section in the same process before the multi-layer stack (~488 MiB constant allocator pool offset across all arms).

## Validation and provenance

- **CPU suite (`tools.kernel_dev test --suite cpu`)**: `2,344 passed, 1,803 skipped, 1,492 deselected` (`0` failures).
- **Declaration checks (`tools.kernel_dev prepare` & `check`)**: PASS.
- **Distribution build (`uv build`)**: sdist and wheel built cleanly.
- **GPU pytest on RTX 6000 Ada (`kz41`)**: all 262 tests in `test_split_fourier.py`, `test_split_fourier_cuda.py`, `test_split_fourier_nufft_weight.py` and all 87 tests (`--run-slow`) in `test_split_fourier_compact.py` passed, including FP64 oracle validation (`Y`, `dX`, all 5 `dP` columns), zero-`W_hat` saved-tensor checks, hot-tile overflow & ordered gather stress tests, and native BF16-IO CUDA Graph replays.

```text
kz40 dc04dfced354ffad7759d3711578e497b1872d58 24b9b19a3a7fe50aaba758e3f1bfa0a678e9ec7be2c710ad18339f7d2fcf57ac (results)
kp40 dc04dfced354ffad7759d3711578e497b1872d58 6ac44f6e07bdbe62b90c492dea55226a855b2781f1f6bab614a27f9dac6cde52 (results)
kz41 da6ceda1153606a3483f57d37300500cfc4c3304 96f729f4f9325d5a2e35982fbafe10fdb1d80a127fe364804907244d6d230acd 7d5b0632d2ab6005d65047c8d33627d4b1b17b502638a0772d477a7be5f094de
kp41 da6ceda1153606a3483f57d37300500cfc4c3304 99d56335592a8e0d463b487a6aa7c07bdcc573539338c2203f2d277cc1912812 bc9383469b08893b29b1ba3b47fbacfaf00adafde058574c395b67d15264fa79
```
