# Split Fourier Moment-Transport Fused CUDA Optimizers & v5.1 Linear/NUFFT Kernels

**English** | [日本語](split-fourier-moment-cuda-20261225.ja.md)

This note records the Round-3 through Round-5 (`v5.1`) optimization campaign unifying the model-wide Split Fourier moment optimizers (`CSTAdam`, `CSTAdamW`, `CSTRMSprop` from PR #186) with the multi-architecture Split Fourier CUDA linear & NUFFT backend (PR #185) across Ampere (`sm_80`/`sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90a`), Datacenter Blackwell (`sm_100a`), and Workstation Blackwell (`sm_120a`).

## 1. Key Mathematical & Kernel Breakthroughs

### 1.1 Exact $O(1)$ Closed-Form Axis Overlap & Single-Launch 64-Table Fused Optimizers
In PR #186, computing the atom-local cross-Gram overlap `_overlap(new, old, width)` formed `[chunk, width // 2]` spectral tensors ($O(A \cdot n)$ compute and memory). Because the Split Fourier half-bin frequencies $\omega_k = (2k+1)\alpha$ ($\alpha = \frac{\pi}{n h_n}$) and piecewise-constant half-band signs $b_k \in \{+1, -1\}$ split cleanly into two uniform bands of size $m = n / 4$ centered at $\mu_+ = m$ and $\mu_- = 3m$, all 9 entries of `_overlap` reduce to an **exact $O(1)$ closed-form identity** via the shared real envelope

$$
U(\theta_r) = \frac{\operatorname{sinc}(m\theta_r)}{\operatorname{sinc}(\theta_r)}, \qquad \theta_r = \alpha(c_{\mathrm{new}} - c_{\mathrm{old}}) - q\pi \in \left[-\tfrac{\pi}{2}, \tfrac{\pi}{2}\right],
$$

with $U', U''$ obtained by the quotient rule against $\operatorname{sinc}(\theta_r) \ge 2/\pi$ (zero cancellation across every displacement from $\Delta c = 0$ to $|\Delta c| = 5000$ and every width $n = 8 \dots 16{,}384$; verified max error `8.88e-16` to `2.35e-15` in FP64 for typical displacements and `<= 5.96e-7` in our FP32-SFU fast path).

- **CPU/PyTorch (`fourier_moments.py`)**: Replaced the $O(A \cdot n)$ spectral loop with the exact $O(1)$ closed-form implementation (`chunk = 65536`, zero `[chunk, n/2]` temporaries).
- **Single-Launch 64-Table Fused CUDA Kernels (`fused_split_fourier_adam.cu`, `executor.py`)**:
  - Single-pass `fused_cst_adam_step`, `fused_cst_rmsprop_step`, hetero `foreach` launchers, and **64-table single-launch uniform multi-tensor kernels** (`cst_adam_multitensor_uniform_kernel`: 56 regs, 3,136 B smem, 3,832 B cmem0, **0 B spill**; `cst_rmsprop_multitensor_uniform_kernel`: 53 regs, 2,560 B smem, 3,288 B cmem0, **0 B spill**) with per-CTA `__shared__ AxisConstantsF32` and batched 64-entry `bump_steps_multi_kernel`.
  - Host-precomputed `log_beta1`/`log_beta2`, pure-FP32 moment weights, zero device `log(double)`, zero redundant `bc2` `expm1` when `use_prev == true`, and **zero FP64 instructions on normal training steps** (`|dc| < 16` & `|theta| < 1.5`) with exact FP64 modular range-reduction fallback for huge jumps.
  - All 24/24 kernels in `fused_split_fourier_adam.cu` compile with **0 bytes spill**.
- **Zero-Clone Lifecycle, `_FusedFourierFastCache` & CUDA Graph Capture (`_group_validation.py`, `_coordinate_step.py`, `optimizer.py`)**:
  - Partitions eligible CUDA Split Fourier tables directly into the single-pass fused kernel, eliminating `old.clone()`, `previous_rms` allocations, and redundant base-optimizer proposals while keeping dense parameters on native PyTorch `Adam`/`AdamW`/`RMSprop` and preserving bit-exact `atol=0, rtol=0` passthrough when `movement_penalty == 0` and transport is off.
  - Added certified fast-path group validation with zero-strong-ref `_DictVersionGuard` fallback (PyTorch 2.6 & 2.7+ compatible) and `_FusedFourierFastCache`, slashing 48-table eager Python overhead so eager `CSTAdamW` (`0.539 ms`) beats Dense `AdamW` CUDA Graph (`0.697 ms`) by **1.29x**.
  - Unlocks `capturable=True` CUDA Graph capture/replay for `CSTAdam`, `CSTAdamW`, and `CSTRMSprop` on pure Split Fourier and mixed dense + Split Fourier models.

### 1.2 Split Fourier Linear & NUFFT v5.1 Kernel Upgrades
- **NUFFT v5 (`nufft_large_n.cuh`)**:
  - **Per-warp ping-pong SMEM (`8,192 B`) + unconditional inside-warp butterfly register pre-combine** (`warp_precombine_and_smem_add<W>`), collapsing identical-`u_floor` atoms in registers before SMEM `atomicAdd` (**3.9x–7.3x fewer SMEM atomics, 15.7x–29.4x fewer global atomics, 99.2%–100% SMEM hit**) with `0.5 __syncthreads()` per batch via double-buffered ping-pong.
  - `kMaxSortBins = 2048` (`8 KiB` histogram + 1-CTA scan) providing exact `u_floor` sorting up to `n = 4096`.
  - Lockstep dual-axis `compute_es_pair_lanes<W>` evaluating FP64 turns + `sincosf` + band gains only on `q==0` and `q==1` in parallel with `__shfl_sync` broadcast (**8x–16x less FP64/SFU work**).
  - Reordered `bwd_process_one_b` eliminating all register spills (`nufft_bwd_fused_kernel<4/8, true, true>`: **56–64 regs, 8,192 B smem, 0 B spill**!) and SM-balanced `choose_nufft_grid_b<W>`.
  - Result: NUFFT BF16 (`W=4`) jumped **1.70x faster at `512 B=64`** (`0.665 -> 0.444 ms`, beating Dense `0.474 ms`!), **1.65x faster than Dense at `4096 B=64`**, and **2.55x faster than Dense at `8192 B=64` with 16.6x less memory (`91.3 vs 1,512.8 MiB`)**!
- **Matrix-Free v5 (`matrix_free.cuh`)**:
  - Fused 2D dual-axis `mf_gen_basis_pair_kernel` (halving basis launches) + parallel Lane-0/1 `float4` (`LDG.E.128`) `mf_reduce_uv_grad_p_kernel`.
- **Spectral Fast GEMM, Half-Bin Transform & Dispatch (`spectral_fast_gemm.cuh`, `half_bin_transform.cuh`, `split_fourier_ext.cu`)**:
  - Replaced 32x per-lane `sincosf` in basis generation and backward reduction with Lane-0/1 `sincosf` + pure-FP32 5-step binary-exponentiation `lane_init_phasor_binexp` (**0 `sincosf` on lanes 1..31**).
  - Vectorized `float4 -> uint2` `fast_f32_to_bf16_kernel` and single-launch dual-tensor `fast_dual_f32_to_bf16_kernel` replacing slow PyTorch `bfloat16_copy_kernel_cuda` (eliminating an 18.5% bottleneck on `SW_BF16_256`).
  - Eliminated wasted `at::zeros` (`FillFunctor`) in NUFFT & Matrix-Free forward/backward, eliminated 2-wave tail stalls in `half_bin` at `N=128, 256`, and tuned `select_auto_mode_for_sm` across all 6 SM generations.
- **Spatial Direct & Spectral Weight v5 (`spatial_direct.cuh`, `spectral_weight.cuh`, `arch_traits.cuh`)**:
  - Compensated sin/cos recurrence (zero `sincosf` and zero FP64 in FP32/TF32/BF16 kernels), `LDG.128` prefetch, all 4 rectangular MMA tile shapes (`32x32`, `32x64`, `64x32`, `64x64`), Ada `sm_89` L2-budget Split-K/Split-T, balanced divisor-snapped `choose_bwd_split_t`, eliminated `dw_buf` overlap and persistent `da0..ds1` regs via per-tile `s_red`, and `__launch_bounds__(128, 4)` on legacy `exact_f32` backward kernels (**0 B spill** across all `spectral_weight` and `exact_f32` kernels; 1.27x speedup on `SD_BF16_256`).

## 2. Multi-Architecture Compilation, PTXAS Spill Audit & Native SASS Verification (v5.1)

- **PTXAS Spill Audit (`sm_86`, `nvcc 12.9`, `-O3 --ftz=false`)**: **297 / 302 kernels compile with strictly 0 bytes spill** (including 100% of NUFFT, Spectral Weight, Spectral Fast, Half-Bin, Matrix-Free, `exact_f32`, and all 24/24 Optimizer kernels; the remaining 5 are 64-reg-capped 67%-occupancy `spatial_direct` MMA variants with minimal 8 B local spill).
- **6-Architecture Native Compilation & SASS (`nvcc 12.9`, 12 / 12 PASS)**:

| Target SM | Generation | Build (`nvcc 12.9`) | Verified SASS (`split_fourier_ext.cu`) |
| --- | --- | --- | --- |
| `sm_80` | Ampere (A100) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |
| `sm_86` | Ampere (RTX 3070 / 3090) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |
| `sm_89` | Ada Lovelace (L4 / 4090 / 6000 Ada) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |
| `sm_90a` | Hopper (H100 / H200) | PASS (2/2) | `HGMMA=8`, `HMMA.1688.F32.TF32=112`, `HMMA.16816.F32.BF16=112` |
| `sm_100a` | Datacenter Blackwell (B200 / GB200) | PASS (2/2) | `UTCHMMA=8`, `LDTM=96`, `UTCBAR=6`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=96` |
| `sm_120a` | Workstation Blackwell (RTX PRO 6000 / 5090) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |

## 3. Verification & Benchmark Results (v5.1)

- **Local CPU full regression suite** (`CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu`): **2,354 passed, 2,902 skipped, 0 failed**, plus strict lazy-import verification (`0` CUDA/Triton/Dynamo/`cpp_extension` modules loaded on `import torchcst, torchcst.optim`).
- **NVIDIA GeForce RTX 3070** (`sm_86`, 8 GB, PyTorch `2.6.0+cu126`, CUDA `12.6`, `nvcc 12.9`, `ext_cudart 12090`): **427 passed, 0 failed** (`tests/test_split_fourier.py` + `tests/test_split_fourier_cuda.py`, covering FP64 explicit Jacobian oracle for `CSTAdam`/`CSTAdamW`/`CSTRMSprop` on square & rectangular shapes, `capturable=True` 4-step CUDA Graph replay parity on pure & mixed models, multi-tensor 64-table parity, and all 15 linear/NUFFT plans on rectangular `(no, ni)`).
- *Note on Ada L4 (`sm_89`) & Blackwell PRO 6000 (`sm_120a`)*: During v5.1 final collection, Colab's L4 assignment endpoint returned transient `503 Service Unavailable` (with zero leaked sessions after clean `pool.py` recovery) and the shared Kyutech RTX PRO 6000 was occupied by an unrelated job (`94%` GPU utilization); `sm_89` and `sm_120a` binaries and native SASS were verified via `nvcc 12.9` above, and the standalone `colab-l4-pool` driver (`benchmarks/cuda/linear/split_fourier_l4_driver.py`) is ready for live L4 runs as soon as Colab L4 capacity returns.

### 3.1 Suite 4: 12-Layer Transformer Multi-Tensor Optimizer (24 & 48 Tables, `256x256`, $A=1{,}792$, RTX 3070)

| Tables & Total Atoms | Arm | Step (ms) | vs Eager | vs Dense | Peak Alloc / Res (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| `24x(256x256)`, `43,008` | `dense_adamw_opt_only_graph` | 0.399 | 0.93x | 1.00x | 24.5 / 28.0 |
| `24x(256x256)`, `43,008` | `cst_adamw_opt_only_eager` | **0.370** | 1.00x | **1.08x** | **4.0 / 4.0** |
| `24x(256x256)`, `43,008` | `cst_adamw_opt_only_graph` | **0.168** | 2.20x | **2.37x** | **4.0 / 8.0** |
| `24x(256x256)`, `43,008` | `cst_rmsprop_opt_only_graph` | **0.101** | 3.67x | **3.96x** | **3.2 / 6.0** |
| `48x(256x256)`, `86,016` | `dense_adamw_opt_only_graph` | 0.697 | 0.77x | 1.00x | 64.7 / 72.0 |
| `48x(256x256)`, `86,016` | `cst_adamw_opt_only_eager` | **0.539** | 1.00x | **1.29x** | **24.2 / 28.0** |
| `48x(256x256)`, `86,016` | `cst_adamw_opt_only_graph` (`50.95 us` kernel) | **0.059** | 9.09x | **11.76x** | **24.2 / 30.0** |
| `48x(256x256)`, `86,016` | `cst_adamw_both_opt_only_graph` (1st+2nd) | **0.059** | 9.10x | **11.77x** | **24.2 / 30.0** |
| `48x(256x256)`, `86,016` | `cst_rmsprop_opt_only_graph` (`20.32 us` kernel) | **0.041** | 13.10x | **16.94x** | **22.6 / 30.0** |

### 3.2 Suite 3: Complete Training Step (Forward + Backward + PR #186 Fused Optimizers, RTX 3070)

All CUDA Graph arms capture and replay the complete forward + backward + optimizer update (`12` warmup + `50` timed steps, `allow_tf32=False` globally, verified against exact FP64 reference).

| Shape | Batch | Atoms | Arm | Step (ms) | vs Torch | vs Dense | Peak Alloc / Res (MiB) | Rel L2 (Y / dX / dP) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `128x128` | 32 | 256 | `dense_adamw` | 0.151 | 30.66x | 1.00x | 16.7 / 24.0 | - |
| `128x128` | 32 | 256 | `torch_split_cst_adam_eager` | 4.624 | 1.00x | 0.03x | 35.3 / 62.0 | `6.78e-6 / 6.88e-6 / 7.40e-6` |
| `128x128` | 32 | 256 | `cuda_sw_fp32_cst_adam_graph` | **0.079** | 58.82x | **1.92x** | 33.1 / 62.0 | `1.50e-6 / 1.49e-6 / 1.55e-6` |
| `128x128` | 32 | 256 | `cuda_sw_bf16_cst_adamw_graph` | **0.061** | **75.28x** | **2.46x** | 33.0 / 62.0 | `3.12e-3 / 3.08e-3 / 3.41e-3` |
| `128x128` | 32 | 256 | `cuda_sw_fp32_cst_rmsprop_graph` | **0.075** | 61.30x | **2.00x** | 33.1 / 62.0 | - |
| `128x128` | 1536 | 896 | `dense_adamw` | 0.190 | 22.86x | 1.00x | 38.0 / 68.0 | - |
| `128x128` | 1536 | 896 | `torch_split_cst_adam_eager` | 4.345 | 1.00x | 0.04x | 71.8 / 112.0 | `6.83e-6 / 6.86e-6 / 6.64e-6` |
| `128x128` | 1536 | 896 | `cuda_sw_fp32_cst_adam_graph` | **0.148** | 29.30x | **1.28x** | 38.5 / 70.0 | `1.48e-6 / 1.53e-6 / 1.51e-6` |
| `128x128` | 1536 | 896 | `cuda_sw_bf16_cst_adamw_graph` | **0.123** | **35.35x** | **1.55x** | 38.7 / 70.0 | `3.31e-3 / 3.29e-3 / 3.22e-3` |
| `256x256` | 1536 | 1792 | `dense_adamw` | 0.526 | 8.30x | 1.00x | 44.8 / 102.0 | - |
| `256x256` | 1536 | 1792 | `torch_split_cst_adam_eager` | 4.363 | 1.00x | 0.12x | 122.0 / 188.0 | `1.33e-5 / 1.34e-5 / 1.36e-5` |
| `256x256` | 1536 | 1792 | `cuda_sw_fp32_cst_adam_graph` | **0.313** | 13.92x | **1.68x** | 48.2 / 102.0 | `1.48e-6 / 1.46e-6 / 1.47e-6` |
| `256x256` | 1536 | 1792 | `cuda_sw_bf16_cst_adamw_graph` | **0.226** | **19.28x** | **2.32x** | 48.0 / 104.0 | `3.91e-3 / 3.86e-3 / 3.38e-3` |
| `256x256` | 1536 | 1792 | `cuda_sw_fp32_cst_rmsprop_graph` | **0.311** | 14.02x | **1.69x** | 48.2 / 102.0 | - |
| `512x512` | 1536 | 3584 | `dense_adamw` | 0.652 | 10.45x | 1.00x | 58.3 / 106.0 | - |
| `512x512` | 1536 | 3584 | `torch_split_cst_adam_eager` | 6.817 | 1.00x | 0.10x | 234.7 / 354.0 | `2.69e-5 / 2.70e-5 / 2.81e-5` |
| `512x512` | 1536 | 3584 | `cuda_sw_bf16_cst_adamw_graph` | **0.645** | **10.57x** | **1.01x** | 72.2 / 144.0 | `3.04e-3 / 3.06e-3 / 3.28e-3` |
| `512x2048` | 128 | 4096 | `dense_adamw` | 0.492 | 21.28x | 1.00x | 58.0 / 106.0 | - |
| `512x2048` | 128 | 4096 | `torch_split_cst_adam_eager` | 10.459 | 1.00x | 0.05x | 418.5 / 562.0 | `7.84e-5 / 7.84e-5 / 7.91e-5` |
| `512x2048` | 128 | 4096 | `cuda_nufft_fp32_cst_adam_graph` | **0.835** | 12.53x | 0.59x | **46.6 / 92.0** | `6.02e-7 / 5.97e-7 / 6.24e-7` |
| `512x2048` | 128 | 4096 | `cuda_nufft_bf16_cst_adamw_graph` | **0.601** | **17.41x** | 0.82x | **46.6 / 92.0** | `8.41e-4 / 8.42e-4 / 8.45e-4` |
| `2048x512` | 128 | 4096 | `dense_adamw` | 0.471 | 22.28x | 1.00x | 58.1 / 108.0 | - |
| `2048x512` | 128 | 4096 | `torch_split_cst_adam_eager` | 10.490 | 1.00x | 0.04x | 387.2 / 496.0 | `7.85e-5 / 7.94e-5 / 8.14e-5` |
| `2048x512` | 128 | 4096 | `cuda_nufft_fp32_cst_adam_graph` | **0.811** | 12.93x | 0.58x | **47.8 / 92.0** | `5.94e-7 / 6.04e-7 / 6.18e-7` |
| `2048x512` | 128 | 4096 | `cuda_nufft_bf16_cst_adamw_graph` | **0.599** | **17.50x** | 0.79x | **47.8 / 92.0** | `8.41e-4 / 8.46e-4 / 8.36e-4` |
| `4096x4096` | 64 | 32768 | `dense_adamw` | 2.797 | 6,690x | 1.00x | 404.6 / 440.0 | - |
| `4096x4096` | 64 | 32768 | `torch_split_cst_adam_eager` | 18,713.4 | 1.00x | 0.00x | 11,303 / 13,896 | `2.15e-4 / 2.16e-4 / 2.20e-4` |
| `4096x4096` | 64 | 32768 | `cuda_nufft_fp32_cst_adam_graph` | **2.464** | 7,594x | **1.14x** | **61.5 / 102.0** | `6.44e-7 / 6.27e-7 / 6.31e-7` |
| `4096x4096` | 64 | 32768 | `cuda_nufft_bf16_cst_adamw_graph` | **1.695** | **11,041x** | **1.65x** | **61.5 / 102.0** | `8.40e-4 / 8.46e-4 / 8.47e-4` |
| `8192x8192` | 64 | 65536 | `dense_adamw` | 10.452 | - | 1.00x | 1,512.8 / 1,574.0 | - |
| `8192x8192` | 64 | 65536 | `torch_split_cst_adam_eager` | OOM | - | - | - | - |
| `8192x8192` | 64 | 65536 | `cuda_nufft_fp32_cst_adam_eager` | **5.984** | - | **1.75x** | **91.3 / 130.0** | - |
| `8192x8192` | 64 | 65536 | `cuda_nufft_fp32_cst_adam_graph` | **5.790** | - | **1.81x** | **91.3 / 152.0** | `5.85e-7 / 5.83e-7 / 5.95e-7` |
| `8192x8192` | 64 | 65536 | `cuda_nufft_fp32_cst_rmsprop_graph` | **5.708** | - | **1.83x** | **90.1 / 152.0** | - |
| `8192x8192` | 64 | 65536 | `cuda_nufft_bf16_cst_adamw_graph` | **4.094** | - | **2.55x** | **91.3 / 152.0** | `8.39e-4 / 8.44e-4 / 8.44e-4` |

### 3.3 Suite 2: Wide / LLM Linear Scaling Highlights (`B=64`, $A=8n$, CUDA Graph, RTX 3070)

| Shape | Atoms | `dense_adam` | `torch_split_adam` | `cuda_nufft_fp32_adam` | `cuda_nufft_bf16_adam` | Peak Alloc (NUFFT vs Dense) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `512x512` | 4,096 | 0.474 ms | 4.317 ms | 0.519 ms (8.31x Torch) | **0.444 ms (1.07x Dense, 9.72x Torch)** | 35.9 vs 22.5 MiB |
| `1024x1024` | 8,192 | 0.512 ms | 16.242 ms | 0.933 ms (17.41x Torch) | **0.702 ms (23.14x Torch)** | **39.3 vs 56.5 MiB** |
| `2048x2048` | 16,384 | 0.975 ms | 63.780 ms | 1.554 ms (41.05x Torch) | **1.264 ms (50.44x Torch)** | **46.2 vs 126.6 MiB** |
| `4096x4096` | 32,768 | 3.267 ms | (8 GB WDDM skip) | **2.800 ms (1.17x Dense)** | **2.028 ms (1.61x Dense)** | **59.7 vs 388.3 MiB** |

## 4. Reproduction, Colab L4 Driver & Evidence Provenance

A standalone `colab-l4-pool` driver is included at `benchmarks/cuda/linear/split_fourier_l4_driver.py` for live Ada Lovelace (`sm_89`) verification.

```bash
# Full CPU regression suite + strict lazy-import check
CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu

# Full Split Fourier + PR #186 fused CUDA optimizer + CUDA Graph + rectangular suite (427 tests)
pytest -q tests/test_split_fourier.py tests/test_split_fourier_cuda.py

# Suite 3 & Suite 4: Moment-transport optimizers & 12-layer multi-tensor benchmark
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite moment_opt --steps 50 --warmup 12 \
  --output-json output/split-fourier-v5-final/results/bench_moment_opt.json
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite multilayer --steps 80 --warmup 15 \
  --output-json output/split-fourier-v5-final/results/bench_multilayer.json
```

Raw v5.1 evidence files retained in git-ignored `output/split-fourier-v5-final/`:
- `src_v5_final.tar.gz`: SHA-256 `cd0fb9c0718fe71b6102fbad1da3c7e7e6db30a9619d07a3e6869a67a94cb017`
- `results/bench_qk_rtx3070_v5_final.json`: SHA-256 `b595472caa3448c9870262cf2d18b0b31f5b479f50771fa2380f63552093fa38`
- `results/bench_scaling_rtx3070_v5_final.json`: SHA-256 `9a6442d2071545f607238d05ee10b452f6713c1599be7517ab8cf6aa27fe07e4`
- `results/bench_4096_rtx3070_v5_final.json`: SHA-256 `c9b25f12e38aa3404a105c8aab4c55dbcee7fd7c57757294df64f37a991d418f`
- `results/bench_moment_opt_rtx3070_v5_final.json`: SHA-256 `813acf4bdf72264eec0d589517e10c30b816245cd83fb0a847a7f3918d4184fd`
- `results/bench_multilayer_rtx3070_v5_final.json`: SHA-256 `9289b98da2c2f5a8451a2bb1f9db839e894c09d502c0351a99a11cad574ac136`
- `results/sass_6arch_v5_final.json`: SHA-256 `120e059690cee4216e1d6cd8737423ce8c498b1d8654d3ee320b6c062c90e777`
