# Split Fourier Moment-Transport Fused CUDA Optimizers & v3.1 Linear/NUFFT Kernels

**English** | [日本語](split-fourier-moment-cuda-20261225.ja.md)

This note records the Round-3 v3.1 optimization pass unifying the model-wide Split Fourier moment optimizers (`CSTAdam`, `CSTAdamW`, `CSTRMSprop` from PR #186) with the multi-architecture Split Fourier CUDA linear & NUFFT backend (PR #185).

## 1. Key Mathematical & Kernel Breakthroughs

### 1.1 Exact $O(1)$ Closed-Form Axis Overlap & Single-Pass Fused Optimizers
In PR #186, computing the atom-local cross-Gram overlap `_overlap(new, old, width)` formed `[chunk, width // 2]` spectral tensors ($O(A \cdot n)$ compute and memory). Because the Split Fourier half-bin frequencies $\omega_k = (2k+1)\alpha$ ($\alpha = \frac{\pi}{n h_n}$) and piecewise-constant half-band signs $b_k \in \{+1, -1\}$ split cleanly into two uniform bands of size $m = n / 4$ centered at $\mu_+ = m$ and $\mu_- = 3m$, all 9 entries of `_overlap` reduce to an **exact $O(1)$ closed-form identity** via the shared real envelope

$$
U(\theta_r) = \frac{\operatorname{sinc}(m\theta_r)}{\operatorname{sinc}(\theta_r)}, \qquad \theta_r = \alpha(c_{\mathrm{new}} - c_{\mathrm{old}}) - q\pi \in \left[-\tfrac{\pi}{2}, \tfrac{\pi}{2}\right],
$$

with $U', U''$ obtained by the quotient rule against $\operatorname{sinc}(\theta_r) \ge 2/\pi$ (zero cancellation across every displacement from $\Delta c = 0$ to $|\Delta c| = 5000$ and every width $n = 8 \dots 16{,}384$; verified max error `8.88e-16` to `2.35e-15` in FP64 for typical displacements and `<= 5.96e-7` in our hybrid FP32-SFU fast path).

- **CPU/PyTorch (`fourier_moments.py`)**: Replaced the $O(A \cdot n)$ spectral loop with the exact $O(1)$ closed-form implementation (`chunk = 65536`, zero `[chunk, n/2]` temporaries).
- **Single-Pass Fused CUDA Kernels (`fused_split_fourier_adam.cu`)**: Added `fused_cst_adam_step`, `fused_cst_rmsprop_step`, and multi-table `fused_cst_adam_foreach_step` / `fused_cst_rmsprop_foreach_step` supporting FP32 & FP64, square & rectangular `(no, ni)`, `field_lrs`, `amplitude_weight_decay`, `lr == 0`, zero-amplitude guards (`1e-4*rho`, `1e-2*rho`, `[-2, 2]`), and race-free CUDA Graph `step` updates:
  - For `float32` parameters, keeps only the 3-FMA modular range reduction in FP64, hoists block-uniform FP64 bias correction to `threadIdx.x == 0` via `__shared__`, and executes all `sincosf` + 3x3 overlap + 5x5 transfer + moment transport in pure FP32 on SFU (cutting 1:64-FP64 GPU latency by ~8–10x on top of the $O(n)$ algorithmic reduction).
  - For `float64` parameters, runs full FP64 `axis_overlap_fp64` matching the explicit Jacobian/pseudoinverse oracle to `atol=1e-11, rtol=1e-10`.
- **Zero-Clone Lifecycle & CUDA Graph Capture (`adamw.py`, `moments.py`, `_coordinate_step.py`, `optimizer.py`)**:
  - Partitions eligible CUDA Split Fourier tables directly into the single-pass fused kernel, eliminating `old.clone()`, `previous_rms` allocations, and redundant base-optimizer proposals while keeping ordinary dense parameters on native PyTorch `Adam`/`AdamW`/`RMSprop` and preserving bit-exact `atol=0, rtol=0` passthrough when `movement_penalty == 0` and transport is off.
  - Unlocks `capturable=True` CUDA Graph capture/replay for `CSTAdam`, `CSTAdamW`, and `CSTRMSprop` on pure Split Fourier and mixed dense + Split Fourier models.

### 1.2 Split Fourier Linear & NUFFT v3.1 Kernel Upgrades
- **`spectral_fast_gemm.cuh` + `half_bin_transform.cuh` + `split_fourier_ext.cu`**:
  - Fused 2D dual-axis basis generator (`dim3(blocks_x, 2)`), `STG.E.128` / `LDG.E.128` 128-bit vectorized loads/stores (`uint2` 4x BF16 stores), fused BF16 output epilogues across all half-bin transform paths (zero cast kernels in BF16 forward+backward), exact harmonic-mean rectangular crossover `B*(no+ni) < no*ni`, and architecture-aware `AUTO` dispatch across `sm_80/86/89/90a/100a/120a`.
- **`spatial_direct.cuh` + `spectral_weight.cuh` + `arch_traits.cuh`**:
  - Compensated sin/cos recurrence (~3x fewer inner-loop ALU ops, zero `sincosf` and zero FP64 in FP32/TF32/BF16 kernels), backward `LDG.128` prefetch overlapping trig compute, all 4 rectangular MMA tile shapes (`32x32`, `32x64`, `64x32`, `64x64`), Ada `sm_89` L2-budget Split-K/Split-T (`split_k == 1` zero-partial bypass), and 64-thread FP64 precompute spreading.
- **`nufft_large_n.cuh` + `matrix_free.cuh`**:
  - Adaptive VRAM-aware `choose_nufft_b_micro` (CUDA-Graph-safe cached device properties, zero `cudaMemGetInfo`) removing the 32 MiB cliff at `N=16384, B=128`, L2-aware `b_tile` (`>= 32`, `64` for `<= 8192` / small-L2 GPUs), zero-divide 2D pack/unpack, 4-in-1 dual-axis cuFFT generalized to `3:4` rectangular pairs, and rectangular-aware `matrix_free` chunking (`1.37x–2.39x` faster on RTX 3070).

## 2. Multi-Architecture Compilation & Native SASS Verification (v3.1)

Both `split_fourier_ext.cu` and `fused_split_fourier_adam.cu` compiled cleanly (**12 / 12 PASS**) with `nvcc 12.9` across all 6 target architectures, with `cuobjdump --dump-sass` confirming native Tensor Core / TMEM instructions:

| Target SM | Generation | Build (`nvcc 12.9`) | Verified SASS (`sf_*.o`) |
| --- | --- | --- | --- |
| `sm_80` | Ampere (A100) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |
| `sm_86` | Ampere (RTX 3070 / 3090) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |
| `sm_89` | Ada Lovelace (L4 / 4090 / 6000 Ada) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |
| `sm_90a` | Hopper (H100 / H200) | PASS (2/2) | `HGMMA.64=6`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=48` |
| `sm_100a` | Datacenter Blackwell (B200 / GB200) | PASS (2/2) | `UTCHMMA=6`, `LDTM=64`, `UTCBAR=4`, `HMMA.1688.F32.TF32=80`, `HMMA.16816.F32.BF16=40` |
| `sm_120a` | Workstation Blackwell (RTX PRO 6000 / 5090) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |

## 3. Verification & Benchmark Results

- **Local CPU full regression suite** (`CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu`): **2,352 passed, 2,852 skipped, 0 failed** (54.48 s).
- **NVIDIA GeForce RTX 3070** (`sm_86`, 8 GB, PyTorch `2.6.0+cu126`, CUDA `12.6`, `nvcc 12.9`, `ext_cudart 12090`): **377 passed, 0 failed** (`tests/test_split_fourier.py` + `tests/test_split_fourier_cuda.py`, covering FP64 explicit Jacobian oracle for `CSTAdam`/`CSTAdamW`/`CSTRMSprop` on square & rectangular shapes, `capturable=True` 4-step CUDA Graph replay parity on pure & mixed models, and all 15 linear/NUFFT plans on rectangular `(no, ni)`).

### 3.1 Standalone PR #186 Optimizer Speedup (RTX 3070, FP32, `CSTAdam`, `movement_penalty=1.0, transport_first=True`)

| Shape & Atoms | PR #186 Original $O(An)$ | v3.1 Fused CUDA (Eager) | v3.1 Fused CUDA (Graph) | Speedup (Graph) |
| --- | ---: | ---: | ---: | ---: |
| `128x128`, $A=256$ (PR #186 smoke) | 3.508 ms | 0.221 ms (15.9x) | **0.0477 ms** | **73.6x** |
| `256x256`, $A=1{,}792$ | 19.641 ms | 0.204 ms (96.5x) | **0.0493 ms** | **398.2x** |
| `512x512`, $A=3{,}584$ | 74.405 ms | 0.205 ms (363.8x) | **0.0273 ms** | **2,723.4x** |
| `512x2048`, $A=4{,}096$ (MLP) | 338.628 ms | 0.209 ms (1,619.9x) | **0.0417 ms** | **8,120.1x** |
| `4096x4096`, $A=32{,}768$ | 5,350.471 ms | 0.202 ms (26,523.2x) | **0.0814 ms** | **65,744.8x** |

### 3.2 Suite 3: Complete Training Step (Forward + Backward + PR #186 Fused Optimizers, RTX 3070)

All CUDA Graph arms capture and replay the complete forward + backward + optimizer update (`15` warmup + `50` timed steps, `allow_tf32=False` globally).

| Shape | Batch | Atoms | Arm | Step (ms) | vs Torch | vs Dense | Peak Alloc / Res (MiB) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `128x128` | 32 | 256 | `dense_adamw` | 0.151 | 23.26x | 1.00x | 16.7 / 24.0 |
| `128x128` | 32 | 256 | `torch_split_cst_adam_eager` | 3.509 | 1.00x | 0.04x | 19.1 / 24.0 |
| `128x128` | 32 | 256 | `cuda_sw_fp32_cst_adam_graph` | **0.092** | 38.29x | **1.65x** | 16.8 / 24.0 |
| `128x128` | 32 | 256 | `cuda_sw_bf16_cst_adamw_graph` | **0.074** | **47.41x** | **2.04x** | 16.7 / 24.0 |
| `128x128` | 32 | 256 | `cuda_sw_fp32_cst_adam_both_graph` | **0.092** | 38.14x | **1.64x** | 16.8 / 24.0 |
| `128x128` | 32 | 256 | `cuda_sw_fp32_cst_rmsprop_graph` | **0.087** | 40.50x | **1.74x** | 16.8 / 24.0 |
| `128x128` | 1536 | 896 | `dense_adamw` | 0.190 | 22.66x | 1.00x | 21.8 / 30.0 |
| `128x128` | 1536 | 896 | `torch_split_cst_adam_eager` | 4.313 | 1.00x | 0.04x | 55.5 / 72.0 |
| `128x128` | 1536 | 896 | `cuda_sw_fp32_cst_adam_graph` | **0.196** | 21.96x | 0.97x | 23.0 / 32.0 |
| `128x128` | 1536 | 896 | `cuda_sw_bf16_cst_adamw_graph` | **0.171** | **25.16x** | **1.11x** | 22.7 / 32.0 |
| `256x256` | 1536 | 1792 | `dense_adamw` | 0.527 | 9.19x | 1.00x | 28.5 / 64.0 |
| `256x256` | 1536 | 1792 | `torch_split_cst_adam_eager` | 4.847 | 1.00x | 0.11x | 105.7 / 150.0 |
| `256x256` | 1536 | 1792 | `cuda_sw_fp32_cst_adam_graph` | **0.405** | 11.97x | **1.30x** | 33.2 / 64.0 |
| `256x256` | 1536 | 1792 | `cuda_sw_bf16_cst_adamw_graph` | **0.312** | **15.54x** | **1.69x** | 32.2 / 66.0 |
| `256x256` | 1536 | 1792 | `cuda_sw_fp32_cst_adam_both_graph` | **0.406** | 11.94x | **1.30x** | 33.2 / 64.0 |
| `256x256` | 1536 | 1792 | `cuda_sw_fp32_cst_rmsprop_graph` | **0.401** | 12.10x | **1.32x** | 33.1 / 64.0 |
| `512x2048` | 128 | 4096 | `dense_adamw` | 0.484 | 21.62x | 1.00x | 41.8 / 68.0 |
| `512x2048` | 128 | 4096 | `torch_split_cst_adam_eager` | 10.469 | 1.00x | 0.05x | 402.1 / 524.0 |
| `512x2048` | 128 | 4096 | `cuda_sw_bf16_cst_adamw_graph` | **1.883** | **5.56x** | 0.26x | **36.9 / 52.0** |
| `2048x512` | 128 | 4096 | `dense_adamw` | 0.472 | 22.24x | 1.00x | 41.8 / 70.0 |
| `2048x512` | 128 | 4096 | `torch_split_cst_adam_eager` | 10.497 | 1.00x | 0.04x | 370.8 / 458.0 |
| `2048x512` | 128 | 4096 | `cuda_sw_bf16_cst_adamw_graph` | **1.844** | **5.69x** | 0.26x | **39.2 / 52.0** |

## 4. Reproduction, Colab L4 Driver & Evidence Provenance

A standalone `colab-l4-pool` driver is included at `benchmarks/cuda/linear/split_fourier_l4_driver.py` for live Ada Lovelace (`sm_89`) verification once the Colab CLI is authenticated to the pool's configured account.

```bash
# Full CPU regression suite
CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu

# Full Split Fourier + PR #186 fused CUDA optimizer + CUDA Graph + rectangular suite (377 tests)
pytest -q tests/test_split_fourier.py tests/test_split_fourier_cuda.py

# Suite 3: Moment-transport optimizers (PR #186 smoke, square, rectangular MLP, wide NUFFT)
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite moment_opt --steps 50 --warmup 15 \
  --output-json output/split-fourier-v3/results/bench_moment_opt.json
```

Raw evidence files retained in git-ignored `output/split-fourier-v3/`:
- `src_v3_1.tar.gz`: SHA-256 `073660054f403aa2ac1823ad36c7499df9801399b0fd4e3bfac2beaec490842d`
- `results/bench_moment_opt_rtx3070_v31.json`: SHA-256 `c73e3e2ab5076e0dd0eb0bbfd891ba19d428d463b83f65de955aa7c835dc1de8`
- `results/bench_nufft_rtx3070_v31.json`: SHA-256 `4492f2ad75d41ca0aa9461a56546768a183ebef0e4489bb4d20c995863cda421`
- `results/bench_qk_rtx3070_v3.json`: SHA-256 `8142bfda8e99af5c95ece8191d861f65bccc612228616b58357cd633f7553049`
