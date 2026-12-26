# Large-Atom Split Fourier FFN projections on RTX 6000 Ada

English (canonical) | [日本語](split-fourier-large-ffn-20261226.ja.md)

For the measured FP32 FFNs, use the opt-in `nufft_weight` plan with weight retention when memory allows. The default selector is unchanged. At 112D Atoms per projection, a complete eager step took **0.68–0.72 ms at D=512** and **2.52–2.93 ms at D=1024**. The speedups over the previous spectral implementation were 32–34× and 55–69×. Dense Adam remained faster at these settings.

## What changes

The old spectral path visits every Atom at every weight frequency. The new path spreads each Atom onto eight complex grids of shape [out/2, in/2] with a separable 8 × 8 Kaiser–Bessel window (β=18.7). The grids represent the two bands per axis and the two relative signs. Their centers include the half-bin offset. A two-dimensional inverse FFT, deconvolution and the original half-bin basis transform yield a spatial weight. The reverse path applies the adjoint operations and differentiates the window, band gains and phases without dividing by amplitude.

With P = out × in, this changes synthesis from O(AP) to O(64A + P log P) up to constant factors. The dense activation products still cost O(batch × P). A 4 × 8 tile receives up to 64 contributions in its main pass. A second pass adds only entries beyond that capacity. The preallocated overflow queue holds at most one record per Atom. The fallback uses direct atomic accumulation when a shape cannot use the tile layout. Atomic addition and ordering make this plan nondeterministic.

`SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32` keeps the FP32 weight when the input needs a gradient. `SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32` rebuilds it. The recipe's `fp32_exact` precision controls arithmetic and disables TF32. **NUFFT synthesis is approximate** under the existing `split_fourier_nufft_v1` semantics. Both axes must be at least 16 and divisible by eight. The selector rejects autocast, deterministic execution and a fixed scratch limit. The FFT library owns a device-dependent workspace. The following example uses an internal plan and the existing public layer.

```python
import torch
from torchcst import CSTLinear, FixedSelector, chart_presets, kernels
from torchcst._backends.catalog import REGISTRY
from torchcst._backends.cuda.algorithms.linear.split_fourier import (
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32,
)

torch.backends.cuda.matmul.allow_tf32 = False
layer = CSTLinear(
    chart_presets.regular_grid(2048),
    chart_presets.regular_grid(512),
    atoms=57344,
    kernel=kernels.split_fourier(),
    selector=FixedSelector(SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32, registry=REGISTRY),
    dtype=torch.float32,
    device="cuda",
)
```

## Matched results

Job `kg11` used an NVIDIA RTX 6000 Ada Generation, 49,140 MiB, SM 8.9, driver 570.86.15, Python 3.13.11, PyTorch 2.9.1+cu128, CUDA 12.8, extension CUDART 12090 and Triton 3.5.1. All table times are milliseconds per optimizer update of **one** projection. Each row uses A=112D, D=min(out,in), with a matrix of 1,536 input rows and a shared random MSE target. CST arms share initialization and inputs. Dense uses its own initialization. The benchmark uses fused Dense Adam and CSTAdam, learning rate 0.001, zero weight decay, movement penalty 1 on CST and first-moment transport only. These are synthetic timing settings. They do not predict language-model quality.

Each arm gets three initial eager updates for wide shapes, five otherwise, then six warmups and one timed group of 36 steps. The Graph rows replay captured steps. Allocator peaks include setup, warmup, the training step and finite checks, plus capture when applicable. No instrumented kernel timing is included in the primary times. GPU process peak was not measured.

### Eager

| Output × input | Dense | Spectral | Rebuild | Retain | Spectral / retain | Retain / Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 512 | 0.613 | 22.871 | 0.909 | 0.724 | 31.6× | 1.18× |
| 512 × 2048 | 0.579 | 23.412 | 0.856 | 0.681 | 34.4× | 1.18× |
| 4096 × 1024 | 1.852 | 161.442 | 3.704 | 2.933 | 55.0× | 1.58× |
| 1024 × 4096 | 1.379 | 172.883 | 3.167 | 2.520 | 68.6× | 1.83× |

### CUDA Graph

| Output × input | Dense | Spectral | Rebuild | Retain | Spectral / retain | Retain / Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 512 | 0.604 | 22.554 | 0.822 | 0.672 | 33.6× | 1.11× |
| 512 × 2048 | 0.578 | 23.315 | 0.854 | 0.676 | 34.5× | 1.17× |
| 4096 × 1024 | 1.799 | 164.971 | 3.650 | 2.991 | 55.1× | 1.66× |
| 1024 × 4096 | 1.357 | 175.466 | 2.988 | 2.229 | 78.7× | 1.64× |

### Eager peak allocated / reserved MiB

| Output × input | Dense | Spectral | Rebuild | Retain |
| --- | ---: | ---: | ---: | ---: |
| 2048 × 512 | 108.4 / 128.0 | 119.1 / 144.0 | 125.3 / 168.0 | 130.1 / 164.0 |
| 512 × 2048 | 86.4 / 108.0 | 95.2 / 108.0 | 109.1 / 136.0 | 112.2 / 136.0 |
| 4096 × 1024 | 206.5 / 230.0 | 243.2 / 278.0 | 279.0 / 362.0 | 295.0 / 378.0 |
| 1024 × 4096 | 184.5 / 210.0 | 173.2 / 222.0 | 243.0 / 298.0 | 259.0 / 298.0 |

### Additional eager widths

| Output × input | A | Dense | Retain | Retain / Dense | Retained peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 128 | 14336 | 0.345 | 0.404 | 1.17× | 49.8 / 68.0 |
| 128 × 512 | 14336 | 0.341 | 0.420 | 1.23× | 45.1 / 70.0 |
| 1024 × 256 | 28672 | 0.410 | 0.420 | 1.02× | 71.1 / 88.0 |
| 256 × 1024 | 28672 | 0.389 | 0.453 | 1.17× | 62.1 / 88.0 |
| 6144 × 1536 | 172032 | 4.177 | 7.883 | 1.89× | 534.3 / 594.0 |
| 1536 × 6144 | 172032 | 4.133 | 7.461 | 1.81× | 480.3 / 594.0 |
| 8192 × 2048 | 229376 | 6.810 | 14.601 | 2.14× | 1101.5 / 1466.0 |
| 2048 × 8192 | 229376 | 7.118 | 13.889 | 1.95× | 773.5 / 954.0 |

## Checks and selection

The default CPU suite passed 2,312 tests, skipped 1,740 and deselected 1,435. On Ada, all 199 selected Split Fourier tests passed and 191 slow cases were deselected. The tests include optional gradients, zero amplitude, periodic seams, dense collisions, changing tile occupancy during Graph replay and rejection of unsupported plans. The first CPU attempt waited on a shared compiler lock. A private extension cache completed the run.

All 96 timing rows in `kg11` were finite and successful. All 32 Graph rows passed four-update parity against capturable eager execution. The independent FP64 check uses all Atoms on 64 rows, or 16 for axes of at least 4096. It sums the odd cosine bands analytically, with a direct small-size reference. Across the 48 gridded rows the maximum relative L2 errors were 6.17e−7 for output, 5.91e−7 for input gradient and 4.91e−7 for the combined Atom gradient, rounded up. Each of the five gradient columns was also gated at 2e−4. These are measured errors on these inputs.

The following are separate retained-weight eager measurements in chronological order. Each cell is one aggregate measurement on one device. The standard FFT was faster than plain pruning on the large-Atom test. Fusing pair assembly into the half-bin transform reduced the D=1024 peak allocation by 48 MiB relative to `kg09`, but its time varied with shape. We chose the simpler library FFT and a separate overflow pass. The repeated timings show why we report a range and avoid claiming small differences as general improvements.

| Job | Variant | 2048 × 512 | 512 × 2048 | 4096 × 1024 | 1024 × 4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| kg03 | 10 taps per axis | 1.078 | 1.066 | 3.725 | 3.346 |
| kg04 | 8 taps per axis | 0.893 | 0.873 | 3.255 | 2.841 |
| kg05 | Pruned FFT | 0.945 | 0.946 | 3.399 | 3.008 |
| kg06c | Pruning and tiling | 0.743 | 0.709 | 3.008 | 2.315 |
| kg08 | Tiles with library FFT | 0.710 | 0.684 | 2.825 | 2.419 |
| kg09 | Separate overflow pass | 0.688 | 0.678 | 2.769 | 2.151 |
| kg10 | Fused half-bin transform | 0.674 | 0.668 | 2.794 | 2.496 |
| kg11 | Selected path, repeat | 0.724 | 0.681 | 2.933 | 2.520 |

The `km01` cross-check ran three strategies at D=256, 512 and 1024 with 4096 Atoms or 28D, 56D, 90D and 112D. The overflow pass gave the lowest sum of the two projection times at every count for D=512 and 1024. Ordering varied at D=256. The three versions ran sequentially, so clocks and host overhead can influence small differences. `kf01` isolated the original 10-tap spread at approximately 437–468 μs for D=512 and 112D. Profiling was separate from the timing runs.

## Reproduction and provenance

Check out `6ee2858e460a61999913146c0bae96c5e0edb0a2` and install the CUDA development dependencies. Run the CPU and CUDA commands on their respective hosts. The extra FFNs are explicit filters in the existing Split Fourier runner. Its original default shape list is unchanged.

```bash
export PYTHONPATH=src:.
CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu
python -m tools.kernel_dev test --suite split-fourier
python -m benchmarks.cuda.linear.split_fourier_bench --suite moment_opt \
  --moment-shapes ffn_2048x512_112d,ffn_512x2048_112d,ffn_4096x1024_112d,ffn_1024x4096_112d,ffn_2048x512_4096,ffn_512x2048_4096,ffn_4096x1024_4096,ffn_1024x4096_4096 \
  --arms dense_adam_eager,dense_adam_graph,cuda_sw_fp32_cst_adam_eager,cuda_sw_fp32_cst_adam_graph,cuda_nufft_weight_fp32_cst_adam_eager,cuda_nufft_weight_fp32_cst_adam_graph,cuda_nufft_weight_retain_fp32_cst_adam_eager,cuda_nufft_weight_retain_fp32_cst_adam_graph \
  --steps 36 --warmup 6 --output-json output/steps.json --output-md output/steps.md
python -m benchmarks.cuda.linear.split_fourier_bench --suite moment_opt \
  --moment-shapes ffn_512x128_112d,ffn_512x128_56d,ffn_128x512_112d,ffn_128x512_56d,ffn_1024x256_112d,ffn_1024x256_56d,ffn_256x1024_112d,ffn_256x1024_56d,ffn_6144x1536_112d,ffn_6144x1536_56d,ffn_1536x6144_112d,ffn_1536x6144_56d,ffn_8192x2048_112d,ffn_8192x2048_56d,ffn_2048x8192_112d,ffn_2048x8192_56d \
  --arms dense_adam_eager,cuda_nufft_weight_retain_fp32_cst_adam_eager \
  --steps 36 --warmup 6 --output-json output/more.json --output-md output/more.md
```

Raw launch packages, JSON results, logs and the local receipt remain under the ignored `output/weight-grid/<job>/` directories in the kernel worktree. The index is `output/weight-grid/receipt.json`, SHA256 `158d4f5f180db138bbc21e4b5d85c9361cc174da185508914856bd6574d5c62e`. The entries below give job, source commit, launch SHA256 and result archive SHA256. `kg01` and `kg06b` were interrupted during JIT compilation. `kg06` exposed an invalid 513-Atom test fixture on 256 sites. `kg06c` reran that kernel with the corrected fixture from `b185cb55`. The unused `kg07` package was superseded before launch. No failed job contributes timing rows.

```text
kg01 a7c0cbb38772337594a8448a233d003f17be5a58 9ec43ce7daf81f117414175d733792a68045ce941e82d5b9709dc920ce3af70b 1c4d1c55f09bdc981d659b492f35a425d3f840a6a1803332491425fee3253f1a
kg02 a7c0cbb38772337594a8448a233d003f17be5a58 ce4fe7e30d2d0679bf363c34fbc39b60d7f4090ba34f4d10463d06a7c020d771 5068fa0077773d3eeea29baa91e03232d847e3bd430f5ff0278962ecec6c32ee
kg03 a7c0cbb38772337594a8448a233d003f17be5a58 7ef2c3d86160a582a7fce5dc634b24cecc738da0886682d939b92aa43ae06d6c 9c3fb07ae864c224fef5eca62737efbe69598a593d8cc48891df8c19fd5e06bc
kf01 a7c0cbb38772337594a8448a233d003f17be5a58 aaa7c3dfc8d43b06ab2e0e24503307d97dc4bf93adb4366c4ab388ac05ee6a2a 3522e2405e03142d4d839f8aa1af0a6f0d2572fb6b4fb79686c1c80e6b09c27a
kg04 cc4be34fab7c719c696347d00ee34665b41108a9 19ff14b4e2d65cb17c229a5aea9048aabab566f98601ed42de2c131441b0e669 14e563e603fadba155e1990776079d17bf375d39791bfd1fcfe6d4c242631da2
kg05 50192a5b6df058c015c5b45a17bbcb75d21271ad 76fdf4713aa47b601e9e11a231c6b562c5595f30f531a1bb6bdb1e9ea2d54045 7b44720b995659073facd7534ebd5db148b48b99d4a505bd8a8ea78d52dda4b5
kg06 238021897eb5f697abb7bc6729c0d7e1e7b36daf 2d4f7290988890e401980b7f5c31468d3571a632b032e523ecad5a80977c4e62 815145767ad3060781c95ee0d394646552b366e6fa14d2904e232888aeb07760
kg06b 238021897eb5f697abb7bc6729c0d7e1e7b36daf b3ffff67af0acc844945001237fc2f6a480b96cc9507ac1f0d14c33bee6132c4 fef093d5af7e03db2f5e5c3b3349ce7ebdf51d6f17d3e9349d391be3c8f18ea6
kg06c 238021897eb5f697abb7bc6729c0d7e1e7b36daf 056f56dde60b0412c9c4648eb7ad43efb5e4ace4b29bd03089ba53960eb58ff8 3b5174fe88a4bd1bfb87d97915f5215f4c657470e5cf59f45810e8cd5cb66264
kg08 b185cb5537615d4af14217640b92e608dfb19289 56a38325627048cae82d8e20f345dda4ab0122f278cef045c29a21b8098fefdc 657034795f94969d3f1e23409da0966a8f8bdaac6459780ca0ea85468d5b6a26
kg09 5bd166380c3c36427a8821916afc9cf788c02612 13fd9e7f691ed4878f3dd9af38130b880f24d373ff5c70b2dc74de7498b59c0d 664f8882b64bef4492f5c083541bf9305517319d91213e822a0fffd9f7f380e3
km01 5bd166380c3c36427a8821916afc9cf788c02612 c19df6b1e7c118c2568c9508ef39c08e3ca924440de05f95cf74475d2ebac8ab 8c850e14450a7622854a70cb3113027e3f9278596ab3015ad964744d567d9d1a
kg10 945941e0cb80f2c2dba38bfb26994e54a8f2064f 9dafb6fd9a8541c5a53609fbfbee4bbc100e35f6161f24d33636c3c17f0b2f39 2d4aa26d12529b921c711a84391a1bb353743af43e3ecbae30ca3f47e4a94976
kg11 6ee2858e460a61999913146c0bae96c5e0edb0a2 295a09f830219a036486c360730122ce4f492e9c122071eaed37741284857db8 8a62c8d137dbd926b99a483e283de403a1c56e67f4b97cb1125d72b0c532dc6b
```
