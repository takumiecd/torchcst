# RTX PRO 6000 (SM120a) 向け 3B/8B 広幅1パス削減FFTと CUDA Graph 安全な動的 FP8 (E4M3) スペクトル GEMM

[English (canonical)](split-fourier-sm120-fp8-wide-20261228.md) | 日本語

本変更は、オプトインの `nufft_weight_packed` Split Fourier CUDA 経路を 3B/8B 級の広幅（`3072`, `12288`, `16384`）まで SM89/SM120a の 99 KiB オプトイン共有メモリ内の 1 パス混合基数 FFT で拡張し、さらに Ada/Hopper/Blackwell GPU（`SM >= 8.9`）向けに CUDA Graph 安全な動的テンソル単位 FP8 (`E4M3`) スペクトル GEMM プラン（`SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8`, `SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8`）を追加します。デフォルトセレクタは変更しません。

`nufft_weight_packed` は正規直交半整数周波数基底 `U_n` 上で行列積を行うため、空間側のチャネル外れ値が量子化前に自然に分散されます。1 バイトの `float8_e4m3fn`（デバイス常駐 FP32 スケール付き）へ量子化するのはスペクトル GEMM のオペランド（`W_hat`, `X_hat`, `dY_hat`）のみであり、Atom パラメータ `p`・勾配 `dP`・`CSTAdam` 状態・NUFFT グリッド変換はすべて FP32 のまま維持されます。NVIDIA RTX PRO 6000 Blackwell Workstation Edition（`SM120a`, CUDA 12.9, PyTorch 2.9.1+cu128）上のフル学習ステップ（Forward + Backward + FP32 `CSTAdam`）では、**8B 級 All-CST SwiGLU スタック**（`D=4096, d_ff=12288, L=32`, 骨格 23.8× 圧縮）が **勾配チェックポイントなしで `10,922.8 MiB`**（チェックポイントありで `7,210.9 MiB`）、**32B 級スタック**（`D=6144, d_ff=16384, L=64`, 32.9× 圧縮）もチェックポイントありで **`20,819.4 MiB`** に収まりました。

## 主な変更点

1. **`3072`, `12288`, `16384` 向け 1 パス共有メモリ削減 縦/横 FFT と大次元半整数変換**：
   - `weight_grid_columns.cuh`：`pruned::small` に `N == 6` を追加し、`Column<R, B, Adj, Cols>` を列数テンプレート化（`512..8192` は `Cols = 4`、`12288` [`R=18, B=16`, `72.25 KiB`] と `16384` [`R=24, B=16`, `96.25 KiB <= 99 KiB`] は `Cols = 2`）、ポインタ添字を `int64_t` 化し、`3072`, `12288`, `16384` のディスパッチを追加しました。
   - `weight_grid_rows_pairs.cuh`：`RowPair<R, B, Adj>` を `R in {18, 24}`、`Threads <= 768`、`bytes <= 99 KiB`（`12288` = `72.4 KiB`, `16384` = `96.4 KiB`）へ拡張し、`fused_rows_pairs_fwd` 内の `hi[U]/lo[U]` を `x[0]/x[1]` にインプレース格納してレジスタ使用量を削減しました。
   - `half_bin_large.cuh`・`half_bin_transform.cuh`：厳密な radix-2×12（`N=24`）および radix-2×16（`N=32`）バタフライと動的共有メモリ起動（`12288` = `48.1 KiB`, `16384` = `64.1 KiB`）を追加し、3B/8B 幅の活性化変換を cuFFT フォールバックなしの 1 パスで実行できるようにしました。
2. **CUDA Graph 安全な動的テンソル単位 FP8 (`E4M3`) スペクトル GEMM（`fp8_gemm.cuh`）**：
   - ベクトル化 `amax` 縮約（非負 float ビット列 `atomicMax`、ホスト同期なし）＋`E4M3` 量子化（`__nv_cvt_float2_to_fp8x2`）＋コアレス 32×32 共有メモリタイル転置および融合転置量子化カーネル（任意バッチサイズ向け 16 列ゼロパディング対応）を実装しました。
   - `cublaslt_fp8_gemm`：PyTorch の `at::cuda::getCurrentCUDABlasLtHandle()` とワークスペースを用い、厳密な列優先 `TN` レイアウトの `CUDA_R_8F_E4M3 × CUDA_R_8F_E4M3 -> CUDA_R_16BF/CUDA_R_32F`、`CUBLASLT_MATMUL_DESC_FAST_ACCUM=1`（フォールバック付き）、デバイス常駐 FP32 スケールポインタ、スレッド安全なヒューリスティックキャッシュを実装しました。
   - `executor.py`：pip `nvidia-cublas` ホイール・conda・システム CUDA にまたがって `libcublasLt` リンクフラグを自動解決し、`_SplitFourierPackedGridFn` で 1 バイト `float8_e4m3fn` の `x_hat`（および任意で `w_hat`）と 1 要素 FP32 スケールを保存するようにしました。
   - `recipe.py`, `plans.py`, `algorithm.py`, `__init__.py`：`precision="fp8"` を `nufft_weight_packed` 専用かつ `compute_capability >= (8, 9)` に限定して追加しました（Ampere SM80/SM86 では明示的に非対応とし、FP32 パラメータに対する FP32 / ネイティブ BF16 活性化 I/O の双方をサポートします）。

## Blackwell SM120a 検証結果 (`sm120_fp8_01`)

NVIDIA RTX PRO 6000 Blackwell Workstation Edition（`97,887 MiB`, `SM120a`, `188` SM, `sharedMemPerBlockOptin = 101,376 B`, CUDA コンパイラ `12.9.86`, PyTorch `2.9.1+cu128`, Python `3.13.11`）で検証しました。

### 独立 FP64 オラクル精度（`batch = 32, atoms = 129`）

| 形状 | プラン | 保存 `W_hat` 数 | 保存 `X_hat` dtype | `Y` 相対 L2 | `dX` 相対 L2 | `dP` 最大相対 L2 (5列) |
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

全形状で `packed_retain_fp8` と `packed_noretain_fp8` のオラクル誤差は完全一致し、`saved_w` が `1`（`float8_e4m3fn`）対 `0` となることを確認しました。

### フル学習ステップのピーク VRAM（SwiGLU All-CST スタック, `qk28/vo28/ffn112`, FP32 `CSTAdam`）

| スタック | 等価 Dense 骨格 | CST パラメータ | 圧縮率 | 精度 (`noretain`) | GC | Peak Alloc MiB | Peak Reserved MiB |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `D=2048, d_ff=8192, L=32`, 1536 tok | `2.15B` | `146.9M` | `14.6×` | BF16-IO | なし | `8,389.0` | `8,704.0` |
| `D=2048, d_ff=8192, L=32`, 1536 tok | `2.15B` | `146.9M` | `14.6×` | **FP8** | なし | **`7,451.9`** | **`7,574.0`** |
| `D=3072, d_ff=8192, L=32`, 1536 tok | `3.62B` | `220.4M` | `16.4×` | BF16-IO | なし | `10,901.6` | `11,678.0` |
| `D=3072, d_ff=8192, L=32`, 1536 tok | `3.62B` | `220.4M` | `16.4×` | **FP8** | なし | **`9,678.5`** | **`10,270.0`** |
| `D=4096, d_ff=12288, L=32`, 1024 tok | `6.98B` | `293.9M` | `23.8×` | BF16-IO | なし | `12,079.5` | `12,416.0` |
| `D=4096, d_ff=12288, L=32`, 1024 tok | `6.98B` | `293.9M` | `23.8×` | **FP8** | なし | **`10,922.8`** | **`11,288.0`** |
| `D=4096, d_ff=12288, L=32`, 1024 tok | `6.98B` | `293.9M` | `23.8×` | **FP8** | あり | **`7,210.9`** | **`7,742.0`** |
| `D=6144, d_ff=16384, L=64`, 512 tok | `28.99B` | `881.6M` | `32.9×` | **FP8** | あり | **`20,819.4`** | **`21,854.0`** |

> [!NOTE]
> 本検証時の共有 RTX PRO 6000 は他コンテナにより計算使用率 91–96% の稼働状態でした（空き VRAM 約 88 GiB）。ビルド・FP64 オラクル精度・CUDA Graph リプレイ整合性・定常ピーク VRAM は決定論的であり影響を受けませんが、FP8 対 BF16 対 Dense のクリーンなレイテンシ計測はアイドル状態の SM120a/SM89 GPU が確保でき次第別途実施します。

## 検証と証跡

- **CPU スイート（`tools.kernel_dev test --suite cpu`）**：`2,346 passed, 1,814 skipped, 1,505 deselected`（失敗 `0`）。
- **宣言チェック（`tools.kernel_dev check`）**：PASS。
- **Blackwell SM120a GPU pytest（`--run-slow`）**：
  - `tests/test_split_fourier_compact.py`：**`111 passed`**（`9.37 s`, 失敗 `0`）。`3072×3072`, `12288×4096`, `4096×12288`, `16384×4096`, `4096×16384`（FP32 / BF16-IO + Graph リプレイ）と全 FP8 `E4M3` オラクル・1-byte 保存状態・CUDA Graph リプレイを網羅。
  - `tests/test_split_fourier_cuda.py`：**`328 passed`**（`14.15 s`, 失敗 `0`）。
  - 合計：**`439 / 439` SM120a GPU テスト全通過**。

```text
sm120_audit_01.json  e22659b9862085ed301565c113fb0f3a60ef72ef9889679db919abaff4dec075
sm120_run_slow.log   550a666aaa4e9725973e78e4f221c14b830edc01d669981d2d592ccdab0463b3
```
