# RTX 6000 Ada における pruned 2-plane Split Fourier 重みグリッド・Zero-W_hat ストリーミング・Native BF16 活性化 I/O

[English](split-fourier-pruned-grid-bf16io-20261228.md) | 日本語

大次元 Split Fourier 射影（`D = 512..2048` の FFN `4D x D` / `D x 4D` および Attention `D x D`）では、opt-in の `nufft_weight_packed` プラン（`bf16` 精度）を使用する。ステップ速度優先時は `SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16`、多層メモリ優先時は `retain_weight=False` の `SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16` を選択する。デフォルトセレクタは変更していない。

初期の full-grid FP32 `nufft_weight` ベースライン（`kg11`、`8192 x 2048` / `2048 x 8192`・`112D` Atom の Eager で `14.601 / 13.889 ms`）と比較し、`nufft_weight_packed`（`bf16`）は Native BF16 活性化 I/O 込みで単層更新 **`2.65–2.85 ms`**（**5.0–5.5× 高速化**）に到達し、同精度 BF16 Dense FFN の **`1.26–1.56×`**、`2048 x 2048` Attention では **`1.12×`** まで接近した。32層 `D = 2048` All-CST Transformer スタック（全192 CST射影、Dense 1.61B 相当 vs CST 115.6M パラメータ）では、`retain_weight=False`＋Native BF16 活性化 I/O によりピーク割当メモリを **`25,219.9 MiB`**（同精度 BF16 Dense）から **`6,507.9 MiB`**（**`3.88×` 削減**、`18.7 GiB` 節約）まで圧縮しつつ、全 Atom パラメータ・勾配・`CSTAdam` 状態は FP32 を維持する。

## 変更内容

1. **コンパクト 3n/8 グリッドと packed half-bin 基底（`nufft_weight_compact`, `nufft_weight_packed`）**:
   - 軸長 `>= 512` かつ 64 の倍数に対し、NUFFT オーバーサンプリンググリッドを `n/2` から `3n/8`（`M = 3n/8`、8-tap Kaiser–Bessel 窓）へ縮小（`split_fourier_nufft_v1` 近似セマンティクス）。
   - `nufft_weight_packed` は合成重みを正規直交 half-bin スペクトル基底 `W_hat = U_o W U_i^T` のまま保持し、活性化のみを 1 回変換（`X_hat = X U_i^T`, `Y = (X_hat W_hat^T) U_o`）することで 2 次元重み変換を省略。
2. **Pruned 縦横混合基数 FFT とシングルパス大次元 half-bin 変換**:
   - 縦方向 FFT の未使用中央 1/3 周波数を省略（`weight_grid_columns.cuh`）し、横方向 pruned FFT とスペクトルペア組立てを融合（`weight_grid_rows_pairs.cuh`）。
   - `N in {1536, 2048, 3072, 4096, 6144, 8192}` 向けのシングルパス共有メモリ half-bin 変換（`half_bin_large.cuh`）と in-place 変換（`spectral_to_spatial(y, y)`）を追加。
   - 形状ごとの共有メモリ必要量チェック（`required_smem_bytes(no)`）に基づき、pruned 縦 FFT を `SM >= 8.0` 全世代（Ampere / Ada / Hopper / Blackwell B200・B300 / RTX PRO 6000 SM120a）へ開放。
3. **2-plane インタリーブ `float4` ストリーミング・taps/carriers 分離・Zero-`W_hat`（`retain_weight=False`）**:
   - 2 枚の複素平面 `(b, c)` を `[mo, mi, 2]` / `[no/4, mi, 2]` としてインタリーブ（128-bit `STG.128`/`LDG.128`）し、一時複素グリッドのスクラッチを 4× 削減して Ada L2 キャッシュ常駐を実現。
   - FP64 レンジリダクションと `sincosf` キャリア計算を 1-thread-per-atom の `AtomPrep` カーネル（`prep_atoms_fp64_kernel`）へ集約し、`taps[A, 16]` と `carriers[4, A, 4]` の分離で spread 読込帯域を 37.5% 削減。
   - `retain_weight=False` で層間の `[no, ni]` 重み保持数を厳密にゼロ（`saved_weights == 0`）とし、逆伝播では `AtomPrep`・FFT ルート・インタリーブグリッドを `dP` と共有しつつ一時 `W_hat` を再合成。
   - 正方 `D x D`（`512..2048`）の Attention 射影にも pruned FFT およびストリーミングを拡張。
4. **FP32 Atom パラメータ維持の Native BF16 活性化 I/O（`kz41`）**:
   - `Conv2dContext` に倣い、`LinearContext` へオプショナルな `parameter_dtype`（および `dataclasses.replace(ctx, dtype=...)` 互換性を維持する `resolved_parameter_dtype`）を追加。
   - Split Fourier の `precision="bf16"` において、`float32` Atom パラメータ・`dP`・`CSTAdam` を維持したまま `bfloat16` 活性化（`x -> y`, `dy -> dx`）をネイティブ受理。非 BF16 アルゴリズムおよび `fp32_exact`/`tf32` レシピでは引き続き不一致 dtype を拒否。
   - `cublasGemmEx` から BF16 の `y`/`dx` を直接書き出し in-place BF16 `spectral_to_spatial` を実行することで、一時 FP32 活性化バッファを排除し層間活性化メモリを半減。

## 単層マッチド比較結果（`kz41`、FP32 活性化 I/O）

ジョブ `kz41` は NVIDIA RTX 6000 Ada Generation（`49,140 MiB`、SM `8.9`、ドライバ `570.86.15`、Python `3.13.11`、PyTorch `2.9.1+cu128`、CUDA `12.8`、CUDART `12090`、Triton `3.5.1`）で実施（`112D` Atom、`tokens = 1,536`、`CSTAdam` vs fused Dense `Adam`、`lr = 0.001`、weight decay 0）。全 144 件の CUDA Graph リプレイ（`48 x 3` モード）が失敗 0・警告 0 で通過した。

### FP32 参照に対する最大相対 L2 誤差（`kz41`、各モード 48 リプレイ）

| モード | FP32 exact | TF32 | BF16 |
| --- | ---: | ---: | ---: |
| `nufft_weight` (full) | `5.60e-7` | `2.96e-4` | `2.63e-3` |
| `nufft_weight_compact` | `7.30e-7` | `2.96e-4` | `2.63e-3` |
| `nufft_weight_packed` | `6.10e-7` | `2.96e-4` | `2.37e-3` |

### BF16 速度比・メモリ比（`kz41`、up/down 射影の中央値）

| 幅 `D` | 実行モード | `packed` / `full` 高速化比 | `packed` / 同精度 Dense 時間比 | `packed` / `full` 最大割当比 |
| ---: | --- | ---: | ---: | ---: |
| 512 | Eager / Graph | `1.01×` / `1.11×` | `1.20×` / **`1.01×`** | `0.871×` / `0.875×` |
| 1024 | Eager / Graph | `1.51×` / `1.59×` | `1.42×` / `1.38×` | `0.667×` / `0.669×` |
| 1536 | Eager / Graph | `2.28×` / `2.05×` | **`1.18×`** / `1.37×` | `0.561×` / `0.561×` |
| 2048 | Eager / Graph | `2.18×` / **`2.56×`** | `1.51×` / **`1.30×`** | **`0.429×`** / **`0.429×`** |

## Native BF16 活性化 I/O および 32層スタック結果（`kp41`）

ジョブ `kp41` は同一 RTX 6000 Ada 上で計測（`tokens = 1,536`、ウォームアップ後 5 ステップ、全出力・全パラメータ有限確認済み）。

### 単層 FP32-IO vs Native BF16-IO（`kp41`、1 ステップあたり ms）

| 射影（`no x ni`、Atom 数） | Dense BF16-IO (Eager / Graph) | Packed Retain FP32→BF16-IO (Eager) | Packed Retain FP32→BF16-IO (Graph) | Retain / Dense (Graph) | NoRetain BF16-IO (Eager / Graph) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `8192 x 2048` (`229,376`) | `1.799 / 1.866` | `2.979 → 2.647` (−11.1%) | `2.917 → 2.701` (−7.4%) | `1.45×` | `3.377 / 3.926` |
| `2048 x 8192` (`229,376`) | `1.724 / 1.831` | `2.852 → 2.590` (−9.2%) | `2.974 → 2.850` (−4.2%) | `1.56×` | `3.740 / 3.881` |
| `6144 x 1536` (`172,032`) | `1.271 / 1.269` | `1.959 → 1.782` (−9.0%) | `1.849 → 1.593` (−13.8%) | **`1.26×`** | `2.171 / 2.026` |
| `1536 x 6144` (`172,032`) | `1.285 / 1.242` | `1.808 → 1.733` (−4.1%) | `1.786 → 1.587` (−11.1%) | **`1.28×`** | `2.156 / 2.208` |
| `2048 x 2048` (`57,344`) | `0.616 / 0.562` | `0.885 → 0.839` (−5.2%) | `0.675 → 0.628` (−7.0%) | **`1.12×`** | `1.002 / 0.776` |

### 32層スタック（`D = 2048, L = 32, tokens = 1,536`、`kp41`）

| スタック | アーム | パラメータ (MiB) | ステップ ms | ピーク割当 MiB | ピーク予約 MiB | Dense 比割当メモリ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32層 FFN (`D=2048`) | `dense_bf16_io` | 4,096.5 | 160.8 | 17,025.8 | 21,948.0 | `1.00×` |
| 32層 FFN (`D=2048`) | `packed_retain_bf16_io` | 280.5 | 236.5 | 5,987.7 | 7,398.0 | **`2.84×` 削減** |
| 32層 FFN (`D=2048`) | `packed_noretain_bf16_io` | 280.5 | 295.7 | **3,976.0** | 5,208.0 | **`4.28×` 削減** |
| 32層 All-CST Transformer (`D=2048`) | `dense_bf16_io` | 6,145.0 | 247.7 | 25,219.9 | 27,430.0 | `1.00×` |
| 32層 All-CST Transformer (`D=2048`) | `packed_retain_bf16_io` | 441.0 | 370.1 | 9,537.7 | 11,060.0 | **`2.64×` 削減** |
| 32層 All-CST Transformer (`D=2048`) | `packed_noretain_bf16_io` | 441.0 | 464.7 | **6,507.9** | 7,924.0 | **`3.88×` 削減** |

4層 `D = 2048` パリティ検証（`retain` vs `noretain`、`saved_weights = 8 vs 0`）：FP32-IO `rel_l2_y = 5.66e-4`, `rel_l2_dx = 8.22e-4`, `max_rel_l2_dp = 2.53e-3`；BF16-IO `rel_l2_y = 4.08e-3`, `rel_l2_dx = 4.48e-3`, `max_rel_l2_dp = 7.98e-3`。なお `kp41` では同一プロセス内で単層 CUDA Graph 計測を先行させたため全アーム共通で約 488 MiB のアロケータプール定数オフセットを含む。

## 検証と証跡

- **CPU スイート（`tools.kernel_dev test --suite cpu`）**: `2,344 passed, 1,803 skipped, 1,492 deselected`（失敗 `0`）。
- **宣言チェック（`tools.kernel_dev prepare` & `check`）**: PASS。
- **配布ビルド（`uv build`）**: sdist・wheel とも正常ビルド確認済み。
- **RTX 6000 Ada GPU pytest（`kz41`）**: `test_split_fourier.py`, `test_split_fourier_cuda.py`, `test_split_fourier_nufft_weight.py` の全 262 件および `test_split_fourier_compact.py --run-slow` の全 87 件が通過（FP64 オラクルによる `Y`・`dX`・全 5 列 `dP` 検証、Zero-`W_hat` 保存テンソル検証、ホットタイル・順序付き gather ストレス試験、Native BF16-IO CUDA Graph リプレイを含む）。

```text
kz40 dc04dfced354ffad7759d3711578e497b1872d58 24b9b19a3a7fe50aaba758e3f1bfa0a678e9ec7be2c710ad18339f7d2fcf57ac (results)
kp40 dc04dfced354ffad7759d3711578e497b1872d58 6ac44f6e07bdbe62b90c492dea55226a855b2781f1f6bab614a27f9dac6cde52 (results)
kz41 da6ceda1153606a3483f57d37300500cfc4c3304 96f729f4f9325d5a2e35982fbafe10fdb1d80a127fe364804907244d6d230acd 7d5b0632d2ab6005d65047c8d33627d4b1b17b502638a0772d477a7be5f094de
kp41 da6ceda1153606a3483f57d37300500cfc4c3304 99d56335592a8e0d463b487a6aa7c07bdcc573539338c2203f2d277cc1912812 bc9383469b08893b29b1ba3b47fbacfaf00adafde058574c395b67d15264fa79
```
