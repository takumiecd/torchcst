# Split Fourier モーメント輸送融合 CUDA オプティマイザと v3.1 線形・NUFFT カーネル

[English](split-fourier-moment-cuda-20261225.md) | **日本語**

本記録は、PR #186 で導入されたモデル全体の Split Fourier オプティマイザ（`CSTAdam`, `CSTAdamW`, `CSTRMSprop`）と、PR #185 のマルチアーキテクチャ Split Fourier CUDA 線形・NUFFT バックエンドを統合・極限最適化した Round-3 v3.1 の設計と検証結果をまとめたものである。

## 1. 主な数学的・カーネル最適化のブレークスルー

### 1.1 厳密 $O(1)$ 閉形式の軸クロスグラムと単一パス融合オプティマイザ
PR #186 の `_overlap(new, old, width)` は `[chunk, width // 2]` のスペクトルテンソルを生成して $O(A \cdot n)$ の計算・メモリを消費していた。半整数ビン周波数 $\omega_k = (2k+1)\alpha$（$\alpha = \frac{\pi}{n h_n}$）と帯域区分定数符号 $b_k \in \{+1, -1\}$ が長さ $m = n / 4$・中心 $\mu_+ = m, \mu_- = 3m$ の2帯域へ分離する構造を用いると、`_overlap` の全9要素は共通実包絡関数

$$
U(\theta_r) = \frac{\operatorname{sinc}(m\theta_r)}{\operatorname{sinc}(\theta_r)}, \qquad \theta_r = \alpha(c_{\mathrm{new}} - c_{\mathrm{old}}) - q\pi \in \left[-\tfrac{\pi}{2}, \tfrac{\pi}{2}\right]
$$

と $\operatorname{sinc}(\theta_r) \ge 2/\pi$ に対する商微分公式による **厳密 $O(1)$ 閉形式** へ帰着する（$\Delta c = 0$ から $|\Delta c| = 5000$、幅 $n = 8 \dots 16{,}384$ の全域で桁落ちゼロ。FP64 で通常変位誤差 `8.88e-16`〜`2.35e-15`、ハイブリッド FP32-SFU 高速パスでも `<= 5.96e-7` を確認済み）。

- **CPU/PyTorch (`fourier_moments.py`)**: $O(A \cdot n)$ スペクトル和を厳密 $O(1)$ 閉形式へ置換（`chunk = 65536`、`[chunk, n/2]` 一時配列ゼロ）。
- **単一パス融合 CUDA カーネル (`fused_split_fourier_adam.cu`)**: `fused_cst_adam_step`, `fused_cst_rmsprop_step` およびマルチテーブル一括起動 `fused_cst_adam_foreach_step` / `fused_cst_rmsprop_foreach_step` を追加。FP32/FP64、正方形・長方形 `(no, ni)`、`field_lrs`、`amplitude_weight_decay`、`lr == 0`、ゼロ振幅ガード（`1e-4*rho`, `1e-2*rho`, `[-2, 2]`）、競合ゼロの CUDA Graph `step` 更新に対応：
  - `float32` パラメータ時はモジュラー範囲還元 3 FMA のみを FP64 に残し、ブロック一様な FP64 バイアス補正を `threadIdx.x == 0` の `__shared__` へホイスト、全 `sincosf`・3×3 クロスグラム・5×5 輸送行列・モーメント輸送を純 FP32 SFU で実行（1:64 FP64 GPU 上で $O(n)$ 削減に加えさらに約8〜10倍高速化）。
  - `float64` パラメータ時は完全 FP64 `axis_overlap_fp64` を実行し、明示ヤコビアン／擬似逆行列オラクルと `atol=1e-11, rtol=1e-10` で一致。
- **ゼロクローン・ライフサイクルと CUDA Graph 解禁 (`adamw.py`, `moments.py`, `_coordinate_step.py`, `optimizer.py`)**:
  - 対象 CUDA Split Fourier テーブルを単一パス融合カーネルへ直接分岐し、`old.clone()`・`previous_rms` 確保・冗長なベース提案を全廃。通常の密重みはネイティブ PyTorch `Adam`/`AdamW`/`RMSprop` をそのまま維持し、`movement_penalty == 0` かつ輸送無効時は `atol=0, rtol=0` のビット完全一致を維持。
  - 純 Split Fourier モデルおよび密層混在モデルの両方で、`CSTAdam` / `CSTAdamW` / `CSTRMSprop` の **`capturable=True` CUDA Graph キャプチャ・リプレイを解禁**。

### 1.2 Split Fourier 線形・NUFFT v3.1 カーネル改善
- **`spectral_fast_gemm.cuh` + `half_bin_transform.cuh` + `split_fourier_ext.cu`**:
  - 2D 両軸融合基底生成（`dim3(blocks_x, 2)`）、128-bit ベクトル化 `STG.E.128` / `LDG.E.128`（BF16 は `uint2` 4要素一括書き出し）、全半整数ビン変換パスへの直接 BF16 出力エピローグ統合（BF16 前方・後方でキャストカーネルゼロ）、長方形調和平均クロスオーバー `B*(no+ni) < no*ni`、および `sm_80/86/89/90a/100a/120a` 向け世代別 `AUTO` ディスパッチ。
- **`spatial_direct.cuh` + `spectral_weight.cuh` + `arch_traits.cuh`**:
  - 補償付き sin/cos 漸化式（内ループ ALU 約3倍削減、FP32/TF32/BF16 カーネル内 `sincosf` ゼロ・FP64 ゼロ）、`LDG.128` 先読みと三角関数計算のオーバーラップ、長方形4タイル形状（`32x32`, `32x64`, `64x32`, `64x64`）、Ada `sm_89` 向け L2 予算 Split-K/Split-T（`split_k == 1` ゼロ中間バッファ経路）、64スレッド FP64 事前計算分散。
- **`nufft_large_n.cuh` + `matrix_free.cuh`**:
  - CUDA Graph 安全なキャッシュ済みデバイス属性による適応 VRAM 上限 `choose_nufft_b_micro`（`cudaMemGetInfo` 不使用、`N=16384, B=128` の 32 MiB 分割段差を解消）、L2 適応 `b_tile`（下限 `32`、`<= 8192`/小 L2 GPU で `64` 維持）、ゼロ除算 2D pack/unpack、3:4 長方形へ一般化した 4-in-1 両軸 cuFFT、および長方形対応 `matrix_free` チャンキング（RTX 3070 で `1.37x〜2.39x` 高速化）。

## 2. マルチアーキテクチャ コンパイルとネイティブ SASS 検証（v3.1）

`split_fourier_ext.cu` と `fused_split_fourier_adam.cu` の両拡張を `nvcc 12.9` で全 6 アーキテクチャへビルドし（**12 / 12 PASS**）、`cuobjdump --dump-sass` で各世代のネイティブ Tensor Core / TMEM 命令発行を確認した：

| 対象 SM | 世代 | ビルド (`nvcc 12.9`) | 確認 SASS (`sf_*.o`) |
| --- | --- | --- | --- |
| `sm_80` | Ampere (A100) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |
| `sm_86` | Ampere (RTX 3070 / 3090) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |
| `sm_89` | Ada Lovelace (L4 / 4090 / 6000 Ada) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |
| `sm_90a` | Hopper (H100 / H200) | PASS (2/2) | `HGMMA.64=6`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=48` |
| `sm_100a` | Datacenter Blackwell (B200 / GB200) | PASS (2/2) | `UTCHMMA=6`, `LDTM=64`, `UTCBAR=4`, `HMMA.1688.F32.TF32=80`, `HMMA.16816.F32.BF16=40` |
| `sm_120a` | Workstation Blackwell (RTX PRO 6000 / 5090) | PASS (2/2) | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=64` |

## 3. 検証およびベンチマーク結果

- **ローカル CPU 全回帰スイート**（`CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu`）：**2,352 passed, 2,852 skipped, 0 failed**（54.48 秒）。
- **NVIDIA GeForce RTX 3070**（`sm_86`, 8 GB, PyTorch `2.6.0+cu126`, CUDA `12.6`, `nvcc 12.9`, `ext_cudart 12090`）：**377 passed, 0 failed**（`tests/test_split_fourier.py` + `tests/test_split_fourier_cuda.py`。正方形・長方形における `CSTAdam`/`CSTAdamW`/`CSTRMSprop` の FP64 明示ヤコビアンオラクル一致、純・混在モデルの `capturable=True` 4ステップ CUDA Graph リプレイ一致、および長方形 `(no, ni)` 全 15 線形・NUFFT プランを網羅）。

### 3.1 PR #186 オプティマイザ単体高速化（RTX 3070, FP32, `CSTAdam`, `movement_penalty=1.0, transport_first=True`）

| 形状・アトム数 | PR #186 素実装 $O(An)$ | v3.1 融合 CUDA (Eager) | v3.1 融合 CUDA (Graph) | 高速化倍率 (Graph) |
| --- | ---: | ---: | ---: | ---: |
| `128x128`, $A=256$ (PR #186 smoke) | 3.508 ms | 0.221 ms (15.9x) | **0.0477 ms** | **73.6x** |
| `256x256`, $A=1{,}792$ | 19.641 ms | 0.204 ms (96.5x) | **0.0493 ms** | **398.2x** |
| `512x512`, $A=3{,}584$ | 74.405 ms | 0.205 ms (363.8x) | **0.0273 ms** | **2,723.4x** |
| `512x2048`, $A=4{,}096$ (MLP) | 338.628 ms | 0.209 ms (1,619.9x) | **0.0417 ms** | **8,120.1x** |
| `4096x4096`, $A=32{,}768$ | 5,350.471 ms | 0.202 ms (26,523.2x) | **0.0814 ms** | **65,744.8x** |

### 3.2 Suite 3: 完全学習ステップ（Forward + Backward + PR #186 融合オプティマイザ, RTX 3070）

全 CUDA Graph アームは前方＋後方＋オプティマイザ更新の全工程をグラフ内でキャプチャ・リプレイして計測（warmup 15 + timed 50 ステップ、`allow_tf32=False`）。

| 形状 | バッチ | アトム数 | アーム | ステップ (ms) | Torch 比 | Dense 比 | Peak Alloc / Res (MiB) |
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

## 4. 再現コマンド・Colab L4 ドライバ・証拠来歴

Ada Lovelace (`sm_89`) 実機検証用の `colab-l4-pool` 準拠ドライバ `benchmarks/cuda/linear/split_fourier_l4_driver.py` を同梱している（Colab CLI をプール設定アカウントへログイン後に投入可能）。

```bash
# 全 CPU 回帰スイート
CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu

# Split Fourier + PR #186 融合 CUDA オプティマイザ + CUDA Graph + 長方形全検証（377件）
pytest -q tests/test_split_fourier.py tests/test_split_fourier_cuda.py

# Suite 3: モーメント輸送オプティマイザ比較（PR #186 smoke・正方形・長方形 MLP・広幅 NUFFT）
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite moment_opt --steps 50 --warmup 15 \
  --output-json output/split-fourier-v3/results/bench_moment_opt.json
```

生データ JSON・アーカイブは git 無視領域 `output/split-fourier-v3/` に保存している：
- `src_v3_1.tar.gz`: SHA-256 `073660054f403aa2ac1823ad36c7499df9801399b0fd4e3bfac2beaec490842d`
- `results/bench_moment_opt_rtx3070_v31.json`: SHA-256 `c73e3e2ab5076e0dd0eb0bbfd891ba19d428d463b83f65de955aa7c835dc1de8`
- `results/bench_nufft_rtx3070_v31.json`: SHA-256 `4492f2ad75d41ca0aa9461a56546768a183ebef0e4489bb4d20c995863cda421`
- `results/bench_qk_rtx3070_v3.json`: SHA-256 `8142bfda8e99af5c95ece8191d861f65bccc612228616b58357cd633f7553049`
