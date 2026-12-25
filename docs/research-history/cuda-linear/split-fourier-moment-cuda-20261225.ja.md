# Split Fourier モーメント輸送融合 CUDA オプティマイザと v5.1 線形・NUFFT カーネル

[English](split-fourier-moment-cuda-20261225.md) | **日本語**

本記録は、PR #186 のモデル全体 Split Fourier モーメントオプティマイザ（`CSTAdam`, `CSTAdamW`, `CSTRMSprop`）と PR #185 のマルチアーキテクチャ Split Fourier CUDA 線形・NUFFT バックエンドを統合し、Ampere（`sm_80`/`sm_86`）・Ada Lovelace（`sm_89`）・Hopper（`sm_90a`）・Datacenter Blackwell（`sm_100a`）・Workstation Blackwell（`sm_120a`）の全 6 世代へ向けて極限最適化した Round-3〜Round-5（`v5.1`）の設計と検証結果をまとめたものである。

## 1. 主な数学的・カーネル最適化のブレークスルー

### 1.1 厳密 $O(1)$ 閉形式の軸クロスグラムと 64 テーブル単一起動融合オプティマイザ
PR #186 の `_overlap(new, old, width)` は `[chunk, width // 2]` のスペクトルテンソルを生成して $O(A \cdot n)$ の計算・メモリを消費していた。半整数ビン周波数 $\omega_k = (2k+1)\alpha$（$\alpha = \frac{\pi}{n h_n}$）と帯域区分定数符号 $b_k \in \{+1, -1\}$ が長さ $m = n / 4$・中心 $\mu_+ = m, \mu_- = 3m$ の2帯域へ分離する構造を用いると、`_overlap` の全9要素は共通実包絡関数

$$
U(\theta_r) = \frac{\operatorname{sinc}(m\theta_r)}{\operatorname{sinc}(\theta_r)}, \qquad \theta_r = \alpha(c_{\mathrm{new}} - c_{\mathrm{old}}) - q\pi \in \left[-\tfrac{\pi}{2}, \tfrac{\pi}{2}\right]
$$

と $\operatorname{sinc}(\theta_r) \ge 2/\pi$ に対する商微分公式による **厳密 $O(1)$ 閉形式** へ帰着する（$\Delta c = 0$ から $|\Delta c| = 5000$、幅 $n = 8 \dots 16{,}384$ の全域で桁落ちゼロ。FP64 で通常変位誤差 `8.88e-16`〜`2.35e-15`、FP32-SFU 高速パスでも `<= 5.96e-7` を確認済み）。

- **CPU/PyTorch (`fourier_moments.py`)**: $O(A \cdot n)$ スペクトル和を厳密 $O(1)$ 閉形式へ置換（`chunk = 65536`、`[chunk, n/2]` 一時配列ゼロ）。
- **64 テーブル単一起動・融合 CUDA カーネル (`fused_split_fourier_adam.cu`, `executor.py`)**:
  - 単一パス `fused_cst_adam_step`, `fused_cst_rmsprop_step`、異種パラメータ対応 `foreach` 起動、および **最大 64 テーブルを 1 カーネル起動で一括更新する一様マルチテンソルカーネル**（`cst_adam_multitensor_uniform_kernel`: 56 regs, 3,136 B smem, 3,832 B cmem0, **0 B spill**、`cst_rmsprop_multitensor_uniform_kernel`: 53 regs, 2,560 B smem, 3,288 B cmem0, **0 B spill**）を実装。CTA 共有 `__shared__ AxisConstantsF32` と 64 エントリ一括 `bump_steps_multi_kernel` を統合。
  - ホスト事前計算 `log_beta1`/`log_beta2`、純 FP32 モーメント重み、デバイス側 `log(double)` 全廃、`use_prev == true` 時の冗長な `bc2` `expm1` 除去により、通常学習ステップ（`|dc| < 16` かつ `|theta| < 1.5`）では **GPU 上の FP64 命令ゼロ**（大ジャンプ時のみ厳密 FP64 モジュラー範囲還元へフォールバック）。
  - `fused_split_fourier_adam.cu` 内の **全 24 / 24 カーネルが 0 bytes spill**。
- **ゼロクローン・`_FusedFourierFastCache`・CUDA Graph 解禁 (`_group_validation.py`, `_coordinate_step.py`, `optimizer.py`)**:
  - 対象 CUDA Split Fourier テーブルを単一パス融合カーネルへ直接分岐し、`old.clone()`・`previous_rms` 確保・冗長なベース提案を全廃。通常の密重みはネイティブ PyTorch `Adam`/`AdamW`/`RMSprop` をそのまま維持し、`movement_penalty == 0` かつ輸送無効時は `atol=0, rtol=0` のビット完全一致を維持。
  - 強参照を持たない `_DictVersionGuard` フォールバック（PyTorch 2.6 / 2.7+ 両対応）と `_FusedFourierFastCache` を導入し、48 テーブル Eager Python オーバーヘッドを激減（Eager `CSTAdamW` `0.539 ms` が Dense `AdamW` CUDA Graph `0.697 ms` を **1.29x 上回る**）。
  - 純 Split Fourier モデルおよび密層混在モデルの両方で、`CSTAdam` / `CSTAdamW` / `CSTRMSprop` の **`capturable=True` CUDA Graph キャプチャ・リプレイを解禁**。

### 1.2 Split Fourier 線形・NUFFT v5.1 カーネル改善
- **NUFFT v5 (`nufft_large_n.cuh`)**:
  - **ワープ毎ピンポン SMEM（`8,192 B`）＋ワープ内無条件バタフライ・レジスタ事前集約**（`warp_precombine_and_smem_add<W>`）により、同一 `u_floor` のアトムをレジスタ内で先に合算してから SMEM `atomicAdd` へ送出（**SMEM アトミック 3.9x〜7.3x 削減、グローバルアトミック 15.7x〜29.4x 削減、SMEM ヒット率 99.2%〜100%**）。ダブルバッファ切替により同期バリアも **バッチ当たり `0.5 __syncthreads()`** へ半減。
  - `kMaxSortBins = 2048`（`8 KiB` ヒストグラム＋1-CTA スキャン）で `n = 4096` まで厳密な `u_floor` ソートを実現。
  - ロックステップ両軸 `compute_es_pair_lanes<W>` により FP64 ターン数・`sincosf`・帯域ゲイン計算を `q==0` と `q==1` のみで並列計算し `__shfl_sync` 配信（**FP64/SFU 計算量を 8x〜16x 削減**）。
  - `bwd_process_one_b` の並び替えにより全レジスタスピルを完全解消（`nufft_bwd_fused_kernel<4/8, true, true>`: **56〜64 regs, 8,192 B smem, 0 B spill**）し、SM 数適応 `choose_nufft_grid_b<W>` を導入。
  - 結果：NUFFT BF16（`W=4`）は **`512 B=64` で 1.70x 高速化**（`0.665 -> 0.444 ms`、Dense `0.474 ms` を突破）、**`4096 B=64` で Dense 比 1.65x 高速**、**`8192 B=64` で Dense 比 2.55x 高速かつメモリ 16.6 分の 1（`91.3 vs 1,512.8 MiB`）** を達成。
- **Matrix-Free v5 (`matrix_free.cuh`)**:
  - 2D 両軸融合 `mf_gen_basis_pair_kernel`（基底起動回数半減）＋並列 Lane-0/1 `float4`（`LDG.E.128`）`mf_reduce_uv_grad_p_kernel`。
- **Spectral Fast GEMM・半整数ビン変換・ディスパッチ (`spectral_fast_gemm.cuh`, `half_bin_transform.cuh`, `split_fourier_ext.cu`)**:
  - 基底生成・後方縮約内の 32 レーン並列 `sincosf` を、Lane-0/1 の `sincosf`＋純 FP32 5段二進累乗 `lane_init_phasor_binexp` へ置換（**レーン 1..31 の `sincosf` ゼロ**）。
  - `float4 -> uint2` ベクトル化 `fast_f32_to_bf16_kernel` および単一起動 2 テンソル変換 `fast_dual_f32_to_bf16_kernel` により低速な PyTorch `bfloat16_copy_kernel_cuda` を置換（`SW_BF16_256` の 18.5% ボトルネックを解消）。
  - NUFFT / Matrix-Free 内の不要な `at::zeros`（`FillFunctor`）撤去、`N=128, 256` での `half_bin` 2-wave テール解消、全 6 世代向け `select_auto_mode_for_sm` 調整。
- **Spatial Direct・Spectral Weight v5 (`spatial_direct.cuh`, `spectral_weight.cuh`, `arch_traits.cuh`)**:
  - 補償付き sin/cos 漸化式（FP32/TF32/BF16 カーネル内 `sincosf` ゼロ・FP64 ゼロ）、`LDG.128` 先読み、長方形 4 タイル形状（`32x32`, `32x64`, `64x32`, `64x64`）、Ada `sm_89` 向け L2 予算 Split-K/Split-T、約数スナップ付き `choose_bwd_split_t`、タイル毎 `s_red` による `dw_buf` / `da0..ds1` レジスタ圧迫解消、および `exact_f32` 後方カーネルの `__launch_bounds__(128, 4)` 化（全 `spectral_weight`・`exact_f32` カーネル **0 B spill**、`SD_BF16_256` で 1.27x 高速化）。

## 2. マルチアーキテクチャ コンパイル・PTXAS スピル監査・ネイティブ SASS 検証（v5.1）

- **PTXAS スピル監査（`sm_86`, `nvcc 12.9`, `-O3 --ftz=false`）**: 全 **297 / 302 カーネルが厳密に 0 bytes spill**（NUFFT・Spectral Weight・Spectral Fast・Half-Bin・Matrix-Free・`exact_f32`・全 24/24 オプティマイザが 100% ゼロスピル。残り 5 個は 64-reg 上限で 67% 高占有率を維持している `spatial_direct` MMA バリアントの最小 8 B スピル）。
- **全 6 アーキテクチャ ネイティブビルド＆SASS 検証（`nvcc 12.9`, 12 / 12 PASS）**:

| 対象 SM | 世代 | ビルド (`nvcc 12.9`) | 確認 SASS (`split_fourier_ext.cu`) |
| --- | --- | --- | --- |
| `sm_80` | Ampere (A100) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |
| `sm_86` | Ampere (RTX 3070 / 3090) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |
| `sm_89` | Ada Lovelace (L4 / 4090 / 6000 Ada) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |
| `sm_90a` | Hopper (H100 / H200) | PASS (2/2) | `HGMMA=8`, `HMMA.1688.F32.TF32=112`, `HMMA.16816.F32.BF16=112` |
| `sm_100a` | Datacenter Blackwell (B200 / GB200) | PASS (2/2) | `UTCHMMA=8`, `LDTM=96`, `UTCBAR=6`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=96` |
| `sm_120a` | Workstation Blackwell (RTX PRO 6000 / 5090) | PASS (2/2) | `HMMA.1688.F32.TF32=144`, `HMMA.16816.F32.BF16=144` |

## 3. 検証およびベンチマーク結果（v5.1）

- **ローカル CPU 全回帰スイート**（`CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu`）：**2,354 passed, 2,902 skipped, 0 failed** ＋厳格 lazy-import 確認（`import torchcst, torchcst.optim` 時に CUDA/Triton/Dynamo/`cpp_extension` モジュール追加 **0 件**）。
- **NVIDIA GeForce RTX 3070**（`sm_86`, 8 GB, PyTorch `2.6.0+cu126`, CUDA `12.6`, `nvcc 12.9`, `ext_cudart 12090`）：**427 passed, 0 failed**（`tests/test_split_fourier.py` + `tests/test_split_fourier_cuda.py`。正方形・長方形における `CSTAdam`/`CSTAdamW`/`CSTRMSprop` の FP64 明示ヤコビアンオラクル一致、純・混在モデルの `capturable=True` 4ステップ CUDA Graph リプレイ一致、64 テーブルマルチテンソル一致、および長方形 `(no, ni)` 全 15 線形・NUFFT プランを網羅）。
- *Ada L4（`sm_89`）および Blackwell PRO 6000（`sm_120a`）に関する注記*：v5.1 最終計測時、Colab L4 割り当てエンドポイントが一時 `503 Service Unavailable`（`pool.py` 復旧後にサーバー残存セッション 0 件確認済み）、共用 Kyutech RTX PRO 6000 は他ジョブ稼働中（GPU 使用率 94%）であったため、`sm_89` / `sm_120a` については上記 `nvcc 12.9` ビルドおよびネイティブ SASS を検証済み。単独 L4 ドライバ（`benchmarks/cuda/linear/split_fourier_l4_driver.py`）は在庫復帰次第そのまま実行可能。

### 3.1 Suite 4: 12 層 Transformer マルチテンソル・オプティマイザ（24 & 48 テーブル、`256x256`、$A=1{,}792$、RTX 3070）

| テーブル数・総アトム数 | アーム | ステップ (ms) | Eager 比 | Dense 比 | Peak Alloc / Res (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| `24x(256x256)`, `43,008` | `dense_adamw_opt_only_graph` | 0.399 | 0.93x | 1.00x | 24.5 / 28.0 |
| `24x(256x256)`, `43,008` | `cst_adamw_opt_only_eager` | **0.370** | 1.00x | **1.08x** | **4.0 / 4.0** |
| `24x(256x256)`, `43,008` | `cst_adamw_opt_only_graph` | **0.168** | 2.20x | **2.37x** | **4.0 / 8.0** |
| `24x(256x256)`, `43,008` | `cst_rmsprop_opt_only_graph` | **0.101** | 3.67x | **3.96x** | **3.2 / 6.0** |
| `48x(256x256)`, `86,016` | `dense_adamw_opt_only_graph` | 0.697 | 0.77x | 1.00x | 64.7 / 72.0 |
| `48x(256x256)`, `86,016` | `cst_adamw_opt_only_eager` | **0.539** | 1.00x | **1.29x** | **24.2 / 28.0** |
| `48x(256x256)`, `86,016` | `cst_adamw_opt_only_graph`（カーネル `50.95 us`） | **0.059** | 9.09x | **11.76x** | **24.2 / 30.0** |
| `48x(256x256)`, `86,016` | `cst_adamw_both_opt_only_graph`（1次+2次輸送） | **0.059** | 9.10x | **11.77x** | **24.2 / 30.0** |
| `48x(256x256)`, `86,016` | `cst_rmsprop_opt_only_graph`（カーネル `20.32 us`） | **0.041** | 13.10x | **16.94x** | **22.6 / 30.0** |

### 3.2 Suite 3: 完全学習ステップ（Forward + Backward + PR #186 融合オプティマイザ, RTX 3070）

全 CUDA Graph アームは前方＋後方＋オプティマイザ更新の全工程をグラフ内でキャプチャ・リプレイして計測（warmup 12 + timed 50 ステップ、`allow_tf32=False`、厳密 FP64 参照検証付き）。

| 形状 | バッチ | アトム数 | アーム | ステップ (ms) | Torch 比 | Dense 比 | Peak Alloc / Res (MiB) | Rel L2 (Y / dX / dP) |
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

### 3.3 Suite 2: 広幅・LLM 線形スケーリング主要結果（`B=64`, $A=8n$, CUDA Graph, RTX 3070）

| 形状 | アトム数 | `dense_adam` | `torch_split_adam` | `cuda_nufft_fp32_adam` | `cuda_nufft_bf16_adam` | Peak Alloc (NUFFT vs Dense) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `512x512` | 4,096 | 0.474 ms | 4.317 ms | 0.519 ms (8.31x Torch) | **0.444 ms (1.07x Dense, 9.72x Torch)** | 35.9 vs 22.5 MiB |
| `1024x1024` | 8,192 | 0.512 ms | 16.242 ms | 0.933 ms (17.41x Torch) | **0.702 ms (23.14x Torch)** | **39.3 vs 56.5 MiB** |
| `2048x2048` | 16,384 | 0.975 ms | 63.780 ms | 1.554 ms (41.05x Torch) | **1.264 ms (50.44x Torch)** | **46.2 vs 126.6 MiB** |
| `4096x4096` | 32,768 | 3.267 ms | (8 GB WDDM skip) | **2.800 ms (1.17x Dense)** | **2.028 ms (1.61x Dense)** | **59.7 vs 388.3 MiB** |

## 4. 再現コマンド・Colab L4 ドライバ・証拠来歴

Ada Lovelace（`sm_89`）実機検証用の `colab-l4-pool` 準拠ドライバ `benchmarks/cuda/linear/split_fourier_l4_driver.py` を同梱している。

```bash
# 全 CPU 回帰スイート＋厳格 lazy-import 確認
CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu

# Split Fourier + PR #186 融合 CUDA オプティマイザ + CUDA Graph + 長方形全検証（427件）
pytest -q tests/test_split_fourier.py tests/test_split_fourier_cuda.py

# Suite 3 & Suite 4: モーメント輸送オプティマイザ比較・12 層マルチテンソルベンチマーク
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite moment_opt --steps 50 --warmup 12 \
  --output-json output/split-fourier-v5-final/results/bench_moment_opt.json
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite multilayer --steps 80 --warmup 15 \
  --output-json output/split-fourier-v5-final/results/bench_multilayer.json
```

v5.1 生データ JSON・アーカイブは git 無視領域 `output/split-fourier-v5-final/` に保存している：
- `src_v5_final.tar.gz`: SHA-256 `cd0fb9c0718fe71b6102fbad1da3c7e7e6db30a9619d07a3e6869a67a94cb017`
- `results/bench_qk_rtx3070_v5_final.json`: SHA-256 `b595472caa3448c9870262cf2d18b0b31f5b479f50771fa2380f63552093fa38`
- `results/bench_scaling_rtx3070_v5_final.json`: SHA-256 `9a6442d2071545f607238d05ee10b452f6713c1599be7517ab8cf6aa27fe07e4`
- `results/bench_4096_rtx3070_v5_final.json`: SHA-256 `c9b25f12e38aa3404a105c8aab4c55dbcee7fd7c57757294df64f37a991d418f`
- `results/bench_moment_opt_rtx3070_v5_final.json`: SHA-256 `813acf4bdf72264eec0d589517e10c30b816245cd83fb0a847a7f3918d4184fd`
- `results/bench_multilayer_rtx3070_v5_final.json`: SHA-256 `9289b98da2c2f5a8451a2bb1f9db839e894c09d502c0351a99a11cad574ac136`
- `results/sass_6arch_v5_final.json`: SHA-256 `120e059690cee4216e1d6cd8737423ce8c498b1d8654d3ee320b6c062c90e777`
