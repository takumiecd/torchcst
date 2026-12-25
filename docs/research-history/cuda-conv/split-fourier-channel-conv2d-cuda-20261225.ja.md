# Split Fourier & Channel-Fourier CUDA Conv2d 最適化（Ampere / Ada / Hopper / Blackwell）

[English](split-fourier-channel-conv2d-cuda-20261225.md) | **日本語**

本ノートはブランチ `kernel/conv2d-cuda`（PR #187 上にスタック）で実施した Phase 2 Conv2d CUDA 最適化キャンペーンの記録である。主な成果は以下の 3 点である。

1. **Target A — マルチアーキテクチャ Split Fourier `CSTConv2d` CUDA バックエンド**: 専用拡張 `split_fourier_conv2d_ext.cu` を新設し、`atom_layout="channel_taps"` と `"patch"` の双方、任意の `Kh x Kw`（`1x1`・`3x3`・`5x5`・`4x4`・`16x16`）、`groups >= 1`、`NCHW` および `channels_last`（`NHWC`）、`FP32_EXACT`/`TF32`/`BF16`、`1x1` NHWC のゼロコピー Linear/Matrix-Free/NUFFT 高速経路、デフォルト `retain_weight=False` の共有基底逆伝播、100% CUDA Graph キャプチャ、ならびに PR #186 モーメント輸送オプティマイザ（`CSTAdam`・`CSTAdamW`・`CSTRMSprop`）とのネイティブマルチテンソル互換性を実現した。
2. **Target B — 既存 `cuda_channel_fourier_conv2d`（`v1` + `v2`）の徹底最適化**: `cell_mass(ChebyshevSpec(modes=8))` + `rational_radius` の重み合成・随伴を約 105 カーネル起動から **合計 6 計算起動**（順伝播 3 + 逆伝播 3）へ融合し、スクラッチ HBM を 83.8% 削減、**190/190 カーネルで 0 バイトレジスタスピル**を達成した。さらに CUDA Graph 安全なデバイス側アクティブバンクマスクと直接 `OHWI`（`channels_last`）/ `OIHW` 出力を追加し、厳密 IEEE FP32 の `v1` 互換性を維持しつつオプトイン `v2`（`FP32_EXACT`・`TF32`・`BF16`）プランを導入した。
3. **2 世代実機 GPU 検証と移植性強化**: **NVIDIA GeForce RTX 3070（`sm_86`, PyTorch 2.6.0+cu126）**（**GPU テスト 717/717 PASS**）と **NVIDIA RTX 6000 Ada（`sm_89`, 48 GB / 142 SMs / 96 MiB L2, PyTorch 2.9.1+cu128）**（**GPU テスト 699/699 PASS**）の両実機で検証し、加えて `sm_80`・`sm_86`・`sm_89`・`sm_90a`・`sm_100a`・`sm_120a` の **6 アーキテクチャ `nvcc 12.9` ネイティブ SASS 検証 12/12 PASS** を完了した。

## 1. 主要なカーネル・アーキテクチャ上のブレークスルー

### 1.1 Split Fourier `CSTConv2d` CUDA バックエンド（`conv2d/split_fourier/`）
- **バッチ 3D グリッド Spectral Fast GEMM（`conv2d_spectral_fast.cuh`）**:
  - 単一起動 3D グリッドの 2 軸基底生成器（`build_conv2d_spectral_basis_pair_kernel`, `dim3(blocks_a, 2, t_cur)`）で Linear 版の純 FP32 5 段バイナリべき乗ワープ生成器を再利用（レーン 1..31 で `sincosf` ゼロ、`STG.E.128` / `STG.E.64`）。
  - 全 $T = K_h K_w$ タップを 1 回の `cublasGemmStridedBatchedEx` で一括実行（$T = 1$ では `cublas_gemm_ex_raw` に直接分岐）。
  - 2D グリッド決定論的逆伝播リダクション（`conv2d_spectral_fast_bwd_reduce_kernel`：47 レジスタ、**0 B spill**、厳密な `amp == 0` 処理）と `<= 8 MiB` 上限のスクラッチストリーミング。
  - 共有基底逆伝播（`launch_conv2d_spectral_fast_bwd_shared`）により `retain_weight=False` でもチャンクあたり 1 度だけ `(A_o, F_i)` を構築し、`W_hat`・`U_o`・`V_i_s` の 3 GEMM で L2 ホット再利用。
- **バッチ 2D 半整数周波数変換とコアレス配置・キャストカーネル（`conv2d_half_bin.cuh`, `conv2d_layout.cuh`）**:
  - 直接ストライド入出力（`out_tap_stride`, `out_row_stride`, `col_stride == 1`）により中間転置・コピーなしで `NHWC`（`channels_last` `[no, T, ni]`）または `TAP_MAJOR`（`[T, no, ni]`）を読み書きし、非 2 冪や `> 1024` 幅にはバッチ cuFFT フォールバックを提供。
  - `NCHW` / `channels_last` のストライドを保持する 128-bit ベクトル化双方向キャスト（`fast_cast_f32_to_bf16`・`fast_cast_bf16_to_f32`）で PyTorch の低速な `bfloat16_copy_kernel_cuda` を排除（小規模 `channels_last` 層の BF16 ステップを最大 **3.44x** 高速化）。
- **マルチアーキテクチャ Spatial Direct（`conv2d_spatial_direct.cuh`）と 1x1 Linear/NUFFT 高速経路（`executor.py`, `algorithm.py`）**:
  - 3D グリッド（`blockIdx.z = tap`）の順伝播および 0-spill `exact_f32` 逆伝播が `NHWC` / `TAP_MAJOR` を直接書き出し、`sm_80/86/89/120a` の `mma.sync`、Hopper `sm_90a` の `wgmma.mma_async`（`HGMMA=8`）、Datacenter Blackwell `sm_100a` の `tcgen05`/TMEM（`UTCHMMA=8, LDTM=96, UTCBAR=6`）を発行。
  - `1x1` stride-1 padding-0 dilation-1 groups-1 の `channels_last` 層はゼロコピーで `[N, C, H, W] -> [N*H*W, C]` に展開し、v5.1 Split Fourier Linear（`spectral_weight`・`spatial_direct`・`matrix_free`・`nufft` FP32 $W=8$ / BF16 $W=4$）へ直接ディスパッチ。
  - `cuda_split_fourier_conv2d`（`v1`）と `cuda_split_fourier_conv2d_nufft`（`v1`）に計 15 種の検証済みプランを登録し、厳格な遅延インポート境界（パッケージ読込時の CUDA/Triton/Dynamo/`cpp_extension` 読込数 `0`）を維持。
- **ストリームキャプチャ安全性と移植性強化**:
  - `nufft_large_n.cuh::get_cached_inv_psi` に `cudaStreamIsCapturing` ガードを追加し、クロスストリーム CUDA Graph キャプチャ時に不正な `cudaEventQuery` / 外部 `cudaStreamWaitEvent` が呼ばれないよう修正。
  - `_nvidia_wheel_cufft_ldflags()`（`-L<wheel>/nvidia/cufft/lib -Wl,-rpath,... -l:libcufft.so.11` を解決）を追加し、`radius_cell_mass/executor.py` にも `_nvidia_wheel_include_paths()` を接続して pip wheel 版 PyTorch 2.9+ / CUDA 12.8+ コンテナでの JIT ビルドを完全に通した。
  - `CSTConv2d.__init__` で `execution_declaration()` を事前ウォームアップし、`layout_version == 0` かつ `_id_to_row._version == 0` でのゼロコピー `channel_tap_rows()` を有効化。

### 1.2 `cuda_channel_fourier_conv2d` の徹底最適化（`radius_cell_mass/` および `conv2d/channel_algorithm.py`）
- **起動数削減（約 105 -> 6 計算起動、`torch.profiler` で実測確認）**:
  - 順伝播（3 計算カーネル）：`channel_rational_geometry_kernel` -> `channel_atoms_fused_scatter_kernel` -> `channel_wide_expand_fused_kernel`。
  - 逆伝播（3 計算カーネル）：`channel_wide_project_fused_kernel` -> `channel_wide_fold_2d_fused_kernel` -> `channel_param_grad_fused_kernel`。
- **メモリ・スピル・精度改善**:
  - 小バンク（`b in {0,1,3,5}`）を L2 常駐の重み / `dW` へ直接解析評価し、スクラッチ HBM を **83.8%** 削減。
  - 4 つの広域バンク（`b in {7,9,11,13}`）を単一の 4.25 KiB `__constant__ kChannelWideBasis64[64][17]` テーブルに統合し、デバイス側 `d_active_mask` スキップによりライブなバンク切替を跨ぐ 100% CUDA Graph 安全性とゼロ CPU 同期を実現。
  - パラメータ勾配の 612 B ローカルスタックスピルを完全排除（**`pipeline.cu` の 190/190 カーネルすべて 0 B spill**）。
  - 直接 `OHWI`（`channels_last`）/ `OIHW` 出力（`apply_tap_weights` のコピー・転置を削減）、`-O2 -> -O3` 化、`v1`（`CHANNEL_FOURIER`・`CHANNEL_FOURIER_ACTIVE`）完全保持、オプトイン `v2`（`CHANNEL_FOURIER_V2_FP32`・`CHANNEL_FOURIER_V2_TF32`・`CHANNEL_FOURIER_V2_BF16`）追加。
  - RTX 3070 上の `128x128 3x3` 重み順逆伝播マイクロベンチ（CUDA Graph）：`0.6594 ms`（`v1_fp32_exact`）、`0.6442 ms`（`v2_tf32`）、`0.6388 ms`（`v2_bf16`）。

## 2. マルチアーキテクチャコンパイル・PTXAS スピル監査・ネイティブ SASS 検証（12 / 12 PASS）

- **PTXAS スピル監査（`sm_86`, `nvcc 12.9`, `-O3 --ftz=false`）**:
  - `radius_cell_mass/pipeline.cu`：**190 / 190 カーネル（100%）が 0 バイトスピル**。
  - `split_fourier_conv2d_ext.cu`：**397 / 407 カーネルが 0 バイトスピル**（`conv2d_spectral_fast`・`conv2d_half_bin`・`conv2d_layout`・`fast_cast_f32_to_bf16`・`fast_cast_bf16_to_f32`・`exact_f32` 逆伝播すべて 0 B；残る 10 件は 64 レジスタ上限の高オキュパンシ `spatial_direct` MMA 変種の最小 8 B スピルのみ）。
- **6 アーキテクチャ ネイティブコンパイル & SASS 検証（`nvcc 12.9`, 12 / 12 PASS）**:

| 対象 SM | 世代 | `sf_conv2d` | `ch_fourier` | 検証済みネイティブ SASS（`split_fourier_conv2d_ext.cu`） |
| --- | --- | --- | --- | --- |
| `sm_80` | Ampere (A100) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |
| `sm_86` | Ampere (RTX 3070 / 3090) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |
| `sm_89` | Ada Lovelace (RTX 6000 Ada / L4 / 4090) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |
| `sm_90a` | Hopper (H100 / H200) | PASS | PASS | `HGMMA=8`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=96` |
| `sm_100a` | Datacenter Blackwell (B200 / GB200) | PASS | PASS | `UTCHMMA=8`, `LDTM=96`, `UTCBAR=6`, `HMMA.1688.F32.TF32=96`, `HMMA.16816.F32.BF16=96` |
| `sm_120a` | Workstation Blackwell (RTX PRO 6000 / 5090) | PASS | PASS | `HMMA.1688.F32.TF32=128`, `HMMA.16816.F32.BF16=128` |

## 3. 検証サマリ

- **ローカル CPU 全回帰テスト**: **2,405 passed**（サンドボックス内 `2,354` + `test_graph_clock_schema.py` `51`）、**0 failed**、厳格遅延インポート **PASS**（読込数 `0`）、`ruff check` **0 errors**、wheel パッケージ検証 **PASS**（全 317 ファイル・全 `.cu`/`.cuh` 同梱）。
- **NVIDIA GeForce RTX 3070（`sm_86`, 8 GB, PyTorch 2.6.0+cu126, CUDA 12.6, `nvcc 12.9`）**: **717 passed, 0 failed**（`test_split_fourier_conv2d_cuda.py`・`test_cst_conv_fourier.py`・`test_radius_channel_weight_cuda.py`・`test_cst_conv.py`・`test_split_fourier_cuda.py`）。
- **NVIDIA RTX 6000 Ada（`sm_89`, 48 GB / 142 SMs / 96 MiB L2, PyTorch 2.9.1+cu128, CUDA 12.8, `nvcc 12.9`）**: **699 passed, 0 failed**（`test_split_fourier_conv2d_cuda.py`・`test_cst_conv_fourier.py`・`test_radius_channel_weight_cuda.py`・`test_split_fourier_cuda.py`）。

## 4. 実機ベンチマーク結果（RTX 6000 Ada `sm_89` & RTX 3070 `sm_86`）

すべての CUDA Graph 計測は完全な学習 1 ステップ（重み合成 + 順伝播 + MSE 損失 + 逆伝播 `dX`/`dP` + オプティマイザ更新）をキャプチャ・リプレイし、グローバル `allow_tf32=False` と全形状での FP64 オラクル一致検証を実施している。

### 4.1 Conv2d Suites 1〜3 完全ステップ比較（`channels_last`, RTX 6000 Ada `sm_89` & RTX 3070 `sm_86`）

**RTX 6000 Ada（`sm_89`, ネイティブ Linux）** では、**WideResNet・ResNet-50・ConvNeXt・ViT の全テスト形状で Dense `nn.Conv2d + AdamW` CUDA Graph を上回った**：

| 形状（`channels_last`） | Atoms | Ada 6000 Dense (ms) | Ada 6000 最速 FP32 (ms / 対 Dense) | Ada 6000 最速 BF16 (ms / 対 Dense) | RTX 3070 Dense (ms) | RTX 3070 最速 CST (ms / 対 Dense) |
| --- | ---: | ---: | --- | --- | ---: | --- |
| `wrn_16x32_k3` (`3x3`) | 144 | 0.103 | **0.087** (`auto`, **1.18x**) | **0.067** (`sd_bf16`, **1.54x**); `ch_v2_bf16` **0.096 (1.07x)** | 0.647 | 0.760 (`sd_bf16`, 0.85x; NCHW `sw_tf32` **0.131 / 1.16x**) |
| `wrn_32x64_k3_s2` (`3x3 s2`) | 288 | 0.158 | **0.102** (`sd`, **1.55x**); `ch_v1` **0.130 (1.21x)** | **0.076** (`sd_bf16`, **2.08x**); `ch_v2_bf16` **0.116 (1.36x)** | 1.817 | **0.486** (`sd_bf16`, **3.74x**); `ch_v2_bf16` **0.800 (2.27x)** |
| `wrn_64x64_k3` (`3x3`) | 432 | 0.233 | **0.110** (`sd`, **2.11x**); `ch_v1` **0.169 (1.38x)** | **0.067** (`sd_bf16`, **3.49x**); `ch_v2_bf16` **0.137 (1.71x)** | 2.260 | **0.327** (`ch_v1`, **6.92x**); `sw_bf16` **0.449 (5.04x)** |
| `wrn_64x128_k1_s2` (`1x1 s2`) | 512 | 0.090 | **0.072** (`auto`, **1.26x**) | **0.073** (`sw_bf16`, **1.23x**) | 1.006 | **0.737** (`sd_bf16`, **1.36x**); `ch_v1` **0.880 (1.14x)** |
| `wrn_128x128_k3` (`3x3`) | 576 | 0.345 | **0.133** (`sd`, **2.59x**); `ch_v1` **0.312 (1.11x)** | **0.070** (`sd_bf16`, **4.95x**); `ch_v2_bf16` **0.270 (1.28x)** | 1.598 | **0.316** (`sw_fp32`, **5.05x**); `ch_v2_bf16` **0.929 (1.72x)** |
| `rn50_64x64_k3` (`3x3`) | 576 | 0.295 | **0.174** (`sd`, **1.69x**) | **0.085** (`sd_bf16`, **3.46x**) | 0.479 | **0.212** (`sd_bf16`, **2.26x**); `sd_fp32` **0.304 (1.58x)** |
| `rn50_128x128_k3` (`3x3`) | 864 | 0.363 | **0.149** (`sd`, **2.43x**) | **0.081** (`sd_bf16`, **4.47x**) | 0.621 | **0.343** (`sw_bf16`, **1.81x**); `sw_fp32` **0.375 (1.65x)** |
| `rn50_256x256_k3` (`3x3`) | 1152 | 0.466 | **0.306** (`sd`, **1.52x**) | **0.128** (`sd_bf16`, **3.64x**) | 1.736 | **0.467** (`sd_bf16`, **3.72x**); `sd_fp32` **1.051 (1.65x)** |
| `rn50_512x512_k3` (`3x3`) | 1728 | 0.559 | 0.706 (`sd`, 0.79x; `sw_tf32` **0.496 / 1.13x**) | **0.208** (`sd_bf16`, **2.69x**, VRAM 半減) | 1.327 | **0.755** (`sd_bf16`, **1.76x**, `35.8 vs 71.6 MiB`) |
| `rn50_256x512_k1` (`1x1`) | 2048 | 0.379 | **0.212** (`auto`, **1.79x**) | **0.131** (`sw_bf16`, **2.89x**) | 0.719 | **0.380** (`auto_bf16`, **1.89x**); `auto_fp32` **0.580 (1.24x)** |
| `rn50_512x2048_k1` (`1x1`) | 4096 | 0.401 | **0.344** (`nufft_fp32`, **1.16x**) | **0.261** (`nufft_bf16`, **1.53x**, `36.8 vs 53.2 MiB`) | 0.789 | 0.846 (`nufft_bf16`, 0.93x Dense / **15.70x 対 Torch**) |
| `convnext_rgb_3x96_k4s4` (`4x4 s4`) | 384 | 0.122 | 0.125 (`auto`, 0.97x) | **0.105** (`sd_bf16`, **1.16x**) | 0.244 | 0.248 (`auto_fp32`, 0.98x Dense / **23.05x 対 Torch**) |
| `vit_rgb_3x768_k16s16` (`16x16 s16`) | 3072 | 0.496 | 0.921 (`sw`, 0.54x; `sw_tf32` **0.467 / 1.06x**) | **0.412** (`sw_bf16`, **1.20x**) | 1.089 | 1.967 (`sw_bf16`, 0.55x Dense / **4.76x 対 Torch**) |
| `convnext_96x96_k5_g4` (`5x5 g=4`) | 600 | 0.588 | **0.386** (`sd`, **1.52x**) | **0.202** (`sd_bf16`, **2.91x**) | 1.066 | **0.849** (`sw_fp32`, **1.25x**); `sd_bf16` **0.923 (1.15x)** |
| `convnext_192x768_k1` (`1x1`) | 2048 | 0.382 | **0.233** (`auto`, **1.64x**) | **0.150** (`sw_bf16`, **2.55x**) | 0.855 | **0.411** (`auto_bf16`, **2.08x**); `auto_fp32` **0.657 (1.30x)** |
| `convnext_768x192_k1` (`1x1`) | 2048 | 0.368 | **0.220** (`auto`, **1.67x**) | **0.138** (`sw_bf16`, **2.66x**) | 0.543 | **0.381** (`sw_bf16`, **1.42x**); `auto_bf16` **0.412 (1.32x)** |

*RTX 3070（`sm_86`）小形状 `wrn_64x64_k3` 診断補足*：`wrn_64x64_k3`（`channels_last`）の単独 `torch.profiler` 計測では、Dense の fused `AdamW` が 36,864 重み更新に `205.3 us`（全体 `0.3034 ms`）費やすのに対し、`CSTAdamW` は 2,160 スカラー更新が `< 5 us` で完了し、`sf_sw_fp32` `0.1673 ms`（**1.81x**）・`sf_sw_bf16` `0.1239 ms`（**2.45x**）となった。ネイティブ Linux 環境の RTX 6000 Ada 計測には Windows WSL2 WDDM 固有のクロック／スケジューリング揺らぎがない。

### 4.2 Conv2d Suite 4：多層 ResNet スタック（20 & 48 テーブル、`128c`, `3x3 + 1x1` 混在、`channels_last`）

| スタック & アーム | Ada 6000 (ms) | Ada 6000 対 Dense | RTX 3070 (ms) | RTX 3070 対 Dense | ピーク割当 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `20-layer` `dense_adamw_opt_only_graph` | 0.270 | 1.00x | 0.399 | 1.00x | 26.0 |
| `20-layer` `cst_adamw_opt_only_graph` | **0.006** | **41.64x** | **0.032** | **12.54x** | **1.8**（14.4x 削減） |
| `20-layer` `cst_rmsprop_opt_only_graph` | **0.004** | **70.41x** | **0.044** | **9.15x** | **1.6**（16.3x 削減） |
| `20-layer` `dense_adamw_full_graph` | 1.689 | 1.00x | 2.661 | 1.00x | 27.0 |
| `20-layer` `sf_sw_bf16_cst_adamw_full_graph` | **1.177** | **1.44x** | **2.161** | **1.23x** | **19.0** |
| `48-layer` `dense_adamw_opt_only_graph` | 0.494 | 1.00x | 0.811 | 1.00x | 77.3 |
| `48-layer` `cst_adamw_opt_only_graph` | **0.007** | **74.86x** | **0.037** | **21.90x** | **19.1**（4.0x 削減） |
| `48-layer` `cst_rmsprop_opt_only_graph` | **0.004** | **124.89x** | **0.027** | **30.53x** | **18.7**（4.1x 削減） |
| `48-layer` `dense_adamw_full_graph` | 3.588 | 1.00x | 6.015 | 1.00x | 78.3 |
| `48-layer` `sf_sw_bf16_cst_adamw_full_graph` | **2.801** | **1.28x** | **5.160** | **1.17x** | **20.1**（3.9x 削減） |

### 4.3 Phase 1 Linear・NUFFT・48 テーブル Transformer オプティマイザの Ada Lovelace（`sm_89`）実機計測

RTX 6000 Ada（`sm_89`, 48 GB / 96 MiB L2）上で Phase 1（`benchmarks/cuda/linear/split_fourier_bench.py` Suites 3 & 4）も実機計測し、**`128x128` から `8192x8192`（長方形 `512x2048` / `2048x512` を含む）の全形状で Dense `nn.Linear + AdamW` を上回った**：

| 形状 / スタック | Batch | Atoms | Dense (ms) | 最速 CST FP32 (ms / 対 Dense) | 最速 CST BF16 (ms / 対 Dense) | ピーク割当（CST vs Dense） |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `128x128` | 32 | 256 | 0.109 | **0.058** (`rmsprop`, **1.88x**) | **0.045** (`sw_bf16`, **2.44x**) | 33.0 vs 16.7 MiB |
| `256x256` | 1536 | 1792 | 0.311 | **0.120** (`rmsprop`, **2.59x**) | **0.082** (`sw_bf16`, **3.79x**) | 48.0 vs 44.8 MiB |
| `512x512` | 1536 | 3584 | 0.386 | 0.417 (`rmsprop`, 0.93x) | **0.153** (`sw_bf16`, **2.52x**) | 72.2 vs 58.3 MiB |
| `512x2048` | 128 | 4096 | 0.298 | **0.253** (`nufft_fp32`, **1.18x**) | **0.199** (`nufft_bf16`, **1.50x**) | **46.6 vs 58.0 MiB** |
| `2048x512` | 128 | 4096 | 0.300 | **0.246** (`nufft_fp32`, **1.22x**) | **0.189** (`nufft_bf16`, **1.58x**) | **47.8 vs 58.1 MiB** |
| `4096x4096` | 64 | 32768 | 0.862 | **0.708** (`nufft_both`, **1.22x**) | **0.452** (`nufft_bf16`, **1.90x**, 269x Torch) | **61.5 vs 404.6 MiB**（6.6x） |
| `8192x8192` | 64 | 65536 | 4.049 | **1.413** (`nufft_eager`, **2.86x**) | **1.068** (`nufft_bf16`, **3.79x**) | **91.3 vs 1,512.8 MiB**（16.6x） |
| `48x(256x256)` Opt のみ | 256 | 86016 | 0.495 | **0.013** (`cst_adamw` Graph, **39.37x**); Eager **0.186 (2.65x)** | **0.009** (`cst_rmsprop` Graph, **58.10x**) | **22.6–24.2 vs 64.7 MiB** |

## 5. 再現コマンドと証跡の来歴

```bash
# Conv2d + Linear GPU 全回帰テスト
pytest -q tests/test_split_fourier_conv2d_cuda.py tests/test_cst_conv_fourier.py \
  tests/test_radius_channel_weight_cuda.py tests/test_cst_conv.py tests/test_split_fourier_cuda.py

# Conv2d 全ベンチマーク（WideResNet・ResNet-50・ConvNeXt/ViT・20 & 48 テーブルスタック）
python -m benchmarks.cuda.conv2d.conv2d_bench --suite all --memory-format channels_last --steps 80 --warmup 15
```

Git 管理外の `output/conv2d-v2/`（RTX 3070 `sm_86`）および `output/ada6000-v2/`（RTX 6000 Ada `sm_89`）に保存した生証跡：
- `output/conv2d-v2/src_conv2d_v2.tar.gz`（最終 Ada 6000 スナップショット）: SHA-256 `85ec4350371f32c9f332b23f3f56fd3a4543d5006562c60d1d6ceaeeebc67cdc`
- `output/conv2d-v2/results/channel_fourier_profile_rtx3070.json`: SHA-256 `ce841dcef11baadeec890dceba771eb847102b978e850a62089382993483acd3`
- `output/conv2d-v2/results/bench_conv2d_wideresnet_rtx3070_v2.json`: SHA-256 `ad688589a3e918cb800cdb3b96b786d78d8666ae4e7f782df534d0b5d403373c`
- `output/conv2d-v2/results/bench_conv2d_resnet50_rtx3070_v2.json`: SHA-256 `a380743761575ffe08831a9b14e8e8d6e69c5411582e094c4845cbecc50a1cbc`
- `output/conv2d-v2/results/bench_conv2d_convnext_rtx3070_v2.json`: SHA-256 `5e59541a74a1490159c0eca177ee393255be577143346fa394b5f7b3075277c3`
- `output/conv2d-v2/results/bench_conv2d_multilayer_rtx3070_v2.json`: SHA-256 `2912f1c3b293c33bb9755375568551e92553bac7c868de749de9305c1a775631`
- `output/conv2d-v2/results/sass_6arch_conv2d_v2.json`: SHA-256 `c543199f8bab154627026665cc3e23c658ec70dc1c8b5429168ef8ccd3aa1920`
- `output/ada6000-v2/results/bench_conv2d_wideresnet_ada6000.json`: SHA-256 `d2d8201b682be7c252dd2cd80adfa9ae5ccff98a46c2adbdf800b263ae7b132c`
- `output/ada6000-v2/results/bench_conv2d_resnet50_ada6000.json`: SHA-256 `20f5036735c2d8bdd929da3d35714afa9ae9c2d8c3b2e78ea018575e4706a0f7`
- `output/ada6000-v2/results/bench_conv2d_convnext_ada6000.json`: SHA-256 `2e7077dbc6193acb284f3be969fcd729858fe2fd48e150b779da9939b8bb79c3`
- `output/ada6000-v2/results/bench_conv2d_multilayer_ada6000.json`: SHA-256 `2d521ead7393d133d6b2b09c19e0a4bb7a30b6a3ed7af40604126376d33a74c0`
- `output/ada6000-v2/results/bench_linear_moment_opt_ada6000.json`: SHA-256 `d7c00bf3be415d7372db6bfb5996f47532747732e2158f2a91e866c1071a46c4`
- `output/ada6000-v2/results/bench_linear_multilayer_ada6000.json`: SHA-256 `57e93c0c6ce681908ffd22d2e8fc0db2d26b4666ef76c5b4b7d3cede91bdab5d`
