# Split Fourier マルチアーキテクチャ CUDA 線形バックエンドと融合オプティマイザ

[English](split-fourier-cuda-20261225.md) | **日本語**

本記録は、`kernels.split_fourier()` 向けに実装したマルチ世代 CUDA 線形バックエンド（`SplitFourierCudaAlgorithm`, `SplitFourierNufftAlgorithm`）および融合 Split Fourier オプティマイザ（`SplitFourierAdam`, `SplitFourierTrustAdam`）の設計・多世代検証・実機ベンチマーク結果をまとめたものである。対象アーキテクチャは Ampere (`sm_80`, `sm_86`)、Ada Lovelace (`sm_89`)、Hopper (`sm_90a`)、データセンター Blackwell (`sm_100a`)、ワークステーション Blackwell (`sm_120a`) である。

## 1. 数学的・アルゴリズム的構成

長さ $n \ge 8$（$n \equiv 0 \pmod 4$）の 1 次元ユークリッド単位格子上で、各 Split Fourier アトム $p_a = (w_a, c^{\mathrm{out}}_a, s^{\mathrm{out}}_a, c^{\mathrm{in}}_a, s^{\mathrm{in}}_a)$ は分離核因子

$$
f_j(c, s) = \frac{2}{n} \sum_{k=0}^{n/2-1} (\cos s + b_k \sin s)\cos\!\left(\frac{(2k+1)\pi}{n}\left(\frac{c}{h_n} - j\right)\right)
$$

（$h_n = \pi\sqrt{(1-n^{-2})/3}$、$k < n/4$ で $b_k = +1$、$k \ge n/4$ で $-1$）を定義する。本バックエンドは遅延登録 CUDA カタログの下で、4 種類の厳密または精度制御可能な表現を使い分ける。

1. **正規直交半整数ビン スペクトル変換（`spectral_weight` / `spectral_fast_gemm`）**:
   - 半整数ビン DCT/DST を長さ $n/2$ の複素変換へ 2 倍縮小し、サブワープ `__shfl_xor_sync`（$n \le 64$）、1 ワープ・レジスタ内 FFT（$n = 128, 256$）、128 スレッド SoA 共有メモリ FFT（$n = 512, 1024$）、非 2 冪および $n > 1024$ 向け cuFFT フォールバックで評価する。
   - スペクトル空間では重み作用素がランク $A$ 外積 $\widehat{W} = \widehat{F}_{\mathrm{out}}^\top \operatorname{diag}(w) \widehat{F}_{\mathrm{in}}$ となり、特異点のない解析微分が得られる（$\partial/\partial s$ は帯域符号反転係数を三角関数ゼロコストで再利用）。
   - 純 FP32 Dekker double-float ワープ漸化式により、FP64 比 1:64 のコンシューマ／ワークステーション GPU ホットループから FP64 を排除しつつ、FP64 直接余弦和オラクルに対し相対 L2 誤差 `~3e-7` を維持する。
   - カスタム融合 Tensor Core カーネル（`spectral_weight.cuh`）は `mma.sync`（`sm_80`/`sm_86`/`sm_89`/`sm_120a`）、Hopper `wgmma.mma_async`（`sm_90a`）、データセンター Blackwell `tcgen05` TMEM MMA（`sm_100a`）上で決定論的ゼロアトミック Split-K/Split-T 縮約を提供し、直接 `cublasGemmEx` FP32/TF32/BF16 パス（`spectral_fast_gemm.cuh`）と併用する。
2. **閉形式空間直接カーネル（`spatial_direct`）**:
   - FFT ゼロで厳密な閉形式 Dirichlet/Cauchy 和を空間座標で直接評価する。事前計算 4 周期 SoA 分子、6-FMA Horner 三角関数、ハードウェア `__frcp_rn`、可除特異点近傍の厳密有理 Taylor ガード、および決定論的ゼロアトミック Split-K/Split-T スライス縮約（CUDA Graph 反復で 0.0 ビットドリフト）を備える。
3. **有界メモリ Matrix-Free カーネル（`matrix_free`）**:
   - アトムを有界チャンク（チャンク基底 $\le 2\text{--}4\text{ MiB}$、射影バッファ $\le 512\text{ KiB}$）でストリーミング処理し、密行列 $W$, $dW$ や全幅 $[A, n]$, $[B, A]$ テンソルを一切実体化しない。
4. **1 次元 Exponential-of-Semicircle NUFFT（`nufft`, `SplitFourierNufftAlgorithm`）**:
   - $W=8, \beta=18.4$ の ES spreading/gathering、32 点 Gauss-Legendre 逆畳み込み、レジスタキャッシュ済み 1/4 ワープ ES 重み、および両軸バッチ化 cuFFT（1 ステップ 4 回のバッチ cuFFT）により計算量 $O(B(n \log n + A w))$ を達成。FP64 に対し相対 L2 誤差 `3e-7`〜`6e-7` で $n = 16{,}384$（$A = 131{,}072$）までスケールする。
5. **融合 Split Fourier オプティマイザ（`fused_split_fourier_adam.cu`）**:
   - ホスト同期ゼロ・100% CUDA Graph キャプチャ可能な FP32/FP64 カーネル。厳密な FP64 `-expm1(t * log(beta))` バイアス補正と ATen 互換 `lerp`/`fma` モーメント更新を実装：
     - `SplitFourierAdam`（`direction="power"` および `direction="current"`）：チェックポイント互換性を完全維持した 2-pass 融合 Q/K ペアカーネル。
     - `SplitFourierTrustAdam`：長方形 `(no, ni)` 対応の 1-pass ゼロ縮約 `lambda_reg`（$\delta\theta^* = -\eta(V_t + \eta\lambda D_t)^{-1}\hat{m}_t$）および 2-pass `tr_wscale` / `tr_gain` / `tr_gain_sq` 信頼領域射影カーネル。

## 2. マルチアーキテクチャ コンパイルおよびネイティブ SASS 検証

`split_fourier_ext.cu` と `fused_split_fourier_adam.cu` の両拡張は `nvcc 12.9` により全 6 アーキテクチャでエラーゼロ（`12 / 12 PASS`）でコンパイルされた。v2 オブジェクト（`sf_{80,86,89,90a,100a,120a}.o`）に対する `cuobjdump --dump-sass` 逆アセンブルにより、データセンター Blackwell（`sm_100a`, TMEM + `tcgen05`）とワークステーション Blackwell（`sm_120a`, TMA + `mma.sync`, TMEM 非搭載）の分離を含め、各世代固有の Tensor Core 命令発行を確認した。

| 対象 SM | 世代 / 代表 GPU | ビルド結果 (`nvcc 12.9`) | 確認されたネイティブ Tensor Core / TMEM SASS (`sf_*.o`) |
| --- | --- | --- | --- |
| `sm_80` | Ampere (A100) | PASS (2/2) | `96 HMMA.1688.F32.TF32`, `48 HMMA.16816.F32.BF16` |
| `sm_86` | Ampere (RTX 3070 / 3090) | PASS (2/2) | `96 HMMA.1688.F32.TF32`, `48 HMMA.16816.F32.BF16` |
| `sm_89` | Ada Lovelace (RTX 4090 / 6000 Ada / L4) | PASS (2/2) | `96 HMMA.1688.F32.TF32`, `48 HMMA.16816.F32.BF16` |
| `sm_90a` | Hopper (H100 / H200) | PASS (2/2) | `6 HGMMA.64`, `64 HMMA.1688.F32.TF32`, `32 HMMA.16816.F32.BF16` |
| `sm_100a` | Datacenter Blackwell (B200 / GB200) | PASS (2/2) | `6 UTCHMMA`, `64 LDTM`, `4 UTCBAR`, `48 HMMA.1688.F32.TF32`, `24 HMMA.16816.F32.BF16` |
| `sm_120a` | Workstation Blackwell (RTX PRO 6000 / 5090) | PASS (2/2) | `96 HMMA.1688.F32.TF32`, `48 HMMA.16816.F32.BF16` |

## 3. 検証マトリクス

- **ローカル CPU 全回帰スイート**（`CUDA_VISIBLE_DEVICES='' python -m tools.kernel_dev test --suite cpu`）：**2,315 passed, 2,701 skipped, 0 failed**（49.06 秒）。
- **NVIDIA RTX PRO 6000 Blackwell Workstation Edition**（`sm_120a`, 96 GB, PyTorch `2.9.1+cu128`, CUDA `12.8`, `nvcc 12.9`, `ext_cudart 13010`）：**183 passed, 0 failed**（`tests/test_split_fourier.py`, `tests/test_split_fourier_cuda.py`）。
- **NVIDIA A100 80GB PCIe MIG 3g.40gb**（`sm_80`, 40 GB MIG, PyTorch `2.6.0+cu126`, CUDA `12.6`, `nvcc 12.6.85`, `ext_cudart 12060`）：**183 passed, 0 failed**（176.80 秒）。
- **NVIDIA GeForce RTX 3070**（`sm_86`, 8 GB, PyTorch `2.6.0+cu126`, CUDA `12.6`, `nvcc 12.9`, `ext_cudart 12090`）：**183 passed, 0 failed**。カスタム融合カーネルの決定論性を確認（FP32/TF32/BF16 全モードで `det_w = 0.0`, `det_g = 0.0`）。

## 4. 完全ステップ CUDA Graph ベンチマーク結果

すべての計測は CUDA Graph 内でリプレイした 1 完全学習ステップ（forward + backward + optimizer update）の所要時間を示す。TF32/BF16 プランで明示指定しない限り `torch.backends.cuda.matmul.allow_tf32 = False` を厳守した。メモリ列は PyTorch アロケータの **Peak Alloc / Peak Res (MiB)** を区別して記載する。

### 4.1 Suite 1: 4-Head Q/K Attention ワークロード（`24 x 64 = 1536` トークン, $A = 7n$）

#### NVIDIA RTX PRO 6000 Blackwell（`sm_120a`, PyTorch 2.9.1+cu128）

| 幅 ($n$) | アーム | ステップ (ms) | Torch 比 | Dense 比 | Peak Alloc / Res (MiB) | 相対 L2 (`Y` / `dP`) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 64 | `dense_adam` | 0.092 | 3.43x | 1.00x | 25.0 / 48.0 | - |
| 64 | `torch_split_adam` | 0.315 | 1.00x | 0.29x | 59.6 / 90.0 | `3.22e-6` / `3.34e-6` |
| 64 | `cuda_sd_fp32_adam` | 0.180 | 1.75x | 0.51x | 41.2 / 68.0 | `1.30e-7` / `2.10e-7` |
| 64 | `cuda_sd_bf16_adam` | 0.155 | 2.03x | 0.59x | 41.2 / 68.0 | `2.65e-3` / `2.83e-3` |
| 128 | `dense_adam` | 0.141 | 3.86x | 1.00x | 43.5 / 72.0 | - |
| 128 | `torch_split_adam` | 0.546 | 1.00x | 0.26x | 87.4 / 116.0 | `6.74e-6` / `6.71e-6` |
| 128 | `cuda_sw_fp32_current` | 0.256 | 2.14x | 0.55x | 43.2 / 70.0 | `3.45e-7` / `3.41e-7` |
| 128 | `cuda_sd_fp32_adam` | 0.218 | 2.50x | 0.65x | 43.2 / 70.0 | `1.67e-7` / `2.30e-7` |
| 128 | `cuda_sd_bf16_adam` | 0.181 | 3.02x | 0.78x | 43.2 / 72.0 | `2.65e-3` / `2.83e-3` |
| 256 | `dense_adam` | 0.302 | 2.78x | 1.00x | 63.7 / 86.0 | - |
| 256 | `torch_split_adam` | 0.839 | 1.00x | 0.36x | 157.9 / 210.0 | `1.34e-5` / `1.40e-5` |
| 256 | `cuda_sw_fp32_current` | 0.400 | 2.10x | 0.76x | 49.6 / 84.0 | `4.05e-7` / `4.00e-7` |
| 256 | `cuda_sw_tf32_adam` | 0.367 | 2.29x | 0.82x | 49.6 / 84.0 | `4.35e-4` / `4.13e-4` |
| 256 | `cuda_sd_bf16_adam` | 0.338 | 2.49x | 0.89x | 47.7 / 84.0 | `2.61e-3` / `2.90e-3` |
| 512 | `dense_adam` | 0.451 | 4.52x | 1.00x | 154.6 / 188.0 | - |
| 512 | `torch_split_adam` | 2.039 | 1.00x | 0.22x | 337.5 / 470.0 | `2.69e-5` / `2.67e-5` |
| 512 | `cuda_sw_fp32_current` | 0.908 | 2.24x | 0.50x | 75.5 / 128.0 | `5.69e-7` / `5.62e-7` |
| 512 | `cuda_sw_tf32_adam` | 0.527 | 3.87x | 0.86x | 75.5 / 128.0 | `3.82e-4` / `4.00e-4` |
| 512 | `cuda_sw_bf16_adam` | 0.554 | 3.68x | 0.82x | 72.5 / 128.0 | `3.30e-3` / `3.13e-3` |

PRO 6000（`n=512`, `cuda_sw_fp32`）での融合オプティマイザ比較：`adam` 0.962 ms、`power` 0.930 ms、`current` 0.908 ms、`trust:lambda_reg` 0.935 ms、`trust:tr_wscale` 0.959 ms（結合 KKT／信頼領域更新を含めても PyTorch 融合 Adam と同等以上）。

#### NVIDIA GeForce RTX 3070（`sm_86`, PyTorch 2.6.0+cu126）

| 幅 ($n$) | アーム | ステップ (ms) | Torch 比 | Dense 比 | Peak Alloc / Res (MiB) | 相対 L2 (`Y` / `dP`) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 64 | `dense_adam` | 0.376 | 2.43x | 1.00x | 25.0 / 48.0 | - |
| 64 | `torch_split_adam` | 0.913 | 1.00x | 0.41x | 59.6 / 90.0 | `3.29e-6` / `3.06e-6` |
| 64 | `cuda_sd_fp32_adam` | 0.498 | 1.84x | 0.75x | 41.2 / 68.0 | `1.11e-7` / `2.11e-7` |
| 64 | `cuda_sd_bf16_adam` | 0.462 | 1.98x | 0.81x | 41.2 / 68.0 | `2.61e-3` / `2.84e-3` |
| 128 | `dense_adam` | 0.675 | 2.98x | 1.00x | 43.5 / 72.0 | - |
| 128 | `torch_split_adam` | 2.012 | 1.00x | 0.34x | 87.4 / 118.0 | `6.80e-6` / `6.87e-6` |
| 128 | `cuda_sw_fp32_current` | 0.577 | 3.49x | 1.17x | 43.2 / 70.0 | `3.34e-7` / `3.38e-7` |
| 128 | `cuda_sw_bf16_adam` | 0.569 | 3.54x | 1.19x | 43.2 / 70.0 | `3.27e-3` / `3.07e-3` |
| 128 | `cuda_sd_bf16_adam` | 0.518 | 3.89x | 1.30x | 43.2 / 72.0 | `2.66e-3` / `2.88e-3` |
| 256 | `dense_adam` | 0.846 | 5.00x | 1.00x | 63.7 / 86.0 | - |
| 256 | `torch_split_adam` | 4.228 | 1.00x | 0.20x | 157.9 / 210.0 | `1.35e-5` / `1.36e-5` |
| 256 | `cuda_sw_fp32_current` | 1.009 | 4.19x | 0.84x | 49.6 / 84.0 | `4.43e-7` / `4.25e-7` |
| 256 | `cuda_sw_bf16_adam` | 0.869 | 4.86x | 0.97x | 48.9 / 86.0 | `3.72e-3` / `3.37e-3` |
| 256 | `cuda_sd_bf16_adam` | 0.930 | 4.55x | 0.91x | 47.1 / 84.0 | `2.63e-3` / `2.86e-3` |

#### NVIDIA A100 80GB PCIe MIG 3g.40gb（`sm_80`, PyTorch 2.6.0+cu126）

*注：共有 A100 MIG ホスト上の絶対 ms 値にはホスト側 MIG スライス共有・クロック特性が反映される。`Torch 比`・`Dense 比` およびアロケータ使用量は同一セッション内での対比較値である。*

| 幅 ($n$) | アーム | ステップ (ms) | Torch 比 | Dense 比 | Peak Alloc / Res (MiB) | 相対 L2 (`Y` / `dP`) |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 64 | `dense_adam` | 2.984 | 2.75x | 1.00x | 25.0 / 48.0 | - |
| 64 | `torch_split_adam` | 8.195 | 1.00x | 0.36x | 59.6 / 90.0 | `3.28e-6` / `3.06e-6` |
| 64 | `cuda_sd_bf16_adam` | 3.728 | 2.20x | 0.80x | 41.2 / 68.0 | `2.61e-3` / `2.84e-3` |
| 128 | `dense_adam` | 3.711 | 3.82x | 1.00x | 43.5 / 72.0 | - |
| 128 | `torch_split_adam` | 14.174 | 1.00x | 0.26x | 87.4 / 118.0 | `6.80e-6` / `6.87e-6` |
| 128 | `cuda_sw_fp32_current` | 2.690 | 5.27x | 1.38x | 43.2 / 70.0 | `3.13e-7` / `3.38e-7` |
| 128 | `cuda_sw_tf32_adam` | 2.975 | 4.76x | 1.25x | 43.2 / 70.0 | `3.95e-4` / `3.88e-4` |
| 256 | `dense_adam` | 3.717 | 5.48x | 1.00x | 63.7 / 86.0 | - |
| 256 | `torch_split_adam` | 20.383 | 1.00x | 0.18x | 157.9 / 210.0 | `1.35e-5` / `1.36e-5` |
| 256 | `cuda_sw_bf16_adam` | 5.670 | 3.59x | 0.66x | 48.9 / 86.0 | `3.72e-3` / `3.37e-3` |
| 512 | `dense_adam` | 6.466 | 12.11x | 1.00x | 154.6 / 188.0 | - |
| 512 | `torch_split_adam` | 78.302 | 1.00x | 0.08x | 337.5 / 484.0 | `2.68e-5` / `2.69e-5` |
| 512 | `cuda_sw_fp32_adam` | 19.514 | 4.01x | 0.33x | 75.5 / 128.0 | `6.74e-7` / `7.06e-7` |
| 512 | `cuda_sw_tf32_adam` | 7.648 | 10.24x | 0.85x | 75.5 / 128.0 | `3.83e-4` / `4.00e-4` |
| 512 | `cuda_sw_bf16_adam` | 5.769 | 13.57x | 1.12x | 72.5 / 128.0 | `3.31e-3` / `3.23e-3` |

### 4.2 Suite 2: 広幅 / LLM スケーリング（$A = 8n$, CUDA Graph）

#### NVIDIA RTX PRO 6000 Blackwell（`sm_120a`, 96 GB）

| 幅 ($n$) | バッチ ($B$) | アトム数 ($A$) | `dense_adam` (ms / Alloc MiB) | `torch_split_adam` (ms / Alloc MiB) | `cuda_nufft_fp32_adam` (ms / Alloc / Res MiB) | NUFFT vs Torch | NUFFT vs Dense |
| ---: | ---: | ---: | --- | --- | --- | ---: | ---: |
| 512 | 64 | 4,096 | 0.219 / 21.0 | 0.487 / 192.9 | 0.229 / 19.6 / 26.0 | 2.13x | 0.96x |
| 1,024 | 64 | 8,192 | 0.223 / 33.8 | 3.955 / 721.5 | 0.371 / 23.0 / 48.0 | 10.67x | 0.60x |
| 2,048 | 64 | 16,384 | 0.247 / 83.3 | 18.062 / 2,834.7 | 0.549 / 29.8 / 54.0 | 32.89x | 0.45x |
| 4,096 | 64 | 32,768 | 0.596 / 278.3 | 71.712 / 11,285.2 | 0.820 / 43.3 / 60.0 | **87.41x** | 0.73x |
| 4,096 | 128 | 32,768 | 0.715 / 284.3 | 72.924 / 11,287.2 | 1.319 / 67.4 / 114.0 | **55.27x** | 0.54x |
| 8,192 | 64 | 65,536 | 2.134 / 1,052.3 | 287.372 / 45,082.2 | **1.320 / 71.2 / 96.0** | **217.67x** | **1.62x** |
| 8,192 | 128 | 65,536 | 2.396 / 1,064.4 | 290.636 / 45,086.2 | **2.349 / 106.4 / 156.0** | **123.73x** | **1.02x** |
| 16,384 | 64 | 131,072 | 14.288 / 4,136.3 | OOM (>180 GiB) | **2.285 / 112.8 / 184.0** | - | **6.25x** |
| 16,384 | 128 | 131,072 | 9.065 / 4,160.3 | OOM (>180 GiB) | 9.552 / 144.3 / 234.0 | - | 0.95x |

$n = 8{,}192$（$B = 64$）において、`cuda_nufft_fp32_adam` は PyTorch Split Fourier 比 **217.67x**、Dense `nn.Linear` + Adam 比 **1.62x** 高速であり、確保メモリは **Dense 比 14.8 分の 1**（71.2 MiB 対 1,052.3 MiB）、**PyTorch Split Fourier 比 633 分の 1**（45,082.2 MiB）である。$n = 16{,}384$（$B = 64$）では **Dense 比 6.25x 高速・メモリ 36.7 分の 1**（112.8 MiB 対 4,136.3 MiB）に到達した。なお $n = 16{,}384, B = 128$ では `choose_nufft_b_micro` の 32 MiB スクラッチ上限により 2 マイクロバッチ分割（`grad_p` アトミック加算）が発生しており、今後の追加チューニング余地となっている。

#### NVIDIA GeForce RTX 3070（`sm_86`, 8 GB, $B = 64$, $A = 8n$）

| 幅 ($n$) | アトム数 ($A$) | `dense_adam` (ms / Alloc MiB) | `torch_split_adam` (ms / Alloc MiB) | `cuda_nufft_fp32_adam` (ms / Alloc / Res MiB) | NUFFT vs Torch | NUFFT vs Dense |
| ---: | ---: | --- | --- | --- | ---: | ---: |
| 512 | 4,096 | 0.475 / 21.0 | 4.318 / 192.9 | 0.544 / 19.6 / 26.0 | 7.94x | 0.87x |
| 1,024 | 8,192 | 0.454 / 33.8 | 16.251 / 721.5 | 0.979 / 23.0 / 48.0 | 16.60x | 0.46x |
| 2,048 | 16,384 | 0.977 / 83.3 | 63.775 / 2,834.7 | 1.855 / 29.8 / 52.0 | **34.37x** | 0.53x |
| 4,096 | 32,768 | 3.275 / 278.3 | OOM (>8 GiB) | 4.545 / 43.3 / 60.0 | - | 0.72x |

## 5. 再現コマンドと証拠来歴

```bash
# 全 CPU 回帰スイート
CUDA_VISIBLE_DEVICES='' pytest -q

# Split Fourier CUDA 正確性・境界条件・CUDA Graph・融合オプティマイザ試験（183 件）
pytest -q tests/test_split_fourier.py tests/test_split_fourier_cuda.py

# Suite 1（Q/K 4-head attention, A=7n, CUDA Graph）
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite qk --widths 64,128,256,512 --steps 50 --warmup 15 \
  --output-json output/split-fourier-v2/results/bench_qk.json

# Suite 2（広幅 / LLM スケーリング, A=8n, CUDA Graph）
python -u -m benchmarks.cuda.linear.split_fourier_bench \
  --suite scaling --scaling-widths 512,1024,2048,4096,8192 \
  --scaling-batches 64,128 --atom-mult 8 --steps 25 --warmup 5 \
  --skip-correctness --skip-graph-check \
  --output-json output/split-fourier-v2/results/bench_scaling.json
```

生データ JSON・ログ・アーカイブは git 無視領域 `output/split-fourier-v2/` に保存している：

- `src_v2_clean.tar.gz`: SHA-256 `20e868c02849e73bb9c797e12d8247dcccbf227309d46c40f2769c80a82de28d`
- `results/bench_qk_pro6000.json`: SHA-256 `b0bc8601962e5947c0516130917a11c71ca344c32ee8601265013b17021f3835`
- `results/bench_scaling_pro6000.json`: SHA-256 `81f6c15452fcb70e5e4da8ecb744b04a27eda78f8a6b3129e56b8bef28ae5aa4`
- `results/bench_16384_pro6000.json`: SHA-256 `94674591895a044fdaa1d98aa5ca7f1b2bd7246346b2bffc24897d83d8c952b9`
- `results/bench_qk_rtx3070.json`: SHA-256 `dc4e44886e124e75857c413d114d10b05868e2f3f82ebec28157bb0bce240a2e`
- `results/bench_scaling_rtx3070.json`: SHA-256 `0556bbbcf2ee2a9fe9f8a91e588b5a165607a054934c38b29fc0ae881511c627`
- `results/bench_4096_rtx3070.json`: SHA-256 `3626dacbb3c2b9e5c617d347c6342e4a6ef0b90b3c258e49bec57bdf996172f7`
- `results/a100_sm80_run.log`: A100 MIG (`sm_80`) 全 183 テスト通過ログおよび Suite 1 Q/K 計測表。
