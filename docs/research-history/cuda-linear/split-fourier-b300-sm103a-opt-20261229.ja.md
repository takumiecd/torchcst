# B300 (SM103a) 向け Split-Fourier CUDA カーネル、融合正規直交フレーム `CSTAdamW`、遅延 `AtomState`、および `torch.compile` 統合

[English (canonical)](split-fourier-b300-sm103a-opt-20261229.md) | 日本語

本変更は、NVIDIA B300 SXM6 AC（`SM103a`, CUDA `13.0`, PyTorch `2.9.1+cu130`）上での Split-Fourier 学習スタック全体（CUDA 線形カーネル、ランタイム状態・ディスパッチ、`torch.compile` / CUDA Graph 対応、融合正規直交フレーム `CSTAdamW`）を最適化するものである。`SM120a` FP8 広幅 FFT パス（`f3a592f7`）およびネイティブ正規直交フレーム `CSTAdamW`（`e56a62fd`）を統合しつつ、数理契約とデフォルトセレクタを維持したまま、4B で **1.65×**（`1,814 → 1,099 ms/step`）、8B で **2.08×**（`3,530 → 1,695 ms/step`、単一 B300 上で 8B Full Dense BF16 の `1,762 ms/step` および 8B Full Dense FP8 の `1,929 ms/step` を実測速度で上回る）のエンドツーエンド高速化を実現した。バックボーン最適化器は **60×〜82.5×** 高速（4B `OptCST = 2.81 ms`、8B `3.73 ms` 対 Dense `168.5 / 307.8 ms`）である。

## 主な変更点

### 1. Split-Fourier CUDA カーネルおよび FP8 スペクトル GEMM（`SM103a` / Blackwell）
- **`hopper_blackwell_mma.cuh`**: NVCC 13.0 環境下で `TCGEN05`（`SM100+` / `SM103a`）の機能ガードが正常にコンパイルされるよう修正。
- **CUDA Graph 安全な静的キャッシュと属性設定**: `v_roots` / `h_roots` / `scales` / `hb_phases` を `(device, shape)` 単位で静的キャッシュし、反復的な `cudaFuncSetAttribute` ホスト呼び出しをロックフリーな `std::atomic<uint64_t>` ビットマスクへ置換（`weight_grid_columns.cuh`, `weight_grid_rows_pairs.cuh`, `half_bin_large.cuh`, `half_bin_transform.cuh`）。
- **単一 `[no, ni]` `dW_hat` GEMM と 228 KiB SMEM チューニング**: 分割されていたスペクトル勾配 GEMM を単一の `[no, ni]` GEMM に統合。B300 の `228 KiB` オプトイン共有メモリを活かして `weight_grid_columns.cuh` を `Cols = 4/8` に拡張し、`half_bin_large.cuh` を 128-bit `uint4`/`float4` SMEM ステージングへ刷新、`rows_pairs_bwd` の重複読み込みを削除。
- **`fp8_gemm.cuh`**: Blackwell ネイティブの `CUBLASLT_MATMUL_DESC_FAST_ACCUM = 0`（`SM >= 10.0`）、64 MiB cuBLASLt ワークスペース、上位 8 ヒューリスティック探索＋スレッドローカルプランキャッシュ、4×4 `__byte_perm` レジスタ転置、融合 `dual_quantize_and_transpose_fp8`、およびゼロコピー `[B, ni]` `x_hat_t_fp8` を実装。
- **`weight_grid_gather.cuh`**: `16384×16384` のインデックス幅を修正し、2 パス並列ブロックスキャンによる gather を導入。
- **CUDA Graph 安全なデュアルストリーム重複と `torch.library.custom_op`**: `W_hat` 展開と `X_hat` 変換を CUDA Graph キャプチャ内で安全に重複実行し、遅延 `torch.library.custom_op` と `PreparedSplitFourierLinear` により `torch.compile(fullgraph=True)` のグラフ分断を解消。

### 2. ランタイム、`AtomState`、および融合 `CSTAdamW`
- **遅延 `AtomState` ID マップ**: `layout_version == 0` の間は `_row_to_id` / `_id_to_row` の確保を遅延し、フォワード経路の読み取りリースを単一の `_ReadParameter` に統合。
- **LR スケジューラ安全な高速キャッシュと単一起動 `CSTAdamW`**: CPython `dict_version` ベースの `_FusedFourierFastCache` 無効化を導入して毎ステップのコサイン LR 倍率更新を即時反映。`CSTAdamW._groups_for_step()` をキャッシュし、通常 CUDA `AdamW` は既定で `fused=True`、FSDP2 `Shard(0)` の `DTensor.to_local()` にも対応。
- **`fused_split_fourier_adam.cu`**: `sm_103a` 対応、`orthonormal_frame=True` テンプレート特殊化、Algorithm 1（`||w||_2 <= 0.5`）円錐多項式により Atom あたり `sincosf` を `6 → 2` 回に削減、`float4` SMEM `[128, 5]` ステージング、および `kMaxHeteroTables = 224` 拡張により 32 層 4B/8B モデルの全 224 CST 重みテンソルを**単一カーネル起動**で更新。

## NVIDIA B300 (`SM103a`) 実機検証

NVIDIA B300 SXM6 AC（`SM103a`, compute capability `[10, 3]`, CUDA `13.0`, PyTorch `2.9.1+cu130`, `TRITON_PTXAS_PATH=/opt/share/modules/cuda/13.0.2/bin/ptxas`）にて計測。

### エンドツーエンド 4B / 8B 4 象限学習スループット（`32,768` tok/step, `seq_len=1024`, `--compile-ops`）

| スケール | 構成 / 精度 | レイアウト (`mb×ga`, `gc`) | Step (ms) | Tok/s | Peak Alloc (GiB) | Peak Res (GiB) | `OptOrd` (ms) | `OptCST` (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B** (`15.96×` 圧縮) | **All-CST FP8** | `32×1, gc=OFF` | **`1,098.57`** | **`29,827.9`** | **`113.70`** | `118.18` | `6.30` | **`2.81`** |
| **4B** (`15.96×` 圧縮) | All-CST BF16 | `32×1, gc=OFF` | `1,182.08` | `27,720.6` | `139.66` | `146.19` | `6.34` | `2.82` |
| **4B** | Full Dense BF16 | `32×1, gc=OFF` | `870.74` | `37,632.5` | `154.42` | `156.77` | `168.52` | — |
| **4B** | Full Dense FP8 (per-tensor, compiled) | `32×1, gc=OFF` | `1,053.28` | `31,110.4` | `149.40` | `153.37` | `159.61` | — |
| **8B** (`23.20×` 圧縮) | **All-CST FP8** | `32×1, gc=OFF` | **`1,694.87`** | **`19,333.7`** | `155.92` | `160.71` | `8.22` | **`3.73`** |
| **8B** (`23.20×` 圧縮) | All-CST BF16 | `32×1, gc=OFF` | `1,900.08` | `17,245.6` | `191.87` | `199.14` | `8.32` | `3.76` |
| **8B** | Full Dense BF16 | `32×1, gc=ON` | `1,761.86` | `18,598.5` | `101.27` | `109.03` | `307.82` | — |
| **8B** | Full Dense FP8 (per-tensor, compiled) | `32×1, gc=ON` | `1,928.90` | `16,987.9` | `101.39` | `109.41` | `302.35` | — |
| **8B** (`23.20×` 圧縮) | **All-CST FP8（省 VRAM）** | `16×2, gc=ON` | `2,925.94` | `11,199.1` | **`21.04`** | **`28.85`** | `8.21` | `3.73` |
| **8B** | Full Dense BF16（省 VRAM） | `16×2, gc=ON` | `1,797.26` | `18,232.2` | `107.10` | `111.01` | `306.89` | — |

- 最適化前ベースライン（`4B All-CST FP8`: `1,814.0 ms/step`、`8B All-CST FP8`: `3,529.5 ms/step`）比で **4B 1.65×**・**8B 2.08×** のエンドツーエンド高速化を達成。
- **8B** では All-CST FP8 が**勾配チェックポイントなし**（`155.9 GiB` alloc）で収まり、単一 B300 上の実測スループットで Full Dense BF16（`1,761.9 ms/step`, `gc=ON`）および Full Dense FP8（`1,928.9 ms/step`, `gc=ON`）の双方を上回る。`gc=ON`（`16×2`）時は **`21.04 GiB`** 対 Dense **`107.10 GiB`**（**VRAM `5.09×` 削減**）。
- FineWeb-Edu **4B 1,000 ステップ（`32.8M` tok, `524,288` val tok）** での厳密な FP8 対 BF16 精度一致：`4b_b300_all_fp8` = **`4.68335` CE**（`108.13` PPL）対 `4b_b300_all_bf16_524k` = **`4.68343` CE**（`108.14` PPL、差 `0.00008` CE — FP8 劣化ゼロ、4B Full Dense `4.7290` CE に勝利）。

## 検証と証跡

- **CPU テストスイート**: **`2,456 passed, 0 failed`**。
- **宣言境界チェック (`python -m tools.kernel_dev check`)**: **PASS**（`catalog_sha256: 4e2913a7b75dc58b7ba75141203daa82418e38037ee815aa8684dbc0a9d7f6ed`）。
- **B300 `SM103a` 実機 CUDA テスト**（`commit 9c68bb87` + lint 修正 `f3722138`）: **`373 / 373` passed, `0` failed**（B300 最適化・FP64 オラクル一致・CUDA Graph キャプチャ／リプレイ・`torch.compile(fullgraph=True)`・異種テンソル `CSTAdamW` GradScaler を含む新規 44 テストを含む）。

```text
bench_4b_mb32_ga1_gc0_compile.json       7243c9882b2e0b6810d43758272cb1170a838e3d6c877c64e4409bc4c5a3734f
bench_4b_dense_fp8_fair_mb32_ga1_gc0.json b3e83d6075001cac2125a9d6103d5dd5f774f5e72294924899d67de7ae4e2b08
bench_8b_cst_mb32_ga1_gc0_compile.json   e94cf2d823b55b80fb81c74e369473dc58e7075a513b31135e67c9df0f67921b
bench_8b_dense_mb32_ga1_gc1_compile.json 41cc0a09d34c24c1b7f27fb17d78769f144b29f950f194b1e39f4e71e50477ea
bench_8b_dense_fp8_fair_mb32_ga1_gc1.json 79a53e693ccbb239544a4608c330a54c642b1edda1c1c53dc6c144d860a9817d
bench_8b_mb16_ga2_gc1_compile.json       d14c0b9b05ad5899036b9d86c25b11775c1d7e003711292588d0a34157a099cf
4b_b300_all_bf16_524k/summary.json       9d0a861d4a7954973ee2461ba062fb71a4af6971ea79f9e6ee78bc3f2b09178f
```
