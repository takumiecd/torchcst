# RTX 6000 Ada における大規模 Atom の Split Fourier FFN 射影

[English (canonical)](split-fourier-large-ffn-20261226.md) | 日本語

今回測った FP32 FFN では、メモリに余裕があれば重み保持付きの `nufft_weight` を明示指定する。既定のセレクターは変更していない。各射影を 112D Atom にしたとき、Eager での 1 更新は **D=512 で 0.68〜0.72 ms**、**D=1024 で 2.52〜2.93 ms** だった。従来のスペクトル方式に対する高速化率はそれぞれ 32〜34 倍と 55〜69 倍である。今回の条件では Dense Adam の方が速かった。

## 変更点

従来のスペクトル方式では重みの全周波数で全 Atom を評価していた。新方式では各 Atom を、軸ごとに分離できる 8 × 8 の Kaiser–Bessel 窓（β=18.7）で [出力/2, 入力/2] の複素格子 8 枚に展開する。各軸の 2 帯域と相対符号の 2 通りに対応し、中心周波数には半ビンのずれも含める。2 次元逆 FFT、窓の周波数応答の補正、従来の半ビン基底変換で空間重みを得る。逆伝播では随伴演算を行い、振幅で割ることなく窓・帯域利得・位相を微分する。

P = 出力 × 入力と置くと、定数倍を除いた合成の計算量は O(AP) から O(64A + P log P) に変わる。活性値に対する密行列積には引き続き O(バッチ × P) を要する。4 × 8 のタイルごとに最大 64 件を集計し、枠を超えた寄与だけを後段で加算する。超過分のキューは Atom あたり最大 1 レコード分を事前確保する。タイル配置を使えない形状は直接アトミック加算する。アトミック加算と集計順序のため非決定的な方式である。

`SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32` は入力勾配が必要な場合に FP32 の重みを保持する。`SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32` は逆伝播で再構成する。レシピの `fp32_exact` は演算精度の指定で、TF32 を無効にする。既存の `split_fourier_nufft_v1` の仕様に従い、**NUFFT による合成には近似が入る**。両軸とも 16 以上の 8 の倍数に限る。autocast、決定的実行、作業メモリの固定上限が指定された場合には選択できない。FFT ライブラリが使う領域はデバイスに依存する。既存の公開レイヤーで内部プランを指定する例を示す。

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

## 同一条件での結果

実験 `kg11` では NVIDIA RTX 6000 Ada Generation、49,140 MiB、SM 8.9、ドライバー 570.86.15、Python 3.13.11、PyTorch 2.9.1+cu128、CUDA 12.8、拡張の CUDART 12090、Triton 3.5.1 を使用した。表の時間はすべて**射影 1 個**の optimizer 更新 1 回あたりのミリ秒である。各行は D=min(出力,入力)、A=112D、入力 1,536 行で、乱数で作った MSE の教師値を共有する。CST 各方式では初期化と入力が共通で、Dense には専用の初期化を使う。ベンチマークでは fused Dense Adam と CSTAdam を使い、学習率 0.001、重み減衰 0、CST の移動正則化 1、一次モーメントだけ輸送とした。合成データでの時間測定用の設定であり、言語モデルの学習品質を予測するものではない。

各方式で最初に Eager の更新を大きな形状で 3 回、その他で 5 回行う。その後に 6 回ウォームアップし、36 更新を 1 組として測る。Graph 行はキャプチャ済みの更新を再生する。アロケーターのピークには準備、ウォームアップ、更新、有限値検査、該当する場合はキャプチャも含めた。主計測にはカーネル別の計装を入れていない。GPU プロセス全体のピークは未測定である。

### Eager

| 出力 × 入力 | Dense | 従来版 | 再構成 | 保持 | 従来版÷保持 | 保持÷Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 512 | 0.613 | 22.871 | 0.909 | 0.724 | 31.6× | 1.18× |
| 512 × 2048 | 0.579 | 23.412 | 0.856 | 0.681 | 34.4× | 1.18× |
| 4096 × 1024 | 1.852 | 161.442 | 3.704 | 2.933 | 55.0× | 1.58× |
| 1024 × 4096 | 1.379 | 172.883 | 3.167 | 2.520 | 68.6× | 1.83× |

### CUDA Graph

| 出力 × 入力 | Dense | 従来版 | 再構成 | 保持 | 従来版÷保持 | 保持÷Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 × 512 | 0.604 | 22.554 | 0.822 | 0.672 | 33.6× | 1.11× |
| 512 × 2048 | 0.578 | 23.315 | 0.854 | 0.676 | 34.5× | 1.17× |
| 4096 × 1024 | 1.799 | 164.971 | 3.650 | 2.991 | 55.1× | 1.66× |
| 1024 × 4096 | 1.357 | 175.466 | 2.988 | 2.229 | 78.7× | 1.64× |

### Eager 時の割り当て量 / 予約量のピーク（MiB）

| 出力 × 入力 | Dense | 従来版 | 再構成 | 保持 |
| --- | ---: | ---: | ---: | ---: |
| 2048 × 512 | 108.4 / 128.0 | 119.1 / 144.0 | 125.3 / 168.0 | 130.1 / 164.0 |
| 512 × 2048 | 86.4 / 108.0 | 95.2 / 108.0 | 109.1 / 136.0 | 112.2 / 136.0 |
| 4096 × 1024 | 206.5 / 230.0 | 243.2 / 278.0 | 279.0 / 362.0 | 295.0 / 378.0 |
| 1024 × 4096 | 184.5 / 210.0 | 173.2 / 222.0 | 243.0 / 298.0 | 259.0 / 298.0 |

### 追加した幅の Eager 計測

| 出力 × 入力 | A | Dense | 保持 | 保持÷Dense | 保持時のピーク (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 × 128 | 14336 | 0.345 | 0.404 | 1.17× | 49.8 / 68.0 |
| 128 × 512 | 14336 | 0.341 | 0.420 | 1.23× | 45.1 / 70.0 |
| 1024 × 256 | 28672 | 0.410 | 0.420 | 1.02× | 71.1 / 88.0 |
| 256 × 1024 | 28672 | 0.389 | 0.453 | 1.17× | 62.1 / 88.0 |
| 6144 × 1536 | 172032 | 4.177 | 7.883 | 1.89× | 534.3 / 594.0 |
| 1536 × 6144 | 172032 | 4.133 | 7.461 | 1.81× | 480.3 / 594.0 |
| 8192 × 2048 | 229376 | 6.810 | 14.601 | 2.14× | 1101.5 / 1466.0 |
| 2048 × 8192 | 229376 | 7.118 | 13.889 | 1.95× | 773.5 / 954.0 |

## 検証と選択

CPU 標準テストは 2,312 件合格、1,740 件スキップ、1,435 件選択外だった。Ada 上では対象の Split Fourier テスト全 199 件に合格し、低速テスト 191 件は選択外とした。任意の勾配の有無、振幅ゼロ、周期境界、集中した衝突、Graph 再生中のタイル占有率の変化、非対応設定の拒否を検査した。最初の CPU 実行は共有コンパイラキャッシュのロックで待機したため、専用キャッシュで完走させた。

`kg11` の時間測定 96 行は全件正常で有限値を保った。Graph 32 行はキャプチャ対応の Eager と 4 更新分を照合し、全件合格した。独立した FP64 照合では全 Atom を用い、入力は 64 行、どちらかの軸が 4096 以上なら 16 行とした。奇数周波数の余弦和を解析的に計算し、小さな形状では直接計算とも照合した。新方式 48 行の相対 L2 誤差の最大値は切り上げで出力 6.17e−7、入力勾配 5.91e−7、Atom 勾配全体 4.91e−7 だった。5 種の勾配は各列でも 2e−4 以下を確認した。誤差はこの入力での実測値である。

次の表は重み保持ありの Eager 計測を時系列順に示す。各セルは同一 GPU での独立した計測 1 組に対応する。大規模 Atom の計測では通常の FFT が単純な周波数の枝刈りより速かった。ペア合成を半ビン変換に融合すると D=1024 の割り当て量のピークが `kg09` より 48 MiB 減るが、速度は形状に依存した。実装の簡潔さも踏まえ、ライブラリの FFT と超過分の別処理を採用した。再測定でも値に幅があるため、小差を一般的な優位とは扱わない。

| 実験 | 変更内容 | 2048 × 512 | 512 × 2048 | 4096 × 1024 | 1024 × 4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| kg03 | 10点／軸 | 1.078 | 1.066 | 3.725 | 3.346 |
| kg04 | 8点／軸 | 0.893 | 0.873 | 3.255 | 2.841 |
| kg05 | 周波数の枝刈り | 0.945 | 0.946 | 3.399 | 3.008 |
| kg06c | 枝刈りとタイル | 0.743 | 0.709 | 3.008 | 2.315 |
| kg08 | タイルと標準FFT | 0.710 | 0.684 | 2.825 | 2.419 |
| kg09 | 超過分を別処理 | 0.688 | 0.678 | 2.769 | 2.151 |
| kg10 | 半ビン変換を融合 | 0.674 | 0.668 | 2.794 | 2.496 |
| kg11 | 採用版の再計測 | 0.724 | 0.681 | 2.933 | 2.520 |

`km01` では D=256、512、1024 の各幅で 4096 個、28D、56D、90D、112D の 5 水準を 3 方式で比較した。D=512 と 1024 ではすべての水準で超過分を別処理する方式の両射影の合計時間が最短だった。D=256 では順位が入れ替わった。3 方式は順に実行しており、動作クロックやホスト負荷が小差に影響し得る。`kf01` では D=512、112D の旧 10 点窓による格子展開が約 437〜468 μs だった。プロファイルは時間測定と分けた。

## 再現方法と記録

`6ee2858e460a61999913146c0bae96c5e0edb0a2` をチェックアウトし、CUDA 開発用の依存関係を入れる。CPU と CUDA のコマンドはそれぞれのホストで実行する。追加した FFN は既存の Split Fourier ベンチマークのフィルターで明示指定する。従来の既定の形状一覧は変えていない。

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

実行アーカイブ、JSON、ログ、ローカルの照合記録はカーネル作業ツリーの Git 管理外の `output/weight-grid/<job>/` に保存した。索引は `output/weight-grid/receipt.json`、SHA256 は `158d4f5f180db138bbc21e4b5d85c9361cc174da185508914856bd6574d5c62e` である。以下は実験、ソースコミット、実行アーカイブ SHA256、結果アーカイブ SHA256 の順。`kg01` と `kg06b` は JIT コンパイル中に中断した。`kg06` は 256 サイトに 513 個の Atom を初期化するテスト設定に誤りがあった。`kg06c` は同じカーネルを `b185cb55` の修正版テストで再実行した。`kg07` は起動前に差し替えた。失敗した実験の測定値は表に含めていない。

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
