# 層とカーネルの API

[English](api.md) · **日本語** · [README](../README.ja.md)

[README](../README.ja.md) の公開 API の詳細です。CST 層は Atom ごとのカーネルを足し合わせて重みを表します。

```math
W = \sum_a K(p_a), \qquad Y = XW^\mathsf{T}.
```

学習中、Atom 数とパラメータの形状は固定です。カーネルが数式を、チャートが観測点と幾何を、
バックエンドが計算方法と微分方法を定めます。

- [Split Fourier と学習の例](training-examples.ja.md) · [オプティマイザー](cst-optimizer.ja.md)
- [半径の学習と Polar](radius-examples.ja.md) · [畳み込み](#cstconv2d-の重み合成)

開発用のテスト・ビルドツールはリポジトリのルートで
`python -m pip install -e '.[dev]'` を実行して導入します。

## Kernel を組み立てる

積カーネルと動径カーネルでは、プロファイル、因子、座標系を選ぶ。

| 要素 | コンストラクタ | 意味 |
| --- | --- | --- |
| Profile | `GaussianSpec`, `TriweightSpec`, `ChebyshevSpec` | 関数の形 |
| Factor | `kernels.point`, `kernels.l2`, `kernels.cell_mass` | 点評価・離散 L2 正規化・セル積分 |
| Coordinates | `kernels.rational_radius`, `kernels.polar`, `kernels.direct`, `kernels.physical` | atom の座標・初期化・更新則 |

これらを Tensor を持たない `KernelSpec` へ組み立てる。

```python
from torchcst import BandwidthBounds, TriweightSpec, kernels

coordinates = kernels.polar(
    amplitude_max=1.0, w_c=0.1,
    bounds=BandwidthBounds(minimum=0.1, birth=2.0, maximum=2.0, upper_floor=0.1),
)
product = kernels.product(kernels.l2(TriweightSpec()), coordinates=coordinates)
radial = kernels.radial(kernels.l2(TriweightSpec()), coordinates=coordinates)
```

`product(output_factor, input_factor, ...)` は Chart ごとに factor を評価・正規化してから
積を取る。factor 引数が一つなら両 Chart で再利用する。多次元 Chart でも、それぞれの
Chart の全距離と全サイトを使う。

`radial(factor, ...)` はスケールされた Chart 距離の二乗を足してから一つの profile を
適用する。L2 正規化の範囲は演算子全体。atom $a$ に対し次を定める。

```math
\begin{aligned}
W_{oi}^{\mathrm{product}}
  &= \sum_a A_a F_{\mathrm{out},a}(o)F_{\mathrm{in},a}(i), \\
q_{oi,a}
  &= \frac{d_{\mathrm{out}}(o,c_{a,\mathrm{out}})^2}{\sigma_{a,\mathrm{out}}^2}
   + \frac{d_{\mathrm{in}}(i,c_{a,\mathrm{in}})^2}{\sigma_{a,\mathrm{in}}^2}, \\
W_{oi}^{\mathrm{radial}}
  &= \sum_a A_a\,\mathcal{N}_{oi}[\phi(q_{oi,a})].
\end{aligned}
```

$\mathcal{N}$ は `point` では恒等写像、`l2` では離散 L2 正規化。
コンパクトな profile は正のノルム下限（既定 `floor=1e-6`）を使う。
Gaussian L2 は下限を設けず、安定な対数正規化を使う。

- 点評価 profile の単位は sigma（`BandwidthBounds`）、セル積分は物理半径
  （`RadiusBounds`）。これらの単位を混ぜない。
- 共通の `bounds=`、または明示的な `input_bounds=` / `output_bounds=` を指定する。
  動的座標が幅を所有するため、factor の `sigma=` との併用はエラー。
- 固定幅 factor では動的座標則を使わず `sigma=` を指定する。符号付き振幅を加えるには
  composition を `kernels.amplitude(...)` で包む。
- `cell_mass(ChebyshevSpec(modes=M), ...)` は M=1..512 に対応し、固定1次元 FlatTorus
  regular grid 二つの上で Polar 半径または physical 座標の product 結合を必要とする。
  完全な例、階層の数式、CUDA Plan は[半径セル質量ガイド](radius-cell-mass.ja.md)を参照する。

座標則・正規化・結合の詳細は [Kernel reference](../src/torchcst/kernels/README.md)を参照する。

## Chart と重みの軸

`charts=(output_chart, input_chart)` による重みの shape は
`[output_chart.ncs, input_chart.ncs]`。atom の中心列も同じ順序に従う。
例えば `chart_presets.regular_grid((16, 16), spacing=0.1)` は256サイトを持つ一つの2次元 Chart。
128サイトの出力 Chart と組み合わせると `[128, 256]` を得る。
`geometry="flat_torus"` は各周期を格子数×spacing から導出する。

Regular grid は index からサイトを生成する。格子の origin / spacing と geometry の
半径・周期は Tensor buffer を持たない固定の Python metadata で、cast 後も宣言の精度を保つ。
他の配置には explicit points と Product chart を使える。
[Charts](../src/torchcst/charts/README.md) と [regular-grid ガイド](regular-grid.ja.md)を参照する。

別形式の `chart=` は論理 shape `[out, in]` の一つの operator Chart を表す。
例えば `kernels.NORMALIZED_RADIAL_TRIWEIGHT` は単一の Euclidean operator Chart、
全体の L2 正規化、振幅 / log-width / 中心の座標を使う。二つの軸 Chart とは別の契約。

`atoms=` は正整数による表の初期化、detach してコピーする Tensor、再利用する
`nn.Parameter`、共有する `Atoms` owner を受け付ける。明示的な空の表はゼロ演算子を表す。
共有 Parameter は指定する device / dtype と既に一致している必要がある。
[atom の所有と配置](atom-state.ja.md)を参照する。

## 実行と制約

Kernelの宣言が演算子を定める。`CSTLinear` と `CSTConv2d` はどちらも
`layer(x)` でDispatcherを経由し、既定のSelectorを使う。比較実験で実装を固定するときは
`selector=FixedSelector(plan, registry=make_algorithm_registry())` を指定する。
SelectorはPlanを提案し、Dispatcherは対応条件を検証して実行する。
LinearのTorch候補にはfactoredとmaterializedがあり、2つのChartを使うradial kernelは
materialized参照で評価する。

CUDA Algorithmごとにshape・dtype・精度・微分・Graphキャプチャの制約がある。
Linear Planとoptimizerの更新Planは独立して選ぶ。
[対応する Split Fourier の更新](training-examples.ja.md#split-fourier-を-cuda-で使う)は CUDA Graph に記録できる。
管理対象の Atom では更新自体の微分に対応しない。
学習可能な非 Euclidean 観測 Chart は別の更新則が必要なため、現在は拒否する。
対応範囲は[実行と selector ガイド](algorithm-dispatch-boundaries.ja.md)と
[optimizer ガイド](cst-optimizer.ja.md)を参照する。

本パッケージは研究用 API。過去の測定は記録された source・workload・hardware の結果であり、
異なる revision や実装の性能を示すものではない。

### CSTConv2d の重み合成

パッチ構成の入力Chartは、局所パッチをチャネル、高さ、幅の順に平坦化した
`(in_channels // groups) * kernel_height * kernel_width` サイトを表す。
既定のSelectorはfactoredとmaterializedから選ぶ。分離可能なKernelで重み合成を
評価する場合は、`torchcst._backends.torch.algorithms.conv2d` の
`TORCH_COMPOSED_CONV2D` を `FixedSelector` で指定する。このPlanは2つの因子を
Atom軸で縮約して重みを作り、PyTorchのConv2dを1回実行する。groups、stride、padding、
dilationに対応する。autocast下ではAtomのdtypeで重みを合成し、Conv2dに外側の
autocast設定を適用する。

半径セル質量 Kernel では、FP32 または FP64 の Atom Parameter を使って Conv2d 層を
CPU で初期化してから、eager 実行用に CUDA に移す。平坦化した各 Chart は宣言した
セル質量の階層条件を満たす必要がある。例えば入力96チャネルの3×3なら864サイトとなり、
base tile 27 と merge factor 2 を指定できる。入力と出力で別の階層を使うには各軸の
profile binding を指定する。CUDA の composed 経路では Torch のセル質量因子を使う。

### チャネルタップ構成の Fourier CSTConv2d

3×3でFourierを使うときは `atom_layout="channel_taps"` を指定する。2つのChartは
出力チャネルと局所入力チャネルを指す。Atom IDを等分して空間タップへ行優先で割り当てる。
`atoms` は全タップの合計で、レイアウトはチェックポイントに記録する。1×1では既定の
パッチ構成でもFourierを選べる。

次はWideResNetのstride 2の32→64層で、入力の下端と右端をパディングする例。

```python
import torch
import torch.nn.functional as F
from torchcst import (
    CSTConv2d, ChebyshevSpec, FixedSelector, chart_presets, kernels,
    make_algorithm_registry,
)
from torchcst._backends.cuda.algorithms.conv2d.channel_algorithm import CHANNEL_FOURIER

torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False

grid = chart_presets.regular_grid
layer = CSTConv2d(
    charts=(grid(64, geometry="flat_torus"), grid(32, geometry="flat_torus")),
    in_channels=32,
    out_channels=64,
    kernel_size=3,
    stride=2,
    atoms=9 * 48,
    atom_layout="channel_taps",
    selector=FixedSelector(CHANNEL_FOURIER, registry=make_algorithm_registry()),
    kernel=kernels.product(
        kernels.cell_mass(ChebyshevSpec(modes=8)),
        coordinates=kernels.rational_radius(radius_max=16),
    ),
    dtype=torch.float32,
).cuda()

x = torch.randn(2, 32, 32, 32, device="cuda")
y = layer(F.pad(x, (0, 1, 0, 1)))
```

`CHANNEL_FOURIER` Planは静的バンクを使い、eagerのウォームアップ後に層の
順伝播と逆伝播をキャプチャできる。`CHANNEL_FOURIER_ACTIVE` はeagerで占有バンクを
処理する。`selector=None` のとき、既定のSelectorはチャネルタップ構成にTorchの
重み合成Planを選ぶ。明示したPlanで対応できない条件は実行前に報告する。

Fourierの対応条件は1×1または3×3、groups 1、タップあたり1〜4096 Atom、各軸16/32/64/128
チャネル。Chartは固定の原点0・spacing 1のトーラスで、Chebyshev M8、基底タイル1、
merge factor 2を使う。有理半径座標の条件は `radius_min >= 0.5`、両Chartの半周期以内に
入る2のべき乗の `radius_max`、`amplitude_max <= 32`。CUDA compute capability 8.0以上、
FP32、autocast・TF32・決定論的アルゴリズムが無効な実行環境を使う。
層はCPUで初期化してからCUDAへ移す。
[WideResNetの層単体計測](research-history/cuda-conv/radius-channel-fourier-wideresnet-20261124.ja.md)
にカーネルのベンチマーク条件を記録した。

## 純粋ドロップイン `BDGLRLinear` と Coupled Full-JTJ オプティマイザー

`BDGLRLinear` は `torch.nn.Linear(in_features, out_features)` の純粋ドロップイン置換モジュールであり、
広幅配置 $m = \min(n_o, n_i)$、$n = \max(n_o, n_i)$ のもとで重みを

$$W_{\text{perm}}(D, U, B) = \mathrm{blkdiag}(D_1, \dots, D_G) + U B^\top, \qquad U \in \mathrm{St}(m, k),$$

および固定置換 $P^\top W_{\text{perm}} Q$（スクラッチ学習ではランダム置換、既存モデル変換ではチャネル／ヘッド構造を保つ恒等置換）で表す。ブロック幅 $p = m / G$ とランク $k$ を固定すると、層パラメータ数は幅 $D$ に対して厳密に線形スケール（$P \propto D^1$, $\alpha = 1.0 < 2$）する。

- `BDGLRLinear(in_features, out_features, *, param_budget=None, compression_x=None, num_groups=4, bias=False, perm_mode="random", head_energy_frac=-1.0, residual_scale=1.0, factorized=True)`:
  解析的 Grassmann 水平勾配とデンス書き出し用 `synthesize_weight()` を備える純粋ドロップイン線形層。既定（`factorized=True`）では密行列 $(m, n)$ を実体化せずバッチ化ブロック GEMM とランク $k$ 射影で直接順伝播・逆伝播を実行し、`factorized=False` で実体化リファレンス経路を選択できる。
- `bdglr_param_split(out_features, in_features, param_budget, *, num_groups=4)`:
  `G * p * q + k * (m + n) <= param_budget` を厳密に満たす `(G, p, q, k)` を計算する。
- `CoupledBDGLRJTJAdamW(params, *, model, lr=1e-3, betas=(0.9, 0.95), amplitude_weight_decay=0.0, jtj_eps=1e-4, jtj_steps=3, transport_first=True, batched=True)`:
  密行列実体化ゼロの因子化 Gram 積・ブロック前処理付き Coupled Full-$(J^\top J + \varepsilon I)^{-1/2}$ Grassmann-AdamW（$K$ ステップ Lanczos、極なし Polar Retraction、水平一次モーメント輸送、および同形状層の一括バッチ実行 `batched=True`）。
- `bdglr_transfer_hyperparams(hidden_lr, hidden_wd, compression_ratio, *, kappa_exp=0.5)`:
  圧縮比 $\kappa$ に応じた自由パラメータゼロの $(\eta, \lambda_{\text{amp}})$ 転移則。
- `fit_bdglr_weighted_als(...)`・`convert_linear_to_bdglr(linear, input_cov=None, *, compression_x=3.0, num_groups=4, perm_mode="identity", als_iters=12)`:
  学習済み `nn.Linear` を活性化共分散重み付き誤差 $\|(W - \hat W) H^{1/2}\|_F^2$ 最小の `BDGLRLinear` へ閉形式 ALS 射影する変換 API。
