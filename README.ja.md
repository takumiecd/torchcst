# torchcst

[English](README.md) | [日本語](README.ja.md)

PyTorch 向けの連続演算子。CST 層は全ての重みを保存する代わりに、
atom kernel の和として重み演算子を表す。

```math
W = \sum_a K(p_a), \qquad Y = XW^\mathsf{T}.
```

学習中の atom 数と Parameter の shape は固定する。Kernel の宣言は数式を、
Chart は観測サイトと geometry を、backend の Algorithm は評価と微分の実装を定める。

## インストール

リポジトリのルートで実行する。

```bash
python -m pip install -e .
```

Python 3.10 以上と PyTorch 2.0 以上が必要。以下の `CSTAdamW` の例は PyTorch 2.6 以上を
必要とする。追加依存は開発用の `'.[dev]'` と CUDA / Triton 実装用の `'.[cuda]'`。
CUDA 実装には device と精度の個別制約もある。

## Split フーリエ射影と任意の Q/K 補正

`kernels.split_fourier()` は Atom ごとに5変数を学習する、明示指定の参照実装。
各チャートは原点0、間隔1の1次元ユークリッド格子で、長さは8以上の4の倍数。
Atom テーブルは float32 または float64 を使う。長方形の射影にも通常の PyTorch Adam を使える。

~~~python
import torch
from torchcst import CSTLinear, SplitFourierAdam, chart_presets, kernels

grid = chart_presets.regular_grid(128)
q, k = [
    CSTLinear(grid, grid, atoms=896, kernel=kernels.split_fourier())
    for _ in range(2)
]
optimizer = SplitFourierAdam([(q, k)], lr=0.01, direction="power")
x = torch.randn(2, 16, 128)
optimizer.zero_grad(set_to_none=True)
scores = q(x) @ k(x).transpose(-1, -2) / 128**0.5
scores.square().mean().backward()
optimizer.step()
~~~

既定の `direction="power"` では Q と K で混合比を共有する。Adam のモーメントを保持し、
両テーブルの更新前の振幅に応じて、現在の勾配を Adam の RMS 分母で割った降下方向に近づける。
重み変位を対角近似した計量で、Q/K を合わせた更新の長さを維持する。
[Power が履歴を使う仕組み](docs/split-fourier.ja.md)を参照。

通常の Adam を使う場合は `torch.optim.Adam([q.atoms.p, k.atoms.p], lr=0.01)` を指定する。
`SplitFourierAdam` は同じ幅、Atom 数、デバイス、型の正方射影を、重複のない組で受け取る。
先にモデルを目的のデバイスに移す。各組が1つのパラメータグループになり、他の変数には別の
オプティマイザーを使う。両方に勾配があるときに共同で補正し、片方だけならその側に通常の
Adam 更新を適用する。モデルとオプティマイザーの状態は組の順序を保って保存・復元する。
補正では重み減衰、AMSGrad、更新自体の微分、最大化には対応しない。
[power の数式と測定結果](docs/research-history/split-fourier-qk-20261223.ja.md)を参照。

`direction="current"` では、Adam の二次モーメントで調整した現在の勾配が向きを決める。
Q/K を合わせた更新の長さは Adam と同じ計量で Adam の提案に合わせる。
現在の勾配または一次モーメントが組全体でゼロなら、履歴のみ更新する。
復元時には保存時と同じ方式を指定する。
方向指定のない旧チェックポイントは power として扱う。
[導出と長期比較](docs/research-history/split-fourier-current-20261223.ja.md)を参照。

### モデル全体で使える Split Fourier 用オプティマイザー

正方形・長方形の Split Fourier 層を含むモデルに、以下から 1 つ選んで使う。
通常のパラメータには対応する PyTorch の更新を適用し、他の CST カーネルには
既存の座標更新を適用する。Q/K のペア指定は不要。

~~~python
from torchcst import CSTAdam, CSTAdamW, CSTRMSprop

def make_optimizer(model, kind):
    opts = dict(model=model, lr=1e-3, movement_penalty=1.0, transport_second=False)
    if kind == "adam":
        return CSTAdam(model.parameters(), transport_first=True, **opts)
    if kind == "adamw":
        return CSTAdamW(model.parameters(), amplitude_weight_decay=0.01, **opts)
    if kind == "hybrid":
        return CSTAdamW(model.parameters(), amplitude_weight_decay=0.01,
                        direction="gradient", **opts)
    if kind == "rmsprop":
        return CSTRMSprop(model.parameters(), alpha=0.99, **opts)
    raise ValueError(kind)
~~~

Adam と AdamW の既定値は `direction="momentum"`、`transport_first=True`、
`transport_second=False`。ハイブリッドでは現在の勾配で向きを決め、
テーブルごとに正則化付き Adam の歩幅に合わせる。RMSprop は現在の勾配を直接使う。
どの方式でも二次モーメントの蓄積は続く。
[更新式、既定値、チェックポイントの条件](docs/cst-optimizer.ja.md#split-fourier)を参照。

## 標準 optimizer で学習する

以下は16入力を8出力へ写し、CPU で1回の学習 step を実行する完全な例。

新規モデルで半径をタスク損失から学習する場合は、`kernels.rational_radius` を使います。
Polar 座標は既存のモデル・チェックポイントと、Polar 専用 CUDA Plan の互換用です。

```python
import torch
from torchcst import CSTAdamW, CSTLinear, ChebyshevSpec, chart_presets, kernels

model = CSTLinear(
    charts=(
        chart_presets.regular_grid(8, geometry="flat_torus"),
        chart_presets.regular_grid(16, geometry="flat_torus"),
    ),  # output, input
    atoms=12,
    kernel=kernels.product(
        kernels.cell_mass(ChebyshevSpec(modes=8)),
        coordinates=kernels.rational_radius(radius_max=4.0, radius_fraction=0.0),
    ),
)
optimizer = CSTAdamW(model.parameters(), model=model, lr=1e-3)

x, target = torch.randn(4, 16), torch.randn(4, 8)
optimizer.zero_grad(set_to_none=True)
y = model(x)
loss = (y - target).square().mean()
loss.backward()
optimizer.step()
assert y.shape == (4, 8)
```

`CSTAdamW` は scheduler、hook、AMP の step skip を含む通常の PyTorch optimizer の
ライフサイクルを所有し、AdamW の proposal の後で Kernel の座標更新則を適用する。
管理対象 atom group の raw `weight_decay` は既定で0。論理的な振幅の減衰には
`amplitude_weight_decay` を使う。通常の Parameter group は AdamW の既定の減衰を保つ。
`check_finite=True` は厳密な有限値検査を追加する。native の既定値は `False`。

別の optimizer を使う場合は `CSTOptimizer(base_optimizer, model=model)` を作り、
wrapper を1回 step する。SGD、Adam、AdamW、RMSprop、Adamax、Adagrad、Adadelta、Rprop の
組み込み adapter がある。group、更新則、独自 state、checkpoint 移行は
[optimizer ガイド](docs/cst-optimizer.ja.md)を参照する。

Atomの宣言済みフィールドに絶対値の初期学習率を指定するには`field_lrs`を使う。

```python
optimizer = CSTAdamW(
    model.parameters(), model=model, lr=4.8e-3,
    field_lrs={"amplitude": 2.4e-3, "radius_fraction": 9.6e-3},
)
```

Polarの`amplitude`は`(s,t)`をまとめた提案更新量を調整する。
未指定フィールドと通常Parameterはgroupの`lr`を使い、この`lr`は座標更新則の外部時間も決める。
標準schedulerの共通係数はフィールドの学習率にも反映される。
`optimizer.get_field_lrs()`で現在の有効な上書き値を確認できる。
通常ParameterとAtomで基本学習率を分ける場合は別のparam groupを使う。
[フィールド別学習率とcheckpointの契約](docs/cst-optimizer.ja.md#field-learning-rates)を参照する。

## He・Xavier 初期化

2-chartのPolarまたは有理式の半径セル質量カーネルを持つCPUの`CSTLinear`を、CUDAへ移動したり
optimizerを作成したりする前に、明示的に初期化できます。

```python
from torchcst import init as cst_init

report = cst_init.kaiming_normal_(layer, nonlinearity="relu", q=0.0)
# または cst_init.xavier_normal_(layer, gain=1.0, q=0.25)
```

`q`は振幅依存の半径上下限の間で初期の対数的な位置を選びます。
Denseと二乗平均目標を揃え、Tensor/Moduleではなくクリップ数などの診断reportを返します。
constructorの既定は保持します。対応範囲・数式・新preset用の`variance_scaling_`は
[初期化とDense–CSTの橋渡し](docs/initialization.ja.md)を参照してください。

実験的な`radius_envelope="closed_polynomial"`と
`closed_lower_power` / `closed_upper_power`の設定は
[両端で合流する半径境界](docs/closed-radius-envelope.ja.md)を参照してください。
この研究用opt-inは、それぞれの初期化とnative実行条件の検証が必要です。
別の `radius_envelope="rational_zero_opening"` は正の `zero_opening_scale=tau`
でゼロから徐々に境界を開き、従来の有理式上限を保持します。数式と保存契約は同じガイドを参照してください。

## 有理式の下限と学習可能な半径割合

半径セル質量のLinearで、座標の宣言に `kernels.rational_radius` を指定します。
既定の半径下限は `L(a) = 0.5 + 3.5 / (1 + 3 * (a / 0.3)**2)` です。
固定上限は `U = radius_max`、物理半径は `r = L(a)**(1-q) * U**q` です。

```python
from torchcst import CSTAdamW, CSTLinear, ChebyshevSpec, chart_presets, kernels

grid = chart_presets.regular_grid(1024, geometry="flat_torus")
layer = CSTLinear(
    charts=(grid, grid), atoms=65536,
    kernel=kernels.product(
        kernels.cell_mass(ChebyshevSpec(modes=8)),
        coordinates=kernels.rational_radius(radius_max=512.0, radius_fraction=0.0),
    ),
)
optimizer = CSTAdamW(layer.parameters(), model=layer, lr=1e-3)
```

`radius_fraction` は学習可能なAtomの座標 `q` の初期値です。
タスク損失の勾配は振幅と `q` の両方に流れます。`CSTAdamW` は更新後の
`q` を `[0, 1]` に収めます。`field_lrs={"radius_fraction": ...}` で個別に学習率を指定できます。
対応する形状でCUDAネイティブ実行を使うには `GLOBAL_ACTIVE_GRAD4_NATIVE` を明示します。
[半径セル質量ガイド](docs/radius-cell-mass.ja.md#学習可能な半径割合をcudaで使う)を参照してください。

### 有理式半径の大幅 CUDA Plan

正方射影では `FixedSelector` でPlanを明示選択できます。Atom数は幅Nの倍数で表します。

| Plan | 幅とAtom数 | 計算経路 |
| --- | --- | --- |
| `RATIONAL_WIDE_FOURIER_WEIGHT` | 幅2048・4096は32Nまたは48N、幅8192は16Nまたは32N、幅16384は32N | 一時的なフーリエ重み行列を作り、行列積を実行 |
| `RATIONAL_WIDE_FOURIER_DIRECT` | 幅2048・4096、32Nまたは48N | 階層フーリエ係数から直接出力を計算 |
| `RATIONAL_WIDE_AXIS_GRADIENT` | 幅4096・16384は32N、幅8192は16Nまたは32N | 直接計算し、Atom勾配を入出力それぞれのタイル順で算出 |
| `RATIONAL_WIDE_SCALE_WEIGHT` | `RATIONAL_WIDE_AXIS_GRADIENT` と同じ条件 | 一時的なフーリエ重み行列を作り、行列積を実行 |

各Planは FP32、TF32 無効、入力1〜256行、eager 実行、autocast 無効に対応します。
入出力は同じ origin=0、spacing=1 の1次元 FlatTorus 格子で、M8、base tile 1、
merge factor 2、半径範囲 [0.5, 512]、amplitude_max ≤ 32 を使います。

```python
import torch
from torchcst import (
    CSTLinear, ChebyshevSpec, FixedSelector, chart_presets, kernels,
    make_algorithm_registry,
)
from torchcst._backends.cuda.algorithms.linear.radius_cell_mass.rational_wide import (
    RATIONAL_WIDE_AXIS_GRADIENT, RATIONAL_WIDE_FOURIER_WEIGHT,
)

torch.backends.cuda.matmul.allow_tf32 = False
n = 4096
grid = chart_presets.regular_grid(n, geometry="flat_torus")
plan = RATIONAL_WIDE_FOURIER_WEIGHT
registry = make_algorithm_registry()
layer = CSTLinear(
    charts=(grid, grid), atoms=32 * n, dtype=torch.float32,
    kernel=kernels.product(
        kernels.cell_mass(ChebyshevSpec(modes=8)),
        coordinates=kernels.rational_radius(radius_max=512.0),
    ),
    selector=FixedSelector(plan, registry=registry),
).cuda()
x = torch.randn(128, n, device="cuda")
y = layer(x)
layer.selector = FixedSelector(RATIONAL_WIDE_AXIS_GRADIENT, registry=registry)
y_direct = layer(x)
```

対応する幅とAtom数で最適化済みの直接経路を使うには、
`RATIONAL_WIDE_AXIS_GRADIENT` を指定します。呼び出しは同じ `layer(x)` です。

[従来のフーリエPlanの測定結果](docs/research-history/cuda-linear/rational-wide-fourier-4090-20261120.ja.md) ·
[Atom勾配のタイル順最適化の測定結果](docs/research-history/cuda-linear/rational-q-axis-gradient-4090-20261120.ja.md)

### RTX 4090での自動選択

Selectorを省略すると、Neonの測定データベースから生成した選択表を参照します。
計測済みの入力128行の学習では、幅2048・32N Atomでフーリエ重み展開を選びます。
幅4096・16384の32N Atomと、幅8192の16N・32N Atomでは最適化済みの直接Planを選びます。
演算の宣言、FP32の精度設定、入力とAtomの両方の勾配要件、GPU、
TorchとTritonのバージョンを照合します。その他の条件は通常の選択順序に戻ります。

データベースは選択表のオフライン生成に使います。順伝播と逆伝播ではローカルの選択表を使い、
データベース接続は不要です。

## 互換用の Polar CUDA 構成

互換性が必要な **FP32・小バッチの Polar 半径セル質量**では、Linear の明示的 Plan
`GLOBAL_OWNER_WINDOW_FP32_GEOMETRY_SORT32_FLAT_C` と、独立した座標更新 Plan
`RADIUS_FLAT_TORUS_FUSED` を指定した `CSTAdamW` を出発点とする。
これらの opt-in Plan は `main` にあり、自動選択の既定は変更していない。
推奨の対象と制約は以下の通り。

| 設定 | この構成の対応範囲 |
| --- | --- |
| 入力・出力サイト | 同一の固定1次元 FlatTorus regular grid 二つ。N∈{1024, 2048, 4096, 8192, 16384}、spacing=1 |
| バッチ | 入力の総行数が4以下。例では真の B4 |
| atom | 2²⁴（16,777,216）個以下。各 atom は Polar 半径座標4列。native の work-index・メモリ制約も適用 |
| Kernel | Product cell mass、`ChebyshevSpec(modes=8)`、base tile 1、merge factor 2 |
| 精度 | 入出力・Parameter・owner-window 演算・融合 optimizer は FP32。共有 geometry と Polar pullback は FP64 を維持 |
| 実行 | eager、autocast 無効、1階微分のみ。決定的 reduction と CUDA Graph capture は未対応 |

この Plan は FP32 Tensor、amplitude_max≤1、[0.5, 50] 内の宣言された半径境界を必要とする。
FP16/BF16、FP64、一般的な mixed precision の推奨構成ではない。
geometry・有限値・shape の guard は保持する。半径は物理単位であり、sigma の単位とは異なる。
大きい幅の証拠は短期の正しさ・scaling 検証で、一般的な長期学習の品質を保証しない。
以下の例は N1024、測定済みの atom 密度5%の構成を使う。

CUDA 対応 PyTorch 環境に CUDA extras を導入し、autocast / Graph の外で以下の
完全な eager 学習 step を実行する。

```bash
python -m pip install -e '.[cuda]'
```

```python
import torch
from torchcst import (
    CSTAdamW, CSTLinear, ChebyshevSpec, FixedSelector, RadiusBounds,
    chart_presets, kernels, make_algorithm_registry,
)
from torchcst._backends.cuda.algorithms.linear.radius_cell_mass.plans import (
    GLOBAL_OWNER_WINDOW_FP32_GEOMETRY_SORT32_FLAT_C,
)
from torchcst._backends.cuda.algorithms.polar_update.plans import (
    RADIUS_FLAT_TORUS_FUSED,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
torch.use_deterministic_algorithms(False)

n = 1024
registry = make_algorithm_registry()
grid = chart_presets.regular_grid(n, spacing=1.0, geometry="flat_torus")
layer = CSTLinear(
    charts=(grid, grid),
    atoms=n * n // 20,  # Illustrative 5% atom density, not an optimal density claim.
    dtype=torch.float32,
    kernel=kernels.product(
        kernels.cell_mass(ChebyshevSpec(modes=8), base_tile_sites=1, merge_factor=2),
        coordinates=kernels.polar(
            amplitude_max=1.0, w_c=0.3,
            bounds=RadiusBounds(minimum=0.5, birth=4.0, maximum=50.0, upper_floor=1.0),
        ),
    ),
    selector=FixedSelector(GLOBAL_OWNER_WINDOW_FP32_GEOMETRY_SORT32_FLAT_C, registry=registry),
)
layer = layer.to("cuda")  # Set placement before constructing the optimizer.
optimizer = CSTAdamW(
    layer.parameters(), model=layer, lr=1e-4,
    amplitude_weight_decay=0.01, fused=True, capturable=False, check_finite=False,
    update_selector=FixedSelector(RADIUS_FLAT_TORUS_FUSED, registry=registry),
)
x = torch.randn(4, n, device="cuda", dtype=torch.float32, requires_grad=True)
target = torch.randn(4, n, device="cuda", dtype=torch.float32)
optimizer.zero_grad(set_to_none=True)
y = layer(x)
loss = (y - target).square().mean()
loss.backward()
optimizer.step()
torch.cuda.synchronize()
assert y.shape == (4, n)
```

学習率と密度は構成例であり、タスクごとに調整する。管理対象 atom の raw decay は0、
論理的な振幅の decay は0.01。`check_finite=False` は通常の AdamW と同じ非有限値の
伝播を選ぶもので、宣言・device・shape の guard を除去しない。
optimizer の厳密な有限値検査が必要なら `check_finite=True` を指定する。

FP32 owner-window と Flat-C の研究は NVIDIA L4、PyTorch 2.11.0+cu130 / CUDA 13.0 を使用した。
これは検証環境の記録であり、対応 runtime version の一覧ではない。
完全 step Graph での高速化がこの eager 例へ自動的に適用されるわけではなく、dense に対する
速度優位も意味しない。研究 runner は比較用に CPU math を1 thread に固定するが、
パッケージ全体の要件ではない。
[FP32 の数値検証](docs/research-history/cuda-linear/owner-window-fp32-body-20261103.ja.md)、
[Flat-C 研究](docs/research-history/cuda-linear/owner-window-fp32-c-batch-20261104.ja.md)、
[大きい幅の制約と短期 scaling 検証](docs/research-history/cuda-linear/radius-large-scale-20261105.ja.md)を参照する。
`GLOBAL_OWNER_WINDOW_RECOMPUTE` は元の N1024 範囲に対する FP64 内部演算の比較用 Plan として残る。
[以前の eager 測定](docs/research-history/cuda-linear/owner-window-fold-20261103.ja.md)と
[半径セル質量ガイド](docs/radius-cell-mass.ja.md)も参照できる。

## Kernel を組み立てる

Kernel の宣言には独立した三つの要素がある。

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
  完全な例、階層の数式、CUDA Plan は[半径セル質量ガイド](docs/radius-cell-mass.ja.md)を参照する。

座標則・正規化・結合の詳細は [Kernel reference](src/torchcst/kernels/README.md)を参照する。

## Chart と重みの軸

`charts=(output_chart, input_chart)` による重みの shape は
`[output_chart.ncs, input_chart.ncs]`。atom の中心列も同じ順序に従う。
例えば `chart_presets.regular_grid((16, 16), spacing=0.1)` は256サイトを持つ一つの2次元 Chart。
128サイトの出力 Chart と組み合わせると `[128, 256]` を得る。
`geometry="flat_torus"` は各周期を格子数×spacing から導出する。

Regular grid は index からサイトを生成する。格子の origin / spacing と geometry の
半径・周期は Tensor buffer を持たない固定の Python metadata で、cast 後も宣言の精度を保つ。
他の配置には explicit points と Product chart を使える。
[Charts](src/torchcst/charts/README.md) と [regular-grid ガイド](docs/regular-grid.ja.md)を参照する。

別形式の `chart=` は論理 shape `[out, in]` の一つの operator Chart を表す。
例えば `kernels.NORMALIZED_RADIAL_TRIWEIGHT` は単一の Euclidean operator Chart、
全体の L2 正規化、振幅 / log-width / 中心の座標を使う。二つの軸 Chart とは別の契約。

`atoms=` は正整数による表の初期化、detach してコピーする Tensor、再利用する
`nn.Parameter`、共有する `Atoms` owner を受け付ける。明示的な空の表はゼロ演算子を表す。
共有 Parameter は指定する device / dtype と既に一致している必要がある。
[atom の所有と配置](docs/atom-state.ja.md)を参照する。

## Checkpoint

最初の学習例に続けて保存・復元する。

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
}, "checkpoint.pt")

# Recreate the same model declaration and optimizer before resuming.
checkpoint = torch.load("checkpoint.pt", weights_only=True)
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
```

optimizer を作る前に model を目的の device へ移し、復元時は model、optimizer の順に読む。
checkpoint は Kernel / 座標の契約、Chart の順序、固定の格子・geometry metadata、atom state を
検証する。互換性のない旧形式は拒否し、読み替えない。Algorithm の workspace は再構築する。
atom Parameter を置き換えた場合は optimizer も作り直す。
state の所有は [checkpoint 契約](docs/atom-state.ja.md#checkpoint)を参照する。

## Hugging Faceで公開された重みを読み込む

torchcstのチェックアウトで `python -m pip install -e '.[hub]'` を実行し、Hub用の
追加依存関係を入れる。モデルのソースリポジトリで定義されたコンストラクタを指定する。
以下の例は、CUDA対応PyTorchを用意し、[CST Swin MLPのチェックアウト](https://github.com/takumiecd/cst-swin-mlp-cifar10)
で実行する。

```python
from infer import build_model
from torchcst.hub import from_pretrained

model = from_pretrained(
    "takumiecd/cst-swin-mlp-cifar10",
    model_factory=lambda: build_model("cst-256"),
    filename="cst-256.safetensors",
    revision="e6bcd53c4382f81cd941d90cf1b048dbb6763180",
    device="cuda",
    token=False,
)
```

コンストラクタがモデル構成、Chart、カーネルなどの非Tensor状態を用意する。
Safetensorsファイルには、そのモデルの `state_dict()` にある全Tensorを含める。
ローダーはTensorの名前・形状・dtypeを確認して読み込み、指定したデバイスへ配置して評価モードにする。
推論時は `torch.inference_mode()` を使い、入力も同じデバイスに置く。実行バックエンドは
モデルのコンストラクタで選択する。

手元のファイルには
`torchcst.hub.load_safetensors(path, model_factory=make_model, device="cuda")` を使う。
オプティマイザの状態を復元して学習を再開する場合は、前節のPyTorchチェックポイントを使う。

## 実行と制約

Kernelの宣言が演算子を定める。`CSTLinear` と `CSTConv2d` はどちらも
`layer(x)` でDispatcherを経由し、既定のSelectorを使う。比較実験で実装を固定するときは
`selector=FixedSelector(plan, registry=make_algorithm_registry())` を指定する。
SelectorはPlanを提案し、Dispatcherは対応条件を検証して実行する。
LinearのTorch候補にはfactoredとmaterializedがあり、2つのChartを使うradial kernelは
materialized参照で評価する。

CUDA Algorithmごとにshape・dtype・精度・微分・Graphキャプチャの制約がある。
Linear Planとoptimizerの更新Planは独立して選ぶ。
管理対象 CST optimizer の step は CUDA Graph capture と微分可能な step に対応しない。
学習可能な非 Euclidean 観測 Chart は別の更新則が必要なため、現在は拒否する。
対応範囲は[実行と selector ガイド](docs/algorithm-dispatch-boundaries.ja.md)と
[optimizer ガイド](docs/cst-optimizer.ja.md)を参照する。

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
[WideResNetの層単体計測](docs/research-history/cuda-conv/radius-channel-fourier-wideresnet-20261124.ja.md)
にカーネルのベンチマーク条件を記録した。

## CST の研究

研究計画、モデル単位の実験 protocol、結果一覧は
[cst-research](https://github.com/takumiecd/cst-research)で扱う。atom 密度と幅・深さの scaling、
dense / dynamic sparse training との比較、最適化 step 数と経過時間に対する学習曲線を含む。

`torchcst` は演算子 API、数学的契約、実装、および正しさ・性能の検証を所有する。
研究 repo は revision を固定した実装を利用し、各実験に source と証拠を記録する。
過去の実験・kernel 検証記録は[文書一覧](docs/README.md)から参照できる。
実験用の実行経路は、このパッケージの公開 API の対応範囲を広げるものではない。

### 最適化された HIGGS 研究構成

HIGGS 研究は共有 FP64 geometry を保持する FP32 owner-window 演算、sorted owner window、
Flat-C 保存、guard 付きの完全学習 step CUDA Graph を使う。上記の明示的 Linear Plan は
`main` で利用できるが、完全 step Graph と非公開の HIGGS cohort は **benchmark 専用の実行経路**。
公開 `CSTAdamW` の更新はeagerで実行する。
固定済み実験の再現には研究 source
[`97580582ed28c4e494bf5c2656bbe94a85c544c3`](https://github.com/takumiecd/torchcst/tree/97580582ed28c4e494bf5c2656bbe94a85c544c3)、
[HIGGS protocol](https://github.com/takumiecd/torchcst/blob/97580582ed28c4e494bf5c2656bbe94a85c544c3/docs/research-history/cuda-linear/higgs-alpha-confirmation-20261105.ja.md)、
[qualification / campaign runner](https://github.com/takumiecd/torchcst/blob/97580582ed28c4e494bf5c2656bbe94a85c544c3/benchmarks/training/higgs_confirmation_campaign.py)
を使う。

構成は28→N→N→2、N∈{1024, 2048}、中間層だけ CST、全3層を学習、真の B4、FP32、
TF32 off、NVIDIA L4、PyTorch 2.11 / CUDA 13。atom の探索点は
A=floor(αN²)、α∈{0.001, 0.002, 0.005, 0.01}。
学習率と checkpoint は validation の先頭50k例で選び、後半50k例は全選択を凍結した後の
3 seed 確認用に保持する。精度を保つ最小の α は調査中であり、seed17 の development 曲線だけで
α=0.001 を一般的な推奨値とはしない。進捗と結果一覧は
[cst-research](https://github.com/takumiecd/cst-research)を参照し、この実験経路を実行する前に
固定 protocol の qualification gate を通す。

例えば、その研究 checkout と protocol に従って準備した HIGGS `screen.npz` がある場合、
GPU qualification gate は次のように実行する。

```bash
python -m benchmarks.training.higgs_confirmation_campaign \
  --stage qualify --data /path/to/screen.npz \
  --output output/higgs-qualification --campaign-state output/higgs-state
```

出力先には新しいディレクトリを使う。その後の tuning / confirmation stage と source・data・
recovery-state の identity は固定 protocol に従う。このコマンドは公開 `torchcst` API ではない。

## 文書

- [文書一覧：現在の契約・ガイド・研究履歴](docs/README.md)
- [参加方法：開発・検証・GPU benchmark の提出](CONTRIBUTING.ja.md)（[English](CONTRIBUTING.md)）
- [CUDA kernel 開発](docs/kernel-development.ja.md)
- [宣言と backend の配置規約](src/torchcst/_backends/README.md)

## ライセンス

Copyright 2026 takumiecd and contributors.
[Apache License, Version 2.0](LICENSE) により提供する。
帰属情報は [NOTICE](NOTICE) を参照する。
