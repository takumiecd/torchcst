# 学習の例

[English](training-examples.md) · **日本語** · [README](../README.ja.md)

[README の学習例](../README.ja.md#線形層を学習する)から始めて、目的に応じて以下の例を使ってください。
`CSTAdamW` は PyTorch 2.6 以上に対応しています。

## モデル全体で使える Split Fourier 用オプティマイザー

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
    if kind == "rmsprop":
        return CSTRMSprop(model.parameters(), alpha=0.99, **opts)
    raise ValueError(kind)
~~~

Adam と AdamW はモメンタムを使い、既定で `transport_first=True`。
RMSprop は現在の勾配を使う。いずれも二次モーメントを蓄積し、
既定では輸送しない（`transport_second=False`）。
[更新式、既定値、チェックポイントの条件](cst-optimizer.ja.md#split-fourier)を参照。

## Split Fourier を CUDA で使う

`python -m pip install -e '.[cuda]'` で CUDA 用の依存関係をインストールします。
CUDA 対応の PyTorch 2.6 以上、互換性のある CUDA Toolkit（`nvcc` を含む）と
C++ コンパイラが必要です。初回実行時に拡張をローカルでビルドします。

[CPU の例](../README.ja.md#線形層を学習する)では既定の Linear セレクターを使います。
ここではスペクトル領域で重みを合成する実装を明示的に選びます。
Ampere 以降の NVIDIA GPU で、連続した FP32 入力と FP32 パラメータを使います。
この実装では TF32 と autocast を無効にし、非決定的なリダクションを許可します。

```python
import torch
from torchcst import CSTAdam, CSTLinear, chart_presets, kernels
from torchcst._backends.cuda.algorithms.linear.split_fourier import (
    split_fourier_cuda_selector,
)

n = 256
grid = chart_presets.regular_grid(n)
model = CSTLinear(
    grid, grid, atoms=7 * n, kernel=kernels.split_fourier(),
    selector=split_fourier_cuda_selector(precision="fp32_exact", mode="spectral_weight"),
    device="cuda",
)
optimizer = CSTAdam(model.parameters(), model=model)

x = torch.randn(32, n, device="cuda")
target = torch.randn_like(x)
optimizer.zero_grad()
loss = (model(x) - target).square().mean()
loss.backward()
optimizer.step()
```

入力が条件を満たさない場合、セレクターは Torch 実装に切り替えることがあります。
オプティマイザーは独立して実行方法を選ぶため、Linear が Torch 実装でも
更新用の CUDA 拡張をビルドすることがあります。モデルをデバイスに移してから
オプティマイザーを作成してください。

この例は eager 実行です。対応する Split Fourier の更新を CUDA Graph に記録する場合は、
オプティマイザーに `capturable=True` を指定し、`check_finite=False` のまま
別ストリームでウォームアップしてからキャプチャします。設定だけでは記録されません。
[CUDA Graph と eager の測定記録](research-history/cuda-linear/split-fourier-moment-cuda-20261225.ja.md)
に各測定のハードウェア、形状、精度をまとめています。

## Split フーリエ射影と任意の Q/K 補正

`kernels.split_fourier()` は Atom ごとに5変数を学習する、カーネル。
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
[Power が履歴を使う仕組み](split-fourier.ja.md)を参照。

通常の Adam を使う場合は `torch.optim.Adam([q.atoms.p, k.atoms.p], lr=0.01)` を指定する。
`SplitFourierAdam` は同じ幅、Atom 数、デバイス、型の正方射影を、重複のない組で受け取る。
先にモデルを目的のデバイスに移す。各組が1つのパラメータグループになり、他の変数には別の
オプティマイザーを使う。両方に勾配があるときに共同で補正し、片方だけならその側に通常の
Adam 更新を適用する。モデルとオプティマイザーの状態は組の順序を保って保存・復元する。
補正では重み減衰、AMSGrad、更新自体の微分、最大化には対応しない。
[power の数式と測定結果](research-history/split-fourier-qk-20261223.ja.md)を参照。

`direction="current"` では、Adam の二次モーメントで調整した現在の勾配が向きを決める。
Q/K を合わせた更新の長さは Adam と同じ計量で Adam の提案に合わせる。
現在の勾配または一次モーメントが組全体でゼロなら、履歴のみ更新する。
復元時には保存時と同じ方式を指定する。
方向指定のない旧チェックポイントは power として扱う。
[導出と長期比較](research-history/split-fourier-current-20261223.ja.md)を参照。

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
`amplitude_weight_decay` を使う。Atom を含まないグループでは AdamW の既定の減衰を保つ。
`check_finite=True` は厳密な有限値検査を追加する。native の既定値は `False`。

別の optimizer を使う場合は `CSTOptimizer(base_optimizer, model=model)` を作り、
wrapper を1回 step する。SGD、Adam、AdamW、RMSprop、Adamax、Adagrad、Adadelta、Rprop の
組み込み adapter がある。group、更新則、独自 state、checkpoint 移行は
[optimizer ガイド](cst-optimizer.ja.md)を参照する。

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
[フィールド別学習率とcheckpointの契約](cst-optimizer.ja.md#フィールド別学習率)を参照する。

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
[初期化とDense–CSTの橋渡し](initialization.ja.md)を参照してください。

実験的な`radius_envelope="closed_polynomial"`と
`closed_lower_power` / `closed_upper_power`の設定は
[両端で合流する半径境界](closed-radius-envelope.ja.md)を参照してください。
この研究用opt-inは、それぞれの初期化とnative実行条件の検証が必要です。
別の `radius_envelope="rational_zero_opening"` は正の `zero_opening_scale=tau`
でゼロから徐々に境界を開き、従来の有理式上限を保持します。数式と保存契約は同じガイドを参照してください。

## Checkpoint

[README の CPU 例](../README.ja.md#線形層を学習する)で作成した `model` と `optimizer` を保存・復元する。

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
state の所有は [checkpoint 契約](atom-state.ja.md#checkpoint)を参照する。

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
