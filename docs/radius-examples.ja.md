# 半径の学習と Polar の設定

[English](radius-examples.md) · **日本語** · [README](../README.ja.md)

タスク損失から半径を学習する場合は `kernels.rational_radius` から始めます。
[CPU での学習例](training-examples.ja.md#標準-optimizer-で学習する)と
[セル質量の数式](radius-cell-mass.ja.md)も参照してください。
既存の Polar モデル向けの設定と研究用の再現手順は後半にまとめています。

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
[半径セル質量ガイド](radius-cell-mass.ja.md#学習可能な半径割合をcudaで使う)を参照してください。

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

[従来のフーリエPlanの測定結果](research-history/cuda-linear/rational-wide-fourier-4090-20261120.ja.md) ·
[Atom勾配のタイル順最適化の測定結果](research-history/cuda-linear/rational-q-axis-gradient-4090-20261120.ja.md)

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
[FP32 の数値検証](research-history/cuda-linear/owner-window-fp32-body-20261103.ja.md)、
[Flat-C 研究](research-history/cuda-linear/owner-window-fp32-c-batch-20261104.ja.md)、
[大きい幅の制約と短期 scaling 検証](research-history/cuda-linear/radius-large-scale-20261105.ja.md)を参照する。
`GLOBAL_OWNER_WINDOW_RECOMPUTE` は元の N1024 範囲に対する FP64 内部演算の比較用 Plan として残る。
[以前の eager 測定](research-history/cuda-linear/owner-window-fold-20261103.ja.md)と
[半径セル質量ガイド](radius-cell-mass.ja.md)も参照できる。

## CST の研究

研究計画、モデル単位の実験 protocol、結果一覧は
[cst-research](https://github.com/takumiecd/cst-research)で扱う。atom 密度と幅・深さの scaling、
dense / dynamic sparse training との比較、最適化 step 数と経過時間に対する学習曲線を含む。

`torchcst` は演算子 API、数学的契約、実装、および正しさ・性能の検証を所有する。
研究 repo は revision を固定した実装を利用し、各実験に source と証拠を記録する。
過去の実験・kernel 検証記録は[文書一覧](README.md)から参照できる。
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
