# torchcst

[English](README.md) · **日本語**

torchcst は、学習可能な関数（Atom）の和で重みを表す PyTorch ライブラリです。
Split Fourier では 1 つの Atom が 5 個のパラメータを持ちます。
下の例では、256 × 256 の線形層の重み 65,536 個を **8,960 個のパラメータ**で表します。

## インストール

Python 3.10 以上と PyTorch 2.0 以上の環境で、リポジトリのルートから実行します。

```bash
python -m pip install -e .
```

## 線形層を学習する

まずは `kernels.split_fourier()` と `CSTAdam` を組み合わせてみましょう。
この例は CPU で学習を 1 ステップ実行します。

```python
import torch
from torchcst import CSTAdam, CSTLinear, chart_presets, kernels

n = 256
grid = chart_presets.regular_grid(n)
model = CSTLinear(grid, grid, atoms=7 * n, kernel=kernels.split_fourier())
optimizer = CSTAdam(model.parameters(), model=model)

x = torch.randn(32, n)
target = torch.randn(32, n)

optimizer.zero_grad()
loss = (model(x) - target).square().mean()
loss.backward()
optimizer.step()
```

1 つ目のグリッドが出力幅、2 つ目が入力幅です。各幅には 8 以上の 4 の倍数を使います。
Atom 数は層の作成時に決めます。ここでは一例として `7 * n` 個にしています。

## 純粋ドロップイン `BDGLRLinear` と既存線形層の変換

幅 $D$ に対して線形スケール（$P \propto D$）する純粋ドロップイン `nn.Linear` 置換と、
Coupled Full-$(J^T J + \varepsilon I)^{-1/2}$ Grassmann 最適化・活性化重み付き ALS 変換には、
`BDGLRLinear`・`CoupledBDGLRJTJAdamW`・`convert_linear_to_bdglr` を使用します。

```python
import torch
from torchcst import BDGLRLinear, CoupledBDGLRJTJAdamW, convert_linear_to_bdglr

layer = BDGLRLinear(256, 512, compression_x=3.0, num_groups=4)
optimizer = CoupledBDGLRJTJAdamW(layer.parameters(), model=layer, lr=1e-3)

x = torch.randn(16, 256)
loss = layer(x).square().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()

# 学習済み nn.Linear を活性化共分散重み付き ALS でドロップイン変換:
dense = torch.nn.Linear(256, 512, bias=False)
cov = (x.t() @ x) / x.shape[0] + 1e-2 * torch.eye(256)
cst_layer, info = convert_linear_to_bdglr(dense, cov, compression_x=3.0, num_groups=4)
```

## 次に試すこと

- [CUDA で動かす](docs/training-examples.ja.md#split-fourier-を-cuda-で使う) · [オプティマイザーを選ぶ](docs/cst-optimizer.ja.md#split-fourier) · [学習を保存・再開する](docs/training-examples.ja.md#checkpoint)
- [Q/K をペアで扱う](docs/training-examples.ja.md#split-フーリエ射影と任意の-qk-補正) · [半径を学習する](docs/radius-examples.ja.md) · [畳み込み層を作る](docs/api.ja.md#cstconv2d-の重み合成)
- [公開 API](docs/api.ja.md) · [ガイド一覧](docs/README.md) · [開発への参加](CONTRIBUTING.ja.md) · [研究](https://github.com/takumiecd/cst-research)

## ライセンス

Copyright 2026 takumiecd and contributors.
[Apache License, Version 2.0](LICENSE) により提供します。
帰属情報は [NOTICE](NOTICE) を参照してください。
