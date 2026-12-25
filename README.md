# torchcst

**English** · [日本語](README.ja.md)

Build PyTorch layers whose weights are sums of learnable functions called atoms.
With Split Fourier, each atom has five parameters. The 256 × 256 linear layer
below learns **8,960 parameters** to represent 65,536 weights.

## Install

Use Python 3.10+ and PyTorch 2.0+. Run this from the repository root.

```bash
python -m pip install -e .
```

## Train a linear layer

Start with `kernels.split_fourier()` and `CSTAdam`. This example runs one
training step on CPU.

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

The first grid sets the output width and the second sets the input width.
Each width must be a multiple of four and at least eight. Choose the atom
count when you create the layer. Here, `7 * n` is an example budget.

## Next steps

- [Run on CUDA](docs/training-examples.md#split-fourier-on-cuda) · [Choose an optimizer](docs/cst-optimizer.md#split-fourier) · [Save and resume training](docs/training-examples.md#checkpoint)
- [Use paired Q/K projections](docs/training-examples.md#split-fourier-projections-and-optional-qk-correction) · [Learn a radius](docs/radius-examples.md) · [Build a convolution](docs/api.md#cstconv2d-weight-composition)
- [Public API](docs/api.md) · [All guides](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Research](https://github.com/takumiecd/cst-research)

## License

Copyright 2026 takumiecd and contributors.
Licensed under the [Apache License, Version 2.0](LICENSE).
See [NOTICE](NOTICE) for attribution.
