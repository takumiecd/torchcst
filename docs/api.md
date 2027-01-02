# Layer and kernel API

**English** · [日本語](api.ja.md) · [README](../README.md)

This guide expands the public API in the [README](../README.md).
A CST layer represents its weight operator as a sum of atom kernels.

```math
W = \sum_a K(p_a), \qquad Y = XW^\mathsf{T}.
```

Atom count and parameter shapes stay fixed during training. Kernels define the
mathematics, charts specify observation sites and geometry, and backends
evaluate the operator and its derivatives.

- [Split Fourier and training examples](training-examples.md) · [Optimizers](cst-optimizer.md)
- [Learned radii and Polar](radius-examples.md) · [Convolutions](#cstconv2d-weight-composition)

For development, install the test and build tools from the repository root with
`python -m pip install -e '.[dev]'`.

## Compose a kernel

For product and radial kernels, choose a profile, a factor and a coordinate system.

| Part | Constructors | Meaning |
| --- | --- | --- |
| Profile | `GaussianSpec`, `TriweightSpec`, `ChebyshevSpec` | Function shape |
| Factor | `kernels.point`, `kernels.l2`, `kernels.cell_mass` | Point evaluation, discrete L2 normalization or cell integration |
| Coordinates | `kernels.rational_radius`, `kernels.polar`, `kernels.direct`, `kernels.physical` | Atom coordinates, initialization and update rules |

Combine these into a tensor-free `KernelSpec`.

```python
from torchcst import BandwidthBounds, TriweightSpec, kernels

coordinates = kernels.polar(
    amplitude_max=1.0, w_c=0.1,
    bounds=BandwidthBounds(minimum=0.1, birth=2.0, maximum=2.0, upper_floor=0.1),
)
product = kernels.product(kernels.l2(TriweightSpec()), coordinates=coordinates)
radial = kernels.radial(kernels.l2(TriweightSpec()), coordinates=coordinates)
```

`product(output_factor, input_factor, ...)` evaluates and normalizes one factor
per Chart, then multiplies the results. One factor argument is reused for both
Charts. Each factor uses the Chart's full distance and all its sites, including
for multidimensional Charts.

`radial(factor, ...)` sums squared scaled Chart distances before applying one
profile. Its L2 normalization covers the full operator. For atom $a$:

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

Here $\mathcal{N}$ is identity for `point` or discrete L2 normalization for `l2`.
Compact profiles use a positive norm floor (`floor=1e-6` by default); Gaussian
L2 uses stable log normalization without a floor.

- Point profiles use sigma units (`BandwidthBounds`). Cell integrals use physical
  radii (`RadiusBounds`); these units cannot be mixed.
- Use shared `bounds=` or explicit `input_bounds=` / `output_bounds=`. Dynamic
  coordinates own the width, so combining them with a factor's `sigma=` is an error.
- Fixed-width factors use `sigma=` without a dynamic coordinate rule; wrap the
  composition in `kernels.amplitude(...)` to add signed amplitude.
- `cell_mass(ChebyshevSpec(modes=M), ...)` supports M=1..512 and requires product
  composition with Polar radius or physical coordinates on two fixed 1D FlatTorus
  regular grids. See the [radius cell-mass guide](radius-cell-mass.md)
  for a complete example, hierarchy equations and CUDA Plans.

See the [kernel reference](../src/torchcst/kernels/README.md) for coordinate laws,
normalization and composition details.

## Charts and weight axes

`charts=(output_chart, input_chart)` gives weight shape
`[output_chart.ncs, input_chart.ncs]`. Atom center columns follow the same order.
For example, `chart_presets.regular_grid((16, 16), spacing=0.1)` is one 2D Chart
with 256 sites. Pair it with a 128-site output Chart to obtain `[128, 256]`.
`geometry="flat_torus"` derives each period as grid count times spacing.

Regular grids generate sites from indices. Grid origins/spacings and geometry
radii/periods are fixed Python metadata, with no Tensor buffers; casting preserves
their declared precision. Explicit points and Product charts provide other
layouts. See [Charts](../src/torchcst/charts/README.md) and the
[regular-grid guide](regular-grid.md).

The separate `chart=` layout describes one operator Chart with logical shape
`[out, in]`. For example, `kernels.NORMALIZED_RADIAL_TRIWEIGHT` uses a single
Euclidean operator Chart, global L2 normalization and amplitude / log-width /
center coordinates. This is a separate contract from two axis Charts.

`atoms=` accepts a positive integer to initialize a table, a Tensor to detach
and copy, an `nn.Parameter` to reuse, or an `Atoms` owner to share. An explicitly
empty table represents a zero operator. Shared parameters must already match the
requested device/dtype. See [atom ownership and placement](atom-state.md).

## Execution and constraints

Kernel declarations define the operator. Both `CSTLinear` and `CSTConv2d`
use the default Selector through the Dispatcher when you call `layer(x)`.
For a controlled comparison, pass
`selector=FixedSelector(plan, registry=make_algorithm_registry())`.
The Selector proposes a Plan and the Dispatcher verifies support before
execution. The Torch Linear selector includes factored and materialized
evaluation, with the materialized reference for two-Chart radial kernels.

CUDA Algorithms have individual shape, dtype, precision, differentiation and
Graph capture limits. Selecting a Linear
Plan does not select an optimizer update Plan. Supported [Split Fourier updates](training-examples.md#split-fourier-on-cuda) allow CUDA Graph capture.
Managed atoms do not support differentiable optimizer steps. Trainable non-Euclidean
observation charts require a separate update policy and are currently rejected.
See the [execution and selector guide](algorithm-dispatch-boundaries.md)
and [optimizer guide](cst-optimizer.md) for the supported boundaries.

This package is a research API. Historical measurements describe their recorded
source, workload and hardware; they do not establish performance of a different
revision or implementation.

### CSTConv2d weight composition

The patch layout's input Chart indexes the flattened patch in channel,
kernel-height, kernel-width order, with
`(in_channels // groups) * kernel_height * kernel_width` sites.
The default Selector chooses between factored and materialized execution.
For a separable kernel, pin `TORCH_COMPOSED_CONV2D` from
`torchcst._backends.torch.algorithms.conv2d` with a `FixedSelector` to evaluate
weight composition. This Plan contracts the two factors over the Atom
dimension and applies one PyTorch Conv2d with the composed weight. It supports
groups, stride, padding and dilation. Under autocast, it composes the weight
in the Atom dtype and applies ambient autocast to Conv2d.

For radius cell-mass kernels, initialize the Conv2d layer on CPU with FP32 or
FP64 Atom parameters, then move it to CUDA for eager evaluation. Each flattened
Chart must satisfy its declared cell-mass hierarchy. For example, a 96-channel
3×3 input has 864 sites and permits a base tile of 27 with merge factor 2.
Use per-axis profile bindings to set the input and output hierarchies. The
composed path uses Torch cell-mass factors on CUDA.

### Fourier CSTConv2d with channel taps

For 3×3 Fourier, set `atom_layout="channel_taps"`. The two Charts index
output and local input channels. Equal blocks of Atom IDs belong to the spatial
taps in row-major order. `atoms` is the total across all taps. The layout is
part of the checkpoint contract. A 1×1 layer can also select Fourier with the
default patch layout.

This example uses the stride-2 32→64 WideResNet layer and pads the input at
the bottom and right.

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

The `CHANNEL_FOURIER` Plan uses static banks and supports capturing the
layer's forward and backward after eager warmup. `CHANNEL_FOURIER_ACTIVE`
processes occupied banks in eager mode. With `selector=None`, the default
Selector picks Torch weight composition for channel taps. Forced Plans
report unsupported conditions before execution.

Fourier supports 1×1 and 3×3, groups 1, 1–4096 Atoms per tap, and 16/32/64/128
channels per axis. Use fixed, origin-zero, unit-spaced torus Charts with
Chebyshev M8, base tile 1 and merge factor 2. Rational radius coordinates
require `radius_min >= 0.5`, a power-of-two `radius_max` within both Chart
half-periods and `amplitude_max <= 32`. Use CUDA compute capability 8.0+,
FP32, and disable autocast, TF32 and deterministic algorithms. Initialize
the layer on CPU before moving it to CUDA. The
[WideResNet layer measurements](research-history/cuda-conv/radius-channel-fourier-wideresnet-20261124.md)
record the kernel benchmark conditions.

## BD-GLR pure drop-in linear layer and Coupled Full-JTJ optimizer

`BDGLRLinear` is a pure drop-in replacement for `torch.nn.Linear(in_features, out_features)`
that represents weights in wide orientation $m = \min(n_o, n_i)$, $n = \max(n_o, n_i)$ as

$$W_{\text{perm}}(D, U, B) = \mathrm{blkdiag}(D_1, \dots, D_G) + U B^\top, \qquad U \in \mathrm{St}(m, k),$$

followed by fixed permutations $P^\top W_{\text{perm}} Q$ (random for training from scratch,
or identity to preserve channel/head block structure during pretrained conversion). With fixed
block size $p = m / G$ and fixed rank $k$, parameters scale strictly linearly with width $D$
($P \propto D^1$, $\alpha = 1.0 < 2$).

- `BDGLRLinear(in_features, out_features, *, param_budget=None, compression_x=None, num_groups=4, bias=False, perm_mode="random", head_energy_frac=-1.0, residual_scale=1.0, factorized=True)`:
  Pure drop-in linear module with analytical horizontal Grassmann gradients and `synthesize_weight()` for dense export. By default (`factorized=True`), forward and backward execute directly via batched block GEMMs and rank-$k$ projections without materializing dense $(m, n)$ weights; set `factorized=False` for the materialized reference path.
- `bdglr_param_split(out_features, in_features, param_budget, *, num_groups=4)`:
  Computes exact `(G, p, q, k)` strictly respecting `G * p * q + k * (m + n) <= param_budget`.
- `CoupledBDGLRJTJAdamW(params, *, model, lr=1e-3, betas=(0.9, 0.95), amplitude_weight_decay=0.0, jtj_eps=1e-4, jtj_steps=3, transport_first=True, batched=True)`:
  Block-preconditioned Coupled Full-$(J^\top J + \varepsilon I)^{-1/2}$ Grassmann-AdamW optimizer
  using factorized zero-materialization Gram products, $K$-step Lanczos, pole-free Polar Retraction on $U$, horizontal momentum transport, and batched multi-layer execution (`batched=True`) across identical-shape layers.
- `bdglr_transfer_hyperparams(hidden_lr, hidden_wd, compression_ratio, *, kappa_exp=0.5)`:
  Zero-free-parameter compression-matched $(\eta, \lambda_{\text{amp}})$ transfer law.
- `fit_bdglr_weighted_als(...)` and `convert_linear_to_bdglr(linear, input_cov=None, *, compression_x=3.0, num_groups=4, perm_mode="identity", als_iters=12)`:
  Exact closed-form activation-weighted Alternating Least Squares projection from a pretrained
  `nn.Linear` onto `BDGLRLinear` minimizing $\|(W - \hat W) H^{1/2}\|_F^2$.
