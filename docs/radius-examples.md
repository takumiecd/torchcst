# Learned radii and Polar configurations

**English** · [日本語](radius-examples.ja.md) · [README](../README.md)

Use `kernels.rational_radius` to learn the radius from the task loss.
See the [CPU training example](training-examples.md#training-with-a-standard-optimizer)
and [cell-mass equations](radius-cell-mass.md). The later sections cover
existing Polar models and reproduction of the HIGGS study.

## Rational lower bound with a learned radius fraction

Pass `kernels.rational_radius` as the coordinate declaration of a radius
cell-mass Linear. With the defaults, the lower radius is
`L(a) = 0.5 + 3.5 / (1 + 3 * (a / 0.3)**2)`. The fixed upper radius is
`U = radius_max` and the physical radius is `r = L(a)**(1-q) * U**q`.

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

`radius_fraction` sets the initial value of the trainable Atom coordinate `q`.
Task gradients flow into both amplitude and `q`. `CSTAdamW` projects the updated
`q` to `[0, 1]` and accepts a `field_lrs={"radius_fraction": ...}` override.
For native CUDA, select `GLOBAL_ACTIVE_GRAD4_NATIVE` explicitly within its
supported shapes. See the [radius cell-mass guide](radius-cell-mass.md#using-the-learned-radius-fraction-on-cuda).

### Wide CUDA plans for rational radius

Use a `FixedSelector` to choose a Plan for a square projection. For width N,
the Atom budget is specified as a multiple of N.

| Plan | Width and Atom count | Execution |
| --- | --- | --- |
| `RATIONAL_WIDE_FOURIER_WEIGHT` | 2048 and 4096 with 32N or 48N, 8192 with 16N or 32N, 16384 with 32N | Build a transient Fourier weight matrix and apply a matrix product |
| `RATIONAL_WIDE_FOURIER_DIRECT` | 2048 and 4096, 32N or 48N | Compute outputs directly from hierarchical Fourier coefficients |
| `RATIONAL_WIDE_AXIS_GRADIENT` | 4096 and 16384 with 32N, 8192 with 16N or 32N | Evaluate directly and compute Atom gradients in input- and output-tile order |
| `RATIONAL_WIDE_SCALE_WEIGHT` | Same conditions as `RATIONAL_WIDE_AXIS_GRADIENT` | Build a transient Fourier weight matrix and apply a matrix product |

These Plans require FP32 with TF32 disabled, 1–256 input rows, eager execution,
and autocast disabled. They use identical one-dimensional FlatTorus grids with
origin 0 and spacing 1, M8, base tile 1, merge factor 2, radii in [0.5, 512],
and amplitude_max ≤ 32.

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

Use `RATIONAL_WIDE_AXIS_GRADIENT` to request the optimized direct path for
an admitted width and Atom count. The call remains `layer(x)`.

[Original Fourier Plans on RTX 4090](research-history/cuda-linear/rational-wide-fourier-4090-20261120.md) ·
[Tile-ordered Atom gradients on RTX 4090](research-history/cuda-linear/rational-q-axis-gradient-4090-20261120.md)

### Automatic selection on RTX 4090

The default selector looks up a bundled table generated from
the Neon benchmark database. For measured training with 128 rows, it selects
Fourier weight materialization at width 2048 with 32N Atoms and the optimized
direct Plan at widths 4096 and 16384 with 32N, and 8192 with 16N or 32N.
The table matches the operator, FP32 precision settings, both gradient
requirements, GPU, and Torch/Triton versions. Other conditions follow the
usual ordered fallback.

The database is used to generate the table offline. Forward and backward use
the local table and run without a database connection.

## Legacy Polar CUDA configuration

For existing **FP32, small-batch Polar radius cell-mass** workloads,
start with the explicit `GLOBAL_OWNER_WINDOW_FP32_GEOMETRY_SORT32_FLAT_C` Linear Plan and
`CSTAdamW` with the separate `RADIUS_FLAT_TORUS_FUSED` coordinate-update Plan.
These opt-in Plans are present on `main`; automatic selection is unchanged.
The recommendation is specific to this workload, with the following limits:

| Setting | Supported scope for this configuration |
| --- | --- |
| Input/output sites | Two identical, fixed 1D FlatTorus regular grids; N in {1024, 2048, 4096, 8192, 16384}; spacing=1 |
| Batch | At most 4 total input rows; the example uses true B4 |
| Atoms | At most 2²⁴ (16,777,216), with four Polar radius coordinates per atom; native work-index/memory limits still apply |
| Kernel | Product cell mass, `ChebyshevSpec(modes=8)`, base tile 1, merge factor 2 |
| Precision | FP32 input/parameters, owner-window arithmetic and fused optimizer; shared geometry and Polar pullback retain FP64 arithmetic |
| Execution | Eager, without autocast; first-order gradients only; deterministic reductions and CUDA Graph capture are not qualified |

This Plan requires FP32 tensors, amplitude_max≤1, and declared radius bounds
within [0.5, 50]. This is not an FP16/BF16, FP64 or universal mixed-precision
preset. Geometry, finite-value and shape guards remain active. Radii use physical
units, not sigma. Larger widths have short correctness/scaling evidence;
they do not have a general long-training quality guarantee. The example stays
at N1024 with the measured 5% atom-count configuration.

Install the CUDA extras in a CUDA-enabled PyTorch environment, then run this
complete eager training step outside an autocast/Graph context:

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

The learning rate and density above reproduce an illustrative configuration;
tune them for the task. Managed atom raw decay is zero, and logical amplitude
decay is 0.01. `check_finite=False` follows ordinary AdamW nonfinite propagation;
it does not remove declaration/device/shape guards. Use `check_finite=True` for
strict optimizer finite-value checks.

The FP32 owner-window and Flat-C studies used NVIDIA L4 with
PyTorch 2.11.0+cu130 / CUDA 13.0. This records the tested environment, not a
supported runtime-version matrix. Their whole-step Graph speedups do not apply
automatically to this eager example, nor establish a dense speed advantage.
The research runners also fix CPU math to one thread for controlled timing;
that is not a package-wide requirement.
See the [FP32 numerical qualification](research-history/cuda-linear/owner-window-fp32-body-20261103.ja.md),
[Flat-C study](research-history/cuda-linear/owner-window-fp32-c-batch-20261104.ja.md)
and [larger-width limits and short scaling study](research-history/cuda-linear/radius-large-scale-20261105.ja.md).
`GLOBAL_OWNER_WINDOW_RECOMPUTE` remains an FP64-internal comparison Plan for its
original N1024 scope; its [earlier eager measurements](research-history/cuda-linear/owner-window-fold-20261103.ja.md)
and the [radius cell-mass guide](radius-cell-mass.md) provide context.

## CST research

Follow [cst-research](https://github.com/takumiecd/cst-research) for the research
program, model-level study protocols and result indexes: atom-density and
width/depth scaling, comparisons with dense and dynamic sparse training, and
learning curves against optimization steps and elapsed time.

`torchcst` owns the operator API, mathematical contracts, implementations and
their correctness/performance validation. The research repository consumes
revision-pinned implementations; each study records its source and evidence.
Historical experiments and kernel validation records remain linked from the
[documentation index](README.md). A study's experimental execution path does
not extend this package's supported public API.

### Optimized HIGGS research configuration

The HIGGS study uses FP32 owner-window arithmetic with shared FP64 geometry,
sorted owner windows, Flat-C storage and a guarded whole-training-step CUDA Graph.
The explicit Linear Plan above is available on `main`; the whole-step Graph and
private HIGGS cohort remain **benchmark-only execution paths**. Reproduction of the frozen study must use
the frozen research source [`97580582ed28c4e494bf5c2656bbe94a85c544c3`](https://github.com/takumiecd/torchcst/tree/97580582ed28c4e494bf5c2656bbe94a85c544c3),
with its [HIGGS protocol](https://github.com/takumiecd/torchcst/blob/97580582ed28c4e494bf5c2656bbe94a85c544c3/docs/research-history/cuda-linear/higgs-alpha-confirmation-20261105.ja.md)
and [qualification/campaign runner](https://github.com/takumiecd/torchcst/blob/97580582ed28c4e494bf5c2656bbe94a85c544c3/benchmarks/training/higgs_confirmation_campaign.py).

That study uses 28→N→N→2, N in {1024, 2048}, only the middle layer CST,
all three layers trainable, true B4, FP32, TF32 off, and NVIDIA L4 with
PyTorch 2.11 / CUDA 13. Its atom grid is A=floor(αN²),
α in {0.001, 0.002, 0.005, 0.01}. Learning rates and checkpoints use the first
50k validation examples; the remaining 50k are reserved for the frozen,
three-seed confirmation. The minimum accuracy-preserving α is still under
investigation. A seed-17 development curve does not establish α=0.001 as a
general recommendation. Follow [cst-research](https://github.com/takumiecd/cst-research)
for study status and result indexes; use the pinned protocol's qualification
gate before running that experimental path.

For example, from that research checkout with the protocol-prepared HIGGS
`screen.npz`, the GPU qualification gate is:

```bash
python -m benchmarks.training.higgs_confirmation_campaign \
  --stage qualify --data /path/to/screen.npz \
  --output output/higgs-qualification --campaign-state output/higgs-state
```

Use fresh output directories. Subsequent tuning/confirmation stages and source,
data and recovery-state identities are specified by the pinned protocol; this
command is not available as a public `torchcst` API.
