# Training examples

**English** · [日本語](training-examples.ja.md) · [README](../README.md)

Start with the [one-step example](../README.md#train-a-linear-layer).
The examples using `CSTAdamW` require PyTorch 2.6 or newer.

## Model-wide optimizers for Split Fourier

Choose one optimizer for a model with square or rectangular Split Fourier
layers. Ordinary parameters use the corresponding PyTorch optimizer. Other CST
kernels keep their coordinate policy. No Q/K pairing is required.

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

Adam and AdamW use momentum with `transport_first=True` by default.
RMSprop uses the current gradient. All three accumulate second moments
with `transport_second=False` by default. See the
[update equations, defaults and checkpoint requirements](cst-optimizer.md#split-fourier).

## Split Fourier on CUDA

Install the CUDA dependencies with `python -m pip install -e '.[cuda]'`.
Use PyTorch 2.6+ with CUDA, a compatible CUDA toolkit including `nvcc`, and
a C++ compiler. The first call builds the extensions locally.

The [CPU example](../README.md#train-a-linear-layer) uses the default
Linear selector. To try the spectral weight implementation, select it
explicitly. Use an Ampere or newer NVIDIA GPU, contiguous FP32 inputs and
FP32 parameters. For this plan, disable TF32 and autocast and allow
nondeterministic reductions.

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

The selector can fall back to Torch for unsupported inputs. The optimizer
chooses its own path and can build the fused CUDA extension even with a
Torch Linear plan. Create the optimizer after placing the model on its device.

This example runs eagerly. To capture a compatible Split Fourier step,
pass `capturable=True` to the optimizer, keep `check_finite=False` and warm up
on a side stream before capture. The flag alone does not record a graph.
See [CUDA Graph and eager measurements](research-history/cuda-linear/split-fourier-moment-cuda-20261225.md)
for the hardware, shapes and precision of each run.

## Split Fourier projections and optional Q/K correction

The `kernels.split_fourier()` kernel uses five trainable coordinates
per atom. Both charts must be one-dimensional, zero-based unit Euclidean grids
of length divisible by four and at least eight. Use float32 or float64 atom
tables. Rectangular projections support ordinary PyTorch Adam.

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

With `direction="power"` (the default), Q and K share one mixing coefficient.
The optimizer keeps Adam's moments and uses the two tables' pre-update
amplitudes to turn the step toward the current gradient divided by Adam's
RMS denominator. It preserves the joint length measured by a diagonal
approximation to weight displacement. See [how Power uses history](split-fourier.md).

For plain Adam, use `torch.optim.Adam([q.atoms.p, k.atoms.p], lr=0.01)` instead.
`SplitFourierAdam` takes disjoint pairs of equal square projections with matching
atom counts, device and dtype. Place the model before constructing the optimizer.
Each pair is a parameter group. Use a separate optimizer for other parameters.
Only pairs with two gradients receive the joint correction. A lone active table
takes a regular Adam step. Save and restore the model and optimizer state with
the same pair order. The correction does not support weight decay, AMSGrad,
differentiable steps or maximization. See the [power formula and measurements](research-history/split-fourier-qk-20261223.md).

With `direction="current"`, the current gradient preconditioned by Adam's second
moment sets the direction. The joint Q/K length matches the Adam proposal in
Adam's metric. A zero joint gradient or zero joint first moment updates only
the optimizer state.
Restore with the same direction. Older checkpoints without a direction use power.
See the [derivation and long-run comparison](research-history/split-fourier-current-20261223.md).

## Training with a standard optimizer

This complete CPU example maps 16 input features to 8 output features and takes
one training step:

For new models that learn the radius from the task loss, start with
`kernels.rational_radius`. Use Polar coordinates for existing models,
checkpoints, and the dedicated Polar CUDA Plans.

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

`CSTAdamW` owns the standard PyTorch optimizer lifecycle, including schedulers,
hooks and AMP step skipping. It applies the kernel's coordinate policy after
the AdamW proposal. Managed atom groups default to raw `weight_decay=0`; use
`amplitude_weight_decay` for logical amplitude decay. Groups without atoms
retain AdamW's default decay. `check_finite=True` adds strict finite-value checks;
the native default is `False`.

For another optimizer, use `CSTOptimizer(base_optimizer, model=model)` and step
the wrapper once. Built-in adapters cover SGD, Adam, AdamW, RMSprop, Adamax,
Adagrad, Adadelta and Rprop. See the [optimizer guide](cst-optimizer.md)
for parameter groups, update rules, custom state and checkpoint migration.

Use `field_lrs` for absolute initial rates of declared Atom fields:

```python
optimizer = CSTAdamW(
    model.parameters(), model=model, lr=4.8e-3,
    field_lrs={"amplitude": 2.4e-3, "radius_fraction": 9.6e-3},
)
```

For Polar, `amplitude` adjusts the joint `(s,t)` proposal. Unspecified fields
and ordinary Parameters use the group `lr`; that `lr` also sets the coordinate
policy's outer time. A standard scheduler applies its common factor to the
field rates. `optimizer.get_field_lrs()` reports the current effective overrides.
Use separate parameter groups for different ordinary/Atom base rates. See
[field-rate semantics and checkpoints](cst-optimizer.md#field-learning-rates).

## He and Xavier initialization

For a CPU `CSTLinear` with a two-chart Polar or rational radius cell-mass kernel,
initialize before moving it to CUDA or creating its optimizer:

```python
from torchcst import init as cst_init

report = cst_init.kaiming_normal_(layer, nonlinearity="relu", q=0.0)
# Or: cst_init.xavier_normal_(layer, gain=1.0, q=0.25)
```

`q` selects the initial logarithmic position between amplitude-dependent radius
bounds. The presets match Dense second-moment targets; they return a diagnostic
report including clipping, rather than a Tensor/Module. Constructor defaults
are unchanged. See [initialization and the Dense–CST bridge](initialization.md)
for support limits, formulas and `variance_scaling_` for new presets.

For the experimental `radius_envelope="closed_polynomial"` option and its
`closed_lower_power` / `closed_upper_power` controls, see
[closed radius envelopes](closed-radius-envelope.md). This research opt-in
requires its own initialization and native-workload qualification.
The separate `radius_envelope="rational_zero_opening"` option uses positive
`zero_opening_scale=tau` to open gradually away from zero while retaining the
rational upper envelope; see the same guide for the formula and saved contract.

## Checkpoint

Save and restore `model` and `optimizer` from the [README example](../README.md#train-a-linear-layer).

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

Move the model to its target device before creating the optimizer, and restore
the model before the optimizer. Checkpoints validate kernel/coordinate contracts,
Chart order, fixed grid/geometry metadata and atom state. Older incompatible
formats are rejected; they are not reinterpreted. Algorithm workspace is rebuilt.
Rebuild the optimizer after replacing an atom Parameter. See the
[checkpoint contract](atom-state.md#checkpoint) for state ownership.

## Load published weights from Hugging Face

Install the optional Hub dependencies from the torchcst checkout with
`python -m pip install -e '.[hub]'`. Provide the model's constructor from its
source repository. For example, run this from the
[CST Swin MLP checkout](https://github.com/takumiecd/cst-swin-mlp-cifar10)
with a CUDA-enabled PyTorch installation.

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

The factory supplies the architecture, Charts, kernels and other non-tensor
state. The file supplies every tensor in its `state_dict()`. The loader checks
tensor names, shapes and dtypes before loading, then moves the model to the
requested device and sets evaluation mode. Use `torch.inference_mode()` and
put inputs on that device when running inference. The model's constructor
selects the execution backend.

With a local file, use
`torchcst.hub.load_safetensors(path, model_factory=make_model, device="cuda")`.
Use the full PyTorch checkpoint above to restore optimizer state and resume
training.
