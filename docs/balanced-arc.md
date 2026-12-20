# Balanced arc reference for CSTLinear

**English** | [日本語](balanced-arc.ja.md)

## Layer

[Example](../README.md#balanced-arc-and-blockwise-adam) · [Issue #182](https://github.com/takumiecd/torchcst/issues/182)

Use `kernels.balanced_arc()` with two `chart_presets.regular_grid(n)`
declarations in output, input order. Both axes must be independent one-dimensional
Euclidean grids with origin zero, unit spacing and even lengths of at least 32.
The reference uses FP32 or FP64. Width 128 is the calibrated case. Other
supported lengths rescale the lifted frequency bins and rebuild the orthogonal
frame. Their training quality remains unverified.

Each row is `[amplitude, output_center, output_shape, input_center, input_shape]`.
The signed amplitude affects both phases. Each axis uses the following real
unit-norm factor, where the axis length is $N$ and $j$ is the feature index.

$$
W = \sum_i a_i f_o(p_i) f_i(p_i)^\top,\qquad
f_j(p) = \frac{2}{N} \sum_{k=0}^{N/2-1}
\cos\!\left(\phi_k(p)-\frac{\pi(2k+1)j}{N}\right).
$$

The phase combines the center, a periodic correction and a circular section
of the amplitude and shape. The [Torch implementation](../src/torchcst/_backends/torch/kernels/balanced_arc.py)
defines the fixed frame, taper and numerical constants. A center is in units
of RMS phase. A site $j$ has a cardinal configuration at
`center = j * speed - SHIFT`, `shape = -OFFSET / SLOPE` on that axis when
$|a|\ge 0.1$. At zero amplitude the atom has only one first-order direction.
The five Jacobian columns of one atom are mutually orthogonal in exact
arithmetic. Different atoms can overlap.

Balanced initialization jitters centers by up to half a cell, starts shapes at
zero and uses random signs with amplitude magnitude $\sqrt{N_{out}/A}$ for
$A$ atoms. The default factored path uses two FFTs and two matrix products.
It stores axis factors, with no dense weight gradient. Explicit
`dense_weight()` and `materialized_atoms()` allocate their requested outputs.

## Optimizer

`BalancedArcAdam(model, lr=1e-3, betas=(0.9, 0.999), cooperation="none", check_finite=True)`
updates only the balanced arc tables in the module. Use a separate optimizer
for a dense head and other parameters. Step and clear each optimizer once.
A missing gradient skips the table. A zero learning rate still advances history.

Per atom, let $J_b$ be the weight Jacobian for the amplitude block
($\lambda_b=0$) or the four center/shape coordinates ($\lambda_b=1/7$).
The [proposal](../src/torchcst/_backends/torch/updates/arc_adam.py) obtains the
Gram matrices from inner products along the two axes.

$$
R_b = (J_b^\top J_b + \lambda_b I)^{-1/2},\qquad
T_b = R_b(J_b^\top J_b^{\mathrm{old}}+\lambda_b I)R_b^{\mathrm{old}} .
$$

$$
g_b=R_b\nabla_b L,\quad
m_b\gets\beta_1 T_b m_b+(1-\beta_1)g_b,\quad
V_b\gets\beta_2 T_b V_b T_b^\top+(1-\beta_2)g_b g_b^\top .
$$

$$
d_b=\eta R_b
\left(\widehat V_b+
\left(0.05\,\mathrm{tr}(\widehat V_b)/\dim b+10^{-16}\right) I
\right)^{-1/2}\widehat m_b .
$$

Hats indicate Adam bias correction. Matrix inverse roots use ten trace-scaled
Newton–Schulz iterations. Subtract $d$ from the current coordinates.
`smooth` and `pair` optionally modify amplitude and shape using one or two
continuous coefficients after the history update. They leave center steps
unchanged. The correction is bounded by 12.5% of the proposal in the
linearized weight norm of each atom. This bound does not extend to the sum
over atoms or to the actual change in loss.

History uses 27 scalar entries per atom (5 previous coordinates, 5 first
moments and 17 second moments) plus one integer clock per table. The
[atom state](atom-state.md) owns the tensors and keeps their row alignment.
Save model and optimizer state dictionaries together. Restore the model on
its final device, construct the optimizer and load its state dictionary.
The optimizer validates axis sizes, parameter order and history shapes.

## Validation and limits

The tests compare explicit cosine sums and autograd derivatives with FFT
execution. A small dense Jacobian and eigendecomposition provide an
independent three-step oracle. On CPU, six updates with common gradients
at width 128 and 896 atoms gave a maximum coordinate difference of
$2.85\times10^{-14}$ or less in FP64 and $3.06\times10^{-5}$ or less in
FP32 against the research code at `e6a485f1` across all three modes.

One fresh process per row ran on a GeForce RTX 3070 with PyTorch 2.6.0+cu126,
CUDA 12.6 and Triton 3.6.0. FP32, TF32 disabled, 128×128, 896 atoms, batch 64,
learning rate 0.01, identical synthetic regression data and initial operator.
The benchmark uses eager execution with optional finite checks off, ten warmup
steps and the median of five synchronized ten-step windows. Timings include
clearing gradients, forward, MSE, input and parameter gradients and the update.
Peak PyTorch memory is measured after warmup. No CUDA Graph capture was used.
These figures cover a small reference workload. They establish no training
quality or memory advantage.

| Method | ms/step | Peak allocated bytes | Peak reserved bytes |
|---|---:|---:|---:|
| Dense + Adam | 0.833 | 17,530,880 | 23,068,672 |
| Arc + Adam | 10.520 | 22,141,440 | 29,360,128 |
| Arc + BalancedArcAdam | 31.339 | 22,782,976 | 29,360,128 |
| Arc + smooth | 39.867 | 22,782,976 | 29,360,128 |
| Arc + pair | 31.774 | 22,782,976 | 29,360,128 |

~~~sh
export PYTHONPATH=src:.
python -m pytest -q tests/test_balanced_arc.py
for mode in dense adam none smooth pair
do
  python -m benchmarks.training.balanced_arc_step "$mode"
done
~~~

- `balanced-arc-cce0878e-1220`
- Git `cce0878e90de71c06ed54b551d6367c61acdf227`
- `git archive --format=tar.gz` SHA-256 `f76cc116afb8d7b7145779dd913c0f72a0db914a578384b21001568ed6cc2251`
