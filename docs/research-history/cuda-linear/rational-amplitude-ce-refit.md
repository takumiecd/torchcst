# Frozen rational CST amplitude refitting for classification

Fix a rational cell-mass layer's decoded radii and centers, the fit
features, and the affine head that follows ReLU. The hidden matrix is

\[
 W(a)=\sum_i a_i\,u_i v_i^\top ,
\]

where \(u_i,v_i\) are the routed cell masses. The preactivation \(z=W(a)x\)
is affine in the amplitude vector. For an example with label \(y\), the
margin for class \(c\) is \(h_c^\top[z]_+ + b_c-b_y\), with
\(h_c=H_c-H_y\) for head rows \(H_c,H_y\). Write
\(h_+=\max(h,0)\), \(h_-=\min(h,0)\), and
\(G_0=\operatorname{diag}(1[z_0>0])\) at the starting preactivation. Then

\[
 h^\top[z]_+ \ \le\ h_+^\top[z]_+ + h_-^\top G_0 z .
\]

Indeed, \([z]_+\ge G_0z\) elementwise, and multiplying each coordinate
by \(h_-\le0\) reverses its inequality. Taking log-sum-exp of the upper
margins gives a convex upper bound on hard-label CE. It is exact at the
anchor and on unchanged ReLU gates. With a fixed amplitude sign and
physical radius \(R_i\), the legal magnitude interval follows from
\(L(a_i)\le R_i\) and the kernel's amplitude cap. A Frobenius ball
\(\|W(a)-W(a_0)\|_F\le\delta\) also defines a convex set.

The offline reference uses fit-only line searches in this set. It
searches FP32 \(q\) words under the proposed amplitudes and retains the
original rows wherever it cannot exactly recover the encoded radius.
It checks the repaired physical motion and fit CE through the layer's
selected forward, returning detached rows only. This rejection step
can retain the original parameter state.

## Use with a trained layer

```python
import torch

from benchmarks.training.rational_amplitude_ce_refit import refit_amplitudes

# The frozen classifier has the form head(relu(cst(features))).
# fit_features and fit_labels come from training data.
result = refit_amplitudes(
    cst, head, fit_features, fit_labels, motion_cap=physical_radius
)
with torch.no_grad():
    cst.atoms.p.copy_(result.rows)
```

Evaluate the proposal on a separate split. The reference materializes a dense matrix for motion
checks and is intended for offline benchmark work.

## Prior RTX 3090 evidence

A separate research replay used a radius-matched starting checkpoint,
2,048 training fit examples, a frozen stem and head, and six warmup
plus six refinement iterations. It evaluated the repaired amplitudes
in the native forward with the original CST checkpoint as the reference.
Each table row averages three seeds (67, 71, and 73).

| Dataset and hidden width | Official test CE, original → refit | Test accuracy, original → refit |
| --- | ---: | ---: |
| Fashion-MNIST 512 | .48192 → .42683 | 83.95% → 84.96% |
| Fashion-MNIST 1024 | .49073 → .43605 | 83.95% → 85.31% |
| MNIST 512 | .33546 → .22988 | 92.06% → 94.72% |
| MNIST 1024 | .37635 → .26393 | 91.82% → 94.58% |
| Aggregate | .42112 → .33917 | 87.95% → 89.89% |

All 12 improved on both metrics. These historical results belong to
the paired research harness with its own warm start and controls.
The standalone reference above has CPU contract tests. Its full
replay on these checkpoints and training-time application remain open.
The equality and fit-only checks do not imply held improvement.

Historical harness SHA-256 `b52fb39f430e5769648bb5239099eeb74de8029f0e3fb5eea38594d918868b4c`.
Evidence archive `native-margin-majorizer-evidence.tar.gz`, SHA-256 `0b21c8c9747723c37c520dcec1333208c9ac4e1223ec6ada955e157d1bf91a2d`.
