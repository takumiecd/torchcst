# Current gradient at Adam's step length for Split Fourier Q/K

**English** | [日本語](split-fourier-current-20261223.ja.md)

Use `SplitFourierAdam([(q, k)], lr=0.01, direction="current")`. The two
tables in each pair share one scalar length constraint. Every atom coordinate
is active from the first update. Unknown direction names and mismatched
checkpoint directions raise an error. Older states without the field imply
[power](split-fourier-qk-20261223.md), which remains available by default.

## What is optimal

Concatenate the two parameter gradients into $g$. Update the ordinary Adam
moments and apply the bias corrections using each table's counter. Use the
Adam denominator to measure length and its proposed step $p$ to choose a
radius. This radius is a modeling choice.

$$
M=\operatorname{diag}(\sqrt{\hat v}+\epsilon),\quad
p=-\eta M^{-1}\hat m,\quad
\rho=\|p\|_M=\eta\sqrt{\hat m^\top M^{-1}\hat m}.
$$

$$
\underset{\|d\|_M\le\rho}{\operatorname{minimize}}\ g^\top d
\quad\Longrightarrow\quad
d=-\eta\frac{\|\hat m\|_{M^{-1}}}{\|g\|_{M^{-1}}} M^{-1}g .
$$

For a nonzero gradient, Cauchy–Schwarz applied to $M^{-1/2}g$ and $M^{1/2}d$
gives the solution. The linear gain over the Adam proposal is

$$
g^\top p-g^\top d
=\eta\left(\|g\|_{M^{-1}}\|\hat m\|_{M^{-1}}-g^\top M^{-1}\hat m\right)\ge 0 .
$$

Positive collinearity gives exactly the Adam update in real arithmetic.
The gap only compares two predictions for the current batch. It cannot
order the nonlinear losses after the step, other batches or future training.
The factor uses both moments but retains no first-moment direction. No power
coefficient, schedule or Jacobian is needed.

A zero joint gradient leaves the linear objective flat. We take the zero
step. A zero joint first moment sets the radius to zero. The moments and
counters still advance for available gradients. If one gradient is missing,
only the other table takes an ordinary Adam step. The retained state is
$10A$ moment values and a counter per $5A$-parameter projection. Additional
work and temporary space in this correction are $O(A)$. This accounting
excludes the forward and backward work of the model.

## Matched training

WikiText-103 raw v1 byte decoder, 128 channels, 4 heads, 1 block, 896 atoms per projection.
Each seed uses the same effective initial weights and data order across all four methods.
Use 24 × 64 targets per update, Adam at 0.003 for shared parameters, 0.01 for
Split Q/K, 0.0015 for Dense Q/K. Six seeds (846007–846012), 30,720 updates
each. The power, Split Adam and Dense controls come from earlier runs. The primary
metric is natural-log loss per byte on the first 131,072 validation targets
at the last step. Secondary comparisons average the last four evaluations on
that prefix and score 1,015,808 separate validation targets at the last step.
The training sample may overlap the training batches. No test data was used.

| Metric / step | Dense | Split Adam | Power | Current | Wins vs power | Wins vs Dense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 2.842998 | 2.846163 | 2.844553 | 2.833831 | 6/6 | 6/6 |
| 512 | 2.186188 | 2.212673 | 2.201502 | 2.367294 | 0/6 | 0/6 |
| 1024 | 1.955397 | 1.969606 | 1.958272 | 2.017199 | 0/6 | 0/6 |
| 1920 | 1.848742 | 1.861812 | 1.851258 | 1.867917 | 0/6 | 0/6 |
| 7680 | 1.715173 | 1.722550 | 1.717216 | 1.722301 | 1/6 | 1/6 |
| 15360 | 1.675095 | 1.676218 | 1.674329 | 1.678803 | 0/6 | 1/6 |
| 23040 | 1.654373 | 1.654185 | 1.652918 | 1.657822 | 0/6 | 2/6 |
| 30720 | 1.638635 | 1.642821 | 1.638063 | 1.640074 | 1/6 | 2/6 |
| Last four | 1.643739 | 1.646826 | 1.642457 | 1.645899 | 1/6 | 2/6 |
| Disjoint | 1.624207 | 1.631061 | 1.628058 | 1.626141 | 5/6 | 2/6 |
| Sampled train | 1.622508 | 1.629828 | 1.625266 | 1.624262 | 5/6 | 2/6 |

Lower is better. Current wins are paired by seed. The final gap to power
was +0.002012 on the primary prefix, +0.003442 averaged over the last four
evaluations and −0.001918 on the other section. Leaving out any one seed
preserved all three signs. Current beat plain Split Adam on both final means.
Dense had a lower mean than current on both sections. This single configuration
does not justify a general ranking or changing the default.

## Why did the new rule lag at 512 steps?

We crossed the final length metric (D or M) with the direction on the same
six seeds after observing the lag. D is the diagonal of the local weight
Jacobian Gram matrix. M is the Adam denominator above. Both current
variants use the same preconditioned gradient direction at a fixed state.
Both power variants mix directions using the original D normalization.
Only the final rescaling changes within a direction.

| Step | Power / D | Power / M | Current / D | Current / M |
| --- | ---: | ---: | ---: | ---: |
| 16 | 2.844553 | 2.844517 | 2.834867 | 2.833831 |
| 128 | 2.469142 | 2.469150 | 2.471111 | 2.471238 |
| 256 | 2.431001 | 2.431008 | 2.434900 | 2.435157 |
| 384 | 2.372424 | 2.372963 | 2.406967 | 2.407404 |
| 512 | 2.201502 | 2.202849 | 2.364868 | 2.367294 |
| 768 | 2.035503 | 2.036357 | 2.137819 | 2.144050 |
| 1024 | 1.958272 | 1.959083 | 2.014185 | 2.017199 |

At 512 updates the current direction cost 0.163367 with D and 0.164445
with M relative to the power direction. Switching from D to M cost 0.001347
with power and 0.002426 with current. All six runs favored the power
direction under either metric at 384, 512, 768 and 1,024 steps. At 16 steps
the ordering was reversed. This points to the contribution of the past
direction during early training. It does not identify a unique blending
rule or establish how the two crossed controls would train to 30,720.

## One-step validation changes

At steps 7,680 and 30,720, restore the same snapshot before each of
16 training batches per seed. Move only Q/K and measure the mean loss
change on the validation prefix. Negative means improvement.
`split` denotes ordinary Adam on the Split tables and `metric` denotes
Current / M. The final column is the ratio of the two current-gradient
step lengths evaluated in D. The 16 draws share a snapshot and are
averaged within each of the six seeds.

| Trained with | Step | Adam | Power | Current / D | Current / M | M / D length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| power | 7680 | 0.001053 | -0.001061 | -0.001284 | -0.001293 | 0.916 |
| power | 30720 | 0.000670 | -0.000840 | -0.000865 | -0.000848 | 0.944 |
| split | 7680 | -0.000459 | -0.002414 | -0.002457 | -0.002332 | 0.946 |
| split | 30720 | -0.000280 | -0.001124 | -0.001125 | -0.001102 | 0.982 |
| metric | 7680 | 0.001472 | -0.000224 | -0.001053 | -0.001215 | 0.890 |
| metric | 30720 | 0.000967 | -0.000660 | -0.000760 | -0.000774 | 0.925 |

Across the 576 draws, the linear prediction for Current / M was always at
least as favorable as Adam within 1e-6. The largest relative discrepancy
in measured M length was 9.42e-5 or less, including float32 subtraction
of realized steps. Replaying the controls reproduced all 4,608 shared
measurements exactly. Current / M beat Adam on all 36 paired seed averages
for one-step validation change. Its comparison with power depended on the
starting state. These tests are conditional on late snapshots and Q/K-only
moves. They cannot establish that the first-moment direction is dispensable
during the full training trajectory.

## Runtime checks

The CPU suite passed 2,244 tests with 2,650 skips. On the A100, all 26
Split Fourier tests passed. Tests include two independent pairs, a dense
linear solve on tiny problems, the norm and linear gain identities,
zero and reversed gradients, missing gradients, Adam state equality
and checkpoint guards. The README example ran from a separately installed wheel.
All six final research checkpoints were packed into the public runtime and
scored on the validation prefix. The loss, Q/K gradients, moments and
parameters after one further matched step agreed exactly. This verifies
a migration and one step, not bitwise equality of two 30,720-step runs.

The language-model runs averaged 2.403 ms per update with peak allocated
memory of 310.8 MiB and reserved memory of 450 MiB. The archived Dense run used 286.4 MiB allocated and 370 MiB reserved. The separate Q/K
benchmark below used four heads, 7 times the width in atoms per projection,
24 × 64 tokens, learning rate 0.01 and 100 timed complete updates per cell
after warm-up. All 12 CUDA Graph cases reproduced four eager updates exactly.
Allocator peaks include capture and exclude non-PyTorch allocations.
Timings are single observations. The smaller optimizer state does not
imply a smaller peak for this implementation.

| Method | Width | ms | Allocated MiB | Reserved MiB |
| --- | ---: | ---: | ---: | ---: |
| dense | 64 | 0.321 | 25.05 | 48.00 |
| plain | 64 | 0.892 | 43.37 | 70.00 |
| power | 64 | 1.017 | 43.37 | 68.00 |
| current | 64 | 0.963 | 43.37 | 68.00 |
| dense | 128 | 0.393 | 27.24 | 52.00 |
| plain | 128 | 1.568 | 71.15 | 98.00 |
| power | 128 | 1.695 | 71.15 | 96.00 |
| current | 128 | 1.642 | 71.15 | 96.00 |
| dense | 256 | 0.622 | 47.41 | 66.00 |
| plain | 256 | 4.019 | 141.63 | 190.00 |
| power | 256 | 4.138 | 141.63 | 190.00 |
| current | 256 | 4.079 | 141.63 | 190.00 |

~~~bash
python -m tools.kernel_dev test --suite cpu
python -m pytest -q tests/test_split_fourier.py
python -m benchmarks.training.split_fourier_qk
~~~

~~~text
05c1ddb03a883ceb45ee010cd39c04d56f2e3522  runtime base
9807f09129dbec5551e43e43041c546961bb2e9e  research base
d81e725583aea3756030e982f62d609960b47d8b  training runtime tree
11b4860360863614a1bc1674a4a0f5b211136c37  training research tree
srv11/cst-lab/cst-adam-metric-7R7fcgZq
benchmarks/training/evidence/cst-adam-metric-7R7fcgZq
8ecdd78ab4cf7461d5d0b651588c7727cc20ecff3e3ec291a95df0a2899e154d  experiment.tar.gz
8675c344c2e3064182f99c791eb46cc69859867df82b42e9a12dc27dcd5590b1  checks.tar.gz
b836c25531f9c65518f57f9600e86791dbd87ec571fa73f6691b0626f15a7882  orthogonal_fourier_metric_early.py
5e47a81d8c2f9ffb2b74f5152f6ee6c6633001e0aecafed48654106a95b746be  report.json
35c68587185dff6c8710ff7f9c139933f514c8cc91325d0e11e067eeee13c023  audit.json
37b8001cb3a3e5b725b8878199d6b241ae9bef82cc5d79670bae344072212a43  parity.jsonl
c572bedd2ed05b3d316d49b228ff1e59593d1b480d04285b59119d97545de1f3  directions.jsonl
41df6f804ac87ea13e1a4ce40f5fb133049516a3c7eca0ce24c9a98e6d096636  early.jsonl
c141957e6c1e02b0dc362af3e06707d865e87d8227d07b8d0d2f90e20296978f  gpu.jsonl
~~~
