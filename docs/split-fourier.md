# Why Power changes the direction of a Split Fourier step

**English** | [日本語](split-fourier.ja.md) | [Usage](training-examples.md#split-fourier-projections-and-optional-qk-correction)

The kernel and the optimizer are independent choices. A rectangular Split Fourier layer works with ordinary Adam. The optional Power rule applies to two matching square projections. Its coefficient is shared across one Q/K pair. Other layers keep their own optimizer.

## What determines the mixture?

Each atom has a signed amplitude and one center and shape angle per axis. Its two Fourier factors have unit norm for every center and angle. For a width $n$ projection, let $\epsilon_i$ be independent fair signs. Expanding the square gives

$$
E_X=\frac{1}{n}\mathbb E_\epsilon
\left\|\sum_i\epsilon_i a_{Xi} u_{Xi}v_{Xi}^{\top}\right\|_F^2
=\frac{1}{n}\sum_i a_{Xi}^2,\qquad P=E_Q E_K .
$$

The sign average removes cross terms without sampling in code. For unit-covariance, zero-mean inputs it measures mean squared output per channel under that sign average. A trained projection can have constructive or destructive interference. If the projected query and key are independent, centered and have covariances $E_Q I$ and $E_K I$, the variance of their dot product divided by the square root of head width is $P$. These assumptions motivate the rule. Real attention may violate them.

## How much history reaches the step?

For both tables together, take the Adam proposal $p$ and the proposal $r$ obtained by substituting the current gradient for the bias-corrected first moment. Keep the same learning rate and current second-moment denominator. Let $D$ be the diagonal of the Gram matrix of the Q/K weight Jacobian at the old parameters. Use the lengths $L=\|p\|_D$, $R=\|r\|_D$ and the unit directions $u=p/L$, $v=r/R$. Assume nonzero lengths throughout the derivation. The solution of the [weighted direction problem](research-history/split-fourier-qk-20261223.md) is

$$
d=L\frac{u+Pv}{\|u+Pv\|_D},\qquad
u+Pv=\frac1L\left(p+P\frac{L}{R}r\right).
$$

Assume both tables are on step $t$ with constant betas. Let $h$ use the previous bias-corrected first moment and today's denominator. Adam gives $p=b h+(1-b)r$. Substitution shows that the direction of $d$ is the direction of $\lambda h+(1-\lambda)r$ with

$$
b=\frac{\beta_1(1-\beta_1^{t-1})}{1-\beta_1^t},\qquad
\boxed{\lambda=\frac{b}{1+P L/R}} .
$$

For example, $b=0.9$, $P=5$ and $R/L=5$ give $\lambda=0.45$. The preconditioned history still has substantial weight even though the current unit direction has coefficient $5/6$ in the normalized-direction mixture. These coefficients refer to different vectors. Adam stores its ordinary moments. Power only changes how they are used for this step. On the first step $p=r$ in real arithmetic. With one missing gradient the active table takes an ordinary Adam step.

## When does Power beat Adam locally?

Take an evaluation gradient $g$ at the current parameters, holding other layers fixed. Write $s_u=-g^\top u$, $s_v=-g^\top v$, $c=u^\top Dv$ and $Z=\sqrt{1+2Pc+P^2}$. The difference in first-order loss predictions for Power and Adam is

$$
g^\top(d-p)=-\frac{LP}{Z}\left(s_v-s_u\frac{2c+P}{1+Z}\right).
$$

For positive $P$ the bracket must be positive for a strict first-order improvement. The common length separates a change of direction from the risk of a large raw current step. Curvature, other layers and subsequent updates can change the ranking. The evaluation gradient appears only in this comparison. Training uses no validation data. Neither this condition nor the variance calculation establishes that $P$ is the optimal coefficient for future loss.

See the [six-seed training comparison](research-history/split-fourier-qk-20261223.md) and [current-only direction experiments](research-history/split-fourier-current-20261223.md). The latter option uses a different length metric. The Power correction needs linear work and temporary storage in the atom count. Factor computation and activations also depend on width and batch size.

## Reference implementation check

The Power bias correction uses the stable expression $1-\beta^t=-\operatorname{expm1}(t\log\beta)$ for $0<\beta<1$. The checks include $\beta_2=1-10^{-9}$, for which direct exponentiation in the counter's float32 dtype can give a zero correction. Thirty CPU and CUDA cases passed together. The full local CPU suite passed 2,246 cases and skipped 2,650.

On an A100 80 GB PCIe MIG 3g.40gb with torch 2.6.0+cu126, CUDA 12.6 and TF32 off, all 12 cases matched four eager updates under CUDA Graph replay. One timing run per case used 100 complete Q/K steps after warm-up, 24 × 64 tokens, four heads, learning rate 0.01 and seven atoms per unit of width for each Split projection. At width 128, PyTorch allocator peaks include graph capture. FFT workspaces and factors make the peak larger than Dense in this reference path.

| Width 128 | ms/step | Allocated MiB | Reserved MiB |
|---|---:|---:|---:|
| Dense Adam | 0.393 | 27.24 | 52 |
| Split Adam | 1.572 | 71.15 | 98 |
| Split Power | 1.695 | 71.15 | 96 |
| Split Current | 1.646 | 71.15 | 96 |

~~~bash
export PYTHONPATH=src:.
python -m pytest -q tests/test_split_fourier.py
python -m benchmarks.training.split_fourier_qk
~~~

~~~text
331e55ff1bc281873e240298807d1574683c13a4  source
srv11/cst-lab/split-power-pr-ghtB5CJK
84c64db47502e092a87901aa4ae6dcc9f5542492afb836f7ba580bf8ad59b2ae  snapshot.tar.gz
f539d1b8268194a88bb0600c67cb8bdf1c31bee317ae7e8521cf2d67b6386864  gpu.jsonl
2a516fe9b3c967ac98b2ae52c5fa2472c8850db2d51bc91ab0d1810f239d6402  checks.txt
~~~
