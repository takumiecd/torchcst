# Split Fourier Q/K and the optional power update

**English** | [日本語](split-fourier-qk-20261223.ja.md)

## What the layer represents

An atom stores a signed amplitude and separate output and input centers and shape angles. The default initialization places distinct atoms on balanced pairs of grid points with zero angles and amplitudes of either sign with magnitude $\sqrt{n_\text{out}/(3A)}$. Each axis uses its own length $n$. The half-bin Fourier sum is

$$
w_k=(2k+1)\pi/n,\quad h_n=\pi\sqrt{(1-n^{-2})/3},\quad
f_j(c,s)=\frac{2}{n}\sum_{k=0}^{n/2-1}
(\cos s+b_k\sin s)\cos[w_k(c/h_n-j)].
$$

$$
W=\sum_i a_i f(c_{o,i},s_{o,i}) f(c_{\mathrm{in},i},s_{\mathrm{in},i})^\top,\qquad
b_k=\begin{cases}1&k<n/4\\-1&k\ge n/4.\end{cases}
$$

Each factor has unit norm. At zero angle and $c=h_n j$ it selects site $j$. The reference evaluates it by FFT. The default factored path keeps the amplitude on the intermediate activations. It does not store a dense weight or dense optimizer state. FFT work and factor storage can grow with both atom count and width.

## What power changes

For one pair of square projections of width $n$, concatenate the two atom tables. $D$ holds the diagonal of the Gram matrix of their weight Jacobian. The squared length is $x^\top D x$. It omits interactions across atoms and becomes singular in the center and angle coordinates at zero amplitude. The following equations assume nonzero lengths.

$$
h(s)=1-\frac{3n^2}{4(n^2-1)}\sin(2s),\quad
D_i=\operatorname{diag}\big(1,a_i^2h(s_o),a_i^2,a_i^2h(s_{\rm in}),a_i^2\big).
$$

$$
p=-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon},\quad
r=-\eta\frac{g_t}{\sqrt{\widehat v_t}+\epsilon},\qquad
P=\|p\|_D,\quad R=\|r\|_D,\quad
u=p/P,\quad v=r/R.
$$

$$
\tau=\frac{\|a_Q\|_2^2}{n}\frac{\|a_K\|_2^2}{n},\qquad
y^*=\arg\min_{\|y\|_D=1}
\left(\|y-u\|_D^2+\tau\|y-v\|_D^2\right),\qquad
\Delta\theta=P\frac{u+\tau v}{\|u+\tau v\|_D}.
$$

Expanding the objective leaves a constant minus $2y^\top D(u+\tau v)$. Cauchy–Schwarz gives the normalized sum. The Adam proposal supplies the length. Its moments and counters remain intact. The implementation uses the realized Adam displacement and falls back to that proposal for a zero mixed length. The retained state per projection has $5A$ parameters and $10A$ moment entries plus a counter. Both the extra arithmetic and temporary space in the correction scale linearly in $A$.

The coefficient $\tau$ is a heuristic. Under isotropic unit-variance inputs, negligible cross-atom terms and independent homogeneous query and key channels, it estimates the variance of a scaled attention score. Each factor estimates mean channel power because the atom factors have unit norm. This motivates a scale for the blend. It does not establish the optimal weight for future loss. At initialization $\tau=1/9$. The coefficient $\tau/(1+\tau)$ refers to normalized proposals. In the unnormalized expansion the coefficient on the previous bias-corrected mean, with the current denominator and before final rescaling, is $\beta_1(1-\beta_1^{t-1})/[(1-\beta_1^t)(1+\tau P/R)]$. Neither is a share of the loss improvement.

## Matched control on WikiText-103 raw v1

The research run used a width-128, four-head, one-block byte decoder, 896 atoms per projection, 24 sequences of length 64 and 30,720 updates. We added plain Adam to the existing study after seeing the power results. The six matched seeds 846007–846012 used the same data order, effective initial matrices and other parameters. Both Split arms used Adam at 0.01 on the Q/K tables and 0.003 elsewhere without freezing or scheduling. The 78 overlapping plain-Adam measurements through step 7,680 were reproduced exactly. The validation prefix contains 131,072 targets and the additional disjoint section contains 1,015,808. The training sample can overlap training batches. No test data was used.

| Loss (nat/byte) | Plain | Power | Plain − power | Power wins |
|---|---:|---:|---:|---:|
| val | 1.642821 | 1.638063 | +0.004759 | 5/6 |
| disjoint | 1.631061 | 1.628058 | +0.003002 | 6/6 |
| sampled_train | 1.629828 | 1.625266 | +0.004562 | 6/6 |
| val (last four) | 1.646826 | 1.642457 | +0.004369 | 5/6 |

The final prefix difference stayed positive when removing any one seed (+0.003039 to +0.006520). Dense Adam reached 1.624207 on the larger validation section. The control supports a small gain over plain Adam at this learning rate. It does not show a reliable win over Dense.

## What happens at the same state

At each saved state, take 16 separately sampled training batches, always restoring the state first. Only Q/K move, once. Compare on the same original validation prefix. The table reports mean changes in nat/byte. Negative is favorable. The length ratio is $R/P$. The five moves are Adam, the unscaled current proposal, its direction at Adam length, equal weights at Adam length, and power. The independent comparison units are the six seeds.

| Training rule | Step | R/P | Adam | Raw | Matched current | Equal | Power |
|---|---:|---:|---:|---:|---:|---:|---:|
| split | 7680 | 4.71 | −0.000459 | +0.000315 | −0.002457 | −0.001784 | −0.002414 |
| split | 30720 | 4.67 | −0.000280 | −0.001978 | −0.001125 | −0.000847 | −0.001124 |
| power | 7680 | 5.23 | +0.001053 | +0.029603 | −0.001284 | −0.000335 | −0.001061 |
| power | 30720 | 5.17 | +0.000670 | +0.010315 | −0.000865 | −0.000186 | −0.000840 |

For power-trained states at 30,720, the mean metric cosine of the previous first moment with the current direction, after applying the same present denominator and descent sign, was −0.07745. The cosine rose to +0.44685 after incorporating the present gradient into Adam and +0.99970 with power. The normalized current coefficient averaged 0.97326, while the history coefficient in the unnormalized expansion averaged 0.11180.

For both starting rules at both steps the one-step validation change favored power over Adam on all six seed averages. With power-trained states the raw update was too large on average. At plain-trained final states the raw proposal gave a larger immediate decrease. A current-only proposal at Adam length was competitive at both steps. This experiment isolates the direction under a shared step budget. It cannot identify a unique optimal mixing function or establish that a current-only rule will work for a whole training run.

## Runtime checks

We converted all twelve final Split checkpoints to the public five-column layout. For each model the original validation loss, Q/K gradients and moments matched exactly. A single update on the first training batch from each seed differed by at most 5.97e-8 per coordinate. The full trajectories used the research implementation. Long-run bitwise identity of two different parameter layouts was not tested.

On an A100 80GB PCIe MIG 3g.40gb with PyTorch 2.6.0+cu126, CUDA 12.6 and TF32 disabled, the runtime tests passed (18 including CPU cases). All nine synthetic Q/K configurations reproduced four eager updates exactly under CUDA Graph replay, including parameters, moments, counters, input gradient and loss. The CPU suite passed 2,239 tests with 2,650 skips.

One separate timing run per cell used a fixed 24 × 64 batch, four heads, a score cross-entropy and 7n atoms per projection. The controls use the same Adam rate 0.01 for timing. CUDA events measure 100 full forward, backward and optimizer updates after warmup. The allocator peaks include capture. These are PyTorch allocation statistics. There is no measurement of total process memory or end-to-end language model speed here.

| Width | Method | ms/update | Allocated MiB | Reserved MiB |
|---:|---|---:|---:|---:|
| 64 | dense | 0.322 | 25.05 | 48.0 |
| 64 | plain | 0.992 | 43.37 | 70.0 |
| 64 | power | 1.175 | 43.37 | 68.0 |
| 128 | dense | 0.444 | 27.24 | 52.0 |
| 128 | plain | 1.722 | 71.15 | 98.0 |
| 128 | power | 1.697 | 71.15 | 96.0 |
| 256 | dense | 0.614 | 47.41 | 66.0 |
| 256 | plain | 4.464 | 141.63 | 190.0 |
| 256 | power | 4.841 | 141.63 | 190.0 |

~~~bash
export PYTHONPATH="$PWD/src:$PWD"
CUDA_VISIBLE_DEVICES="" python -m tools.kernel_dev test --suite cpu
python -m pytest -q tests/test_split_fourier.py
python -m benchmarks.training.split_fourier_qk
~~~

~~~text
3342ce093a2c988c50ca73a9d554600ca75a4f8c  runtime base
6d8f3513c4e4effe51986878b8d4141c7fb95478  research base
srv11/cst-lab/cst-split-adam-6OnuE5Lm
1c230e973909395a4ee3c597e2a8bf467c346e859c2b828b34b2206867cb01b6  api1.tar.gz
f99ff4198f1fef1ca9406c352c2551a1a1bf42081bbc10a3e2e5b3c4b45d1f30  api1/gpu.jsonl
fa380ccf7fd4829e059cc06a46a2ee5408f372ad59ff24be87a98a144caeed6e  parity.jsonl
335e68efdd362903190642dcc374491b2742ccb661d851d7399a40630431c8b0  report.json
~~~
