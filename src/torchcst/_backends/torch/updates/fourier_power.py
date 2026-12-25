"""Power correction of an Adam proposal on one pair of Split Fourier tables."""

import torch

from .fourier_metric import bias_correction


def diagonal(p, n, n_in=None):
    # Signed second frequency moment / unsigned moment for the two half bands.
    coef = -0.75 * n * n / (n * n - 1)
    m = n if n_in is None else n_in
    coef_in = -0.75 * m * m / (m * m - 1)
    a2 = p[:, 0].square()
    out, inp = p[:, 2], p[:, 4]
    return torch.stack(
        (
            torch.ones_like(a2),
            a2 * (1 + coef * (2 * out).sin()),
            a2,
            a2 * (1 + coef_in * (2 * inp).sin()),
            a2,
        ),
        dim=1,
    )


def _energy(d, x):
    return (d * x.square()).sum()


def correct_pair(group, history, old):
    """Adam has updated its parameters and moments. Change only the displacement."""
    n = group["fourier_width"]
    q, k = group["params"]
    tau = (old[0][:, 0].square().sum() / n) * (old[1][:, 0].square().sum() / n)

    def instant(p):
        state = history[p]
        scale = bias_correction(group["betas"][1], state["step"], p).sqrt()
        return (
            -group["lr"]
            * scale
            * p.grad
            / (state["exp_avg_sq"].sqrt() + group["eps"] * scale)
        )

    adam = torch.stack((q - old[0], k - old[1]))
    raw = torch.stack((instant(q), instant(k)))
    d = torch.stack([diagonal(x, n) for x in old])
    budget = _energy(d, adam)
    raw_energy = _energy(d, raw)
    current = raw * (budget / torch.where(raw_energy > 0, raw_energy, 1.0)).sqrt()
    mixed = adam + tau * current
    norm2 = _energy(d, mixed)
    # A zero metric length has no defined unit direction. Keep Adam in that case.
    step = torch.where(
        norm2 > 0, mixed * (budget / torch.where(norm2 > 0, norm2, 1.0)).sqrt(), adam
    )
    q.copy_(old[0] + step[0])
    k.copy_(old[1] + step[1])
