"""Minimize the instantaneous linear loss at the paired Adam step's metric radius."""

import math

import torch


def bias_correction(beta, step, param):
    """Compute 1 - beta**step even when beta rounds to one in the step dtype."""
    if beta == 0:
        return param.new_ones(())
    return -torch.expm1(
        step.to(device=param.device, dtype=param.dtype) * math.log(beta)
    )


def correct_metric(group, history, old):
    """Use post-Adam moments and the same inverse RMS for both dual norms."""
    beta1, beta2 = group["betas"]
    proposals = []
    for p in group["params"]:
        state = history[p]
        step = state["step"]
        m = state["exp_avg"] / bias_correction(beta1, step, p)
        v = state["exp_avg_sq"] / bias_correction(beta2, step, p)
        inv = (v.sqrt() + group["eps"]).reciprocal()
        current = p.grad * inv
        proposals.append((current, (current * p.grad).sum(), (m * inv * m).sum()))

    # One radius for the whole pair. A zero gradient has no direction.
    g2 = sum(x[1] for x in proposals)
    m2 = sum(x[2] for x in proposals)
    scale = group["lr"] * m2.sqrt() / torch.where(g2 > 0, g2.sqrt(), 1.0)
    for p, start, (current, _, _) in zip(group["params"], old, proposals, strict=True):
        p.copy_(start - scale * current)
