"""Per-table movement penalty and atom-local transport for Split Fourier."""

import math

import torch

from ..kernels.split_fourier import _axis
from .fourier_metric import bias_correction
from .fourier_power import diagonal


def previous_rms(point, state, group, options):
    """Freeze the predictable Adam denominator before the native moment step."""
    if not options.movement_penalty or "exp_avg_sq" not in state:
        return None
    correction = bias_correction(group["betas"][1], state["step"], point)
    return (state["exp_avg_sq"] / correction).sqrt()


def propose(point, old, state, group, options, widths, rms):
    """Replace the task displacement, leaving moment accumulation to PyTorch."""
    if not options.movement_penalty and options.direction == "momentum":
        return
    d = diagonal(old, *widths)
    lr = group["lr"]
    if "betas" in group:
        b1, b2 = group["betas"]
        m = state["exp_avg"] / bias_correction(b1, state["step"], point)
        if rms is None:
            correction = bias_correction(b2, state["step"], point)
            rms = (state["exp_avg_sq"] / correction).sqrt()
    else:
        m = point.grad
        rms = state["square_avg"].sqrt()

    h = rms + group["eps"] + lr * options.movement_penalty * d
    update = m / h
    if options.direction == "gradient":
        current = point.grad / h
        budget = (d * update.square()).sum()
        energy = (d * current.square()).sum()
        scale = (budget / torch.where(energy > 0, energy, 1.0)).sqrt()
        update = current * torch.where(energy > 0, scale, 0.0)
    point.copy_(old - lr * update)


def decay_amplitude(point, old, group):
    point[:, 0].add_(old[:, 0], alpha=-group["lr"] * group["amplitude_weight_decay"])


def _overlap(new, old, width):
    """Axis cross-Gram, divided columnwise by the old squared tangent lengths."""
    freq, band, _, _ = _axis(width, old.device, old.dtype)
    phase = (new[:, :1] - old[:, :1]) * freq
    c, s = phase.cos(), phase.sin()

    def basis(z):
        angle = z[:, 1:2]
        a, b = angle.cos(), angle.sin()
        value = a + band * b
        return value, freq * value, band * a - b

    # Parseval on half-bin frequencies. Only the center derivative shifts
    # phase by pi/2, giving opposite signs on the two cross terms.
    left, right = basis(new), basis(old)
    phases = ((c, s, c), (-s, c, -s), (c, s, c))
    gram = torch.stack(
        [
            (x * y * phases[i][j]).mean(-1)
            for i, x in enumerate(left)
            for j, y in enumerate(right)
        ],
        dim=1,
    ).view(-1, 3, 3)
    gram[:, :, 1].div_(right[1].square().mean(-1, keepdim=True))
    return gram


def _transfer(new, old, widths, rho):
    # Each coordinate differentiates at most one of the two tensor factors.
    left = _overlap(new[:, 1:3], old[:, 1:3], widths[0])
    right = _overlap(new[:, 3:5], old[:, 3:5], widths[1])
    # Rows and columns are partitioned as (amplitude, output) | input.
    upper = torch.cat(
        (left * right[:, :1, :1], left[:, :, :1] * right[:, :1, 1:]), dim=2
    )
    lower = torch.cat(
        (left[:, :1, :] * right[:, 1:, :1], left[:, :1, :1] * right[:, 1:, 1:]), dim=2
    )
    t = torch.cat((upper, lower), dim=1)

    # J_new.T @ pinv(J_old).T with guards for disappearing atoms.
    a, b = old[:, 0], new[:, 0]
    active = a.abs() > 1e-4 * rho
    safe = torch.where(active, a, 1.0)
    ratio = torch.where(active, b / safe, 0.0).clamp(-2, 2)
    inv = torch.where(a.abs() > 1e-2 * rho, safe.reciprocal(), 0.0)
    t[:, 0, 1:].mul_(inv[:, None])
    t[:, 1:, 0].mul_(b[:, None])
    t[:, 1:, 1:].mul_(ratio[:, None, None])
    return t


def transport(point, old, state, options, widths):
    """Move history once after committing the step. No persistent Jacobians."""
    if not (options.transport_first or options.transport_second):
        return
    rho = math.sqrt(widths[0] / (3 * len(old)))
    # Bound spectral temporaries while avoiding tiny chunks for narrow grids.
    chunk = max(1, 65536 // max(widths))
    with torch.autocast(device_type=point.device.type, enabled=False):
        for start in range(0, len(old), chunk):
            rows = slice(start, start + chunk)
            t = _transfer(point[rows], old[rows], widths, rho)
            if options.transport_first:
                m = state["exp_avg"][rows]
                m.copy_((t * m[:, None, :]).sum(-1))
            if options.transport_second:
                # diag(T diag(v) T.T), discarding inter-coordinate covariance.
                v = state["exp_avg_sq" if "exp_avg_sq" in state else "square_avg"][rows]
                v.copy_((t.square() * v[:, None, :]).sum(-1))
