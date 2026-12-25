"""Per-table movement penalty and atom-local transport for Split Fourier."""

import math

import torch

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
    if not options.movement_penalty:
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
    point.copy_(old - lr * update)


def decay_amplitude(point, old, group):
    point[:, 0].add_(old[:, 0], alpha=-group["lr"] * group["amplitude_weight_decay"])


def _sinc_d012(x):
    """Compute sinc(x) = sin(x)/x and its first two derivatives in FP64."""
    small = x.abs() < 0.25
    x2 = x * x
    s0_t = 1.0 + x2 * (
        -1.0 / 6.0
        + x2
        * (
            1.0 / 120.0
            + x2
            * (
                -1.0 / 5040.0
                + x2
                * (
                    1.0 / 362880.0
                    + x2
                    * (
                        -1.0 / 39916800.0
                        + x2 * (1.0 / 6227020800.0 - x2 / 1307674368000.0)
                    )
                )
            )
        )
    )
    s1_t = x * (
        -1.0 / 3.0
        + x2
        * (
            1.0 / 30.0
            + x2
            * (
                -1.0 / 840.0
                + x2
                * (
                    1.0 / 45360.0
                    + x2
                    * (
                        -1.0 / 3991680.0
                        + x2 * (1.0 / 518918400.0 - x2 / 93405312000.0)
                    )
                )
            )
        )
    )
    s2_t = -1.0 / 3.0 + x2 * (
        1.0 / 10.0
        + x2
        * (
            -1.0 / 168.0
            + x2
            * (
                1.0 / 6480.0
                + x2
                * (
                    -1.0 / 443520.0
                    + x2 * (1.0 / 47174400.0 - x2 / 7185024000.0)
                )
            )
        )
    )
    safe = torch.where(small, torch.ones_like(x), x)
    r = safe.reciprocal()
    s0_b = safe.sin() * r
    s1_b = (safe.cos() - s0_b) * r
    s2_b = -s0_b - 2.0 * s1_b * r
    return (
        torch.where(small, s0_t, s0_b),
        torch.where(small, s1_t, s1_b),
        torch.where(small, s2_t, s2_b),
    )


def _overlap(new, old, width):
    """Exact O(1) closed-form axis cross-Gram, divided by old squared tangent lengths."""
    m = width // 4
    speed = math.pi * math.sqrt((1.0 - width**-2) / 3.0)
    alpha = (math.pi / width) / speed

    theta = (new[:, 0].to(torch.float64) - old[:, 0].to(torch.float64)) * alpha
    q = torch.round(theta / math.pi)
    tr = theta - q * math.pi
    sig = 1.0 - 2.0 * (q - 2.0 * torch.floor(q * 0.5))

    mtr = m * tr
    a0, a1_s, a2_s = _sinc_d012(mtr)
    b0, b1, b2 = _sinc_d012(tr)
    a1 = m * a1_s
    m2 = float(m * m)
    a2 = m2 * a2_s

    inv_b0 = b0.reciprocal()
    u0 = a0 * inv_b0
    u1 = (a1 - u0 * b1) * inv_b0
    u2 = (a2 - 2.0 * u1 * b1 - u0 * b2) * inv_b0

    sm, cm = mtr.sin(), mtr.cos()
    c3m = cm * (4.0 * cm * cm - 3.0)
    s3m = sm * (3.0 - 4.0 * sm * sm)

    h = 0.5 * sig
    c0_p = h * cm * u0
    c0_m = h * c3m * u0
    ha = h * alpha
    s1_p = ha * (m * u0 * sm - u1 * cm)
    s1_m = ha * (3.0 * m * u0 * s3m - u1 * c3m)
    ha2 = ha * alpha
    c2_p = ha2 * ((m2 * u0 - u2) * cm + 2.0 * m * u1 * sm)
    c2_m = ha2 * ((9.0 * m2 * u0 - u2) * c3m + 6.0 * m * u1 * s3m)

    sn = new[:, 1].to(torch.float64)
    so = old[:, 1].to(torch.float64)
    an, bn = sn.cos(), sn.sin()
    ao, bo = so.cos(), so.sin()
    vn_p, vn_m = an + bn, an - bn
    dn_p, dn_m = vn_m, -vn_p
    vo_p, vo_m = ao + bo, ao - bo
    do_p, do_m = vo_m, -vo_p

    coef = -0.75 * width * width / (width * width - 1.0)
    inv_den = (1.0 + coef * (2.0 * bo * ao)).reciprocal()

    vv_s1 = vn_p * vo_p * s1_p + vn_m * vo_m * s1_m
    g00 = vn_p * vo_p * c0_p + vn_m * vo_m * c0_m
    g01 = vv_s1 * inv_den
    g02 = vn_p * do_p * c0_p + vn_m * do_m * c0_m
    g10 = -vv_s1
    g11 = (vn_p * vo_p * c2_p + vn_m * vo_m * c2_m) * inv_den
    g12 = -(vn_p * do_p * s1_p + vn_m * do_m * s1_m)
    g20 = dn_p * vo_p * c0_p + dn_m * vo_m * c0_m
    g21 = (dn_p * vo_p * s1_p + dn_m * vo_m * s1_m) * inv_den
    g22 = dn_p * do_p * c0_p + dn_m * do_m * c0_m

    return (
        torch.stack((g00, g01, g02, g10, g11, g12, g20, g21, g22), dim=1)
        .view(-1, 3, 3)
        .to(old.dtype)
    )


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
    # _overlap is O(1) per atom with no [chunk, n/2] spectral tensors.
    chunk = 65536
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
