"""Pullback Adam proposal for the signed arc, with one metric block per atom.

The two axes can have different lengths. Each axis contributes three phase
derivatives (shared amplitude, local center, local shape). No dense weight
Jacobian or pairwise atom interaction is needed.
"""

import torch

from ..kernels.balanced_arc import EPS, GAMMA, axis, center, phase, section

FLOOR = 1 / 7
RIDGE = 0.01
CAP = 0.125
DELTA = 1e-12


def _inverse_root(matrix, eye):
    # Ten trace-scaled Newton-Schulz iterations match the reference proposal.
    trace = matrix.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    y, z = matrix / trace, eye
    for _ in range(10):
        term = 1.5 * eye - 0.5 * (z @ y)
        y, z = y @ term, term @ z
    return (z + z.mT) * (0.5 / trace.sqrt())


def _jet(p, i, frame, parts):
    points, da, du = parts
    b, c, h, n, m = frame.rows

    def lift(values):
        x, y, z = values
        return x[:, i : i + 1] * c + y[:, i : i + 1] * n + z[:, i : i + 1] * m

    dx = b + center(p[:, 1 + 2 * i], frame)[1][:, None] * h
    jac = torch.stack((lift(da), dx, lift(du)), -1)
    return phase(p, i, frame, points), p[:, :1, None] * jac


def _overlap(new, old):
    """Factor inner product and the two first and mixed partials."""
    delta = new[0] - old[0]
    cos, sin = delta.cos(), delta.sin()[..., None]
    left, right = new[1], old[1]
    return (
        cos.mean(-1)[:, None, None],
        -(sin * left).mean(1)[:, :, None],
        (sin * right).mean(1)[:, None, :],
        (left.mT @ (cos[..., None] * right)) / cos.shape[-1],
    )


def _metric(jets, eye):
    grams = [j.mT @ j / j.shape[1] for _, j in jets]
    amp = 1 + sum(g[:, :1, :1] for g in grams)
    geom = _diagonal_blocks(*(g[:, 1:, 1:] for g in grams))
    return amp.rsqrt(), _inverse_root(geom + FLOOR * eye, eye)


def _diagonal_blocks(a, b):
    zero = torch.zeros_like(a)
    return torch.cat((torch.cat((a, zero), 2), torch.cat((zero, b), 2)), 1)


def _cross(new, old, eye):
    # Product rule for a * out * inp. Drop only the amplitude/geometry blocks.
    k, left, right, dot = _overlap(new[0], old[0])
    q, s, t, other = _overlap(new[1], old[1])
    aa = (
        k * q
        + (dot + left + right)[:, :1, :1] * q
        + (other + s + t)[:, :1, :1] * k
        + left[:, :1] * t[:, :, :1]
        + s[:, :1] * right[:, :, :1]
    )
    top = torch.cat((dot[:, 1:, 1:] * q, left[:, 1:] * t[:, :, 1:]), 2)
    bottom = torch.cat((s[:, 1:] * right[:, :, 1:], other[:, 1:, 1:] * k), 2)
    return aa, torch.cat((top, bottom), 1) + FLOOR * eye


def _correct(p, step, grad, parts, mode):
    """Bound the extra physical movement per atom, leaving centers untouched."""
    _, da, du = parts
    a, u = p[:, :1], p[:, 2::2]
    b2 = 1 + a.square() * sum(v.square() for v in da).sum(1, keepdim=True)
    h2 = a.square() * sum(v.square() for v in du)
    d2 = a.square() + EPS**2
    d = d2.sqrt()
    raw = -GAMMA * (a / d) * u / (d2 + u.square() + GAMMA * d)
    ratio = (h2 * raw.square()).sum(1, keepdim=True) / b2
    r = (1 + ratio / CAP**2).rsqrt() * raw
    rho2 = (h2 * r.square()).sum(1, keepdim=True) / b2
    x, amp = grad[:, :1], step[:, :1]
    v = (r * grad[:, 2::2]).sum(1, keepdim=True)
    y = (r * h2 * step[:, 2::2]).sum(1, keepdim=True) / b2
    cross, quad = x * y + v * amp, v * y - rho2 * x * amp
    if mode == "smooth":
        z = cross.square() + quad.square() + DELTA**2
        inv = (z + rho2 * cross.square()).rsqrt()
        t = cross * inv
        odd, even = t * (z.sqrt() * inv), t.square()
    elif mode == "pair":
        odd = (1 - rho2).sqrt() * cross * (cross.square() + DELTA**2).rsqrt()
        even = quad * (quad.square() + DELTA**2).rsqrt()
    else:
        raise ValueError("unsupported cooperation mode")
    correction = torch.zeros_like(step)
    correction[:, :1] = odd * y - even * rho2 * amp
    correction[:, 2::2] = r * (odd * amp + even * y)
    return correction


def propose(p, grad, sizes, state, *, lr, betas, cooperation):
    """Update history at the pre-step frame, returning the new atom parameters."""
    if not state:
        count = len(p)
        state.update(
            step=0,
            previous=torch.zeros_like(p),
            ma=p.new_zeros(count, 1, 1),
            mz=p.new_zeros(count, 4, 1),
            va=p.new_zeros(count, 1, 1),
            vz=p.new_zeros(count, 4, 4),
        )
    previous = state["previous"]
    eye = torch.eye(4, dtype=p.dtype, device=p.device)
    frames = [axis(n, p.device, p.dtype) for n in sizes]
    parts = section(p, derivatives=True)
    last = section(previous, derivatives=True)
    new = [_jet(p, i, f, parts) for i, f in enumerate(frames)]
    old = [_jet(previous, i, f, last) for i, f in enumerate(frames)]
    a, z = _metric(new, eye)
    a0, z0 = _metric(old, eye)
    aa, zz = _cross(new, old, eye)
    ca, cz = a * aa * a0, z @ zz @ z0
    ha, hz = a * grad[:, :1, None], z @ grad[:, 1:, None]

    state["step"] += 1
    beta1, beta2 = betas
    b1, b2 = 1 - beta1 ** state["step"], 1 - beta2 ** state["step"]
    ma, mz, va, vz = (state[k] for k in ("ma", "mz", "va", "vz"))
    ma.mul_(ca).lerp_(ha, 1 - beta1)
    mz.copy_(cz @ mz).lerp_(hz, 1 - beta1)
    va.mul_(ca.square()).mul_(beta2).add_((1 - beta2) * ha.square())
    moved = cz @ vz @ cz.mT
    vz.copy_(0.5 * (moved + moved.mT)).mul_(beta2).add_((1 - beta2) * (hz @ hz.mT))
    va, vz = va / b2, vz / b2
    ra = (5 * RIDGE) * va + 1e-16
    rz = (5 * RIDGE / 4) * vz.diagonal(dim1=-2, dim2=-1).sum(1)[:, None, None] + 1e-16
    da = a * (ma / b1) * (va + ra).rsqrt()
    dz = z @ (_inverse_root(vz + rz * eye, eye) @ (mz / b1))
    previous.copy_(p)
    result = torch.add(p, torch.cat((da, dz), 1).squeeze(-1), alpha=-lr)
    if cooperation != "none":
        result.sub_(_correct(p, p - result, grad, parts, cooperation))
    return result
