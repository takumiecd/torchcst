"""Five-coordinate signed cell factors. All fixed design data are axis-sized."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import NamedTuple

import torch

from torchcst.charts.regular_grid import RegularGridChartSpec
from torchcst.geometry.spec import EuclideanGeometrySpec

# The width-128 reference calibration, in RMS-normalized phase coordinates.
# Keep the same transverse circle and design point when changing the FFT grid.
EPS = 1 / 128
GAMMA = 0.25
CUTOFF = 0.1
REFERENCE = math.sqrt(1 / 7 + EPS**2)
SLOPE = 1 + GAMMA / REFERENCE
SHIFT = 0.030349826979684386
OFFSET = 0.009007367762749907
COEFF = 0.0075231259607483544
SPAN = 2.0325703775942427 - OFFSET
WIDTH = 0.011336695767399256
RADIUS = 0.2138554619905278
TOP = math.hypot(OFFSET, WIDTH)


def validate_charts(charts):
    for chart in charts:
        spec = chart.spec
        if (
            type(spec) is not RegularGridChartSpec
            or type(spec.geometry) is not EuclideanGeometrySpec
            or spec.origin != (0,)
            or spec.spacing != (1,)
            or chart.features < 32
            or chart.features % 2
        ):
            raise ValueError(
                "balanced_arc requires two zero-based unit Euclidean regular grids "
                "with even lengths of at least 32"
            )
        _check_dtype(chart.reference.dtype)


def _check_dtype(dtype):
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("balanced_arc requires float32 or float64")


class Axis(NamedTuple):
    rows: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    speed: float
    frequency: float
    limit: float


def _unit(v, *basis):
    for row in basis:
        v = v - (row * v).mean() * row
    return v / v.square().mean().sqrt()


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def axis(n, device, dtype):
    """Build immutable Fourier rows in double precision, once per placement."""
    _check_dtype(dtype)
    k = torch.arange(n // 2, device="cpu", dtype=torch.double)
    omega = (2 * k + 1) * (math.pi / n)
    # Lift selected frequencies by whole turns. Preserve the original bins
    # (0:3, 10 and 52:58) at 128 and rescale their positions on other grids.
    low = k < round(3 * n / 128)
    high = (k >= round(52 * n / 128)) & (k < round(58 * n / 128))
    lam = omega + 2 * math.pi * (low.double() - high.double())
    speed = float(lam.square().mean().sqrt())
    b = lam / speed
    signs = 1 + 2 * (low | (k == round(10 * n / 128))).double() - 4 * high.double()
    c = _unit(signs, b)
    # The fixed normal and carrier come from the reference single-site design.
    normal = _unit((4.736614296146078 * b - 0.7704739538640437 * c).sin(), b, c)
    contact = _unit((2 * omega).sin(), b, c, normal)
    carrier = (-1.0) ** k * (3 + sum((j * omega).cos() for j in (1, 2, 3))) / 6
    transverse = _unit((0.75 * carrier).asin(), b, c)
    h = _unit(contact, b, c, transverse)
    m = _unit(((n // 2 - 1) * omega).sin(), b, c, h, transverse)
    rows = torch.stack((b, c, h, transverse, m))
    phase = torch.arange(n, device="cpu", dtype=torch.double) * (math.pi / n)
    frequency = 2 * math.pi / speed
    return Axis(
        rows.to(device, dtype),
        phase.cos().to(device, dtype),
        phase.sin().to(device, dtype),
        speed,
        frequency,
        math.sin(frequency * SHIFT / 2) ** 2,
    )


def initialize(state, output_chart, input_chart, atoms, *, mode):
    ref = output_chart.reference
    kw = dict(device=ref.device, dtype=ref.dtype)
    no, ni = output_chart.features, input_chart.features
    p = torch.zeros(atoms, 5, **kw)
    if mode == "balanced":
        ids = torch.arange(atoms, device=ref.device)
        wide, narrow = max(no, ni), min(no, ni)
        shifts = torch.randperm(narrow, device=ref.device)
        out = ids % wide
        inp = (out + shifts[(ids // wide) % narrow]) % narrow
        if ni > no:
            out, inp = inp, out
        centers = torch.stack((out, inp), -1) + torch.rand(atoms, 2, **kw) - 0.5
    else:
        centers = torch.rand(atoms, 2, **kw) * p.new_tensor([no, ni])
    for i, n in enumerate((no, ni)):
        p[:, 1 + 2 * i] = centers[:, i] * axis(n, ref.device, ref.dtype).speed
    signs = torch.randint(2, (atoms,), device=ref.device) * 2 - 1
    p[:, 0] = signs.to(ref.dtype) * math.sqrt(no / atoms)
    return p


def section(p, *, derivatives=False):
    """Circular section and optional amplitude and shape partials on both axes."""
    a, s = p[:, :1], SLOPE * p[:, 2::2]
    d = (a.square() + EPS**2).sqrt()
    t = d.clamp_max(math.hypot(CUTOFF, EPS))
    gate = (1 - (a / CUTOFF) ** 4).clamp_min(0)
    base = (EPS * (t + EPS) * (1 - t / REFERENCE)).sqrt()
    b = base * gate**3
    inv = (a.square() + b.square()).reciprocal()
    w, v = 2 * b.square() * inv, 2 * a * b * inv

    z = (s / SPAN).clamp(-1, 1)
    taper = 1 - z**4
    g, gp = taper**3, -12 * z**3 * taper.square() / SPAN
    length = (WIDTH**2 + s.square()).sqrt()
    y, yp = 0.5 * (TOP - length), -0.5 * s / length
    f, h = y * g, RADIUS * g
    fp, hp = yp * g + y * gp, RADIUS * gp
    norm = 1 + fp.square()
    det = (norm - hp.square()).sqrt()
    nx = (-hp - det * fp) / norm
    ny = det + fp * nx
    points = (s + OFFSET + w * h * nx, f + w * h * ny, v * h)
    if not derivatives:
        return points

    db0 = EPS * (1 - (2 * t + EPS) / REFERENCE) * (a / d) / (2 * base)
    db = db0 * gate**3 - 12 * base * gate.square() * (a / CUTOFF) ** 3 / CUTOFF
    speed = 2 * (b - a * db) * inv
    wa, va = -v * speed, (w - 1) * speed
    gpp = 12 * z.square() * taper * (11 * z**4 - 3) / SPAN**2
    fpp = -0.5 * WIDTH**2 / length**3 * g + 2 * yp * gp + y * gpp
    turn = (RADIUS * gpp + fpp * ny) / det
    da = (wa * h * nx, wa * h * ny, va * h)
    du = (
        SLOPE * (1 + w * (hp * nx - h * turn * ny)),
        SLOPE * (fp + w * (hp * ny + h * turn * nx)),
        SLOPE * v * hp,
    )
    return points, da, du


def center(x, frame):
    t = x * frame.frequency
    w = (1 - (0.5 * t).sin().square() / frame.limit).clamp_min(0)
    return COEFF * t.sin() * w**3, COEFF * frame.frequency * w.square() * (
        t.cos() * w - 1.5 * t.sin().square() / frame.limit
    )


def phase(p, i, frame, points):
    x = p[:, 1 + 2 * i]
    y, z, v = points
    coeff = torch.stack((x + SHIFT, y[:, i], center(x, frame)[0], z[:, i], v[:, i]), -1)
    return coeff @ frame.rows


def _factor(p, i, n, points):
    frame = axis(n, p.device, p.dtype)
    phi = phase(p, i, frame, points)
    spec = torch.complex(phi.cos(), phi.sin())
    wave = torch.fft.fft(torch.cat((spec, spec.flip(-1).conj()), -1), norm="forward")
    return wave.real * frame.cos + wave.imag * frame.sin


def factors(state, output_chart, input_chart, p):
    # Keep spectral arguments and the complex FFT out of mixed precision.
    with torch.autocast(device_type=p.device.type, enabled=False):
        points = section(p)
        out = _factor(p, 0, output_chart.features, points)
        inp = _factor(p, 1, input_chart.features, points)
        return inp.T, (out * p[:, :1]).T


def materialize_atoms(state, output_chart, input_chart, p):
    inp, out = factors(state, output_chart, input_chart, p)
    return torch.einsum("oa,ia->aoi", out, inp)


def weight(state, output_chart, input_chart, p):
    from .execution import compose_weight

    return compose_weight(state, output_chart, input_chart, p)
