"""Reference half-bin Fourier factors with two independently moving axes."""

import math
from functools import lru_cache

import torch

from torchcst.charts.regular_grid import RegularGridChartSpec
from torchcst.geometry.spec import EuclideanGeometrySpec


def _check_dtype(dtype):
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("split_fourier requires float32 or float64 atom parameters")


def validate_charts(charts):
    for chart in charts:
        spec = chart.spec
        if (
            type(spec) is not RegularGridChartSpec
            or type(spec.geometry) is not EuclideanGeometrySpec
            or spec.origin != (0,)
            or spec.spacing != (1,)
            or chart.features < 8
            or chart.features % 4
        ):
            raise ValueError(
                "split_fourier requires two unit Euclidean grids starting at zero, each a multiple of four of length at least eight"
            )
        _check_dtype(chart.reference.dtype)


def speed(n):
    """RMS angular frequency, converting a grid index to stored center units."""
    return math.pi * math.sqrt((1 - n**-2) / 3)


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _axis(n, device, dtype):
    _check_dtype(dtype)
    i = torch.arange(n, dtype=torch.float64, device="cpu")
    k = i[: n // 2]
    freq = (2 * k + 1) * (math.pi / n) / speed(n)
    sign = 1 - 2 * (k >= n // 4).double()
    phase = i * (math.pi / n)
    return tuple(t.to(device, dtype) for t in (freq, sign, phase.cos(), phase.sin()))


def initialize(state, output_chart, input_chart, atoms, *, mode):
    ref = output_chart.reference
    kw = {"dtype": ref.dtype, "device": ref.device}
    no, ni = output_chart.features, input_chart.features
    p = torch.zeros(atoms, 5, **kw)
    if mode == "balanced":
        if atoms > no * ni:
            raise ValueError(
                "balanced split_fourier initialization needs at most one atom per site"
            )
        # Distinct diagonals on the product grid. Each row and column is
        # visited equally often, up to one, even when the lengths differ.
        wide, narrow = max(no, ni), min(no, ni)
        i = torch.arange(atoms, device=ref.device)
        shift = torch.randperm(math.gcd(no, ni), device=ref.device)[
            i // math.lcm(no, ni)
        ]
        row = torch.randperm(wide, device=ref.device)[i % wide]
        col = torch.randperm(narrow, device=ref.device)[(i + shift) % narrow]
        out, inp = (row, col) if no >= ni else (col, row)
    else:
        out = torch.rand(atoms, **kw) * no
        inp = torch.rand(atoms, **kw) * ni
    p[:, 1] = out.to(ref.dtype) * speed(no)
    p[:, 3] = inp.to(ref.dtype) * speed(ni)
    signs = 2 * torch.randint(2, (atoms,), device=ref.device) - 1
    p[:, 0] = signs.to(ref.dtype) * math.sqrt(no / (3 * atoms))
    return p


def _wave(z, n):
    freq, sign, cos, sin = _axis(n, z.device, z.dtype)
    phase = z[:, :1] * freq
    s = z[:, 1:]
    spec = torch.complex(phase.cos(), phase.sin()) * (s.cos() + sign * s.sin())
    # Conjugate pairs and the half-bin phase give a real, unit-norm factor.
    signal = torch.cat((spec, spec.flip(-1).conj_physical()), -1)
    wave = torch.fft.fft(signal, norm="forward")
    return wave.real * cos + wave.imag * sin


def _axes(output_chart, input_chart, p):
    no, ni = output_chart.features, input_chart.features
    with torch.autocast(device_type=p.device.type, enabled=False):
        if no == ni:
            return _wave(torch.cat((p[:, 1:3], p[:, 3:5])), no).chunk(2)
        return _wave(p[:, 1:3], no), _wave(p[:, 3:5], ni)


def apply_factored(output_chart, input_chart, p, x):
    """Keep amplitude on the hidden activations as in the training reference."""
    out, inp = _axes(output_chart, input_chart, p)
    return ((x @ inp.T) * p[:, 0]) @ out


def factors(state, output_chart, input_chart, p):
    out, inp = _axes(output_chart, input_chart, p)
    return inp.T, (out * p[:, :1]).T


def materialize_atoms(state, output_chart, input_chart, p):
    inp, out = factors(state, output_chart, input_chart, p)
    return torch.einsum("oa,ia->aoi", out, inp)


def weight(state, output_chart, input_chart, p):
    from .execution import compose_weight

    return compose_weight(state, output_chart, input_chart, p)
