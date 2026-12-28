"""Reproduce the reduced-grid CUDA tap table with NumPy, without a GPU.

With 3n/8 grid sites, each n/4 band occupies frequencies from -1/3 up to
(but excluding) +1/3 cycles per site. Fit on the entire closed interval.
Run this module to print a C++ initializer or pass --check to verify the
shipped table. This tool never generates coefficients during training.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as cheb

SEGMENTS = 4
ORDER = 12
BETA = 16.6
DENSITY = 3 / 8
OFFSETS = np.arange(-3, 5)
SEGMENT = np.where(OFFSETS > 0, OFFSETS - 1, -OFFSETS)
SLOPE = np.where(OFFSETS > 0, -2.0, 2.0)
HEADER = (
    Path(__file__).resolve().parents[3]
    / "src/torchcst/_backends/cuda/algorithms/linear/split_fourier/weight_grid_spread.cuh"
)


def _basis(x):
    v = cheb.chebvander(x, ORDER - 1)
    derivative = v[..., :-1] @ cheb.chebder(np.eye(ORDER), axis=0)
    return v, derivative


def _response(r, frequency):
    # Divide by the Fourier transform used for deconvolution in CUDA.
    q = frequency[:, None, None]
    t = np.sqrt(BETA**2 - (8 * np.pi * q) ** 2)
    h = 8 * np.sinh(t) / (np.i0(BETA) * t)
    return np.exp(2j * np.pi * q * r) / h


def _equations(fraction, frequency):
    # At integer shifts take the same one-sided limits as the CUDA stencil.
    r = OFFSETS - fraction[:, None]
    v, dv = _basis(2 * (np.abs(r) - SEGMENT) - 1)
    select = np.eye(SEGMENTS)[SEGMENT]
    response = _response(r, frequency)

    def project(basis):
        matrix = (basis[:, :, None, :] * select[None, :, :, None]).reshape(
            len(r), 8, -1
        )
        return np.einsum("qfj,fjk->qfk", response, matrix)

    return project(v), project(dv * SLOPE[None, :, None])


def _constraints():
    # Even extension at r=0, compact support at r=4 and C1 at each join.
    v, dv = _basis(np.array([-1.0, 1.0]))
    c = np.zeros((9, SEGMENTS, ORDER))
    c[0, 0], c[1, -1], c[2, -1] = dv[0], v[1], dv[1]
    for i in range(SEGMENTS - 1):
        c[3 + 2 * i, i], c[3 + 2 * i, i + 1] = v[1], -v[0]
        c[4 + 2 * i, i], c[4 + 2 * i, i + 1] = dv[1], -dv[0]
    # Match the lowest frequency at Chebyshev nodes in the fractional shift.
    f = (1 + cheb.chebpts1(ORDER)) / 2
    a, _ = _equations(f, np.array([-1 / 3]))
    matrix = np.vstack((c.reshape(len(c), -1), a[0].real, a[0].imag))
    target = np.r_[np.zeros(len(c)), np.ones(ORDER), np.zeros(ORDER)]
    scale = np.linalg.norm(matrix, axis=1)
    return matrix / scale[:, None], target / scale


def fit():
    c, y = _constraints()
    base = np.linalg.lstsq(c, y, rcond=1e-11)[0]
    _, singular, vt = np.linalg.svd(c, full_matrices=True)
    kernel = vt[np.count_nonzero(singular > singular[0] * 1e-11) :].T
    # Fit value and center derivative after restoring the low-band carrier.
    # Slightly upweight low frequencies where the two derivative terms cancel.
    q = np.linspace(-1 / 3, 1 / 3, 129)
    v, dv = _equations(np.linspace(0.0, 1.0, 41), q)
    carrier = np.pi / 4
    rate = carrier + 2 * np.pi * DENSITY * q[:, None]
    w = np.maximum(0.03, rate) ** (-0.35)
    deriv = (dv * DENSITY + 1j * carrier * v) * w[:, :, None]
    m = np.concatenate([x.reshape(-1, SEGMENTS * ORDER) for x in (v, deriv)])
    b = np.r_[
        np.ones(np.prod(v.shape[:2])),
        np.broadcast_to(1j * rate * w, v.shape[:2]).ravel(),
    ]
    design = np.vstack((m.real, m.imag))
    values = np.r_[b.real, b.imag]
    update = np.linalg.lstsq(design @ kernel, values - design @ base, rcond=1e-10)[0]
    fitted = base + kernel @ update
    result = np.zeros((SEGMENTS, ORDER))
    for i, row in enumerate(fitted.reshape(SEGMENTS, ORDER)):
        poly = cheb.cheb2poly(row)
        result[i, : len(poly)] = poly
    return result.astype(np.float32)


def initializer(coeff):
    blocks = []
    for start in range(0, ORDER, 4):
        rows = [
            "        {" + ", ".join(f"{float(v):.10e}f" for v in row) + "}"
            for row in coeff[:, start : start + 4]
        ]
        blocks.append("    {\n" + ",\n".join(rows) + "\n    }")
    return (
        "static __device__ const float4 kCompactTaps[3][4] = {\n"
        + ",\n".join(blocks)
        + "\n};"
    )


def read_table(path=HEADER):
    body = (
        path.read_text(encoding="utf-8")
        .split("kCompactTaps[3][4] = {", 1)[1]
        .split("};", 1)[0]
    )
    literals = re.findall(r"(-?\d+\.\d+e[+-]\d+)f", body)
    return (
        np.asarray(literals, dtype=np.float32)
        .reshape(3, 4, 4)
        .transpose(1, 0, 2)
        .reshape(4, 12)
    )


def check():
    table = read_table()
    # LAPACK implementations may disagree in the final digits of the fit.
    np.testing.assert_allclose(table, fit(), rtol=2e-5, atol=1e-10)
    # Evaluate the stored monomial coefficients independently of the fit.
    # Round each multiply-add once as in the device Horner recurrences.
    f = np.linspace(0.0, 1.0, 129)
    q = np.linspace(-1 / 3, 1 / 3, 129)
    r = OFFSETS - f[:, None]
    x = (2 * (np.abs(r) - SEGMENT) - 1).astype(np.float32).astype(float)
    value = np.zeros_like(x)
    derivative = np.zeros_like(x)
    for k in reversed(range(ORDER)):
        derivative = (derivative * x + value).astype(np.float32)
        value = (value * x + table[SEGMENT, k]).astype(np.float32)
    e = _response(r, q)
    v = (e * value).sum(axis=2)
    dv = (e * (SLOPE * derivative)).sum(axis=2)
    delta = np.abs(v - 1)
    rate = np.abs(DENSITY * dv - 2j * np.pi * DENSITY * q[:, None])
    if not (
        delta.max() < 1e-5
        and rate.max() < 1e-4
        and delta[0].max() < 1e-6
        and rate[0].max() < 1e-6
    ):
        raise ValueError(f"unexpected window residuals {delta.max()}, {rate.max()}")
    return float(delta.max()), float(rate.max())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if cli.parse_args().check:
        print("Peak transfer and scaled derivative residuals", *check())
    else:
        print(initializer(fit()))
