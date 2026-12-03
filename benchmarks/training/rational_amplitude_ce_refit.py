"""Offline CE refit of a frozen rational cell-mass CSTLinear and affine head."""

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from torchcst import CSTLinear
from torchcst._backends.torch.kernels.radius_cell_mass import axis_masses
from torchcst._backends.torch.parameterizations.rational_radius import from_state
from torchcst.kernels.parameterizations import RationalRadiusSpec
from torchcst.kernels.radius_cell_mass import radius_cell_mass_axes


@dataclass(frozen=True)
class Refit:
    rows: Tensor
    fit_ce_before: float
    fit_ce_after: float
    surrogate_before: float
    surrogate_after: float
    frobenius_motion: float
    changed_amplitudes: int
    restored_rows: int


class MarginMajorizer:
    """Convex upper bound on hard-label CE with anchor ReLU gates."""

    def __init__(self, z0, labels, weight, bias):
        self.gate = z0 > 0
        self.labels = labels
        self.weight = weight
        self.bias = bias
        self.groups = [
            (label, (labels == label).nonzero().flatten())
            for label in labels.unique().tolist()
        ]

    def __call__(self, z):
        gated = self.gate * z
        linear_logits = F.linear(gated, self.weight, self.bias)
        linear_margin = linear_logits - linear_logits.gather(1, self.labels[:, None])
        hinge_slack = z.relu() - gated
        correction = torch.zeros_like(linear_margin)
        for label, ids in self.groups:
            pos = (self.weight - self.weight[label]).clamp_min(0.0)
            correction[ids] = hinge_slack[ids] @ pos.T
        return (linear_margin + correction).logsumexp(dim=1).mean()


def _line_search(loss, start, end, rounds):
    """Golden-section restriction, including both endpoints."""
    delta = end - start
    left, right = 0.0, 1.0
    rate = (math.sqrt(5) - 1) / 2
    c = right - rate * (right - left)
    d = left + rate * (right - left)
    fc, fd = float(loss(start + c * delta)), float(loss(start + d * delta))
    for _ in range(rounds):
        if fc <= fd:
            right, d, fd = d, c, fc
            c = right - rate * (right - left)
            fc = float(loss(start + c * delta))
        else:
            left, c, fc = c, d, fd
            d = left + rate * (right - left)
            fd = float(loss(start + d * delta))
    return min((float(loss(start)), 0.0), (float(loss(end)), 1.0), (fc, c), (fd, d))


def _repair(layer, rows, signed_amplitude, radius):
    """Search ordered positive FP32 q words; keep exact-radius rows only."""
    result = rows.clone()
    spec = layer.kernel.spec.parameterization
    cap = rows.new_tensor(spec.amplitude_max)
    if float(cap) > spec.amplitude_max:
        cap = torch.nextafter(cap, torch.zeros_like(cap))
    result[:, 0] = signed_amplitude.to(rows).clamp(-cap, cap)
    lo = torch.zeros_like(rows[:, 0], dtype=torch.int32)
    hi = torch.full_like(lo, 0x3F800000)

    def radii(bits):
        result[:, 1] = bits.contiguous().view(torch.float32)
        return from_state(layer.kernel, result)[:, 1]

    for _ in range(30):
        mid = lo + (hi - lo) // 2
        below = radii(mid) < radius
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    same = radii(hi) == radius
    changed = result[:, 0] != rows[:, 0]
    restored = int((changed & ~same).sum())
    result[~(same & changed)] = rows[~(same & changed)]
    if not torch.equal(from_state(layer.kernel, result)[:, 1], radius):
        raise ArithmeticError("Fixed-radius encoding failed")
    return result, restored


@torch.no_grad()
def refit_amplitudes(
    layer: CSTLinear,
    head: nn.Linear,
    features: Tensor,
    labels: Tensor,
    *,
    motion_cap: float,
    iterations: int = 12,
    line_rounds: int = 4,
) -> Refit:
    """Propose new FP32 atom rows for `head(relu(layer(features)))`.

    Use only a training fit split here. The caller may install the returned
    rows and evaluate separately. Fit CE must improve in the layer's selected
    forward path before the proposal is accepted. The cap is in canonical
    weight Frobenius norm. The input layer and head are left untouched.
    """
    spec = layer.kernel.spec.parameterization
    if not isinstance(spec, RationalRadiusSpec) or layer.atoms.p.dtype != torch.float32:
        raise ValueError("Expected an FP32 rational cell-mass CSTLinear")
    if not math.isfinite(motion_cap) or motion_cap <= 0:
        raise ValueError("motion_cap must be finite and positive")
    if iterations < 1 or line_rounds < 0:
        raise ValueError("Expected positive iterations and nonnegative line_rounds")

    rows = layer.atoms.p.detach().clone()
    if (
        features.ndim != 2
        or len(features) == 0
        or len(rows) == 0
        or features.shape[1] != layer.in_features
        or features.dtype != rows.dtype
        or labels.shape != (len(features),)
        or labels.dtype != torch.long
        or head.in_features != layer.out_features
        or head.out_features < 2
        or head.weight.dtype != rows.dtype
        or len({rows.device, features.device, labels.device, head.weight.device}) != 1
    ):
        raise ValueError("Incompatible atoms, features, labels or affine head")
    if bool(((labels < 0) | (labels >= head.out_features)).any()):
        raise ValueError("Labels must index the affine head's classes")

    axis_out, axis_in = radius_cell_mass_axes(
        tuple(chart.declaration() for chart in layer.charts), layer.kernel.declaration()
    )
    radius = from_state(layer.kernel, rows)[:, 1]
    out = axis_masses(axis_out, radius.double(), rows[:, 2].double())
    inp = axis_masses(axis_in, radius.double(), rows[:, 3].double())
    a0 = rows[:, 0].double()
    sign = torch.where(a0 < 0, -1.0, 1.0)
    b0 = a0.abs()

    def weight(coeff):
        return (out.T * (sign * coeff)) @ inp

    # Use the real fixed-radius feasibility condition. Freeze rows whose
    # stored radius already rounded below the real envelope at the anchor.
    if spec.radius_birth == spec.radius_min:
        floor = torch.zeros_like(b0)
    else:
        denom = (radius.double() - spec.radius_min).clamp_min(
            torch.finfo(torch.float64).tiny
        )
        floor = (
            0.3
            * (
                ((spec.radius_birth - spec.radius_min) / denom - 1).clamp_min(0) / 3
            ).sqrt()
        )
    legal = (floor <= b0) & (b0 <= spec.amplitude_max)
    lo = torch.where(legal, floor, b0)
    hi = torch.where(legal, spec.amplitude_max, b0)

    responses = features.double() @ inp.T

    def preactivation(b):
        return (responses * (sign * b)) @ out

    metric = MarginMajorizer(
        preactivation(b0),
        labels,
        head.weight.detach().double(),
        None if head.bias is None else head.bias.detach().double(),
    )

    def loss(b):
        return metric(preactivation(b))

    def capped(point):
        step = point - b0
        distance = float(weight(step).norm())
        return b0 + min(1.0, motion_cap / distance) * step if distance else point

    atom_norm_sq = inp.square().sum(1) * out.square().sum(1)
    best = b0
    before = float(loss(b0))
    surrogate = before
    for _ in range(iterations):
        with torch.enable_grad():
            variable = best.detach().requires_grad_(True)
            grad = torch.autograd.grad(loss(variable), variable)[0]
        corner = torch.where(grad < 0, hi, lo)
        slope = (-(corner - best) * grad).clamp_min(0)
        ratio = slope / atom_norm_sq.clamp_min(torch.finfo(torch.float64).tiny)
        norm = float((slope * ratio).sum().sqrt())
        balanced = (
            best + ((2 * motion_cap / norm) * ratio).clamp(0, 1) * (corner - best)
            if norm
            else best
        )
        chosen = best
        next_value = surrogate
        for trial in (capped(corner), capped(balanced)):
            value, fraction = _line_search(loss, best, trial, line_rounds)
            if value < next_value:
                chosen = best.lerp(trial, fraction)
                next_value = value
        if chosen is best:
            break
        best, surrogate = chosen, next_value

    # FP32 repair is discrete and can change a subset of coordinates. Check the
    # repaired point's physical motion and actual fit CE independently.
    probe = copy.deepcopy(layer)

    def actual_ce(candidate):
        probe.atoms.p.copy_(candidate)
        return float(F.cross_entropy(head(probe(features).relu()), labels))

    baseline = actual_ce(rows)
    if not math.isfinite(baseline):
        raise ValueError("Expected finite fit logits at the anchor")
    final = Refit(rows, baseline, baseline, before, before, 0.0, 0, 0)
    for fraction in (1.0, 0.5, 0.25):
        proposal = sign * b0.lerp(best, fraction)
        encoded, restored = _repair(layer, rows, proposal, radius)
        b = encoded[:, 0].double().abs()
        distance = float(weight(b - b0).norm())
        if distance > motion_cap:
            continue
        candidate_ce = actual_ce(encoded)
        if candidate_ce < final.fit_ce_after:
            final = Refit(
                encoded,
                baseline,
                candidate_ce,
                before,
                float(loss(b)),
                distance,
                int((encoded[:, 0] != rows[:, 0]).sum()),
                restored,
            )
    return final
