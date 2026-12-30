"""CPU contract tests and CUDA oracle/graph/optimizer tests for Split Fourier CUDA."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, replace

import pytest
import torch
from matrix_cases import covering_parametrize
from torch import nn
from torch.nn import functional as F

from torchcst import (
    CSTAdam,
    CSTAdamW,
    CSTLinear,
    CSTRMSprop,
    Dispatcher,
    FixedSelector,
    GaussianSpec,
    LinearBinding,
    LinearInputs,
    SplitFourierAdam,
    chart_presets,
    kernels,
)
from torchcst._backends.algorithm import Algorithm
from torchcst._backends.catalog import REGISTRY
from torchcst._backends.cuda.algorithms.linear.split_fourier import (
    SPLIT_FOURIER_CUDA_AUTO_BF16,
    SPLIT_FOURIER_CUDA_AUTO_FP32,
    SPLIT_FOURIER_CUDA_AUTO_TF32,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_TF32,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_TF32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32,
    SplitFourierCudaAlgorithm,
    SplitFourierCudaRecipe,
    SplitFourierNufftAlgorithm,
    SplitFourierNufftRecipe,
    split_fourier_cuda_selector,
)
from torchcst._backends.cuda.algorithms.linear.split_fourier.algorithm import (
    resolve_exact_mode,
)
from torchcst._backends.dispatch.validation import validate_plan_context
from torchcst._backends.schema import (
    DeviceInfo,
    ExecutionPlan,
    PrecisionPolicy,
    RequiredGrads,
)
from torchcst._backends.torch.kernels.split_fourier import speed
from torchcst.operators.context import LinearContext
from torchcst.operators.spec import ChartPairSpec, OperatorSpec, SingleChartSpec
from torchcst.optim import SplitFourierTrustAdam

ALL_PLANS = (
    SPLIT_FOURIER_CUDA_AUTO_FP32,
    SPLIT_FOURIER_CUDA_AUTO_TF32,
    SPLIT_FOURIER_CUDA_AUTO_BF16,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_TF32,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_BF16,
)

CUDA_AMPERE = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
requires_cuda = pytest.mark.skipif(
    not CUDA_AMPERE, reason="CUDA GPU with compute capability >= 8.0 required"
)


def _operator(no: int = 64, ni: int = 64) -> OperatorSpec:
    return OperatorSpec(
        layout=ChartPairSpec(
            output_chart=chart_presets.regular_grid(no),
            input_chart=chart_presets.regular_grid(ni),
        ),
        kernel=kernels.split_fourier(),
    )


def _context(no: int = 64, ni: int = 64, batch: int = 128, atoms: int = 448, **overrides) -> LinearContext:
    defaults = {
        "operator": _operator(no, ni),
        "input_shape": (batch, ni),
        "input_strides": (ni, 1),
        "dtype": torch.float32,
        "atom_count": atoms,
        "parameter_dim": 5,
        "device": DeviceInfo("cuda", 0, "NVIDIA A100-SXM4-80GB", (8, 0), 108),
        "required_grads": RequiredGrads(True, True),
        "execution_mode": "eager",
        "deterministic": False,
        "precision": PrecisionPolicy(autocast=False, allow_tf32=False),
        "workspace_limit_bytes": None,
    }
    return LinearContext(**(defaults | overrides))


# -----------------------------------------------------------------------------
# Independent FP64 Cosine-Sum Oracle (zero dependence on torchcst CUDA or FFT)
# -----------------------------------------------------------------------------


def _oracle_direct(z: torch.Tensor, n: int) -> torch.Tensor:
    sites = torch.arange(n, device=z.device, dtype=torch.float64)
    omega = (2 * sites[: n // 2] + 1) * (math.pi / n)
    center = z[:, :1] / omega.square().mean().sqrt()
    angle = z[:, 1:]
    band = torch.where(sites[: n // 2] < n // 4, 1.0, -1.0)
    coef = angle.cos() + band * angle.sin()
    phase = (center - sites).unsqueeze(-1) * omega
    return (coef.unsqueeze(1) * phase.cos()).mean(-1)


def _oracle_linear(x: torch.Tensor, p: torch.Tensor, no: int, ni: int) -> torch.Tensor:
    x64 = x.to(torch.float64)
    p64 = p.to(torch.float64)
    out_f = _oracle_direct(p64[:, 1:3], no)
    inp_f = _oracle_direct(p64[:, 3:5], ni)
    return ((x64 @ inp_f.T) * p64[:, 0]) @ out_f


def _oracle_linear_chunked(
    x: torch.Tensor, p: torch.Tensor, no: int, ni: int, *, chunk: int = 512
) -> torch.Tensor:
    x64 = x.to(torch.float64)
    p64 = p.to(torch.float64)
    if p64.shape[0] <= chunk:
        return _oracle_linear(x64, p64, no, ni)
    acc = x64.new_zeros((x64.shape[0], no))
    for start in range(0, p64.shape[0], chunk):
        sub = p64[start : start + chunk]
        out_f = _oracle_direct(sub[:, 1:3], no)
        inp_f = _oracle_direct(sub[:, 3:5], ni)
        acc = acc + ((x64 @ inp_f.T) * sub[:, 0]) @ out_f
    return acc


def _oracle_weight(p: torch.Tensor, no: int, ni: int) -> torch.Tensor:
    p64 = p.to(torch.float64)
    out_f = _oracle_direct(p64[:, 1:3], no)
    inp_f = _oracle_direct(p64[:, 3:5], ni)
    return (out_f * p64[:, :1]).T @ inp_f


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().to(torch.float64)
    e = expected.detach().to(torch.float64)
    denom = e.norm().item()
    diff = (a - e).norm().item()
    return diff / max(denom, 1e-12)


def _fp64_jacobian_metric_rect(p64: torch.Tensor, no: int, ni: int) -> torch.Tensor:
    jac = torch.autograd.functional.jacobian(lambda z: _oracle_weight(z, no, ni), p64)
    return jac.square().sum((0, 1))


def _trust_adam_oracle_step(
    old64: torch.Tensor,
    g64: torch.Tensor,
    m64: torch.Tensor,
    v64: torch.Tensor,
    t: int,
    no: int,
    ni: int,
    *,
    mode: str,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    lam: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m_new = beta1 * m64 + (1.0 - beta1) * g64
    v_new = beta2 * v64 + (1.0 - beta2) * g64.square()
    m_hat = m_new / (1.0 - beta1**t)
    v_denom = (v_new / (1.0 - beta2**t)).sqrt() + eps
    d_t = _fp64_jacobian_metric_rect(old64, no, ni)
    if mode == "lambda_reg":
        delta = -lr * m_hat / (v_denom + lr * lam * d_t)
        return old64 + delta, m_new, v_new
    p_adam = -lr * m_hat / v_denom
    rho2 = no / (3.0 * old64.shape[0])
    norm_d0_sq = p_adam[:, 0].square().sum() + rho2 * p_adam[:, 1:].square().sum()
    norm_dt_sq = (d_t * p_adam.square()).sum()
    s_w = torch.clamp((norm_d0_sq / norm_dt_sq).sqrt(), max=1.0) if norm_dt_sq > 0 else old64.new_ones(())
    if mode == "tr_wscale":
        scale = s_w
    else:
        e_sym = old64[:, 0].square().sum() / math.sqrt(no * ni)
        scale = s_w / e_sym.clamp_min(1.0).sqrt() if mode == "tr_gain" else s_w / e_sym.clamp_min(1.0)
    return old64 + scale * p_adam, m_new, v_new


def _atom_jacobians_rect(point: torch.Tensor, no: int, ni: int) -> torch.Tensor:
    """Independent FP64 per-atom Jacobian via explicit cosine-sum formula."""
    p64 = point.to(torch.float64)

    def weight_row(row):
        return (
            row[0]
            * _oracle_direct(row[None, 1:3], no)[0, :, None]
            * _oracle_direct(row[None, 3:5], ni)[0, None, :]
        ).flatten()

    return torch.vmap(torch.func.jacfwd(weight_row))(p64)


def _explicit_spectral_overlap_fp64(
    new: torch.Tensor, old: torch.Tensor, width: int
) -> torch.Tensor:
    """Independent FP64 O(width) explicit spectral-sum oracle for _overlap."""
    k = torch.arange(width // 2, dtype=torch.float64, device=old.device)
    omega = (2 * k + 1) * (math.pi / width)
    spd = math.pi * math.sqrt((1.0 - width**-2) / 3.0)
    freq = omega / spd
    band = torch.where(k < width // 4, 1.0, -1.0)
    new64 = new.to(torch.float64)
    old64 = old.to(torch.float64)
    phase = (new64[:, :1] - old64[:, :1]) * freq
    c, s = phase.cos(), phase.sin()

    def basis(z):
        ang = z[:, 1:2]
        ca, sa = ang.cos(), ang.sin()
        val = ca + band * sa
        return val, freq * val, band * ca - sa

    left, right = basis(new64), basis(old64)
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


def _explicit_spectral_transfer_fp64(
    new: torch.Tensor, old: torch.Tensor, no: int, ni: int
) -> torch.Tensor:
    """Independent FP64 spectral-sum transfer matrix T = J_new^T pinv(J_old)^T."""
    left = _explicit_spectral_overlap_fp64(new[:, 1:3], old[:, 1:3], no)
    right = _explicit_spectral_overlap_fp64(new[:, 3:5], old[:, 3:5], ni)
    upper = torch.cat(
        (left * right[:, :1, :1], left[:, :, :1] * right[:, :1, 1:]), dim=2
    )
    lower = torch.cat(
        (left[:, :1, :] * right[:, 1:, :1], left[:, :1, :1] * right[:, 1:, 1:]), dim=2
    )
    t = torch.cat((upper, lower), dim=1)
    rho = math.sqrt(no / (3.0 * len(old)))
    a, b = old[:, 0].to(torch.float64), new[:, 0].to(torch.float64)
    active = a.abs() > 1e-4 * rho
    safe = torch.where(active, a, 1.0)
    ratio = torch.where(active, b / safe, 0.0).clamp(-2.0, 2.0)
    inv = torch.where(a.abs() > 1e-2 * rho, safe.reciprocal(), 0.0)
    t[:, 0, 1:].mul_(inv[:, None])
    t[:, 1:, 0].mul_(b[:, None])
    t[:, 1:, 1:].mul_(ratio[:, None, None])
    return t


def _explicit_diagonal_fp64(p: torch.Tensor, no: int, ni: int) -> torch.Tensor:
    """Independent FP64 diagonal pullback metric D(p) for rectangular (no, ni)."""
    p64 = p.to(torch.float64)
    coef_o = -0.75 * no * no / (no * no - 1)
    coef_i = -0.75 * ni * ni / (ni * ni - 1)
    a2 = p64[:, 0].square()
    return torch.stack(
        (
            torch.ones_like(a2),
            a2 * (1.0 + coef_o * (2.0 * p64[:, 2]).sin()),
            a2,
            a2 * (1.0 + coef_i * (2.0 * p64[:, 4]).sin()),
            a2,
        ),
        dim=1,
    )


def _moment_oracle_step_fp64(
    old64: torch.Tensor,
    g64: torch.Tensor,
    m64: torch.Tensor,
    v64: torch.Tensor,
    t: int,
    no: int,
    ni: int,
    *,
    is_adam: bool,
    lr: float,
    betas: tuple[float, float] = (0.7, 0.9),
    alpha: float = 0.9,
    eps: float = 1e-5,
    penalty: float = 1.0,
    decay: float = 0.0,
    transport_first: bool = False,
    transport_second: bool = False,
    field_ratios: tuple[float, ...] | None = None,
    use_explicit_jacobian: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-step FP64 oracle for CSTAdam, CSTAdamW, and CSTRMSprop."""
    prev_v = v64
    if is_adam:
        b1, b2 = betas
        m_new = b1 * m64 + (1.0 - b1) * g64
        v_new = b2 * v64 + (1.0 - b2) * g64.square()
        numerator = m_new / (1.0 - b1**t)
        if penalty > 0.0:
            rms = ((prev_v if t > 1 else v_new) / (1.0 - b2 ** max(t - 1, 1))).sqrt()
        else:
            rms = (v_new / (1.0 - b2**t)).sqrt()
    else:
        m_new = m64
        v_new = alpha * v64 + (1.0 - alpha) * g64.square()
        numerator = g64
        rms = v_new.sqrt()

    if lr == 0.0:
        return old64.clone(), m_new, v_new

    if use_explicit_jacobian:
        jac_old = _atom_jacobians_rect(old64, no, ni)
        d = jac_old.square().sum(1)
    else:
        jac_old = None
        d = _explicit_diagonal_fp64(old64, no, ni)

    h = rms + eps + lr * penalty * d
    delta = -lr * numerator / h
    if field_ratios is not None:
        delta = delta * old64.new_tensor(field_ratios)[None, :]
    expected = old64 + delta
    if decay:
        expected = expected.clone()
        expected[:, 0] -= lr * decay * old64[:, 0]

    if transport_first or transport_second:
        if use_explicit_jacobian and (old64[:, 0].abs() > 1e-2).all():
            jac_new = _atom_jacobians_rect(expected, no, ni)
            transfer = jac_new.mT @ torch.linalg.pinv(jac_old).mT
        else:
            transfer = _explicit_spectral_transfer_fp64(expected, old64, no, ni)
        if transport_first and is_adam:
            m_new = (transfer @ m_new.unsqueeze(-1)).squeeze(-1)
        if transport_second:
            v_new = (
                transfer @ torch.diag_embed(v_new) @ transfer.mT
            ).diagonal(dim1=1, dim2=2)

    return expected, m_new, v_new


def _clone_state_list(model: nn.Module, opt: torch.optim.Optimizer) -> list[torch.Tensor]:
    out = []
    for p in model.parameters():
        out.append(p.detach().clone())
        st = opt.state.get(p, {})
        for key in sorted(st):
            val = st[key]
            out.append(
                val.detach().clone()
                if isinstance(val, torch.Tensor)
                else torch.tensor(val, device=p.device, dtype=torch.float64)
            )
    return out


def _restore_state_list(
    model: nn.Module, opt: torch.optim.Optimizer, saved: list[torch.Tensor]
) -> None:
    idx = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(saved[idx])
            idx += 1
            st = opt.state.get(p, {})
            for key in sorted(st):
                val = st[key]
                if isinstance(val, torch.Tensor):
                    val.copy_(saved[idx])
                else:
                    st[key] = type(val)(saved[idx].item())
                idx += 1


# -----------------------------------------------------------------------------
# CPU Tests (always run without a GPU)
# -----------------------------------------------------------------------------


def test_split_fourier_algorithms_registered_with_distinct_semantics():
    exact_alg = REGISTRY.get("cuda_split_fourier", revision="v1")
    nufft_alg = REGISTRY.get("cuda_split_fourier_nufft", revision="v1")
    assert isinstance(exact_alg, SplitFourierCudaAlgorithm)
    assert isinstance(nufft_alg, SplitFourierNufftAlgorithm)
    assert isinstance(exact_alg, Algorithm)
    assert isinstance(nufft_alg, Algorithm)
    assert exact_alg.operation_id == "linear"
    assert nufft_alg.operation_id == "linear"
    assert exact_alg.semantics_id == "split_fourier_v1"
    assert nufft_alg.semantics_id == "split_fourier_nufft_v1"
    assert exact_alg.semantics_id != nufft_alg.semantics_id

    for alg in (exact_alg, nufft_alg):
        default_plan = ExecutionPlan(alg.id, alg.revision, alg.recipe_type())
        assert REGISTRY.loads_plan(REGISTRY.dumps_plan(default_plan)) == default_plan


@pytest.mark.parametrize(
    "plan,precision,retain",
    [
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32, "fp32_exact", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32, "fp32_exact", True),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_TF32, "tf32", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_TF32, "tf32", True),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_BF16, "bf16", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16, "bf16", True),
    ],
)
def test_nufft_weight_plan_contract(plan, precision, retain):
    alg = REGISTRY.get(plan.algorithm_id, revision=plan.algorithm_revision)
    assert alg.semantics_id == "split_fourier_nufft_v1"
    assert REGISTRY.loads_plan(REGISTRY.dumps_plan(plan)) == plan
    assert plan.recipe == SplitFourierNufftRecipe(
        mode="nufft_weight", precision=precision, retain_weight=retain
    )
    selector = split_fourier_cuda_selector(
        mode="nufft_weight", precision=precision, retain_weight=retain
    )
    assert selector.select(_context()).plan == plan
    for execution_mode in ("eager", "cuda_graph"):
        ctx = _context(2048, 512, batch=1536, atoms=57344, execution_mode=execution_mode)
        assert alg.supports(ctx, plan.recipe).supported
        assert alg.workspace_bound(ctx, plan.recipe) is None
    for ctx in (
        _context(8, 16),
        _context(20, 16),
        _context(batch=2**31),
        _context(atoms=2**31),
        _context(16, 28),
        _context(deterministic=True),
        _context(dtype=torch.bfloat16),
        _context(workspace_limit_bytes=64 << 20),
    ):
        assert not alg.supports(ctx, plan.recipe).supported
    assert alg.supports(_context(16, 24), plan.recipe).supported
    for autocast, tf32 in ((False, True), (True, False), (True, True)):
        policy = PrecisionPolicy(autocast=autocast, allow_tf32=tf32)
        expected = precision == "bf16" or (precision == "tf32" and not autocast)
        assert alg.supports(_context(precision=policy), plan.recipe).supported is expected


@pytest.mark.parametrize(
    "plan,mode,precision,retain",
    [
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_FP32, "nufft_weight_compact", "fp32_exact", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_TF32, "nufft_weight_compact", "tf32", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_BF16, "nufft_weight_compact", "bf16", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP32, "nufft_weight_packed", "fp32_exact", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_TF32, "nufft_weight_packed", "tf32", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16, "nufft_weight_packed", "bf16", False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_FP32, "nufft_weight_compact", "fp32_exact", True),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_TF32, "nufft_weight_compact", "tf32", True),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_BF16, "nufft_weight_compact", "bf16", True),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP32, "nufft_weight_packed", "fp32_exact", True),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_TF32, "nufft_weight_packed", "tf32", True),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16, "nufft_weight_packed", "bf16", True),
    ],
)
def test_reduced_grid_plan_contract(plan, mode, precision, retain):
    assert plan.recipe == SplitFourierNufftRecipe(
        mode=mode, precision=precision, retain_weight=retain
    )
    assert REGISTRY.loads_plan(REGISTRY.dumps_plan(plan)) == plan
    selector = split_fourier_cuda_selector(
        mode=mode, precision=precision, retain_weight=retain
    )
    ctx = _context(512, 576, batch=1)
    assert selector.select(_context(448, 512)).plan.algorithm_id == "torch_factored"
    for run in (ctx, _context(2048, 512, batch=1536, execution_mode="cuda_graph")):
        alg, bound = validate_plan_context(REGISTRY, plan, run)
        assert alg.semantics_id == "split_fourier_nufft_v1"
        assert bound is None
        assert selector.select(run).plan == plan
    for unsupported in (
        _context(448, 512),
        _context(512, 448),
        _context(544, 512),
        _context(512, 544),
        _context(512, 512, batch=0),
        _context(512, 512, batch=2**31),
        _context(512, 512, atoms=2**31),
        replace(ctx, dtype=torch.bfloat16),
        replace(ctx, dtype=torch.float16, parameter_dtype=torch.float32),
        replace(ctx, dtype=torch.float64, parameter_dtype=torch.float32),
        replace(ctx, parameter_dtype=torch.bfloat16),
        replace(ctx, deterministic=True),
        replace(ctx, workspace_limit_bytes=1 << 40),
    ):
        assert not alg.supports(unsupported, plan.recipe).supported
    assert alg.supports(
        replace(ctx, dtype=torch.bfloat16, parameter_dtype=torch.float32), plan.recipe
    ).supported is (precision == "bf16")
    for autocast, tf32 in ((False, True), (True, False), (True, True)):
        policy = PrecisionPolicy(autocast=autocast, allow_tf32=tf32)
        expected = precision == "bf16" or (precision == "tf32" and not autocast)
        result = alg.supports(replace(ctx, precision=policy), plan.recipe)
        assert result.supported is expected


@pytest.mark.parametrize("mode", ("nufft_weight_compact", "nufft_weight_packed"))
def test_reduced_grid_rejects_invalid_recipes(mode):
    plan = ExecutionPlan(
        "cuda_split_fourier_nufft", "v1", SplitFourierNufftRecipe(mode=mode)
    )
    assert REGISTRY.loads_plan(REGISTRY.dumps_plan(plan)) == plan
    assert split_fourier_cuda_selector(mode=mode).select(_context(512, 512)).plan == plan
    invalid = replace(plan.recipe, precision="fp16")
    with pytest.raises(ValueError, match="precision"):
        REGISTRY.validate_plan(replace(plan, recipe=invalid))
    bad_retain = replace(plan.recipe, retain_weight=1)
    with pytest.raises(ValueError, match="retain_weight"):
        REGISTRY.validate_plan(replace(plan, recipe=bad_retain))


@pytest.mark.parametrize(
    "plan,retain",
    [
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8, False),
        (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8, True),
    ],
)
def test_packed_fp8_plan_contract(plan, retain):
    assert plan.recipe == SplitFourierNufftRecipe(
        mode="nufft_weight_packed", precision="fp8", retain_weight=retain
    )
    assert REGISTRY.loads_plan(REGISTRY.dumps_plan(plan)) == plan
    selector = split_fourier_cuda_selector(
        mode="nufft_weight_packed", precision="fp8", retain_weight=retain
    )
    ada = DeviceInfo("cuda", 0, "NVIDIA RTX 6000 Ada", (8, 9), 142)
    hopper = DeviceInfo("cuda", 0, "NVIDIA H100", (9, 0), 132)
    blackwell_dc = DeviceInfo("cuda", 0, "NVIDIA B200", (10, 0), 160)
    blackwell_ws = DeviceInfo("cuda", 0, "NVIDIA RTX PRO 6000 Blackwell", (12, 0), 188)
    ampere_a100 = DeviceInfo("cuda", 0, "NVIDIA A100-SXM4-80GB", (8, 0), 108)
    ampere_3090 = DeviceInfo("cuda", 0, "NVIDIA RTX 3090", (8, 6), 82)

    for dev in (ada, hopper, blackwell_dc, blackwell_ws):
        for no, ni in ((512, 576), (3072, 3072), (12288, 4096), (16384, 4096)):
            for dtype in (torch.float32, torch.bfloat16):
                for exec_mode in ("eager", "cuda_graph"):
                    ctx = _context(
                        no,
                        ni,
                        batch=16,
                        dtype=dtype,
                        parameter_dtype=torch.float32,
                        device=dev,
                        execution_mode=exec_mode,
                        precision=PrecisionPolicy(autocast=True, allow_tf32=True),
                    )
                    alg, bound = validate_plan_context(REGISTRY, plan, ctx)
                    assert alg.semantics_id == "split_fourier_nufft_v1"
                    assert bound is None
                    assert selector.select(ctx).plan == plan

    alg = REGISTRY.get(plan.algorithm_id, revision=plan.algorithm_revision)
    base_ada = _context(512, 576, batch=16, device=ada)
    for unsupported in (
        replace(base_ada, device=ampere_a100),
        replace(base_ada, device=ampere_3090),
        replace(base_ada, device=DeviceInfo("cuda", 0, "unknown", None, 1)),
        _context(448, 512, device=ada),
        _context(512, 544, device=ada),
        replace(base_ada, dtype=torch.bfloat16),
        replace(base_ada, dtype=torch.float16, parameter_dtype=torch.float32),
        replace(base_ada, dtype=torch.float64, parameter_dtype=torch.float32),
        replace(base_ada, parameter_dtype=torch.bfloat16),
        replace(base_ada, deterministic=True),
        replace(base_ada, workspace_limit_bytes=1 << 40),
    ):
        assert not alg.supports(unsupported, plan.recipe).supported
    assert selector.select(replace(base_ada, device=ampere_a100)).plan.algorithm_id == "torch_factored"

    for non_packed_mode in (
        "auto",
        "spectral_weight",
        "spatial_direct",
        "matrix_free",
        "nufft",
        "nufft_weight",
        "nufft_weight_compact",
    ):
        with pytest.raises(ValueError, match="precision"):
            split_fourier_cuda_selector(precision="fp8", mode=non_packed_mode)
    for bad_plan in (
        ExecutionPlan("cuda_split_fourier", "v1", SplitFourierCudaRecipe(mode="auto", precision="fp8")),
        ExecutionPlan(
            "cuda_split_fourier_nufft",
            "v1",
            SplitFourierNufftRecipe(mode="nufft_weight_compact", precision="fp8"),
        ),
    ):
        with pytest.raises(ValueError, match="precision"):
            REGISTRY.validate_plan(bad_plan)


def test_plan_json_roundtrip(tmp_path):
    plans = [
        *ALL_PLANS,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8,
        ExecutionPlan(
            "cuda_split_fourier",
            "v1",
            SplitFourierCudaRecipe(
                mode="spectral_weight", precision="fp32_exact", retain_weight=True
            ),
        ),
        ExecutionPlan(
            "cuda_split_fourier",
            "v1",
            SplitFourierCudaRecipe(
                mode="spatial_direct", precision="bf16", retain_weight=True
            ),
        ),
    ]
    path = tmp_path / "split_fourier_plan.json"
    for plan in plans:
        data = REGISTRY.dump_plan(plan)
        assert data == asdict(plan)
        assert REGISTRY.load_plan(data) == plan
        text = REGISTRY.dumps_plan(plan)
        assert json.loads(text) == data
        assert text == REGISTRY.dumps_plan(plan)
        restored = REGISTRY.loads_plan(text)
        assert restored == plan
        assert type(restored.recipe) is type(plan.recipe)
        path.write_text(text, encoding="utf-8")
        assert REGISTRY.loads_plan(path.read_bytes()) == plan


def test_invalid_recipes_rejected_on_validation_and_serialization():
    bad_plans = (
        (
            ExecutionPlan(
                "cuda_split_fourier", "v1", SplitFourierCudaRecipe(mode="invalid")
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier", "v1", SplitFourierCudaRecipe(mode="nufft")
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier", "v1", SplitFourierCudaRecipe(mode=123)
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier", "v1", SplitFourierCudaRecipe(precision="fp16")
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier", "v1", SplitFourierCudaRecipe(precision=0)
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier", "v1", SplitFourierCudaRecipe(retain_weight=1)
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier",
                "v1",
                SplitFourierCudaRecipe(mode="matrix_free", retain_weight=True),
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier", "v1", SplitFourierNufftRecipe(mode="nufft")
            ),
            TypeError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier_nufft", "v1", SplitFourierCudaRecipe(mode="auto")
            ),
            TypeError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier_nufft",
                "v1",
                SplitFourierNufftRecipe(mode="matrix_free"),
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier_nufft",
                "v1",
                SplitFourierNufftRecipe(precision="fp64"),
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier_nufft",
                "v1",
                SplitFourierNufftRecipe(retain_weight=True),
            ),
            ValueError,
        ),
        (
            ExecutionPlan(
                "cuda_split_fourier_nufft",
                "v1",
                SplitFourierNufftRecipe(retain_weight=0),
            ),
            ValueError,
        ),
    )
    ctx = _context()
    for bad_plan, exc_type in bad_plans:
        with pytest.raises(exc_type):
            REGISTRY.validate_plan(bad_plan)
        with pytest.raises(exc_type):
            REGISTRY.dumps_plan(bad_plan)
        with pytest.raises(exc_type):
            validate_plan_context(REGISTRY, bad_plan, ctx)


def test_supports_ampere_through_blackwell_eager_and_graph():
    for cc in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
        for execution_mode in ("eager", "cuda_graph"):
            ctx = _context(
                device=DeviceInfo("cuda", 0, f"SM{cc[0]}{cc[1]}", cc, 80),
                execution_mode=execution_mode,
            )
            for plan in ALL_PLANS:
                alg, bound = validate_plan_context(REGISTRY, plan, ctx)
                assert alg.supports(ctx, plan.recipe).supported
                assert isinstance(bound, int) and bound > 0


def test_supports_rejects_invalid_runtime_contexts():
    cases = (
        ({"deterministic": True}, "nondeterministic"),
        ({"dtype": torch.float64}, "float32"),
        ({"dtype": torch.float16}, "float32"),
        ({"dtype": torch.bfloat16}, "float32"),
        ({"device": DeviceInfo("cpu")}, "CUDA"),
        ({"device": DeviceInfo("cuda", 0, "T4", (7, 5), 40)}, "compute capability"),
        ({"device": DeviceInfo("cuda", 0, "V100", (7, 0), 80)}, "compute capability"),
        ({"device": DeviceInfo("cuda", 0, "Unknown", None, 80)}, "compute capability"),
        ({"parameter_dim": 4}, r"\[atoms, 5\]"),
        ({"input_strides": (1, 128)}, "contiguous"),
        ({"input_shape": (0, 64), "input_strides": (64, 1)}, "empty"),
        ({"atom_count": 0}, "empty"),
    )
    for overrides, match in cases:
        ctx = _context(**overrides)
        for plan in (
            SPLIT_FOURIER_CUDA_AUTO_FP32,
            SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
            SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32,
            SPLIT_FOURIER_CUDA_NUFFT_FP32,
        ):
            alg = REGISTRY.get(plan.algorithm_id, revision=plan.algorithm_revision)
            res = alg.supports(ctx, plan.recipe)
            assert not res.supported
            assert any(match.lower() in r.lower() for r in res.reasons) or (
                match == r"\[atoms, 5\]"
                and any("[atoms, 5]" in r for r in res.reasons)
            )


def test_supports_rejects_invalid_charts_and_kernels():
    valid_grid = chart_presets.regular_grid(64)
    bad_operators = [
        OperatorSpec(
            layout=ChartPairSpec(
                output_chart=chart_presets.regular_grid(64, origin=1.0),
                input_chart=valid_grid,
            ),
            kernel=kernels.split_fourier(),
        ),
        OperatorSpec(
            layout=ChartPairSpec(
                output_chart=chart_presets.regular_grid(64, spacing=2.0),
                input_chart=valid_grid,
            ),
            kernel=kernels.split_fourier(),
        ),
        OperatorSpec(
            layout=ChartPairSpec(
                output_chart=chart_presets.regular_grid(64, geometry="flat_torus"),
                input_chart=valid_grid,
            ),
            kernel=kernels.split_fourier(),
        ),
        OperatorSpec(
            layout=ChartPairSpec(
                output_chart=chart_presets.regular_grid((8, 8)),
                input_chart=valid_grid,
            ),
            kernel=kernels.split_fourier(),
        ),
        OperatorSpec(
            layout=ChartPairSpec(
                output_chart=chart_presets.regular_grid(4),
                input_chart=valid_grid,
            ),
            kernel=kernels.split_fourier(),
        ),
        OperatorSpec(
            layout=ChartPairSpec(
                output_chart=chart_presets.regular_grid(10),
                input_chart=valid_grid,
            ),
            kernel=kernels.split_fourier(),
        ),
        OperatorSpec(
            layout=SingleChartSpec(chart=chart_presets.regular_grid((8, 8))),
            kernel=kernels.radial(kernels.point(GaussianSpec(), sigma=1.0)),
        ),
        OperatorSpec(
            layout=ChartPairSpec(output_chart=valid_grid, input_chart=valid_grid),
            kernel=kernels.product(kernels.point(GaussianSpec(), sigma=1.0)),
        ),
    ]
    for op in bad_operators:
        ctx = _context(
            operator=op,
            input_shape=(16, op.in_features),
            input_strides=(op.in_features, 1),
        )
        for plan in (SPLIT_FOURIER_CUDA_AUTO_FP32, SPLIT_FOURIER_CUDA_NUFFT_FP32):
            alg = REGISTRY.get(plan.algorithm_id, revision=plan.algorithm_revision)
            assert not alg.supports(ctx, plan.recipe).supported


def test_supports_precision_autocast_and_tf32_matrix():
    policies = {
        "strict": PrecisionPolicy(autocast=False, allow_tf32=False),
        "tf32": PrecisionPolicy(autocast=False, allow_tf32=True),
        "autocast": PrecisionPolicy(autocast=True, allow_tf32=False),
        "autocast_tf32": PrecisionPolicy(autocast=True, allow_tf32=True),
    }
    cases = [
        (SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32, {"strict": True, "tf32": False, "autocast": False, "autocast_tf32": False}),
        (SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32, {"strict": True, "tf32": True, "autocast": False, "autocast_tf32": False}),
        (SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16, {"strict": True, "tf32": True, "autocast": True, "autocast_tf32": True}),
        (SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32, {"strict": True, "tf32": False, "autocast": False, "autocast_tf32": False}),
        (SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32, {"strict": True, "tf32": True, "autocast": False, "autocast_tf32": False}),
        (SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16, {"strict": True, "tf32": True, "autocast": True, "autocast_tf32": True}),
        (SPLIT_FOURIER_CUDA_NUFFT_FP32, {"strict": True, "tf32": False, "autocast": False, "autocast_tf32": False}),
        (SPLIT_FOURIER_CUDA_NUFFT_TF32, {"strict": True, "tf32": True, "autocast": False, "autocast_tf32": False}),
        (SPLIT_FOURIER_CUDA_NUFFT_BF16, {"strict": True, "tf32": True, "autocast": True, "autocast_tf32": True}),
    ]
    for plan, expected in cases:
        alg = REGISTRY.get(plan.algorithm_id, revision=plan.algorithm_revision)
        for name, pol in policies.items():
            res = alg.supports(_context(precision=pol), plan.recipe)
            assert res.supported is expected[name], (plan, name, res.reasons)


def test_supports_native_bf16_activation_io_contract():
    from torchcst._backends.cuda.algorithms.linear.split_fourier import (
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_TF32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16,
    )
    from torchcst._backends.torch.algorithms.linear.plans import (
        TORCH_FACTORED_LINEAR,
        TORCH_MATERIALIZED_LINEAR,
    )
    from torchcst.operators.context import context_from_tensors
    from torchcst.operators.execution import LinearBinding, LinearInputs, validate_linear_inputs

    bf16_ctx = _context(
        no=512,
        ni=512,
        dtype=torch.bfloat16,
        parameter_dtype=torch.float32,
        precision=PrecisionPolicy(autocast=False, allow_tf32=False),
    )
    bf16_ac_ctx = _context(
        no=512,
        ni=512,
        dtype=torch.bfloat16,
        parameter_dtype=torch.float32,
        precision=PrecisionPolicy(autocast=True, allow_tf32=True),
    )
    bad_param_ctx = _context(
        no=512, ni=512, dtype=torch.bfloat16, parameter_dtype=torch.bfloat16
    )
    bad_fp16_ctx = _context(
        no=512, ni=512, dtype=torch.float16, parameter_dtype=torch.float32
    )

    for plan in (
        SPLIT_FOURIER_CUDA_AUTO_BF16,
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16,
    ):
        alg = REGISTRY.get(plan.algorithm_id, revision=plan.algorithm_revision)
        assert alg.supports(bf16_ctx, plan.recipe).supported, plan
        assert alg.supports(bf16_ac_ctx, plan.recipe).supported, plan
        assert not alg.supports(bad_param_ctx, plan.recipe).supported, plan
        assert not alg.supports(bad_fp16_ctx, plan.recipe).supported, plan

    for plan in (
        SPLIT_FOURIER_CUDA_AUTO_FP32,
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_TF32,
        TORCH_FACTORED_LINEAR,
        TORCH_MATERIALIZED_LINEAR,
    ):
        alg = REGISTRY.get(plan.algorithm_id, revision=plan.algorithm_revision)
        assert not alg.supports(bf16_ctx, plan.recipe).supported, plan

    # Tensor validation & context construction accept (bf16 x, fp32 p) and reject
    # unsupported dtype pairs cleanly.
    op = _operator(16, 16)
    p = torch.zeros(4, 5, dtype=torch.float32)
    binding = LinearBinding(op, p)
    x_bf16 = torch.zeros(2, 16, dtype=torch.bfloat16)
    validate_linear_inputs(binding, LinearInputs(x_bf16))
    ctx = context_from_tensors(op, x_bf16, p)
    assert ctx.dtype == torch.bfloat16 and ctx.parameter_dtype == torch.float32
    for bad_x in (
        torch.zeros(2, 16, dtype=torch.float64),
        torch.zeros(2, 16, dtype=torch.float16),
    ):
        with pytest.raises(ValueError, match="dtype"):
            validate_linear_inputs(binding, LinearInputs(bad_x))
        with pytest.raises(ValueError, match="dtype"):
            context_from_tensors(op, bad_x, p)
    with pytest.raises(ValueError, match="dtype"):
        context_from_tensors(
            op, torch.zeros(2, 16, dtype=torch.float32), p.bfloat16()
        )


def test_workspace_bounds_and_auto_routing():
    alg = REGISTRY.get("cuda_split_fourier", revision="v1")
    auto_recipe = SplitFourierCudaRecipe(mode="auto", precision="fp32_exact")
    sw_recipe = SplitFourierCudaRecipe(mode="spectral_weight", precision="fp32_exact")
    mf_recipe = SplitFourierCudaRecipe(mode="matrix_free", precision="fp32_exact")

    # Small/medium width + sufficient batch -> spectral_weight
    assert resolve_exact_mode(256, 256, 512, auto_recipe) == "spectral_weight"
    assert resolve_exact_mode(512, 512, 256, auto_recipe) == "spectral_weight"
    # Small batch -> matrix_free
    assert resolve_exact_mode(512, 512, 64, auto_recipe) == "matrix_free"
    # Wide width -> matrix_free
    assert resolve_exact_mode(1024, 1024, 1024, auto_recipe) == "matrix_free"

    # Tight workspace limit forces auto -> matrix_free when matrix_free fits
    ctx_mid = _context(no=512, ni=512, batch=256)
    sw_bound = alg.workspace_bound(ctx_mid, sw_recipe)
    mf_bound = alg.workspace_bound(ctx_mid, mf_recipe)
    assert mf_bound < sw_bound
    tight = mf_bound + 1024
    assert tight < sw_bound
    assert resolve_exact_mode(512, 512, 256, auto_recipe, tight) == "matrix_free"

    ctx_tight = replace(ctx_mid, workspace_limit_bytes=tight)
    assert alg.supports(ctx_tight, auto_recipe).supported
    assert not alg.supports(ctx_tight, sw_recipe).supported
    assert alg.supports(ctx_tight, mf_recipe).supported

    ctx_too_small = replace(ctx_mid, workspace_limit_bytes=mf_bound - 1)
    res = alg.supports(ctx_too_small, auto_recipe)
    assert not res.supported
    assert any("workspace limit" in r for r in res.reasons)
    with pytest.raises(ValueError, match="workspace limit"):
        validate_plan_context(REGISTRY, SPLIT_FOURIER_CUDA_AUTO_FP32, ctx_too_small)

    # At LLM widths, matrix_free scratch is O(B * (no + ni)) << O(no * ni)
    ctx_wide = _context(no=4096, ni=4096, batch=64, atoms=4096 * 8)
    assert alg.workspace_bound(ctx_wide, mf_recipe) < alg.workspace_bound(ctx_wide, sw_recipe) // 10


def test_selector_falls_back_to_torch_on_cpu():
    selector = split_fourier_cuda_selector(precision="fp32_exact", mode="auto")
    g = chart_presets.regular_grid(16)
    layer = CSTLinear(g, g, atoms=32, kernel=kernels.split_fourier(), selector=selector)
    x = torch.randn(4, 16, requires_grad=True)
    y = layer(x)
    torch.testing.assert_close(y, layer.operator.apply(x))

    nufft_sel = split_fourier_cuda_selector(precision="fp32_exact", mode="nufft")
    layer_nufft = CSTLinear(g, g, atoms=32, kernel=kernels.split_fourier(), selector=nufft_sel)
    torch.testing.assert_close(layer_nufft(x), layer_nufft.operator.apply(x))

    with pytest.raises(ValueError):
        split_fourier_cuda_selector(mode="unknown")
    with pytest.raises(ValueError):
        split_fourier_cuda_selector(precision="fp64")
    with pytest.raises(ValueError):
        split_fourier_cuda_selector(mode="matrix_free", retain_weight=True)


def test_lazy_catalog_and_metadata_imports_load_no_cuda_or_triton():
    code = (
        "import sys; "
        "from torchcst._backends.catalog import get_registry; "
        "from torchcst._backends.cuda.algorithms.linear.split_fourier import ("
        "    SPLIT_FOURIER_CUDA_AUTO_FP32, SPLIT_FOURIER_CUDA_NUFFT_FP32, split_fourier_cuda_selector"
        "); "
        "reg = get_registry(); "
        "assert reg.loads_plan(reg.dumps_plan(SPLIT_FOURIER_CUDA_AUTO_FP32)) == SPLIT_FOURIER_CUDA_AUTO_FP32; "
        "assert reg.loads_plan(reg.dumps_plan(SPLIT_FOURIER_CUDA_NUFFT_FP32)) == SPLIT_FOURIER_CUDA_NUFFT_FP32; "
        "split_fourier_cuda_selector(); "
        "assert 'triton' not in sys.modules; "
        "assert 'torch.utils.cpp_extension' not in sys.modules; "
        "assert 'torchcst._backends.cuda.algorithms.linear.split_fourier.executor' not in sys.modules"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_arch_tag_selection_logic():
    from torchcst._backends.cuda.algorithms.linear.split_fourier.executor import (
        _select_arch_tag,
    )

    assert _select_arch_tag((8, 0), (12, 4)) == "80"
    assert _select_arch_tag((8, 6), (12, 4)) == "86"
    assert _select_arch_tag((8, 9), (12, 4)) == "89"
    assert _select_arch_tag((9, 0), (12, 4)) == "90a"
    assert _select_arch_tag((10, 0), (12, 8)) == "100a"
    assert _select_arch_tag((12, 0), (12, 8)) == "120a"
    assert _select_arch_tag((12, 0), (12, 6)) == "90a"


@covering_parametrize(
    [
        ("mode", ["lambda_reg", "tr_wscale", "tr_gain", "tr_gain_sq"]),
        ("no,ni", [(8, 8), (12, 16)]),
    ]
)
def test_cpu_split_fourier_trust_adam_matches_fp64_jacobian_oracle(mode, no, ni):
    torch.manual_seed(808 + no + ni)
    layer = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=4,
        kernel=kernels.split_fourier(),
        dtype=torch.float64,
        device="cpu",
    )
    lr, beta1, beta2, eps, lam = 0.02, 0.8, 0.95, 1e-8, 0.7
    opt = SplitFourierTrustAdam(
        [layer], mode=mode, lam=lam, lr=lr, betas=(beta1, beta2), eps=eps, fused=False
    )
    p_ref = layer.atoms.p.detach().clone()
    m_ref = torch.zeros_like(p_ref)
    v_ref = torch.zeros_like(p_ref)
    for t in range(1, 5):
        g = torch.sin(
            1.1 * t + torch.arange(p_ref.numel(), dtype=torch.float64).view_as(p_ref)
        )
        layer.atoms.p.grad = g.clone()
        opt.step()
        p_ref, m_ref, v_ref = _trust_adam_oracle_step(
            p_ref,
            g,
            m_ref,
            v_ref,
            t,
            no,
            ni,
            mode=mode,
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            lam=lam,
        )
        torch.testing.assert_close(layer.atoms.p.detach(), p_ref, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(opt.state[layer.atoms.p]["exp_avg"], m_ref, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(opt.state[layer.atoms.p]["exp_avg_sq"], v_ref, rtol=1e-12, atol=1e-12)


def test_cpu_closed_form_transport_overlap_matches_explicit_spectral_sum():
    from torchcst._backends.torch.updates import fourier_moments

    dcs = torch.tensor(
        [0.0, 1e-12, -1e-12, 1e-5, -1e-5, 1.0, -1.0, 5000.0, -5000.0],
        dtype=torch.float64,
    )
    for width in (8, 12, 64, 512, 4096):
        torch.manual_seed(909 + width)
        old_c = torch.randn(len(dcs), dtype=torch.float64) * 3.0
        old_s = torch.linspace(-2.5, 2.7, len(dcs), dtype=torch.float64)
        new_s = old_s + torch.linspace(-0.8, 1.1, len(dcs), dtype=torch.float64)
        old = torch.stack((old_c, old_s), dim=1)
        new = torch.stack((old_c + dcs, new_s), dim=1)

        actual = fourier_moments._overlap(new, old, width)
        expected = _explicit_spectral_overlap_fp64(new, old, width)
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@covering_parametrize(
    [
        ("width", [8, 12, 64, 512, 4096]),
        ("cls", [CSTAdam, CSTAdamW, CSTRMSprop]),
    ]
)
def test_cpu_moment_optimizers_closed_form_transport_extreme_dc(width, cls):
    torch.manual_seed(950 + width)
    op = CSTLinear(
        chart_presets.regular_grid(width),
        chart_presets.regular_grid(width),
        atoms=4,
        kernel=kernels.split_fourier(),
        dtype=torch.float64,
        device="cpu",
    )
    p = op.atoms.p
    with torch.no_grad():
        p[:, 0] = torch.tensor([0.5, -0.7, 0.9, -0.4], dtype=torch.float64)
        p[:, 2] = torch.tensor([0.2, -0.8, 1.3, -1.7], dtype=torch.float64)
        p[:, 4] = torch.tensor([-0.3, 0.9, -1.1, 0.6], dtype=torch.float64)

    is_adam = cls is not CSTRMSprop
    kwargs = {"movement_penalty": 0.0, "transport_second": True, "eps": 1e-8}
    if is_adam:
        kwargs.update(betas=(0.7, 0.9), transport_first=True)
    else:
        kwargs.update(alpha=0.9)
    if cls is CSTAdamW:
        kwargs["amplitude_weight_decay"] = 0.0

    # Test tiny (1e-12), small (1e-5), unit (1.0), and huge (5000.0) center jumps
    lrs = (1e-12, 1e-5, 1.0, 5000.0)
    opt = cls(op.parameters(), model=op, lr=lrs[0], **kwargs)
    old = p.detach().clone()
    m = torch.zeros_like(old)
    v = torch.zeros_like(old)
    for t, lr in enumerate(lrs, start=1):
        for group in opt.param_groups:
            group["lr"] = lr
        g = torch.tensor(
            [
                [0.0, 1.0, 0.25, -1.0, -0.15],
                [0.0, -1.0, -0.3, 1.0, 0.4],
                [0.0, 0.5, 0.1, -0.5, 0.2],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float64,
        )
        p.grad = g.clone()
        expected, m_next, v_next = _moment_oracle_step_fp64(
            old,
            g,
            m,
            v,
            t,
            width,
            width,
            is_adam=is_adam,
            lr=lr,
            betas=(0.7, 0.9),
            alpha=0.9,
            eps=1e-8,
            penalty=0.0,
            decay=0.0,
            transport_first=is_adam,
            transport_second=True,
            use_explicit_jacobian=False,
        )
        opt.step()
        torch.testing.assert_close(p.detach(), expected, atol=1e-10, rtol=1e-12)
        # Verify transport itself matches the explicit FP64 spectral sum using the
        # exact realized post-step parameter `p.detach()`. For lr <= 1.0 we enforce
        # strict < 1e-12; at lr=5000.0 (|dc| ~ 5000), phase = dc * freq ~ 1.5e4 has
        # O(dc * eps_fp64) ~ 1e-11 conditioning in naive explicit cos(dc * freq).
        tol_abs, tol_rel = (1e-12, 1e-12) if lr <= 1.0 else (1e-10, 1e-11)
        m_pre = 0.7 * m + 0.3 * g if is_adam else m
        v_pre = 0.9 * v + 0.1 * g.square()
        transfer_exact = _explicit_spectral_transfer_fp64(p.detach(), old, width, width)
        m_exact = (transfer_exact @ m_pre.unsqueeze(-1)).squeeze(-1) if is_adam else m_pre
        v_exact = (
            transfer_exact @ torch.diag_embed(v_pre) @ transfer_exact.mT
        ).diagonal(dim1=1, dim2=2)
        if is_adam:
            torch.testing.assert_close(
                opt.state[p]["exp_avg"], m_exact, atol=tol_abs, rtol=tol_rel
            )
            torch.testing.assert_close(
                opt.state[p]["exp_avg"], m_next, atol=1e-9, rtol=1e-9
            )
        torch.testing.assert_close(
            opt.state[p]["exp_avg_sq" if is_adam else "square_avg"],
            v_exact,
            atol=tol_abs,
            rtol=tol_rel,
        )
        torch.testing.assert_close(
            opt.state[p]["exp_avg_sq" if is_adam else "square_avg"],
            v_next,
            atol=1e-9,
            rtol=1e-9,
        )
        old, m, v = p.detach().clone(), m_exact, v_exact


# -----------------------------------------------------------------------------
# CUDA Tests (Oracle, Shapes, Edge Cases, CUDA Graphs, Fused Optimizers)
# -----------------------------------------------------------------------------


def _make_cuda_layer(no: int, ni: int, atoms: int, plan: ExecutionPlan) -> CSTLinear:
    selector = FixedSelector(plan, registry=REGISTRY)
    return CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        selector=selector,
        dtype=torch.float32,
        device="cuda",
    )


def _tolerances(mode: str, precision: str) -> tuple[float, float, float]:
    """Return max relative L2 tolerances for (Y, dX, grad_p)."""
    if mode == "nufft":
        if precision == "fp32_exact":
            return (1e-4, 1e-4, 2e-4)
        if precision == "tf32":
            return (5e-3, 5e-3, 8e-3)
        return (4e-2, 4e-2, 5e-2)
    if precision == "fp32_exact":
        return (5e-5, 5e-5, 1e-4)
    if precision == "tf32":
        return (5e-3, 5e-3, 8e-3)
    return (3.5e-2, 3.5e-2, 5e-2)


@requires_cuda
def test_cuda_debug_transforms_and_arch_info():
    from torchcst._backends.cuda.algorithms.linear.split_fourier.executor import (
        get_extension,
    )

    ext = get_extension()
    sm_arch, cuda_ver = ext.arch_info()
    assert sm_arch >= 80
    assert cuda_ver > 0

    torch.manual_seed(11)
    for n in (8, 12, 16, 24, 64, 128, 256, 512):
        x = torch.randn(17, n, device="cuda", dtype=torch.float32)
        x_hat = ext.debug_spatial_to_spectral(x)
        x_rec = ext.debug_spectral_to_spatial(x_hat)
        assert _rel_l2(x_rec, x) < 1e-5

    p = torch.randn(64, 5, device="cuda", dtype=torch.float32)
    w_hat = ext.debug_spectral_weight(p, 12, 16, 0)
    w_from_spec = ext.debug_spectral_weight_to_spatial(w_hat)
    w_spatial = ext.debug_spatial_weight(p, 12, 16, 0)
    w_ref = _oracle_weight(p, 12, 16)
    assert _rel_l2(w_from_spec, w_ref) < 2e-5
    assert _rel_l2(w_spatial, w_ref) < 2e-5


@requires_cuda
@pytest.mark.parametrize(
    "plan",
    [
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32,
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_TF32,
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16,
        SPLIT_FOURIER_CUDA_NUFFT_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_TF32,
        SPLIT_FOURIER_CUDA_NUFFT_BF16,
    ],
)
def test_cuda_all_modes_and_precisions_vs_fp64_oracle(plan):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(101)
        no, ni, batch, atoms = 64, 64, 96, 256
        layer = _make_cuda_layer(no, ni, atoms, plan)
        with torch.no_grad():
            layer.atoms.p.copy_(torch.randn(atoms, 5, device="cuda") * 2.0)
        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
        y = layer(x)
        dy = torch.randn_like(y)
        dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
        y64 = _oracle_linear(x64, p64, no, ni)
        dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

        tol_y, tol_dx, tol_dp = _tolerances(plan.recipe.mode, plan.recipe.precision)
        assert y.isfinite().all() and dx.isfinite().all() and dp.isfinite().all()
        assert _rel_l2(y, y64) < tol_y
        assert _rel_l2(dx, dx64) < tol_dx
        assert _rel_l2(dp, dp64) < tol_dp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@covering_parametrize(
    [
        (
            "no,ni,batch",
            [
                (8, 8, 12),
                (12, 16, 20),
                (16, 12, 5),   # small batch exercises spectral-domain matmul shortcut
                (64, 64, 16),  # small batch < min(no, ni) // 2
                (64, 64, 96),  # larger batch >= min(no, ni) // 2
                (128, 128, 96),
                (256, 256, 160),
                (128, 256, 96),
                (512, 512, 256),
            ],
        ),
        (
            "plan",
            [
                SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
                SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
                SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
                SPLIT_FOURIER_CUDA_NUFFT_FP32,
            ],
        ),
    ]
)
def test_cuda_shapes_square_rectangular_and_non_pow2(no, ni, batch, plan):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(202 + no * 17 + ni)
        atoms = min(no * ni, max(32, 4 * max(no, ni)))
        layer = _make_cuda_layer(no, ni, atoms, plan)
        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
        y = layer(x)
        dy = torch.randn_like(y)
        dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
        y64 = _oracle_linear(x64, p64, no, ni)
        dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

        tol_y, tol_dx, tol_dp = _tolerances(plan.recipe.mode, plan.recipe.precision)
        assert _rel_l2(y, y64) < tol_y
        assert _rel_l2(dx, dx64) < tol_dx
        assert _rel_l2(dp, dp64) < tol_dp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@pytest.mark.parametrize(
    "plan",
    [
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_FP32,
    ],
)
def test_cuda_edge_cases_zero_amp_singularities_and_huge_centers(plan):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(303)
        no, ni, atoms, batch = 16, 12, 16, 20
        layer = _make_cuda_layer(no, ni, atoms, plan)
        with torch.no_grad():
            p = torch.randn(atoms, 5, device="cuda", dtype=torch.float32)
            # Zero-amplitude atoms: d_amp nonzero, d_c and d_s strictly zero.
            p[0, 0] = 0.0
            p[1, 0] = 0.0
            # Exact removable singularities: c = j * speed(n) and (j + n) * speed(n).
            p[2, 1] = 0.0 * speed(no)
            p[2, 3] = 3.0 * speed(ni)
            p[3, 1] = float(no + 5) * speed(no)
            p[3, 3] = float(ni + 7) * speed(ni)
            p[4, 1] = float(-4) * speed(no)
            p[4, 3] = float(-ni) * speed(ni)
            # Huge centers testing modular range reduction.
            p[5, 1] = 5000.0
            p[5, 3] = -5000.0
            p[6, 1] = -5000.0
            p[6, 3] = 5000.0
            layer.atoms.p.copy_(p)

        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
        y = layer(x)
        dy = torch.randn_like(y)
        dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
        y64 = _oracle_linear(x64, p64, no, ni)
        dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

        assert y.isfinite().all() and dx.isfinite().all() and dp.isfinite().all()
        # Zero amplitude -> zero center/phase gradients, non-degenerate amplitude gradient
        torch.testing.assert_close(dp[:2, 1:], torch.zeros_like(dp[:2, 1:]), atol=0, rtol=0)
        assert dp[:2, 0].abs().sum().item() > 0.0

        tol_y, tol_dx, tol_dp = _tolerances(plan.recipe.mode, plan.recipe.precision)
        assert _rel_l2(y, y64) < tol_y
        assert _rel_l2(dx, dx64) < tol_dx
        assert _rel_l2(dp, dp64) < tol_dp * 2.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@pytest.mark.parametrize(
    "plan",
    [
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
        ExecutionPlan(
            "cuda_split_fourier",
            "v1",
            SplitFourierCudaRecipe(
                mode="spectral_weight", precision="fp32_exact", retain_weight=True
            ),
        ),
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_FP32,
    ],
)
def test_cuda_requires_grad_combinations_and_zero_retained_weight(plan):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        no, ni, batch, atoms = 32, 32, 48, 96
        op = _operator(no, ni)
        tol_y, tol_dx, tol_dp = _tolerances(plan.recipe.mode, plan.recipe.precision)
        for req_x, req_p in ((True, True), (True, False), (False, True), (False, False)):
            torch.manual_seed(404)
            p = torch.randn(
                atoms, 5, device="cuda", dtype=torch.float32, requires_grad=req_p
            )
            x = torch.randn(
                batch, ni, device="cuda", dtype=torch.float32, requires_grad=req_x
            )
            binding = LinearBinding(op, p)
            y = Dispatcher(registry=REGISTRY).run(binding, LinearInputs(x), plan=plan)

            # Verify zero retained dense W when retain_weight=False
            if (req_x or req_p) and not plan.recipe.retain_weight:
                saved = getattr(y.grad_fn, "saved_tensors", ())
                assert all(tuple(t.shape) != (no, ni) for t in saved)

            x64 = x.detach().to(torch.float64).requires_grad_(req_x)
            p64 = p.detach().to(torch.float64).requires_grad_(req_p)
            y64 = _oracle_linear(x64, p64, no, ni)
            assert _rel_l2(y, y64) < tol_y

            if req_x or req_p:
                dy = torch.randn_like(y)
                y.backward(dy)
                y64.backward(dy.to(torch.float64))
                if req_x:
                    assert x.grad is not None and _rel_l2(x.grad, x64.grad) < tol_dx
                else:
                    assert x.grad is None
                if req_p:
                    assert p.grad is not None and _rel_l2(p.grad, p64.grad) < tol_dp
                else:
                    assert p.grad is None
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@pytest.mark.parametrize(
    "plan",
    [
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_FP32,
    ],
)
def test_cuda_graph_capture_and_4_step_replay_parity(plan):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        n = 64
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.manual_seed(505)
            model = nn.ModuleList(
                _make_cuda_layer(n, n, 7 * n, plan) for _ in range(2)
            )
            opt = torch.optim.Adam(model.parameters(), lr=0.01, capturable=True, fused=True)
            x = torch.randn(4, 16, n, device="cuda", requires_grad=True)
            target = torch.randint(16, (4, 4, 16), device="cuda")

            def step_fn():
                opt.zero_grad(set_to_none=True)
                x.grad = None
                q, k = [op(x).view(4, 16, 4, n // 4).transpose(1, 2) for op in model]
                logits = (q @ k.transpose(-1, -2)) / math.sqrt(n // 4)
                loss = F.cross_entropy(logits.flatten(0, 2), target.flatten())
                loss.backward()
                opt.step()
                return loss

            for _ in range(3):
                step_fn()

            before = [
                v.detach().clone()
                for p in model.parameters()
                for v in (p, *opt.state[p].values())
            ]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured_loss = step_fn()

            for _ in range(4):
                graph.replay()
            graph_out = [
                v.detach().clone()
                for p in model.parameters()
                for v in (p, *opt.state[p].values())
            ] + [x.grad.clone(), captured_loss.clone()]

            with torch.no_grad():
                live = [
                    v for p in model.parameters() for v in (p, *opt.state[p].values())
                ]
                for v, b in zip(live, before, strict=True):
                    v.copy_(b)

            for _ in range(4):
                eager_loss = step_fn()
            eager_out = [
                v.detach().clone()
                for p in model.parameters()
                for v in (p, *opt.state[p].values())
            ] + [x.grad.clone(), eager_loss.clone()]

            for a, b in zip(graph_out, eager_out, strict=True):
                assert a.isfinite().all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        stream.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _fp64_jacobian_metric(p64: torch.Tensor, n: int) -> torch.Tensor:
    jac = torch.autograd.functional.jacobian(lambda z: _oracle_weight(z, n, n), p64)
    return jac.square().sum((0, 1))


@requires_cuda
@pytest.mark.parametrize("direction", ["power", "current"])
def test_cuda_split_fourier_adam_vs_fp64_oracle_and_graph_replay(direction):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        n, atoms = 8, 6
        torch.manual_seed(606)
        q = _make_cuda_layer(n, n, atoms, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32)
        k = _make_cuda_layer(n, n, atoms, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32)
        pair = (q.atoms.p, k.atoms.p)
        opt = SplitFourierAdam(
            [(q, k)], direction=direction, lr=0.02, betas=(0.75, 0.98), eps=1e-8,
            capturable=True, fused=True,
        )

        # Independent FP64 reference
        ref = [p.detach().to(torch.float64).clone().requires_grad_() for p in pair]
        adam_ref = torch.optim.Adam(ref, lr=0.02, betas=(0.75, 0.98), eps=1e-8)

        for t in range(1, 5):
            old64 = torch.stack(ref).detach()
            for idx, (p, r) in enumerate(zip(pair, ref, strict=True)):
                g64 = torch.sin(
                    1.3 * t + idx + torch.arange(p.numel(), device="cuda", dtype=torch.float64).view_as(p)
                )
                p.grad = g64.to(torch.float32)
                r.grad = g64
            adam_ref.step()
            opt.step()

            if direction == "power":
                d = torch.stack([_fp64_jacobian_metric(x, n) for x in old64])
                proposal = torch.stack(ref).detach() - old64
                rms = torch.stack([adam_ref.state[r]["exp_avg_sq"] for r in ref]) / (1 - 0.98**t)
                current = -torch.stack([r.grad for r in ref]) / (rms.sqrt() + 1e-8)

                def length(u, d=d):
                    return (d.sqrt() * u).norm()

                tau = (old64[:, :, 0].square().sum(1) / n).prod()
                v = proposal / length(proposal) + tau * current / length(current)
                expected = old64 + v * length(proposal) / length(v)
            else:
                g_flat = torch.cat([r.grad.reshape(-1) for r in ref])
                v_flat = torch.cat([adam_ref.state[r]["exp_avg_sq"].reshape(-1) for r in ref]) / (1 - 0.98**t)
                m_mat = torch.diag(v_flat.sqrt() + 1e-8)
                proposal_flat = torch.cat([r.detach().reshape(-1) for r in ref]) - old64.reshape(-1)
                current_flat = torch.linalg.solve(m_mat, -g_flat)

                def mlen(u, m_mat=m_mat):
                    return (u @ m_mat @ u).sqrt()

                step_flat = current_flat * mlen(proposal_flat) / mlen(current_flat)
                expected = (old64.reshape(-1) + step_flat).view_as(old64)

            for p, r, exp in zip(pair, ref, expected, strict=True):
                torch.testing.assert_close(p.to(torch.float64), exp, rtol=1e-4, atol=1e-4)
                with torch.no_grad():
                    r.copy_(exp)

        # CUDA Graph 4-step replay parity for SplitFourierAdam
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            x = torch.randn(4, 16, 64, device="cuda", requires_grad=True)
            target = torch.randint(16, (4, 4, 16), device="cuda")
            qg = _make_cuda_layer(64, 64, 7 * 64, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32)
            kg = _make_cuda_layer(64, 64, 7 * 64, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32)
            opt_g = SplitFourierAdam(
                [(qg, kg)], direction=direction, lr=0.01, capturable=True, fused=True
            )

            def step_fn():
                opt_g.zero_grad(set_to_none=True)
                x.grad = None
                qo = qg(x).view(4, 16, 4, 16).transpose(1, 2)
                ko = kg(x).view(4, 16, 4, 16).transpose(1, 2)
                loss = F.cross_entropy(((qo @ ko.transpose(-1, -2)) / 4.0).flatten(0, 2), target.flatten())
                loss.backward()
                opt_g.step()
                return loss

            for _ in range(3):
                step_fn()
            before = [
                v.detach().clone()
                for p in (qg.atoms.p, kg.atoms.p)
                for v in (p, *opt_g.state[p].values())
            ]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                gl = step_fn()
            for _ in range(4):
                graph.replay()
            graph_vals = [
                v.detach().clone()
                for p in (qg.atoms.p, kg.atoms.p)
                for v in (p, *opt_g.state[p].values())
            ] + [gl.clone()]
            with torch.no_grad():
                live = [
                    v
                    for p in (qg.atoms.p, kg.atoms.p)
                    for v in (p, *opt_g.state[p].values())
                ]
                for v, b in zip(live, before, strict=True):
                    v.copy_(b)
            for _ in range(4):
                el = step_fn()
            eager_vals = [
                v.detach().clone()
                for p in (qg.atoms.p, kg.atoms.p)
                for v in (p, *opt_g.state[p].values())
            ] + [el.clone()]
            for a, b in zip(graph_vals, eager_vals, strict=True):
                assert a.isfinite().all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        stream.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@pytest.mark.parametrize("mode", ["lambda_reg", "tr_wscale", "tr_gain", "tr_gain_sq"])
def test_cuda_split_fourier_trust_adam_vs_fp64_ref_and_graph_replay(mode):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        no, ni, atoms = 12, 16, 6
        torch.manual_seed(707)
        layer_cuda = _make_cuda_layer(
            no, ni, atoms, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32
        )
        layer_ref = CSTLinear(
            chart_presets.regular_grid(no),
            chart_presets.regular_grid(ni),
            atoms=atoms,
            kernel=kernels.split_fourier(),
            dtype=torch.float64,
            device="cpu",
        )
        with torch.no_grad():
            layer_ref.atoms.p.copy_(layer_cuda.atoms.p.detach().cpu().double())

        lr, beta1, beta2, eps, lam = 0.015, 0.85, 0.98, 1e-8, 0.8
        opt_cuda = SplitFourierTrustAdam(
            [layer_cuda],
            mode=mode,
            lam=lam,
            lr=lr,
            betas=(beta1, beta2),
            eps=eps,
            capturable=True,
            fused=True,
        )
        opt_ref = SplitFourierTrustAdam(
            [layer_ref],
            mode=mode,
            lam=lam,
            lr=lr,
            betas=(beta1, beta2),
            eps=eps,
            capturable=False,
            fused=False,
        )
        p_oracle = layer_ref.atoms.p.detach().clone()
        m_oracle = torch.zeros_like(p_oracle)
        v_oracle = torch.zeros_like(p_oracle)

        for t in range(1, 5):
            g64 = torch.sin(
                0.9 * t
                + torch.arange(p_oracle.numel(), dtype=torch.float64).view_as(p_oracle)
            )
            layer_ref.atoms.p.grad = g64.clone()
            layer_cuda.atoms.p.grad = g64.to(device="cuda", dtype=torch.float32)
            opt_ref.step()
            opt_cuda.step()
            p_oracle, m_oracle, v_oracle = _trust_adam_oracle_step(
                p_oracle,
                g64,
                m_oracle,
                v_oracle,
                t,
                no,
                ni,
                mode=mode,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                lam=lam,
            )
            assert layer_cuda.atoms.p.isfinite().all()
            torch.testing.assert_close(
                layer_cuda.atoms.p.detach().cpu().double(),
                layer_ref.atoms.p.detach(),
                rtol=2e-4,
                atol=2e-4,
            )
            torch.testing.assert_close(
                layer_cuda.atoms.p.detach().cpu().double(),
                p_oracle,
                rtol=2e-4,
                atol=2e-4,
            )

        # CUDA Graph 4-step replay parity for SplitFourierTrustAdam
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            x = torch.randn(4, 16, 64, device="cuda", requires_grad=True)
            target = torch.randint(16, (4, 4, 16), device="cuda")
            qg = _make_cuda_layer(64, 64, 7 * 64, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32)
            kg = _make_cuda_layer(64, 64, 7 * 64, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32)
            opt_g = SplitFourierTrustAdam(
                [qg, kg], mode=mode, lr=0.01, capturable=True, fused=True
            )

            def step_fn():
                opt_g.zero_grad(set_to_none=True)
                x.grad = None
                qo = qg(x).view(4, 16, 4, 16).transpose(1, 2)
                ko = kg(x).view(4, 16, 4, 16).transpose(1, 2)
                loss = F.cross_entropy(((qo @ ko.transpose(-1, -2)) / 4.0).flatten(0, 2), target.flatten())
                loss.backward()
                opt_g.step()
                return loss

            for _ in range(3):
                step_fn()
            before = [
                v.detach().clone()
                for p in (qg.atoms.p, kg.atoms.p)
                for v in (p, *opt_g.state[p].values())
            ]
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                gl = step_fn()
            for _ in range(4):
                graph.replay()
            graph_vals = [
                v.detach().clone()
                for p in (qg.atoms.p, kg.atoms.p)
                for v in (p, *opt_g.state[p].values())
            ] + [gl.clone()]
            with torch.no_grad():
                live = [
                    v
                    for p in (qg.atoms.p, kg.atoms.p)
                    for v in (p, *opt_g.state[p].values())
                ]
                for v, b in zip(live, before, strict=True):
                    v.copy_(b)
            for _ in range(4):
                el = step_fn()
            eager_vals = [
                v.detach().clone()
                for p in (qg.atoms.p, kg.atoms.p)
                for v in (p, *opt_g.state[p].values())
            ] + [el.clone()]
            for a, b in zip(graph_vals, eager_vals, strict=True):
                assert a.isfinite().all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        stream.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# -----------------------------------------------------------------------------
# Round 3 CUDA Tests: Rectangular All-Modes/Precisions, PR #186 Fused Moment
# Optimizers (CSTAdam / CSTAdamW / CSTRMSprop), and capturable=True CUDA Graphs
# -----------------------------------------------------------------------------


@requires_cuda
@covering_parametrize(
    [
        ("no,ni", [(12, 16), (16, 8), (64, 128), (128, 64)]),
        ("plan", ALL_PLANS),
    ]
)
def test_cuda_rectangular_all_modes_and_precisions_vs_fp64_oracle(no, ni, plan):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(1100 + no * 31 + ni)
        batch = 40
        atoms = min(no * ni, max(32, 3 * max(no, ni)))
        layer = _make_cuda_layer(no, ni, atoms, plan)
        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
        y = layer(x)
        dy = torch.randn_like(y)
        dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
        y64 = _oracle_linear(x64, p64, no, ni)
        dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

        tol_y, tol_dx, tol_dp = _tolerances(plan.recipe.mode, plan.recipe.precision)
        assert y.isfinite().all() and dx.isfinite().all() and dp.isfinite().all()
        assert _rel_l2(y, y64) < tol_y
        assert _rel_l2(dx, dx64) < tol_dx
        assert _rel_l2(dp, dp64) < tol_dp
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@covering_parametrize(
    [
        ("no,ni", [(8, 8), (12, 16), (16, 8), (64, 128)]),
        ("dtype", [torch.float64, torch.float32]),
        (
            "cls,penalty,first,second,decay",
            [
                (CSTAdam, 0.0, False, False, 0.0),
                (CSTAdam, 1.0, True, False, 0.0),
                (CSTAdam, 2.5, False, True, 0.0),
                (CSTAdam, 1.0, True, True, 0.0),
                (CSTAdamW, 0.0, False, True, 0.01),
                (CSTAdamW, 1.0, True, False, 0.0),
                (CSTAdamW, 2.5, True, True, 0.01),
                (CSTRMSprop, 0.0, False, False, 0.0),
                (CSTRMSprop, 1.0, False, True, 0.0),
                (CSTRMSprop, 2.5, False, True, 0.0),
            ],
        ),
    ],
    pair_axes=((0, 1),),
)
def test_cuda_moment_optimizers_parity_vs_fp64_jacobian_oracle(
    no, ni, dtype, cls, penalty, first, second, decay
):
    torch.manual_seed(1200 + no * 13 + ni)
    atoms = 4
    op = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        dtype=dtype,
        device="cuda",
    )
    p = op.atoms.p
    with torch.no_grad():
        p[:, 0] = torch.tensor([0.45, -0.65, 0.85, -0.55], device="cuda", dtype=dtype)
        p[:, 2] = torch.tensor([0.3, -0.7, 1.1, -1.4], device="cuda", dtype=dtype)
        p[:, 4] = torch.tensor([-0.4, 0.8, -1.2, 0.5], device="cuda", dtype=dtype)

    is_adam = cls is not CSTRMSprop
    lr, eps = 0.003, 1e-5
    kwargs = {
        "movement_penalty": penalty,
        "transport_second": second,
        "check_finite": True,
    }
    if is_adam:
        kwargs.update(betas=(0.7, 0.9), transport_first=first)
    else:
        kwargs.update(alpha=0.9)
    if cls is CSTAdamW:
        kwargs["amplitude_weight_decay"] = decay

    opt = cls(op.parameters(), model=op, lr=lr, eps=eps, **kwargs)
    old64 = p.detach().to(torch.float64).clone()
    m64 = torch.zeros_like(old64)
    v64 = torch.zeros_like(old64)
    atol, rtol = (1e-11, 1e-10) if dtype == torch.float64 else (1e-5, 1e-4)

    for t in range(1, 6):
        g_raw = (
            torch.arange(1, p.numel() + 1, dtype=torch.float64, device="cuda")
            .reshape_as(p)
            .mul(0.7 * t)
            .cos()
        )
        if t == 3:
            g_raw.zero_()  # zero-gradient step
        step_lr = 0.0 if t == 5 else lr  # lr=0 step
        for group in opt.param_groups:
            group["lr"] = step_lr
        g = g_raw.to(dtype)
        g_snapshot = g.clone()
        p.grad = g

        expected, m64, v64 = _moment_oracle_step_fp64(
            old64,
            g.to(torch.float64),
            m64,
            v64,
            t,
            no,
            ni,
            is_adam=is_adam,
            lr=step_lr,
            betas=(0.7, 0.9),
            alpha=0.9,
            eps=eps,
            penalty=penalty,
            decay=decay if cls is CSTAdamW else 0.0,
            transport_first=first,
            transport_second=second,
            use_explicit_jacobian=(no * ni <= 256),
        )
        opt.step()

        # p.grad must NEVER be mutated
        torch.testing.assert_close(p.grad, g_snapshot, atol=0, rtol=0)
        torch.testing.assert_close(p.detach().to(torch.float64), expected, atol=atol, rtol=rtol)

        st = opt.state[p]
        expected_keys = (
            {"step", "exp_avg", "exp_avg_sq"} if is_adam else {"step", "square_avg"}
        )
        assert set(st) == expected_keys
        step_val = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])
        assert step_val == t
        if is_adam:
            torch.testing.assert_close(
                st["exp_avg"].to(torch.float64), m64, atol=atol, rtol=rtol
            )
        torch.testing.assert_close(
            st["exp_avg_sq" if is_adam else "square_avg"].to(torch.float64),
            v64,
            atol=atol,
            rtol=rtol,
        )
        old64 = expected


@requires_cuda
@pytest.mark.parametrize("cls", [CSTAdam, CSTAdamW, CSTRMSprop])
def test_cuda_moment_optimizers_edge_cases_field_lrs_mixed_and_checkpoint(cls):
    torch.manual_seed(1300)
    no, ni = 12, 16
    is_adam = cls is not CSTRMSprop
    cst = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=6,
        kernel=kernels.split_fourier(),
        dtype=torch.float64,
        device="cuda",
    )
    dense = nn.Linear(ni, no, device="cuda", dtype=torch.float64)
    model = nn.ModuleList([cst, dense])
    p = cst.atoms.p
    with torch.no_grad():
        # Include zero-amplitude atoms alongside normal atoms
        p[0, 0] = 0.0
        p[1, 0] = 0.0
        p[2:, 0] = torch.tensor([0.5, -0.8, 1.1, -0.6], device="cuda", dtype=torch.float64)

    field_lrs = {"amplitude": 0.006, "output_center": 0.001, "input_shape": 0.002}
    lr = 0.003
    kwargs = {
        "lr": lr,
        "eps": 1e-6,
        "movement_penalty": 1.5,
        "transport_second": True,
        "check_finite": True,
        "field_lrs": field_lrs,
    }
    if is_adam:
        kwargs.update(betas=(0.8, 0.95), transport_first=True)
    else:
        kwargs.update(alpha=0.95)
    if cls is CSTAdamW:
        kwargs["amplitude_weight_decay"] = 0.01

    opt = cls(
        [{"params": [p]}, {"params": list(dense.parameters())}],
        model=model,
        **kwargs,
    )

    # Mirror on CPU reference to verify exact parity on zero-amp + field_lrs + huge dc + mixed dense
    cst_cpu = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=6,
        kernel=kernels.split_fourier(),
        dtype=torch.float64,
        device="cpu",
    )
    dense_cpu = nn.Linear(ni, no, device="cpu", dtype=torch.float64)
    model_cpu = nn.ModuleList([cst_cpu, dense_cpu])
    model_cpu.load_state_dict(
        {
            k: v.cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
            for k, v in model.state_dict().items()
        }
    )
    opt_cpu = cls(
        [{"params": [cst_cpu.atoms.p]}, {"params": list(dense_cpu.parameters())}],
        model=model_cpu,
        **kwargs,
    )

    for t in range(1, 5):
        # Step 4 triggers a huge center jump |dc| >= 5000 (clearing decay so lr*decay <= 1)
        if t == 4:
            for o in (opt, opt_cpu):
                o._fourier_options = replace(o._fourier_options, movement_penalty=0.0)
                o.param_groups[0]["lr"] = 15000.0
                if "amplitude_weight_decay" in o.param_groups[0]:
                    o.param_groups[0]["amplitude_weight_decay"] = 0.0
        for pc, pr in zip(model.parameters(), model_cpu.parameters(), strict=True):
            g = torch.sin(
                1.2 * t + torch.arange(pc.numel(), dtype=torch.float64).view_as(pr)
            )
            if t == 4 and pc is p:
                g.zero_()
                g[:, 1] = -1.0
                g[:, 3] = 1.0
            pr.grad = g.clone()
            pc.grad = g.to(device="cuda")
        opt.step()
        opt_cpu.step()
        for pc, pr in zip(model.parameters(), model_cpu.parameters(), strict=True):
            assert pc.isfinite().all()
            torch.testing.assert_close(pc.detach().cpu(), pr.detach(), atol=1e-10, rtol=1e-9)

    # Restore contract before checkpoint round-trip test
    opt._fourier_options = replace(opt._fourier_options, movement_penalty=1.5)
    opt.param_groups[0]["lr"] = lr
    if "amplitude_weight_decay" in opt.param_groups[0]:
        opt.param_groups[0]["amplitude_weight_decay"] = 0.01

    # state_dict / load_state_dict round-trip step-for-step parity
    cst2 = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=6,
        kernel=kernels.split_fourier(),
        dtype=torch.float64,
        device="cuda",
    )
    dense2 = nn.Linear(ni, no, device="cuda", dtype=torch.float64)
    model2 = nn.ModuleList([cst2, dense2])
    model2.load_state_dict(copy.deepcopy(model.state_dict()))
    opt2 = cls(
        [{"params": [cst2.atoms.p]}, {"params": list(dense2.parameters())}],
        model=model2,
        **kwargs,
    )
    opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
    for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        g = torch.randn_like(p1)
        p1.grad = g.clone()
        p2.grad = g.clone()
    opt.step()
    opt2.step()
    for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, atol=0, rtol=0)
        for k in opt.state[p1]:
            torch.testing.assert_close(opt.state[p1][k], opt2.state[p2][k], atol=0, rtol=0)

    # check_finite=True raises FloatingPointError on NaN and Inf gradients
    for bad_val in (float("nan"), float("inf")):
        p.grad = torch.zeros_like(p)
        p.grad[0, 0] = bad_val
        with pytest.raises(FloatingPointError):
            opt.step()


@requires_cuda
@covering_parametrize(
    [
        ("mixed_dense", [False, True]),
        (
            "cls,extra",
            [
                (
                    CSTAdam,
                    {
                        "movement_penalty": 1.0,
                        "transport_first": True,
                        "transport_second": False,
                    },
                ),
                (
                    CSTAdam,
                    {
                        "movement_penalty": 1.5,
                        "transport_first": True,
                        "transport_second": True,
                    },
                ),
                (
                    CSTAdamW,
                    {
                        "movement_penalty": 1.0,
                        "amplitude_weight_decay": 0.01,
                        "transport_first": True,
                        "transport_second": True,
                    },
                ),
                (CSTRMSprop, {"movement_penalty": 1.0, "transport_second": True}),
            ],
        ),
    ]
)
def test_cuda_moment_optimizers_capturable_graph_4_step_replay_parity(
    mixed_dense, cls, extra
):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        no, ni = 64, 64
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.manual_seed(1400 + int(mixed_dense))
            cst = _make_cuda_layer(
                no, ni, 4 * no, SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32
            )
            if mixed_dense:
                dense = nn.Linear(no, no, bias=False, device="cuda", dtype=torch.float32)
                model = nn.ModuleList([cst, dense])
                param_groups = [
                    {"params": [cst.atoms.p]},
                    {"params": [dense.weight]},
                ]
            else:
                model = nn.ModuleList([cst])
                param_groups = [{"params": [cst.atoms.p]}]

            opt = cls(
                param_groups,
                model=model,
                lr=0.005,
                capturable=True,
                **extra,
            )
            x = torch.randn(32, ni, device="cuda", dtype=torch.float32, requires_grad=True)
            target = torch.randn(32, no, device="cuda", dtype=torch.float32)

            def step_fn():
                opt.zero_grad(set_to_none=True)
                x.grad = None
                out = model[0](x)
                if mixed_dense:
                    out = model[1](out)
                loss = F.mse_loss(out, target)
                loss.backward()
                opt.step()
                return loss

            for _ in range(3):
                step_fn()

            before = _clone_state_list(model, opt)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                graph_loss = step_fn()

            for _ in range(4):
                graph.replay()
            graph_out = _clone_state_list(model, opt) + [
                x.grad.detach().clone(),
                graph_loss.detach().clone(),
            ]

            _restore_state_list(model, opt, before)
            for _ in range(4):
                eager_loss = step_fn()
            eager_out = _clone_state_list(model, opt) + [
                x.grad.detach().clone(),
                eager_loss.detach().clone(),
            ]

            for a, b in zip(graph_out, eager_out, strict=True):
                assert a.isfinite().all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        stream.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# -----------------------------------------------------------------------------
# Round 4 CUDA Tests: NUFFT W=4 Fast Path, NUFFT W=8 Bin-Sorted SMEM Stress,
# Shared Backward amp==0 Edge Cases, and 12-Layer (24-Table) Multi-Tensor Opt
# -----------------------------------------------------------------------------


@requires_cuda
@covering_parametrize(
    [
        ("plan", [SPLIT_FOURIER_CUDA_NUFFT_TF32, SPLIT_FOURIER_CUDA_NUFFT_BF16]),
        ("no,ni", [(64, 64), (256, 256), (64, 128), (128, 64), (96, 128)]),
    ]
)
def test_cuda_nufft_w4_tf32_bf16_parity_and_edge_cases(plan, no, ni):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2100 + no * 19 + ni)
        batch = 48
        atoms = max(128, 2 * max(no, ni))
        layer = _make_cuda_layer(no, ni, atoms, plan)
        with torch.no_grad():
            p = torch.randn(atoms, 5, device="cuda", dtype=torch.float32)
            # Zero-amplitude rows and huge |c|=5000 rows inside the same table
            p[:4, 0] = 0.0
            p[4:6, 1] = 5000.0
            p[4:6, 3] = -5000.0
            p[6:8, 1] = -5000.0
            p[6:8, 3] = 5000.0
            layer.atoms.p.copy_(p)

        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
        y = layer(x)
        dy = torch.randn_like(y)
        dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
        y64 = _oracle_linear_chunked(x64, p64, no, ni)
        dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

        assert y.isfinite().all() and dx.isfinite().all() and dp.isfinite().all()
        assert _rel_l2(y, y64) < 5e-3
        assert _rel_l2(dx, dx64) < 5e-3
        assert _rel_l2(dp, dp64) < 5e-3
        torch.testing.assert_close(dp[:4, 1:], torch.zeros_like(dp[:4, 1:]), atol=0, rtol=0)
        assert dp[:4, 0].abs().sum().item() > 0.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@covering_parametrize(
    [
        ("plan", [SPLIT_FOURIER_CUDA_NUFFT_TF32, SPLIT_FOURIER_CUDA_NUFFT_BF16]),
        ("no,ni", [(64, 128), (128, 128)]),
    ]
)
def test_cuda_nufft_w4_tf32_bf16_cuda_graph_4_step_replay(plan, no, ni):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.manual_seed(2200 + no * 7 + ni)
            layer = _make_cuda_layer(no, ni, 4 * max(no, ni), plan)
            opt = CSTAdamW(
                layer.parameters(),
                model=layer,
                lr=0.005,
                amplitude_weight_decay=0.01,
                movement_penalty=1.0,
                transport_first=True,
                capturable=True,
            )
            x = torch.randn(32, ni, device="cuda", dtype=torch.float32, requires_grad=True)
            target = torch.randn(32, no, device="cuda", dtype=torch.float32)

            def step_fn():
                opt.zero_grad(set_to_none=True)
                x.grad = None
                loss = F.mse_loss(layer(x), target)
                loss.backward()
                opt.step()
                return loss

            for _ in range(3):
                step_fn()

            before = _clone_state_list(layer, opt)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                graph_loss = step_fn()
            for _ in range(4):
                graph.replay()
            graph_out = _clone_state_list(layer, opt) + [
                x.grad.detach().clone(),
                graph_loss.detach().clone(),
            ]

            _restore_state_list(layer, opt, before)
            for _ in range(4):
                eager_loss = step_fn()
            eager_out = _clone_state_list(layer, opt) + [
                x.grad.detach().clone(),
                eager_loss.detach().clone(),
            ]

            for a, b in zip(graph_out, eager_out, strict=True):
                assert a.isfinite().all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        stream.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@covering_parametrize(
    [
        ("no,ni", [(128, 128), (128, 256), (256, 128)]),
        ("atoms", [1024, 4096]),
        ("distribution", ["clustered", "spread_boundary"]),
    ],
    pair_axes=((1, 2),),
)
def test_cuda_nufft_fp32_w8_bin_sorted_smem_stress(no, ni, atoms, distribution):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2300 + no * 11 + ni + atoms + (0 if distribution == "clustered" else 1))
        batch = 32
        layer = _make_cuda_layer(no, ni, atoms, SPLIT_FOURIER_CUDA_NUFFT_FP32)
        with torch.no_grad():
            p = torch.empty(atoms, 5, device="cuda", dtype=torch.float32)
            p[:, 0] = torch.randn(atoms, device="cuda") * (1.0 / math.sqrt(atoms))
            p[:, 2] = torch.randn(atoms, device="cuda") * math.pi
            p[:, 4] = torch.randn(atoms, device="cuda") * math.pi
            if distribution == "clustered":
                # All atoms concentrated into the SAME 4 grid cells on both axes
                cell_o = torch.randint(5, 9, (atoms,), device="cuda", dtype=torch.float32)
                cell_i = torch.randint(12, 16, (atoms,), device="cuda", dtype=torch.float32)
                u_o = cell_o + torch.rand(atoms, device="cuda") * 0.99
                u_i = cell_i + torch.rand(atoms, device="cuda") * 0.99
            else:
                # Half uniform across all bins [0, 2*n), half straddling exact bin boundaries
                half = atoms // 2
                u_o_uni = torch.rand(half, device="cuda") * (2.0 * no)
                u_i_uni = torch.rand(half, device="cuda") * (2.0 * ni)
                idx = torch.arange(atoms - half, device="cuda", dtype=torch.float32)
                eps_o = torch.where((idx.to(torch.int64) % 2) == 0, 1e-4, -1e-4)
                eps_i = torch.where((idx.to(torch.int64) % 2) == 0, -1e-4, 1e-4)
                # Straddle 0, 2*n wraparound, integer cell edges, and 8-cell coarse bin edges
                u_o_bnd = ((idx * 4.0) % (2.0 * no)) + eps_o
                u_i_bnd = ((idx * 4.0) % (2.0 * ni)) + eps_i
                u_o = torch.cat((u_o_uni, u_o_bnd))
                u_i = torch.cat((u_i_uni, u_i_bnd))
            p[:, 1] = u_o * speed(no)
            p[:, 3] = u_i * speed(ni)
            layer.atoms.p.copy_(p)

        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
        y = layer(x)
        dy = torch.randn_like(y)
        dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
        y64 = _oracle_linear_chunked(x64, p64, no, ni, chunk=512)
        dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

        assert y.isfinite().all() and dx.isfinite().all() and dp.isfinite().all()
        assert _rel_l2(y, y64) < 5e-6
        assert _rel_l2(dx, dx64) < 5e-6
        assert _rel_l2(dp, dp64) < 5e-6
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@requires_cuda
@covering_parametrize(
    [
        (
            "mode,precision",
            [
                ("spectral_weight", "fp32_exact"),
                ("spectral_weight", "tf32"),
                ("spectral_weight", "bf16"),
                ("spatial_direct", "fp32_exact"),
                ("spatial_direct", "bf16"),
            ],
        ),
        ("retain_weight", [False, True]),
        ("no,ni", [(64, 64), (64, 96)]),
    ],
    pair_axes=((1, 2),),
)
def test_cuda_shared_backward_half_zero_amplitude(mode, precision, retain_weight, no, ni):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(2400 + no * 13 + ni)
        atoms, batch = 256, 96
        plan = ExecutionPlan(
            "cuda_split_fourier",
            "v1",
            SplitFourierCudaRecipe(
                mode=mode, precision=precision, retain_weight=retain_weight
            ),
        )
        layer = _make_cuda_layer(no, ni, atoms, plan)
        with torch.no_grad():
            p = torch.randn(atoms, 5, device="cuda", dtype=torch.float32) * 1.5
            # Half the atoms have exact amp == 0 (interleaved even rows)
            p[::2, 0] = 0.0
            layer.atoms.p.copy_(p)

        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
        y = layer(x)
        dy = torch.randn_like(y)
        dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)

        x64 = x.detach().to(torch.float64).requires_grad_(True)
        p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
        y64 = _oracle_linear(x64, p64, no, ni)
        dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

        tol_y, tol_dx, tol_dp = _tolerances(mode, precision)
        assert y.isfinite().all() and dx.isfinite().all() and dp.isfinite().all()
        assert _rel_l2(y, y64) < tol_y
        assert _rel_l2(dx, dx64) < tol_dx
        assert _rel_l2(dp, dp64) < tol_dp

        zero_mask = layer.atoms.p[:, 0] == 0.0
        assert int(zero_mask.sum().item()) == atoms // 2
        # Zero-amplitude atoms MUST have nonzero grad_amp matching FP64 oracle
        assert dp[zero_mask, 0].abs().max().item() > 1e-2
        assert _rel_l2(dp[zero_mask, 0], dp64[zero_mask, 0]) < tol_dp
        # And EXACT zero gradients on (co, so, ci, si)
        torch.testing.assert_close(
            dp[zero_mask, 1:],
            torch.zeros_like(dp[zero_mask, 1:]),
            atol=0,
            rtol=0,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


class _TwelveLayerMixedTransformer(nn.Module):
    """12-layer model with 24 Split Fourier tables (64/128 sq & rect) + 8 nn.Linear."""

    def __init__(self, *, device: str, plan: ExecutionPlan | None):
        super().__init__()
        selector = None if plan is None else FixedSelector(plan, registry=REGISTRY)
        self.blocks = nn.ModuleList()
        self.cst_tables: list[CSTLinear] = []
        self.dense_layers: list[nn.Linear] = []

        def make_cst(no: int, ni: int, atoms: int) -> CSTLinear:
            layer = CSTLinear(
                chart_presets.regular_grid(no),
                chart_presets.regular_grid(ni),
                atoms=atoms,
                kernel=kernels.split_fourier(),
                selector=selector,
                dtype=torch.float32,
                device=device,
            )
            self.cst_tables.append(layer)
            return layer

        for idx in range(12):
            if idx % 2 == 0:
                # 6 blocks x 2 = 12 square 64x64 tables (+ 2 dense skips)
                block = nn.ModuleDict(
                    {
                        "a": make_cst(64, 64, 128),
                        "b": make_cst(64, 64, 128),
                    }
                )
                if idx % 6 == 0:
                    skip = nn.Linear(64, 64, bias=False, device=device, dtype=torch.float32)
                    self.dense_layers.append(skip)
                    block["skip"] = skip
                block._kind = "sq64"
            elif idx in (1, 5, 9):
                # 3 blocks x 2 = 6 rectangular tables (128x64 and 64x128)
                block = nn.ModuleDict(
                    {
                        "up": make_cst(128, 64, 192),
                        "dn": make_cst(64, 128, 192),
                    }
                )
                block._kind = "rect"
            else:
                # 3 blocks x 2 = 6 square 128x128 tables + 6 dense adapters
                d_in = nn.Linear(64, 128, bias=False, device=device, dtype=torch.float32)
                d_out = nn.Linear(128, 64, bias=False, device=device, dtype=torch.float32)
                self.dense_layers.extend((d_in, d_out))
                block = nn.ModuleDict(
                    {
                        "d_in": d_in,
                        "c1": make_cst(128, 128, 256),
                        "c2": make_cst(128, 128, 256),
                        "d_out": d_out,
                    }
                )
                block._kind = "sq128"
            self.blocks.append(block)
        assert len(self.cst_tables) == 24
        assert len(self.dense_layers) == 8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for block in self.blocks:
            if block._kind == "sq64":
                delta = block["a"](h) + block["b"](h)
                if "skip" in block:
                    delta = delta + block["skip"](h)
                h = h + 0.05 * delta
            elif block._kind == "rect":
                h = h + 0.05 * block["dn"](F.gelu(block["up"](h)))
            else:
                z = block["d_in"](h)
                z = block["c2"](F.gelu(block["c1"](z)))
                h = h + 0.05 * block["d_out"](z)
        return h


@requires_cuda
@pytest.mark.parametrize(
    "cls,extra",
    [
        pytest.param(
            CSTAdam,
            {"movement_penalty": 1.0, "transport_first": True, "transport_second": False},
            marks=pytest.mark.slow,
        ),
        pytest.param(
            CSTAdam,
            {"movement_penalty": 1.5, "transport_first": True, "transport_second": True},
            marks=pytest.mark.slow,
        ),
        (
            CSTAdamW,
            {
                "movement_penalty": 1.0,
                "amplitude_weight_decay": 0.01,
                "transport_first": True,
                "transport_second": True,
            },
        ),
        (CSTRMSprop, {"movement_penalty": 1.0, "transport_second": True}),
    ],
)
def test_cuda_multilayer_24_tables_multi_tensor_optimizer_graph_and_cpu_parity(
    cls, extra
):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.manual_seed(2500)
            model_cuda = _TwelveLayerMixedTransformer(
                device="cuda", plan=SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32
            )
            model_cpu = _TwelveLayerMixedTransformer(device="cpu", plan=None)
            model_cpu.load_state_dict(
                {
                    k: v.cpu() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
                    for k, v in model_cuda.state_dict().items()
                }
            )

            cst_params_cuda = [m.atoms.p for m in model_cuda.cst_tables]
            dense_params_cuda = [m.weight for m in model_cuda.dense_layers]
            cst_params_cpu = [m.atoms.p for m in model_cpu.cst_tables]
            dense_params_cpu = [m.weight for m in model_cpu.dense_layers]

            opt_cuda = cls(
                [{"params": cst_params_cuda}, {"params": dense_params_cuda}],
                model=model_cuda,
                lr=0.004,
                capturable=True,
                **extra,
            )
            opt_cpu = cls(
                [{"params": cst_params_cpu}, {"params": dense_params_cpu}],
                model=model_cpu,
                lr=0.004,
                **extra,
            )

            # Part 1: Direct 4-step CUDA Graph replay vs CPU reference with identical grads
            # (isolates multi-tensor optimizer kernel parity across all 24 CST + 8 dense tables)
            fixed_grads_cpu = [
                torch.sin(
                    0.37 * (i + 1)
                    + torch.arange(p.numel(), dtype=torch.float32).view_as(p) * 0.13
                )
                * 0.25
                for i, p in enumerate(model_cpu.parameters())
            ]
            fixed_grads_cuda = [g.to(device="cuda") for g in fixed_grads_cpu]
            for pc, gc in zip(model_cuda.parameters(), fixed_grads_cuda, strict=True):
                pc.grad = gc.clone()
            for pr, gr in zip(model_cpu.parameters(), fixed_grads_cpu, strict=True):
                pr.grad = gr.clone()

            # 2 warmup steps on both CUDA & CPU before capturing CUDA Graph
            for _ in range(2):
                opt_cuda.step()
                opt_cpu.step()

            before_opt_cuda = _clone_state_list(model_cuda, opt_cuda)
            opt_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(opt_graph, stream=stream):
                opt_cuda.step()
            for _ in range(4):
                opt_graph.replay()
            graph_opt_state = _clone_state_list(model_cuda, opt_cuda)

            for _ in range(4):
                opt_cpu.step()
            cpu_opt_state = _clone_state_list(model_cpu, opt_cpu)

            _restore_state_list(model_cuda, opt_cuda, before_opt_cuda)
            for _ in range(4):
                opt_cuda.step()
            eager_opt_state = _clone_state_list(model_cuda, opt_cuda)

            for g_t, e_t, c_t in zip(
                graph_opt_state, eager_opt_state, cpu_opt_state, strict=True
            ):
                assert g_t.isfinite().all()
                torch.testing.assert_close(g_t, e_t, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(
                    g_t.detach().cpu(), c_t.detach(), rtol=1e-4, atol=1e-4
                )

            # Part 2: End-to-end 12-layer forward + backward + optimizer CUDA Graph 4-step parity
            x = torch.randn(16, 64, device="cuda", dtype=torch.float32, requires_grad=True)
            target = torch.randn(16, 64, device="cuda", dtype=torch.float32)

            def full_step():
                opt_cuda.zero_grad(set_to_none=True)
                x.grad = None
                loss = F.mse_loss(model_cuda(x), target)
                loss.backward()
                opt_cuda.step()
                return loss

            for _ in range(2):
                full_step()

            before_full = _clone_state_list(model_cuda, opt_cuda)
            full_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(full_graph, stream=stream):
                g_loss = full_step()
            for _ in range(4):
                full_graph.replay()
            g_full = _clone_state_list(model_cuda, opt_cuda) + [
                x.grad.detach().clone(),
                g_loss.detach().clone(),
            ]

            _restore_state_list(model_cuda, opt_cuda, before_full)
            for _ in range(4):
                e_loss = full_step()
            e_full = _clone_state_list(model_cuda, opt_cuda) + [
                x.grad.detach().clone(),
                e_loss.detach().clone(),
            ]

            for a, b in zip(g_full, e_full, strict=True):
                assert a.isfinite().all()
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
        stream.synchronize()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
