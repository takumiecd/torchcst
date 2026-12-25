"""CPU contract tests and CUDA oracle/graph/optimizer tests for Split Fourier Conv2d."""

from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
from dataclasses import replace

import pytest
import torch
from matrix_cases import covering_parametrize
from torch import nn
from torch.nn import functional as F

from torchcst import (
    CSTAdam,
    CSTAdamW,
    CSTConv2d,
    CSTRMSprop,
    FixedSelector,
    GaussianSpec,
    chart_presets,
    kernels,
)
from torchcst._backends.catalog import get_registry
from torchcst._backends.cuda.algorithms.conv2d.split_fourier import (
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32,
    SplitFourierConv2dCudaAlgorithm,
    SplitFourierConv2dNufftAlgorithm,
    SplitFourierConv2dNufftRecipe,
    SplitFourierConv2dRecipe,
    split_fourier_conv2d_cuda_selector,
)
from torchcst._backends.cuda.algorithms.conv2d.split_fourier.algorithm import (
    _is_channels_last_metadata,
    _use_1x1_linear_fast_path,
)
from torchcst._backends.dispatch.validation import (
    UnsupportedPlan,
    validate_plan_context,
)
from torchcst._backends.schema import (
    DeviceInfo,
    ExecutionPlan,
    PrecisionPolicy,
    RequiredGrads,
)
from torchcst._backends.torch.kernels.split_fourier import speed
from torchcst.operators.conv2d import Conv2dContext
from torchcst.operators.spec import ChartPairSpec, OperatorSpec

ALL_CONV2D_PLANS = (
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_TF32,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_BF16,
)

CUDA_AMPERE = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
requires_cuda = pytest.mark.skipif(
    not CUDA_AMPERE, reason="CUDA GPU with compute capability >= 8.0 required"
)


@pytest.fixture
def ieee_cuda():
    if not CUDA_AMPERE:
        pytest.skip("CUDA GPU with compute capability >= 8.0 required")
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _pair(v: int | tuple[int, int]) -> tuple[int, int]:
    return (v, v) if isinstance(v, int) else (int(v[0]), int(v[1]))


def _conv2d_operator(
    co: int = 32,
    ci: int = 16,
    kernel_size: int | tuple[int, int] = 3,
    *,
    groups: int = 1,
    atom_layout: str = "channel_taps",
    kernel=None,
) -> OperatorSpec:
    kh, kw = _pair(kernel_size)
    ci_g = ci // groups
    ni = ci_g if atom_layout == "channel_taps" else ci_g * kh * kw
    return OperatorSpec(
        layout=ChartPairSpec(
            output_chart=chart_presets.regular_grid(co),
            input_chart=chart_presets.regular_grid(ni),
        ),
        kernel=kernels.split_fourier() if kernel is None else kernel,
    )


def _conv2d_context(
    co: int = 32,
    ci: int = 16,
    kernel_size: int | tuple[int, int] = 3,
    *,
    batch: int = 2,
    h: int = 8,
    w: int = 8,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 1,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
    atom_layout: str = "channel_taps",
    atoms: int | None = None,
    channels_last: bool = False,
    **overrides,
) -> Conv2dContext:
    kh, kw = _pair(kernel_size)
    taps = kh * kw
    if atoms is None:
        atoms = 8 * taps if atom_layout == "channel_taps" else 64
    if channels_last:
        strides = (h * w * ci, 1, w * ci, ci)
    else:
        strides = (ci * h * w, h * w, w, 1)
    defaults = {
        "operator": _conv2d_operator(
            co, ci, (kh, kw), groups=groups, atom_layout=atom_layout
        ),
        "atom_layout": atom_layout,
        "kernel_size": (kh, kw),
        "stride": _pair(stride),
        "padding": _pair(padding),
        "dilation": _pair(dilation),
        "groups": groups,
        "input_shape": (batch, ci, h, w),
        "input_strides": strides,
        "dtype": torch.float32,
        "parameter_dtype": torch.float32,
        "device": DeviceInfo("cuda", 0, "NVIDIA A100-SXM4-80GB", (8, 0), 108),
        "atom_count": atoms,
        "parameter_dim": 5,
        "required_grads": RequiredGrads(True, True),
        "precision": PrecisionPolicy(autocast=False, allow_tf32=False),
        "execution_mode": "eager",
        "deterministic": False,
        "workspace_limit_bytes": None,
    }
    return Conv2dContext(**(defaults | overrides))


def _make_conv_layer(
    ci: int,
    co: int,
    kernel_size: int | tuple[int, int],
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
    atoms: int | None = None,
    atom_layout: str = "channel_taps",
    atom_init: str | None = None,
    selector=None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> CSTConv2d:
    kh, kw = _pair(kernel_size)
    taps = kh * kw
    ci_g = ci // groups
    ni = ci_g if atom_layout == "channel_taps" else ci_g * taps
    if atoms is None:
        if atom_layout == "channel_taps":
            a_tap = max(4, min(16, (co * ci_g) // max(taps, 1)))
            atoms = a_tap * taps
        else:
            atoms = max(16, min(64, co * ni))
    if atom_init is None:
        atom_init = "balanced" if atoms <= co * ni else "uniform"
    return CSTConv2d(
        charts=(chart_presets.regular_grid(co), chart_presets.regular_grid(ni)),
        in_channels=ci,
        out_channels=co,
        kernel_size=(kh, kw),
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        atoms=atoms,
        kernel=kernels.split_fourier(),
        atom_layout=atom_layout,
        atom_init=atom_init,
        selector=selector,
        device=device,
        dtype=dtype,
    )


# -----------------------------------------------------------------------------
# Independent FP64 Cosine-Sum Conv2d Oracle (zero dependence on torchcst CUDA/FFT)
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


def _oracle_weight_2d(
    p64: torch.Tensor, no: int, ni: int, *, chunk: int = 256
) -> torch.Tensor:
    acc = p64.new_zeros((no, ni))
    for start in range(0, p64.shape[0], chunk):
        sub = p64[start : start + chunk]
        out_f = _oracle_direct(sub[:, 1:3], no)
        inp_f = _oracle_direct(sub[:, 3:5], ni)
        acc = acc + (out_f * sub[:, :1]).T @ inp_f
    return acc


def _oracle_conv2d_weight(
    p: torch.Tensor,
    co: int,
    ci_g: int,
    kernel_size: tuple[int, int],
    *,
    atom_layout: str,
    id_to_row: torch.Tensor | None = None,
    chunk: int = 256,
) -> torch.Tensor:
    kh, kw = kernel_size
    taps = kh * kw
    p64 = p.to(torch.float64)
    if atom_layout == "patch":
        w_flat = _oracle_weight_2d(p64, co, ci_g * taps, chunk=chunk)
        return w_flat.reshape(co, ci_g, kh, kw)
    if id_to_row is not None and taps > 1:
        p64 = p64.index_select(0, id_to_row.to(p64.device))
    a_tap = p64.shape[0] // taps
    tap_weights = [
        _oracle_weight_2d(p64[t * a_tap : (t + 1) * a_tap], co, ci_g, chunk=chunk)
        for t in range(taps)
    ]
    return torch.stack(tap_weights, dim=-1).reshape(co, ci_g, kh, kw)


def _oracle_conv2d(
    x: torch.Tensor,
    p: torch.Tensor,
    co: int,
    ci_g: int,
    kernel_size: tuple[int, int],
    *,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    atom_layout: str,
    id_to_row: torch.Tensor | None = None,
    chunk: int = 256,
) -> torch.Tensor:
    w64 = _oracle_conv2d_weight(
        p,
        co,
        ci_g,
        kernel_size,
        atom_layout=atom_layout,
        id_to_row=id_to_row,
        chunk=chunk,
    )
    return F.conv2d(
        x.to(torch.float64),
        w64,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
    )


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().to(torch.float64)
    e = expected.detach().to(torch.float64)
    return (a - e).norm().item() / max(e.norm().item(), 1e-12)


# -----------------------------------------------------------------------------
# Independent FP64 Moment-Optimizer Oracle (for PR #186 Conv2d verification)
# -----------------------------------------------------------------------------


def _explicit_spectral_overlap_fp64(
    new: torch.Tensor, old: torch.Tensor, width: int
) -> torch.Tensor:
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


def _explicit_transfer_fp64(
    new: torch.Tensor, old: torch.Tensor, no: int, ni: int
) -> torch.Tensor:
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


def _explicit_jacobian_diagonal_fp64(p: torch.Tensor, no: int, ni: int) -> torch.Tensor:
    """Explicit weight-space per-atom Jacobian diagonal D(p) via torch.func.jacfwd."""
    p64 = p.to(torch.float64)

    def atom_weight(row):
        return (
            row[0]
            * _oracle_direct(row[None, 1:3], no)[0, :, None]
            * _oracle_direct(row[None, 3:5], ni)[0, None, :]
        ).flatten()

    jac = torch.vmap(torch.func.jacfwd(atom_weight))(p64)
    return jac.square().sum(dim=1)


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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    if penalty > 0.0:
        diag = _explicit_jacobian_diagonal_fp64(old64, no, ni)
        denom = rms + eps + lr * penalty * diag
    else:
        denom = rms + eps

    new64 = old64 - lr * (numerator / denom)
    if decay != 0.0:
        new64[:, 0].add_(old64[:, 0], alpha=-lr * decay)

    if transport_first or transport_second:
        tr = _explicit_transfer_fp64(new64, old64, no, ni)
        if transport_first and is_adam:
            m_new = torch.einsum("aij,aj->ai", tr, m_new)
        if transport_second:
            v_new = torch.einsum("aij,aj->ai", tr.square(), v_new)

    return new64, m_new, v_new


# =============================================================================
# CPU CONTRACT & METADATA TESTS (ALWAYS RUN WITHOUT GPU)
# =============================================================================


def test_conv2d_catalog_registration_and_distinct_semantics():
    reg = get_registry()
    exact_alg = reg.get("cuda_split_fourier_conv2d", revision="v1")
    nufft_alg = reg.get("cuda_split_fourier_conv2d_nufft", revision="v1")
    assert isinstance(exact_alg, SplitFourierConv2dCudaAlgorithm)
    assert isinstance(nufft_alg, SplitFourierConv2dNufftAlgorithm)
    assert exact_alg.operation_id == "conv2d"
    assert nufft_alg.operation_id == "conv2d"
    assert exact_alg.semantics_id == "split_fourier_conv2d_v1"
    assert nufft_alg.semantics_id == "split_fourier_conv2d_nufft_v1"
    assert exact_alg.semantics_id != nufft_alg.semantics_id
    # Also verify ChannelFourierV2Algorithm is registered alongside v1
    ch_v2 = reg.get("cuda_channel_fourier_conv2d", revision="v2")
    assert ch_v2.operation_id == "conv2d"


def test_conv2d_plan_json_roundtrip(tmp_path):
    reg = get_registry()
    file_path = tmp_path / "conv2d_plan.json"
    for plan in ALL_CONV2D_PLANS:
        payload = reg.dumps_plan(plan)
        assert reg.loads_plan(payload) == plan
        assert reg.load_plan(reg.dump_plan(plan)) == plan
        file_path.write_text(payload, encoding="utf-8")
        assert reg.loads_plan(file_path.read_text(encoding="utf-8")) == plan


def test_conv2d_retain_weight_plan_json_roundtrip():
    reg = get_registry()
    for mode in ("auto", "spectral_weight", "spatial_direct"):
        plan = ExecutionPlan(
            "cuda_split_fourier_conv2d",
            "v1",
            SplitFourierConv2dRecipe(
                mode=mode, precision="fp32_exact", retain_weight=True
            ),
        )
        assert reg.loads_plan(reg.dumps_plan(plan)) == plan


def test_conv2d_invalid_recipes_rejected():
    exact = SplitFourierConv2dCudaAlgorithm()
    nufft = SplitFourierConv2dNufftAlgorithm()

    with pytest.raises(ValueError, match="cuda_split_fourier_conv2d_nufft"):
        exact.validate_recipe(SplitFourierConv2dRecipe(mode="nufft"))
    with pytest.raises(ValueError, match="invalid split_fourier conv2d mode"):
        exact.validate_recipe(SplitFourierConv2dRecipe(mode="bogus"))
    with pytest.raises(ValueError, match="invalid split_fourier conv2d precision"):
        exact.validate_recipe(SplitFourierConv2dRecipe(precision="fp16"))
    with pytest.raises(ValueError, match="retain_weight must be a bool"):
        exact.validate_recipe(SplitFourierConv2dRecipe(retain_weight=1))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="incompatible with mode='matrix_free'"):
        exact.validate_recipe(
            SplitFourierConv2dRecipe(mode="matrix_free", retain_weight=True)
        )
    with pytest.raises(TypeError):
        exact.validate_recipe(SplitFourierConv2dNufftRecipe())  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="expected 'nufft'"):
        nufft.validate_recipe(SplitFourierConv2dNufftRecipe(mode="auto"))
    with pytest.raises(ValueError, match="invalid split_fourier_conv2d_nufft precision"):
        nufft.validate_recipe(SplitFourierConv2dNufftRecipe(precision="int8"))
    with pytest.raises(ValueError, match="retain_weight must be a bool"):
        nufft.validate_recipe(SplitFourierConv2dNufftRecipe(retain_weight="no"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="incompatible with mode='nufft'"):
        nufft.validate_recipe(SplitFourierConv2dNufftRecipe(retain_weight=True))
    with pytest.raises(TypeError):
        nufft.validate_recipe(SplitFourierConv2dRecipe())  # type: ignore[arg-type]


def test_conv2d_supports_architectures_and_execution_modes():
    reg = get_registry()
    for cc in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
        for exec_mode in ("eager", "cuda_graph"):
            ctx3x3 = _conv2d_context(
                co=32,
                ci=16,
                kernel_size=3,
                device=DeviceInfo("cuda", 0, f"SM-{cc[0]}{cc[1]}", cc),
                execution_mode=exec_mode,
            )
            ctx1x1 = _conv2d_context(
                co=64,
                ci=64,
                kernel_size=1,
                padding=0,
                atom_layout="patch",
                device=DeviceInfo("cuda", 0, f"SM-{cc[0]}{cc[1]}", cc),
                execution_mode=exec_mode,
            )
            for plan in ALL_CONV2D_PLANS:
                target = (
                    ctx1x1
                    if (
                        plan.algorithm_id == "cuda_split_fourier_conv2d_nufft"
                        or plan.recipe.mode == "matrix_free"
                    )
                    else ctx3x3
                )
                alg, bound = validate_plan_context(reg, plan, target)
                assert alg.id == plan.algorithm_id
                assert bound is not None and bound > 0


def test_conv2d_supports_rejection_and_precision_matrix():
    reg = get_registry()
    base = _conv2d_context(co=32, ci=16, kernel_size=3, padding=1)

    def supported(plan, ctx) -> bool:
        try:
            validate_plan_context(reg, plan, ctx)
            return True
        except UnsupportedPlan:
            return False

    # Device / CC / determinism / parameter_dtype / shape / layout / chart checks
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, device=DeviceInfo("cpu", None)),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, device=DeviceInfo("cuda", 0, "V100", (7, 0))),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, deterministic=True),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, parameter_dtype=torch.float64),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, dtype=torch.float64),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, parameter_dim=4),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, atom_count=10),  # not divisible by 9 taps
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(
            base,
            operator=_conv2d_operator(
                32,
                16,
                3,
                kernel=kernels.radial(kernels.point(GaussianSpec(), sigma=1.0)),
            ),
        ),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(
            base,
            operator=OperatorSpec(
                layout=ChartPairSpec(
                    output_chart=chart_presets.regular_grid(32, geometry="flat_torus"),
                    input_chart=chart_presets.regular_grid(16),
                ),
                kernel=kernels.split_fourier(),
            ),
        ),
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, operator=_conv2d_operator(10, 16, 3)),  # 10 % 4 != 0
    )
    assert not supported(
        SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
        replace(base, workspace_limit_bytes=1),
    )

    # Precision policy matrix: fp32_exact vs tf32 vs bf16
    tf32_ctx = replace(base, precision=PrecisionPolicy(autocast=False, allow_tf32=True))
    ac_ctx = replace(base, precision=PrecisionPolicy(autocast=True, allow_tf32=False))
    bf16_ctx = replace(
        base,
        dtype=torch.bfloat16,
        precision=PrecisionPolicy(autocast=False, allow_tf32=False),
    )
    bf16_ac_ctx = replace(
        base,
        dtype=torch.bfloat16,
        precision=PrecisionPolicy(autocast=True, allow_tf32=True),
    )
    fp16_ctx = replace(base, dtype=torch.float16)

    assert not supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, tf32_ctx)
    assert not supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, ac_ctx)
    assert not supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, bf16_ctx)

    assert supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32, base)
    assert supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32, tf32_ctx)
    assert not supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32, ac_ctx)
    assert not supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32, bf16_ctx)

    for ok_ctx in (base, tf32_ctx, ac_ctx, bf16_ctx, bf16_ac_ctx):
        assert supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16, ok_ctx)
    assert not supported(SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16, fp16_ctx)

    # Pointwise 1x1 constraints for matrix_free and nufft
    ctx1x1 = _conv2d_context(co=64, ci=64, kernel_size=1, padding=0, atom_layout="patch")
    for plan in (
        SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32,
        SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32,
    ):
        assert supported(plan, ctx1x1)
        assert not supported(plan, base)
        assert not supported(plan, replace(ctx1x1, stride=(2, 1)))
        assert not supported(plan, replace(ctx1x1, padding=(1, 0)))
        assert not supported(plan, replace(ctx1x1, dilation=(2, 1)))
        assert not supported(
            plan,
            _conv2d_context(
                co=64, ci=64, kernel_size=1, padding=0, groups=2, atom_layout="patch"
            ),
        )


def test_conv2d_metadata_channels_last_and_1x1_fast_path_routing():
    # Verify pure-metadata channels_last detection including edge shapes (h=1, w=1, n=1)
    for shape in ((2, 16, 8, 8), (1, 16, 8, 8), (2, 16, 1, 8), (2, 16, 8, 1)):
        t_cl = torch.empty(shape).contiguous(memory_format=torch.channels_last)
        t_nchw = torch.empty(shape).contiguous()
        assert _is_channels_last_metadata(tuple(t_cl.shape), tuple(t_cl.stride()))
        assert not _is_channels_last_metadata(tuple(t_nchw.shape), tuple(t_nchw.stride()))

    alg = SplitFourierConv2dCudaAlgorithm()
    r_auto = SplitFourierConv2dRecipe(mode="auto", precision="fp32_exact")
    r_sw = SplitFourierConv2dRecipe(mode="spectral_weight", precision="fp32_exact")
    r_sw_ret = SplitFourierConv2dRecipe(
        mode="spectral_weight", precision="fp32_exact", retain_weight=True
    )

    # Large 1x1 channels_last enters linear fast path; NCHW or small stays in Conv2d weight path
    ctx_large_cl = _conv2d_context(
        co=512, ci=512, kernel_size=1, padding=0, atom_layout="patch", channels_last=True
    )
    ctx_large_nchw = _conv2d_context(
        co=512, ci=512, kernel_size=1, padding=0, atom_layout="patch", channels_last=False
    )
    ctx_small_cl = _conv2d_context(
        co=256, ci=256, kernel_size=1, padding=0, atom_layout="patch", channels_last=True
    )
    assert _use_1x1_linear_fast_path(ctx_large_cl, r_auto, 512, 512)
    assert not _use_1x1_linear_fast_path(ctx_large_nchw, r_auto, 512, 512)
    assert not _use_1x1_linear_fast_path(ctx_small_cl, r_auto, 256, 256)

    # retain_weight=True strictly increases managed workspace bound
    ctx3x3 = _conv2d_context(co=32, ci=16, kernel_size=3, padding=1)
    assert alg.workspace_bound(ctx3x3, r_sw_ret) > alg.workspace_bound(ctx3x3, r_sw)


def test_conv2d_lazy_import_loads_no_cuda_or_triton():
    code = (
        "import sys\n"
        "import torchcst\n"
        "import torchcst.optim\n"
        "from torchcst._backends.catalog import get_registry\n"
        "from torchcst._backends.cuda.algorithms.conv2d.split_fourier import (\n"
        "    SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,\n"
        "    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32,\n"
        "    split_fourier_conv2d_cuda_selector,\n"
        ")\n"
        "reg = get_registry()\n"
        "assert reg.get('cuda_split_fourier_conv2d', revision='v1') is not None\n"
        "assert reg.get('cuda_split_fourier_conv2d_nufft', revision='v1') is not None\n"
        "assert reg.get('cuda_channel_fourier_conv2d', revision='v2') is not None\n"
        "forbidden = (\n"
        "    'triton',\n"
        "    'torch._dynamo',\n"
        "    'torch.utils.cpp_extension',\n"
        "    'torchcst._backends.cuda.algorithms.conv2d.split_fourier.executor',\n"
        "    'torchcst._backends.cuda.algorithms.linear.split_fourier.executor',\n"
        ")\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'eagerly imported forbidden modules: {loaded}'\n"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_conv2d_selector_cpu_fallback():
    selector = split_fourier_conv2d_cuda_selector(precision="fp32_exact", mode="auto")
    for atom_layout, groups in (("channel_taps", 1), ("channel_taps", 2), ("patch", 1)):
        torch.manual_seed(2026)
        m = _make_conv_layer(
            16, 24, 3, padding=1, groups=groups, atom_layout=atom_layout, selector=selector
        )
        x = torch.randn(2, 16, 6, 6)
        y = m(x)
        ref = F.conv2d(x, m.dense_weight(), padding=1, groups=groups)
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)


@covering_parametrize(
    [
        (
            "atom_layout,k,ci,co,groups",
            [
                ("channel_taps", 3, 8, 12, 1),
                ("channel_taps", 3, 16, 16, 2),
                ("patch", 1, 8, 12, 1),
                ("patch", 3, 8, 12, 1),
            ],
        ),
        ("opt_kind", ["adam", "adamw", "rmsprop"]),
    ]
)
def test_conv2d_cpu_moment_optimizers_fp64_jacobian_parity(
    atom_layout, k, ci, co, groups, opt_kind
):
    """Verify PR #186 moment optimizers on CSTConv2d match the explicit FP64 Jacobian oracle."""
    torch.manual_seed(777 + k * 13 + groups)
    m = _make_conv_layer(
        ci,
        co,
        k,
        padding=k // 2,
        groups=groups,
        atoms=2 * k * k if atom_layout == "channel_taps" else 16,
        atom_layout=atom_layout,
        dtype=torch.float64,
    )
    no = m.output_chart.features
    ni = m.input_chart.features
    lr = 0.05
    if opt_kind == "adam":
        opt = CSTAdam(
            m.parameters(),
            model=m,
            lr=lr,
            betas=(0.7, 0.9),
            eps=1e-5,
            movement_penalty=1.5,
            transport_first=True,
            transport_second=True,
        )
        is_adam, decay, tf, ts = True, 0.0, True, True
    elif opt_kind == "adamw":
        opt = CSTAdamW(
            m.parameters(),
            model=m,
            lr=lr,
            betas=(0.7, 0.9),
            eps=1e-5,
            movement_penalty=1.0,
            amplitude_weight_decay=0.02,
            transport_first=True,
            transport_second=False,
        )
        is_adam, decay, tf, ts = True, 0.02, True, False
    else:
        opt = CSTRMSprop(
            m.parameters(),
            model=m,
            lr=lr,
            alpha=0.9,
            eps=1e-5,
            movement_penalty=2.0,
            transport_second=True,
        )
        is_adam, decay, tf, ts = False, 0.0, False, True
    assert opt._fourier_widths == {m: (no, ni)}

    p_ref = m.atoms.p.detach().clone()
    m_ref = torch.zeros_like(p_ref)
    v_ref = torch.zeros_like(p_ref)

    for step_idx in range(1, 4):
        x = torch.randn(2, ci, 5, 5, dtype=torch.float64)
        opt.zero_grad(set_to_none=True)
        loss = m(x).square().mean()
        loss.backward()
        g_snapshot = m.atoms.p.grad.detach().clone()
        opt.step()
        # Verify p.grad is never mutated in place by the optimizer
        torch.testing.assert_close(m.atoms.p.grad, g_snapshot, atol=0.0, rtol=0.0)

        p_ref, m_ref, v_ref = _moment_oracle_step_fp64(
            p_ref,
            g_snapshot,
            m_ref,
            v_ref,
            step_idx,
            no,
            ni,
            is_adam=is_adam,
            lr=lr,
            betas=(0.7, 0.9),
            alpha=0.9,
            eps=1e-5,
            penalty=1.5 if opt_kind == "adam" else (1.0 if opt_kind == "adamw" else 2.0),
            decay=decay,
            transport_first=tf,
            transport_second=ts,
        )
        torch.testing.assert_close(m.atoms.p.detach(), p_ref, atol=1e-11, rtol=1e-10)
        st = opt.state[m.atoms.p]
        if is_adam:
            torch.testing.assert_close(st["exp_avg"], m_ref, atol=1e-11, rtol=1e-10)
            torch.testing.assert_close(st["exp_avg_sq"], v_ref, atol=1e-11, rtol=1e-10)
        else:
            torch.testing.assert_close(st["square_avg"], v_ref, atol=1e-11, rtol=1e-10)


def test_conv2d_cpu_moment_optimizer_relayout_equivariance():
    """Verify relayout() + CSTAdamW preserves Conv2d optimization trajectory on channel_taps."""
    torch.manual_seed(919)
    m_base = _make_conv_layer(
        8, 12, 3, padding=1, atoms=18, atom_layout="channel_taps", dtype=torch.float64
    )
    m_perm = copy.deepcopy(m_base)
    ids = torch.randperm(m_base.atom_count)
    m_perm.atom_state.relayout(ids)

    opt_base = CSTAdamW(
        m_base.parameters(),
        model=m_base,
        lr=0.03,
        movement_penalty=1.0,
        amplitude_weight_decay=0.01,
        transport_first=True,
        transport_second=True,
    )
    opt_perm = CSTAdamW(
        m_perm.parameters(),
        model=m_perm,
        lr=0.03,
        movement_penalty=1.0,
        amplitude_weight_decay=0.01,
        transport_first=True,
        transport_second=True,
    )
    x = torch.randn(2, 8, 5, 5, dtype=torch.float64)
    for _ in range(3):
        opt_base.zero_grad(set_to_none=True)
        opt_perm.zero_grad(set_to_none=True)
        y_base = m_base(x)
        y_perm = m_perm(x)
        torch.testing.assert_close(y_perm, y_base, atol=1e-12, rtol=1e-12)
        y_base.square().mean().backward()
        y_perm.square().mean().backward()
        opt_base.step()
        opt_perm.step()
    torch.testing.assert_close(
        m_perm.atoms.p.detach(), m_base.atoms.p.detach()[ids], atol=1e-11, rtol=1e-10
    )


# =============================================================================
# CUDA ORACLE, PRECISION, EDGE-CASE, RELAYOUT, GRAPH & OPTIMIZER TESTS
# =============================================================================


@requires_cuda
def test_cuda_extension_arch_info_and_weight_helpers(ieee_cuda):
    from torchcst._backends.cuda.algorithms.conv2d.split_fourier.executor import (
        get_extension,
    )

    ext = get_extension()
    sm, cudart = ext.arch_info()
    assert sm >= 80
    assert cudart >= 11000

    # Channel-taps make_w & bwd_w in NCHW and channels_last across spectral_weight/spatial_direct
    torch.manual_seed(301)
    co, ni, kh, kw, a_tap = 24, 16, 3, 3, 12
    p_taps = torch.randn(kh * kw, a_tap, 5, device="cuda", dtype=torch.float32)
    dw = torch.randn(co, ni, kh, kw, device="cuda", dtype=torch.float32)

    p_flat64 = p_taps.reshape(-1, 5).detach().to(torch.float64).requires_grad_(True)
    w_ref = _oracle_conv2d_weight(
        p_flat64, co, ni, (kh, kw), atom_layout="channel_taps"
    )
    (dp_ref,) = torch.autograd.grad(w_ref, p_flat64, dw.to(torch.float64))
    dp_ref = dp_ref.reshape(kh * kw, a_tap, 5)

    for mode_enum in (1, 2):  # 1=spectral_weight, 2=spatial_direct
        for cl in (False, True):
            w_got = ext.channel_taps_make_w(p_taps, co, ni, kh, kw, cl, mode_enum, 0)
            assert w_got.shape == (co, ni, kh, kw)
            if cl:
                assert w_got.is_contiguous(memory_format=torch.channels_last)
            assert _rel_l2(w_got, w_ref) < 3e-5
            dw_in = (
                dw.contiguous(memory_format=torch.channels_last) if cl else dw.contiguous()
            )
            dp_got = ext.channel_taps_bwd_w(p_taps, dw_in, co, ni, kh, kw, mode_enum, 0)
            assert _rel_l2(dp_got, dp_ref) < 3e-5

    # Patch make_w & bwd_w
    torch.manual_seed(302)
    co_p, ci_g, kh_p, kw_p, a_p = 20, 8, 3, 3, 32
    p_patch = torch.randn(a_p, 5, device="cuda", dtype=torch.float32)
    dw_p = torch.randn(co_p, ci_g, kh_p, kw_p, device="cuda", dtype=torch.float32)
    p_p64 = p_patch.detach().to(torch.float64).requires_grad_(True)
    w_p_ref = _oracle_conv2d_weight(
        p_p64, co_p, ci_g, (kh_p, kw_p), atom_layout="patch"
    )
    (dp_p_ref,) = torch.autograd.grad(w_p_ref, p_p64, dw_p.to(torch.float64))
    for mode_enum in (1, 2):
        for cl in (False, True):
            w_p_got = ext.patch_make_w(
                p_patch, co_p, ci_g, kh_p, kw_p, cl, mode_enum, 0
            )
            assert w_p_got.shape == (co_p, ci_g, kh_p, kw_p)
            if cl:
                assert w_p_got.is_contiguous(memory_format=torch.channels_last)
            assert _rel_l2(w_p_got, w_p_ref) < 3e-5
            dw_pin = (
                dw_p.contiguous(memory_format=torch.channels_last)
                if cl
                else dw_p.contiguous()
            )
            dp_p_got = ext.patch_bwd_w(
                p_patch, dw_pin, co_p, ci_g, kh_p, kw_p, mode_enum, 0
            )
            assert _rel_l2(dp_p_got, dp_p_ref) < 3e-5


CONV_GEOMETRIES = (
    # (ci, co, k, stride, padding, dilation, groups, atom_layout, h, w)
    (16, 16, 1, 1, 0, 1, 1, "channel_taps", 8, 8),
    (16, 16, 1, 1, 0, 1, 1, "patch", 8, 8),
    (16, 32, 3, 1, 1, 1, 1, "channel_taps", 10, 10),
    (16, 32, 3, 1, 1, 1, 1, "patch", 10, 10),
    (12, 16, 5, 1, 2, 1, 1, "channel_taps", 9, 9),
    (12, 16, 5, 1, 2, 1, 1, "patch", 9, 9),
    (16, 12, (3, 5), (1, 2), (1, 2), (1, 1), 1, "channel_taps", 9, 11),
    (16, 12, (3, 5), (1, 2), (1, 2), (1, 1), 1, "patch", 9, 11),
    (12, 16, (5, 3), (2, 1), (2, 1), (1, 1), 1, "channel_taps", 11, 9),
    (16, 24, 3, 2, 2, 2, 1, "channel_taps", 12, 12),
    (16, 24, 3, 2, 2, 2, 1, "patch", 12, 12),
    (16, 24, 3, 1, 1, 1, 2, "channel_taps", 8, 8),
    (16, 24, 3, 1, 1, 1, 2, "patch", 8, 8),
    (32, 32, 3, 2, 1, 1, 4, "channel_taps", 12, 12),
    (32, 32, 3, 2, 1, 1, 4, "patch", 12, 12),
    # 3-channel RGB ConvNeXt/ViT patchify stem: ni = 3 * 4 * 4 = 48 (valid % 4 == 0)
    (3, 32, 4, 4, 0, 1, 1, "patch", 16, 16),
)


@requires_cuda
@covering_parametrize(
    [
        ("ci,co,k,stride,padding,dilation,groups,atom_layout,h,w", CONV_GEOMETRIES),
        (
            "plan",
            [
                SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
                SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32,
                SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32,
            ],
        ),
        ("channels_last", [False, True]),
    ],
    pair_axes=((1, 2),),
)
def test_cuda_conv2d_oracle_matrix_fp32_exact(
    ieee_cuda,
    ci,
    co,
    k,
    stride,
    padding,
    dilation,
    groups,
    atom_layout,
    h,
    w,
    plan,
    channels_last,
):
    torch.manual_seed(1000 + ci * 7 + co * 3)
    m = _make_conv_layer(
        ci,
        co,
        k,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        atom_layout=atom_layout,
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
        dtype=torch.float32,
    )
    x_raw = torch.randn(2, ci, h, w, device="cuda", dtype=torch.float32)
    x = (
        x_raw.contiguous(memory_format=torch.channels_last)
        if channels_last
        else x_raw.contiguous()
    ).requires_grad_(True)

    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = m.atoms.p.detach().to(torch.float64).requires_grad_(True)
    y64 = _oracle_conv2d(
        x64,
        p64,
        co,
        ci // groups,
        _pair(k),
        stride=_pair(stride),
        padding=_pair(padding),
        dilation=_pair(dilation),
        groups=groups,
        atom_layout=atom_layout,
    )
    dy = torch.randn_like(y64, dtype=torch.float32)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

    y = m(x)
    assert m._prepared_dispatch.decision.plan == plan
    assert y.dtype == torch.float32
    if channels_last and co > 1 and y.shape[2] * y.shape[3] > 1:
        assert y.is_contiguous(memory_format=torch.channels_last)
    dx, dp = torch.autograd.grad(y, (x, m.atoms.p), dy)
    assert _rel_l2(y, y64) < 5e-5
    assert _rel_l2(dx, dx64) < 5e-5
    assert _rel_l2(dp, dp64) < 5e-5


@requires_cuda
@covering_parametrize(
    [
        ("atom_layout", ["channel_taps", "patch"]),
        ("channels_last", [False, True]),
        (
            "plan,in_dtype,use_autocast,tol",
            [
                (SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32, torch.float32, False, 4e-3),
                (SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_TF32, torch.float32, False, 4e-3),
                (SPLIT_FOURIER_CONV2D_CUDA_AUTO_TF32, torch.float32, False, 4e-3),
                (SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16, torch.float32, False, 3e-2),
                (SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_BF16, torch.float32, False, 3e-2),
                (SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16, torch.bfloat16, False, 3e-2),
                (SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16, torch.float32, True, 3e-2),
            ],
        ),
    ],
    pair_axes=((0, 1),),
)
def test_cuda_conv2d_precisions_tf32_bf16_and_autocast(
    ieee_cuda, atom_layout, channels_last, plan, in_dtype, use_autocast, tol
):
    torch.manual_seed(2024)
    ci, co, k = 16, 32, 3
    m = _make_conv_layer(
        ci,
        co,
        k,
        padding=1,
        atom_layout=atom_layout,
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
        dtype=torch.float32,
    )
    x_f32 = torch.randn(2, ci, 10, 10, device="cuda", dtype=torch.float32)
    x = x_f32.to(in_dtype)
    x = (
        x.contiguous(memory_format=torch.channels_last)
        if channels_last
        else x.contiguous()
    ).requires_grad_(True)

    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = m.atoms.p.detach().to(torch.float64).requires_grad_(True)
    y64 = _oracle_conv2d(
        x64,
        p64,
        co,
        ci,
        (k, k),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        atom_layout=atom_layout,
    )
    dy_f32 = torch.randn_like(y64, dtype=torch.float32)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy_f32.to(torch.float64))

    if use_autocast:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = m(x)
        dy = dy_f32.to(y.dtype)
    else:
        y = m(x)
        dy = dy_f32.to(in_dtype)

    assert y.dtype == in_dtype
    dx, dp = torch.autograd.grad(y, (x, m.atoms.p), dy)
    assert dx.dtype == in_dtype
    assert dp.dtype == torch.float32
    assert _rel_l2(y, y64) < tol
    assert _rel_l2(dx, dx64) < tol
    assert _rel_l2(dp, dp64) < tol


@requires_cuda
@covering_parametrize(
    [
        ("ci,co", [(64, 64), (64, 128), (128, 64)]),
        ("channels_last", [False, True]),
        (
            "plan,tol",
            [
                (SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32, 5e-5),
                (SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_TF32, 4e-3),
                (SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_BF16, 3e-2),
                (SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32, 2e-5),
                (SPLIT_FOURIER_CONV2D_CUDA_NUFFT_TF32, 8e-3),
                (SPLIT_FOURIER_CONV2D_CUDA_NUFFT_BF16, 3e-2),
            ],
        ),
    ],
    pair_axes=((0, 1),),
)
def test_cuda_conv2d_1x1_matrix_free_and_nufft(
    ieee_cuda, ci, co, channels_last, plan, tol
):
    torch.manual_seed(3030 + ci + co)
    m = _make_conv_layer(
        ci,
        co,
        1,
        padding=0,
        atoms=2 * max(ci, co),
        atom_layout="patch",
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
        dtype=torch.float32,
    )
    x = torch.randn(2, ci, 6, 6, device="cuda", dtype=torch.float32)
    x = (
        x.contiguous(memory_format=torch.channels_last)
        if channels_last
        else x.contiguous()
    ).requires_grad_(True)

    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = m.atoms.p.detach().to(torch.float64).requires_grad_(True)
    y64 = _oracle_conv2d(
        x64,
        p64,
        co,
        ci,
        (1, 1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups=1,
        atom_layout="patch",
    )
    dy = torch.randn_like(y64, dtype=torch.float32)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

    y = m(x)
    assert m._prepared_dispatch.decision.plan == plan
    if channels_last:
        assert y.is_contiguous(memory_format=torch.channels_last)
    dx, dp = torch.autograd.grad(y, (x, m.atoms.p), dy)
    assert _rel_l2(y, y64) < tol
    assert _rel_l2(dx, dx64) < tol
    assert _rel_l2(dp, dp64) < tol


@requires_cuda
@pytest.mark.parametrize(
    "plan,tol",
    [
        (SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32, 8e-5),
        (SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16, 3e-2),
    ],
)
def test_cuda_conv2d_1x1_large_width_channels_last_auto_fast_path(
    ieee_cuda, plan, tol
):
    """Exercise the >= 512 channels_last 1x1 zero-copy linear fast path in AUTO mode."""
    torch.manual_seed(4040)
    ci = co = 512
    m = _make_conv_layer(
        ci,
        co,
        1,
        padding=0,
        atoms=512,
        atom_layout="patch",
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
        dtype=torch.float32,
    )
    x = (
        torch.randn(2, ci, 4, 4, device="cuda", dtype=torch.float32)
        .contiguous(memory_format=torch.channels_last)
        .requires_grad_(True)
    )
    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = m.atoms.p.detach().to(torch.float64).requires_grad_(True)
    y64 = _oracle_conv2d(
        x64,
        p64,
        co,
        ci,
        (1, 1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(1, 1),
        groups=1,
        atom_layout="patch",
    )
    dy = torch.randn_like(y64, dtype=torch.float32)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

    y = m(x)
    assert y.is_contiguous(memory_format=torch.channels_last)
    dx, dp = torch.autograd.grad(y, (x, m.atoms.p), dy)
    assert _rel_l2(y, y64) < tol
    assert _rel_l2(dx, dx64) < tol
    assert _rel_l2(dp, dp64) < tol


@requires_cuda
@pytest.mark.parametrize("atom_layout", ["channel_taps", "patch"])
@pytest.mark.parametrize("mode", ["spectral_weight", "spatial_direct"])
def test_cuda_conv2d_retain_weight_zero_saved_w_and_grad_combinations(
    ieee_cuda, atom_layout, mode
):
    torch.manual_seed(5050)
    ci, co, k = 16, 24, 3
    plan_no_ret = ExecutionPlan(
        "cuda_split_fourier_conv2d",
        "v1",
        SplitFourierConv2dRecipe(mode=mode, precision="fp32_exact", retain_weight=False),
    )
    plan_ret = ExecutionPlan(
        "cuda_split_fourier_conv2d",
        "v1",
        SplitFourierConv2dRecipe(mode=mode, precision="fp32_exact", retain_weight=True),
    )
    m = _make_conv_layer(
        ci,
        co,
        k,
        padding=1,
        atom_layout=atom_layout,
        selector=FixedSelector(plan_no_ret, registry=get_registry()),
        device="cuda",
    )
    x = torch.randn(2, ci, 8, 8, device="cuda", requires_grad=True)
    saved_shapes_no_ret: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved_shapes_no_ret.append(tuple(t.shape)), t)[1], lambda t: t
    ):
        y_no_ret = m(x)
    # Strictly ZERO retained [co, ci, kh, kw] weight tensor when retain_weight=False
    assert (co, ci, k, k) not in saved_shapes_no_ret
    dy = torch.randn_like(y_no_ret)
    dx_no_ret, dp_no_ret = torch.autograd.grad(y_no_ret, (x, m.atoms.p), dy)

    m.selector = FixedSelector(plan_ret, registry=get_registry())
    saved_shapes_ret: list[tuple[int, ...]] = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda t: (saved_shapes_ret.append(tuple(t.shape)), t)[1], lambda t: t
    ):
        y_ret = m(x)
    assert (co, ci, k, k) in saved_shapes_ret
    dx_ret, dp_ret = torch.autograd.grad(y_ret, (x, m.atoms.p), dy)

    torch.testing.assert_close(y_ret, y_no_ret, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dx_ret, dx_no_ret, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dp_ret, dp_no_ret, atol=1e-5, rtol=1e-5)

    # All 4 (req_x, req_p) combinations
    m.selector = FixedSelector(plan_no_ret, registry=get_registry())
    for req_x, req_p in ((True, True), (True, False), (False, True), (False, False)):
        xi = x.detach().clone().requires_grad_(req_x)
        m.atoms.p.requires_grad_(req_p)
        yi = m(xi)
        if req_x or req_p:
            targets = ([xi] if req_x else []) + ([m.atoms.p] if req_p else [])
            grads = torch.autograd.grad(yi, targets, dy)
            idx = 0
            if req_x:
                torch.testing.assert_close(grads[idx], dx_no_ret, atol=2e-5, rtol=2e-5)
                idx += 1
            if req_p:
                torch.testing.assert_close(grads[idx], dp_no_ret, atol=2e-5, rtol=2e-5)
        else:
            assert not yi.requires_grad
    m.atoms.p.requires_grad_(True)


@requires_cuda
@covering_parametrize(
    [
        ("atom_layout", ["channel_taps", "patch"]),
        (
            "plan,tol",
            [
                (SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, 1e-4),
                (SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32, 1e-4),
                (SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16, 4e-2),
                (SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_BF16, 4e-2),
            ],
        ),
    ]
)
def test_cuda_conv2d_edge_cases_zero_amp_singularities_and_huge_centers(
    ieee_cuda, atom_layout, plan, tol
):
    """Test amp==0 (nonzero grad_amp, exact zero grad_{c,s}), singularities, and |c|=5000."""
    torch.manual_seed(6060)
    ci, co, k = 16, 20, 3
    m = _make_conv_layer(
        ci,
        co,
        k,
        padding=1,
        atoms=36,
        atom_layout=atom_layout,
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
    )
    no = m.output_chart.features
    ni = m.input_chart.features
    spd_o = speed(no)
    spd_i = speed(ni)
    with torch.no_grad():
        p = m.atoms.p
        half = p.shape[0] // 2
        # Half of atoms have exact zero amplitude
        p[:half, 0].zero_()
        # Exact removable singularities: c = j * speed(n) and (j + n) * speed(n)
        p[0, 1] = 3.0 * spd_o
        p[0, 3] = 5.0 * spd_i
        p[half, 1] = (4.0 + no) * spd_o
        p[half, 3] = (2.0 + ni) * spd_i
        # Huge centers |c| = 5000
        p[half + 1, 1] = 5000.0
        p[half + 1, 3] = -5000.0
        p[half + 2, 1] = -5000.0
        p[half + 2, 3] = 5000.0

    x = torch.randn(2, ci, 8, 8, device="cuda", requires_grad=True)
    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = m.atoms.p.detach().to(torch.float64).requires_grad_(True)
    y64 = _oracle_conv2d(
        x64,
        p64,
        co,
        ci,
        (k, k),
        stride=(1, 1),
        padding=(1, 1),
        dilation=(1, 1),
        groups=1,
        atom_layout=atom_layout,
    )
    dy = torch.randn_like(y64, dtype=torch.float32)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

    y = m(x)
    dx, dp = torch.autograd.grad(y, (x, m.atoms.p), dy)
    assert y.isfinite().all() and dx.isfinite().all() and dp.isfinite().all()
    assert _rel_l2(y, y64) < tol
    assert _rel_l2(dx, dx64) < tol
    assert _rel_l2(dp, dp64) < tol
    # Zero-amplitude atoms MUST have nonzero grad_amp and exact zero grad_{co,so,ci,si}
    assert dp[:half, 0].abs().max().item() > 1e-4
    torch.testing.assert_close(
        dp[:half, 1:], torch.zeros_like(dp[:half, 1:]), atol=0.0, rtol=0.0
    )


@requires_cuda
@covering_parametrize(
    [
        ("atom_layout,k", [("channel_taps", 3), ("channel_taps", 5), ("patch", 3)]),
        (
            "plan",
            [
                SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32,
                SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32,
                SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16,
            ],
        ),
    ]
)
def test_cuda_conv2d_relayout_invariance(ieee_cuda, atom_layout, k, plan):
    """AtomState.relayout() must preserve Y, dX and permute dP identically on CUDA."""
    torch.manual_seed(7070 + k)
    ci, co = 12, 16
    m = _make_conv_layer(
        ci,
        co,
        k,
        padding=k // 2,
        atom_layout=atom_layout,
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
    )
    x = torch.randn(2, ci, 8, 8, device="cuda", requires_grad=True)
    y0 = m(x)
    dy = torch.randn_like(y0)
    dx0, dp0 = torch.autograd.grad(y0, (x, m.atoms.p), dy)

    ids = torch.randperm(m.atom_count, device="cuda")
    m.atom_state.relayout(ids)
    y1 = m(x)
    dx1, dp1 = torch.autograd.grad(y1, (x, m.atoms.p), dy)

    tol = 2e-5 if plan.recipe.precision == "fp32_exact" else 2e-2
    torch.testing.assert_close(y1, y0, atol=tol, rtol=tol)
    torch.testing.assert_close(dx1, dx0, atol=tol, rtol=tol)
    torch.testing.assert_close(dp1, dp0[ids], atol=tol, rtol=tol)

    # Checkpoint reload preserves relayout mapping
    restored = _make_conv_layer(
        ci,
        co,
        k,
        padding=k // 2,
        atoms=m.atom_count,
        atom_layout=atom_layout,
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
    )
    restored.load_state_dict(m.state_dict())
    torch.testing.assert_close(restored(x), y0, atol=tol, rtol=tol)


@requires_cuda
@pytest.mark.parametrize(
    "atom_layout,k,plan,channels_last",
    [
        ("channel_taps", 3, SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32, False),
        ("channel_taps", 3, SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32, True),
        ("channel_taps", 3, SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16, True),
        ("patch", 3, SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, False),
        ("patch", 3, SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16, True),
        ("patch", 1, SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32, True),
        ("patch", 1, SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32, True),
    ],
)
def test_cuda_conv2d_graph_replay_tracks_live_atom_updates(
    ieee_cuda, atom_layout, k, plan, channels_last
):
    torch.manual_seed(8080 + k)
    ci, co = 32, 32
    m = _make_conv_layer(
        ci,
        co,
        k,
        padding=k // 2,
        atom_layout=atom_layout,
        selector=FixedSelector(plan, registry=get_registry()),
        device="cuda",
    )
    x = torch.randn(2, ci, 8, 8, device="cuda", dtype=torch.float32)
    x = (
        x.contiguous(memory_format=torch.channels_last)
        if channels_last
        else x.contiguous()
    ).requires_grad_(True)

    def fwd_bwd():
        y = m(x)
        dx, dp = torch.autograd.grad(y.square().mean(), (x, m.atoms.p))
        return y, dx, dp

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fwd_bwd()
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fwd_bwd()

    tol = 3e-5 if plan.recipe.precision == "fp32_exact" else 2e-2
    for step in range(4):
        with torch.no_grad():
            m.atoms.p.add_(0.03 * (step + 1))
            x.add_(0.05 * ((-1) ** step))
        graph.replay()
        eager = fwd_bwd()
        for got, want in zip(captured, eager, strict=True):
            torch.testing.assert_close(got, want, atol=tol, rtol=tol)


class _MiniResNetCST(nn.Module):
    """8-layer mixed CSTConv2d (stem + 3x3 channel_taps + 1x1 patch + grouped) + nn.Conv2d/BN."""

    def __init__(self, selector, *, device: str | torch.device):
        super().__init__()
        self.stem = _make_conv_layer(
            3, 16, 4, stride=4, padding=0, atoms=48, atom_layout="patch", selector=selector, device=device
        )
        self.bn0 = nn.BatchNorm2d(16, device=device)
        self.c1 = _make_conv_layer(
            16, 16, 3, padding=1, atoms=72, atom_layout="channel_taps", selector=selector, device=device
        )
        self.c2 = _make_conv_layer(
            16, 32, 3, stride=2, padding=1, atoms=72, atom_layout="channel_taps", selector=selector, device=device
        )
        self.skip1 = _make_conv_layer(
            16, 32, 1, stride=2, padding=0, atoms=64, atom_layout="patch", selector=selector, device=device
        )
        self.c3 = _make_conv_layer(
            32, 32, 3, padding=1, groups=2, atoms=72, atom_layout="channel_taps", selector=selector, device=device
        )
        self.c4 = _make_conv_layer(
            32, 32, 3, padding=1, atoms=72, atom_layout="channel_taps", selector=selector, device=device
        )
        self.c5 = _make_conv_layer(
            32, 64, 3, stride=2, padding=1, atoms=72, atom_layout="channel_taps", selector=selector, device=device
        )
        self.proj = _make_conv_layer(
            64, 64, 1, padding=0, atoms=96, atom_layout="patch", selector=selector, device=device
        )
        self.head = nn.Conv2d(64, 8, kernel_size=1, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn0(self.stem(x)))
        h = F.silu(self.c1(h)) + h
        h = F.silu(self.c2(h) + self.skip1(h))
        h = F.silu(self.c3(h)) + h
        h = F.silu(self.c4(h)) + h
        h = F.silu(self.c5(h))
        h = F.silu(self.proj(h))
        return self.head(h).mean(dim=(2, 3))


@requires_cuda
@pytest.mark.parametrize(
    "opt_kind",
    [
        pytest.param("cst_adam", marks=pytest.mark.slow),
        "cst_adamw_tf",
        pytest.param("cst_adam_both", marks=pytest.mark.slow),
        "cst_rmsprop",
    ],
)
def test_cuda_conv2d_multilayer_resnet_moment_optimizers_cuda_graph(
    ieee_cuda, opt_kind
):
    """8-layer ResNet-style CSTConv2d + PR #186 moment optimizers: CUDA Graph vs Eager vs CPU."""
    torch.manual_seed(9090)
    selector_cuda = FixedSelector(
        SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, registry=get_registry()
    )
    model_cpu = _MiniResNetCST(selector=None, device="cpu")
    model_eager = _MiniResNetCST(selector=selector_cuda, device="cuda")
    model_graph = _MiniResNetCST(selector=selector_cuda, device="cuda")
    model_eager.load_state_dict(model_cpu.state_dict())
    model_graph.load_state_dict(model_cpu.state_dict())

    def make_opt(mod, *, capturable: bool):
        cst_params = [m.atoms.p for m in mod.modules() if isinstance(m, CSTConv2d)]
        cst_ids = {id(p) for p in cst_params}
        other_params = [p for p in mod.parameters() if id(p) not in cst_ids]
        groups = [{"params": cst_params}, {"params": other_params}]
        if opt_kind == "cst_adam":
            opt = CSTAdam(
                groups,
                model=mod,
                lr=0.01,
                movement_penalty=1.0,
                capturable=capturable,
            )
        elif opt_kind == "cst_adamw_tf":
            opt = CSTAdamW(
                groups,
                model=mod,
                lr=0.01,
                movement_penalty=1.0,
                amplitude_weight_decay=0.01,
                transport_first=True,
                capturable=capturable,
            )
        elif opt_kind == "cst_adam_both":
            opt = CSTAdam(
                groups,
                model=mod,
                lr=0.01,
                movement_penalty=1.5,
                transport_first=True,
                transport_second=True,
                capturable=capturable,
            )
        else:
            opt = CSTRMSprop(
                groups,
                model=mod,
                lr=0.01,
                movement_penalty=1.0,
                transport_second=True,
                capturable=capturable,
            )
        assert len(opt._fourier_widths) == 8
        return opt

    opt_cpu = make_opt(model_cpu, capturable=False)
    opt_eager = make_opt(model_eager, capturable=True)
    opt_graph = make_opt(model_graph, capturable=True)

    torch.manual_seed(9191)
    batches_cpu = [torch.randn(2, 3, 32, 32) for _ in range(4)]
    targets_cpu = [torch.randint(0, 8, (2,)) for _ in range(4)]

    # 1. CPU reference (4 steps)
    for xb, yb in zip(batches_cpu, targets_cpu, strict=True):
        opt_cpu.zero_grad(set_to_none=True)
        F.cross_entropy(model_cpu(xb), yb).backward()
        opt_cpu.step()

    # 2. CUDA eager (4 steps)
    for xb, yb in zip(batches_cpu, targets_cpu, strict=True):
        opt_eager.zero_grad(set_to_none=True)
        F.cross_entropy(model_eager(xb.cuda()), yb.cuda()).backward()
        opt_eager.step()

    # 3. CUDA Graph capture + replay (4 steps)
    x_buf = batches_cpu[0].cuda()
    y_buf = targets_cpu[0].cuda()

    def graph_step():
        opt_graph.zero_grad(set_to_none=True)
        F.cross_entropy(model_graph(x_buf), y_buf).backward()
        opt_graph.step()

    # Warmup on a throwaway clone so initial graph step is step 1 cleanly, or use a side stream
    # Note: warmup step initializes CUDA extension & cuDNN handles without advancing model_graph
    warmup_clone = copy.deepcopy(model_graph)
    warmup_opt = make_opt(warmup_clone, capturable=True)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        warmup_opt.zero_grad(set_to_none=True)
        F.cross_entropy(warmup_clone(x_buf), y_buf).backward()
        warmup_opt.step()
    torch.cuda.current_stream().wait_stream(side)
    del warmup_clone, warmup_opt

    # Initialize optimizer state buffers before capture (standard PyTorch capturable pattern)
    # Run step 0 in graph capture itself: step 0 executes during capture? No, capture does NOT execute.
    # To avoid lazy state allocation during capture, run step 1 eagerly on model_graph,
    # then capture and replay steps 2, 3, 4!
    x_buf.copy_(batches_cpu[0].cuda())
    y_buf.copy_(targets_cpu[0].cuda())
    graph_step()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_step()

    for xb, yb in zip(batches_cpu[1:], targets_cpu[1:], strict=True):
        x_buf.copy_(xb.cuda())
        y_buf.copy_(yb.cuda())
        graph.replay()
    torch.cuda.synchronize()

    # Verify parameters & optimizer state parity: Graph vs Eager (tight) and Graph vs CPU
    for p_cpu, p_eager, p_graph in zip(
        model_cpu.parameters(), model_eager.parameters(), model_graph.parameters(), strict=True
    ):
        torch.testing.assert_close(p_graph, p_eager, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(p_graph.cpu(), p_cpu, atol=2e-4, rtol=2e-4)

        st_cpu = opt_cpu.state[p_cpu]
        st_eager = opt_eager.state[p_eager]
        st_graph = opt_graph.state[p_graph]
        assert set(st_graph.keys()) == set(st_eager.keys()) == set(st_cpu.keys())
        for key in st_graph:
            vg = st_graph[key]
            ve = st_eager[key]
            vc = st_cpu[key]
            if isinstance(vg, torch.Tensor):
                torch.testing.assert_close(vg, ve, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(vg.cpu(), vc, atol=2e-4, rtol=2e-4)
            else:
                assert vg == ve == vc
