"""CPU contract tests and CUDA oracle/graph/optimizer tests for Split Fourier CUDA."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from torchcst import (
    CSTLinear,
    Dispatcher,
    FixedSelector,
    GaussianSpec,
    LinearBinding,
    LinearInputs,
    SplitFourierAdam,
    chart_presets,
    kernels,
)
from torchcst.optim import SplitFourierTrustAdam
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
    "plan",
    [
        *ALL_PLANS,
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
    ],
)
def test_plan_json_roundtrip(plan, tmp_path):
    data = REGISTRY.dump_plan(plan)
    assert data == asdict(plan)
    assert REGISTRY.load_plan(data) == plan
    text = REGISTRY.dumps_plan(plan)
    assert json.loads(text) == data
    assert text == REGISTRY.dumps_plan(plan)
    restored = REGISTRY.loads_plan(text)
    assert restored == plan
    assert type(restored.recipe) is type(plan.recipe)
    path = tmp_path / "split_fourier_plan.json"
    path.write_text(text, encoding="utf-8")
    assert REGISTRY.loads_plan(path.read_bytes()) == plan


@pytest.mark.parametrize(
    "bad_plan,exc_type",
    [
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
    ],
)
def test_invalid_recipes_rejected_on_validation_and_serialization(bad_plan, exc_type):
    with pytest.raises(exc_type):
        REGISTRY.validate_plan(bad_plan)
    with pytest.raises(exc_type):
        REGISTRY.dumps_plan(bad_plan)
    ctx = _context()
    with pytest.raises(exc_type):
        validate_plan_context(REGISTRY, bad_plan, ctx)


@pytest.mark.parametrize("cc", [(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)])
@pytest.mark.parametrize("execution_mode", ["eager", "cuda_graph"])
def test_supports_ampere_through_blackwell_eager_and_graph(cc, execution_mode):
    ctx = _context(
        device=DeviceInfo("cuda", 0, f"SM{cc[0]}{cc[1]}", cc, 80),
        execution_mode=execution_mode,
    )
    for plan in ALL_PLANS:
        alg, bound = validate_plan_context(REGISTRY, plan, ctx)
        assert alg.supports(ctx, plan.recipe).supported
        assert isinstance(bound, int) and bound > 0


@pytest.mark.parametrize(
    "overrides,match",
    [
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
    ],
)
def test_supports_rejects_invalid_runtime_contexts(overrides, match):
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
            match == r"\[atoms, 5\]" and any("[atoms, 5]" in r for r in res.reasons)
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


@pytest.mark.parametrize("mode", ["lambda_reg", "tr_wscale", "tr_gain", "tr_gain_sq"])
@pytest.mark.parametrize("no,ni", [(8, 8), (12, 16)])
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
@pytest.mark.parametrize(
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
)
@pytest.mark.parametrize(
    "plan",
    [
        SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
        SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
        SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
        SPLIT_FOURIER_CUDA_NUFFT_FP32,
    ],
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
@pytest.mark.parametrize(
    "req_x,req_p", [(True, True), (True, False), (False, True), (False, False)]
)
def test_cuda_requires_grad_combinations_and_zero_retained_weight(plan, req_x, req_p):
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(404)
        no, ni, batch, atoms = 32, 32, 48, 96
        op = _operator(no, ni)
        p = torch.randn(atoms, 5, device="cuda", dtype=torch.float32, requires_grad=req_p)
        x = torch.randn(batch, ni, device="cuda", dtype=torch.float32, requires_grad=req_x)
        binding = LinearBinding(op, p)
        y = Dispatcher(registry=REGISTRY).run(binding, LinearInputs(x), plan=plan)

        # Verify zero retained dense W when retain_weight=False
        if (req_x or req_p) and not plan.recipe.retain_weight:
            saved = getattr(y.grad_fn, "saved_tensors", ())
            assert all(tuple(t.shape) != (no, ni) for t in saved)

        x64 = x.detach().to(torch.float64).requires_grad_(req_x)
        p64 = p.detach().to(torch.float64).requires_grad_(req_p)
        y64 = _oracle_linear(x64, p64, no, ni)

        tol_y, tol_dx, tol_dp = _tolerances(plan.recipe.mode, plan.recipe.precision)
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

                def mlen(u):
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
