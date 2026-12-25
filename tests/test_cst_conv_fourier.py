"""Exercise the channel-tap mathematical layout through the public Conv2d."""

import math
from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from dispatch_cases import default_conv2d_plan, fixed_plan

from torchcst import ChebyshevSpec, CSTConv2d, chart_presets, kernels
from torchcst._backends.catalog import get_registry
from torchcst._backends.cuda.algorithms.conv2d.channel_algorithm import (
    CHANNEL_FOURIER,
    CHANNEL_FOURIER_ACTIVE,
    ChannelFourierRecipe,
)
from torchcst._backends.dispatch import Dispatcher, FixedSelector, UnsupportedPlan
from torchcst._backends.schema import DeviceInfo, ExecutionPlan, PrecisionPolicy
from torchcst._backends.torch.algorithms.conv2d import (
    TORCH_CHANNEL_CONV2D,
    TORCH_MATERIALIZED_CONV2D,
)
from torchcst.operators.conv2d import Conv2dInputs

LAYERS = (
    (1, 16, 32, 32, 1),
    (3, 16, 32, 32, 1),
    (3, 32, 32, 32, 1),
    (1, 32, 64, 32, 2),
    (3, 32, 64, 32, 2),
    (3, 64, 64, 16, 1),
    (1, 64, 128, 16, 2),
    (3, 64, 128, 16, 2),
    (3, 128, 128, 8, 1),
)


def layer(k=3, ci=16, co=32, stride=1, *, dtype=torch.float32, **options):
    grid = chart_presets.regular_grid
    config = dict(
        charts=(grid(co, geometry="flat_torus"), grid(ci, geometry="flat_torus")),
        in_channels=ci,
        out_channels=co,
        kernel_size=k,
        stride=stride,
        padding=k // 2 if stride == 1 else 0,
        atoms=4 * k**2,
        kernel=kernels.product(
            kernels.cell_mass(ChebyshevSpec(modes=8)),
            coordinates=kernels.rational_radius(radius_max=min(ci, co) // 2),
        ),
        atom_layout="channel_taps",
        dtype=dtype,
    )
    config.update(options)
    return CSTConv2d(**config)


def initialize_rows(model):
    rows = model.atoms.p
    with torch.no_grad():
        rows[:, 0].copy_(torch.linspace(-0.35, 0.5, len(rows), device=rows.device))
        rows[:, 1].copy_(rows.new_tensor([0, 0.23, 0.73, 1]).repeat(len(rows) // 4))
        rows[:, 2].add_(model.out_channels - 0.21)
        rows[:, 3].sub_(model.in_channels + 0.31)


def test_channel_tap_layout_preserves_ownership_and_gradients_across_relayout():
    m = layer(dtype=torch.float64)
    initialize_rows(m)
    x = torch.randn(1, 16, 6, 7, dtype=torch.float64)
    assert default_conv2d_plan(m, x) == TORCH_CHANNEL_CONV2D
    count = m.atom_count
    weights = m.materialized_atoms()
    assert m.patch_features == 16 * 9
    assert weights.shape == (count, 32, 16, 3, 3)
    for tap in range(9):
        block = weights[4 * tap : 4 * (tap + 1)].flatten(-2)
        assert block[..., :tap].count_nonzero() == 0
        assert block[..., tap + 1 :].count_nonzero() == 0
        assert block[..., tap].count_nonzero() > 0
    expected = F.conv2d(x, weights.sum(dim=0), padding=1)
    torch.testing.assert_close(m(x), expected)
    torch.testing.assert_close(
        m.cst_derivatives().represented(), m.dense_weight().flatten(1)
    )
    (grad,) = torch.autograd.grad(m(x).square().sum(), m.atoms.p)
    ids = torch.arange(count).roll(5)
    m.atom_state.relayout(ids)
    torch.testing.assert_close(m(x), expected)
    (moved_grad,) = torch.autograd.grad(m(x).square().sum(), m.atoms.p)
    torch.testing.assert_close(moved_grad, grad[ids])
    restored = layer(
        dtype=torch.float64, selector=fixed_plan(TORCH_MATERIALIZED_CONV2D)
    )
    restored.load_state_dict(m.state_dict())
    torch.testing.assert_close(restored(x), expected)


def test_conv_fourier_selection_and_rejection_use_live_context():
    registry = get_registry()
    plan = registry.loads_plan(registry.dumps_plan(CHANNEL_FOURIER))
    active = registry.loads_plan(registry.dumps_plan(CHANNEL_FOURIER_ACTIVE))
    m = layer(selector=fixed_plan(CHANNEL_FOURIER))
    inp = torch.randn(1, 16, 6, 7)
    with pytest.raises(UnsupportedPlan, match="CUDA FP32"):
        m(inp)
    dispatch = Dispatcher(registry=registry)
    context = replace(
        m.build_context(Conv2dInputs(inp)),
        device=DeviceInfo("cuda", 0, "RTX 3090", (8, 6)),
    )
    assert dispatch.select(context, plan=plan).plan == CHANNEL_FOURIER
    assert dispatch.select(context, plan=active).plan == CHANNEL_FOURIER_ACTIVE
    graph = replace(context, execution_mode="cuda_graph")
    assert dispatch.select(graph, plan=plan).plan == CHANNEL_FOURIER
    for bad, candidate, message in (
        (graph, active, "requires eager"),
        (replace(context, atom_layout="patch"), plan, "channel_taps"),
        (replace(context, dtype=torch.float64), plan, "CUDA FP32"),
        (replace(context, precision=PrecisionPolicy(autocast=True)), plan, "autocast"),
        (replace(context, precision=PrecisionPolicy(allow_tf32=True)), plan, "TF32"),
        (replace(context, groups=2), plan, "groups=1"),
    ):
        with pytest.raises(UnsupportedPlan, match=message):
            dispatch.select(bad, plan=candidate)
    m.selector = FixedSelector(
        plan, registry=registry, fallback_plan=TORCH_CHANNEL_CONV2D
    )
    torch.testing.assert_close(m(inp), F.conv2d(inp, m.dense_weight(), padding=1))


def test_channel_tap_layout_is_a_checkpoint_contract():
    with pytest.raises(ValueError, match="equal number"):
        layer(atoms=10)
    m = layer(k=1, atom_layout="patch")
    assert "atom_layout" not in m.get_extra_state()["layout"]
    with pytest.raises(RuntimeError, match="CST site checkpoint contract"):
        layer(k=1).load_state_dict(m.state_dict())


@pytest.fixture
def ieee_cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires CUDA compute capability 8.0+")
    matmul = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn


@pytest.mark.parametrize("k,ci,co,size,stride", LAYERS)
def test_public_fourier_wideresnet_shapes(ieee_cuda, k, ci, co, size, stride):
    atom_layout = "patch" if k == 1 else "channel_taps"
    ref = layer(
        k,
        ci,
        co,
        stride,
        dtype=torch.float64,
        selector=fixed_plan(TORCH_MATERIALIZED_CONV2D),
        atom_layout=atom_layout,
    )
    model = layer(
        k, ci, co, stride, selector=fixed_plan(CHANNEL_FOURIER), atom_layout=atom_layout
    )
    initialize_rows(model)
    ref.load_state_dict(model.state_dict())
    model.cuda()
    x = torch.randn(1, ci, size, size, dtype=torch.float64).requires_grad_()

    def apply(m, x):
        if k == 3 and stride == 2:
            x = F.pad(x, (0, 1, 0, 1))
        return m(x)

    expected = apply(ref, x)
    dy = torch.randn_like(expected)
    ref_grads = torch.autograd.grad(expected, (x, ref.atoms.p), dy)
    gpu_x = x.detach().to(device="cuda", dtype=torch.float32)
    gpu_x = gpu_x.contiguous(memory_format=torch.channels_last).requires_grad_()
    for plan in (CHANNEL_FOURIER, CHANNEL_FOURIER_ACTIVE):
        model.selector = fixed_plan(plan)
        actual = apply(model, gpu_x)
        grads = torch.autograd.grad(actual, (gpu_x, model.atoms.p), dy.to(actual))
        assert model._prepared_dispatch.decision.plan == plan
        for have, want in zip((actual, *grads), (expected, *ref_grads), strict=True):
            torch.testing.assert_close(
                have.cpu().double(), want, atol=1.2e-4, rtol=5e-4
            )


def test_public_fourier_graph_replay_tracks_live_atom_rows(ieee_cuda):
    m = layer(selector=fixed_plan(CHANNEL_FOURIER)).cuda()
    initialize_rows(m)
    x = torch.randn(1, 16, 7, 7, device="cuda", requires_grad=True)

    def forward_backward():
        y = m(x)
        return y, *torch.autograd.grad(y.square().mean(), (x, m.atoms.p))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        forward_backward()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward_backward()
    with torch.no_grad():
        m.atoms.p[:, 1].fill_(0.8)
        m.atoms.p[:, 3].add_(0.31)
        x.add_(0.1)
    graph.replay()
    for actual, expected in zip(captured, forward_backward(), strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=5e-4)


def _v2_channel_fourier_exports():
    from torchcst._backends.cuda.algorithms.conv2d.channel_algorithm import (
        CHANNEL_FOURIER_V2_BF16,
        CHANNEL_FOURIER_V2_FP32,
        CHANNEL_FOURIER_V2_TF32,
        ChannelFourierV2Recipe,
    )

    return (
        CHANNEL_FOURIER_V2_FP32,
        CHANNEL_FOURIER_V2_TF32,
        CHANNEL_FOURIER_V2_BF16,
        ChannelFourierV2Recipe,
    )


def test_cst_conv2d_warms_execution_declaration_and_channel_tap_rows_fast_path():
    m = layer(dtype=torch.float64)
    initialize_rows(m)
    assert "_execution_declaration" in m.__dict__
    assert m.atom_state.layout_version == 0
    assert m.atom_state._id_to_row._version == 0

    with torch.no_grad():
        rows = m.channel_tap_rows()
    assert rows.shape == (9, 4, 4)
    assert rows.data_ptr() == m.atoms.p.data_ptr()
    torch.testing.assert_close(rows, m.atoms.p.detach().reshape(9, 4, 4))

    x = torch.randn(1, 16, 6, 7, dtype=torch.float64)
    expected = m(x).detach()
    original_rows = rows.clone()

    # Relayout increments layout_version and must restore stable tap ownership.
    ids = torch.arange(m.atom_count).roll(7)
    m.atom_state.relayout(ids)
    assert m.atom_state.layout_version == 1
    with torch.no_grad():
        torch.testing.assert_close(m.channel_tap_rows(), original_rows)
    torch.testing.assert_close(m(x), expected)

    # Even a strict=False checkpoint restore without _extra_state must bump
    # _id_to_row._version and disable the identity-layout shortcut.
    strict_false = layer(dtype=torch.float64)
    state = m.state_dict()
    state.pop("atom_state._extra_state")
    strict_false.load_state_dict(state, strict=False)
    assert strict_false.atom_state.layout_version == 0
    assert strict_false.atom_state._id_to_row._version != 0
    with torch.no_grad():
        torch.testing.assert_close(strict_false.channel_tap_rows(), original_rows)
    torch.testing.assert_close(strict_false(x), expected)


def test_conv_fourier_v2_selection_and_rejection_use_live_context():
    v2_fp32, v2_tf32, v2_bf16, v2_recipe_cls = _v2_channel_fourier_exports()
    registry = get_registry()
    dispatch = Dispatcher(registry=registry)

    for plan in (v2_fp32, v2_tf32, v2_bf16):
        assert isinstance(plan.recipe, v2_recipe_cls)
        assert registry.loads_plan(registry.dumps_plan(plan)) == plan
        sorted_plan = ExecutionPlan(
            plan.algorithm_id,
            plan.algorithm_revision,
            replace(plan.recipe, sort_owners=True),
        )
        assert registry.loads_plan(registry.dumps_plan(sorted_plan)) == sorted_plan

    m = layer(selector=fixed_plan(v2_fp32))
    inp = torch.randn(1, 16, 6, 7)
    with pytest.raises(UnsupportedPlan):
        m(inp)

    base = replace(
        m.build_context(Conv2dInputs(inp)),
        device=DeviceInfo("cuda", 0, "RTX 3090", (8, 6)),
    )
    policies = {
        "strict": PrecisionPolicy(autocast=False, allow_tf32=False),
        "tf32": PrecisionPolicy(autocast=False, allow_tf32=True),
        "autocast": PrecisionPolicy(autocast=True, allow_tf32=False),
        "autocast_tf32": PrecisionPolicy(autocast=True, allow_tf32=True),
    }
    matrix = (
        (
            v2_fp32,
            {"strict": True, "tf32": False, "autocast": False, "autocast_tf32": False},
        ),
        (
            v2_tf32,
            {"strict": True, "tf32": True, "autocast": False, "autocast_tf32": False},
        ),
        (
            v2_bf16,
            {"strict": True, "tf32": True, "autocast": True, "autocast_tf32": True},
        ),
    )
    for plan, expected_support in matrix:
        for policy_name, policy in policies.items():
            ctx = replace(base, precision=policy)
            if expected_support[policy_name]:
                assert dispatch.select(ctx, plan=plan).plan == plan
                graph_ctx = replace(ctx, execution_mode="cuda_graph")
                assert dispatch.select(graph_ctx, plan=plan).plan == plan
            else:
                with pytest.raises(UnsupportedPlan):
                    dispatch.select(ctx, plan=plan)

        for bad in (
            replace(base, atom_layout="patch"),
            replace(base, dtype=torch.float64),
            replace(base, groups=2),
            replace(base, deterministic=True),
        ):
            with pytest.raises(UnsupportedPlan):
                dispatch.select(bad, plan=plan)

    algorithm = registry.get(v2_fp32.algorithm_id, revision=v2_fp32.algorithm_revision)
    for bad_recipe in (
        replace(v2_fp32.recipe, precision="fp16"),
        replace(v2_fp32.recipe, sort_owners=1),
    ):
        with pytest.raises((TypeError, ValueError)):
            algorithm.validate_recipe(bad_recipe)


@pytest.fixture
def cuda_ampere():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires CUDA compute capability 8.0+")
    matmul = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn


def _configure_precision_mode(mode: str):
    if mode == "fp32_exact":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        return nullcontext()
    if mode == "tf32":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        return nullcontext()
    if mode == "bf16":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    raise ValueError(f"unknown precision mode {mode!r}")


LAYOUT_TEST_SHAPES = (
    (1, 16, 32, 16, 1),
    (3, 16, 32, 16, 1),
    (3, 32, 64, 16, 2),
    (3, 128, 128, 8, 1),
)


@pytest.mark.parametrize("k,ci,co,size,stride", LAYOUT_TEST_SHAPES)
@pytest.mark.parametrize(
    "memory_format", [torch.contiguous_format, torch.channels_last]
)
def test_public_fourier_nchw_and_nhwc_parity_v1_and_v2(
    cuda_ampere, k, ci, co, size, stride, memory_format
):
    v2_fp32, v2_tf32, v2_bf16, _ = _v2_channel_fourier_exports()
    atom_layout = "patch" if k == 1 else "channel_taps"
    ref = layer(
        k,
        ci,
        co,
        stride,
        dtype=torch.float64,
        selector=fixed_plan(TORCH_MATERIALIZED_CONV2D),
        atom_layout=atom_layout,
    )
    model = layer(
        k, ci, co, stride, selector=fixed_plan(CHANNEL_FOURIER), atom_layout=atom_layout
    )
    initialize_rows(model)
    ref.load_state_dict(model.state_dict())
    model.cuda()

    x = torch.randn(1, ci, size, size, dtype=torch.float64).requires_grad_()

    def apply(m, inp):
        if k == 3 and stride == 2:
            inp = F.pad(inp, (0, 1, 0, 1))
        return m(inp)

    expected = apply(ref, x)
    dy = torch.randn_like(expected)
    ref_grads = torch.autograd.grad(expected, (x, ref.atoms.p), dy)

    gpu_x = (
        x.detach()
        .to(device="cuda", dtype=torch.float32)
        .contiguous(memory_format=memory_format)
        .requires_grad_()
    )

    plan_specs = (
        (CHANNEL_FOURIER, "fp32_exact", 1.2e-4, 5e-4),
        (CHANNEL_FOURIER_ACTIVE, "fp32_exact", 1.2e-4, 5e-4),
        (v2_fp32, "fp32_exact", 1.2e-4, 5e-4),
        (v2_tf32, "tf32", 5e-3, 1.5e-2),
        (v2_bf16, "bf16", 3e-2, 5e-2),
    )
    for plan, mode, atol, rtol in plan_specs:
        model.selector = fixed_plan(plan)
        with _configure_precision_mode(mode):
            actual = apply(model, gpu_x)
            grads = torch.autograd.grad(
                actual, (gpu_x, model.atoms.p), dy.to(device=actual.device, dtype=actual.dtype)
            )
        assert model._prepared_dispatch.decision.plan == plan
        assert actual.is_contiguous(memory_format=memory_format)
        for have, want in zip((actual, *grads), (expected, *ref_grads), strict=True):
            torch.testing.assert_close(
                have.detach().cpu().double(), want, atol=atol, rtol=rtol
            )


@pytest.mark.parametrize("mode", ["fp32_exact", "tf32", "bf16"])
def test_public_fourier_v2_graph_replay_live_bank_switching(cuda_ampere, mode):
    v2_fp32, v2_tf32, v2_bf16, _ = _v2_channel_fourier_exports()
    plan = {"fp32_exact": v2_fp32, "tf32": v2_tf32, "bf16": v2_bf16}[mode]
    # 128-channel dyadic hierarchy with radius_min=radius_birth=0.5, radius_max=64
    # exposes all 8 active Fourier banks: 0, 1, 3, 5, 7, 9, 11, 13.
    grid = chart_presets.regular_grid
    m = CSTConv2d(
        charts=(grid(128, geometry="flat_torus"), grid(128, geometry="flat_torus")),
        in_channels=128,
        out_channels=128,
        kernel_size=3,
        stride=1,
        padding=1,
        atoms=4 * 9,
        kernel=kernels.product(
            kernels.cell_mass(ChebyshevSpec(modes=8)),
            coordinates=kernels.rational_radius(
                radius_min=0.5, radius_birth=0.5, radius_max=64
            ),
        ),
        atom_layout="channel_taps",
        selector=fixed_plan(plan),
        dtype=torch.float32,
    ).cuda()
    initialize_rows(m)
    # Start with every atom strictly inside bank 0 (R = 0.5) during capture so
    # subsequent replays force device-side d_active_mask to activate new banks.
    with torch.no_grad():
        m.atoms.p[:, 1].zero_()

    x = (
        torch.randn(1, 128, 8, 8, device="cuda", dtype=torch.float32)
        .contiguous(memory_format=torch.channels_last)
        .requires_grad_()
    )

    def forward_backward():
        with _configure_precision_mode(mode):
            y = m(x)
            loss = y.float().square().mean()
            dx, dp = torch.autograd.grad(loss, (x, m.atoms.p))
        return y, dx, dp

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        forward_backward()
    torch.cuda.current_stream().wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = forward_backward()

    bank_targets = (
        (0, 0.5),
        (1, 0.75),
        (3, 1.5),
        (5, 3.0),
        (7, 6.0),
        (9, 12.0),
        (11, 24.0),
        (13, 48.0),
    )
    q_values = [
        0.0 if radius == 0.5 else math.log2(radius / 0.5) / 7.0
        for _, radius in bank_targets
    ]
    atol, rtol = {
        "fp32_exact": (2e-5, 5e-4),
        "tf32": (2e-4, 2e-3),
        "bf16": (3e-3, 1e-2),
    }[mode]

    for step_idx, q in enumerate(q_values):
        with torch.no_grad():
            m.atoms.p[:, 1].fill_(q)
            m.atoms.p[:, 2].add_(0.17 * (step_idx + 1))
            m.atoms.p[:, 3].sub_(0.23 * (step_idx + 1))
            x.add_(0.05)
        graph.replay()
        expected = forward_backward()
        for actual, want in zip(captured, expected, strict=True):
            torch.testing.assert_close(
                actual.float(), want.float(), atol=atol, rtol=rtol
            )

    # Mixed multi-bank mutation activating all 8 banks simultaneously in one replay.
    mixed_q = torch.tensor(q_values, device="cuda", dtype=torch.float32)
    with torch.no_grad():
        m.atoms.p[:, 1].copy_(
            mixed_q[torch.arange(m.atom_count, device="cuda") % len(q_values)]
        )
    graph.replay()
    expected = forward_backward()
    for actual, want in zip(captured, expected, strict=True):
        torch.testing.assert_close(actual.float(), want.float(), atol=atol, rtol=rtol)


def test_public_fourier_sort_owners_parity(ieee_cuda):
    v2_fp32, _, _, _ = _v2_channel_fourier_exports()
    x = (
        torch.randn(1, 32, 16, 16, device="cuda", dtype=torch.float32)
        .contiguous(memory_format=torch.channels_last)
        .requires_grad_()
    )

    for base_plan, sorted_plan in (
        (
            CHANNEL_FOURIER,
            ExecutionPlan(
                CHANNEL_FOURIER.algorithm_id,
                CHANNEL_FOURIER.algorithm_revision,
                ChannelFourierRecipe(sort_owners=True),
            ),
        ),
        (
            v2_fp32,
            ExecutionPlan(
                v2_fp32.algorithm_id,
                v2_fp32.algorithm_revision,
                replace(v2_fp32.recipe, sort_owners=True),
            ),
        ),
    ):
        m = layer(k=3, ci=32, co=64, stride=1, selector=fixed_plan(base_plan)).cuda()
        initialize_rows(m)
        y_unsorted = m(x)
        dy = torch.randn_like(y_unsorted)
        g_unsorted = torch.autograd.grad(y_unsorted, (x, m.atoms.p), dy)

        m.selector = fixed_plan(sorted_plan)
        y_sorted = m(x)
        g_sorted = torch.autograd.grad(y_sorted, (x, m.atoms.p), dy)
        assert m._prepared_dispatch.decision.plan == sorted_plan

        for actual, want in zip(
            (y_sorted, *g_sorted), (y_unsorted, *g_unsorted), strict=True
        ):
            torch.testing.assert_close(actual, want, atol=1e-4, rtol=5e-4)
