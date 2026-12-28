"""GPU contract for retained compact-grid weights in spatial and packed bases."""

import math

import pytest
import torch

from benchmarks.cuda.linear import split_fourier_bench as bench
from torchcst import CSTLinear, FixedSelector, chart_presets, kernels
from torchcst._backends.catalog import REGISTRY
from torchcst._backends.cuda.algorithms.linear import split_fourier as sf

pytestmark = pytest.mark.gpu

COMPACT = (
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_FP32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_TF32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_BF16,
)
PACKED = (
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_TF32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16,
)
COMPACT_NO_RETAIN = (
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_FP32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_TF32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_BF16,
)
PACKED_NO_RETAIN = (
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_TF32,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,
)
# Match the original nufft_weight tolerances for Y/dX and each dP column.
TOLERANCES = {
    "fp32_exact": (1e-4, 2e-4),
    "tf32": (1e-3, 2e-3),
    "bf16": (6e-3, 1e-2),
}


@pytest.fixture(autouse=True)
def cuda_ampere():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires CUDA compute capability >= 8.0")
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        yield
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.set_float32_matmul_precision(previous)


def _layer(plan, no, ni, atoms):
    return CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        selector=FixedSelector(plan, registry=REGISTRY),
        dtype=torch.float32,
        device="cuda",
    )


def _check(actual, expected, tol):
    assert actual.shape == expected.shape
    assert actual.dtype == torch.float32
    assert bench._rel_l2(actual, expected) <= tol


def _check_dp(actual, expected, tol):
    for j, name in enumerate(("amplitude", "z_out", "theta_out", "z_in", "theta_in")):
        error = bench._rel_l2(actual[:, j], expected[:, j])
        assert error <= tol, (name, error, tol)


@pytest.mark.parametrize(
    "plan,req_x,req_p",
    [
        *(
            pytest.param(
                plan, True, True, id=f"{plan.recipe.mode}-{plan.recipe.precision}"
            )
            for plan in (*COMPACT, *PACKED)
        ),
        *(
            pytest.param(
                plan,
                True,
                True,
                id=f"{plan.recipe.mode}-noretain-{plan.recipe.precision}",
            )
            for plan in (*COMPACT_NO_RETAIN, *PACKED_NO_RETAIN)
        ),
        pytest.param(COMPACT[2], True, False, id="compact-dx"),
        pytest.param(PACKED[2], True, False, id="packed-dx"),
        pytest.param(COMPACT[2], False, True, id="compact-dp"),
        pytest.param(PACKED[2], False, True, id="packed-dp"),
        pytest.param(COMPACT_NO_RETAIN[2], True, False, id="compact-noretain-dx"),
        pytest.param(PACKED_NO_RETAIN[2], True, False, id="packed-noretain-dx"),
        pytest.param(COMPACT_NO_RETAIN[2], False, True, id="compact-noretain-dp"),
        pytest.param(PACKED_NO_RETAIN[2], False, True, id="packed-noretain-dp"),
    ],
)
def test_rectangular_projection_and_saved_basis(plan, req_x, req_p):
    torch.manual_seed(6449)
    packed = plan.recipe.mode == "nufft_weight_packed"
    retain = plan.recipe.retain_weight
    bf16 = plan.recipe.precision == "bf16"
    tol, grad_tol = TOLERANCES[plan.recipe.precision]
    no, ni = (512, 2048) if packed else (2048, 512)
    layer = _layer(plan, no, ni, 97 if req_p else 1)
    p = layer.atoms.p.requires_grad_(req_p)
    with torch.no_grad():
        if req_p:
            # Fractional positions, signed wraps, a zero amplitude and vanishing gains.
            p[:, 1:].add_(0.3 * torch.randn_like(p[:, 1:]))
            p[0, 0] = 0
            p[1, 1], p[1, 3] = -1e6, 1e6
            p[2, 2], p[2, 4] = math.pi / 4, -math.pi / 4
        else:
            p.zero_()
            p[0, 0] = 1

    x = torch.randn(8, 2, ni, device="cuda").transpose(0, 1).requires_grad_(req_x)
    y64, dx64, dp64, dy = bench._reference_linear_fp64(x.flatten(0, 1), p, no, ni)
    dy = dy.reshape(2, 8, no).transpose(0, 1).contiguous().transpose(0, 1)
    assert not x.is_contiguous() and not dy.is_contiguous()
    originals = [v.detach().clone() for v in (x, p, dy)]
    saved_weights = []
    saved_inputs = []

    def pack(tensor):
        if tensor.shape == (no, ni):
            saved_weights.append(tensor.detach())
        elif tensor.shape == (16, ni):
            saved_inputs.append(tensor.dtype)
        return tensor

    with (
        torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16),
    ):
        y = layer(x)
    _check(y, y64.reshape(2, 8, no), tol)
    operand_dtype = torch.bfloat16 if bf16 else torch.float32
    assert len(saved_weights) == int(req_x and retain)
    if req_x and retain:
        assert saved_weights[0].dtype == operand_dtype
    if packed:
        assert saved_inputs == ([operand_dtype] if req_p else [])
    if not req_p and retain:
        # An impulse at both origins must be one-hot in the spatial basis,
        # but occupies every cosine/cosine bin in the packed half-bin basis.
        expected = torch.zeros(no, ni, dtype=torch.float64, device="cuda")
        if packed:
            expected[::2, ::2] = 2 / math.sqrt(no * ni)
        else:
            expected[0, 0] = 1
        assert bench._rel_l2(saved_weights[0], expected) <= tol

    y.backward(dy)
    if req_x:
        _check(x.grad, dx64.reshape_as(x), tol)
    else:
        assert x.grad is None
    if req_p:
        assert p.grad.shape == p.shape and p.grad.dtype == torch.float32
        _check_dp(p.grad, dp64, grad_tol)
        assert torch.count_nonzero(p.grad[0, 1:]) == 0 and p.grad[0, 0] != 0
    else:
        assert p.grad is None
    for operand, original in zip((x, p, dy), originals, strict=True):
        assert operand.dtype == torch.float32 and torch.equal(operand, original)


@pytest.mark.parametrize(
    "plan,no,ni",
    [
        pytest.param(COMPACT[1], 576, 640, id="compact-tf32"),
        pytest.param(PACKED[2], 576, 640, id="packed-bf16"),
        pytest.param(PACKED_NO_RETAIN[2], 576, 640, id="packed-noretain-bf16"),
        # All five cropped-column factorizations on Ada. These exercise the
        # generic 2-D transform on other devices, against the same FP64 oracle.
        *(
            pytest.param(plan, no, ni, marks=pytest.mark.slow, id=f"{name}-{no}x{ni}")
            for name, plan in (
                ("compact-fp32", COMPACT[0]),
                ("packed-bf16", PACKED[2]),
                ("packed-noretain-fp32", PACKED_NO_RETAIN[0]),
                ("packed-noretain-bf16", PACKED_NO_RETAIN[2]),
            )
            for no, ni in (
                (2048, 512),
                (512, 2048),
                (4096, 1024),
                (1024, 4096),
                (6144, 1536),
                (1536, 6144),
                (8192, 2048),
                (2048, 8192),
                (512, 512),
                (1024, 1024),
                (1536, 1536),
                (2048, 2048),
            )
        ),
    ],
)
def test_graph_replay_updates_input_atoms_and_cotangent(plan, no, ni):
    # Move 80 atoms into a 64-slot tile. Keep independent sites too, so a
    # single nearly vanishing dot product cannot dominate a column's error.
    tol, grad_tol = TOLERANCES[plan.recipe.precision]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(7251)
        layer = _layer(plan, no, ni, 193)
        p = layer.atoms.p
        x = torch.randn(16, ni, device="cuda", requires_grad=True)
        dy = torch.zeros(16, no, device="cuda")
        for _ in range(3):
            torch.autograd.grad(layer(x), (x, p), dy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = layer(x)
            dx, dp = torch.autograd.grad(y, (x, p), dy)
        for scale in (1, -0.5):
            with torch.no_grad():
                x.normal_()
                if scale < 0:
                    p[:80, 0].uniform_(0.25, 1)
                    p[:80, 1:].normal_(std=0.08)
            y64, dx64, dp64, cotangent = bench._reference_linear_fp64(x, p, no, ni)
            dy.copy_(cotangent * scale)
            graph.replay()
            _check(y, y64, tol)
            _check(dx, dx64 * scale, tol)
            assert dp.shape == p.shape and dp.dtype == torch.float32
            _check_dp(dp, dp64 * scale, grad_tol)
    stream.synchronize()


@pytest.mark.slow
@pytest.mark.parametrize(
    "plan",
    [
        pytest.param(COMPACT[0], id="compact-fp32"),
        pytest.param(PACKED[2], id="packed-bf16"),
        pytest.param(PACKED_NO_RETAIN[0], id="packed-noretain-fp32"),
        pytest.param(PACKED_NO_RETAIN[2], id="packed-noretain-bf16"),
    ],
)
def test_streaming_hot_tile_and_ordered_gather(plan):
    # Exercise 2-plane streaming with >=1024 atoms clustered in one tile
    # (hot_map / add_spills_pair / finish_hot_pair) and >=16384 atoms on
    # a >=80 MiB grid (prepare_gather_order + Ordered=true stencil_bwd_pair).
    torch.manual_seed(8191)
    tol, grad_tol = TOLERANCES[plan.recipe.precision]
    no, ni, atoms = 6144, 1536, 16384
    layer = _layer(plan, no, ni, atoms)
    p = layer.atoms.p
    with torch.no_grad():
        p[:1152, 0].uniform_(0.1, 0.3)
        p[:1152, 1].normal_(std=0.02)
        p[:1152, 3].normal_(std=0.02)
    x = torch.randn(4, ni, device="cuda", requires_grad=True)
    y64, dx64, dp64, dy = bench._reference_linear_fp64(x, p, no, ni)
    saved_weights = []

    def pack(tensor):
        if tensor.shape == (no, ni):
            saved_weights.append(tensor.detach())
        return tensor

    with (
        torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=plan.recipe.precision == "bf16"),
    ):
        y = layer(x)
    assert len(saved_weights) == int(plan.recipe.retain_weight)
    y.backward(dy)
    _check(y, y64, tol)
    _check(x.grad, dx64, tol)
    assert p.grad.shape == p.shape and p.grad.dtype == torch.float32
    _check_dp(p.grad, dp64, grad_tol)


@pytest.mark.parametrize(
    "plan,no,ni,req_x,req_p",
    [
        pytest.param(COMPACT[2], 512, 2048, True, True, id="compact-retain-bf16io"),
        pytest.param(COMPACT_NO_RETAIN[2], 2048, 512, True, True, id="compact-noretain-bf16io"),
        pytest.param(PACKED[2], 512, 2048, True, True, id="packed-retain-bf16io"),
        pytest.param(PACKED_NO_RETAIN[2], 2048, 512, True, True, id="packed-noretain-bf16io"),
        pytest.param(PACKED[2], 2048, 8192, True, True, marks=pytest.mark.slow, id="packed-retain-2048x8192-bf16io"),
        pytest.param(PACKED_NO_RETAIN[2], 8192, 2048, True, True, marks=pytest.mark.slow, id="packed-noretain-8192x2048-bf16io"),
        pytest.param(PACKED_NO_RETAIN[2], 2048, 2048, True, True, marks=pytest.mark.slow, id="packed-noretain-2048x2048-bf16io"),
        pytest.param(PACKED_NO_RETAIN[2], 512, 2048, True, False, id="packed-noretain-dx-bf16io"),
        pytest.param(PACKED_NO_RETAIN[2], 512, 2048, False, True, id="packed-noretain-dp-bf16io"),
    ],
)
def test_native_bf16_activation_io_oracle_and_saved_state(plan, no, ni, req_x, req_p):
    """Native BF16 x -> BF16 y and BF16 dy -> BF16 dx with FP32 atoms and dP."""
    torch.manual_seed(9109)
    tol, grad_tol = TOLERANCES["bf16"]
    retain = plan.recipe.retain_weight
    packed = plan.recipe.mode == "nufft_weight_packed"
    layer = _layer(plan, no, ni, 129)
    p = layer.atoms.p.requires_grad_(req_p)
    with torch.no_grad():
        p[:, 1:].add_(0.3 * torch.randn_like(p[:, 1:]))
        p[0, 0] = 0
        p[1, 1], p[1, 3] = -1e6, 1e6
        p[2, 2], p[2, 4] = math.pi / 4, -math.pi / 4

    x = (
        torch.randn(8, 2, ni, device="cuda", dtype=torch.bfloat16)
        .transpose(0, 1)
        .requires_grad_(req_x)
    )
    y64, dx64, dp64, dy64 = bench._reference_linear_fp64(x.flatten(0, 1), p, no, ni)
    dy = (
        dy64.to(torch.bfloat16)
        .reshape(2, 8, no)
        .transpose(0, 1)
        .contiguous()
        .transpose(0, 1)
    )
    assert not x.is_contiguous() and not dy.is_contiguous()
    saved_weights = []
    saved_inputs = []

    def pack(tensor):
        if tensor.shape == (no, ni):
            saved_weights.append(tensor.detach())
        elif tensor.shape == (16, ni):
            saved_inputs.append(tensor.dtype)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        y = layer(x)

    assert y.shape == (2, 8, no) and y.dtype == torch.bfloat16
    assert bench._rel_l2(y, y64.reshape(2, 8, no)) <= tol
    assert len(saved_weights) == int(req_x and retain)
    if req_x and retain:
        assert saved_weights[0].dtype == torch.bfloat16
    if packed:
        assert saved_inputs == ([torch.bfloat16] if req_p else [])

    y.backward(dy)
    if req_x:
        assert x.grad is not None and x.grad.shape == x.shape
        assert x.grad.dtype == torch.bfloat16
        assert bench._rel_l2(x.grad, dx64.reshape_as(x)) <= tol
    else:
        assert x.grad is None
    if req_p:
        assert p.grad is not None and p.grad.shape == p.shape
        assert p.grad.dtype == torch.float32
        _check_dp(p.grad, dp64, grad_tol)
        assert torch.count_nonzero(p.grad[0, 1:]) == 0 and p.grad[0, 0] != 0
    else:
        assert p.grad is None


@pytest.mark.parametrize(
    "plan,no,ni",
    [
        pytest.param(PACKED[2], 576, 640, id="packed-bf16io-graph"),
        pytest.param(PACKED_NO_RETAIN[2], 576, 640, id="packed-noretain-bf16io-graph"),
        pytest.param(
            PACKED_NO_RETAIN[2],
            2048,
            8192,
            marks=pytest.mark.slow,
            id="packed-noretain-2048x8192-bf16io-graph",
        ),
    ],
)
def test_native_bf16_activation_io_graph_replay(plan, no, ni):
    tol, grad_tol = TOLERANCES["bf16"]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(7727)
        layer = _layer(plan, no, ni, 193)
        p = layer.atoms.p
        x = torch.randn(16, ni, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.zeros(16, no, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            torch.autograd.grad(layer(x), (x, p), dy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = layer(x)
            dx, dp = torch.autograd.grad(y, (x, p), dy)
        for scale in (1.0, -0.5):
            with torch.no_grad():
                x.normal_()
                if scale < 0:
                    p[:80, 0].uniform_(0.25, 1)
                    p[:80, 1:].normal_(std=0.08)
            y64, dx64, dp64, cotangent = bench._reference_linear_fp64(x, p, no, ni)
            dy.copy_((cotangent * scale).to(torch.bfloat16))
            graph.replay()
            assert y.dtype == torch.bfloat16 and dx.dtype == torch.bfloat16
            assert dp.shape == p.shape and dp.dtype == torch.float32
            assert bench._rel_l2(y, y64) <= tol
            assert bench._rel_l2(dx, dx64 * scale) <= tol
            _check_dp(dp, dp64 * scale, grad_tol)
    stream.synchronize()
