"""Phase 3 Split-Fourier B300 SM103a, FP8/BF16, custom_op & compile optimization tests.

CPU tests validate metadata/import isolation, custom_op schemas & FakeTensor
meta kernels, PreparedSplitFourierLinear eager/invalidation contracts, and
CUDA source guards.

GPU tests (marked ``@pytest.mark.gpu``) validate FP64-oracle parity across
4B/8B/16K shapes, CUDA Graph capture + replay parity with cached roots/scales
and dual-stream overlap, and ``torch.compile(fullgraph=True)`` on ``CSTLinear``.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from torchcst import CSTLinear, FixedSelector, chart_presets, kernels
from torchcst._backends.catalog import REGISTRY
from torchcst._backends.cuda.algorithms.linear import split_fourier as sf
from torchcst._backends.torch.kernels.split_fourier import speed as sf_speed

_SF_DIR = Path(sf.__file__).resolve().parent

_GPU_SHAPES = (
    (3072, 3072),
    (8192, 3072),
    (12288, 4096),
    (4096, 12288),
    (16384, 4096),
    (16384, 16384),
)
_GPU_PLANS = (
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8,
    sf.SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8,
)
_TOLERANCES = {
    "fp32_exact": (1e-4, 2e-4),
    "tf32": (1e-3, 2e-3),
    "bf16": (6e-3, 1e-2),
    "fp8": (6e-2, 8e-2),
}


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().to(torch.float64)
    e = expected.detach().to(torch.float64)
    denom = float(torch.linalg.vector_norm(e).item())
    diff = float(torch.linalg.vector_norm(a - e).item())
    if denom == 0.0:
        return diff
    return diff / denom


def _fp64_factored_oracle(
    x: torch.Tensor, p: torch.Tensor, no: int, ni: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-efficient exact FP64 Split-Fourier oracle (O(A*(no+ni)), never materializes [no, ni])."""
    device = x.device
    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = p.detach().to(torch.float64).requires_grad_(True)

    amp = p64[:, 0]
    zo, theta_o, zi, theta_i = p64[:, 1], p64[:, 2], p64[:, 3], p64[:, 4]

    def _wave(z: torch.Tensor, theta: torch.Tensor, n: int) -> torch.Tensor:
        half = n // 2
        idx = torch.arange(n, device=device, dtype=torch.float64)
        k = torch.arange(half, device=device, dtype=torch.float64)
        freq = (2.0 * k + 1.0) * (math.pi / n)
        c = z / sf_speed(n)
        # phase[a, k] = freq[k] * c[a]
        phase = c[:, None] * freq[None, :]
        # band gain: cos(theta) +/- sin(theta)
        ct = torch.cos(theta)[:, None]
        st = torch.sin(theta)[:, None]
        g_lo = math.sqrt(2.0 / n) * (ct + st)
        g_hi = math.sqrt(2.0 / n) * (ct - st)
        gain = torch.where(k[None, :] < (n // 4), g_lo, g_hi)
        # Spatial half-bin basis: U[2k, j] = sqrt(2/n) cos(freq[k]*(j+0.5)),
        #                         U[2k+1, j] = sqrt(2/n) sin(freq[k]*(j+0.5))
        grid = (idx + 0.5)[None, :] * freq[:, None]  # [half, n]
        u_cos = math.sqrt(2.0 / n) * torch.cos(grid)
        u_sin = math.sqrt(2.0 / n) * torch.sin(grid)
        # F[a, j] = sum_k gain[a, k] * (cos(phase[a, k]) * u_cos[k, j] + sin(phase[a, k]) * u_sin[k, j])
        w_cos = gain * torch.cos(phase)  # [A, half]
        w_sin = gain * torch.sin(phase)  # [A, half]
        return w_cos @ u_cos + w_sin @ u_sin  # [A, n]

    f_in = _wave(zi, theta_i, ni)  # [A, ni]
    f_out = _wave(zo, theta_o, no)  # [A, no]
    h = (x64 @ f_in.t()) * amp[None, :]  # [B, A]
    y64 = h @ f_out  # [B, no]

    gen = torch.Generator(device=device)
    gen.manual_seed(4242 + no + ni)
    dy64 = torch.randn(y64.shape, generator=gen, device=device, dtype=torch.float64)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy64)
    return y64.detach(), dx64.detach(), dp64.detach(), dy64.detach()


# ---------------------------------------------------------------------------
# CPU Tests: Declaration Isolation, Custom Op Schema/FakeTensor, Prepared Path
# ---------------------------------------------------------------------------


def test_metadata_and_kernel_dev_isolation_no_custom_op_or_cuda_import():
    """Metadata-only imports must not load executor, prepared, cpp_extension, or custom_ops."""
    code = "\n".join(
        [
            "import sys, torch",
            "from torchcst._backends.catalog import get_registry",
            "from torchcst._backends.cuda.algorithms.linear.split_fourier import (",
            "    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,",
            "    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8,",
            "    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8,",
            "    split_fourier_cuda_selector,",
            ")",
            "reg = get_registry()",
            "for plan in (",
            "    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16,",
            "    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8,",
            "    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8,",
            "):",
            "    assert reg.loads_plan(reg.dumps_plan(plan)) == plan",
            "split_fourier_cuda_selector(precision='fp8', mode='nufft_weight_packed')",
            "assert 'triton' not in sys.modules",
            "assert 'torch.utils.cpp_extension' not in sys.modules",
            "assert 'torchcst._backends.cuda.algorithms.linear.split_fourier.executor' not in sys.modules",
            "assert 'torchcst._backends.cuda.algorithms.linear.split_fourier.prepared' not in sys.modules",
            "ns = getattr(torch.ops, 'torchcst', None)",
            "assert ns is None or not hasattr(ns, 'split_fourier_packed_fwd')",
        ]
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_arch_tag_sm103a_and_b300_cuda_source_guards():
    """Verify B300 SM103a arch-tag selection and key B300 CUDA optimizations are wired."""
    from torchcst._backends.cuda.algorithms.linear.split_fourier.executor import (
        _select_arch_tag,
    )

    assert _select_arch_tag((10, 3), (13, 0)) == "103a"
    assert _select_arch_tag((10, 3), (12, 9)) == "103a"
    assert _select_arch_tag((10, 3), (12, 8)) == "100a"
    assert _select_arch_tag((10, 0), (13, 0)) == "100a"
    assert _select_arch_tag((12, 0), (13, 0)) == "120a"

    mma_src = (_SF_DIR / "hopper_blackwell_mma.cuh").read_text(encoding="utf-8")
    assert "__CUDA_ARCH__ == 1030" in mma_src
    assert "__CUDA_ARCH_FEAT_SM103_ALL" in mma_src

    traits_src = (_SF_DIR / "arch_traits.cuh").read_text(encoding="utf-8")
    assert "64LL << 20" in traits_src
    assert "ensure_dynamic_smem_bitmask" in traits_src
    assert "current_max_optin_smem_bytes" in traits_src

    cols_src = (_SF_DIR / "weight_grid_columns.cuh").read_text(encoding="utf-8")
    assert "bytes <= 228 * 1024" in cols_src
    assert "launch_planes<6, 16, Adj, 8>" in cols_src
    assert "launch_planes<9, 16, Adj, 8>" in cols_src
    assert "launch_planes<18, 16, Adj, 4>" in cols_src
    assert "launch_planes<24, 16, Adj, 4>" in cols_src
    assert "PrunedRootsCache" in cols_src

    gather_src = (_SF_DIR / "weight_grid_gather.cuh").read_text(encoding="utf-8")
    assert "choose_bucket_bits" in gather_src
    assert "scan_blocks_local" in gather_src
    assert "scan_block_totals" in gather_src
    assert "add_block_offsets" in gather_src

    fp8_src = (_SF_DIR / "fp8_gemm.cuh").read_text(encoding="utf-8")
    assert "dual_quantize_and_transpose_fp8" in fp8_src
    assert "__byte_perm" in fp8_src
    assert "kRequestedAlgos = 8" in fp8_src
    assert "64ULL * 1024ULL * 1024ULL" in fp8_src
    assert "TlsFp8Cache" in fp8_src

    ext_src = (_SF_DIR / "split_fourier_ext.cu").read_text(encoding="utf-8")
    assert "use_full_dw_hat" in ext_src
    assert "512LL << 20" in ext_src
    assert "getStreamFromPool" in ext_src
    assert "record_stream" in ext_src


@pytest.mark.parametrize("prec_enum,w_dtype", [(0, torch.float32), (1, torch.float32), (2, torch.bfloat16), (3, torch.float8_e4m3fn)])
@pytest.mark.parametrize("retain_weight", [False, True])
@pytest.mark.parametrize("need_dx,need_dp", [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize("batch", [13, 32])
def test_custom_op_schema_and_fake_tensor_meta_kernels(
    prec_enum, w_dtype, retain_weight, need_dx, need_dp, batch
):
    """Validate torchcst::split_fourier_packed_{fwd,bwd} schemas and FakeTensor meta shapes."""
    import torchcst._backends.cuda.algorithms.linear.split_fourier.executor  # noqa: F401

    if not hasattr(torch.library, "custom_op"):
        pytest.skip("requires torch.library.custom_op")

    fwd_op = torch.ops.torchcst.split_fourier_packed_fwd
    bwd_op = torch.ops.torchcst.split_fourier_packed_bwd
    assert fwd_op is not None and bwd_op is not None

    no, ni, atoms = 1024, 512, 64
    x_dtype = torch.bfloat16 if prec_enum >= 2 else torch.float32
    is_fp8 = prec_enum == 3
    return_weight = retain_weight and need_dx

    with FakeTensorMode():
        fx = torch.empty((batch, ni), dtype=x_dtype)
        fp = torch.empty((atoms, 5), dtype=torch.float32)
        y, x_hat, w_hat, x_scale, w_scale = fwd_op(
            fx, fp, no, ni, prec_enum, retain_weight, need_dx, need_dp
        )

        assert y.shape == (batch, no) and y.dtype == x_dtype
        if need_dp:
            assert x_hat.shape == (batch, ni) and x_hat.dtype == w_dtype
            if is_fp8:
                b_pad = ((batch + 15) // 16) * 16
                assert x_hat.stride() == (1, b_pad)
                assert x_scale.shape == (1,) and x_scale.dtype == torch.float32
            else:
                assert x_scale.shape == (0,) and x_scale.dtype == torch.float32
        else:
            assert x_hat.shape == (0,) and x_hat.dtype == w_dtype
            assert x_scale.shape == (0,) and x_scale.dtype == torch.float32

        if return_weight:
            assert w_hat.shape == (no, ni) and w_hat.dtype == w_dtype
            expected_ws_shape = (1,) if is_fp8 else (0,)
            assert w_scale.shape == expected_ws_shape and w_scale.dtype == torch.float32
        else:
            assert w_hat.shape == (0,) and w_hat.dtype == w_dtype
            assert w_scale.shape == (0,) and w_scale.dtype == torch.float32

        dx, dp = bwd_op(
            y,
            fp,
            no,
            ni,
            prec_enum,
            x_hat,
            w_hat,
            need_dx,
            need_dp,
            x_scale,
            w_scale,
            is_fp8 and need_dp,
        )
        assert dx.shape == ((batch, ni) if need_dx else (0,)) and dx.dtype == x_dtype
        assert dp.shape == ((atoms, 5) if need_dp else (0,)) and dp.dtype == torch.float32


@pytest.mark.parametrize("precision,prec_enum", [("fp32_exact", 0), ("bf16", 2), ("fp8", 3)])
@pytest.mark.parametrize("retain_weight", [False, True])
def test_custom_op_autograd_and_compile_fullgraph_cpu_stub(
    monkeypatch, precision, prec_enum, retain_weight
):
    """Verify autograd + torch.compile(fullgraph=True) tracing of packed custom_op on CPU stub."""
    from torchcst._backends.cuda.algorithms.linear.split_fourier import executor as sf_exec

    if not hasattr(torch.library, "custom_op"):
        pytest.skip("requires torch.library.custom_op")

    torch._dynamo.reset()
    records: list[tuple[str, bool, bool]] = []

    class _StubExt:
        def _nufft_packed_fwd(
            self, x, p, no, ni, p_enum, ret_w, save_x_hat_t
        ):
            assert p_enum == prec_enum
            batch = x.shape[0]
            b_pad = ((batch + 15) // 16) * 16
            w_dtype = sf_exec._packed_weight_dtype(p_enum)
            records.append(("fwd", bool(ret_w), bool(save_x_hat_t)))
            # Simple linear dependence so autograd produces nonzero values
            y = (x[:, :1] * p[:1, :1].to(x.dtype)).expand(batch, no).clone()
            if p_enum == 3 and save_x_hat_t:
                x_hat = (
                    torch.zeros((ni, b_pad), dtype=w_dtype, device=x.device)
                    .narrow(1, 0, batch)
                    .t()
                )
            else:
                x_hat = torch.zeros((batch, ni), dtype=w_dtype, device=x.device)
            w_hat = (
                torch.zeros((no, ni), dtype=w_dtype, device=p.device)
                if ret_w
                else None
            )
            x_scale = torch.ones((1,), dtype=torch.float32, device=p.device) if p_enum == 3 else None
            w_scale = (
                torch.ones((1,), dtype=torch.float32, device=p.device)
                if (p_enum == 3 and ret_w)
                else None
            )
            return y, x_hat, w_hat, x_scale, w_scale

        def _nufft_packed_bwd(
            self,
            dy,
            p,
            no,
            ni,
            p_enum,
            x_hat,
            w_hat,
            compute_dx,
            x_scale,
            w_scale,
            x_hat_t,
        ):
            assert p_enum == prec_enum
            batch = dy.shape[0]
            b_pad = ((batch + 15) // 16) * 16
            if x_hat is not None:
                assert x_hat.shape == (batch, ni)
                if p_enum == 3:
                    assert x_hat_t is True
                    assert x_hat.stride() == (1, b_pad)
                    assert x_scale is not None and x_scale.shape == (1,)
            if w_hat is not None:
                assert compute_dx is True
                assert w_hat.shape == (no, ni)
            records.append(("bwd", bool(compute_dx), x_hat is not None))
            dx = torch.ones((batch, ni), dtype=dy.dtype, device=dy.device) if compute_dx else None
            dp = torch.ones_like(p) if x_hat is not None else None
            return dx, dp

    monkeypatch.setattr(sf_exec, "get_extension", lambda _dev=None: _StubExt())

    def run_layer(x_in: torch.Tensor, p_in: torch.Tensor) -> torch.Tensor:
        return sf_exec.execute_split_fourier_cuda(
            x=x_in,
            parameters=p_in,
            out_features=512,
            in_features=512,
            mode="nufft_weight_packed",
            precision=precision,
            retain_weight=retain_weight,
        )

    compiled = torch.compile(run_layer, fullgraph=True, backend="aot_eager")
    x_dtype = torch.bfloat16 if prec_enum >= 2 else torch.float32

    for req_x, req_p in ((True, True), (True, False), (False, True)):
        records.clear()
        x = torch.randn(10, 512, dtype=x_dtype, requires_grad=req_x)
        p = torch.randn(16, 5, dtype=torch.float32, requires_grad=req_p)
        y = compiled(x, p)
        assert y.shape == (10, 512) and y.dtype == x_dtype
        y.sum().backward()
        if req_x:
            assert x.grad is not None and x.grad.shape == x.shape and x.grad.dtype == x_dtype
        else:
            assert x.grad is None
        if req_p:
            assert p.grad is not None and p.grad.shape == p.shape and p.grad.dtype == torch.float32
        else:
            assert p.grad is None
        assert ("fwd", retain_weight and req_x, prec_enum == 3 and req_p) in records
        assert ("bwd", req_x, req_p) in records


def test_prepared_execution_program_eager_fast_path_and_invalidation():
    """Verify PreparedSplitFourierLinear bypasses Dispatcher on hits and falls back on changes."""
    from torchcst._backends.cuda.algorithms.linear.split_fourier.algorithm import (
        SplitFourierNufftAlgorithm,
        resolve_exact_mode,
    )
    from torchcst._backends.cuda.algorithms.linear.split_fourier.prepared import (
        PreparedSplitFourierLinear,
    )
    from torchcst._backends.cuda.algorithms.linear.split_fourier.recipe import (
        SplitFourierNufftRecipe,
    )
    from torchcst._backends.dispatch.runtime import Dispatcher
    from torchcst.operators.execution import LinearInputs

    selector = sf.split_fourier_cuda_selector(
        precision="bf16", mode="nufft_weight_packed", retain_weight=False
    )
    layer = CSTLinear(
        chart_presets.regular_grid(512),
        chart_presets.regular_grid(512),
        atoms=16,
        kernel=kernels.split_fourier(),
        selector=selector,
    )
    alg = SplitFourierNufftAlgorithm()
    recipe = SplitFourierNufftRecipe(
        mode="nufft_weight_packed", precision="bf16", retain_weight=False
    )
    state = layer.algorithm_state(alg, recipe=recipe)
    alg.prepare(state)
    disp = Dispatcher(selector=selector, registry=REGISTRY)
    cached_sentinel = object()
    layer.__dict__["_prepared_dispatch"] = cached_sentinel
    layer.__dict__["_prepared_dispatch_stats"] = {"hits": 0}
    layer.execution_declaration()
    kernel = layer._modules["kernel"]

    exec_calls: list[tuple[tuple[int, ...], str, str, bool]] = []

    def stub_exec(*, x, parameters, out_features, in_features, mode, precision, retain_weight):
        exec_calls.append((tuple(x.shape), mode, precision, retain_weight))
        return (x[:, :1] * parameters[:1, :1].to(x.dtype)).expand(x.shape[0], out_features).clone()

    program = PreparedSplitFourierLinear(
        binding=layer,
        dispatcher=disp,
        cached=cached_sentinel,
        state=state,
        algorithm=alg,
        recipe=recipe,
        binding_selector=selector,
        output_chart=layer._modules["output_chart"],
        input_chart=layer._modules["input_chart"],
        kernel=kernel,
        fixed_cache=kernel.__dict__.get("_fixed_signature_cache"),
        fixed_signature=layer.__dict__["_execution_declaration"][0],
        out_features=512,
        in_features=512,
        is_exact=False,
        execute_fn=stub_exec,
        resolve_exact_mode=resolve_exact_mode,
        linear_inputs_type=LinearInputs,
    )
    layer.__dict__["_execution_program"] = program

    # 2D and 3D BF16/FP32 inputs both hit the fast program cleanly
    x2d = torch.randn(8, 512, dtype=torch.bfloat16, requires_grad=True)
    y2d = layer(x2d)
    assert y2d.shape == (8, 512) and y2d.dtype == torch.bfloat16
    assert layer.__dict__["_prepared_dispatch_stats"]["hits"] == 1

    x3d = torch.randn(2, 6, 512, dtype=torch.float32, requires_grad=True)
    y3d = layer(x3d)
    assert y3d.shape == (2, 6, 512) and y3d.dtype == torch.float32
    assert layer.__dict__["_prepared_dispatch_stats"]["hits"] == 2
    assert exec_calls == [
        ((8, 512), "nufft_weight_packed", "bf16", False),
        ((12, 512), "nufft_weight_packed", "bf16", False),
    ]

    # Dispatcher.run path hits as well
    y_run = program.run(disp, layer, LinearInputs(x2d))
    assert y_run is not None and y_run.shape == (8, 512)
    assert layer.__dict__["_prepared_dispatch_stats"]["hits"] == 3

    # Invalidation: dtype mismatch, selector change, layout_version bump, deterministic mode
    assert program.forward(layer, torch.randn(4, 512, dtype=torch.float64)) is None
    assert program.run(disp, layer, LinearInputs(x2d), plan=sf.SPLIT_FOURIER_CUDA_AUTO_FP32) is None

    orig_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert program.forward(layer, x2d) is None
    finally:
        torch.use_deterministic_algorithms(orig_det)

    layer.selector = FixedSelector(sf.SPLIT_FOURIER_CUDA_AUTO_FP32, registry=REGISTRY)
    assert program.forward(layer, x2d) is None
    layer.selector = selector
    assert program.forward(layer, x2d) is not None


# ---------------------------------------------------------------------------
# GPU Tests: FP64 Oracle Parity, CUDA Graph Replay & torch.compile(fullgraph)
# ---------------------------------------------------------------------------


def _require_cuda(min_cap: tuple[int, int] = (8, 0), min_free_gb: float = 0.0) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < min_cap:
        pytest.skip(f"requires CUDA compute capability >= {min_cap}")
    if min_free_gb > 0.0:
        free_bytes, _total = torch.cuda.mem_get_info()
        if free_bytes < int(min_free_gb * (1024**3)):
            pytest.skip(
                f"requires >= {min_free_gb:.1f} GiB free CUDA VRAM "
                f"(available {free_bytes / (1024**3):.1f} GiB)"
            )


def _gpu_layer(plan, no: int, ni: int, atoms: int) -> CSTLinear:
    return CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        selector=FixedSelector(plan, registry=REGISTRY),
        dtype=torch.float32,
        device="cuda",
    )


@pytest.mark.gpu
@pytest.mark.parametrize("no,ni", _GPU_SHAPES, ids=[f"{no}x{ni}" for no, ni in _GPU_SHAPES])
@pytest.mark.parametrize(
    "plan",
    _GPU_PLANS,
    ids=[
        "packed_retain_bf16",
        "packed_bf16",
        "packed_retain_fp8",
        "packed_fp8",
    ],
)
def test_gpu_fp64_oracle_parity_b300_shapes(no: int, ni: int, plan):
    """Verify FP64-oracle parity for Y, dX, and all 5 dP columns on large B300 shapes."""
    is_fp8 = plan.recipe.precision == "fp8"
    min_cap = (8, 9) if is_fp8 else (8, 0)
    # 16384x16384 needs ~4 GiB free VRAM including grid/weight intermediates.
    min_gb = 6.0 if (no * ni >= 16384 * 16384) else 2.5
    _require_cuda(min_cap=min_cap, min_free_gb=min_gb)

    torch.manual_seed(1030 + no + ni)
    tol, grad_tol = _TOLERANCES[plan.recipe.precision]
    atoms = 16384 if (no == 16384 and ni == 16384) else 256
    batch = 32

    layer = _gpu_layer(plan, no, ni, atoms)
    p = layer.atoms.p
    with torch.no_grad():
        p[:, 1:].add_(0.25 * torch.randn_like(p[:, 1:]))
        p[0, 0] = 0.0
        p[1, 1], p[1, 3] = -1e5, 1e5
        p[2, 2], p[2, 4] = math.pi / 4.0, -math.pi / 4.0

    x = torch.randn(batch, ni, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y64, dx64, dp64, dy64 = _fp64_factored_oracle(x, p, no, ni)
    dy = dy64.to(torch.bfloat16)

    y = layer(x)
    assert y.shape == (batch, no) and y.dtype == torch.bfloat16
    assert _rel_l2(y, y64) <= tol

    y.backward(dy)
    assert x.grad is not None and x.grad.shape == x.shape and x.grad.dtype == torch.bfloat16
    assert _rel_l2(x.grad, dx64) <= tol
    assert p.grad is not None and p.grad.shape == p.shape and p.grad.dtype == torch.float32
    for j, col_name in enumerate(("amplitude", "z_out", "theta_out", "z_in", "theta_in")):
        err = _rel_l2(p.grad[:, j], dp64[:, j])
        assert err <= grad_tol, (col_name, err, grad_tol)
    assert torch.count_nonzero(p.grad[0, 1:]) == 0


@pytest.mark.gpu
@pytest.mark.parametrize("no,ni", [(1024, 1024), (4096, 1536), (12288, 4096)])
@pytest.mark.parametrize(
    "plan",
    _GPU_PLANS,
    ids=[
        "packed_retain_bf16",
        "packed_bf16",
        "packed_retain_fp8",
        "packed_fp8",
    ],
)
def test_gpu_cuda_graph_capture_and_replay_parity_cached_and_dual_stream(no: int, ni: int, plan):
    """Verify CUDA Graph capture & 4-step replay parity with cached roots/scales + dual-stream."""
    is_fp8 = plan.recipe.precision == "fp8"
    _require_cuda(min_cap=(8, 9) if is_fp8 else (8, 0), min_free_gb=3.0)

    tol, grad_tol = _TOLERANCES[plan.recipe.precision]
    batch = 32
    atoms = 192

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(10300 + no + ni)
        layer = _gpu_layer(plan, no, ni, atoms)
        p = layer.atoms.p
        x = torch.randn(batch, ni, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(batch, no, device="cuda", dtype=torch.bfloat16)

        # Warmup populates cached roots, hb_phases, scales, cuBLASLt plans, and execution program.
        for _ in range(3):
            y_w = layer(x)
            torch.autograd.grad(y_w, (x, p), dy)

        assert layer.__dict__.get("_execution_program") is not None

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = layer(x)
            dx, dp = torch.autograd.grad(y, (x, p), dy)

        for step, scale in enumerate((1.0, -0.5, 2.0, -1.25)):
            with torch.no_grad():
                x.normal_()
                p.add_(0.01 * (step + 1) * torch.randn_like(p))
            y64, dx64, dp64, dy64 = _fp64_factored_oracle(x, p, no, ni)
            dy.copy_((dy64 * scale).to(torch.bfloat16))
            graph.replay()

            assert y.dtype == torch.bfloat16 and dx.dtype == torch.bfloat16
            assert dp.shape == p.shape and dp.dtype == torch.float32
            assert _rel_l2(y, y64) <= tol
            assert _rel_l2(dx, dx64 * scale) <= tol
            for j, col_name in enumerate(("amplitude", "z_out", "theta_out", "z_in", "theta_in")):
                err = _rel_l2(dp[:, j], dp64[:, j] * scale)
                assert err <= grad_tol, (step, col_name, err, grad_tol)
    stream.synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "plan",
    _GPU_PLANS,
    ids=[
        "packed_retain_bf16",
        "packed_bf16",
        "packed_retain_fp8",
        "packed_fp8",
    ],
)
@pytest.mark.parametrize("shape", [(16, 1024), (2, 8, 1024)], ids=["2d", "3d"])
def test_gpu_torch_compile_fullgraph_cst_linear(plan, shape):
    """Verify torch.compile(fullgraph=True) on CSTLinear matches eager Y, dX, and dP."""
    is_fp8 = plan.recipe.precision == "fp8"
    _require_cuda(min_cap=(8, 9) if is_fp8 else (8, 0), min_free_gb=2.0)

    no, ni, atoms = 1024, 1024, 128
    torch.manual_seed(7777 + len(shape))
    layer_eager = _gpu_layer(plan, no, ni, atoms)
    layer_compiled = _gpu_layer(plan, no, ni, atoms)
    with torch.no_grad():
        layer_compiled.atoms.p.copy_(layer_eager.atoms.p)

    x_base = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(*shape[:-1], no, device="cuda", dtype=torch.bfloat16)

    # Eager reference (also warms up _execution_program)
    x_e = x_base.clone().requires_grad_(True)
    y_e = layer_eager(x_e)
    y_e.backward(dy)
    assert layer_eager.__dict__.get("_execution_program") is not None

    # Compiled fullgraph=True
    compiled_fn = torch.compile(layer_compiled, fullgraph=True)
    x_c = x_base.clone().requires_grad_(True)
    y_c = compiled_fn(x_c)
    y_c.backward(dy)

    assert y_c.shape == y_e.shape and y_c.dtype == y_e.dtype
    assert _rel_l2(y_c, y_e) <= 1e-3
    assert x_c.grad is not None and _rel_l2(x_c.grad, x_e.grad) <= 1e-3
    assert layer_compiled.atoms.p.grad is not None
    assert _rel_l2(layer_compiled.atoms.p.grad, layer_eager.atoms.p.grad) <= 1e-3
