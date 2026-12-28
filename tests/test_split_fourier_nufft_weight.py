"""Independent Split Fourier FFN oracle, benchmark routing and CUDA coverage."""

import math

import pytest
import torch

from benchmarks.cuda.linear import split_fourier_bench as bench
from torchcst import CSTLinear, FixedSelector, chart_presets, kernels
from torchcst._backends.catalog import REGISTRY
from torchcst._backends.cuda.algorithms.linear.split_fourier import (
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_TF32,
)

PLANS = (
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32,
)
TF32_PLANS = (
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_TF32,
)
BF16_PLANS = (
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16,
)


def test_compact_window_reproduces_cuda_table_and_endpoint_response():
    from benchmarks.cuda.linear.fit_split_fourier_window import check

    value, derivative = check()
    assert value < 1e-5 and derivative < 2e-5


def _speed(n):
    return math.pi * math.sqrt((1 - n**-2) / 3)


def test_chunked_oracle_matches_direct_cosine_sum_and_all_gradients():
    g = torch.Generator().manual_seed(7289)
    no, ni = 24, 40
    p = torch.randn(17, 5, generator=g, dtype=torch.float64)
    p[0].zero_()
    p[1, 1] = (no + 4) * _speed(no)
    p[2, 3] = (1 - ni) * _speed(ni)
    p[3, 1] = 1000.5 * _speed(no)
    x = torch.randn(9, ni, generator=g)
    direct = bench._reference_linear_fp64(x, p, no, ni)
    tiled = bench._reference_linear_fp64(x, p, no, ni, chunk=3)
    for actual, expected in zip(tiled, direct, strict=True):
        assert not actual.requires_grad
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


def test_ffn_reference_reuses_only_identical_inputs_and_keeps_no_device_buffers():
    gen = torch.Generator().manual_seed(205)
    x = torch.randn(3, 16, generator=gen, requires_grad=True)
    p = torch.randn(13, 5, generator=gen)
    p[0, 0] = 0.0
    ref = bench._FFNReference()
    initial = ref.get(x, p, 32, 16)
    expected = [t.clone() for t in initial]
    initial[0].zero_()
    repeated = ref.get(x.clone(), p.clone(), 32, 16)
    for a, b in zip(repeated, expected, strict=True):
        assert torch.equal(a, b)
    assert (ref.builds, ref.hits) == (1, 1)
    assert all(t.device.type == "cpu" and not t.requires_grad for t in ref.outputs)
    p[0, 0] = -0.0
    ref.get(x, p, 32, 16)
    p[0, 2] += 1
    ref.get(x, p, 32, 16)
    changed = ref.get(x + 1, p, 32, 16)
    assert not torch.equal(changed[0], expected[0])
    ref.get(x + 1, p, 24, 16)
    assert (ref.builds, ref.hits) == (5, 1)


def test_ffn_oracle_does_not_mask_a_bad_coordinate():
    dp = torch.ones(32, 5)
    dp[:, 0] *= 1e6
    broken = dp.clone()
    broken[:, 4] *= -1
    errors = (0, 0, bench._rel_l2(broken, dp))
    assert errors[-1] < 1e-4
    with pytest.raises(ValueError, match="columns"):
        bench._check_ffn_errors(errors, broken, dp)


@pytest.mark.parametrize(
    "precision,tol,grad_tol",
    [("fp32_exact", 1e-4, 2e-4), ("tf32", 1e-3, 2e-3), ("bf16", 6e-3, 1e-2)],
)
def test_ffn_oracle_enforces_precision_limits_per_output_and_coordinate(
    precision, tol, grad_tol
):
    dp = torch.ones(4, 5, dtype=torch.float64)
    bench._check_ffn_errors(
        (tol, tol, 0), dp * (1 + 0.99 * grad_tol), dp, precision=precision
    )
    for errors in ((1.01 * tol, 0, 0), (0, 1.01 * tol, 0)):
        with pytest.raises(ValueError, match="FFN oracle failed"):
            bench._check_ffn_errors(errors, dp, dp, precision=precision)
    for j in range(5):
        bad = dp.clone()
        bad[:, j] += 1.01 * grad_tol
        errors = (0, 0, bench._rel_l2(bad, dp))
        assert errors[-1] < grad_tol
        with pytest.raises(ValueError, match="columns"):
            bench._check_ffn_errors(errors, bad, dp, precision=precision)


def test_full_token_ffns_are_opt_in_and_use_no_decay_arm_pairs():
    default = list(bench._moment_cases(set(), set()))
    assert len(default) == 61 and not any(ffn for ffn, _, _ in default)
    labels = {"ffn_2048x512_112d", "ffn_1024x4096_112d"}
    cases = list(bench._moment_cases(labels, set()))
    assert len(cases) == 20
    assert {shape for _, shape, _ in cases} == {
        (2048, 512, 57344, 1536),
        (1024, 4096, 114688, 1536),
    }
    for ffn, _, (name, backend, opt, graph) in cases:
        assert ffn
        assert name.endswith("_graph" if graph else "_eager")
        assert opt == ("adam" if backend == "dense" else "cst_adam")
        plan = bench._select_moment_linear_plan(backend)
        if "nufft_weight" in backend:
            assert plan == PLANS[int("_retain" in backend)]
    small = list(bench._moment_cases({"ffn_512x2048_4096"}, {"dense_adam_eager"}))
    assert len(small) == 1 and small[0][1] == (512, 2048, 4096, 1536)
    with pytest.raises(ValueError, match="unknown"):
        bench._select_moment_linear_plan("typo")
    with pytest.raises(ValueError, match="unknown"):
        list(bench._moment_cases({"ffn_2048x512_typo"}, set()))
    with pytest.raises(ValueError, match="no selected arms"):
        list(bench._moment_cases(labels, {"typo"}))
    with pytest.raises(ValueError, match="unknown"):
        list(bench._moment_cases(labels, {"dense_adam_eager", "typo"}))


def test_reduced_grid_ffns_require_explicit_eligible_shapes_and_arms():
    labels = {"ffn_2048x512_112d", "ffn_768x3072_56d"}
    arms = {
        f"cuda_nufft_weight_{kind}_retain_{precision}_cst_adam_{mode}"
        for kind in ("compact", "packed")
        for precision in ("fp32", "tf32", "bf16")
        for mode in ("eager", "graph")
    }
    cases = list(bench._moment_cases(labels, arms))
    assert len(cases) == 2 * len(arms)
    assert {shape for _, shape, _ in cases} == {
        (2048, 512, 57344, 1536),
        (768, 3072, 43008, 1536),
    }
    assert {arm[0] for _, _, arm in cases} == arms
    for ffn, _, (name, backend, opt, graph) in cases:
        assert ffn and opt == "cst_adam"
        mode = "graph" if graph else "eager"
        assert name == f"{backend}_cst_adam_{mode}"
        plan = bench._select_moment_linear_plan(backend)
        REGISTRY.validate_plan(plan)
        assert plan.recipe.retain_weight
        precision = plan.recipe.precision.removesuffix("_exact")
        assert backend == f"cuda_{plan.recipe.mode}_retain_{precision}"
    for unsupported in (set(), {"ffn_1024x256_112d"}, labels | {"ffn_128x512_56d"}):
        with pytest.raises(ValueError, match="D >= 512"):
            list(bench._moment_cases(unsupported, arms))


@pytest.mark.parametrize("precision", ("tf32", "bf16"))
@pytest.mark.parametrize("mode", ("eager", "graph"))
def test_explicit_full_grid_mixed_ffn_controls(precision, mode):
    backend = f"cuda_nufft_weight_retain_{precision}"
    arm = f"{backend}_cst_adam_{mode}"
    dense = f"dense_{precision}_adam_{mode}"
    labels = {"ffn_1024x256_160d", "ffn_8192x2048_160d"}
    cases = list(bench._moment_cases(labels, {arm, dense}))
    assert len(cases) == 4
    for ffn, (no, ni, count, tokens), (name, kind, opt, graph) in cases:
        assert ffn and graph == (mode == "graph")
        assert count == 160 * min(no, ni) and tokens == 1536
        assert name in {arm, dense}
        if name == arm:
            assert opt == "cst_adam" and kind == backend
            plan = bench._select_moment_linear_plan(kind)
            REGISTRY.validate_plan(plan)
            assert plan.recipe.mode == "nufft_weight" and plan.recipe.retain_weight
            assert plan.recipe.precision == precision
        else:
            assert opt == "adam" and kind == f"dense_{precision}"
    with pytest.raises(ValueError, match="full-token FFN"):
        list(bench._moment_cases(set(), {arm}))
    assert arm not in {item[0] for _, _, item in bench._moment_cases(labels, set())}

    def row(label, ms):
        return bench.BenchRow(
            "moment_opt", 256, 1536, 40960, label, in_width=1024, ms=ms
        )

    result = row(arm, 4)
    bench._attach_speedups([result, row(f"dense_adam_{mode}", 1)])
    assert result.speedup_vs_dense is None
    bench._attach_speedups([result, row(dense, 2)])
    assert result.speedup_vs_dense == 0.5


def test_ffn_uses_mode_matched_dense_reference_only():
    def row(name, ms):
        return bench.BenchRow(
            "moment_opt", 512, 1536, 57344, name, in_width=2048, ms=ms
        )

    graph = row("cuda_nufft_weight_fp32_cst_adam_graph", 4)
    eager = row("cuda_nufft_weight_fp32_cst_adam_eager", 10)
    compact = row("cuda_nufft_weight_compact_retain_fp32_cst_adam_graph", 5)
    tf32 = row("cuda_nufft_weight_compact_retain_tf32_cst_adam_graph", 1)
    bf16 = row("cuda_nufft_weight_packed_retain_bf16_cst_adam_eager", 1)
    rows = [row("dense_adam_graph", 2), graph, eager, compact, tf32, bf16]
    bench._attach_speedups(rows)
    assert graph.speedup_vs_dense == 0.5
    assert eager.speedup_vs_dense is None
    bench._attach_speedups([*rows, row("dense_adam_eager", 3)])
    assert eager.speedup_vs_dense == 0.3
    assert compact.speedup_vs_dense == 0.4
    assert tf32.speedup_vs_dense is bf16.speedup_vs_dense is None
    mixed = [row("dense_tf32_adam_eager", 3), row("dense_bf16_adam_graph", 4)]
    bench._attach_speedups(rows + mixed)
    assert tf32.speedup_vs_dense is bf16.speedup_vs_dense is None
    mixed.extend((row("dense_tf32_adam_graph", 5), row("dense_bf16_adam_eager", 6)))
    bench._attach_speedups(rows + mixed)
    assert (tf32.speedup_vs_dense, bf16.speedup_vs_dense) == (5, 6)
    mixed[-1].status = "error"
    bench._attach_speedups(rows + mixed)
    assert bf16.speedup_vs_dense is None
    names = {r.arm for r in mixed}
    cases = list(bench._moment_cases({"ffn_512x2048_112d"}, names))
    assert {arm[0] for _, _, arm in cases} == names
    for _, _, (name, backend, opt, graph) in cases:
        assert name == f"{backend}_adam_{'graph' if graph else 'eager'}"
        assert opt == "adam" and bench._select_moment_linear_plan(backend) is None


def test_cli_rejects_nonsensical_timing_lengths_before_loading_cuda(capsys):
    for args in (["--steps", "0"], ["--steps", "-2"], ["--warmup", "-1"]):
        with pytest.raises(SystemExit) as e:
            bench.main(args)
        assert e.value.code == 2
        assert "--steps must be positive" in capsys.readouterr().err


def test_ffn_mixed_matmul_policy_restores_flags(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    old = bench._matmul_flags()
    with pytest.raises(InterruptedError), bench._matmul_policy("dense_tf32"):
        assert bench._matmul_flags()[1] is True
        with bench._matmul_policy("cuda_nufft_weight_packed_retain_tf32"):
            assert bench._matmul_flags()[1] is False
        assert bench._matmul_flags()[1] is True
        if old[2] is not None:
            with bench._matmul_policy("dense_bf16"):
                assert bench._matmul_flags()[1:] == (False, False, old[3])
        raise InterruptedError
    assert bench._matmul_flags() == old
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    with (
        pytest.raises(RuntimeError, match="NVIDIA_TF32_OVERRIDE"),
        bench._matmul_policy("dense_tf32"),
    ):
        pytest.fail("TF32 was disabled")
    monkeypatch.setattr(bench, "_matmul_flags", lambda: (*old[:2], None, None))
    with (
        pytest.raises(RuntimeError, match="BF16 reduction"),
        bench._matmul_policy("dense_bf16"),
    ):
        pytest.fail("BF16 reduction precision was unavailable")


def test_ffn_bf16_dense_uses_three_fp32_output_products(monkeypatch):
    mm = torch.mm
    calls = []

    def emulate(a, b, *, out_dtype):
        assert a.dtype == b.dtype == torch.bfloat16 and out_dtype == torch.float32
        calls.append(a.shape)
        return mm(a.float(), b.float())

    monkeypatch.setattr(torch, "mm", emulate)
    layer = bench._BF16Dense(16, 32, bias=False)
    x = torch.randn(8, 16, requires_grad=True)
    dy = torch.randn(8, 32)
    y = layer(x)
    dx, dw = torch.autograd.grad(y, (x, layer.weight), dy)
    assert len(calls) == 3
    xb, wb, gb = (v.bfloat16().float() for v in (x, layer.weight, dy))
    torch.testing.assert_close(y, xb @ wb.T)
    torch.testing.assert_close(dx, gb @ wb)
    torch.testing.assert_close(dw, gb.T @ xb)


@pytest.fixture
def cuda_ampere():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("requires CUDA compute capability >= 8.0")
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@pytest.mark.gpu
def test_dense_probe_detects_disabled_tf32_and_rounded_bf16(cuda_ampere):
    import os

    with bench._matmul_policy(), pytest.raises(ValueError, match="deviation from FP32"):
        bench._check_mixed_dense(512, 2048, 256, "dense_tf32")
    if os.getenv("NVIDIA_TF32_OVERRIDE") == "0":
        pytest.skip("TF32 disabled by the environment")
    with bench._matmul_policy("dense_tf32"):
        tf = bench._check_mixed_dense(512, 2048, 256, "dense_tf32")
        assert torch.backends.cuda.matmul.allow_tf32
    probe = torch.ones(16, 16, device="cuda", dtype=torch.bfloat16)
    try:
        torch.mm(probe, probe, out_dtype=torch.float32)
    except TypeError as exc:
        if "out_dtype" not in str(exc):
            raise
        pytest.skip("mixed Dense control requires torch.mm with out_dtype")
    with bench._matmul_policy("dense_bf16"):
        bf = bench._check_mixed_dense(2048, 512, 256, "dense_bf16")
    for key in ("y", "dx", "dw"):
        assert 1e-6 < tf[key] <= 1e-3
        assert 1e-6 < bf[key] <= 6e-3
        assert bf[key + "_rounded"] <= 2e-4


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


@pytest.mark.gpu
@pytest.mark.parametrize("retain", (False, True), ids=("reconstruct", "retain"))
class TestNufftWeight:
    def test_integer_one_hot(self, cuda_ampere, retain):
        no, ni = 16, 64
        layer = _layer(PLANS[retain], no, ni, 1)
        with torch.no_grad():
            layer.atoms.p.copy_(
                torch.tensor(
                    [[1.25, 3 * _speed(no), 0, 9 * _speed(ni), 0]], device="cuda"
                )
            )
            w = layer(torch.eye(ni, device="cuda")).T
        expected = torch.zeros_like(w)
        expected[3, 9] = 1.25
        torch.testing.assert_close(w, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize(
        "plans,no,ni,req_x,req_p",
        [
            (PLANS, 24, 40, True, True),
            (PLANS, 256, 1024, True, True),
            (PLANS, 2048, 256, True, True),
            (PLANS, 512, 4096, True, True),
            (PLANS, 4096, 1024, True, True),
            (PLANS, 64, 16, True, False),
            (PLANS, 16, 64, False, True),
            (PLANS, 16, 16, False, False),
            pytest.param(TF32_PLANS, 32, 128, True, True, id="tf32"),
            pytest.param(TF32_PLANS, 64, 16, True, False, id="tf32-dx"),
            pytest.param(BF16_PLANS, 128, 32, True, True, id="bf16"),
            pytest.param(BF16_PLANS, 64, 16, True, False, id="bf16-dx"),
            pytest.param(BF16_PLANS, 16, 64, False, True, id="bf16-dp"),
        ],
    )
    def test_projection_and_optional_gradients(
        self, cuda_ampere, retain, plans, no, ni, req_x, req_p
    ):
        torch.manual_seed(852)
        atoms = 37
        plan = plans[retain]
        # Both low-precision operands can round. Check every coordinate separately
        # since a large amplitude gradient can hide a bad center or angle gradient.
        tol, grad_tol = {
            "fp32_exact": (1e-4, 2e-4),
            "tf32": (1e-3, 2e-3),
            "bf16": (6e-3, 1e-2),
        }[plan.recipe.precision]
        bf16 = plan.recipe.precision == "bf16"
        layer = _layer(plan, no, ni, atoms)
        p = layer.atoms.p.requires_grad_(req_p)
        with torch.no_grad():
            p.normal_()
            p[:, 1].mul_(no * _speed(no))
            p[:, 3].mul_(ni * _speed(ni))
            p[0, 0] = 0
            p[1, 1] = (no + 3) * _speed(no)
            p[1, 3] = -ni * _speed(ni)
            p[2, 1] = -5000
            p[2, 3] = 5000
            p[3, 2] = math.pi / 4
            p[3, 4] = -math.pi / 4
        x = torch.randn(11, ni, device="cuda", requires_grad=req_x)
        y64, dx64, dp64, dy = bench._reference_linear_fp64(x, p, no, ni)
        saved = []

        def pack(tensor):
            if tensor.shape == (no, ni):
                saved.append(tensor.dtype)
            return tensor

        with (
            torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and retain),
        ):
            y = layer(x)
        assert y.dtype == torch.float32
        assert bench._rel_l2(y, y64) <= tol
        assert y.requires_grad == (req_x or req_p)
        weight_dtype = torch.bfloat16 if bf16 else torch.float32
        assert saved == ([weight_dtype] if req_x and retain else [])
        if req_x or req_p:
            y.backward(dy)
        if req_x:
            assert x.grad.dtype == torch.float32
            assert bench._rel_l2(x.grad, dx64) <= tol
        else:
            assert x.grad is None
        if req_p:
            assert p.grad.dtype == torch.float32
            for k in range(5):
                assert bench._rel_l2(p.grad[:, k], dp64[:, k]) <= grad_tol
            assert torch.count_nonzero(p.grad[0, 1:]) == 0
            assert p.grad[0, 0].abs() > 0
        else:
            assert p.grad is None

    @pytest.mark.parametrize("no,ni", [(16, 16), (16, 24), (256, 1024)])
    def test_concentrated_atoms_and_grid_wrap(self, cuda_ampere, retain, no, ni):
        # More than 64 atoms cross the same tile. The fallback must include
        # every overflowing contribution, even on the smallest periodic grid.
        torch.manual_seed(7823)
        layer = _layer(PLANS[retain], no, ni, min(513, no * ni))
        p = layer.atoms.p
        with torch.no_grad():
            p.normal_()
            p[:, 1].mul_(0.1).add_(_speed(no) * no)
            p[:, 3].mul_(0.1)
            p[::9, 0] = 0
            p[::11, 2] = math.pi / 4
        x = torch.randn(7, ni, device="cuda", requires_grad=True)
        y64, dx64, dp64, dy = bench._reference_linear_fp64(x, p, no, ni)
        y = layer(x)
        dx, dp = torch.autograd.grad(y, (x, p), dy)
        assert bench._rel_l2(y, y64) <= 1e-4
        assert bench._rel_l2(dx, dx64) <= 1e-4
        for k in range(5):
            assert bench._rel_l2(dp[:, k], dp64[:, k]) <= 2e-4

    @torch.no_grad()
    @pytest.mark.parametrize("ni", [128, 120])
    def test_graph_replay_changes_tile_occupancy(self, cuda_ampere, retain, ni):
        # A single graph must handle empty tiles and more spills than the
        # number of warps draining the queue, with no stale entries.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.manual_seed(484)
            layer = _layer(PLANS[retain], 128, ni, 1537)
            p = layer.atoms.p
            scattered = p.clone()
            clustered = scattered.clone()
            clustered[:, 0].fill_(1.0 / len(p))
            clustered[:, 1:].zero_()
            x = torch.randn(9, ni, device="cuda")
            layer(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = layer(x)
            for q in (scattered, clustered, scattered):
                p.copy_(q)
                graph.replay()
                with torch.enable_grad():
                    ref, *_ = bench._reference_linear_fp64(x, p, 128, ni, chunk=256)
                assert bench._rel_l2(y, ref) <= 1e-4
        stream.synchronize()

    @pytest.mark.parametrize(
        "no,ni,groups,repeats",
        [
            (4096, 1024, 1, 112 * 1024),
            (2048, 72, 1, 112 * 1024),
            (256, 128, 4, 3013),
        ],
    )
    def test_repeated_windows_in_long_spill_queues(
        self, cuda_ampere, retain, no, ni, groups, repeats
    ):
        # Same center with different angles can share a window. Different
        # subpixel centers may share a stencil but must retain separate taps.
        torch.manual_seed(215)
        layer = _layer(PLANS[retain], no, ni, groups * repeats)
        p = layer.atoms.p
        with torch.no_grad():
            atoms = p.new_tensor(
                [
                    [1.0, 0, 0, 0, 0],
                    [0.7, 0, 0.3, 0, 0.4],
                    [0.2, 0.4, -0.8, 0.1, 0.9],
                    [-0.2, 0.1, 0.2, 0.3, 0.1],
                ]
            )[:groups]
            atoms[:, 0].div_(repeats)
            p.copy_(atoms.repeat(repeats, 1))
        x = torch.randn(11, ni, device="cuda", requires_grad=True)
        y0, dx0, dp0, dy = bench._reference_linear_fp64(x, atoms, no, ni)
        y = layer(x)
        dx, dp = torch.autograd.grad(y, (x, p), dy)
        assert bench._rel_l2(y, repeats * y0) <= 1e-4
        assert bench._rel_l2(dx, repeats * dx0) <= 1e-4
        reference = dp0.repeat(repeats, 1)
        for k in range(5):
            assert bench._rel_l2(dp[:, k], reference[:, k]) <= 2e-4

    @pytest.mark.parametrize("ni", [128, 120])
    def test_distinct_centers_in_high_occupancy_tiles(self, cuda_ampere, retain, ni):
        # Nearly coincident centers have different interpolation weights.
        # A second cluster crosses both seams, including the ninth tile
        # when the last four columns are partial. Mix in ordinary tiles.
        no, n = 1024, 112 * 1024
        torch.manual_seed(1032)
        layer = _layer(PLANS[retain], no, ni, n)
        p = layer.atoms.p
        with torch.no_grad():
            i = torch.arange(n, device="cuda", dtype=p.dtype)
            p.zero_()
            p[:, 0] = 1 / n
            p[:, 1] = i.remainder(340) * 1e-6
            p[:, 3] = i.div(340, rounding_mode="floor") * 1e-6
            p[::5, 1] -= 2.2 * _speed(no)
            p[::5, 3] -= 2.2 * _speed(ni)
            p[::257, 1] += 50 * _speed(no)
            p[::257, 3] += 36 * _speed(ni)
        x = torch.randn(7, ni, device="cuda", requires_grad=True)
        y0, dx0, dp0, dy = bench._reference_linear_fp64(x, p, no, ni)
        y = layer(x)
        dx, dp = torch.autograd.grad(y, (x, p), dy)
        assert bench._rel_l2(y, y0) <= 1e-4
        assert bench._rel_l2(dx, dx0) <= 1e-4
        for k in range(5):
            assert bench._rel_l2(dp[:, k], dp0[:, k]) <= 2e-4

    def test_partial_tile_seams(self, cuda_ampere, retain):
        # Sweep all first tap positions in the 12 x 20 grid. Both the
        # clipped last tile and full wrap entries occur in a single pass.
        no, ni = 24, 40
        row, col = torch.cartesian_prod(
            torch.arange(0, no, 2, device="cuda"),
            torch.arange(0, ni, 2, device="cuda"),
        ).T
        torch.manual_seed(119)
        layer = _layer(PLANS[retain], no, ni, row.numel())
        p = layer.atoms.p
        with torch.no_grad():
            p.normal_()
            p[:, 1] = (row + 0.25) * _speed(no)
            p[:, 3] = (col + 0.75) * _speed(ni)
        x = torch.randn(13, ni, device="cuda", requires_grad=True)
        y0, dx0, dp0, dy = bench._reference_linear_fp64(x, p, no, ni)
        y = layer(x)
        dx, dp = torch.autograd.grad(y, (x, p), dy)
        assert bench._rel_l2(y, y0) <= 1e-4
        assert bench._rel_l2(dx, dx0) <= 1e-4
        for k in range(5):
            assert bench._rel_l2(dp[:, k], dp0[:, k]) <= 2e-4

    def test_four_step_cst_adam_graph_replay(self, cuda_ampere, retain):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        backend = (
            "cuda_nufft_weight_retain_fp32" if retain else "cuda_nufft_weight_fp32"
        )
        with torch.cuda.stream(stream):
            assert bench._check_ffn_replay(64, 16, 101, 32, backend, "cst_adam", stream)
        stream.synchronize()


@pytest.mark.gpu
def test_extension_rejects_mismatched_grid_precision(cuda_ampere):
    from torchcst._backends.cuda.algorithms.linear.split_fourier.executor import (
        get_extension,
    )

    ext = get_extension()
    x = torch.zeros(8, 64, device="cuda")
    dy = torch.zeros(8, 16, device="cuda")
    p = torch.zeros(1, 5, device="cuda")
    for mode in (0, 1):
        with pytest.raises(RuntimeError, match="float32"):
            ext.nufft_weight_linear_fwd(x.bfloat16(), p, 16, 64, mode, True)
    y_bf16, _ = ext.nufft_weight_linear_fwd(x.bfloat16(), p, 16, 64, 2, False)
    assert y_bf16.dtype == torch.bfloat16 and y_bf16.shape == (8, 16)
    with pytest.raises(RuntimeError, match="dtype"):
        ext.nufft_weight_linear_bwd(x, dy.bfloat16(), p, 16, 64, True, True, 2)
    for mode, wrong in ((0, torch.bfloat16), (1, torch.bfloat16), (2, torch.float32)):
        w = torch.zeros(16, 64, device="cuda", dtype=wrong)
        with pytest.raises(RuntimeError, match="optional_w"):
            ext.nufft_weight_linear_bwd(x, dy, p, 16, 64, True, True, mode, w)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "plan",
    (SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_TF32, SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16),
    ids=("tf32-reconstruct", "bf16-retain"),
)
def test_mixed_grid_graph_replays_changed_operands(cuda_ampere, plan):
    # One Atom at both origins has exactly one nonzero weight. Choose numbers
    # that expose missing BF16 operand casts or a rounded FP32 GEMM result.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer = _layer(plan, 32, 64, 1)
        p = layer.atoms.p
        x = torch.zeros(16, 64, device="cuda", requires_grad=True)
        dy = torch.zeros(16, 32, device="cuda")
        with torch.no_grad():
            p.zero_()
        for _ in range(3):
            torch.autograd.grad(layer(x), (x, p), dy)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            y = layer(x)
            dx, dp = torch.autograd.grad(y, (x, p), dy)
        for a, z, g in ((1.003, 1.003, 1.003), (-1.013, 0.998, -1.004)):
            with torch.no_grad():
                p[0, 0] = a
                x[:, 0] = z
                dy[:, 0] = g
            graph.replay()
            rtol = 1.5e-3
            if plan.recipe.precision == "bf16":
                a, z, g = torch.tensor([a, z, g], dtype=torch.bfloat16).tolist()
                rtol = 1e-5
            y_ref, dx_ref, dp_ref = (torch.zeros_like(t) for t in (y, dx, dp))
            y_ref[:, 0] = a * z
            dx_ref[:, 0] = a * g
            dp_ref[0, 0] = len(x) * g * z
            for got, ref in ((y, y_ref), (dx, dx_ref), (dp, dp_ref)):
                torch.testing.assert_close(got, ref, rtol=rtol, atol=5e-5)
    stream.synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "compact,no,ni,atoms",
    [
        pytest.param(False, 2048, 2576, 16385, id="partial-16x16"),
        pytest.param(True, 6144, 1536, 86019, id="compact-8x8"),
        pytest.param(False, 8192, 2048, 262145, id="max-bins", marks=pytest.mark.slow),
    ],
)
def test_ordered_gather_replays_every_row(cuda_ampere, compact, no, ni, atoms):
    from torchcst._backends.cuda.algorithms.linear.split_fourier.executor import (
        get_extension,
    )

    ext = get_extension()
    backward = ext._nufft_compact_bwd if compact else ext.nufft_weight_linear_bwd
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        gen = torch.Generator(device="cuda").manual_seed(361)
        x = torch.randn(16, ni, device="cuda", generator=gen)
        dy = torch.randn(16, no, device="cuda", generator=gen)
        points = torch.randn(atoms, 5, device="cuda", generator=gen)
        points[:, 1].mul_(no * _speed(no))
        points[:, 3].mul_(ni * _speed(ni))
        p = points.clone()

        def vjp(q):
            return backward(x, dy, q, no, ni, False, True, 0, None)[1]

        for _ in range(3):
            vjp(p)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dp = vjp(p)
        crowded = points.clone()
        crowded[:, 1] = -no * _speed(no)
        crowded[:, 3] = 0.0
        for changed in (points, crowded, points.flip(0)):
            p.copy_(changed)
            graph.replay()
            # With fixed X and dY each dP row is independent. Split into
            # small direct gathers to bypass the permutation in the oracle.
            expected = torch.cat([vjp(chunk) for chunk in p.split(16383)])
            assert torch.isfinite(dp).all()
            assert torch.equal(dp.view(torch.int32), expected.view(torch.int32))
    stream.synchronize()
