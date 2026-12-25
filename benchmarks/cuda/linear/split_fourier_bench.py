"""CLI benchmark for Split Fourier CUDA kernels, precisions, and fused optimizers.

Suite 1 (qk):
    Exact benchmarks/training/split_fourier_qk.py workload: 24x64=1536 tokens,
    4-head Q/K attention, widths 64/128/256/512, A=7n, CUDA Graph replay, 100 steps.
    Compares Dense Adam, Torch Split Fourier, CUDA Spectral-Weight (FP32/TF32/BF16),
    Spatial-Direct (FP32/BF16), Matrix-Free (FP32/TF32/BF16), and fused
    SplitFourierAdam (power/current) & SplitFourierTrustAdam (lambda_reg/tr_wscale).

Suite 2 (scaling):
    Wide/LLM linear step scaling: n in {512, 1024, 2048, 4096}, B in {64, 128, 1024},
    A = 8n (configurable via --atom-mult 8 or 16).
    Compares Dense, Torch Split Fourier, CUDA Spectral-Weight, Matrix-Free, and NUFFT.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from torchcst import CSTLinear, FixedSelector, SplitFourierAdam, chart_presets, kernels
from torchcst.optim import SplitFourierTrustAdam
from torchcst._backends.catalog import REGISTRY
from torchcst._backends.cuda.algorithms.linear.split_fourier import (
    SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_FP32,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32,
)
from torchcst._backends.torch.algorithms.linear.plans import TORCH_FACTORED_LINEAR


@dataclass
class BenchRow:
    suite: str
    width: int
    batch: int
    atoms: int
    arm: str
    status: str = "ok"
    ms: float | None = None
    speedup_vs_torch: float | None = None
    speedup_vs_dense: float | None = None
    peak_allocated_mib: float | None = None
    peak_reserved_mib: float | None = None
    max_rel_l2_y: float | None = None
    max_rel_l2_dx: float | None = None
    max_rel_l2_dp: float | None = None
    graph_parity_ok: bool | None = None
    loss: float | None = None
    note: str = ""


def _rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to(torch.float64)
    r = ref.detach().to(torch.float64)
    return (a - r).norm().item() / max(r.norm().item(), 1e-12)


def _oracle_direct_fp64(z: torch.Tensor, n: int) -> torch.Tensor:
    sites = torch.arange(n, device=z.device, dtype=torch.float64)
    omega = (2 * sites[: n // 2] + 1) * (math.pi / n)
    center = z[:, :1] / omega.square().mean().sqrt()
    angle = z[:, 1:]
    band = torch.where(sites[: n // 2] < n // 4, 1.0, -1.0)
    coef = angle.cos() + band * angle.sin()
    phase = (center - sites).unsqueeze(-1) * omega
    return (coef.unsqueeze(1) * phase.cos()).mean(-1)


def _reference_linear_fp64(x: torch.Tensor, p: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP64 reference (Y, dX, dP) without materializing [A, n, n]."""
    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = p.detach().to(torch.float64).requires_grad_(True)
    if n <= 512:
        out_f = _oracle_direct_fp64(p64[:, 1:3], n)
        inp_f = _oracle_direct_fp64(p64[:, 3:5], n)
        y64 = ((x64 @ inp_f.T) * p64[:, 0]) @ out_f
    else:
        g = chart_presets.regular_grid(n)
        ref_layer = CSTLinear(
            g,
            g,
            atoms=p64,
            kernel=kernels.split_fourier(),
            selector=FixedSelector(TORCH_FACTORED_LINEAR, registry=REGISTRY),
            dtype=torch.float64,
            device=x.device,
        )
        y64 = ref_layer(x64)
    torch.manual_seed(911 + n)
    dy = torch.randn_like(y64, dtype=torch.float32)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))
    return y64.detach(), dx64.detach(), dp64.detach(), dy


def _check_linear_correctness(n: int, batch: int, atoms: int, plan) -> tuple[float, float, float]:
    """Check one Split Fourier CUDA/Torch linear plan against FP64 reference."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(137 + n)
    g = chart_presets.regular_grid(n)
    layer = CSTLinear(
        g,
        g,
        atoms=atoms,
        kernel=kernels.split_fourier(),
        selector=FixedSelector(plan, registry=REGISTRY),
        dtype=torch.float32,
        device="cuda",
    )
    torch.manual_seed(427 + n)
    x = torch.randn(batch, n, device="cuda", dtype=torch.float32, requires_grad=True)
    y64, dx64, dp64, dy = _reference_linear_fp64(x, layer.atoms.p, n)
    y = layer(x)
    dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)
    return _rel_l2(y, y64), _rel_l2(dx, dx64), _rel_l2(dp, dp64)


def _read_state(model, opt):
    return [
        v.detach().clone()
        for p in model.parameters()
        for v in (p, *opt.state[p].values())
    ]


# -----------------------------------------------------------------------------
# Suite 1: Q/K 4-head attention (benchmarks/training/split_fourier_qk.py)
# -----------------------------------------------------------------------------

QK_ARMS: tuple[tuple[str, object | None, str], ...] = (
    ("dense_adam", None, "adam"),
    ("torch_split_adam", TORCH_FACTORED_LINEAR, "adam"),
    ("torch_split_power", TORCH_FACTORED_LINEAR, "power"),
    ("torch_split_current", TORCH_FACTORED_LINEAR, "current"),
    ("cuda_sw_fp32_adam", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32, "adam"),
    ("cuda_sw_tf32_adam", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32, "adam"),
    ("cuda_sw_bf16_adam", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16, "adam"),
    ("cuda_sd_fp32_adam", SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32, "adam"),
    ("cuda_sd_bf16_adam", SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16, "adam"),
    ("cuda_mf_fp32_adam", SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32, "adam"),
    ("cuda_mf_tf32_adam", SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32, "adam"),
    ("cuda_mf_bf16_adam", SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16, "adam"),
    ("cuda_sw_fp32_power", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32, "power"),
    ("cuda_sw_fp32_current", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32, "current"),
    ("cuda_sw_fp32_trust_lambda_reg", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32, "trust:lambda_reg"),
    ("cuda_sw_fp32_trust_tr_wscale", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32, "trust:tr_wscale"),
)


def _build_qk_arm(n: int, plan, opt_kind: str):
    torch.manual_seed(137 + n)
    g = chart_presets.regular_grid(n)
    selector = None if plan is None else FixedSelector(plan, registry=REGISTRY)
    model = nn.ModuleList(
        CSTLinear(
            g,
            g,
            atoms=7 * n,
            kernel=kernels.split_fourier(),
            selector=selector,
            device="cuda",
        )
        for _ in range(2)
    )
    if plan is None:
        with torch.no_grad():
            for i, layer in enumerate(model):
                dense = nn.Linear(n, n, bias=False, device="cuda")
                dense.weight.copy_(layer.dense_weight())
                model[i] = dense

    if opt_kind == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=0.01, capturable=True, fused=True)
    elif opt_kind in ("power", "current"):
        opt = SplitFourierAdam(
            [tuple(model)], direction=opt_kind, lr=0.01, capturable=True, fused=True
        )
    elif opt_kind.startswith("trust:"):
        opt = SplitFourierTrustAdam(
            list(model),
            mode=opt_kind.split(":", 1)[1],
            lr=0.01,
            capturable=True,
            fused=True,
        )
    else:
        raise ValueError(f"unknown optimizer kind: {opt_kind}")
    return model, opt


def _run_qk_arm(
    n: int,
    arm_name: str,
    plan,
    opt_kind: str,
    *,
    warmup: int,
    steps: int,
    check_correctness: bool,
    check_graph: bool,
    stream: torch.cuda.Stream,
) -> BenchRow:
    atoms = 7 * n
    row = BenchRow(suite="qk", width=n, batch=24 * 64, atoms=atoms, arm=arm_name)
    try:
        if check_correctness and plan is not None and opt_kind == "adam":
            ey, edx, edp = _check_linear_correctness(n, min(256, 24 * 64), atoms, plan)
            row.max_rel_l2_y, row.max_rel_l2_dx, row.max_rel_l2_dp = ey, edx, edp

        with torch.cuda.stream(stream):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model, opt = _build_qk_arm(n, plan, opt_kind)
            if model is None:
                row.status = "skipped"
                row.note = "SplitFourierTrustAdam not available"
                return row

            torch.manual_seed(427 + n)
            x = torch.randn(24, 64, n, device="cuda", requires_grad=True)
            y = torch.randint(64, (24, 4, 64), device="cuda")

            def update():
                opt.zero_grad(set_to_none=True)
                x.grad = None
                q, k = [op(x).view(24, 64, 4, n // 4).transpose(1, 2) for op in model]
                logits = (q @ k.transpose(-1, -2)) / math.sqrt(n // 4)
                loss = F.cross_entropy(logits.flatten(0, 2), y.flatten())
                loss.backward()
                opt.step()
                return loss

            for _ in range(5):
                update()

            if check_graph:
                before = _read_state(model, opt)
                graph_chk = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph_chk, stream=stream):
                    loss_chk = update()
                for _ in range(4):
                    graph_chk.replay()
                actual = _read_state(model, opt) + [x.grad.clone(), loss_chk.clone()]
                with torch.no_grad():
                    live = [
                        v
                        for p in model.parameters()
                        for v in (p, *opt.state[p].values())
                    ]
                    for v, b in zip(live, before, strict=True):
                        v.copy_(b)
                for _ in range(4):
                    eager_loss = update()
                expected = _read_state(model, opt) + [x.grad.clone(), eager_loss.clone()]
                ok = True
                for a, b in zip(actual, expected, strict=True):
                    if not (a.isfinite().all() and torch.allclose(a, b, rtol=1e-4, atol=1e-4)):
                        ok = False
                        break
                row.graph_parity_ok = ok
                del graph_chk
                # Rebuild cleanly for timing & peak memory measurement
                del model, opt, x, y, before, actual, expected
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                model, opt = _build_qk_arm(n, plan, opt_kind)
                torch.manual_seed(427 + n)
                x = torch.randn(24, 64, n, device="cuda", requires_grad=True)
                y = torch.randint(64, (24, 4, 64), device="cuda")

                def update():
                    opt.zero_grad(set_to_none=True)
                    x.grad = None
                    q, k = [op(x).view(24, 64, 4, n // 4).transpose(1, 2) for op in model]
                    logits = (q @ k.transpose(-1, -2)) / math.sqrt(n // 4)
                    loss = F.cross_entropy(logits.flatten(0, 2), y.flatten())
                    loss.backward()
                    opt.step()
                    return loss

                for _ in range(5):
                    update()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                loss = update()

            for _ in range(warmup):
                graph.replay()

            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(stream)
            for _ in range(steps):
                graph.replay()
            end.record(stream)
            end.synchronize()

            if not loss.isfinite():
                row.status = "error"
                row.note = "non-finite loss"
                return row

            row.ms = begin.elapsed_time(end) / steps
            row.peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            row.peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
            row.loss = float(loss.item())
    except torch.OutOfMemoryError:
        row.status = "oom"
        row.note = "CUDA out of memory"
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        row.status = "error"
        row.note = f"{type(exc).__name__}: {exc}"
        gc.collect()
        torch.cuda.empty_cache()
    return row


# -----------------------------------------------------------------------------
# Suite 2: Wide / LLM Linear Scaling Workload
# -----------------------------------------------------------------------------

SCALING_ARMS: tuple[tuple[str, object | None], ...] = (
    ("dense_adam", None),
    ("torch_split_adam", TORCH_FACTORED_LINEAR),
    ("cuda_sw_fp32_adam", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32),
    ("cuda_sw_bf16_adam", SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16),
    ("cuda_mf_fp32_adam", SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32),
    ("cuda_mf_tf32_adam", SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32),
    ("cuda_mf_bf16_adam", SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16),
    ("cuda_nufft_fp32_adam", SPLIT_FOURIER_CUDA_NUFFT_FP32),
)


def _run_scaling_arm(
    n: int,
    batch: int,
    atoms: int,
    arm_name: str,
    plan,
    *,
    warmup: int,
    steps: int,
    check_correctness: bool,
    stream: torch.cuda.Stream,
) -> BenchRow:
    row = BenchRow(suite="scaling", width=n, batch=batch, atoms=atoms, arm=arm_name)
    try:
        if check_correctness and plan is not None:
            ey, edx, edp = _check_linear_correctness(n, min(batch, 64), atoms, plan)
            row.max_rel_l2_y, row.max_rel_l2_dx, row.max_rel_l2_dp = ey, edx, edp

        with torch.cuda.stream(stream):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            torch.manual_seed(137 + n)
            g = chart_presets.regular_grid(n)
            if plan is None:
                layer = nn.Linear(n, n, bias=False, device="cuda")
            else:
                layer = CSTLinear(
                    g,
                    g,
                    atoms=atoms,
                    kernel=kernels.split_fourier(),
                    selector=FixedSelector(plan, registry=REGISTRY),
                    dtype=torch.float32,
                    device="cuda",
                )
            opt = torch.optim.Adam(layer.parameters(), lr=0.01, capturable=True, fused=True)
            torch.manual_seed(427 + n + batch)
            x = torch.randn(batch, n, device="cuda", requires_grad=True)
            target = torch.randn(batch, n, device="cuda")

            def update():
                opt.zero_grad(set_to_none=True)
                x.grad = None
                out = layer(x)
                loss = F.mse_loss(out, target)
                loss.backward()
                opt.step()
                return loss

            for _ in range(5):
                update()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                loss = update()

            for _ in range(warmup):
                graph.replay()

            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(stream)
            for _ in range(steps):
                graph.replay()
            end.record(stream)
            end.synchronize()

            if not loss.isfinite():
                row.status = "error"
                row.note = "non-finite loss"
                return row

            row.ms = begin.elapsed_time(end) / steps
            row.peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            row.peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
            row.loss = float(loss.item())
    except torch.OutOfMemoryError:
        row.status = "oom"
        row.note = "CUDA out of memory"
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as exc:
        row.status = "error"
        row.note = f"{type(exc).__name__}: {exc}"
        gc.collect()
        torch.cuda.empty_cache()
    return row


def _attach_speedups(rows: list[BenchRow]) -> None:
    grouped: dict[tuple[str, int, int, int], list[BenchRow]] = {}
    for row in rows:
        key = (row.suite, row.width, row.batch, row.atoms)
        grouped.setdefault(key, []).append(row)
    for group in grouped.values():
        torch_ms = next(
            (r.ms for r in group if r.arm == "torch_split_adam" and r.ms is not None),
            None,
        )
        dense_ms = next(
            (r.ms for r in group if r.arm == "dense_adam" and r.ms is not None),
            None,
        )
        for row in group:
            if row.ms and row.ms > 0:
                if torch_ms is not None:
                    row.speedup_vs_torch = torch_ms / row.ms
                if dense_ms is not None:
                    row.speedup_vs_dense = dense_ms / row.ms


def _fmt(val: float | None, fmt: str = "{:.3f}") -> str:
    return "-" if val is None else fmt.format(val)


def _render_markdown(env: dict, rows: list[BenchRow]) -> str:
    lines = [
        "# Split Fourier CUDA Benchmark Report",
        "",
        f"- **Device**: {env['device']} (SM {env['sm_arch']})",
        f"- **PyTorch**: {env['torch']} | **CUDA**: {env['cuda']} | **Ext CUDART**: {env.get('ext_cudart', '-')}",
        "",
    ]
    for suite_name, title in (
        ("qk", "Suite 1: Q/K 4-Head Attention (24x64=1536 tokens, A=7n, CUDA Graph)"),
        ("scaling", "Suite 2: Wide / LLM Linear Scaling (CUDA Graph)"),
    ):
        suite_rows = [r for r in rows if r.suite == suite_name]
        if not suite_rows:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| Width | Batch | Atoms | Arm | Status | Step (ms) | vs Torch | vs Dense | Peak Alloc (MiB) | Peak Res (MiB) | Rel L2 (Y / dX / dP) |",
                "| ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for r in suite_rows:
            err = (
                f"{r.max_rel_l2_y:.2e} / {r.max_rel_l2_dx:.2e} / {r.max_rel_l2_dp:.2e}"
                if r.max_rel_l2_y is not None
                else "-"
            )
            lines.append(
                f"| {r.width} | {r.batch} | {r.atoms} | `{r.arm}` | {r.status} "
                f"| {_fmt(r.ms, '{:.3f}')} | {_fmt(r.speedup_vs_torch, '{:.2f}x')} "
                f"| {_fmt(r.speedup_vs_dense, '{:.2f}x')} "
                f"| {_fmt(r.peak_allocated_mib, '{:.1f}')} "
                f"| {_fmt(r.peak_reserved_mib, '{:.1f}')} | {err} |"
            )
        lines.append("")
    return "\n".join(lines)


def _parse_int_list(text: str) -> list[int]:
    return [int(tok.strip()) for tok in text.split(",") if tok.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Split Fourier CUDA kernels and fused optimizers."
    )
    parser.add_argument(
        "--suite", choices=("all", "qk", "scaling"), default="all", help="Benchmark suite to run."
    )
    parser.add_argument(
        "--widths", default="64,128,256,512", help="Comma-separated widths for Suite 1 (qk)."
    )
    parser.add_argument(
        "--scaling-widths",
        default="512,1024,2048,4096",
        help="Comma-separated widths for Suite 2 (scaling).",
    )
    parser.add_argument(
        "--scaling-batches",
        default="64,128,1024",
        help="Comma-separated batch sizes for Suite 2 (scaling).",
    )
    parser.add_argument(
        "--atom-mult",
        type=int,
        default=8,
        help="Atom count multiplier A = atom_mult * n for Suite 2 (e.g. 8 or 16).",
    )
    parser.add_argument("--steps", type=int, default=100, help="Timed CUDA Graph replay steps.")
    parser.add_argument("--warmup", type=int, default=12, help="Warmup CUDA Graph replay steps.")
    parser.add_argument(
        "--arms",
        default="",
        help="Optional comma-separated filter of arm names to execute.",
    )
    parser.add_argument(
        "--skip-correctness", action="store_true", help="Skip FP64 correctness check before timing."
    )
    parser.add_argument(
        "--skip-graph-check",
        action="store_true",
        help="Skip 4-step CUDA Graph vs eager parity check in Suite 1.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Write full JSON results.")
    parser.add_argument("--output-md", type=Path, default=None, help="Write Markdown table report.")
    parser.add_argument("--json", action="store_true", help="Print JSON payload to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required to run split_fourier_bench.py")

    torch.backends.cuda.matmul.allow_tf32 = False
    cap = torch.cuda.get_device_capability()
    env = {
        "device": torch.cuda.get_device_name(),
        "sm_arch": f"sm_{cap[0]}{cap[1]}",
        "compute_capability": list(cap),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    try:
        from torchcst._backends.cuda.algorithms.linear.split_fourier.executor import (
            get_extension,
        )

        ext_sm, ext_cudart = get_extension().arch_info()
        env["ext_sm_arch"] = ext_sm
        env["ext_cudart"] = ext_cudart
    except Exception as exc:
        env["ext_load_error"] = str(exc)

    arm_filter = {tok.strip() for tok in args.arms.split(",") if tok.strip()}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    rows: list[BenchRow] = []

    if args.suite in ("all", "qk"):
        for n in _parse_int_list(args.widths):
            for arm_name, plan, opt_kind in QK_ARMS:
                if arm_filter and arm_name not in arm_filter:
                    continue
                row = _run_qk_arm(
                    n,
                    arm_name,
                    plan,
                    opt_kind,
                    warmup=args.warmup,
                    steps=args.steps,
                    check_correctness=not args.skip_correctness,
                    check_graph=not args.skip_graph_check,
                    stream=stream,
                )
                rows.append(row)

    if args.suite in ("all", "scaling"):
        for n in _parse_int_list(args.scaling_widths):
            atoms = args.atom_mult * n
            for batch in _parse_int_list(args.scaling_batches):
                for arm_name, plan in SCALING_ARMS:
                    if arm_filter and arm_name not in arm_filter:
                        continue
                    row = _run_scaling_arm(
                        n,
                        batch,
                        atoms,
                        arm_name,
                        plan,
                        warmup=args.warmup,
                        steps=args.steps,
                        check_correctness=not args.skip_correctness,
                        stream=stream,
                    )
                    rows.append(row)

    stream.synchronize()
    _attach_speedups(rows)

    payload = {"environment": env, "results": [asdict(r) for r in rows]}
    markdown = _render_markdown(env, rows)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
