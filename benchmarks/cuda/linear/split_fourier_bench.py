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

Suite 3 (moment_opt):
    PR #186 smoke workload (128x128, A=256, B=32) plus Transformer/MLP square,
    rectangular, and wide NUFFT scales comparing Dense AdamW, Torch Split Fourier +
    CSTAdam (eager baseline), and CUDA Split Fourier (Spectral-Weight + NUFFT W=8/W=4)
    + fused CSTAdam/CSTAdamW/CSTRMSprop in eager and capturable=True CUDA Graph modes.

Suite 4 (multilayer):
    12-layer Transformer multi-table benchmark (24 tables = Q/K, 48 tables = Q/K/V/O,
    256x256, A=1792) comparing multi-tensor CSTAdamW/CSTRMSprop vs Dense AdamW in
    both optimizer-only and full-step CUDA Graph regimes.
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

from torchcst import (
    CSTAdam,
    CSTAdamW,
    CSTLinear,
    CSTRMSprop,
    FixedSelector,
    SplitFourierAdam,
    chart_presets,
    kernels,
)
from torchcst._backends.catalog import REGISTRY
from torchcst._backends.cuda.algorithms.linear.split_fourier import (
    SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32,
    SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32,
    SPLIT_FOURIER_CUDA_NUFFT_BF16,
    SPLIT_FOURIER_CUDA_NUFFT_FP32,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16,
    SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32,
    SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32,
)
from torchcst._backends.torch.algorithms.linear.plans import TORCH_FACTORED_LINEAR
from torchcst.optim import SplitFourierTrustAdam


@dataclass
class BenchRow:
    suite: str
    width: int
    batch: int
    atoms: int
    arm: str
    in_width: int | None = None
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
    finite_ok: bool | None = None
    loss: float | None = None
    note: str = ""

    @property
    def shape_label(self) -> str:
        if self.suite == "multilayer" and self.in_width is not None:
            return f"{self.in_width}x({self.width}x{self.width})"
        ni = self.width if self.in_width is None else self.in_width
        return f"{self.width}x{ni}" if ni != self.width else str(self.width)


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


def _reference_linear_fp64(
    x: torch.Tensor, p: torch.Tensor, no: int, ni: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP64 reference (Y, dX, dP) without materializing [A, no, ni]."""
    ni = no if ni is None else ni
    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = p.detach().to(torch.float64).requires_grad_(True)
    max_dim = max(no, ni)
    direct_elems = int(p64.shape[0]) * max_dim * (max_dim // 2)
    if max_dim <= 256 and direct_elems <= 16_000_000:
        out_f = _oracle_direct_fp64(p64[:, 1:3], no)
        inp_f = _oracle_direct_fp64(p64[:, 3:5], ni)
        y64 = ((x64 @ inp_f.T) * p64[:, 0]) @ out_f
        p_grad_target = p64
    else:
        # Chunked exact FP64 reference to avoid multi-GiB allocator spikes on 8 GB GPUs.
        from torchcst._backends.torch.kernels.split_fourier import _axes
        from torchcst.charts import compile_chart

        co = compile_chart(chart_presets.regular_grid(no), device=x.device, dtype=torch.float64)
        ci = compile_chart(chart_presets.regular_grid(ni), device=x.device, dtype=torch.float64)
        chunk = max(256, min(p64.shape[0], (8 * 1024 * 1024) // max_dim))
        y64 = torch.zeros(x64.shape[0], no, device=x.device, dtype=torch.float64)
        for a0 in range(0, p64.shape[0], chunk):
            pc = p64[a0 : a0 + chunk]
            out_c, inp_c = _axes(co, ci, pc)
            y64 = y64 + ((x64 @ inp_c.T) * pc[:, 0]) @ out_c
        p_grad_target = p64
    torch.manual_seed(911 + no * 7 + ni)
    dy = torch.randn_like(y64, dtype=torch.float32)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p_grad_target), dy.to(torch.float64))
    return y64.detach(), dx64.detach(), dp64.detach(), dy


def _check_linear_correctness(
    no: int, batch: int, atoms: int, plan, ni: int | None = None
) -> tuple[float, float, float]:
    """Check one Split Fourier CUDA/Torch linear plan against FP64 reference."""
    ni = no if ni is None else ni
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(137 + no * 3 + ni)
    layer = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        selector=FixedSelector(plan, registry=REGISTRY),
        dtype=torch.float32,
        device="cuda",
    )
    torch.manual_seed(427 + no * 3 + ni)
    chk_batch = min(batch, 16 if max(no, ni) >= 4096 else 64)
    x = torch.randn(chk_batch, ni, device="cuda", dtype=torch.float32, requires_grad=True)
    y64, dx64, dp64, dy = _reference_linear_fp64(x, layer.atoms.p, no, ni)
    y = layer(x)
    dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)
    res = (_rel_l2(y, y64), _rel_l2(dx, dx64), _rel_l2(dp, dp64))
    del layer, x, y64, dx64, dp64, dy, y, dx, dp
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _read_state(model, opt):
    return [
        v.detach().clone()
        for p in model.parameters()
        for v in (p, *opt.state[p].values())
    ]


def _all_finite(model: nn.Module, opt: torch.optim.Optimizer, loss: torch.Tensor) -> bool:
    if not bool(loss.isfinite().all()):
        return False
    for p in model.parameters():
        if not bool(p.isfinite().all()):
            return False
        for v in opt.state.get(p, {}).values():
            if isinstance(v, torch.Tensor) and not bool(v.isfinite().all()):
                return False
    return True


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
    row = BenchRow(
        suite="qk", width=n, in_width=n, batch=24 * 64, atoms=atoms, arm=arm_name
    )
    try:
        if check_correctness and plan is not None and opt_kind == "adam":
            ey, edx, edp = _check_linear_correctness(n, min(256, 24 * 64), atoms, plan)
            row.max_rel_l2_y, row.max_rel_l2_dx, row.max_rel_l2_dp = ey, edx, edp

        with torch.cuda.stream(stream):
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

            row.finite_ok = _all_finite(model, opt, loss)
            if not row.finite_ok:
                row.status = "error"
                row.note = "non-finite loss or state"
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
    ("cuda_nufft_bf16_adam", SPLIT_FOURIER_CUDA_NUFFT_BF16),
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
    row = BenchRow(
        suite="scaling", width=n, in_width=n, batch=batch, atoms=atoms, arm=arm_name
    )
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

            row.finite_ok = _all_finite(layer, opt, loss)
            if not row.finite_ok:
                row.status = "error"
                row.note = "non-finite loss or state"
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
# Suite 3: PR #186 Moment-Transport Optimizers (CSTAdam / CSTAdamW / CSTRMSprop)
# -----------------------------------------------------------------------------

# (label, out_features, in_features, atoms, batch)
MOMENT_OPT_SHAPES: tuple[tuple[str, int, int, int, int], ...] = (
    ("smoke_128", 128, 128, 256, 32),
    ("square_128", 128, 128, 896, 1536),
    ("square_256", 256, 256, 1792, 1536),
    ("square_512", 512, 512, 3584, 1536),
    ("mlp_512x2048", 512, 2048, 4096, 128),
    ("mlp_2048x512", 2048, 512, 4096, 128),
    ("wide_4096", 4096, 4096, 32768, 64),
    ("wide_8192", 8192, 8192, 65536, 64),
)

# (arm_name, backend_kind, opt_kind, use_graph, scope)
# scope: "all", "non_wide", "mlp_only", "wide_only", "wide_4096"
MOMENT_OPT_ARMS: tuple[tuple[str, str, str, bool, str], ...] = (
    ("dense_adamw", "dense", "adamw", True, "all"),
    ("torch_split_cst_adam_eager", "torch", "cst_adam", False, "all"),
    ("cuda_sw_fp32_cst_adam_eager", "cuda_sw_fp32", "cst_adam", False, "non_wide"),
    ("cuda_sw_fp32_cst_adam_graph", "cuda_sw_fp32", "cst_adam", True, "non_wide"),
    ("cuda_sw_bf16_cst_adamw_graph", "cuda_sw_bf16", "cst_adamw", True, "non_wide_and_4096"),
    ("cuda_sw_fp32_cst_adam_both_graph", "cuda_sw_fp32", "cst_adam_both", True, "non_wide"),
    ("cuda_sw_fp32_cst_rmsprop_graph", "cuda_sw_fp32", "cst_rmsprop", True, "non_wide"),
    # Round-4 W=8 FP32 & W=4 BF16 NUFFT head-to-head on rectangular MLPs and wide layers
    ("cuda_nufft_fp32_cst_adam_eager", "cuda_nufft_fp32", "cst_adam", False, "wide_only"),
    ("cuda_nufft_fp32_cst_adam_graph", "cuda_nufft_fp32", "cst_adam", True, "mlp_and_wide"),
    ("cuda_nufft_bf16_cst_adamw_graph", "cuda_nufft_bf16", "cst_adamw", True, "mlp_and_wide"),
    ("cuda_nufft_fp32_cst_adam_both_graph", "cuda_nufft_fp32", "cst_adam_both", True, "wide_only"),
    ("cuda_nufft_fp32_cst_rmsprop_graph", "cuda_nufft_fp32", "cst_rmsprop", True, "wide_only"),
)


def _moment_arm_enabled_for_shape(scope: str, label: str, no: int, ni: int) -> bool:
    is_wide = max(no, ni) >= 4096
    is_mlp = label.startswith("mlp_")
    if scope == "all":
        return True
    if scope == "non_wide":
        return not is_wide
    if scope == "non_wide_and_4096":
        return (not is_wide) or max(no, ni) == 4096
    if scope == "wide_only":
        return is_wide
    if scope == "mlp_and_wide":
        return is_mlp or is_wide
    return True


def _select_moment_linear_plan(backend_kind: str):
    if backend_kind == "dense":
        return None
    if backend_kind == "torch":
        return TORCH_FACTORED_LINEAR
    if backend_kind == "cuda_nufft_fp32":
        return SPLIT_FOURIER_CUDA_NUFFT_FP32
    if backend_kind == "cuda_nufft_bf16":
        return SPLIT_FOURIER_CUDA_NUFFT_BF16
    if backend_kind == "cuda_sw_bf16":
        return SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16
    return SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32


def _build_moment_opt_arm(
    no: int, ni: int, atoms: int, backend_kind: str, opt_kind: str, use_graph: bool
):
    torch.manual_seed(137 + no * 5 + ni)
    plan = _select_moment_linear_plan(backend_kind)
    if plan is None:
        layer = nn.Linear(ni, no, bias=False, device="cuda")
    else:
        layer = CSTLinear(
            chart_presets.regular_grid(no),
            chart_presets.regular_grid(ni),
            atoms=atoms,
            kernel=kernels.split_fourier(),
            selector=FixedSelector(plan, registry=REGISTRY),
            dtype=torch.float32,
            device="cuda",
        )

    if opt_kind == "adamw":
        opt = torch.optim.AdamW(
            layer.parameters(),
            lr=1e-3,
            weight_decay=0.01,
            capturable=use_graph,
            fused=True,
        )
    elif opt_kind == "cst_adam":
        opt = CSTAdam(
            layer.parameters(),
            model=layer,
            lr=1e-3,
            movement_penalty=1.0,
            transport_first=True,
            transport_second=False,
            capturable=use_graph,
        )
    elif opt_kind == "cst_adamw":
        opt = CSTAdamW(
            layer.parameters(),
            model=layer,
            lr=1e-3,
            amplitude_weight_decay=0.01,
            movement_penalty=1.0,
            transport_first=True,
            transport_second=False,
            capturable=use_graph,
        )
    elif opt_kind == "cst_adam_both":
        opt = CSTAdam(
            layer.parameters(),
            model=layer,
            lr=1e-3,
            movement_penalty=1.0,
            transport_first=True,
            transport_second=True,
            capturable=use_graph,
        )
    elif opt_kind == "cst_rmsprop":
        opt = CSTRMSprop(
            layer.parameters(),
            model=layer,
            lr=1e-3,
            movement_penalty=1.0,
            transport_second=True,
            capturable=use_graph,
        )
    else:
        raise ValueError(f"unknown moment_opt optimizer kind: {opt_kind}")
    return layer, opt, plan


def _run_moment_opt_arm(
    no: int,
    ni: int,
    atoms: int,
    batch: int,
    arm_name: str,
    backend_kind: str,
    opt_kind: str,
    use_graph: bool,
    *,
    warmup: int,
    steps: int,
    check_correctness: bool,
    stream: torch.cuda.Stream,
) -> BenchRow:
    is_wide = max(no, ni) >= 4096
    row = BenchRow(
        suite="moment_opt",
        width=no,
        in_width=ni,
        batch=batch,
        atoms=atoms,
        arm=arm_name,
    )
    try:
        plan_for_chk = _select_moment_linear_plan(backend_kind)
        if check_correctness and plan_for_chk is not None and arm_name in (
            "torch_split_cst_adam_eager",
            "cuda_sw_fp32_cst_adam_eager",
            "cuda_sw_bf16_cst_adamw_graph",
            "cuda_nufft_fp32_cst_adam_graph",
            "cuda_nufft_bf16_cst_adamw_graph",
        ):
            ey, edx, edp = _check_linear_correctness(
                no, min(batch, 64), atoms, plan_for_chk, ni=ni
            )
            row.max_rel_l2_y, row.max_rel_l2_dx, row.max_rel_l2_dp = ey, edx, edp

        with torch.cuda.stream(stream):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            layer, opt, _ = _build_moment_opt_arm(
                no, ni, atoms, backend_kind, opt_kind, use_graph
            )
            torch.manual_seed(427 + no * 7 + ni + batch)
            x = torch.randn(batch, ni, device="cuda", requires_grad=True)
            target = torch.randn(batch, no, device="cuda")

            def update():
                opt.zero_grad(set_to_none=True)
                x.grad = None
                out = layer(x)
                loss = F.mse_loss(out, target)
                loss.backward()
                opt.step()
                return loss

            eager_warmup = 3 if is_wide else 5
            for _ in range(eager_warmup):
                loss = update()

            eff_warmup = min(warmup, 3) if (is_wide and not use_graph) else warmup
            eff_steps = min(steps, 20) if (is_wide and not use_graph) else steps

            if use_graph:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    loss = update()
                for _ in range(eff_warmup):
                    graph.replay()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                for _ in range(eff_steps):
                    graph.replay()
                end.record(stream)
                end.synchronize()
            else:
                for _ in range(eff_warmup):
                    loss = update()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                for _ in range(eff_steps):
                    loss = update()
                end.record(stream)
                end.synchronize()

            row.finite_ok = _all_finite(layer, opt, loss)
            if not row.finite_ok:
                row.status = "error"
                row.note = "non-finite loss or state"
                return row

            row.ms = begin.elapsed_time(end) / eff_steps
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
# Suite 4: Multi-Layer Transformer Multi-Tensor Optimizer (24 & 48 tables)
# -----------------------------------------------------------------------------

# (label, num_tables, width, atoms, batch)
MULTILAYER_CONFIGS: tuple[tuple[str, int, int, int, int], ...] = (
    ("multilayer_24", 24, 256, 1792, 256),
    ("multilayer_48", 48, 256, 1792, 256),
)

# (arm_name, is_dense, opt_kind, opt_only, use_graph)
MULTILAYER_ARMS: tuple[tuple[str, bool, str, bool, bool], ...] = (
    ("dense_adamw_opt_only_graph", True, "adamw", True, True),
    ("cst_adamw_opt_only_eager", False, "cst_adamw", True, False),
    ("cst_adamw_opt_only_graph", False, "cst_adamw", True, True),
    ("cst_adamw_both_opt_only_graph", False, "cst_adamw_both", True, True),
    ("cst_rmsprop_opt_only_graph", False, "cst_rmsprop", True, True),
    ("dense_adamw_full_step_graph", True, "adamw", False, True),
    ("cuda_sw_bf16_cst_adamw_full_step_graph", False, "cst_adamw", False, True),
)


def _run_multilayer_arm(
    num_tables: int,
    n: int,
    atoms: int,
    batch: int,
    arm_name: str,
    is_dense: bool,
    opt_kind: str,
    opt_only: bool,
    use_graph: bool,
    *,
    warmup: int,
    steps: int,
    stream: torch.cuda.Stream,
) -> BenchRow:
    row = BenchRow(
        suite="multilayer",
        width=n,
        in_width=num_tables,  # encodes table count in grouping; formatted as e.g. 48x256
        batch=batch,
        atoms=atoms,
        arm=arm_name,
    )
    try:
        with torch.cuda.stream(stream):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            torch.manual_seed(1700 + num_tables * 17 + n)
            if is_dense:
                layers = nn.ModuleList(
                    nn.Linear(n, n, bias=False, device="cuda") for _ in range(num_tables)
                )
                opt = torch.optim.AdamW(
                    layers.parameters(),
                    lr=1e-3,
                    weight_decay=0.01,
                    capturable=use_graph,
                    fused=True,
                )
            else:
                g = chart_presets.regular_grid(n)
                sel = FixedSelector(SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16, registry=REGISTRY)
                layers = nn.ModuleList(
                    CSTLinear(
                        g,
                        g,
                        atoms=atoms,
                        kernel=kernels.split_fourier(),
                        selector=sel,
                        dtype=torch.float32,
                        device="cuda",
                    )
                    for _ in range(num_tables)
                )
                if opt_kind == "cst_adamw":
                    opt = CSTAdamW(
                        layers.parameters(),
                        model=layers,
                        lr=1e-3,
                        amplitude_weight_decay=0.01,
                        movement_penalty=1.0,
                        transport_first=True,
                        transport_second=False,
                        capturable=use_graph,
                    )
                elif opt_kind == "cst_adamw_both":
                    opt = CSTAdamW(
                        layers.parameters(),
                        model=layers,
                        lr=1e-3,
                        amplitude_weight_decay=0.01,
                        movement_penalty=1.0,
                        transport_first=True,
                        transport_second=True,
                        capturable=use_graph,
                    )
                elif opt_kind == "cst_rmsprop":
                    opt = CSTRMSprop(
                        layers.parameters(),
                        model=layers,
                        lr=1e-3,
                        movement_penalty=1.0,
                        transport_second=True,
                        capturable=use_graph,
                    )
                else:
                    raise ValueError(f"unknown multilayer optimizer kind: {opt_kind}")

            if opt_only:
                for idx, p in enumerate(layers.parameters()):
                    p.grad = torch.randn_like(p) * (0.05 / math.sqrt(idx + 1))

                def update():
                    opt.step()
                    return layers[0].weight.new_zeros(()) if is_dense else layers[0].atoms.p.new_zeros(())
            else:
                x = torch.randn(batch, n, device="cuda", requires_grad=True)
                target = torch.randn(batch, n, device="cuda")

                def update():
                    opt.zero_grad(set_to_none=True)
                    x.grad = None
                    h = x
                    for layer in layers:
                        h = h + 0.02 * layer(h)
                    loss = F.mse_loss(h, target)
                    loss.backward()
                    opt.step()
                    return loss

            for _ in range(5):
                loss = update()

            if use_graph:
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
            else:
                for _ in range(warmup):
                    loss = update()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record(stream)
                for _ in range(steps):
                    loss = update()
                end.record(stream)
                end.synchronize()

            row.finite_ok = _all_finite(layers, opt, loss)
            if not row.finite_ok:
                row.status = "error"
                row.note = "non-finite loss or state"
                return row

            row.ms = begin.elapsed_time(end) / steps
            row.peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            row.peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
            row.loss = float(loss.item())
            row.note = f"{num_tables} tables x {n}x{n}"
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
    grouped: dict[tuple[str, int, int | None, int, int], list[BenchRow]] = {}
    for row in rows:
        key = (row.suite, row.width, row.in_width, row.batch, row.atoms)
        grouped.setdefault(key, []).append(row)
    for group in grouped.values():
        suite = group[0].suite
        if suite == "multilayer":
            dense_opt_ms = next(
                (r.ms for r in group if r.arm == "dense_adamw_opt_only_graph" and r.ms is not None),
                None,
            )
            eager_opt_ms = next(
                (r.ms for r in group if r.arm == "cst_adamw_opt_only_eager" and r.ms is not None),
                None,
            )
            dense_full_ms = next(
                (r.ms for r in group if r.arm == "dense_adamw_full_step_graph" and r.ms is not None),
                None,
            )
            for row in group:
                if row.ms and row.ms > 0:
                    if "opt_only" in row.arm:
                        if eager_opt_ms is not None:
                            row.speedup_vs_torch = eager_opt_ms / row.ms
                        if dense_opt_ms is not None:
                            row.speedup_vs_dense = dense_opt_ms / row.ms
                    else:
                        if dense_full_ms is not None:
                            row.speedup_vs_dense = dense_full_ms / row.ms
            continue

        torch_baseline = (
            "torch_split_cst_adam_eager"
            if suite == "moment_opt"
            else "torch_split_adam"
        )
        dense_baseline = "dense_adamw" if suite == "moment_opt" else "dense_adam"
        torch_ms = next(
            (r.ms for r in group if r.arm == torch_baseline and r.ms is not None),
            None,
        )
        dense_ms = next(
            (r.ms for r in group if r.arm == dense_baseline and r.ms is not None),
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
        (
            "moment_opt",
            "Suite 3: Moment-Transport Optimizers (PR #186 Smoke, Square, Rectangular MLP + NUFFT W=8/W=4, Wide NUFFT)",
        ),
        (
            "multilayer",
            "Suite 4: 12-Layer Transformer Multi-Tensor Optimizer (24 & 48 Tables, 256x256, A=1792)",
        ),
    ):
        suite_rows = [r for r in rows if r.suite == suite_name]
        if not suite_rows:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| Shape | Batch | Atoms | Arm | Status | Step (ms) | vs Torch | vs Dense | Peak Alloc (MiB) | Peak Res (MiB) | Finite | Rel L2 (Y / dX / dP) |",
                "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for r in suite_rows:
            err = (
                f"{r.max_rel_l2_y:.2e} / {r.max_rel_l2_dx:.2e} / {r.max_rel_l2_dp:.2e}"
                if r.max_rel_l2_y is not None
                else "-"
            )
            fin = "-" if r.finite_ok is None else ("ok" if r.finite_ok else "FAIL")
            lines.append(
                f"| {r.shape_label} | {r.batch} | {r.atoms} | `{r.arm}` | {r.status} "
                f"| {_fmt(r.ms, '{:.3f}')} | {_fmt(r.speedup_vs_torch, '{:.2f}x')} "
                f"| {_fmt(r.speedup_vs_dense, '{:.2f}x')} "
                f"| {_fmt(r.peak_allocated_mib, '{:.1f}')} "
                f"| {_fmt(r.peak_reserved_mib, '{:.1f}')} | {fin} | {err} |"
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
        "--suite",
        choices=("all", "qk", "scaling", "moment_opt", "multilayer"),
        default="all",
        help="Benchmark suite to run.",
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
        "--moment-shapes",
        default="",
        help=(
            "Optional comma-separated Suite 3/4 shape labels to run "
            f"(default all Suite 3: {','.join(s[0] for s in MOMENT_OPT_SHAPES)}; "
            f"also supports {','.join(s[0] for s in MULTILAYER_CONFIGS)})."
        ),
    )
    parser.add_argument(
        "--atom-mult",
        type=int,
        default=8,
        help="Atom count multiplier A = atom_mult * n for Suite 2 (e.g. 8 or 16).",
    )
    parser.add_argument("--steps", type=int, default=100, help="Timed replay/eager steps.")
    parser.add_argument("--warmup", type=int, default=12, help="Warmup replay/eager steps.")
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
    shape_filter = {tok.strip() for tok in args.moment_shapes.split(",") if tok.strip()}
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

    if args.suite in ("all", "moment_opt"):
        for label, no, ni, atoms, batch in MOMENT_OPT_SHAPES:
            if shape_filter and label not in shape_filter:
                continue
            for arm_name, backend_kind, opt_kind, use_graph, scope in MOMENT_OPT_ARMS:
                if not _moment_arm_enabled_for_shape(scope, label, no, ni):
                    continue
                if arm_filter and arm_name not in arm_filter:
                    continue
                row = _run_moment_opt_arm(
                    no,
                    ni,
                    atoms,
                    batch,
                    arm_name,
                    backend_kind,
                    opt_kind,
                    use_graph,
                    warmup=args.warmup,
                    steps=args.steps,
                    check_correctness=not args.skip_correctness,
                    stream=stream,
                )
                rows.append(row)

    multilayer_requested = args.suite in ("all", "multilayer") or bool(
        shape_filter.intersection({cfg[0] for cfg in MULTILAYER_CONFIGS})
    )
    if multilayer_requested:
        for label, num_tables, n, atoms, batch in MULTILAYER_CONFIGS:
            if shape_filter and label not in shape_filter:
                continue
            for arm_name, is_dense, opt_kind, opt_only, use_graph in MULTILAYER_ARMS:
                if arm_filter and arm_name not in arm_filter:
                    continue
                row = _run_multilayer_arm(
                    num_tables,
                    n,
                    atoms,
                    batch,
                    arm_name,
                    is_dense,
                    opt_kind,
                    opt_only,
                    use_graph,
                    warmup=args.warmup,
                    steps=args.steps,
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
