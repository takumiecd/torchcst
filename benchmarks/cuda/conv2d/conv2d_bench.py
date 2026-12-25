"""CLI benchmark for Split Fourier & Channel-Fourier CUDA Conv2d kernels and optimizers.

Suite 1 (wideresnet):
    WideResNet-28-10 canonical vision shapes (16..128, 3x3 & 1x1) comparing Dense
    nn.Conv2d + AdamW, Torch Split Fourier CSTConv2d, cuda_channel_fourier_conv2d
    (v1 & v2), and Split Fourier CUDA (spectral_weight & spatial_direct, FP32/TF32/BF16)
    with fused CSTAdamW / CSTRMSprop in Eager and CUDA Graph modes.

Suite 2 (resnet50):
    ResNet-50 bottleneck shapes (64..512 3x3 & 1x1, plus 512->2048 1x1) exercising
    spectral_weight, spatial_direct, 1x1 matrix_free, and 1x1 NUFFT (FP32 W=8 & BF16 W=4).

Suite 3 (convnext_stem):
    ConvNeXt / ViT patchify RGB stems (3->96 k=4 s=4, 3->768 k=16 s=16), grouped 5x5
    conv, and 192<->768 1x1 MLP projections in NCHW and channels_last.

Suite 4 (multilayer):
    20-table and 48-table ResNet-style Conv2d stacks comparing Dense nn.Conv2d + AdamW
    vs Split Fourier CUDA CSTConv2d + multi-tensor CSTAdamW / CSTRMSprop in both
    optimizer-only and full-step CUDA Graph regimes.
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from torchcst import (
    ChebyshevSpec,
    CSTAdamW,
    CSTConv2d,
    CSTRMSprop,
    FixedSelector,
    chart_presets,
    kernels,
)
from torchcst._backends.catalog import get_registry
from torchcst._backends.cuda.algorithms.conv2d import channel_algorithm as _ch_alg
from torchcst._backends.cuda.algorithms.conv2d.split_fourier import (
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32,
    SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32,
)
from torchcst._backends.torch.algorithms.conv2d import (
    TORCH_CHANNEL_CONV2D,
    TORCH_FACTORED_CONV2D,
    TORCH_MATERIALIZED_CONV2D,
)

CHANNEL_FOURIER = _ch_alg.CHANNEL_FOURIER
CHANNEL_FOURIER_V2_FP32 = getattr(_ch_alg, "CHANNEL_FOURIER_V2_FP32", None)
CHANNEL_FOURIER_V2_TF32 = getattr(_ch_alg, "CHANNEL_FOURIER_V2_TF32", None)
CHANNEL_FOURIER_V2_BF16 = getattr(_ch_alg, "CHANNEL_FOURIER_V2_BF16", None)


@dataclass(frozen=True)
class ConvShapeSpec:
    label: str
    suite: str
    ci: int
    co: int
    k: int
    stride: int
    padding: int
    groups: int
    batch: int
    h: int
    w: int
    atom_layout: str
    atoms: int
    supports_channel_v12: bool = False

    @property
    def is_pointwise_1x1(self) -> bool:
        return self.k == 1 and self.stride == 1 and self.padding == 0 and self.groups == 1


@dataclass
class BenchRow:
    suite: str
    shape: str
    memory_format: str
    layout: str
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
    finite_ok: bool | None = None
    note: str = ""


WIDERESNET_SHAPES: tuple[ConvShapeSpec, ...] = (
    ConvShapeSpec("wrn_16x32_k3", "wideresnet", 16, 32, 3, 1, 1, 1, 8, 32, 32, "channel_taps", 16 * 9, True),
    ConvShapeSpec("wrn_32x64_k3_s2", "wideresnet", 32, 64, 3, 2, 1, 1, 8, 32, 32, "channel_taps", 32 * 9, True),
    ConvShapeSpec("wrn_64x64_k3", "wideresnet", 64, 64, 3, 1, 1, 1, 8, 16, 16, "channel_taps", 48 * 9, True),
    ConvShapeSpec("wrn_64x128_k1_s2", "wideresnet", 64, 128, 1, 2, 0, 1, 8, 16, 16, "patch", 512, True),
    ConvShapeSpec("wrn_128x128_k3", "wideresnet", 128, 128, 3, 1, 1, 1, 8, 8, 8, "channel_taps", 64 * 9, True),
)

RESNET50_SHAPES: tuple[ConvShapeSpec, ...] = (
    ConvShapeSpec("rn50_64x64_k3", "resnet50", 64, 64, 3, 1, 1, 1, 8, 28, 28, "channel_taps", 64 * 9),
    ConvShapeSpec("rn50_128x128_k3", "resnet50", 128, 128, 3, 1, 1, 1, 8, 14, 14, "channel_taps", 96 * 9),
    ConvShapeSpec("rn50_256x256_k3", "resnet50", 256, 256, 3, 1, 1, 1, 8, 14, 14, "channel_taps", 128 * 9),
    ConvShapeSpec("rn50_512x512_k3", "resnet50", 512, 512, 3, 1, 1, 1, 8, 7, 7, "channel_taps", 192 * 9),
    ConvShapeSpec("rn50_256x512_k1", "resnet50", 256, 512, 1, 1, 0, 1, 8, 14, 14, "patch", 2048),
    ConvShapeSpec("rn50_512x2048_k1", "resnet50", 512, 2048, 1, 1, 0, 1, 4, 7, 7, "patch", 4096),
)

CONVNEXT_STEM_SHAPES: tuple[ConvShapeSpec, ...] = (
    ConvShapeSpec("convnext_rgb_3x96_k4s4", "convnext_stem", 3, 96, 4, 4, 0, 1, 8, 112, 112, "patch", 384),
    ConvShapeSpec("vit_rgb_3x768_k16s16", "convnext_stem", 3, 768, 16, 16, 0, 1, 4, 224, 224, "patch", 3072),
    ConvShapeSpec("convnext_96x96_k5_g4", "convnext_stem", 96, 96, 5, 1, 2, 4, 8, 28, 28, "channel_taps", 24 * 25),
    ConvShapeSpec("convnext_192x768_k1", "convnext_stem", 192, 768, 1, 1, 0, 1, 4, 14, 14, "patch", 2048),
    ConvShapeSpec("convnext_768x192_k1", "convnext_stem", 768, 192, 1, 1, 0, 1, 4, 14, 14, "patch", 2048),
)


# (arm_name, backend_family, plan, opt_kind, use_graph, scope)
# scope: "all", "wideresnet_ch", "pointwise_1x1"
SINGLE_LAYER_ARMS: tuple[tuple[str, str, object | None, str, bool, str], ...] = (
    ("dense_adamw_graph", "dense", None, "adamw", True, "all"),
    ("torch_split_cst_adamw_eager", "split_torch", None, "cst_adamw", False, "all"),
    ("ch_v1_fp32_adamw_graph", "channel", CHANNEL_FOURIER, "adamw", True, "wideresnet_ch"),
    ("ch_v2_fp32_adamw_graph", "channel", CHANNEL_FOURIER_V2_FP32, "adamw", True, "wideresnet_ch"),
    ("ch_v2_tf32_adamw_graph", "channel", CHANNEL_FOURIER_V2_TF32, "adamw", True, "wideresnet_ch"),
    ("ch_v2_bf16_adamw_graph", "channel", CHANNEL_FOURIER_V2_BF16, "adamw", True, "wideresnet_ch"),
    ("sf_sw_fp32_cst_adamw_eager", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, "cst_adamw", False, "all"),
    ("sf_sw_fp32_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, "cst_adamw", True, "all"),
    ("sf_sw_tf32_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32, "cst_adamw", True, "all"),
    ("sf_sw_bf16_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16, "cst_adamw", True, "all"),
    ("sf_sd_fp32_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32, "cst_adamw", True, "all"),
    ("sf_sd_bf16_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_BF16, "cst_adamw", True, "all"),
    ("sf_auto_fp32_cst_rmsprop_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32, "cst_rmsprop", True, "all"),
    ("sf_auto_bf16_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16, "cst_adamw", True, "pointwise_1x1"),
    ("sf_mf_fp32_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32, "cst_adamw", True, "pointwise_1x1"),
    ("sf_mf_bf16_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_BF16, "cst_adamw", True, "pointwise_1x1"),
    ("sf_nufft_fp32_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32, "cst_adamw", True, "pointwise_1x1"),
    ("sf_nufft_bf16_cst_adamw_graph", "split_cuda", SPLIT_FOURIER_CONV2D_CUDA_NUFFT_BF16, "cst_adamw", True, "pointwise_1x1"),
)

# (label, num_tables, channels, a_tap_3x3, atoms_1x1, batch, h, w)
MULTILAYER_CONFIGS: tuple[tuple[str, int, int, int, int, int, int, int], ...] = (
    ("resnet_20tables_128c", 20, 128, 32, 512, 4, 16, 16),
    ("resnet_48tables_128c", 48, 128, 32, 512, 4, 16, 16),
)

# (arm_name, is_dense, plan, opt_kind, opt_only)
MULTILAYER_ARMS: tuple[tuple[str, bool, object | None, str, bool], ...] = (
    ("dense_adamw_opt_only_graph", True, None, "adamw", True),
    ("cst_adamw_opt_only_graph", False, SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, "cst_adamw", True),
    ("cst_rmsprop_opt_only_graph", False, SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, "cst_rmsprop", True),
    ("dense_adamw_full_graph", True, None, "adamw", False),
    ("sf_sw_fp32_cst_adamw_full_graph", False, SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, "cst_adamw", False),
    ("sf_sw_bf16_cst_adamw_full_graph", False, SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16, "cst_adamw", False),
    ("sf_sw_fp32_cst_rmsprop_full_graph", False, SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32, "cst_rmsprop", False),
)


def _rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to(torch.float64)
    r = ref.detach().to(torch.float64)
    return (a - r).norm().item() / max(r.norm().item(), 1e-12)


def _format_tensor(x: torch.Tensor, memory_format: str) -> torch.Tensor:
    if memory_format == "channels_last":
        return x.contiguous(memory_format=torch.channels_last)
    return x.contiguous()


def _all_finite(model: nn.Module, opt: torch.optim.Optimizer, loss: torch.Tensor | None) -> bool:
    if loss is not None and not bool(loss.isfinite().all()):
        return False
    for p in model.parameters():
        if not bool(p.isfinite().all()):
            return False
        for v in opt.state.get(p, {}).values():
            if isinstance(v, torch.Tensor) and not bool(v.isfinite().all()):
                return False
    return True


def _build_split_fourier_conv(
    spec: ConvShapeSpec, *, selector=None, device: str = "cuda", dtype: torch.dtype = torch.float32
) -> CSTConv2d:
    ci_g = spec.ci // spec.groups
    ni = ci_g if spec.atom_layout == "channel_taps" else ci_g * spec.k * spec.k
    atom_init = "balanced" if spec.atoms <= spec.co * ni else "uniform"
    return CSTConv2d(
        charts=(chart_presets.regular_grid(spec.co), chart_presets.regular_grid(ni)),
        in_channels=spec.ci,
        out_channels=spec.co,
        kernel_size=spec.k,
        stride=spec.stride,
        padding=spec.padding,
        groups=spec.groups,
        atoms=spec.atoms,
        kernel=kernels.split_fourier(),
        atom_layout=spec.atom_layout,
        atom_init=atom_init,
        selector=selector,
        device=device,
        dtype=dtype,
    )


def _build_channel_fourier_conv(
    spec: ConvShapeSpec, *, selector=None, device: str = "cuda", dtype: torch.dtype = torch.float32
) -> CSTConv2d:
    grid = chart_presets.regular_grid
    # radius_cell_mass.initialize() requires CPU construction before .to(device).
    layer = CSTConv2d(
        charts=(
            grid(spec.co, geometry="flat_torus"),
            grid(spec.ci, geometry="flat_torus"),
        ),
        in_channels=spec.ci,
        out_channels=spec.co,
        kernel_size=spec.k,
        stride=spec.stride,
        padding=spec.padding,
        groups=1,
        atoms=spec.atoms,
        kernel=kernels.product(
            kernels.cell_mass(ChebyshevSpec(modes=8)),
            coordinates=kernels.rational_radius(radius_max=min(spec.ci, spec.co) // 2),
        ),
        atom_layout="channel_taps",
        selector=selector,
        dtype=dtype,
    )
    with torch.no_grad():
        layer.atoms.p[:, 1].uniform_(0.0, 1.0)
    return layer.to(device=device, dtype=dtype)


# -----------------------------------------------------------------------------
# Chunked Low-VRAM (<= 128 MiB) FP64 Correctness Oracles
# -----------------------------------------------------------------------------


def _oracle_split_fourier_weight_chunked_fp64(
    p64: torch.Tensor, spec: ConvShapeSpec
) -> torch.Tensor:
    """Assemble exact FP64 Conv2d weight [co, ci//g, k, k] using bounded <= 64 MiB chunks."""
    from torchcst._backends.torch.kernels.split_fourier import _axes
    from torchcst.charts import compile_chart

    ci_g = spec.ci // spec.groups
    taps = spec.k * spec.k
    ni = ci_g if spec.atom_layout == "channel_taps" else ci_g * taps
    co_chart = compile_chart(
        chart_presets.regular_grid(spec.co), device=p64.device, dtype=torch.float64
    )
    ci_chart = compile_chart(
        chart_presets.regular_grid(ni), device=p64.device, dtype=torch.float64
    )
    max_dim = max(spec.co, ni)
    # Keep chunk activations <= ~16 MiB in FP64 (chunk * max_dim * 8 bytes)
    chunk = max(32, min(p64.shape[0], (2 * 1024 * 1024) // max(max_dim, 1)))

    def accum_2d(rows: torch.Tensor) -> torch.Tensor:
        w2d = rows.new_zeros((spec.co, ni))
        for a0 in range(0, rows.shape[0], chunk):
            sub = rows[a0 : a0 + chunk]
            out_f, inp_f = _axes(co_chart, ci_chart, sub)
            w2d = w2d + (out_f * sub[:, :1]).T @ inp_f
        return w2d

    if spec.atom_layout == "patch":
        return accum_2d(p64).reshape(spec.co, ci_g, spec.k, spec.k)

    a_tap = p64.shape[0] // taps
    tap_ws = [accum_2d(p64[t * a_tap : (t + 1) * a_tap]) for t in range(taps)]
    return torch.stack(tap_ws, dim=-1).reshape(spec.co, ci_g, spec.k, spec.k)


def _check_split_fourier_correctness(
    spec: ConvShapeSpec, plan, memory_format: str
) -> tuple[float, float, float]:
    """Low-VRAM FP64 parity check (Y, dX, dP) for Split Fourier Conv2d CUDA plans."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(173 + spec.co * 3 + spec.ci)
    reg = get_registry()
    layer = _build_split_fourier_conv(
        spec, selector=FixedSelector(plan, registry=reg), device="cuda"
    )
    # Small check batch keeps peak FP64 oracle VRAM strictly <= 128 MiB even on 8 GB GPUs.
    n_chk = min(spec.batch, 2)
    h_chk = min(spec.h, 32 if spec.k <= 5 else spec.h)
    w_chk = min(spec.w, 32 if spec.k <= 5 else spec.w)
    if spec.k > 5:
        n_chk = 1
        h_chk = min(spec.h, 64)
        w_chk = min(spec.w, 64)
    torch.manual_seed(427 + spec.co + spec.ci)
    x = _format_tensor(
        torch.randn(n_chk, spec.ci, h_chk, w_chk, device="cuda", dtype=torch.float32),
        memory_format,
    ).requires_grad_(True)

    x64 = x.detach().to(torch.float64).requires_grad_(True)
    p64 = layer.atoms.p.detach().to(torch.float64).requires_grad_(True)
    w64 = _oracle_split_fourier_weight_chunked_fp64(p64, spec)
    y64 = F.conv2d(
        x64, w64, stride=spec.stride, padding=spec.padding, groups=spec.groups
    )
    torch.manual_seed(911 + spec.co + spec.ci)
    dy = _format_tensor(torch.randn_like(y64, dtype=torch.float32), memory_format)
    dx64, dp64 = torch.autograd.grad(y64, (x64, p64), dy.to(torch.float64))

    y = layer(x)
    dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)
    res = (_rel_l2(y, y64), _rel_l2(dx, dx64), _rel_l2(dp, dp64))
    del layer, x, x64, p64, w64, y64, dy, dx64, dp64, y, dx, dp
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _check_channel_fourier_correctness(
    spec: ConvShapeSpec, plan, memory_format: str
) -> tuple[float, float, float]:
    """Low-VRAM FP64 parity check for cuda_channel_fourier_conv2d v1/v2 plans."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(273 + spec.co * 3 + spec.ci)
    reg = get_registry()
    ref = _build_channel_fourier_conv(
        spec,
        selector=FixedSelector(TORCH_MATERIALIZED_CONV2D, registry=reg),
        device="cpu",
        dtype=torch.float64,
    )
    layer = _build_channel_fourier_conv(
        spec,
        selector=FixedSelector(plan, registry=reg),
        device="cuda",
        dtype=torch.float32,
    )
    ref.load_state_dict(
        {
            k: (
                v.cpu().double()
                if isinstance(v, torch.Tensor) and v.is_floating_point()
                else (v.cpu() if isinstance(v, torch.Tensor) else v)
            )
            for k, v in layer.state_dict().items()
        }
    )
    n_chk = 1
    h_chk = min(spec.h, 16)
    w_chk = min(spec.w, 16)
    torch.manual_seed(527 + spec.co + spec.ci)
    x_cpu = torch.randn(n_chk, spec.ci, h_chk, w_chk, dtype=torch.float64, requires_grad=True)
    y64 = ref(x_cpu)
    dy_cpu = torch.randn_like(y64)
    dx64, dp64 = torch.autograd.grad(y64, (x_cpu, ref.atoms.p), dy_cpu)

    x = _format_tensor(x_cpu.detach().to(device="cuda", dtype=torch.float32), memory_format).requires_grad_(True)
    dy = _format_tensor(dy_cpu.to(device="cuda", dtype=torch.float32), memory_format)
    y = layer(x)
    dx, dp = torch.autograd.grad(y, (x, layer.atoms.p), dy)
    res = (_rel_l2(y.cpu(), y64), _rel_l2(dx.cpu(), dx64), _rel_l2(dp.cpu(), dp64))
    del ref, layer, x_cpu, y64, dy_cpu, dx64, dp64, x, dy, y, dx, dp
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _arm_enabled(scope: str, spec: ConvShapeSpec) -> bool:
    if scope == "all":
        return True
    if scope == "wideresnet_ch":
        return spec.supports_channel_v12
    if scope == "pointwise_1x1":
        return spec.is_pointwise_1x1
    return False


def _make_optimizer(model: nn.Module, opt_kind: str, *, capturable: bool) -> torch.optim.Optimizer:
    if opt_kind == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=0.01, capturable=capturable, fused=True
        )
    if opt_kind == "cst_adamw":
        return CSTAdamW(
            model.parameters(),
            model=model,
            lr=1e-3,
            movement_penalty=1.0,
            amplitude_weight_decay=0.01,
            transport_first=True,
            capturable=capturable,
        )
    if opt_kind == "cst_rmsprop":
        return CSTRMSprop(
            model.parameters(),
            model=model,
            lr=1e-3,
            movement_penalty=1.0,
            transport_second=True,
            capturable=capturable,
        )
    raise ValueError(f"unknown opt_kind: {opt_kind}")


def _run_single_layer_arm(
    spec: ConvShapeSpec,
    memory_format: str,
    arm_name: str,
    backend_family: str,
    plan,
    opt_kind: str,
    use_graph: bool,
    *,
    warmup: int,
    steps: int,
    check_correctness: bool,
    stream: torch.cuda.Stream,
) -> BenchRow:
    row = BenchRow(
        suite=spec.suite,
        shape=spec.label,
        memory_format=memory_format,
        layout=spec.atom_layout,
        batch=spec.batch,
        atoms=spec.atoms,
        arm=arm_name,
    )
    if backend_family == "channel" and plan is None:
        row.status = "unavailable"
        row.note = "ChannelFourierV2 plan not exported"
        return row

    reg = get_registry()
    try:
        if check_correctness:
            if backend_family == "split_cuda" and plan is not None:
                row.max_rel_l2_y, row.max_rel_l2_dx, row.max_rel_l2_dp = (
                    _check_split_fourier_correctness(spec, plan, memory_format)
                )
            elif backend_family == "channel" and plan is not None:
                row.max_rel_l2_y, row.max_rel_l2_dx, row.max_rel_l2_dp = (
                    _check_channel_fourier_correctness(spec, plan, memory_format)
                )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        with torch.cuda.stream(stream):
            torch.manual_seed(137 + spec.co + spec.ci)
            if backend_family == "dense":
                model: nn.Module = nn.Conv2d(
                    spec.ci,
                    spec.co,
                    spec.k,
                    stride=spec.stride,
                    padding=spec.padding,
                    groups=spec.groups,
                    bias=False,
                    device="cuda",
                )
                if memory_format == "channels_last":
                    model = model.to(memory_format=torch.channels_last)
            elif backend_family == "split_torch":
                torch_plan = (
                    TORCH_CHANNEL_CONV2D
                    if spec.atom_layout == "channel_taps"
                    else TORCH_FACTORED_CONV2D
                )
                model = _build_split_fourier_conv(
                    spec, selector=FixedSelector(torch_plan, registry=reg), device="cuda"
                )
            elif backend_family == "split_cuda":
                model = _build_split_fourier_conv(
                    spec, selector=FixedSelector(plan, registry=reg), device="cuda"
                )
            elif backend_family == "channel":
                model = _build_channel_fourier_conv(
                    spec, selector=FixedSelector(plan, registry=reg), device="cuda"
                )
            else:
                raise ValueError(f"unknown backend_family: {backend_family}")

            opt = _make_optimizer(model, opt_kind, capturable=use_graph)
            torch.manual_seed(427 + spec.co + spec.ci)
            x = _format_tensor(
                torch.randn(spec.batch, spec.ci, spec.h, spec.w, device="cuda"),
                memory_format,
            ).requires_grad_(True)
            with torch.no_grad():
                y_shape = model(x).shape
            target = _format_tensor(torch.randn(y_shape, device="cuda"), memory_format)

            is_channel = backend_family == "channel"
            ch_amp_max = (
                float(model.kernel.spec.parameterization.amplitude_max)
                if is_channel
                else 0.0
            )

            def step_fn(
                m=model,
                o=opt,
                inp=x,
                tgt=target,
                project_channel=is_channel,
                amp_max=ch_amp_max,
            ):
                o.zero_grad(set_to_none=True)
                inp.grad = None
                y = m(inp)
                loss = F.mse_loss(y, tgt)
                loss.backward()
                o.step()
                if project_channel:
                    with torch.no_grad():
                        m.atoms.p[:, 0].clamp_(-amp_max, amp_max)
                        m.atoms.p[:, 1].clamp_(0.0, 1.0)
                return loss

            # Warmup initializes cuDNN workspaces & optimizer states before graph capture.
            last_loss = None
            for _ in range(max(2, warmup if not use_graph else 3)):
                last_loss = step_fn()

            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)

            if use_graph:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    last_loss = step_fn()
                for _ in range(warmup):
                    graph.replay()
                stream.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start_ev.record(stream)
                for _ in range(steps):
                    graph.replay()
                end_ev.record(stream)
            else:
                stream.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start_ev.record(stream)
                for _ in range(steps):
                    last_loss = step_fn()
                end_ev.record(stream)

            stream.synchronize()
            row.ms = start_ev.elapsed_time(end_ev) / max(steps, 1)
            row.peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024**2)
            row.peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024**2)
            row.finite_ok = _all_finite(model, opt, last_loss)
            del model, opt, x, target, last_loss
    except Exception as exc:  # noqa: BLE001
        row.status = "error"
        row.note = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return row


class _ResNetBenchStack(nn.Module):
    """Multi-table ResNet-style Conv2d stack (alternating 3x3 channel_taps and 1x1 patch)."""

    def __init__(
        self,
        num_tables: int,
        channels: int,
        a_tap_3x3: int,
        atoms_1x1: int,
        *,
        is_dense: bool,
        selector=None,
        memory_format: str = "channels_last",
    ):
        super().__init__()
        layers = []
        for idx in range(num_tables):
            is_3x3 = (idx % 2 == 0)
            k = 3 if is_3x3 else 1
            p = 1 if is_3x3 else 0
            if is_dense:
                conv: nn.Module = nn.Conv2d(
                    channels, channels, k, padding=p, bias=False, device="cuda"
                )
                if memory_format == "channels_last":
                    conv = conv.to(memory_format=torch.channels_last)
                layers.append(conv)
            else:
                layout = "channel_taps" if is_3x3 else "patch"
                atoms = a_tap_3x3 * 9 if is_3x3 else atoms_1x1
                spec = ConvShapeSpec(
                    label=f"l{idx}",
                    suite="multilayer",
                    ci=channels,
                    co=channels,
                    k=k,
                    stride=1,
                    padding=p,
                    groups=1,
                    batch=1,
                    h=1,
                    w=1,
                    atom_layout=layout,
                    atoms=atoms,
                )
                layers.append(_build_split_fourier_conv(spec, selector=selector, device="cuda"))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = h + 0.05 * F.silu(layer(h))
        return h


def _run_multilayer_arm(
    label: str,
    num_tables: int,
    channels: int,
    a_tap_3x3: int,
    atoms_1x1: int,
    batch: int,
    h: int,
    w: int,
    memory_format: str,
    arm_name: str,
    is_dense: bool,
    plan,
    opt_kind: str,
    opt_only: bool,
    *,
    warmup: int,
    steps: int,
    stream: torch.cuda.Stream,
) -> BenchRow:
    total_atoms = (num_tables // 2) * (a_tap_3x3 * 9) + (num_tables - num_tables // 2) * atoms_1x1
    row = BenchRow(
        suite="multilayer",
        shape=label,
        memory_format=memory_format,
        layout="mixed_3x3+1x1",
        batch=batch,
        atoms=total_atoms,
        arm=arm_name,
    )
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        reg = get_registry()
        selector = None if plan is None else FixedSelector(plan, registry=reg)

        with torch.cuda.stream(stream):
            torch.manual_seed(777 + num_tables)
            model = _ResNetBenchStack(
                num_tables,
                channels,
                a_tap_3x3,
                atoms_1x1,
                is_dense=is_dense,
                selector=selector,
                memory_format=memory_format,
            )
            opt = _make_optimizer(model, opt_kind, capturable=True)
            x = _format_tensor(
                torch.randn(batch, channels, h, w, device="cuda"), memory_format
            ).requires_grad_(True)
            target = _format_tensor(
                torch.randn(batch, channels, h, w, device="cuda"), memory_format
            )

            if opt_only:
                for p in model.parameters():
                    p.grad = torch.randn_like(p) * 0.01

                def step_fn(o=opt):
                    o.step()
            else:
                def step_fn(m=model, o=opt, inp=x, tgt=target):
                    o.zero_grad(set_to_none=True)
                    inp.grad = None
                    loss = F.mse_loss(m(inp), tgt)
                    loss.backward()
                    o.step()
                    return loss

            last_loss = None
            for _ in range(3):
                last_loss = step_fn()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                last_loss = step_fn()
            for _ in range(warmup):
                graph.replay()
            stream.synchronize()

            torch.cuda.reset_peak_memory_stats()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            start_ev.record(stream)
            for _ in range(steps):
                graph.replay()
            end_ev.record(stream)
            stream.synchronize()

            row.ms = start_ev.elapsed_time(end_ev) / max(steps, 1)
            row.peak_allocated_mib = torch.cuda.max_memory_allocated() / (1024**2)
            row.peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024**2)
            row.finite_ok = _all_finite(model, opt, last_loss)
            del model, opt, x, target, last_loss, graph
    except Exception as exc:  # noqa: BLE001
        row.status = "error"
        row.note = f"{type(exc).__name__}: {exc}"
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return row


def _attach_speedups(rows: list[BenchRow]) -> None:
    grouped: dict[tuple[str, str, str, bool], list[BenchRow]] = {}
    for row in rows:
        is_opt_only = "opt_only" in row.arm
        key = (row.suite, row.shape, row.memory_format, is_opt_only)
        grouped.setdefault(key, []).append(row)

    for group in grouped.values():
        torch_ms = next(
            (r.ms for r in group if r.arm.startswith("torch_split_") and r.ms), None
        )
        dense_ms = next(
            (r.ms for r in group if r.arm.startswith("dense_adamw_") and r.ms), None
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
        "# Conv2d CUDA Benchmark Report (Split Fourier & Channel-Fourier)",
        "",
        f"- **Device**: {env['device']} (SM {env['sm_arch']})",
        f"- **PyTorch**: {env['torch']} | **CUDA**: {env['cuda']} | **Split-Fourier Conv2d Ext CUDART**: {env.get('ext_cudart', '-')}",
        f"- **ChannelFourierV2 available**: {env.get('channel_v2_available', False)}",
        "",
    ]
    for suite_name, title in (
        ("wideresnet", "Suite 1: WideResNet-28-10 Shapes (Split Fourier & Channel-Fourier v1/v2)"),
        ("resnet50", "Suite 2: ResNet-50 Bottleneck Shapes (3x3, 1x1, 512->2048 Fast Path)"),
        ("convnext_stem", "Suite 3: ConvNeXt / ViT Stems, Grouped 5x5, and 192<->768 1x1"),
        ("multilayer", "Suite 4: Multi-Layer ResNet Stacks (20 & 48 Tables, Multi-Tensor Optimizers)"),
    ):
        suite_rows = [r for r in rows if r.suite == suite_name]
        if not suite_rows:
            continue
        lines.extend(
            [
                f"## {title}",
                "",
                "| Shape | Format | Layout | Batch | Atoms | Arm | Status | Step (ms) | vs Torch | vs Dense | Peak Alloc (MiB) | Peak Res (MiB) | Finite | Rel L2 (Y / dX / dP) |",
                "| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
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
                f"| {r.shape} | {r.memory_format} | {r.layout} | {r.batch} | {r.atoms} "
                f"| `{r.arm}` | {r.status} | {_fmt(r.ms, '{:.3f}')} "
                f"| {_fmt(r.speedup_vs_torch, '{:.2f}x')} | {_fmt(r.speedup_vs_dense, '{:.2f}x')} "
                f"| {_fmt(r.peak_allocated_mib, '{:.1f}')} | {_fmt(r.peak_reserved_mib, '{:.1f}')} "
                f"| {fin} | {err} |"
            )
        lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Split Fourier & Channel-Fourier CUDA Conv2d kernels and optimizers."
    )
    parser.add_argument(
        "--suite",
        choices=("all", "wideresnet", "resnet50", "convnext_stem", "multilayer"),
        default="all",
        help="Benchmark suite to run.",
    )
    parser.add_argument(
        "--memory-format",
        choices=("nchw", "channels_last", "both"),
        default="both",
        help="Input memory format(s) to benchmark.",
    )
    parser.add_argument("--steps", type=int, default=80, help="Timed replay/eager steps.")
    parser.add_argument("--warmup", type=int, default=12, help="Warmup steps before timing.")
    parser.add_argument(
        "--arms",
        default="",
        help="Optional comma-separated filter of arm names to execute.",
    )
    parser.add_argument(
        "--shapes",
        default="",
        help="Optional comma-separated filter of shape labels to execute.",
    )
    parser.add_argument(
        "--skip-correctness",
        action="store_true",
        help="Skip chunked FP64 correctness check before timing.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Write JSON results.")
    parser.add_argument("--output-md", type=Path, default=None, help="Write Markdown report.")
    parser.add_argument("--json", action="store_true", help="Print JSON payload to stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required to run conv2d_bench.py")

    # Enforce strict IEEE FP32 globally so fp32_exact plans and baselines never silently use TF32.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cap = torch.cuda.get_device_capability()
    env = {
        "device": torch.cuda.get_device_name(),
        "sm_arch": f"sm_{cap[0]}{cap[1]}",
        "compute_capability": list(cap),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "channel_v2_available": CHANNEL_FOURIER_V2_FP32 is not None,
    }
    try:
        from torchcst._backends.cuda.algorithms.conv2d.split_fourier.executor import (
            get_extension,
        )

        ext_sm, ext_cudart = get_extension().arch_info()
        env["ext_sm_arch"] = ext_sm
        env["ext_cudart"] = ext_cudart
    except Exception as exc:  # noqa: BLE001
        env["ext_load_error"] = str(exc)

    mem_formats = (
        ("nchw", "channels_last")
        if args.memory_format == "both"
        else (args.memory_format,)
    )
    arm_filter = {tok.strip() for tok in args.arms.split(",") if tok.strip()}
    shape_filter = {tok.strip() for tok in args.shapes.split(",") if tok.strip()}

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    rows: list[BenchRow] = []

    single_suites: list[tuple[str, tuple[ConvShapeSpec, ...]]] = [
        ("wideresnet", WIDERESNET_SHAPES),
        ("resnet50", RESNET50_SHAPES),
        ("convnext_stem", CONVNEXT_STEM_SHAPES),
    ]
    for suite_name, specs in single_suites:
        if args.suite not in ("all", suite_name):
            continue
        for spec in specs:
            if shape_filter and spec.label not in shape_filter:
                continue
            for fmt in mem_formats:
                for arm_name, family, plan, opt_kind, use_graph, scope in SINGLE_LAYER_ARMS:
                    if not _arm_enabled(scope, spec):
                        continue
                    if arm_filter and arm_name not in arm_filter:
                        continue
                    row = _run_single_layer_arm(
                        spec,
                        fmt,
                        arm_name,
                        family,
                        plan,
                        opt_kind,
                        use_graph,
                        warmup=args.warmup,
                        steps=args.steps,
                        check_correctness=not args.skip_correctness,
                        stream=stream,
                    )
                    rows.append(row)

    if args.suite in ("all", "multilayer"):
        for (
            label,
            num_tables,
            channels,
            a_tap_3x3,
            atoms_1x1,
            batch,
            h,
            w,
        ) in MULTILAYER_CONFIGS:
            if shape_filter and label not in shape_filter:
                continue
            for fmt in mem_formats:
                for arm_name, is_dense, plan, opt_kind, opt_only in MULTILAYER_ARMS:
                    if arm_filter and arm_name not in arm_filter:
                        continue
                    row = _run_multilayer_arm(
                        label,
                        num_tables,
                        channels,
                        a_tap_3x3,
                        atoms_1x1,
                        batch,
                        h,
                        w,
                        fmt,
                        arm_name,
                        is_dense,
                        plan,
                        opt_kind,
                        opt_only,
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
