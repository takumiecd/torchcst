"""Lazy CUDA extension builder and autograd functions for Split Fourier Conv2d."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from ...linear.split_fourier.algorithm import (
    resolve_exact_mode as _resolve_linear_exact_mode,
)
from ...linear.split_fourier.executor import (
    _nvcc_version,
    _nvidia_wheel_cufft_ldflags,
    _nvidia_wheel_include_paths,
    _select_arch_tag,
    execute_split_fourier_cuda,
)
from ...linear.split_fourier.recipe import SplitFourierCudaRecipe as _LinearRecipe
from .recipe import MODE_TO_ENUM, PRECISION_TO_ENUM

_LARGE_1X1_MIN_WIDTH = 512


def _source_digest(conv2d_dir: Path, linear_dir: Path, arch_tag: str) -> str:
    """Content-hash all .cu and .cuh files across conv2d and linear split_fourier dirs."""
    hasher = hashlib.sha256()
    hasher.update(arch_tag.encode())
    for label, directory in (("conv2d", conv2d_dir), ("linear", linear_dir)):
        files = sorted(
            [*directory.glob("*.cu"), *directory.glob("*.cuh")],
            key=lambda p: p.name,
        )
        for path in files:
            hasher.update(f"{label}/{path.name}".encode())
            hasher.update(b"\0")
            hasher.update(path.read_bytes())
            hasher.update(b"\0")
    return hasher.hexdigest()[:12]


@lru_cache(maxsize=8)
def _load_extension_for_arch(arch_tag: str):
    """Lazily compile and load split_fourier_conv2d_ext.cu for the requested SM arch tag."""
    from torch.utils.cpp_extension import load

    conv2d_dir = Path(__file__).parent
    linear_dir = conv2d_dir.parents[1] / "linear" / "split_fourier"
    source = conv2d_dir / "split_fourier_conv2d_ext.cu"
    digest = _source_digest(conv2d_dir, linear_dir, arch_tag)
    gencode = f"-gencode=arch=compute_{arch_tag},code=sm_{arch_tag}"
    return load(
        name=f"torchcst_split_fourier_conv2d_{digest}_sm{arch_tag}",
        sources=[str(source)],
        extra_include_paths=[
            str(conv2d_dir),
            str(linear_dir),
            *_nvidia_wheel_include_paths(),
        ],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "--ftz=false",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            gencode,
        ],
        extra_ldflags=_nvidia_wheel_cufft_ldflags(),
        verbose=False,
    )


@lru_cache(maxsize=16)
def _extension_for_device(device_index: int):
    capability = torch.cuda.get_device_capability(device_index)
    arch_tag = _select_arch_tag(capability, _nvcc_version())
    return _load_extension_for_arch(arch_tag)


def get_extension(device: torch.device | int | None = None):
    """Return the compiled Split Fourier Conv2d CUDA extension for the active CUDA device."""
    if device is None:
        index = torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        index = (
            torch.cuda.current_device() if device.index is None else int(device.index)
        )
    return _extension_for_device(index)


def _prepare_conv_input(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Preserve channels_last when present; otherwise ensure NCHW contiguous."""
    if x.is_contiguous(memory_format=torch.channels_last):
        return x, True
    if x.is_contiguous():
        return x, False
    return x.contiguous(), False


class _SplitFourierChannelTapsConv2dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        p_taps: torch.Tensor,
        no: int,
        ni: int,
        kh: int,
        kw: int,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
        groups: int,
        mode_enum: int,
        prec_enum: int,
        retain_weight: bool,
        is_channels_last: bool,
    ):
        ext = get_extension(p_taps.device)
        y, maybe_w = ext.channel_taps_conv2d_fwd(
            x,
            p_taps,
            no,
            ni,
            kh,
            kw,
            stride,
            padding,
            dilation,
            groups,
            mode_enum,
            prec_enum,
            retain_weight,
        )
        if retain_weight and maybe_w is not None:
            ctx.save_for_backward(x, p_taps, maybe_w)
            ctx.has_weight = True
        else:
            # Strictly ZERO retained dense W across layers when retain_weight=False.
            ctx.save_for_backward(x, p_taps)
            ctx.has_weight = False
        ctx.no = no
        ctx.ni = ni
        ctx.kh = kh
        ctx.kw = kw
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation
        ctx.groups = groups
        ctx.mode_enum = mode_enum
        ctx.prec_enum = prec_enum
        ctx.is_channels_last = is_channels_last
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        if ctx.has_weight:
            x, p_taps, w = ctx.saved_tensors
        else:
            x, p_taps = ctx.saved_tensors
            w = None
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return (None,) * 14
        if ctx.is_channels_last:
            dy_c = (
                dy
                if dy.is_contiguous(memory_format=torch.channels_last)
                else dy.contiguous(memory_format=torch.channels_last)
            )
        else:
            dy_c = dy if dy.is_contiguous() else dy.contiguous()
        if dy_c.dtype != x.dtype:
            dy_c = dy_c.to(x.dtype)
        ext = get_extension(p_taps.device)
        dx, dp_taps = ext.channel_taps_conv2d_bwd(
            x,
            dy_c,
            p_taps,
            ctx.no,
            ctx.ni,
            ctx.kh,
            ctx.kw,
            ctx.stride,
            ctx.padding,
            ctx.dilation,
            ctx.groups,
            compute_dx,
            compute_dp,
            ctx.mode_enum,
            ctx.prec_enum,
            w,
        )
        return (
            dx,
            dp_taps,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _SplitFourierPatchConv2dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        p: torch.Tensor,
        no: int,
        ci_g: int,
        kh: int,
        kw: int,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
        groups: int,
        mode_enum: int,
        prec_enum: int,
        retain_weight: bool,
        is_channels_last: bool,
    ):
        ext = get_extension(p.device)
        y, maybe_w = ext.patch_conv2d_fwd(
            x,
            p,
            no,
            ci_g,
            kh,
            kw,
            stride,
            padding,
            dilation,
            groups,
            mode_enum,
            prec_enum,
            retain_weight,
        )
        if retain_weight and maybe_w is not None:
            ctx.save_for_backward(x, p, maybe_w)
            ctx.has_weight = True
        else:
            ctx.save_for_backward(x, p)
            ctx.has_weight = False
        ctx.no = no
        ctx.ci_g = ci_g
        ctx.kh = kh
        ctx.kw = kw
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation
        ctx.groups = groups
        ctx.mode_enum = mode_enum
        ctx.prec_enum = prec_enum
        ctx.is_channels_last = is_channels_last
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy: torch.Tensor):
        if ctx.has_weight:
            x, p, w = ctx.saved_tensors
        else:
            x, p = ctx.saved_tensors
            w = None
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return (None,) * 14
        if ctx.is_channels_last:
            dy_c = (
                dy
                if dy.is_contiguous(memory_format=torch.channels_last)
                else dy.contiguous(memory_format=torch.channels_last)
            )
        else:
            dy_c = dy if dy.is_contiguous() else dy.contiguous()
        if dy_c.dtype != x.dtype:
            dy_c = dy_c.to(x.dtype)
        ext = get_extension(p.device)
        dx, dp = ext.patch_conv2d_bwd(
            x,
            dy_c,
            p,
            ctx.no,
            ctx.ci_g,
            ctx.kh,
            ctx.kw,
            ctx.stride,
            ctx.padding,
            ctx.dilation,
            ctx.groups,
            compute_dx,
            compute_dp,
            ctx.mode_enum,
            ctx.prec_enum,
            w,
        )
        return (
            dx,
            dp,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _execute_1x1_pointwise_linear(
    *,
    x: torch.Tensor,
    parameters: torch.Tensor,
    no: int,
    ni: int,
    mode: str,
    precision: str,
    retain_weight: bool,
    workspace_limit_bytes: int | None,
) -> torch.Tensor:
    """Zero-copy channels_last 1x1 conv2d via Split Fourier Linear CUDA backend."""
    x_is_cl = x.is_contiguous(memory_format=torch.channels_last)
    n, _, h, w = x.shape
    x_nhwc = x.permute(0, 2, 3, 1)
    if not x_nhwc.is_contiguous():
        x_nhwc = x_nhwc.contiguous()
    x_2d = x_nhwc.reshape(n * h * w, ni)

    if mode == "auto":
        lin_recipe = _LinearRecipe(
            mode="auto", precision=precision, retain_weight=retain_weight
        )
        lin_mode = _resolve_linear_exact_mode(
            no, ni, n * h * w, lin_recipe, workspace_limit_bytes
        )
    else:
        lin_mode = mode

    y_2d = execute_split_fourier_cuda(
        x=x_2d,
        parameters=parameters,
        out_features=no,
        in_features=ni,
        mode=lin_mode,
        precision=precision,
        retain_weight=retain_weight if lin_mode not in ("matrix_free", "nufft") else False,
    )
    y = y_2d.reshape(n, h, w, no).permute(0, 3, 1, 2)
    return y if x_is_cl else y.contiguous()


def _ordered_channel_taps_parameters(binding, taps: int) -> torch.Tensor:
    """Return [T, A_tap, 5] ordered by stable atom IDs without copying on identity layout."""
    owner = binding.atom_state
    p = owner.parameters_for_execution()
    if taps > 1 and owner.layout_version != 0:
        # Preserve tap ownership across arbitrary AtomState.relayout() permutations.
        p = p.index_select(0, owner._id_to_row)
    return p.contiguous().reshape(taps, -1, p.size(1))


def execute_split_fourier_conv2d_cuda(
    *,
    binding,
    context,
    x: torch.Tensor,
    mode: str,
    precision: str,
    retain_weight: bool = False,
) -> torch.Tensor:
    """Dispatch Split Fourier CUDA Conv2d forward/backward autograd function."""
    kh, kw = context.kernel_size
    no = context.operator.out_features
    ni = context.operator.in_features
    is_pointwise_1x1 = (
        kh == 1
        and kw == 1
        and context.stride == (1, 1)
        and context.padding == (0, 0)
        and context.dilation == (1, 1)
        and context.groups == 1
    )

    if is_pointwise_1x1 and (
        mode in ("matrix_free", "nufft")
        or (
            mode == "auto"
            and max(no, ni) >= _LARGE_1X1_MIN_WIDTH
            and x.is_contiguous(memory_format=torch.channels_last)
        )
    ):
        p = binding.atom_state.parameters_for_execution()
        return _execute_1x1_pointwise_linear(
            x=x,
            parameters=p,
            no=no,
            ni=ni,
            mode=mode,
            precision=precision,
            retain_weight=retain_weight,
            workspace_limit_bytes=context.workspace_limit_bytes,
        )

    x_in, is_cl = _prepare_conv_input(x)
    mode_enum = MODE_TO_ENUM[mode]
    prec_enum = PRECISION_TO_ENUM[precision]

    if context.atom_layout == "channel_taps":
        p_taps = _ordered_channel_taps_parameters(binding, kh * kw)
        return _SplitFourierChannelTapsConv2dFn.apply(
            x_in,
            p_taps,
            no,
            ni,
            kh,
            kw,
            context.stride,
            context.padding,
            context.dilation,
            context.groups,
            mode_enum,
            prec_enum,
            retain_weight,
            is_cl,
        )

    p = binding.atom_state.parameters_for_execution().contiguous()
    ci_g = x_in.shape[1] // context.groups
    return _SplitFourierPatchConv2dFn.apply(
        x_in,
        p,
        no,
        ci_g,
        kh,
        kw,
        context.stride,
        context.padding,
        context.dilation,
        context.groups,
        mode_enum,
        prec_enum,
        retain_weight,
        is_cl,
    )
