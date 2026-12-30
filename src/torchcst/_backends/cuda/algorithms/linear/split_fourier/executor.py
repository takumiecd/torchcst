"""Lazy CUDA extension builder and autograd functions for Split Fourier Linear."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from .recipe import PRECISION_TO_ENUM


@lru_cache(maxsize=1)
def _nvcc_version() -> tuple[int, int]:
    """Detect active nvcc (major, minor) version, falling back to torch.version.cuda."""
    candidates = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            candidates.append(str(Path(root) / "bin" / "nvcc"))
    try:
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME:
            candidates.append(str(Path(CUDA_HOME) / "bin" / "nvcc"))
    except Exception:
        pass
    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        candidates.append(which_nvcc)

    for nvcc in candidates:
        if not nvcc or not Path(nvcc).exists():
            continue
        try:
            proc = subprocess.run(
                [nvcc, "--version"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            match = re.search(r"release\s+(\d+)\.(\d+)", proc.stdout)
            if match:
                return int(match.group(1)), int(match.group(2))
        except Exception:
            continue

    cuda_str = getattr(torch.version, "cuda", None) or ""
    match = re.match(r"(\d+)\.(\d+)", cuda_str)
    if match:
        return int(match.group(1)), int(match.group(2))
    return (12, 0)


def _select_arch_tag(capability: tuple[int, int], nvcc_ver: tuple[int, int]) -> str:
    """Choose optimal SM target tag (using accelerated 'a' variants on Hopper/Blackwell)."""
    major, minor = capability
    if (major, minor) == (9, 0):
        return "90a" if nvcc_ver >= (12, 0) else "90"
    if (major, minor) == (10, 0):
        if nvcc_ver >= (12, 8):
            return "100a"
        return "90a" if nvcc_ver >= (12, 0) else "89"
    if (major, minor) == (10, 3):
        if nvcc_ver >= (12, 9):
            return "103a"
        if nvcc_ver >= (12, 8):
            return "100a"
        return "90a" if nvcc_ver >= (12, 0) else "89"
    if (major, minor) == (12, 0):
        if nvcc_ver >= (12, 8):
            return "120a"
        return "90a" if nvcc_ver >= (12, 0) else "89"
    if (major, minor) == (12, 1):
        if nvcc_ver >= (12, 9):
            return "121a"
        if nvcc_ver >= (12, 8):
            return "120a"
        return "90a" if nvcc_ver >= (12, 0) else "89"
    return f"{major}{minor}"


def _source_digest(directory: Path, arch_tag: str) -> str:
    """Content-hash all .cu and .cuh files in this directory plus the target arch."""
    hasher = hashlib.sha256()
    hasher.update(arch_tag.encode("utf-8"))
    files = sorted(
        [*directory.glob("*.cu"), *directory.glob("*.cuh")],
        key=lambda p: p.name,
    )
    for path in files:
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()[:12]


_NVIDIA_LIB_WHEELS = (
    "cublas",
    "cufft",
    "curand",
    "cusolver",
    "cusparse",
    "cudnn",
    "nccl",
    "nvtx",
    "nvjitlink",
)


def _nvidia_wheel_include_paths() -> list[str]:
    """Include pip/conda nvidia library wheel headers without shadowing nvcc's own CRT/runtime headers."""
    site_packages = Path(torch.__file__).resolve().parent.parent
    nvidia_dir = site_packages / "nvidia"
    if not nvidia_dir.is_dir():
        return []
    paths = []
    for name in _NVIDIA_LIB_WHEELS:
        inc = nvidia_dir / name / "include"
        if inc.is_dir():
            paths.append(str(inc))
    return paths


def _nvidia_wheel_lib_ldflags(wheel_name: str, lib_name: str) -> list[str]:
    """Resolve a shared CUDA library's link flags across pip wheels, conda, and system CUDA."""
    search_dirs: list[Path] = []
    site_packages = Path(torch.__file__).resolve().parent.parent
    wheel_lib = site_packages / "nvidia" / wheel_name / "lib"
    if wheel_lib.is_dir():
        search_dirs.append(wheel_lib)
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        root = os.environ.get(env_var)
        if root:
            for sub in ("lib64", "lib", "targets/x86_64-linux/lib"):
                cand = Path(root) / sub
                if cand.is_dir():
                    search_dirs.append(cand)
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except ImportError:
        CUDA_HOME = None
    if CUDA_HOME:
        for sub in ("lib64", "lib", "targets/x86_64-linux/lib"):
            cand = Path(CUDA_HOME) / sub
            if cand.is_dir():
                search_dirs.append(cand)

    so_name = f"lib{lib_name}.so"
    for lib_dir in search_dirs:
        if (lib_dir / so_name).is_file():
            return [f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", f"-l{lib_name}"]
        versioned = sorted(
            lib_dir.glob(f"{so_name}.*"), key=lambda p: (len(p.name), p.name)
        )
        if versioned:
            return [
                f"-L{lib_dir}",
                f"-Wl,-rpath,{lib_dir}",
                f"-l:{versioned[0].name}",
            ]
    return [f"-l{lib_name}"]


def _nvidia_wheel_cufft_ldflags() -> list[str]:
    """Resolve libcufft link flags across pip nvidia-cufft wheels, conda, and system CUDA."""
    return _nvidia_wheel_lib_ldflags("cufft", "cufft")


def _nvidia_wheel_cublaslt_ldflags() -> list[str]:
    """Resolve libcublasLt link flags across pip nvidia-cublas wheels, conda, and system CUDA."""
    return _nvidia_wheel_lib_ldflags("cublas", "cublasLt")


@lru_cache(maxsize=8)
def _load_extension_for_arch(arch_tag: str):
    """Lazily compile and load split_fourier_ext.cu for the requested SM arch tag."""
    from torch.utils.cpp_extension import load

    directory = Path(__file__).parent
    source = directory / "split_fourier_ext.cu"
    all_sources = sorted(
        [*directory.glob("*.cu"), *directory.glob("*.cuh")],
        key=lambda p: p.name,
    )
    digest = _source_digest(directory, arch_tag)
    gencode = f"-gencode=arch=compute_{arch_tag},code=sm_{arch_tag}"
    extra_ldflags = []
    source_texts = [
        path.read_text(encoding="utf-8", errors="ignore") for path in all_sources
    ]
    if any("cufft.h" in text for text in source_texts):
        extra_ldflags.extend(_nvidia_wheel_cufft_ldflags())
    if any("cublasLt.h" in text for text in source_texts):
        extra_ldflags.extend(_nvidia_wheel_cublaslt_ldflags())
    return load(
        name=f"torchcst_split_fourier_{digest}_sm{arch_tag}",
        sources=[str(source)],
        extra_include_paths=[str(directory), *_nvidia_wheel_include_paths()],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "--ftz=false",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            gencode,
        ],
        extra_ldflags=extra_ldflags,
        verbose=False,
    )


@lru_cache(maxsize=16)
def _extension_for_device(device_index: int):
    capability = torch.cuda.get_device_capability(device_index)
    arch_tag = _select_arch_tag(capability, _nvcc_version())
    return _load_extension_for_arch(arch_tag)


def get_extension(device: torch.device | int | None = None):
    """Return the compiled Split Fourier CUDA extension for the active CUDA device."""
    if device is None:
        index = torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        index = (
            torch.cuda.current_device() if device.index is None else int(device.index)
        )
    return _extension_for_device(index)


_HAS_CUSTOM_OP = hasattr(getattr(torch, "library", None), "custom_op")


def _packed_weight_dtype(prec_enum: int) -> torch.dtype:
    if prec_enum == 3:
        return torch.float8_e4m3fn
    if prec_enum == 2:
        return torch.bfloat16
    return torch.float32


if _HAS_CUSTOM_OP and not hasattr(
    getattr(torch.ops, "torchcst", None), "split_fourier_packed_fwd"
):

    @torch.library.custom_op("torchcst::split_fourier_packed_fwd", mutates_args=())
    def _split_fourier_packed_fwd_op(
        x: torch.Tensor,
        p: torch.Tensor,
        no: int,
        ni: int,
        prec_enum: int,
        retain_weight: bool,
        need_dx: bool,
        need_dp: bool,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        ext = get_extension(p.device)
        return_weight = bool(retain_weight and need_dx)
        save_x_hat_transposed = bool(prec_enum == 3 and need_dp)
        y, x_hat, w_hat, x_scale, w_scale = ext._nufft_packed_fwd(
            x, p, no, ni, prec_enum, return_weight, save_x_hat_transposed
        )
        w_dtype = _packed_weight_dtype(prec_enum)
        x_hat_out = x_hat if need_dp else x.new_empty((0,), dtype=w_dtype)
        w_hat_out = (
            w_hat
            if (return_weight and w_hat is not None)
            else p.new_empty((0,), dtype=w_dtype)
        )
        x_scale_out = (
            x_scale
            if (need_dp and x_scale is not None)
            else p.new_empty((0,), dtype=torch.float32)
        )
        w_scale_out = (
            w_scale
            if (return_weight and w_scale is not None)
            else p.new_empty((0,), dtype=torch.float32)
        )
        return y, x_hat_out, w_hat_out, x_scale_out, w_scale_out

    @_split_fourier_packed_fwd_op.register_fake
    def _split_fourier_packed_fwd_fake(
        x: torch.Tensor,
        p: torch.Tensor,
        no: int,
        ni: int,
        prec_enum: int,
        retain_weight: bool,
        need_dx: bool,
        need_dp: bool,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        batch = x.shape[0]
        is_fp8 = prec_enum == 3
        w_dtype = _packed_weight_dtype(prec_enum)
        return_weight = bool(retain_weight and need_dx)
        y = x.new_empty((batch, no))
        if need_dp:
            if is_fp8:
                b_pad = ((batch + 15) // 16) * 16
                x_hat = (
                    x.new_empty((ni, b_pad), dtype=torch.float8_e4m3fn)
                    .narrow(1, 0, batch)
                    .t()
                )
                x_scale = p.new_empty((1,), dtype=torch.float32)
            else:
                x_hat = x.new_empty((batch, ni), dtype=w_dtype)
                x_scale = p.new_empty((0,), dtype=torch.float32)
        else:
            x_hat = x.new_empty((0,), dtype=w_dtype)
            x_scale = p.new_empty((0,), dtype=torch.float32)
        if return_weight:
            w_hat = p.new_empty((no, ni), dtype=w_dtype)
            w_scale = (
                p.new_empty((1,), dtype=torch.float32)
                if is_fp8
                else p.new_empty((0,), dtype=torch.float32)
            )
        else:
            w_hat = p.new_empty((0,), dtype=w_dtype)
            w_scale = p.new_empty((0,), dtype=torch.float32)
        return y, x_hat, w_hat, x_scale, w_scale

    @torch.library.custom_op("torchcst::split_fourier_packed_bwd", mutates_args=())
    def _split_fourier_packed_bwd_op(
        dy: torch.Tensor,
        p: torch.Tensor,
        no: int,
        ni: int,
        prec_enum: int,
        x_hat: torch.Tensor,
        w_hat: torch.Tensor,
        compute_dx: bool,
        compute_dp: bool,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        x_hat_transposed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_hat_arg = x_hat if (compute_dp and x_hat.numel() > 0) else None
        w_hat_arg = w_hat if (compute_dx and w_hat.numel() > 0) else None
        x_scale_arg = x_scale if (compute_dp and x_scale.numel() > 0) else None
        w_scale_arg = w_scale if (compute_dx and w_scale.numel() > 0) else None
        dx, dp = get_extension(p.device)._nufft_packed_bwd(
            dy,
            p,
            no,
            ni,
            prec_enum,
            x_hat_arg,
            w_hat_arg,
            compute_dx,
            x_scale_arg,
            w_scale_arg,
            bool(x_hat_transposed and x_hat_arg is not None),
        )
        dx_out = dx if dx is not None else dy.new_empty((0,))
        dp_out = dp if dp is not None else p.new_empty((0,))
        return dx_out, dp_out

    @_split_fourier_packed_bwd_op.register_fake
    def _split_fourier_packed_bwd_fake(
        dy: torch.Tensor,
        p: torch.Tensor,
        no: int,
        ni: int,
        prec_enum: int,
        x_hat: torch.Tensor,
        w_hat: torch.Tensor,
        compute_dx: bool,
        compute_dp: bool,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        x_hat_transposed: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dx = dy.new_empty((dy.shape[0], ni)) if compute_dx else dy.new_empty((0,))
        dp = p.new_empty(p.shape) if compute_dp else p.new_empty((0,))
        return dx, dp

    def _split_fourier_packed_setup_context(ctx, inputs, output):
        x, p, no, ni, prec_enum, _retain_weight, _need_dx, need_dp = inputs
        _y, x_hat, w_hat, x_scale, w_scale = output
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(x_hat, w_hat, x_scale, w_scale)
        ctx.save_for_backward(p, x_hat, w_hat, x_scale, w_scale)
        ctx.no = no
        ctx.ni = ni
        ctx.prec_enum = prec_enum
        ctx.x_dtype = x.dtype
        ctx.x_hat_transposed = bool(prec_enum == 3 and need_dp)

    def _split_fourier_packed_backward(
        ctx, grad_y, _grad_x_hat, _grad_w_hat, _grad_x_scale, _grad_w_scale
    ):
        if grad_y is None:
            return None, None, None, None, None, None, None, None
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return None, None, None, None, None, None, None, None
        p, x_hat, w_hat, x_scale, w_scale = ctx.saved_tensors
        dy_c = grad_y.contiguous()
        if dy_c.dtype != ctx.x_dtype:
            dy_c = dy_c.to(ctx.x_dtype)
        dx, dp = torch.ops.torchcst.split_fourier_packed_bwd(
            dy_c,
            p,
            ctx.no,
            ctx.ni,
            ctx.prec_enum,
            x_hat,
            w_hat,
            compute_dx,
            compute_dp,
            x_scale,
            w_scale,
            ctx.x_hat_transposed,
        )
        return (
            dx if compute_dx else None,
            dp if compute_dp else None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    _split_fourier_packed_fwd_op.register_autograd(
        _split_fourier_packed_backward,
        setup_context=_split_fourier_packed_setup_context,
    )


class _SplitFourierPackedGridFn(torch.autograd.Function):
    """Fallback autograd.Function for PyTorch builds without torch.library.custom_op."""

    @staticmethod
    def forward(ctx, x, p, no: int, ni: int, prec_enum: int, retain_weight: bool):
        ext = get_extension(p.device)
        need_dx = bool(ctx.needs_input_grad[0])
        need_dp = bool(ctx.needs_input_grad[1])
        return_weight = bool(retain_weight and need_dx)
        save_x_hat_transposed = bool(prec_enum == 3 and need_dp)
        y, x_hat, w_hat, x_scale, w_scale = ext._nufft_packed_fwd(
            x, p, no, ni, prec_enum, return_weight, save_x_hat_transposed
        )
        ctx.save_for_backward(
            p,
            x_hat if need_dp else None,
            w_hat if return_weight else None,
            x_scale if need_dp else None,
            w_scale if return_weight else None,
        )
        ctx.shape = (no, ni, prec_enum)
        ctx.x_dtype = x.dtype
        ctx.x_hat_transposed = save_x_hat_transposed
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        p, x_hat, w_hat, x_scale, w_scale = ctx.saved_tensors
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return None, None, None, None, None, None
        dy_c = dy.contiguous()
        if dy_c.dtype != ctx.x_dtype:
            dy_c = dy_c.to(ctx.x_dtype)
        dx, dp = get_extension(p.device)._nufft_packed_bwd(
            dy_c,
            p,
            *ctx.shape,
            x_hat if compute_dp else None,
            w_hat if compute_dx else None,
            compute_dx,
            x_scale if compute_dp else None,
            w_scale if compute_dx else None,
            bool(ctx.x_hat_transposed and compute_dp and x_hat is not None),
        )
        return dx, dp, None, None, None, None


class _SplitFourierWeightFn(torch.autograd.Function):
    """Synthesized spectral weights, with optional retention for dX."""

    @staticmethod
    def forward(ctx, x, p, no: int, ni: int, prec_enum: int, retain_weight: bool, mode: str):
        ext = get_extension(p.device)
        ctx.mode = mode
        if mode == "nufft_weight_compact":
            fwd = ext._nufft_compact_fwd
        elif mode == "nufft_weight":
            fwd = ext.nufft_weight_linear_fwd
        else:
            fwd = ext.spectral_weight_linear_fwd
        if mode != "spectral_weight" and not ctx.needs_input_grad[0]:
            # Only dX uses the synthesized weight. An input without gradients
            # is common in the first layer and when training a frozen prefix.
            retain_weight = False
        y, maybe_w = fwd(x, p, no, ni, prec_enum, retain_weight)
        if retain_weight and maybe_w is not None:
            ctx.save_for_backward(x, p, maybe_w)
            ctx.has_weight = True
        else:
            # Strictly ZERO retained dense W across layers when retain_weight=False.
            ctx.save_for_backward(x, p)
            ctx.has_weight = False
        ctx.no = no
        ctx.ni = ni
        ctx.prec_enum = prec_enum
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        if ctx.has_weight:
            x, p, w = ctx.saved_tensors
        else:
            x, p = ctx.saved_tensors
            w = None
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return (None,) * 7
        dy_c = dy.contiguous()
        if dy_c.dtype != x.dtype:
            dy_c = dy_c.to(x.dtype)
        ext = get_extension(p.device)
        if ctx.mode == "nufft_weight_compact":
            bwd = ext._nufft_compact_bwd
        elif ctx.mode == "nufft_weight":
            bwd = ext.nufft_weight_linear_bwd
        else:
            bwd = ext.spectral_weight_linear_bwd
        dx, dp = bwd(
            x, dy_c, p, ctx.no, ctx.ni, compute_dx, compute_dp, ctx.prec_enum, w
        )
        return dx, dp, None, None, None, None, None


class _SplitFourierSpatialDirectFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, no: int, ni: int, prec_enum: int, retain_weight: bool):
        ext = get_extension(p.device)
        y, maybe_w = ext.spatial_direct_linear_fwd(
            x, p, no, ni, prec_enum, retain_weight
        )
        if retain_weight and maybe_w is not None:
            ctx.save_for_backward(x, p, maybe_w)
            ctx.has_weight = True
        else:
            ctx.save_for_backward(x, p)
            ctx.has_weight = False
        ctx.no = no
        ctx.ni = ni
        ctx.prec_enum = prec_enum
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        if ctx.has_weight:
            x, p, w = ctx.saved_tensors
        else:
            x, p = ctx.saved_tensors
            w = None
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return None, None, None, None, None, None
        dy_c = dy.contiguous()
        if dy_c.dtype != x.dtype:
            dy_c = dy_c.to(x.dtype)
        ext = get_extension(p.device)
        dx, dp = ext.spatial_direct_linear_bwd(
            x, dy_c, p, ctx.no, ctx.ni, compute_dx, compute_dp, ctx.prec_enum, w
        )
        return dx, dp, None, None, None, None


class _SplitFourierMatrixFreeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, no: int, ni: int, prec_enum: int):
        ext = get_extension(p.device)
        y = ext.matrix_free_linear_fwd(x, p, no, ni, prec_enum)
        ctx.save_for_backward(x, p)
        ctx.no = no
        ctx.ni = ni
        ctx.prec_enum = prec_enum
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, p = ctx.saved_tensors
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return None, None, None, None, None
        dy_c = dy.contiguous()
        if dy_c.dtype != x.dtype:
            dy_c = dy_c.to(x.dtype)
        ext = get_extension(p.device)
        dx, dp = ext.matrix_free_linear_bwd(
            x, dy_c, p, ctx.no, ctx.ni, compute_dx, compute_dp, ctx.prec_enum
        )
        return dx, dp, None, None, None


class _SplitFourierNufftFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, no: int, ni: int, prec_enum: int):
        ext = get_extension(p.device)
        y = ext.nufft_linear_fwd(x, p, no, ni, prec_enum)
        ctx.save_for_backward(x, p)
        ctx.no = no
        ctx.ni = ni
        ctx.prec_enum = prec_enum
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, p = ctx.saved_tensors
        compute_dx = bool(ctx.needs_input_grad[0])
        compute_dp = bool(ctx.needs_input_grad[1])
        if not compute_dx and not compute_dp:
            return None, None, None, None, None
        dy_c = dy.contiguous()
        if dy_c.dtype != x.dtype:
            dy_c = dy_c.to(x.dtype)
        ext = get_extension(p.device)
        dx, dp = ext.nufft_linear_bwd(
            x, dy_c, p, ctx.no, ctx.ni, compute_dx, compute_dp, ctx.prec_enum
        )
        return dx, dp, None, None, None


def execute_split_fourier_cuda(
    *,
    x: torch.Tensor,
    parameters: torch.Tensor,
    out_features: int,
    in_features: int,
    mode: str,
    precision: str,
    retain_weight: bool = False,
) -> torch.Tensor:
    """Dispatch Split Fourier CUDA forward/backward autograd function."""
    prec_enum = PRECISION_TO_ENUM[precision]
    x_c = x.contiguous()
    p_c = parameters.contiguous()
    if mode == "nufft_weight_packed":
        if _HAS_CUSTOM_OP:
            grad_enabled = torch.is_grad_enabled()
            need_dx = bool(grad_enabled and x_c.requires_grad)
            need_dp = bool(grad_enabled and p_c.requires_grad)
            return torch.ops.torchcst.split_fourier_packed_fwd(
                x_c,
                p_c,
                out_features,
                in_features,
                prec_enum,
                retain_weight,
                need_dx,
                need_dp,
            )[0]
        return _SplitFourierPackedGridFn.apply(
            x_c, p_c, out_features, in_features, prec_enum, retain_weight
        )
    if mode in ("spectral_weight", "nufft_weight", "nufft_weight_compact"):
        return _SplitFourierWeightFn.apply(
            x_c, p_c, out_features, in_features, prec_enum, retain_weight, mode
        )
    if mode == "spatial_direct":
        return _SplitFourierSpatialDirectFn.apply(
            x_c, p_c, out_features, in_features, prec_enum, retain_weight
        )
    if mode == "matrix_free":
        return _SplitFourierMatrixFreeFn.apply(
            x_c, p_c, out_features, in_features, prec_enum
        )
    if mode == "nufft":
        return _SplitFourierNufftFn.apply(
            x_c, p_c, out_features, in_features, prec_enum
        )
    raise ValueError(f"unsupported resolved split_fourier mode: {mode!r}")
