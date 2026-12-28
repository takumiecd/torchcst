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


class _SplitFourierPackedGridFn(torch.autograd.Function):
    """Packed half-bin basis path with optional W_hat retention for dX."""

    @staticmethod
    def forward(ctx, x, p, no: int, ni: int, prec_enum: int, retain_weight: bool):
        ext = get_extension(p.device)
        need_dx = bool(ctx.needs_input_grad[0])
        need_dp = bool(ctx.needs_input_grad[1])
        return_weight = bool(retain_weight and need_dx)
        y, x_hat, w_hat, x_scale, w_scale = ext._nufft_packed_fwd(
            x, p, no, ni, prec_enum, return_weight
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
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        p, x_hat, w_hat, x_scale, w_scale = ctx.saved_tensors
        compute_dx = bool(ctx.needs_input_grad[0])
        dy_c = dy.contiguous()
        if dy_c.dtype != ctx.x_dtype:
            dy_c = dy_c.to(ctx.x_dtype)
        dx, dp = get_extension(p.device)._nufft_packed_bwd(
            dy_c, p, *ctx.shape, x_hat, w_hat, compute_dx, x_scale, w_scale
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
