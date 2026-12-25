"""Lazy CUDA extension loader and wrappers for fused Split Fourier Adam kernels."""

import hashlib
from functools import lru_cache
from pathlib import Path

TRUST_MODE_IDS = {
    "tr_wscale": 0,
    "tr_gain": 1,
    "tr_gain_sq": 2,
}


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
    import torch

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


@lru_cache(maxsize=1)
def _extension():
    """Compile fused_split_fourier_adam.cu lazily with content-hash caching."""
    from torch.utils.cpp_extension import load

    directory = Path(__file__).parent
    source = directory / "fused_split_fourier_adam.cu"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    return load(
        name=f"torchcst_split_fourier_update_{digest}",
        sources=[str(source)],
        extra_include_paths=_nvidia_wheel_include_paths(),
        extra_cflags=["-O2"],
        extra_cuda_cflags=["-O2", "--ftz=false"],
        verbose=False,
    )


def fused_power_pair_step(
    q,
    k,
    gq,
    gk,
    mq,
    mk,
    vq,
    vk,
    step_q,
    step_k,
    scratch,
    *,
    lr,
    beta1,
    beta2,
    eps,
    width_n,
):
    """Execute one fused 2-pass CUDA Power-corrected Adam step for a Q/K pair."""
    _extension().fused_power_pair_step(
        q,
        k,
        gq,
        gk,
        mq,
        mk,
        vq,
        vk,
        step_q,
        step_k,
        scratch,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        int(width_n),
    )


def fused_current_pair_step(
    q,
    k,
    gq,
    gk,
    mq,
    mk,
    vq,
    vk,
    step_q,
    step_k,
    scratch,
    *,
    lr,
    beta1,
    beta2,
    eps,
):
    """Execute one fused 2-pass CUDA Current-direction Adam step for a Q/K pair."""
    _extension().fused_current_pair_step(
        q,
        k,
        gq,
        gk,
        mq,
        mk,
        vq,
        vk,
        step_q,
        step_k,
        scratch,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
    )


def fused_lambda_reg_step(
    p,
    g,
    m,
    v,
    step,
    *,
    lr,
    beta1,
    beta2,
    eps,
    lam,
    n_out,
    n_in,
):
    """Execute one fused 1-pass CUDA lambda-regularized Adam step for one layer."""
    _extension().fused_lambda_reg_step(
        p,
        g,
        m,
        v,
        step,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(lam),
        int(n_out),
        int(n_in),
    )


def fused_trust_region_step(
    p,
    g,
    m,
    v,
    step,
    scratch,
    *,
    lr,
    beta1,
    beta2,
    eps,
    n_out,
    n_in,
    mode,
):
    """Execute one fused 2-pass CUDA trust-region Adam step for one layer."""
    if mode not in TRUST_MODE_IDS:
        raise ValueError(f"unsupported trust-region mode: {mode!r}")
    _extension().fused_trust_region_step(
        p,
        g,
        m,
        v,
        step,
        scratch,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        int(n_out),
        int(n_in),
        TRUST_MODE_IDS[mode],
    )
