"""Lazy CUDA extension loader and wrappers for fused Split Fourier Adam kernels."""

import hashlib
from functools import lru_cache
from numbers import Real
from pathlib import Path

TRUST_MODE_IDS = {
    "tr_wscale": 0,
    "tr_gain": 1,
    "tr_gain_sq": 2,
}

_UNIT_RATIOS = (1.0, 1.0, 1.0, 1.0, 1.0)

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
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "--ftz=false", "-std=c++17"],
        verbose=False,
    )


def _is_scalar_number(value) -> bool:
    t = type(value)
    if t is float or t is int:
        return True
    if t is bool:
        return False
    return isinstance(value, (int, float, Real)) and not isinstance(value, bool)


def _normalize_field_ratios(field_ratios) -> tuple[float, float, float, float, float]:
    if field_ratios is None:
        return _UNIT_RATIOS
    ratios = tuple(float(x) for x in field_ratios)
    if len(ratios) != 5:
        raise ValueError(f"field_ratios must have 5 entries, got {len(ratios)}")
    return ratios


def _is_single_ratios(value) -> bool:
    return (
        value is None
        or (
            isinstance(value, (tuple, list))
            and len(value) == 5
            and all(_is_scalar_number(x) for x in value)
        )
    )


def _uniform_scalar(value, count: int):
    """Return float if value is a scalar or a length-`count` uniform list, else None."""
    if _is_scalar_number(value):
        return float(value)
    if isinstance(value, list) and len(value) == count:
        first = value[0]
        if _is_scalar_number(first) and value.count(first) == count:
            return float(first)
    return None


def _uniform_ratios(value, count: int):
    """Return 5-tuple if value is uniform across all `count` tables, else None."""
    if value is None:
        return _UNIT_RATIOS
    if _is_single_ratios(value):
        return _normalize_field_ratios(value)
    if isinstance(value, list) and len(value) == count:
        first = value[0]
        if _is_single_ratios(first) and value.count(first) == count:
            return _normalize_field_ratios(first)
    return None


def _as_list(value):
    return value if isinstance(value, list) else list(value)


def _broadcast_float_list(value, count: int, name: str) -> list[float]:
    if _is_scalar_number(value):
        return [float(value)] * count
    if isinstance(value, list) and len(value) == count:
        return value
    items = [float(x) for x in value]
    if len(items) != count:
        raise ValueError(
            f"{name} length {len(items)} does not match table count {count}"
        )
    return items


def _broadcast_int_list(value, count: int, name: str) -> list[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return [int(value)] * count
    if isinstance(value, list) and len(value) == count:
        return value
    items = [int(x) for x in value]
    if len(items) != count:
        raise ValueError(
            f"{name} length {len(items)} does not match table count {count}"
        )
    return items


def _broadcast_ratios_list(
    value, count: int
) -> list[tuple[float, float, float, float, float]]:
    if value is None:
        return [_UNIT_RATIOS] * count
    if _is_single_ratios(value):
        return [_normalize_field_ratios(value)] * count
    if (
        isinstance(value, list)
        and len(value) == count
        and all(type(r) is tuple and len(r) == 5 for r in value)
    ):
        return value
    items = [_normalize_field_ratios(r) for r in value]
    if len(items) != count:
        raise ValueError(
            f"field_ratios_list length {len(items)} does not match table count {count}"
        )
    return items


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


def fused_cst_adam_step(
    p,
    g,
    m,
    v,
    step_tensor,
    *,
    step_val: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    movement_penalty: float,
    amplitude_weight_decay: float,
    n_out: int,
    n_in: int,
    transport_first: bool,
    transport_second: bool,
    field_ratios: tuple[float, float, float, float, float] = _UNIT_RATIOS,
    orthonormal_frame: bool = False,
):
    """Execute one single-pass fused CUDA CSTAdam / CSTAdamW step."""
    _extension().fused_cst_adam_step(
        p,
        g,
        m,
        v,
        step_tensor,
        float(step_val),
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(movement_penalty),
        float(amplitude_weight_decay),
        int(n_out),
        int(n_in),
        bool(transport_first),
        bool(transport_second),
        _normalize_field_ratios(field_ratios),
        bool(orthonormal_frame),
    )


def fused_cst_rmsprop_step(
    p,
    g,
    v,
    step_tensor,
    *,
    step_val: float,
    lr: float,
    alpha: float,
    eps: float,
    movement_penalty: float,
    n_out: int,
    n_in: int,
    transport_second: bool,
    field_ratios: tuple[float, float, float, float, float] = _UNIT_RATIOS,
):
    """Execute one single-pass fused CUDA CSTRMSprop step."""
    _extension().fused_cst_rmsprop_step(
        p,
        g,
        v,
        step_tensor,
        float(step_val),
        float(lr),
        float(alpha),
        float(eps),
        float(movement_penalty),
        int(n_out),
        int(n_in),
        bool(transport_second),
        _normalize_field_ratios(field_ratios),
    )


def fused_cst_adam_foreach_uniform_step(
    ps,
    gs,
    ms,
    vs,
    step_tensors=None,
    *,
    step_val: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    movement_penalty: float,
    amplitude_weight_decay: float,
    n_outs,
    n_ins,
    transport_first: bool,
    transport_second: bool,
    field_ratios: tuple[float, float, float, float, float] = _UNIT_RATIOS,
    orthonormal_frame: bool = False,
):
    """Execute uniform-hyperparam fused CSTAdam/CSTAdamW over up to 64 tables per launch."""
    ps_list = _as_list(ps)
    count = len(ps_list)
    if count == 0:
        return
    gs_list = _as_list(gs)
    ms_list = _as_list(ms)
    vs_list = _as_list(vs)
    steps_list = [None] * count if step_tensors is None else _as_list(step_tensors)
    if not (
        len(gs_list) == count
        and len(ms_list) == count
        and len(vs_list) == count
        and len(steps_list) == count
    ):
        raise ValueError("tensor list lengths must match ps length")
    _extension().fused_cst_adam_foreach_uniform_step(
        ps_list,
        gs_list,
        ms_list,
        vs_list,
        steps_list,
        float(step_val),
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(movement_penalty),
        float(amplitude_weight_decay),
        _broadcast_int_list(n_outs, count, "n_outs"),
        _broadcast_int_list(n_ins, count, "n_ins"),
        bool(transport_first),
        bool(transport_second),
        _normalize_field_ratios(field_ratios),
        bool(orthonormal_frame),
    )


def fused_cst_rmsprop_foreach_uniform_step(
    ps,
    gs,
    vs,
    step_tensors=None,
    *,
    step_val: float,
    lr: float,
    alpha: float,
    eps: float,
    movement_penalty: float,
    n_outs,
    n_ins,
    transport_second: bool,
    field_ratios: tuple[float, float, float, float, float] = _UNIT_RATIOS,
):
    """Execute uniform-hyperparam fused CSTRMSprop over up to 64 tables per single launch."""
    ps_list = _as_list(ps)
    count = len(ps_list)
    if count == 0:
        return
    gs_list = _as_list(gs)
    vs_list = _as_list(vs)
    steps_list = [None] * count if step_tensors is None else _as_list(step_tensors)
    if not (
        len(gs_list) == count and len(vs_list) == count and len(steps_list) == count
    ):
        raise ValueError("tensor list lengths must match ps length")
    _extension().fused_cst_rmsprop_foreach_uniform_step(
        ps_list,
        gs_list,
        vs_list,
        steps_list,
        float(step_val),
        float(lr),
        float(alpha),
        float(eps),
        float(movement_penalty),
        _broadcast_int_list(n_outs, count, "n_outs"),
        _broadcast_int_list(n_ins, count, "n_ins"),
        bool(transport_second),
        _normalize_field_ratios(field_ratios),
    )


def fused_cst_adam_foreach_step(
    ps,
    gs,
    ms,
    vs,
    step_tensors=None,
    *,
    step_vals,
    lrs,
    beta1s,
    beta2s,
    epses,
    movement_penalties,
    amplitude_weight_decays,
    n_outs,
    n_ins,
    transport_first: bool,
    transport_second: bool,
    field_ratios_list=None,
    orthonormal_frame: bool = False,
):
    """Execute fused_cst_adam_step over a list of Split Fourier tables in one C++ call."""
    ps_list = _as_list(ps)
    count = len(ps_list)
    if count == 0:
        return
    gs_list = _as_list(gs)
    ms_list = _as_list(ms)
    vs_list = _as_list(vs)
    steps_list = [None] * count if step_tensors is None else _as_list(step_tensors)
    if not (
        len(gs_list) == count
        and len(ms_list) == count
        and len(vs_list) == count
        and len(steps_list) == count
    ):
        raise ValueError("tensor list lengths must match ps length")

    # Fast zero-vector-marshalling route when hyperparams are uniform scalars or uniform lists.
    u_step = _uniform_scalar(step_vals, count)
    u_lr = _uniform_scalar(lrs, count) if u_step is not None else None
    u_b1 = _uniform_scalar(beta1s, count) if u_lr is not None else None
    u_b2 = _uniform_scalar(beta2s, count) if u_b1 is not None else None
    u_eps = _uniform_scalar(epses, count) if u_b2 is not None else None
    u_pen = _uniform_scalar(movement_penalties, count) if u_eps is not None else None
    u_wd = (
        _uniform_scalar(amplitude_weight_decays, count)
        if u_pen is not None
        else None
    )
    u_ratios = (
        _uniform_ratios(field_ratios_list, count) if u_wd is not None else None
    )
    if u_ratios is not None:
        _extension().fused_cst_adam_foreach_uniform_step(
            ps_list,
            gs_list,
            ms_list,
            vs_list,
            steps_list,
            u_step,
            u_lr,
            u_b1,
            u_b2,
            u_eps,
            u_pen,
            u_wd,
            _broadcast_int_list(n_outs, count, "n_outs"),
            _broadcast_int_list(n_ins, count, "n_ins"),
            bool(transport_first),
            bool(transport_second),
            u_ratios,
            bool(orthonormal_frame),
        )
        return

    _extension().fused_cst_adam_foreach_step(
        ps_list,
        gs_list,
        ms_list,
        vs_list,
        steps_list,
        _broadcast_float_list(step_vals, count, "step_vals"),
        _broadcast_float_list(lrs, count, "lrs"),
        _broadcast_float_list(beta1s, count, "beta1s"),
        _broadcast_float_list(beta2s, count, "beta2s"),
        _broadcast_float_list(epses, count, "epses"),
        _broadcast_float_list(movement_penalties, count, "movement_penalties"),
        _broadcast_float_list(amplitude_weight_decays, count, "amplitude_weight_decays"),
        _broadcast_int_list(n_outs, count, "n_outs"),
        _broadcast_int_list(n_ins, count, "n_ins"),
        bool(transport_first),
        bool(transport_second),
        _broadcast_ratios_list(field_ratios_list, count),
        bool(orthonormal_frame),
    )


def fused_cst_rmsprop_foreach_step(
    ps,
    gs,
    vs,
    step_tensors=None,
    *,
    step_vals,
    lrs,
    alphas,
    epses,
    movement_penalties,
    n_outs,
    n_ins,
    transport_second: bool,
    field_ratios_list=None,
):
    """Execute fused_cst_rmsprop_step over a list of Split Fourier tables in one C++ call."""
    ps_list = _as_list(ps)
    count = len(ps_list)
    if count == 0:
        return
    gs_list = _as_list(gs)
    vs_list = _as_list(vs)
    steps_list = [None] * count if step_tensors is None else _as_list(step_tensors)
    if not (
        len(gs_list) == count and len(vs_list) == count and len(steps_list) == count
    ):
        raise ValueError("tensor list lengths must match ps length")

    # Fast zero-vector-marshalling route when hyperparams are uniform scalars or uniform lists.
    u_step = _uniform_scalar(step_vals, count)
    u_lr = _uniform_scalar(lrs, count) if u_step is not None else None
    u_alpha = _uniform_scalar(alphas, count) if u_lr is not None else None
    u_eps = _uniform_scalar(epses, count) if u_alpha is not None else None
    u_pen = _uniform_scalar(movement_penalties, count) if u_eps is not None else None
    u_ratios = (
        _uniform_ratios(field_ratios_list, count) if u_pen is not None else None
    )
    if u_ratios is not None:
        _extension().fused_cst_rmsprop_foreach_uniform_step(
            ps_list,
            gs_list,
            vs_list,
            steps_list,
            u_step,
            u_lr,
            u_alpha,
            u_eps,
            u_pen,
            _broadcast_int_list(n_outs, count, "n_outs"),
            _broadcast_int_list(n_ins, count, "n_ins"),
            bool(transport_second),
            u_ratios,
        )
        return

    _extension().fused_cst_rmsprop_foreach_step(
        ps_list,
        gs_list,
        vs_list,
        steps_list,
        _broadcast_float_list(step_vals, count, "step_vals"),
        _broadcast_float_list(lrs, count, "lrs"),
        _broadcast_float_list(alphas, count, "alphas"),
        _broadcast_float_list(epses, count, "epses"),
        _broadcast_float_list(movement_penalties, count, "movement_penalties"),
        _broadcast_int_list(n_outs, count, "n_outs"),
        _broadcast_int_list(n_ins, count, "n_ins"),
        bool(transport_second),
        _broadcast_ratios_list(field_ratios_list, count),
    )
