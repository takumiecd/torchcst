"""Shared coordinate math for native and wrapped optimizer lifecycles.

These routines neither invoke an optimizer.step() nor install hooks. They project
and snapshot active atoms before a proposal, then retract and transport afterward.
"""

import math
from dataclasses import dataclass

import torch

from torchcst.nn import CSTModule

from . import _group_validation
from ._field_lrs import apply as _apply_field_lrs
from ._field_lrs import proposal_ratios as _proposal_ratios
from ._fourier_options import validate_group as _validate_fourier_group
from .state import OptimizerStateAdapter

_UNIT_FIELD_RATIOS = (1.0, 1.0, 1.0, 1.0, 1.0)
_ALLOWED_ADAM_KEYS = frozenset(("exp_avg",))
_ALLOWED_RMSPROP_KEYS = frozenset(("momentum_buffer", "grad_avg"))
_EXPECTED_ADAM_STATE_KEYS = frozenset(("step", "exp_avg", "exp_avg_sq"))
_EXPECTED_RMSPROP_STATE_KEYS = frozenset(("step", "square_avg"))
_VALID_STEP_DTYPES = (torch.float32, torch.float64, torch.int64)
_SCALAR_SHAPE = torch.Size(())


def _dict_version_fn():
    try:
        from torch._C._dynamo.guards import dict_version
    except (ImportError, AttributeError):
        return None
    return dict_version


@dataclass
class _PreparedAtomStep:
    site: CSTModule
    point: torch.Tensor
    previous: torch.Tensor | None
    step_size: float
    amplitude_weight_decay: float
    plan: object
    program: object = None
    inputs: object = None
    field_ratios: tuple = ()
    fourier_group: dict | None = None
    previous_rms: torch.Tensor | None = None
    fourier_skip_retraction: bool = False
    fourier_passthrough: bool = False


@dataclass
class _PreparedFusedFourierStep:
    site: CSTModule
    point: torch.Tensor
    grad: torch.Tensor
    lr: float
    eps: float
    widths: tuple[int, int]
    field_ratios: tuple[float, float, float, float, float]
    amplitude_weight_decay: float
    capturable: bool
    fused: bool
    is_rmsprop: bool
    beta1: float = 0.0
    beta2: float = 0.0
    alpha: float = 0.0
    use_torch_reference: bool = False


def _collapse_uniform(values):
    first = values[0]
    for value in values[1:]:
        if value != first:
            return values
    return first


def _collapse_field_ratios(ratios_list):
    first = ratios_list[0]
    for value in ratios_list[1:]:
        if value != first:
            return ratios_list
    return None if first == _UNIT_FIELD_RATIOS else first


def _dtensor_types():
    try:
        from torch.distributed.tensor import DTensor, Replicate, Shard
    except ImportError:
        return None, None, None
    return DTensor, Replicate, Shard


def _is_row_sharded_dtensor(tensor) -> bool:
    if (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and not hasattr(tensor, "placements")
    ):
        return False
    if not (hasattr(tensor, "placements") and hasattr(tensor, "device_mesh")):
        return False
    DTensor, Replicate, Shard = _dtensor_types()
    if DTensor is None or not isinstance(tensor, DTensor):
        return False
    has_shard0 = False
    for placement in tensor.placements:
        if isinstance(placement, Shard):
            if placement.dim != 0:
                return False
            has_shard0 = True
        elif not isinstance(placement, Replicate):
            return False
    return has_shard0


def _matching_dtensor_spec(ref, other) -> bool:
    DTensor, _, _ = _dtensor_types()
    if DTensor is None or not isinstance(other, DTensor):
        return False
    return other.device_mesh == ref.device_mesh and other.placements == ref.placements


def _unwrap_shard0_local_tensors(p, g, m, v, *, is_rmsprop: bool):
    if not _is_row_sharded_dtensor(p):
        return p, g, m, v
    if not _matching_dtensor_spec(p, g):
        raise ValueError(
            "Shard(0) DTensor gradient must match parameter device_mesh and placements"
        )
    if v is not None and not _matching_dtensor_spec(p, v):
        raise ValueError(
            "Shard(0) DTensor second moment must match parameter device_mesh and placements"
        )
    if not is_rmsprop and m is not None and not _matching_dtensor_spec(p, m):
        raise ValueError(
            "Shard(0) DTensor first moment must match parameter device_mesh and placements"
        )
    p_local = p.to_local()
    g_local = g.to_local()
    m_local = None if m is None else m.to_local()
    v_local = None if v is None else v.to_local()
    if p_local.ndim != 2 or p_local.shape[1] != 5:
        raise ValueError(
            "Shard(0) DTensor local atom shard must have shape [A_local, 5]"
        )
    return p_local, g_local, m_local, v_local


def _group_static_items(group) -> frozenset:
    return frozenset(
        (key, type(value), value)
        for key, value in group.items()
        if key not in ("lr", "amplitude_weight_decay", "params", "field_lrs")
    )


def _group_values_immutable(group, *, is_rmsprop: bool) -> bool:
    for key in (
        "lr",
        "eps",
        "weight_decay",
        "amplitude_weight_decay",
        "alpha",
        "momentum",
    ):
        if key in group and type(group[key]) not in (int, float):
            return False
    for key in (
        "capturable",
        "fused",
        "amsgrad",
        "maximize",
        "centered",
        "differentiable",
    ):
        if key in group and type(group[key]) not in (bool, type(None)):
            return False
    if not is_rmsprop:
        betas = group.get("betas")
        if (
            type(betas) is not tuple
            or len(betas) != 2
            or type(betas[0]) not in (int, float)
            or type(betas[1]) not in (int, float)
        ):
            return False
    for key, value in group.items():
        if key in ("lr", "amplitude_weight_decay", "params", "field_lrs"):
            continue
        if type(value) in (int, float, bool, str, type(None)):
            continue
        if type(value) is tuple and all(
            type(elem) in (int, float, bool, str, type(None)) for elem in value
        ):
            continue
        return False
    return True


class _FusedFourierFastCache:
    """Cached per-table metadata for zero-overhead eager fused Split Fourier steps.

    Structural topology validation is decoupled from live ``lr`` and
    ``amplitude_weight_decay`` scalar reads so LR schedulers hit the cache on
    every step without rebuilding. Invalidated automatically whenever structural
    topology, non-scalar group options, state dict versions, or tensor metadata
    change. Dropped on serialization.
    """

    def __init__(
        self,
        *,
        gv,
        dv,
        optimizer,
        param_groups,
        is_rmsprop: bool,
        all_params_fused: bool,
        group_records,
        item_group_indices,
        field_lr_checks,
        items,
        table_checks,
        p_list,
        m_list,
        v_list,
        step_tensors,
        all_cuda_steps: bool,
        all_cpu_steps: bool,
        cpu_steps,
        mixed_steps,
        lrs,
        beta1s,
        beta2s,
        alphas,
        epses,
        amp_decays,
        n_outs,
        n_ins,
        field_ratios_arg,
        penalty: float,
        transport_first: bool,
        transport_second: bool,
        orthonormal_frame: bool,
        executor_mod,
    ):
        self.valid = True
        self.gv = gv
        self.dv = dv
        self.state = optimizer.state
        self.state_adapter = optimizer.state_adapter
        self.options = optimizer._fourier_options
        self.fourier_widths = optimizer._fourier_widths
        self.bound_parameters = optimizer._bound_parameters
        self.param_groups = param_groups
        self.is_rmsprop = is_rmsprop
        self.all_params_fused = all_params_fused
        # Each entry: [group, saved_dv, static_items, has_amp_wd, saved_field_lrs, field_lr_ref, live_lr, live_wd]
        self.group_records = group_records
        self.item_group_indices = item_group_indices
        self.field_lr_checks = field_lr_checks
        self.items = items
        self.count = len(items)
        self.fused_point_ids = frozenset(id(p) for p in p_list)
        self.table_checks = table_checks
        self.p_list = p_list
        self.m_list = m_list
        self.v_list = v_list
        self.step_tensors = step_tensors
        self.all_cuda_steps = all_cuda_steps
        self.all_cpu_steps = all_cpu_steps
        self.cpu_steps = cpu_steps
        self.mixed_steps = mixed_steps
        self.lrs = lrs
        self.beta1s = beta1s
        self.beta2s = beta2s
        self.alphas = alphas
        self.epses = epses
        self.amp_decays = amp_decays
        self.n_outs = n_outs
        self.n_ins = n_ins
        self.field_ratios_arg = field_ratios_arg
        self.penalty = penalty
        self.transport_first = transport_first
        self.transport_second = transport_second
        self.orthonormal_frame = orthonormal_frame
        self.executor_mod = executor_mod
        self.pending_grads = None
        self.pending_token = None

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.valid = False
        self.pending_grads = None
        self.pending_token = None

    def _refresh_live_scalars(self) -> bool:
        dv = self.dv
        is_rmsprop = self.is_rmsprop
        any_changed = False
        for rec in self.group_records:
            group = rec[0]
            cur_ver = dv(group)
            if cur_ver == rec[1]:
                continue
            any_changed = True
            static_items = rec[2]
            has_amp_wd = rec[3]
            saved_field_lrs = rec[4]
            field_lr_ref = rec[5]
            if (
                "params" not in group
                or ("amplitude_weight_decay" in group) != has_amp_wd
                or ("field_lrs" in group) != (saved_field_lrs is not None)
                or (
                    saved_field_lrs is not None
                    and group.get("field_lrs") != saved_field_lrs
                )
            ):
                return False
            # Verify all keys other than live lr / amplitude_weight_decay are unchanged.
            matched = 0
            for key, value in group.items():
                if key in ("lr", "amplitude_weight_decay", "params", "field_lrs"):
                    continue
                if (key, type(value), value) not in static_items:
                    return False
                matched += 1
            if matched != len(static_items):
                return False
            lr = group.get("lr")
            if type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0:
                return False
            wd = group.get("amplitude_weight_decay", 0.0)
            if type(wd) not in (int, float) or not math.isfinite(wd) or wd < 0:
                return False
            if has_amp_wd:
                if is_rmsprop and wd != 0:
                    return False
                if lr * wd > 1:
                    return False
            if saved_field_lrs:
                if (
                    type(field_lr_ref) not in (int, float)
                    or not math.isfinite(field_lr_ref)
                    or field_lr_ref <= 0
                ):
                    return False
                for rate in saved_field_lrs.values():
                    if not math.isfinite((rate / field_lr_ref) * lr):
                        return False
            rec[1] = cur_ver
            rec[6] = float(lr)
            rec[7] = float(wd)

        if any_changed:
            records = self.group_records
            if self.count == 1:
                rec = records[self.item_group_indices[0]]
                self.lrs = rec[6]
                if not is_rmsprop:
                    self.amp_decays = rec[7]
            else:
                self.lrs = _collapse_uniform(
                    [records[gi][6] for gi in self.item_group_indices]
                )
                if not is_rmsprop:
                    self.amp_decays = _collapse_uniform(
                        [records[gi][7] for gi in self.item_group_indices]
                    )
        return True

    def try_collect_grads(self, optimizer, param_groups, *, is_rmsprop: bool):
        if (
            not self.valid
            or self.is_rmsprop is not is_rmsprop
            or optimizer.check_finite is not False
            or optimizer.state is not self.state
            or optimizer.state_adapter is not self.state_adapter
            or optimizer._fourier_options is not self.options
            or optimizer._fourier_widths is not self.fourier_widths
            or optimizer._bound_parameters is not self.bound_parameters
            or len(self.bound_parameters) != self.count
            or not self.gv.structural_current(optimizer, param_groups)
        ):
            return None
        field_lr_checks = self.field_lr_checks
        if field_lr_checks:
            for group, saved_fields in field_lr_checks:
                if group.get("field_lrs") != saved_fields:
                    return None
        if not self._refresh_live_scalars():
            return None
        dv = self.dv
        strided = torch.strided
        scalar_shape = _SCALAR_SHAPE
        g_list = []
        append = g_list.append
        if is_rmsprop:
            for (
                p,
                shape,
                dtype,
                device,
                st,
                st_ver,
                v,
                step,
                step_device,
                step_dtype,
            ) in self.table_checks:
                g = p.grad
                if (
                    g is None
                    or g.layout is not strided
                    or g.dtype is not dtype
                    or g.device != device
                    or g.shape != shape
                    or not p.is_contiguous()
                    or p.shape != shape
                    or p.dtype is not dtype
                    or p.device != device
                    or dv(st) != st_ver
                    or step.shape != scalar_shape
                    or step.device != step_device
                    or step.dtype is not step_dtype
                    or not v.is_contiguous()
                    or v.shape != shape
                    or v.dtype is not dtype
                    or v.device != device
                ):
                    return None
                append(g if g.is_contiguous() else g.contiguous())
        else:
            for (
                p,
                shape,
                dtype,
                device,
                st,
                st_ver,
                m,
                v,
                step,
                step_device,
                step_dtype,
            ) in self.table_checks:
                g = p.grad
                if (
                    g is None
                    or g.layout is not strided
                    or g.dtype is not dtype
                    or g.device != device
                    or g.shape != shape
                    or not p.is_contiguous()
                    or p.shape != shape
                    or p.dtype is not dtype
                    or p.device != device
                    or dv(st) != st_ver
                    or step.shape != scalar_shape
                    or step.device != step_device
                    or step.dtype is not step_dtype
                    or not m.is_contiguous()
                    or m.shape != shape
                    or m.dtype is not dtype
                    or m.device != device
                    or not v.is_contiguous()
                    or v.shape != shape
                    or v.dtype is not dtype
                    or v.device != device
                ):
                    return None
                append(g if g.is_contiguous() else g.contiguous())
        return g_list

    def execute(self, g_list) -> None:
        if self.all_cuda_steps:
            step_vals = 0.0
        elif self.all_cpu_steps:
            cpu_steps = self.cpu_steps
            if self.count == 1:
                step = cpu_steps[0]
                step.add_(1)
                step_vals = float(step.item())
            else:
                torch._foreach_add_(cpu_steps, 1)
                first_val = float(cpu_steps[0].item())
                if all(s.item() == first_val for s in cpu_steps[1:]):
                    step_vals = first_val
                else:
                    step_vals = [float(s.item()) for s in cpu_steps]
        else:
            step_vals = []
            for is_cuda, step in self.mixed_steps:
                if is_cuda:
                    step_vals.append(0.0)
                else:
                    step.add_(1)
                    step_vals.append(float(step.item()))

        ex = self.executor_mod
        if self.count == 1:
            ratios = self.field_ratios_arg or _UNIT_FIELD_RATIOS
            st_arg = None if self.step_tensors is None else self.step_tensors[0]
            sv = step_vals if type(step_vals) is float else step_vals[0]
            if self.is_rmsprop:
                ex.fused_cst_rmsprop_step(
                    self.p_list[0],
                    g_list[0],
                    self.v_list[0],
                    st_arg,
                    step_val=sv,
                    lr=self.lrs,
                    alpha=self.alphas,
                    eps=self.epses,
                    movement_penalty=self.penalty,
                    n_out=self.n_outs,
                    n_in=self.n_ins,
                    transport_second=self.transport_second,
                    field_ratios=ratios,
                )
            else:
                ex.fused_cst_adam_step(
                    self.p_list[0],
                    g_list[0],
                    self.m_list[0],
                    self.v_list[0],
                    st_arg,
                    step_val=sv,
                    lr=self.lrs,
                    beta1=self.beta1s,
                    beta2=self.beta2s,
                    eps=self.epses,
                    movement_penalty=self.penalty,
                    amplitude_weight_decay=self.amp_decays,
                    n_out=self.n_outs,
                    n_in=self.n_ins,
                    transport_first=self.transport_first,
                    transport_second=self.transport_second,
                    field_ratios=ratios,
                    orthonormal_frame=self.orthonormal_frame,
                )
            return

        if self.is_rmsprop:
            ex.fused_cst_rmsprop_foreach_step(
                self.p_list,
                g_list,
                self.v_list,
                self.step_tensors,
                step_vals=step_vals,
                lrs=self.lrs,
                alphas=self.alphas,
                epses=self.epses,
                movement_penalties=self.penalty,
                n_outs=self.n_outs,
                n_ins=self.n_ins,
                transport_second=self.transport_second,
                field_ratios_list=self.field_ratios_arg,
            )
        else:
            ex.fused_cst_adam_foreach_step(
                self.p_list,
                g_list,
                self.m_list,
                self.v_list,
                self.step_tensors,
                step_vals=step_vals,
                lrs=self.lrs,
                beta1s=self.beta1s,
                beta2s=self.beta2s,
                epses=self.epses,
                movement_penalties=self.penalty,
                amplitude_weight_decays=self.amp_decays,
                n_outs=self.n_outs,
                n_ins=self.n_ins,
                transport_first=self.transport_first,
                transport_second=self.transport_second,
                field_ratios_list=self.field_ratios_arg,
                orthonormal_frame=self.orthonormal_frame,
            )


def _maybe_build_fused_fourier_cache(
    optimizer,
    fused_steps,
    *,
    is_rmsprop: bool,
    executor_mod,
) -> None:
    if (
        optimizer.check_finite is not False
        or not fused_steps
        or len(fused_steps) != len(optimizer._bound_parameters)
    ):
        return
    dv = _dict_version_fn()
    if dv is None:
        return
    param_groups = optimizer.param_groups
    if optimizer.__dict__.get("_fused_fourier_cache_skip_groups") == id(param_groups):
        return
    gv = optimizer.__dict__.get("_group_validation")
    if gv is None or not gv.structural_current(optimizer, param_groups):
        mapping = {id(p): group for group in param_groups for p in group["params"]}
        gv = _group_validation.prepare(optimizer, param_groups, mapping)
        if gv is None or not gv.structural_current(optimizer, param_groups):
            optimizer.__dict__["_fused_fourier_cache_skip_groups"] = id(param_groups)
            return
        optimizer.__dict__["_group_validation"] = gv

    seen_group_ids = {}
    group_records = []
    param_to_group_idx = {}
    field_lr_checks = []
    total_params = 0
    for group in param_groups:
        total_params += len(group["params"])
        gid = id(group)
        gidx = seen_group_ids.get(gid)
        if gidx is None:
            if not _group_values_immutable(group, is_rmsprop=is_rmsprop):
                return
            gidx = len(group_records)
            seen_group_ids[gid] = gidx
            saved_fields = dict(group["field_lrs"]) if "field_lrs" in group else None
            if saved_fields is not None:
                field_lr_checks.append((group, saved_fields))
            group_records.append(
                [
                    group,
                    dv(group),
                    _group_static_items(group),
                    "amplitude_weight_decay" in group,
                    saved_fields,
                    group.get("_cst_field_lr_reference"),
                    float(group["lr"]),
                    float(group.get("amplitude_weight_decay", 0.0)),
                ]
            )
        for p in group["params"]:
            param_to_group_idx[id(p)] = gidx

    state = optimizer.state
    table_checks = []
    item_group_indices = []
    p_list = []
    m_list = None if is_rmsprop else []
    v_list = []
    step_tensors_raw = []
    cpu_steps = []
    mixed_steps = []
    lrs = []
    beta1s = []
    beta2s = []
    alphas = []
    epses = []
    amp_decays = []
    n_outs = []
    n_ins = []
    ratios_list = []
    any_cuda_step = False
    any_cpu_step = False

    for item in fused_steps:
        p = item.point
        if (
            _is_row_sharded_dtensor(p)
            or not p.is_cuda
            or not p.is_contiguous()
        ):
            return
        gidx = param_to_group_idx.get(id(p))
        if gidx is None:
            return
        item_group_indices.append(gidx)
        st = state.get(p)
        if not st:
            return
        step = st.get("step")
        if (
            not isinstance(step, torch.Tensor)
            or step.ndim != 0
            or step.numel() != 1
        ):
            return
        step_is_cuda = step.is_cuda
        if step_is_cuda:
            any_cuda_step = True
            step_tensors_raw.append(step)
            mixed_steps.append((True, step))
        else:
            any_cpu_step = True
            step_tensors_raw.append(None)
            cpu_steps.append(step)
            mixed_steps.append((False, step))

        p_list.append(p)
        lrs.append(item.lr)
        epses.append(item.eps)
        n_outs.append(item.widths[0])
        n_ins.append(item.widths[1])
        ratios_list.append(item.field_ratios)

        if is_rmsprop:
            v = st.get("square_avg")
            if v is None or not v.is_contiguous():
                return
            v_list.append(v)
            alphas.append(item.alpha)
            table_checks.append(
                (
                    p,
                    p.shape,
                    p.dtype,
                    p.device,
                    st,
                    dv(st),
                    v,
                    step,
                    step.device,
                    step.dtype,
                )
            )
        else:
            m = st.get("exp_avg")
            v = st.get("exp_avg_sq")
            if m is None or v is None or not m.is_contiguous() or not v.is_contiguous():
                return
            m_list.append(m)
            v_list.append(v)
            beta1s.append(item.beta1)
            beta2s.append(item.beta2)
            amp_decays.append(item.amplitude_weight_decay)
            table_checks.append(
                (
                    p,
                    p.shape,
                    p.dtype,
                    p.device,
                    st,
                    dv(st),
                    m,
                    v,
                    step,
                    step.device,
                    step.dtype,
                )
            )

    options = optimizer._fourier_options
    count = len(fused_steps)
    cache = _FusedFourierFastCache(
        gv=gv,
        dv=dv,
        optimizer=optimizer,
        param_groups=param_groups,
        is_rmsprop=is_rmsprop,
        all_params_fused=(total_params == count),
        group_records=tuple(group_records),
        item_group_indices=tuple(item_group_indices),
        field_lr_checks=tuple(field_lr_checks),
        items=tuple(fused_steps),
        table_checks=tuple(table_checks),
        p_list=p_list,
        m_list=m_list,
        v_list=v_list,
        step_tensors=step_tensors_raw if any_cuda_step else None,
        all_cuda_steps=(any_cuda_step and not any_cpu_step),
        all_cpu_steps=(any_cpu_step and not any_cuda_step),
        cpu_steps=cpu_steps,
        mixed_steps=tuple(mixed_steps),
        lrs=lrs[0] if count == 1 else _collapse_uniform(lrs),
        beta1s=(
            0.0 if is_rmsprop else (beta1s[0] if count == 1 else _collapse_uniform(beta1s))
        ),
        beta2s=(
            0.0 if is_rmsprop else (beta2s[0] if count == 1 else _collapse_uniform(beta2s))
        ),
        alphas=(
            (alphas[0] if count == 1 else _collapse_uniform(alphas))
            if is_rmsprop
            else 0.0
        ),
        epses=epses[0] if count == 1 else _collapse_uniform(epses),
        amp_decays=(
            0.0
            if is_rmsprop
            else (amp_decays[0] if count == 1 else _collapse_uniform(amp_decays))
        ),
        n_outs=n_outs[0] if count == 1 else _collapse_uniform(n_outs),
        n_ins=n_ins[0] if count == 1 else _collapse_uniform(n_ins),
        field_ratios_arg=_collapse_field_ratios(ratios_list),
        penalty=float(options.movement_penalty),
        transport_first=bool(options.transport_first),
        transport_second=bool(options.transport_second),
        orthonormal_frame=bool(options.orthonormal_frame),
        executor_mod=executor_mod,
    )
    optimizer.__dict__["_fused_fourier_cache"] = cache


def try_run_fused_fourier_fast_path(
    optimizer,
    param_groups,
    *,
    is_rmsprop: bool,
    require_all_params: bool = False,
) -> bool:
    """Attempt the cached fused Split Fourier CUDA fast path for eager steps."""
    cache = optimizer.__dict__.get("_fused_fourier_cache")
    if cache is None or (require_all_params and not cache.all_params_fused):
        return False
    from torchcst._backends.torch import finite

    if finite.checks_enabled():
        return False
    g_list = cache.try_collect_grads(
        optimizer, param_groups, is_rmsprop=is_rmsprop
    )
    if g_list is None:
        optimizer.__dict__.pop("_fused_fourier_cache", None)
        return False
    cache.execute(g_list)
    return True


def _is_default_fourier_adapter(optimizer, *, is_rmsprop: bool) -> bool:
    adapter = getattr(optimizer, "state_adapter", None)
    if type(adapter) is not OptimizerStateAdapter:
        return False
    allowed = _ALLOWED_RMSPROP_KEYS if is_rmsprop else _ALLOWED_ADAM_KEYS
    return allowed.issuperset(adapter.vector_keys)


def _fourier_field_ratios(raw_ratios) -> tuple[float, float, float, float, float]:
    if not raw_ratios:
        return _UNIT_FIELD_RATIOS
    ratios = [1.0, 1.0, 1.0, 1.0, 1.0]
    for first, last, ratio in raw_ratios:
        value = float(ratio)
        for col in range(first, last):
            ratios[col] = value
    return tuple(ratios)


def _state_cuda_ready_fourier(point, state, group, *, is_rmsprop: bool) -> bool:
    st = state.get(point)
    if not st:
        return True
    expected_keys = (
        _EXPECTED_RMSPROP_STATE_KEYS if is_rmsprop else _EXPECTED_ADAM_STATE_KEYS
    )
    if len(st) != len(expected_keys) or not expected_keys.issuperset(st.keys()):
        return False
    is_dtensor = _is_row_sharded_dtensor(point)
    p_check = point.to_local() if is_dtensor else point
    step = st.get("step")
    if (
        not isinstance(step, torch.Tensor)
        or step.ndim != 0
        or step.numel() != 1
    ):
        return False
    if step.is_cuda:
        if step.device != p_check.device or step.dtype not in _VALID_STEP_DTYPES:
            return False
    elif group.get("capturable", False):
        return False
    keys = ("square_avg",) if is_rmsprop else ("exp_avg", "exp_avg_sq")
    for key in keys:
        buf = st.get(key)
        if not isinstance(buf, torch.Tensor):
            return False
        if is_dtensor:
            if not _matching_dtensor_spec(point, buf):
                return False
            buf_check = buf.to_local()
        else:
            buf_check = buf
        if (
            not buf_check.is_contiguous()
            or buf_check.device != p_check.device
            or buf_check.dtype != p_check.dtype
            or buf_check.shape != p_check.shape
        ):
            return False
    return True


def _can_use_fused_fourier_cuda(
    optimizer, point, group, widths, options, *, is_rmsprop: bool
) -> bool:
    if options is None or widths is None or len(widths) != 2:
        return False
    if not (
        options.movement_penalty > 0
        or options.transport_first
        or options.transport_second
        or options.orthonormal_frame
    ):
        return False
    if is_rmsprop and options.orthonormal_frame:
        return False
    grad = point.grad
    if grad is None or grad.is_sparse:
        return False
    is_dtensor = _is_row_sharded_dtensor(point)
    if is_dtensor:
        is_row_independent = (not is_rmsprop) and (
            options.orthonormal_frame
            or not (options.transport_first or options.transport_second)
        )
        if not is_row_independent or not _matching_dtensor_spec(point, grad):
            return False
        p_check = point.to_local()
        g_check = grad.to_local()
    else:
        p_check = point
        g_check = grad
    if (
        not p_check.is_cuda
        or not p_check.is_contiguous()
        or p_check.dtype not in (torch.float32, torch.float64)
        or p_check.ndim != 2
        or p_check.shape[1] != 5
        or widths[0] < 8
        or widths[0] % 4 != 0
        or widths[1] < 8
        or widths[1] % 4 != 0
    ):
        return False
    if (
        g_check.layout != torch.strided
        or g_check.device != p_check.device
        or g_check.dtype != p_check.dtype
        or g_check.shape != p_check.shape
    ):
        return False
    if not _is_default_fourier_adapter(optimizer, is_rmsprop=is_rmsprop):
        return False
    eps = group.get("eps")
    if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
        return False
    if is_rmsprop:
        alpha = group.get("alpha")
        if (
            type(alpha) not in (int, float)
            or not math.isfinite(alpha)
            or not 0 <= alpha <= 1
            or group.get("amplitude_weight_decay", 0.0) != 0
        ):
            return False
    else:
        betas = group.get("betas")
        if (
            not isinstance(betas, (tuple, list))
            or len(betas) != 2
            or any(
                type(b) not in (int, float)
                or not math.isfinite(b)
                or not 0 <= b < 1
                for b in betas
            )
        ):
            return False
        decay = group.get("amplitude_weight_decay", 0.0)
        if type(decay) not in (int, float) or not math.isfinite(decay) or decay < 0:
            return False
    return _state_cuda_ready_fourier(
        point, optimizer.state, group, is_rmsprop=is_rmsprop
    )


def prepare_atom_steps(
    optimizer, groups, *, param_groups, protected=(), fused_fourier=None
):
    from torchcst._backends.torch import finite

    checks_enabled = finite.checks_enabled()
    if fused_fourier is not None and not checks_enabled and not protected:
        cache = optimizer.__dict__.get("_fused_fourier_cache")
        if cache is not None:
            cache.pending_grads = None
            cache.pending_token = None
            g_list = cache.try_collect_grads(
                optimizer, param_groups, is_rmsprop=cache.is_rmsprop
            )
            if g_list is not None:
                cache.pending_grads = g_list
                cache.pending_token = fused_fourier
                fused_fourier.extend(cache.items)
                return []
            optimizer.__dict__.pop("_fused_fourier_cache", None)

    from torchcst._backends.torch.kernels import execution as _kernel
    from torchcst.operators.atom_update import AtomUpdateInputs

    prepared = []
    # The finite checker returns immediately in unchecked mode. Avoid
    # preparing its input list (and coalescing sparse gradients) too.
    if checks_enabled:
        gradients = [
            p.grad.coalesce().values() if p.grad.is_sparse else p.grad
            for group in param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if finite.first_nonfinite(gradients) is not None:
            raise FloatingPointError("non-finite parameter gradient")
        del gradients
    fourier_widths = getattr(optimizer, "_fourier_widths", None)
    fourier_options = getattr(optimizer, "_fourier_options", None)
    for site, point in optimizer._bound_parameters.items():
        if site.atoms.p is not point:
            raise RuntimeError("atom Parameter was replaced; rebuild CSTOptimizer")
        group = groups.get(id(point))
        if group is None:
            continue
        field_ratios = _proposal_ratios(site, group)
        raw_decay = group.get("weight_decay", 0)
        if id(point) in protected and (
            type(raw_decay) not in (int, float) or raw_decay != 0
        ):
            raise ValueError("amplitude decay requires raw weight_decay=0")
        widths = fourier_widths.get(site) if fourier_widths else None
        if widths:
            _validate_fourier_group(group)
        if point.grad is None:
            continue
        rate = group["lr"]
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0:
            raise ValueError(
                "CST learning rates must be finite nonnegative Python scalars"
            )
        capturable = bool(group.get("capturable", False))
        if capturable:
            if not widths:
                raise ValueError(
                    "CST coordinate policies do not yet support CUDA Graph capture"
                )
            if not point.is_cuda:
                raise ValueError(
                    "Split Fourier CUDA Graph capture requires CUDA parameters"
                )
            if optimizer.check_finite:
                raise ValueError("CUDA Graph capture requires check_finite=False")
            existing_state = optimizer.state.get(point)
            if (
                existing_state
                and isinstance(existing_state.get("step"), torch.Tensor)
                and not existing_state["step"].is_cuda
            ):
                raise ValueError("CUDA Graph capture requires state['step'] on CUDA")
        if point.grad.is_sparse:
            raise ValueError("CST coordinate policies require strided atom gradients")
        if widths:
            is_rmsprop = "betas" not in group
            if fused_fourier is not None and _can_use_fused_fourier_cuda(
                optimizer, point, group, widths, fourier_options, is_rmsprop=is_rmsprop
            ):
                beta1 = float(group["betas"][0]) if not is_rmsprop else 0.0
                beta2 = float(group["betas"][1]) if not is_rmsprop else 0.0
                alpha = float(group["alpha"]) if is_rmsprop else 0.0
                fused_fourier.append(
                    _PreparedFusedFourierStep(
                        site=site,
                        point=point,
                        grad=point.grad,
                        lr=float(rate),
                        eps=float(group["eps"]),
                        widths=(int(widths[0]), int(widths[1])),
                        field_ratios=_fourier_field_ratios(field_ratios),
                        amplitude_weight_decay=float(
                            group.get("amplitude_weight_decay", 0.0)
                        ),
                        capturable=capturable,
                        fused=bool(group.get("fused", False)),
                        is_rmsprop=is_rmsprop,
                        beta1=beta1,
                        beta2=beta2,
                        alpha=alpha,
                    )
                )
                continue
            if (
                fourier_options is not None
                and fourier_options.orthonormal_frame
            ):
                if is_rmsprop:
                    raise ValueError(
                        "orthonormal_frame is only supported for CSTAdam and CSTAdamW"
                    )
                if fused_fourier is None:
                    raise ValueError(
                        "orthonormal_frame requires CSTAdam or CSTAdamW"
                    )
                if capturable:
                    raise ValueError(
                        "Split Fourier CUDA Graph capture requires CUDA-eligible parameters"
                    )
                fused_fourier.append(
                    _PreparedFusedFourierStep(
                        site=site,
                        point=point,
                        grad=point.grad,
                        lr=float(rate),
                        eps=float(group["eps"]),
                        widths=(int(widths[0]), int(widths[1])),
                        field_ratios=_fourier_field_ratios(field_ratios),
                        amplitude_weight_decay=float(
                            group.get("amplitude_weight_decay", 0.0)
                        ),
                        capturable=capturable,
                        fused=bool(group.get("fused", False)),
                        is_rmsprop=False,
                        beta1=float(group["betas"][0]),
                        beta2=float(group["betas"][1]),
                        use_torch_reference=True,
                    )
                )
                continue
            if (
                fourier_options is not None
                and not (
                    fourier_options.movement_penalty > 0
                    or fourier_options.transport_first
                    or fourier_options.transport_second
                )
                and _is_default_fourier_adapter(optimizer, is_rmsprop=is_rmsprop)
            ):
                amp_decay = group.get("amplitude_weight_decay", 0.0)
                if not field_ratios and not amp_decay:
                    if not optimizer.check_finite:
                        continue
                    prepared.append(
                        _PreparedAtomStep(
                            site,
                            point,
                            None,
                            rate,
                            0.0,
                            None,
                            fourier_group=dict(group),
                            fourier_passthrough=True,
                        )
                    )
                    continue
                prepared.append(
                    _PreparedAtomStep(
                        site,
                        point,
                        point.detach().clone(),
                        rate,
                        0.0,
                        None,
                        field_ratios=field_ratios,
                        fourier_group=dict(group),
                        fourier_skip_retraction=True,
                    )
                )
                continue
            if capturable:
                raise ValueError(
                    "CST coordinate policies do not yet support CUDA Graph capture"
                )
        binding = optimizer._update_bindings[site]
        decay = group.get("amplitude_weight_decay", 0.0)
        program = binding.__dict__.get("_optimizer_program")
        if (
            rate
            and not widths
            and program is not None
            and program.preflight(
                optimizer._update_dispatcher,
                optimizer.state_adapter,
                point,
                point.grad,
                decay,
            )
        ):
            previous = point.detach().clone()
            inputs = AtomUpdateInputs(previous, rate, decay)
            validate = getattr(program, "validate_inputs", binding.validate_inputs)
            use_program = validate(inputs) is not False
            prepared.append(
                _PreparedAtomStep(
                    site,
                    point,
                    previous,
                    rate,
                    decay,
                    program.plan,
                    program if use_program else None,
                    inputs,
                    field_ratios,
                )
            )
            continue
        projected = _kernel.project_parameter_gradient(
            site.kernel, *site.cst_charts(), point, point.grad
        )
        if projected.shape != point.shape:
            raise ValueError("projected atom gradient has the wrong shape")
        if finite.first_nonfinite((projected,)) is not None:
            raise FloatingPointError("non-finite projected atom gradient")
        previous = point.detach().clone()
        rms = None
        if widths:
            from torchcst._backends.torch.updates.fourier_moments import previous_rms

            # Logical decay is applied directly to the first Fourier column.
            decay = 0.0
            rms = previous_rms(
                point, optimizer.state.get(point, {}), group, optimizer._fourier_options
            )
        plan = None
        if rate:
            inputs = AtomUpdateInputs(previous, rate, decay)
            plan = optimizer._update_dispatcher.prepare(
                optimizer._update_bindings[site], inputs
            ).plan
        if projected is not point.grad:
            point.grad.copy_(projected)
        prepared.append(
            _PreparedAtomStep(
                site,
                point,
                previous,
                rate,
                decay,
                plan,
                field_ratios=field_ratios,
                fourier_group=dict(group) if widths else None,
                previous_rms=rms,
            )
        )
    return prepared


def finish_atom_steps(optimizer, prepared):
    from torchcst._backends.torch import finite
    from torchcst.operators.atom_update import AtomUpdateInputs

    for step in prepared:
        if not step.step_size:
            continue
        if step.fourier_passthrough:
            if finite.first_nonfinite((step.point,)) is not None:
                raise FloatingPointError("non-finite CST parameter update")
            if optimizer.check_finite:
                state = optimizer.state.get(step.point, {})
                if (
                    finite.first_nonfinite(
                        [
                            state[k]
                            for k in ("exp_avg", "exp_avg_sq", "square_avg")
                            if k in state
                        ]
                    )
                    is not None
                ):
                    raise FloatingPointError(
                        "non-finite Split Fourier optimizer state"
                    )
            continue
        group = step.fourier_group
        if group is not None:
            from torchcst._backends.torch.updates import fourier_moments

            options = optimizer._fourier_options
            widths = optimizer._fourier_widths[step.site]
            state = optimizer.state[step.point]
            fourier_moments.propose(
                step.point,
                step.previous,
                state,
                group,
                options,
                widths,
                step.previous_rms,
            )
        if step.field_ratios:
            _apply_field_lrs(step.point, step.previous, step.field_ratios)
        if group is not None and group.get("amplitude_weight_decay"):
            fourier_moments.decay_amplitude(step.point, step.previous, group)
        if step.fourier_skip_retraction:
            if finite.first_nonfinite((step.point,)) is not None:
                raise FloatingPointError("non-finite CST parameter update")
            if (
                optimizer.check_finite
                and finite.first_nonfinite(
                    [
                        state[k]
                        for k in ("exp_avg", "exp_avg_sq", "square_avg")
                        if k in state
                    ]
                )
                is not None
            ):
                raise FloatingPointError(
                    "non-finite Split Fourier optimizer state"
                )
            continue
        # Only the certified path reuses its private, frozen inputs. Generic
        # callbacks keep fresh input construction after Adam and user hooks.
        if step.program is not None:
            inputs = step.inputs
            updated = step.program.run(
                optimizer._update_dispatcher,
                optimizer.state_adapter,
                inputs,
                optimizer.state.get(step.point, {}),
            )
            if updated is not None:
                if step.program.transport_required:
                    if updated.shape != step.point.shape:
                        raise ValueError("updated atom parameters have the wrong shape")
                    if finite.first_nonfinite((updated,)) is not None:
                        raise FloatingPointError("non-finite CST parameter update")
                    state = optimizer.state.get(step.point, {})
                    if not step.program.transport_is_identity(
                        optimizer._update_dispatcher,
                        optimizer.state_adapter,
                        step.point,
                        inputs,
                        state,
                    ):
                        optimizer.state_adapter.transport(
                            step.site, step.previous, updated, state
                        )
                continue
        inputs = AtomUpdateInputs(
            step.previous, step.step_size, step.amplitude_weight_decay
        )
        updated = optimizer._update_dispatcher.run(
            optimizer._update_bindings[step.site], inputs, plan=step.plan
        )
        if updated.shape != step.point.shape:
            raise ValueError("updated atom parameters have the wrong shape")
        if finite.first_nonfinite((updated,)) is not None:
            raise FloatingPointError("non-finite CST parameter update")
        optimizer.state_adapter.transport(
            step.site, step.previous, updated, optimizer.state.get(step.point, {})
        )
        if group is not None:
            fourier_moments.transport(updated, step.previous, state, options, widths)
            if (
                optimizer.check_finite
                and finite.first_nonfinite(
                    [
                        state[k]
                        for k in ("exp_avg", "exp_avg_sq", "square_avg")
                        if k in state
                    ]
                )
                is not None
            ):
                raise FloatingPointError("non-finite Split Fourier optimizer state")
            continue
        binding = optimizer._update_bindings[step.site]
        if not optimizer.check_finite:
            binding.__dict__["_optimizer_program"] = (
                optimizer._update_dispatcher.prepare_optimizer_update(
                    binding, optimizer.state_adapter, step.site
                )
            )
        else:
            binding.__dict__.pop("_optimizer_program", None)


def run_fused_fourier_steps(optimizer, fused_steps, *, is_rmsprop: bool) -> None:
    """Execute eligible CUDA Split Fourier updates in one fused kernel pass."""
    if not fused_steps:
        return
    cache = optimizer.__dict__.get("_fused_fourier_cache")
    if (
        cache is not None
        and cache.pending_token is fused_steps
        and cache.pending_grads is not None
        and cache.is_rmsprop is is_rmsprop
    ):
        g_list = cache.pending_grads
        cache.pending_grads = None
        cache.pending_token = None
        cache.execute(g_list)
        return

    from torchcst._backends.torch import finite

    options = optimizer._fourier_options
    penalty = float(options.movement_penalty)
    transport_first = bool(options.transport_first)
    transport_second = bool(options.transport_second)
    orthonormal_frame = bool(options.orthonormal_frame)
    check_finite = finite.checks_enabled()

    torch_ref_steps = [item for item in fused_steps if item.use_torch_reference]
    cuda_steps = [item for item in fused_steps if not item.use_torch_reference]

    if torch_ref_steps:
        from torchcst._backends.torch.updates import fourier_moments

        ref_states = []
        for item in torch_ref_steps:
            p = item.point
            st = optimizer.state[p]
            if _is_row_sharded_dtensor(p):
                if len(st) == 0:
                    p_loc_init = p.to_local()
                    on_device = (item.capturable or item.fused) and p_loc_init.is_cuda
                    st["step"] = (
                        torch.zeros((), dtype=torch.float32, device=p_loc_init.device)
                        if on_device
                        else torch.zeros((), dtype=torch.float32)
                    )
                    st["exp_avg"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                    st["exp_avg_sq"] = torch.zeros_like(
                        p, memory_format=torch.preserve_format
                    )
                p_loc, g_loc, m_loc, v_loc = _unwrap_shard0_local_tensors(
                    p, item.grad, st["exp_avg"], st["exp_avg_sq"], is_rmsprop=False
                )
                local_st = {
                    "step": st["step"],
                    "exp_avg": m_loc,
                    "exp_avg_sq": v_loc,
                }
                fourier_moments.step_orthonormal_frame(
                    p_loc,
                    g_loc,
                    local_st,
                    lr=item.lr,
                    betas=(item.beta1, item.beta2),
                    eps=item.eps,
                    movement_penalty=penalty,
                    amplitude_weight_decay=item.amplitude_weight_decay,
                    widths=item.widths,
                    transport_first=transport_first,
                    field_ratios=item.field_ratios,
                    capturable=item.capturable,
                    fused=item.fused,
                )
            else:
                fourier_moments.step_orthonormal_frame(
                    p,
                    item.grad,
                    st,
                    lr=item.lr,
                    betas=(item.beta1, item.beta2),
                    eps=item.eps,
                    movement_penalty=penalty,
                    amplitude_weight_decay=item.amplitude_weight_decay,
                    widths=item.widths,
                    transport_first=transport_first,
                    field_ratios=item.field_ratios,
                    capturable=item.capturable,
                    fused=item.fused,
                )
            if check_finite:
                ref_states.append(st["exp_avg"])
                ref_states.append(st["exp_avg_sq"])
        if check_finite:
            if finite.first_nonfinite([item.point for item in torch_ref_steps]) is not None:
                raise FloatingPointError("non-finite CST parameter update")
            if finite.first_nonfinite(ref_states) is not None:
                raise FloatingPointError("non-finite Split Fourier optimizer state")

    if not cuda_steps:
        return

    from torchcst._backends.cuda.algorithms.split_fourier_update import (
        executor as _fourier_cuda_executor,
    )

    entries = []
    state_tensors = []
    any_cuda_step = False
    for item in cuda_steps:
        p = item.point
        st = optimizer.state[p]
        is_dtensor = _is_row_sharded_dtensor(p)
        if len(st) == 0:
            dev = p.to_local().device if is_dtensor else p.device
            on_device = item.capturable or item.fused
            st["step"] = (
                torch.zeros((), dtype=torch.float32, device=dev)
                if on_device
                else torch.zeros((), dtype=torch.float32)
            )
            if is_rmsprop:
                st["square_avg"] = torch.zeros_like(
                    p, memory_format=torch.preserve_format
                )
            else:
                st["exp_avg"] = torch.zeros_like(
                    p, memory_format=torch.preserve_format
                )
                st["exp_avg_sq"] = torch.zeros_like(
                    p, memory_format=torch.preserve_format
                )
        step = st["step"]
        if step.is_cuda:
            any_cuda_step = True
            step_tensor = step
            step_val = 0.0
        else:
            step.add_(1)
            step_tensor = None
            step_val = float(step.item())
        if is_dtensor:
            if is_rmsprop:
                p_loc, g_loc, _, v_loc = _unwrap_shard0_local_tensors(
                    p, item.grad, None, st["square_avg"], is_rmsprop=True
                )
                m_loc = None
            else:
                p_loc, g_loc, m_loc, v_loc = _unwrap_shard0_local_tensors(
                    p, item.grad, st["exp_avg"], st["exp_avg_sq"], is_rmsprop=False
                )
            g_loc = g_loc if g_loc.is_contiguous() else g_loc.contiguous()
            entries.append((item, p_loc, g_loc, m_loc, v_loc, step_tensor, step_val))
        else:
            g = item.grad if item.grad.is_contiguous() else item.grad.contiguous()
            m_t = None if is_rmsprop else st["exp_avg"]
            v_t = st["square_avg"] if is_rmsprop else st["exp_avg_sq"]
            entries.append((item, p, g, m_t, v_t, step_tensor, step_val))
        if check_finite:
            if is_rmsprop:
                state_tensors.append(st["square_avg"])
            else:
                state_tensors.append(st["exp_avg"])
                state_tensors.append(st["exp_avg_sq"])

    if len(entries) == 1:
        item, p, g, m_t, v_t, step_tensor, step_val = entries[0]
        if is_rmsprop:
            _fourier_cuda_executor.fused_cst_rmsprop_step(
                p,
                g,
                v_t,
                step_tensor,
                step_val=step_val,
                lr=item.lr,
                alpha=item.alpha,
                eps=item.eps,
                movement_penalty=penalty,
                n_out=item.widths[0],
                n_in=item.widths[1],
                transport_second=transport_second,
                field_ratios=item.field_ratios,
            )
        else:
            _fourier_cuda_executor.fused_cst_adam_step(
                p,
                g,
                m_t,
                v_t,
                step_tensor,
                step_val=step_val,
                lr=item.lr,
                beta1=item.beta1,
                beta2=item.beta2,
                eps=item.eps,
                movement_penalty=penalty,
                amplitude_weight_decay=item.amplitude_weight_decay,
                n_out=item.widths[0],
                n_in=item.widths[1],
                transport_first=transport_first,
                transport_second=transport_second,
                field_ratios=item.field_ratios,
                orthonormal_frame=orthonormal_frame,
            )
    else:
        p_list = [p for _, p, _, _, _, _, _ in entries]
        g_list = [g for _, _, g, _, _, _, _ in entries]
        step_tensors = (
            [step_tensor for _, _, _, _, _, step_tensor, _ in entries]
            if any_cuda_step
            else None
        )
        step_vals = _collapse_uniform(
            [step_val for _, _, _, _, _, _, step_val in entries]
        )
        lrs = _collapse_uniform([item.lr for item, *_ in entries])
        epses = _collapse_uniform([item.eps for item, *_ in entries])
        n_outs = _collapse_uniform([item.widths[0] for item, *_ in entries])
        n_ins = _collapse_uniform([item.widths[1] for item, *_ in entries])
        field_ratios_arg = _collapse_field_ratios(
            [item.field_ratios for item, *_ in entries]
        )

        if is_rmsprop:
            v_list = [v_t for _, _, _, _, v_t, _, _ in entries]
            alphas = _collapse_uniform([item.alpha for item, *_ in entries])
            _fourier_cuda_executor.fused_cst_rmsprop_foreach_step(
                p_list,
                g_list,
                v_list,
                step_tensors,
                step_vals=step_vals,
                lrs=lrs,
                alphas=alphas,
                epses=epses,
                movement_penalties=penalty,
                n_outs=n_outs,
                n_ins=n_ins,
                transport_second=transport_second,
                field_ratios_list=field_ratios_arg,
            )
        else:
            m_list = [m_t for _, _, _, m_t, _, _, _ in entries]
            v_list = [v_t for _, _, _, _, v_t, _, _ in entries]
            beta1s = _collapse_uniform([item.beta1 for item, *_ in entries])
            beta2s = _collapse_uniform([item.beta2 for item, *_ in entries])
            amp_decays = _collapse_uniform(
                [item.amplitude_weight_decay for item, *_ in entries]
            )
            _fourier_cuda_executor.fused_cst_adam_foreach_step(
                p_list,
                g_list,
                m_list,
                v_list,
                step_tensors,
                step_vals=step_vals,
                lrs=lrs,
                beta1s=beta1s,
                beta2s=beta2s,
                epses=epses,
                movement_penalties=penalty,
                amplitude_weight_decays=amp_decays,
                n_outs=n_outs,
                n_ins=n_ins,
                transport_first=transport_first,
                transport_second=transport_second,
                field_ratios_list=field_ratios_arg,
                orthonormal_frame=orthonormal_frame,
            )

    if check_finite:
        if finite.first_nonfinite([item.point for item in cuda_steps]) is not None:
            raise FloatingPointError("non-finite CST parameter update")
        if finite.first_nonfinite(state_tensors) is not None:
            raise FloatingPointError("non-finite Split Fourier optimizer state")
    elif optimizer.check_finite is False and not torch_ref_steps:
        _maybe_build_fused_fourier_cache(
            optimizer,
            cuda_steps,
            is_rmsprop=is_rmsprop,
            executor_mod=_fourier_cuda_executor,
        )
