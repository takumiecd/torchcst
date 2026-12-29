"""One PyTorch optimizer lifecycle for AdamW proposals and CST retractions."""

from __future__ import annotations

import inspect
import math
import re

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim._functional import adamw

from torchcst.nn import CSTModule

from . import _field_lrs
from ._checkpoint import kernel_manifest
from ._coordinate_step import (
    finish_atom_steps,
    prepare_atom_steps,
    run_fused_fourier_steps,
    try_run_fused_fourier_fast_path,
)
from ._fourier_options import FourierOptions
from .binding import bind_atom_states, field_specs, validate_binding
from .state import OptimizerStateAdapter

_INIT_GROUP_HAS_AMSGRAD = "amsgrad" in inspect.signature(AdamW._init_group).parameters


class CSTAdamW(AdamW):
    """AdamW followed by the Kernel's coordinate update, in a single step.

    This optimizer owns its groups, state and hooks. Pre-hooks run before both
    operations; post-hooks see the final retracted parameters. Managed atom
    groups use raw weight_decay=0 and logical amplitude_weight_decay instead.
    Ordinary groups retain AdamW defaults and may override weight_decay.
    Nonfinite propagation follows PyTorch unless check_finite=True is requested.
    """

    def __init__(
        self,
        params,
        *,
        model: nn.Module,
        amplitude_weight_decay: float = 0.0,
        movement_penalty: float | None = None,
        transport_first: bool = True,
        transport_second: bool = False,
        orthonormal_frame: bool = False,
        field_lrs=None,
        state_adapter: OptimizerStateAdapter | None = None,
        state_specs=None,
        update_selector=None,
        check_finite: bool = False,
        **adamw_options,
    ):
        version = re.match(r"(\d+)\.(\d+)", torch.__version__)
        if version is None or tuple(map(int, version.groups())) < (2, 6):
            raise RuntimeError("CSTAdamW requires PyTorch 2.6 or newer")
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if type(check_finite) is not bool:
            raise TypeError("check_finite must be a bool")
        if type(orthonormal_frame) is not bool:
            raise TypeError("orthonormal_frame must be a bool")
        if movement_penalty is None:
            movement_penalty = 0.0 if orthonormal_frame else 1.0
        if state_adapter is not None and not isinstance(
            state_adapter, OptimizerStateAdapter
        ):
            raise TypeError("state_adapter must be an OptimizerStateAdapter")
        from torchcst._backends.dispatch import Selector

        if update_selector is not None and not isinstance(update_selector, Selector):
            raise TypeError("update_selector must be a Selector")
        self._validate_decay(amplitude_weight_decay)
        self.model = model
        self.check_finite = check_finite
        self._default_amplitude_decay = amplitude_weight_decay
        self._sites = tuple(m for m in model.modules() if isinstance(m, CSTModule))
        FourierOptions(
            movement_penalty,
            transport_first,
            transport_second,
            orthonormal_frame=orthonormal_frame,
        ).bind(self)
        self._default_field_lrs = _field_lrs.rates(field_lrs)
        self._field_default_lr = adamw_options.get("lr", 1e-3)
        if self._default_field_lrs and not self._sites:
            raise ValueError("field_lrs requires managed CST sites")
        self._bound_parameters = {site: site.atoms.p for site in self._sites}
        self.state_adapter = state_adapter or OptimizerStateAdapter(("exp_avg",))
        self._coordinate_ready = False
        self._default_atom_raw_decay = adamw_options.get("weight_decay", 0.0)
        if isinstance(params, torch.Tensor):
            raise TypeError("params must be an iterable of Tensors or parameter groups")
        parameter_list = list(params)
        if not parameter_list:
            raise ValueError("optimizer got an empty parameter list")
        groups = (
            parameter_list
            if parameter_list and isinstance(parameter_list[0], dict)
            else [{"params": parameter_list}]
        )
        for group in groups:
            values = group["params"]
            group["params"] = (
                [values] if isinstance(values, torch.Tensor) else list(values)
            )
            self._set_atom_defaults(group)
        super().__init__(groups, **adamw_options)
        # GradScaler must skip the entire composite step on overflow. Fused
        # AdamW's internal found_inf alone would not skip the Polar retraction.
        # Use GradScaler's standard unscale/skip route for this optimizer.
        self._step_supports_amp_scaling = False
        self._state_specs = field_specs(
            self, ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"), state_specs
        )
        from torchcst._backends.catalog import get_registry
        from torchcst._backends.dispatch import Dispatcher, FixedSelector
        from torchcst._backends.torch.algorithms.atom_update.plans import REFERENCE
        from torchcst.operators import Operator
        from torchcst.operators.atom_update import AtomUpdateBinding

        self._update_dispatcher = Dispatcher(
            selector=update_selector
            or FixedSelector(REFERENCE, registry=get_registry())
        )
        self._update_bindings = {
            site: AtomUpdateBinding(
                Operator(charts=site.cst_charts(), kernel=site.kernel, atoms=site.atoms)
            )
            for site in self._sites
        }
        for group in self.param_groups:
            self._set_atom_defaults(group)
        self._refresh_structure()
        self._coordinate_ready = True
        # Internal hooks are installed first. Standard user post-hooks therefore
        # observe the complete CST payload and rebound atom-owned dictionaries.
        self.register_state_dict_post_hook(self._save_cst_metadata)
        self.register_load_state_dict_pre_hook(self._validate_cst_checkpoint)
        self.register_load_state_dict_post_hook(self._restore_cst_state)

    @staticmethod
    def _validate_decay(decay):
        if type(decay) not in (int, float) or not math.isfinite(decay) or decay < 0:
            raise ValueError(
                "amplitude_weight_decay must be a finite nonnegative Python scalar"
            )

    def _set_atom_defaults(self, group):
        atom_ids = {id(p) for p in self._bound_parameters.values()}
        points = (p[1] if isinstance(p, tuple) else p for p in group["params"])
        if any(id(p) in atom_ids for p in points):
            group.setdefault("weight_decay", self._default_atom_raw_decay)
            group.setdefault("amplitude_weight_decay", self._default_amplitude_decay)
        _field_lrs.configure_group(
            self,
            group,
            default=self._default_field_lrs,
            default_lr=self._field_default_lr,
        )

    def _validate_group_scalars(self, group, *, has_atoms: bool) -> None:
        if group.get("differentiable", self.defaults["differentiable"]):
            raise ValueError(
                "CSTAdamW does not support differentiable optimizer steps"
            )
        if "amplitude_weight_decay" in group:
            if not has_atoms:
                raise ValueError("amplitude_weight_decay requires an atom group")
            decay = group["amplitude_weight_decay"]
            self._validate_decay(decay)
            rate = group.get("lr", self.defaults["lr"])
            if (
                type(rate) not in (int, float)
                or not math.isfinite(rate)
                or rate < 0
                or rate * decay > 1
            ):
                raise ValueError(
                    "lr * amplitude_weight_decay must be in [0, 1] with finite Python lr"
                )
        if has_atoms:
            raw_decay = group.get("weight_decay", self.defaults["weight_decay"])
            if type(raw_decay) not in (int, float) or raw_decay != 0:
                raise ValueError(
                    "managed atoms require raw weight_decay=0; use amplitude_weight_decay"
                )

    def _groups_for_step(self, groups=None):
        """Read current group scalars; never walk the whole model per step."""
        is_live = groups is None or groups is self.param_groups
        groups = self.param_groups if groups is None else groups
        _field_lrs.validate_groups(self, groups)
        if is_live:
            cached = self.__dict__.get("_step_groups_cache")
            if cached is not None:
                (
                    cached_groups,
                    cached_model_ids,
                    cached_bound,
                    cached_atom_tuple,
                    cached_records,
                    cached_mapping,
                ) = cached
                if (
                    groups is cached_groups
                    and self._model_parameter_ids is cached_model_ids
                    and self._bound_parameters is cached_bound
                    and len(groups) == len(cached_records)
                    and tuple(map(id, self._bound_parameters.values()))
                    == cached_atom_tuple
                ):
                    struct_ok = True
                    for group, (gid, pid, param_ids, param_shapes, _) in zip(
                        groups, cached_records
                    ):
                        params = group.get("params")
                        if (
                            id(group) != gid
                            or id(params) != pid
                            or len(params) != len(param_ids)
                            or tuple(map(id, params)) != param_ids
                            or any(
                                p.shape != shape
                                for p, shape in zip(params, param_shapes)
                            )
                        ):
                            struct_ok = False
                            break
                    if struct_ok:
                        for group, (_, _, _, _, has_atoms) in zip(
                            groups, cached_records
                        ):
                            self._validate_group_scalars(group, has_atoms=has_atoms)
                        return cached_mapping
            self.__dict__.pop("_step_groups_cache", None)

        atom_tuple = tuple(map(id, self._bound_parameters.values()))
        atom_ids = set(atom_tuple)
        mapping = {}
        seen = set()
        records = []
        for group in groups:
            has_atoms = False
            params = group["params"]
            param_ids = []
            param_shapes = []
            for point in params:
                key = id(point)
                if key not in self._model_parameter_ids:
                    raise ValueError("optimizer parameter is not owned by model")
                if key in seen:
                    raise ValueError("optimizer parameters must be unique")
                seen.add(key)
                param_ids.append(key)
                param_shapes.append(point.shape)
                if key in atom_ids:
                    has_atoms = True
                    mapping[key] = group
            self._validate_group_scalars(group, has_atoms=has_atoms)
            if is_live:
                records.append(
                    (
                        id(group),
                        id(params),
                        tuple(param_ids),
                        tuple(param_shapes),
                        has_atoms,
                    )
                )
        if is_live:
            self.__dict__["_step_groups_cache"] = (
                groups,
                self._model_parameter_ids,
                self._bound_parameters,
                atom_tuple,
                tuple(records),
                mapping,
            )
        return mapping

    def _refresh_structure(self, *, restored=False):
        """Topology validation belongs to construction/add-group/load boundaries."""
        from torchcst.geometry.spec import EuclideanGeometrySpec

        self.__dict__.pop("_step_groups_cache", None)
        self.__dict__.pop("_fused_fourier_cache", None)
        self.__dict__.pop("_group_validation", None)
        points = list(self._bound_parameters.values())
        if len({id(p) for p in points}) != len(points):
            raise ValueError("an atom table cannot have multiple CST policy owners")
        for site in self._sites:
            for chart in site.cst_charts():
                if (
                    chart.trainable
                    and type(chart.geometry.spec) is not EuclideanGeometrySpec
                ):
                    raise ValueError(
                        "trainable non-Euclidean charts need a chart update policy"
                    )
        self._model_parameter_ids = {id(p) for p in self.model.parameters()}
        self._groups_for_step()
        bind_atom_states(self, self._sites, self._state_specs, restored=restored)

    def add_param_group(self, param_group):
        if not getattr(self, "_coordinate_ready", False):
            return super().add_param_group(param_group)
        group = dict(param_group)
        params = group["params"]
        group["params"] = [params] if isinstance(params, torch.Tensor) else list(params)
        self._set_atom_defaults(group)
        # Validate before mutating PyTorch's actual group table.
        self._model_parameter_ids = {id(p) for p in self.model.parameters()}
        self._groups_for_step([*self.param_groups, group])
        validate_binding(
            self, self._sites, self._state_specs, groups=[*self.param_groups, group]
        )
        super().add_param_group(group)
        self._refresh_structure()

    @torch.no_grad()
    def step(self, closure=None):
        """CST preparation -> PyTorch functional AdamW -> CST retraction."""
        from torchcst._backends.torch import finite

        health_check = getattr(self, "_accelerator_graph_capture_health_check", None)
        if health_check is None:
            health_check = self._cuda_graph_capture_health_check
        health_check()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with finite.checking(self.check_finite):
            if self.check_finite is False and try_run_fused_fourier_fast_path(
                self,
                self.param_groups,
                is_rmsprop=False,
                require_all_params=True,
            ):
                return loss
            groups = self._groups_for_step()
            fused_fourier = []
            prepared = prepare_atom_steps(
                self,
                groups,
                param_groups=self.param_groups,
                fused_fourier=fused_fourier,
            )
            if fused_fourier:
                cache = self.__dict__.get("_fused_fourier_cache")
                if cache is not None and cache.pending_token is fused_fourier:
                    skip_ids = cache.fused_point_ids
                else:
                    skip_ids = {id(item.point) for item in fused_fourier}
            else:
                skip_ids = None
            self._adamw_proposal(skip_param_ids=skip_ids)
            if prepared:
                finish_atom_steps(self, prepared)
            if fused_fourier:
                run_fused_fourier_steps(self, fused_fourier, is_rmsprop=False)
        return loss

    def _should_auto_fuse_cuda_group(self, group) -> bool:
        if (
            group["fused"] is not None
            or group["foreach"] is not None
            or group["differentiable"]
        ):
            return False
        amsgrad = group["amsgrad"]
        has_active = False
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            has_active = True
            if (
                not p.is_cuda
                or not p.is_contiguous()
                or p.dtype not in (torch.float32, torch.bfloat16)
                or p.is_complex()
                or not grad.is_cuda
                or not grad.is_contiguous()
                or grad.is_sparse
                or grad.dtype != p.dtype
                or grad.device != p.device
            ):
                return False
            st = self.state.get(p)
            if st:
                step = st.get("step")
                m = st.get("exp_avg")
                v = st.get("exp_avg_sq")
                if (
                    not isinstance(step, torch.Tensor)
                    or not step.is_cuda
                    or step.device != p.device
                    or step.dtype != torch.float32
                    or not isinstance(m, torch.Tensor)
                    or not m.is_cuda
                    or not m.is_contiguous()
                    or m.dtype != p.dtype
                    or m.device != p.device
                    or not isinstance(v, torch.Tensor)
                    or not v.is_cuda
                    or not v.is_contiguous()
                    or v.dtype != p.dtype
                    or v.device != p.device
                ):
                    return False
                if amsgrad:
                    vmax = st.get("max_exp_avg_sq")
                    if (
                        not isinstance(vmax, torch.Tensor)
                        or not vmax.is_cuda
                        or not vmax.is_contiguous()
                        or vmax.dtype != p.dtype
                        or vmax.device != p.device
                    ):
                        return False
        return has_active

    def _adamw_proposal(self, *, skip_param_ids=None):
        """Keep PyTorch's lazy state creation and AdamW numerical implementation.

        _init_group is the small version-dependent seam inherited from AdamW.
        No wrapped parent step is called: that would run optimizer hooks twice.
        """
        for group in self.param_groups:
            if skip_param_ids:
                remaining = [
                    p for p in group["params"] if id(p) not in skip_param_ids
                ]
                if not remaining:
                    continue
                target_group = (
                    group
                    if len(remaining) == len(group["params"])
                    else {**group, "params": remaining}
                )
            else:
                target_group = group
            auto_fused = self._should_auto_fuse_cuda_group(target_group)
            init_group = (
                {**target_group, "fused": True} if auto_fused else target_group
            )
            params, grads, means, squares, maxima, clocks = [], [], [], [], [], []
            if _INIT_GROUP_HAS_AMSGRAD:
                # Torch 2.6 passes amsgrad explicitly; newer AdamW reads it
                # from the group. Keep the functional proposal unchanged.
                has_complex = self._init_group(
                    init_group,
                    params,
                    grads,
                    init_group["amsgrad"],
                    means,
                    squares,
                    maxima,
                    clocks,
                )
            else:
                has_complex = self._init_group(
                    init_group, params, grads, means, squares, maxima, clocks
                )
            beta1, beta2 = init_group["betas"]
            adamw(
                params,
                grads,
                means,
                squares,
                maxima,
                clocks,
                foreach=init_group["foreach"],
                capturable=init_group["capturable"],
                differentiable=init_group["differentiable"],
                fused=init_group["fused"],
                amsgrad=init_group["amsgrad"],
                beta1=beta1,
                beta2=beta2,
                lr=init_group["lr"],
                weight_decay=init_group["weight_decay"],
                eps=init_group["eps"],
                maximize=init_group["maximize"],
                has_complex=has_complex,
            )

    def _manifest(self):
        names = {id(p): name for name, p in self.model.named_parameters()}
        return {
            **self._fourier_options.metadata(self),
            "version": 3,
            "optimizer_type": f"{type(self).__module__}.{type(self).__qualname__}",
            "vector_keys": self.state_adapter.vector_keys,
            "state_adapter_type": f"{type(self.state_adapter).__module__}.{type(self.state_adapter).__qualname__}",
            "state_specs": {k: v.atom_axis for k, v in self._state_specs.items()},
            "groups": [
                [(names[id(p)], tuple(p.shape)) for p in group["params"]]
                for group in self.param_groups
            ],
            "sites": [
                (
                    names[id(site.atoms.p)],
                    kernel_manifest(site.kernel.declaration()),
                    tuple(range(site.atoms.count))
                    if site.atom_state.has_identity_layout
                    else tuple(site.atom_state.row_to_id.cpu().tolist()),
                )
                for site in self._sites
            ],
        }

    def _save_cst_metadata(self, optimizer, state_dict):
        state_dict["cst"] = self._manifest()
        fields = _field_lrs.manifest(self, self.param_groups)
        if fields is not None:
            state_dict["cst_fields"] = fields

    def get_field_lrs(self):
        """Return current effective overrides for each group (unspecified fields use lr)."""
        return _field_lrs.current_rates(self)

    def _validate_cst_checkpoint(self, optimizer, state_dict):
        if state_dict.get("cst") != self._manifest():
            raise ValueError("CST optimizer checkpoint contract differs")
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved["params"]) != len(current["params"])
            for saved, current in zip(saved_groups, self.param_groups)
        ):
            raise ValueError("optimizer parameter groups differ from checkpoint")
        prospective = []
        shape_keys = {
            *self.state_adapter.vector_keys,
            "exp_avg",
            "exp_avg_sq",
            "max_exp_avg_sq",
        }
        for saved, current in zip(saved_groups, self.param_groups):
            prospective.append(dict(saved, params=current["params"]))
            for index, point in zip(saved["params"], current["params"]):
                for key, value in state_dict["state"].get(index, {}).items():
                    if (
                        isinstance(value, torch.Tensor)
                        and key in shape_keys
                        and value.shape != point.shape
                    ):
                        raise ValueError(f"optimizer state {key!r} has the wrong shape")
        self._groups_for_step(prospective)
        _field_lrs.validate_checkpoint(self, state_dict, prospective)

    def _restore_cst_state(self, optimizer):
        self._refresh_structure(restored=True)

    def load_legacy_state_dict(self, state_dict):
        """Explicitly migrate a matching CSTOptimizer(exact AdamW) checkpoint."""
        expected = self._manifest()
        legacy = dict(expected, optimizer_type="torch.optim.adamw.AdamW")
        if state_dict.get("cst") != legacy:
            raise ValueError("legacy AdamW checkpoint contract differs")
        self.load_state_dict(dict(state_dict, cst=expected))
