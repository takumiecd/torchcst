"""Wrap a PyTorch optimizer with CST coordinate update policies."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.optim import LBFGS, Optimizer

from torchcst._builtin_callbacks import seal_functions as _seal_functions
from torchcst.atoms import OptimizerFieldSpec
from torchcst.geometry.spec import EuclideanGeometrySpec
from torchcst.nn import CSTModule

from . import _field_lrs, _group_validation
from ._checkpoint import kernel_manifest
from ._coordinate_step import (
    finish_atom_steps,
    prepare_atom_steps,
    run_fused_fourier_steps,
    try_run_fused_fourier_fast_path,
)
from .binding import bind_atom_states, field_specs, validate_binding
from .state import OptimizerStateAdapter, default_state_adapter


class CSTOptimizer(Optimizer):
    """Delegate proposals to ``optimizer`` and apply Kernel update policies.

    Managed atom state is owned by AtomState and shared with the supplied optimizer. Ordinary
    model parameters, including Euclidean chart coordinates, pass through.
    Each managed atom table gets a parameter-sized old-point snapshot, never
    a dense weight matrix. Use this wrapper for step/zero_grad/checkpoint and
    scheduler/GradScaler integration; do not also step the base optimizer.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        model: nn.Module,
        state_adapter: OptimizerStateAdapter | None = None,
        state_specs: dict[str, OptimizerFieldSpec] | None = None,
        update_selector=None,
        check_finite: bool = True,
        field_lrs=None,
    ):
        if not isinstance(optimizer, Optimizer) or isinstance(optimizer, CSTOptimizer):
            raise TypeError("optimizer must be an unwrapped torch.optim.Optimizer")
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if type(check_finite) is not bool:
            raise TypeError("check_finite must be a bool")
        self.check_finite = check_finite
        self._allows_amplitude_decay = type(optimizer) is torch.optim.AdamW
        if isinstance(optimizer, LBFGS):
            raise TypeError("LBFGS repeated proposals require a dedicated integration")
        if state_adapter is not None and not isinstance(
            state_adapter, OptimizerStateAdapter
        ):
            raise TypeError("state_adapter must be an OptimizerStateAdapter")
        from torchcst._backends.dispatch import Selector

        if update_selector is not None and not isinstance(update_selector, Selector):
            raise TypeError("update_selector must be a Selector")
        self.model = model
        self._sites = tuple(
            module for module in model.modules() if isinstance(module, CSTModule)
        )
        self._default_field_lrs = _field_lrs.rates(field_lrs)
        if self._default_field_lrs and not self._sites:
            raise ValueError("field_lrs requires managed CST sites")
        for group in optimizer.param_groups:
            _field_lrs.configure_group(
                self,
                group,
                default=self._default_field_lrs,
                default_lr=optimizer.defaults["lr"],
            )
        self.state_adapter = state_adapter or (
            default_state_adapter(optimizer) if self._sites else OptimizerStateAdapter()
        )
        self._validate_groups(optimizer.param_groups)
        self._state_specs = field_specs(
            optimizer, self.state_adapter.vector_keys, state_specs
        )
        bind_atom_states(optimizer, self._sites, self._state_specs)
        # Initialize PyTorch's scheduler and step-hook infrastructure, then
        # share the actual groups and state rather than copying their contents.
        super().__init__(optimizer.param_groups, optimizer.defaults)
        self.base_optimizer = optimizer
        self._sync_from_base()
        self._bound_parameters = {site: site.atoms.p for site in self._sites}
        # Every atom site uses one coordinate-update dispatcher. Kernel and
        # Geometry select the implementation; optimizer code has no Polar branch.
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

    def _sync_from_base(self):
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state
        self.defaults = self.base_optimizer.defaults

    def _validate_groups(self, groups):
        _field_lrs.validate_groups(self, groups)
        cached = self.__dict__.get("_group_validation")
        if cached is not None:
            if cached.current(self, groups):
                return cached.mapping
            if cached.structural_current(self, groups):
                atom_ids = None
                all_valid = True
                for group in groups:
                    if (
                        type(group) is not dict
                        or any(type(key) is not str for key in group)
                        or type(group.get("differentiable", False)) is not bool
                        or group.get("differentiable", False)
                    ):
                        all_valid = False
                        break
                    if "amplitude_weight_decay" in group:
                        decay = group["amplitude_weight_decay"]
                        raw_decay = group.get("weight_decay", 0)
                        rate = group.get("lr")
                        if atom_ids is None:
                            atom_ids = {id(site.atoms.p) for site in self._sites}
                        if (
                            not self._allows_amplitude_decay
                            or type(decay) not in (int, float)
                            or not math.isfinite(decay)
                            or decay < 0
                            or not any(id(p) in atom_ids for p in group["params"])
                            or type(raw_decay) not in (int, float)
                            or raw_decay != 0
                            or type(rate) not in (int, float)
                            or not math.isfinite(rate)
                            or rate < 0
                            or rate * decay > 1
                        ):
                            all_valid = False
                            break
                if all_valid:
                    refreshed = cached.with_updated_group_versions(groups)
                    if refreshed is not None:
                        self._group_validation = refreshed
                        return refreshed.mapping
        names = {id(p): name for name, p in self.model.named_parameters()}
        atom_ids = {id(site.atoms.p) for site in self._sites}
        # Build the live lookup while checking ownership and uniqueness. It is
        # invocation-local: user hooks may replace groups before Adam runs.
        by_parameter = {}
        for group in groups:
            if "amplitude_weight_decay" in group:
                decay = group["amplitude_weight_decay"]
                if not self._allows_amplitude_decay:
                    raise ValueError("amplitude_weight_decay requires exact AdamW")
                if (
                    type(decay) not in (int, float)
                    or not math.isfinite(decay)
                    or decay < 0
                ):
                    raise ValueError(
                        "amplitude_weight_decay must be a finite nonnegative Python scalar"
                    )
                if not any(id(p) in atom_ids for p in group["params"]):
                    raise ValueError("amplitude_weight_decay requires an atom group")
                raw_decay = group.get("weight_decay", 0)
                if type(raw_decay) not in (int, float) or raw_decay != 0:
                    raise ValueError(
                        "amplitude_weight_decay requires raw weight_decay=0"
                    )
                rate = group["lr"]
                if (
                    type(rate) not in (int, float)
                    or not math.isfinite(rate)
                    or rate < 0
                    or rate * decay > 1
                ):
                    raise ValueError(
                        "lr * amplitude_weight_decay must be in [0, 1] with finite Python lr"
                    )
            if group.get("differentiable", False):
                raise ValueError(
                    "CSTOptimizer does not support differentiable optimizer steps"
                )
            for p in group["params"]:
                if id(p) not in names:
                    raise ValueError("optimizer parameter is not owned by model")
                if id(p) in by_parameter:
                    raise ValueError("optimizer parameters must be unique")
                by_parameter[id(p)] = group
        owners = set()
        for site in self._sites:
            if id(site.atoms.p) in owners:
                raise ValueError("an atom table cannot have multiple CST policy owners")
            owners.add(id(site.atoms.p))
            for chart in site.cst_charts():
                if (
                    chart.trainable
                    and type(chart.geometry.spec) is not EuclideanGeometrySpec
                ):
                    raise ValueError(
                        "trainable non-Euclidean charts need a chart update policy"
                    )

        if hasattr(self, "base_optimizer") and self.check_finite is False:
            self._group_validation = _group_validation.prepare(
                self, groups, by_parameter
            )
        else:
            self.__dict__.pop("_group_validation", None)
        return by_parameter

    def add_param_group(self, param_group):
        if not hasattr(self, "base_optimizer"):
            return super().add_param_group(param_group)
        group = dict(param_group)
        params = group["params"]
        group["params"] = [params] if isinstance(params, torch.Tensor) else list(params)
        _field_lrs.configure_group(
            self, group, default=self._default_field_lrs, default_lr=self.defaults["lr"]
        )
        self._validate_groups([*self.param_groups, group])
        validate_binding(
            self.base_optimizer,
            self._sites,
            self._state_specs,
            groups=[*self.param_groups, group],
        )
        self.base_optimizer.add_param_group(group)
        bind_atom_states(self.base_optimizer, self._sites, self._state_specs)
        self.__dict__.pop("_fused_fourier_cache", None)
        self.__dict__.pop("_group_validation", None)
        self._sync_from_base()

    def zero_grad(self, set_to_none: bool = True):
        return self.base_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        from torchcst._backends.torch import finite

        loss = None
        if closure is not None:
            # Evaluate once before projection/snapshot, at the current point.
            # Standard SGD/Adam-family steps only use the closure's result.
            with torch.enable_grad():
                loss = closure()
        # A closure executes outside this scope: only optimizer value checks
        # are optional. Model/geometry calls made by the closure keep theirs.
        with finite.checking(self.check_finite):
            return self._step_impl(loss, has_closure=closure is not None)

    def _step_impl(self, loss, *, has_closure):
        from torchcst._backends.torch.kernels import execution as _kernel

        if any(
            "amplitude_weight_decay" in group or group.get("field_lrs")
            for group in self.param_groups
        ):
            return self._step_with_prepared_atoms(loss, has_closure=has_closure)
        groups = self._validate_groups(self.param_groups)
        active = []
        for site, point in self._bound_parameters.items():
            if site.atoms.p is not point:
                raise RuntimeError("atom Parameter was replaced; rebuild CSTOptimizer")
            group = groups.get(id(point))
            if group is None or point.grad is None:
                continue
            rate = group["lr"]
            if isinstance(rate, torch.Tensor) or not math.isfinite(rate) or rate < 0:
                raise ValueError(
                    "CST learning rates must be finite nonnegative Python scalars"
                )
            if group.get("capturable", False):
                raise ValueError(
                    "CST coordinate policies do not yet support CUDA Graph capture"
                )
            if point.grad.is_sparse:
                raise ValueError(
                    "CST coordinate policies require strided atom gradients"
                )
            active.append((site, point, rate))
        # Check before base optimizer mutates any parameter or state.
        from torchcst._backends.torch import finite

        if finite.checks_enabled():
            gradients = []
            for group in self.param_groups:
                for point in group["params"]:
                    if point.grad is not None:
                        grad = point.grad
                        values = grad.coalesce().values() if grad.is_sparse else grad
                        gradients.append(values)
            if finite.first_nonfinite(gradients) is not None:
                raise FloatingPointError("non-finite parameter gradient")
            del gradients  # Release temporary sparse values before Adam.
        old_points = []
        for site, point, rate in active:
            projected = _kernel.project_parameter_gradient(
                site.kernel, *site.cst_charts(), point, point.grad
            )
            if projected.shape != point.shape:
                raise ValueError("projected atom gradient has the wrong shape")
            if self.check_finite and not bool(torch.isfinite(projected).all()):
                raise FloatingPointError("non-finite projected atom gradient")
            old = point.detach().clone()
            plan = None
            if rate != 0:
                from torchcst.operators.atom_update import AtomUpdateInputs

                inputs = AtomUpdateInputs(old, rate)
                binding = self._update_bindings[site]
                plan = self._update_dispatcher.prepare(binding, inputs).plan
            if projected is not point.grad:
                point.grad.copy_(projected)
            old_points.append((site, point, rate, old, plan))
        if not has_closure:
            result = self.base_optimizer.step()
        else:
            result = self.base_optimizer.step(closure=lambda: loss)
        self._sync_from_base()
        for site, point, rate, old, plan in old_points:
            if rate == 0:
                continue
            from torchcst.operators.atom_update import AtomUpdateInputs

            new = self._update_dispatcher.run(
                self._update_bindings[site], AtomUpdateInputs(old, rate), plan=plan
            )
            if new.shape != point.shape:
                raise ValueError("updated atom parameters have the wrong shape")
            if self.check_finite and not bool(torch.isfinite(new).all()):
                raise FloatingPointError("non-finite CST parameter update")
            self.state_adapter.transport(site, old, new, self.state.get(point, {}))
        return loss if has_closure else result

    def _step_with_prepared_atoms(
        self,
        loss,
        *,
        has_closure,
        allow_fused_fourier=False,
        is_rmsprop=False,
    ):
        """Prepare active atoms after user pre-hooks, before the base proposal.

        A final, temporary base pre-hook observes the settings and gradients
        actually used by the base optimizer. It never replaces groups or reruns the user's
        closure. Ordinary parameters therefore keep their ordinary update.
        """
        import torch.optim.optimizer as _optim_base

        def _remaining_groups(param_groups, fused_ids):
            remaining = []
            for group in param_groups:
                kept = [p for p in group["params"] if id(p) not in fused_ids]
                if kept:
                    remaining.append(
                        group
                        if len(kept) == len(group["params"])
                        else {**group, "params": kept}
                    )
            return remaining

        def _run_health_check(base_opt):
            health_check = getattr(
                base_opt, "_accelerator_graph_capture_health_check", None
            )
            if health_check is None:
                health_check = getattr(
                    base_opt, "_cuda_graph_capture_health_check", None
                )
            if health_check is not None:
                health_check()

        base = self.base_optimizer
        has_base_hooks = bool(
            base._optimizer_step_pre_hooks
            or base._optimizer_step_post_hooks
            or getattr(_optim_base, "_global_optimizer_pre_hooks", None)
            or getattr(_optim_base, "_global_optimizer_post_hooks", None)
        )
        if allow_fused_fourier and not has_base_hooks:
            _run_health_check(base)
            if self.check_finite is False and try_run_fused_fourier_fast_path(
                self,
                base.param_groups,
                is_rmsprop=is_rmsprop,
                require_all_params=True,
            ):
                step_code = getattr(base, "_optimizer_step_code", None)
                if step_code is not None:
                    step_code()
                return loss if has_closure else None
            groups = self._validate_groups(base.param_groups)
            protected = {
                key
                for key, group in groups.items()
                if "amplitude_weight_decay" in group
            }
            fused_fourier = []
            prepared = prepare_atom_steps(
                self,
                groups,
                param_groups=base.param_groups,
                protected=protected,
                fused_fourier=fused_fourier,
            )
            result = None
            if fused_fourier:
                fused_ids = {id(item.point) for item in fused_fourier}
                remaining = _remaining_groups(base.param_groups, fused_ids)
                if remaining:
                    orig_groups = base.param_groups
                    base.param_groups = remaining
                    try:
                        if has_closure:
                            result = base.step(closure=lambda: loss)
                        else:
                            result = base.step()
                    finally:
                        base.param_groups = orig_groups
                else:
                    step_code = getattr(base, "_optimizer_step_code", None)
                    if step_code is not None:
                        step_code()
            else:
                if has_closure:
                    result = base.step(closure=lambda: loss)
                else:
                    result = base.step()
            self._sync_from_base()
            if prepared:
                finish_atom_steps(self, prepared)
            if fused_fourier:
                run_fused_fourier_steps(self, fused_fourier, is_rmsprop=is_rmsprop)
            return loss if has_closure else result

        initial_groups = self._validate_groups(self.param_groups)
        protected = {
            key
            for key, group in initial_groups.items()
            if "amplitude_weight_decay" in group
        }
        del initial_groups
        prepared = []
        fused_fourier = []
        guard_called = False
        orig_groups = None
        replay_closure = (lambda: loss) if has_closure else None

        def prepare_before_proposal(base_opt, args, kwargs):
            nonlocal guard_called, orig_groups
            if (
                len(args) != 1
                or args[0] is not base_opt
                or kwargs.get("closure") is not replay_closure
            ):
                raise ValueError("optimizer hooks must not replace the closure")
            groups = self._validate_groups(base_opt.param_groups)
            prepared.extend(
                prepare_atom_steps(
                    self,
                    groups,
                    param_groups=base_opt.param_groups,
                    protected=protected,
                    fused_fourier=fused_fourier if allow_fused_fourier else None,
                )
            )
            if fused_fourier:
                _run_health_check(base_opt)
                fused_ids = {id(item.point) for item in fused_fourier}
                orig_groups = base_opt.param_groups
                base_opt.param_groups = _remaining_groups(orig_groups, fused_ids)
            guard_called = True

        def restore_after_proposal(base_opt, args, kwargs):
            nonlocal orig_groups
            if orig_groups is not None:
                base_opt.param_groups = orig_groups
                orig_groups = None

        # Registered last, after existing user pre-hooks; always remove it,
        # including on invalid settings, hook exceptions or base optimizer failures.
        handle = base.register_step_pre_hook(prepare_before_proposal)
        post_handle = None
        if allow_fused_fourier:
            post_handle = base.register_step_post_hook(restore_after_proposal)
            base._optimizer_step_post_hooks.move_to_end(post_handle.id, last=False)
        try:
            if has_closure:
                result = base.step(closure=replay_closure)
            else:
                result = base.step()
        finally:
            handle.remove()
            if post_handle is not None:
                post_handle.remove()
            if orig_groups is not None:
                base.param_groups = orig_groups
        if not guard_called:
            raise RuntimeError(
                "base optimizer must execute its standard step pre-hooks"
            )
        self._sync_from_base()
        if prepared:
            finish_atom_steps(self, prepared)
        if fused_fourier:
            run_fused_fourier_steps(self, fused_fourier, is_rmsprop=is_rmsprop)
        return loss if has_closure else result

    def _manifest(self):
        names = {id(p): name for name, p in self.model.named_parameters()}
        return {
            "version": 3,
            "optimizer_type": f"{type(self.base_optimizer).__module__}.{type(self.base_optimizer).__qualname__}",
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

    def state_dict(self):
        result = super().state_dict()
        result["cst"] = self._manifest()
        fields = _field_lrs.manifest(self, self.param_groups)
        if fields is not None:
            result["cst_fields"] = fields
        return result

    def get_field_lrs(self):
        """Return current effective overrides for each group (unspecified fields use lr)."""
        return _field_lrs.current_rates(self)

    def load_state_dict(self, state_dict):
        if state_dict.get("cst") != self._manifest():
            raise ValueError("CST optimizer checkpoint contract differs")
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved["params"]) != len(current["params"])
            for saved, current in zip(saved_groups, self.param_groups)
        ):
            raise ValueError("optimizer parameter groups differ from checkpoint")
        prospective = []
        for saved, current in zip(saved_groups, self.param_groups):
            prospective.append(dict(saved, params=current["params"]))
            for index, point in zip(saved["params"], current["params"]):
                for key, value in state_dict["state"].get(index, {}).items():
                    if (
                        isinstance(value, torch.Tensor)
                        and key
                        in {
                            *self.state_adapter.vector_keys,
                            "exp_avg_sq",
                            "max_exp_avg_sq",
                            "exp_inf",
                            "square_avg",
                            "sum",
                            "acc_delta",
                            "step_size",
                        }
                        and value.shape != point.shape
                    ):
                        raise ValueError(f"optimizer state {key!r} has the wrong shape")
        self._validate_groups(prospective)
        _field_lrs.validate_checkpoint(self, state_dict, prospective)
        payload = {
            key: value
            for key, value in state_dict.items()
            if key not in ("cst", "cst_fields")
        }
        super().load_state_dict(payload)
        self.base_optimizer.state = self.state
        self.base_optimizer.param_groups = self.param_groups
        bind_atom_states(
            self.base_optimizer, self._sites, self._state_specs, restored=True
        )
        self.__dict__.pop("_fused_fourier_cache", None)
        self.__dict__.pop("_group_validation", None)
        self._sync_from_base()


# Prepared validation may specialize only the original wrapper callbacks.
_seal_functions(globals())
