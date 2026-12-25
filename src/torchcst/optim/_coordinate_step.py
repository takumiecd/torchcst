"""Shared coordinate math for native and wrapped optimizer lifecycles.

These routines neither invoke an optimizer.step() nor install hooks. They project
and snapshot active atoms before a proposal, then retract and transport afterward.
"""

import math
from dataclasses import dataclass

import torch

from torchcst.nn import CSTModule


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


def _is_default_fourier_adapter(optimizer, *, is_rmsprop: bool) -> bool:
    from .state import OptimizerStateAdapter

    adapter = getattr(optimizer, "state_adapter", None)
    if type(adapter) is not OptimizerStateAdapter:
        return False
    allowed = {"momentum_buffer", "grad_avg"} if is_rmsprop else {"exp_avg"}
    return set(adapter.vector_keys).issubset(allowed)


def _fourier_field_ratios(raw_ratios) -> tuple[float, float, float, float, float]:
    if not raw_ratios:
        return (1.0, 1.0, 1.0, 1.0, 1.0)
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
        {"step", "square_avg"} if is_rmsprop else {"step", "exp_avg", "exp_avg_sq"}
    )
    if set(st.keys()) != expected_keys:
        return False
    step = st.get("step")
    if (
        not isinstance(step, torch.Tensor)
        or step.ndim != 0
        or step.numel() != 1
    ):
        return False
    if step.is_cuda:
        if step.device != point.device or step.dtype not in (
            torch.float32,
            torch.float64,
            torch.int64,
        ):
            return False
    elif group.get("capturable", False):
        return False
    keys = ("square_avg",) if is_rmsprop else ("exp_avg", "exp_avg_sq")
    for key in keys:
        buf = st.get(key)
        if (
            not isinstance(buf, torch.Tensor)
            or not buf.is_contiguous()
            or buf.device != point.device
            or buf.dtype != point.dtype
            or buf.shape != point.shape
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
    ):
        return False
    if (
        not point.is_cuda
        or not point.is_contiguous()
        or point.dtype not in (torch.float32, torch.float64)
        or point.ndim != 2
        or point.shape[1] != 5
        or widths[0] < 8
        or widths[0] % 4 != 0
        or widths[1] < 8
        or widths[1] % 4 != 0
    ):
        return False
    grad = point.grad
    if (
        grad is None
        or grad.is_sparse
        or grad.layout != torch.strided
        or grad.device != point.device
        or grad.dtype != point.dtype
        or grad.shape != point.shape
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
    from torchcst._backends.torch.kernels import execution as _kernel
    from torchcst.operators.atom_update import AtomUpdateInputs

    prepared = []
    # The finite checker returns immediately in unchecked mode. Avoid
    # preparing its input list (and coalescing sparse gradients) too.
    if finite.checks_enabled():
        gradients = [
            p.grad.coalesce().values() if p.grad.is_sparse else p.grad
            for group in param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if finite.first_nonfinite(gradients) is not None:
            raise FloatingPointError("non-finite parameter gradient")
        del gradients
    for site, point in optimizer._bound_parameters.items():
        if site.atoms.p is not point:
            raise RuntimeError("atom Parameter was replaced; rebuild CSTOptimizer")
        group = groups.get(id(point))
        if group is None:
            continue
        from ._field_lrs import proposal_ratios

        field_ratios = proposal_ratios(site, group)
        raw_decay = group.get("weight_decay", 0)
        if id(point) in protected and (
            type(raw_decay) not in (int, float) or raw_decay != 0
        ):
            raise ValueError("amplitude decay requires raw weight_decay=0")
        widths = getattr(optimizer, "_fourier_widths", {}).get(site)
        if widths:
            from ._fourier_options import validate_group

            validate_group(group)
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
            options = getattr(optimizer, "_fourier_options", None)
            is_rmsprop = "betas" not in group
            if fused_fourier is not None and _can_use_fused_fourier_cuda(
                optimizer, point, group, widths, options, is_rmsprop=is_rmsprop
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
                options is not None
                and not (
                    options.movement_penalty > 0
                    or options.transport_first
                    or options.transport_second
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
            from ._field_lrs import apply

            apply(step.point, step.previous, step.field_ratios)
        if group is not None and group.get("amplitude_weight_decay"):
            fourier_moments.decay_amplitude(step.point, step.previous, group)
        if step.fourier_skip_retraction:
            if finite.first_nonfinite((step.point,)) is not None:
                raise FloatingPointError("non-finite CST parameter update")
            if optimizer.check_finite:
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
    from torchcst._backends.cuda.algorithms.split_fourier_update.executor import (
        fused_cst_adam_foreach_step,
        fused_cst_adam_step,
        fused_cst_rmsprop_foreach_step,
        fused_cst_rmsprop_step,
    )
    from torchcst._backends.torch import finite

    options = optimizer._fourier_options
    penalty = float(options.movement_penalty)
    transport_first = bool(options.transport_first)
    transport_second = bool(options.transport_second)
    check_finite = finite.checks_enabled()

    entries = []
    state_tensors = []
    for item in fused_steps:
        p = item.point
        st = optimizer.state[p]
        if len(st) == 0:
            on_device = item.capturable or item.fused
            st["step"] = (
                torch.zeros((), dtype=torch.float32, device=p.device)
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
            step_tensor = step
            step_val = 0.0
        else:
            step.add_(1)
            step_tensor = None
            step_val = float(step.item())
        g = item.grad if item.grad.is_contiguous() else item.grad.contiguous()
        entries.append((item, p, g, st, step_tensor, step_val))
        if check_finite:
            if is_rmsprop:
                state_tensors.append(st["square_avg"])
            else:
                state_tensors.append(st["exp_avg"])
                state_tensors.append(st["exp_avg_sq"])

    if len(entries) == 1:
        item, p, g, st, step_tensor, step_val = entries[0]
        if is_rmsprop:
            fused_cst_rmsprop_step(
                p,
                g,
                st["square_avg"],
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
            fused_cst_adam_step(
                p,
                g,
                st["exp_avg"],
                st["exp_avg_sq"],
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
            )
    else:
        p_list = [p for _, p, _, _, _, _ in entries]
        g_list = [g for _, _, g, _, _, _ in entries]
        step_tensors = [step_tensor for _, _, _, _, step_tensor, _ in entries]
        step_vals = [step_val for _, _, _, _, _, step_val in entries]
        lrs = [item.lr for item, *_ in entries]
        epses = [item.eps for item, *_ in entries]
        n_outs = [item.widths[0] for item, *_ in entries]
        n_ins = [item.widths[1] for item, *_ in entries]
        field_ratios_list = [item.field_ratios for item, *_ in entries]

        if is_rmsprop:
            v_list = [st["square_avg"] for _, _, _, st, _, _ in entries]
            alphas = [item.alpha for item, *_ in entries]
            fused_cst_rmsprop_foreach_step(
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
                field_ratios_list=field_ratios_list,
            )
        else:
            m_list = [st["exp_avg"] for _, _, _, st, _, _ in entries]
            v_list = [st["exp_avg_sq"] for _, _, _, st, _, _ in entries]
            beta1s = [item.beta1 for item, *_ in entries]
            beta2s = [item.beta2 for item, *_ in entries]
            amp_decays = [item.amplitude_weight_decay for item, *_ in entries]
            fused_cst_adam_foreach_step(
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
                field_ratios_list=field_ratios_list,
            )

    if check_finite:
        if finite.first_nonfinite([item.point for item in fused_steps]) is not None:
            raise FloatingPointError("non-finite CST parameter update")
        if finite.first_nonfinite(state_tensors) is not None:
            raise FloatingPointError("non-finite Split Fourier optimizer state")
