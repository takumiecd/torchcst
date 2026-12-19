"""A blockwise Adam proposal bound to the balanced arc atom tables."""

import math

import torch
from torch import nn

from torchcst.atoms import OptimizerFieldSpec
from torchcst.kernels import BalancedArcSpec
from torchcst.nn import CSTLinear

from .optimizer import CSTOptimizer
from .state import OptimizerStateAdapter

_SHAPES = {"ma": (1, 1), "mz": (4, 1), "va": (1, 1), "vz": (4, 4), "previous": (5,)}


def _validate(group):
    lr = group["lr"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr < 0:
        raise ValueError("lr must be finite and nonnegative")
    betas = group["betas"]
    if (
        not isinstance(betas, tuple)
        or len(betas) != 2
        or any(type(b) not in (int, float) or not 0 <= b < 1 for b in betas)
    ):
        raise ValueError("betas must be two values in [0, 1)")
    if group["cooperation"] not in ("none", "smooth", "pair"):
        raise ValueError("cooperation must be 'none', 'smooth' or 'pair'")


def _validate_history(p, history):
    if not history:
        return
    if (
        set(history) != set(_SHAPES) | {"step"}
        or type(history["step"]) is not int
        or history["step"] < 0
    ):
        raise ValueError("invalid balanced arc history")
    for name, shape in _SHAPES.items():
        value = history[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != (len(p), *shape)
            or not value.is_floating_point()
            or value.layout != torch.strided
        ):
            raise ValueError(f"invalid balanced arc history field {name}")


class _ArcProposal(torch.optim.Optimizer):
    def __init__(self, sites, defaults):
        self.sites = {site.atoms.p: site for site in sites}
        super().__init__(list(self.sites), defaults)

    @torch.no_grad()
    def step(self, closure=None):
        from torchcst._backends.torch.updates.arc_adam import propose

        loss = closure() if closure is not None else None
        active = []
        for group in self.param_groups:
            _validate(group)
            for p in group["params"]:
                site = self.sites[p]
                if p.grad is None:
                    continue
                if p.dtype not in (torch.float32, torch.float64):
                    raise ValueError("balanced_arc requires float32 or float64")
                _validate_history(p, self.state[p])
                active.append((group, p, site))
        for group, p, site in active:
            with torch.autocast(device_type=p.device.type, enabled=False):
                result = propose(
                    p,
                    p.grad,
                    (site.out_features, site.in_features),
                    self.state[p],
                    lr=group["lr"],
                    betas=group["betas"],
                    cooperation=group["cooperation"],
                )
                p.copy_(result)
        return loss


class BalancedArcAdam(CSTOptimizer):
    """Optimize only the balanced arc atom tables in a module.

    Pass a CSTLinear or a module containing several such layers. Use a separate
    optimizer for all other parameters. The optional correction affects the
    current displacement after updating the two independent histories.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        cooperation: str = "none",
        check_finite: bool = True,
    ):
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        sites = [
            site
            for site in model.modules()
            if isinstance(site, CSTLinear)
            and type(site.kernel.spec.parameterization) is BalancedArcSpec
        ]
        if not sites:
            raise ValueError("BalancedArcAdam requires a balanced_arc CSTLinear")
        defaults = dict(lr=lr, betas=betas, cooperation=cooperation)
        _validate(defaults)
        super().__init__(
            _ArcProposal(sites, defaults),
            model=model,
            state_adapter=OptimizerStateAdapter(),
            state_specs={name: OptimizerFieldSpec(0) for name in _SHAPES},
            check_finite=check_finite,
        )

    def add_param_group(self, param_group):
        if hasattr(self, "base_optimizer"):
            raise ValueError(
                "BalancedArcAdam binds all balanced arc tables at construction"
            )
        super().add_param_group(param_group)

    def _manifest(self):
        return {
            **super()._manifest(),
            "arc_axes": [
                (site.out_features, site.in_features)
                for site in self.base_optimizer.sites.values()
            ],
        }

    def load_state_dict(self, state_dict):
        for group, current in zip(state_dict["param_groups"], self.param_groups):
            _validate(group)
            for index, p in zip(group["params"], current["params"]):
                _validate_history(p, state_dict["state"].get(index, {}))
        super().load_state_dict(state_dict)
