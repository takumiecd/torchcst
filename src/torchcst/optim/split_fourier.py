"""Optional Adam direction correction for paired Split Fourier projections."""

import math

import torch

from torchcst.kernels import SplitFourierSpec
from torchcst.nn import CSTLinear


def _pair(query, key):
    if not all(
        isinstance(layer, CSTLinear)
        and type(layer.kernel.spec.parameterization) is SplitFourierSpec
        for layer in (query, key)
    ):
        raise TypeError("expected two split_fourier CSTLinear layers")
    q, k = query.atoms.p, key.atoms.p
    n = query.in_features
    if (
        query.out_features != n
        or key.in_features != n
        or key.out_features != n
        or q.shape != k.shape
        or q.dtype != k.dtype
        or q.device != k.device
    ):
        raise ValueError(
            "each Q/K pair needs matching square grids, atom counts, dtypes and devices"
        )
    if q is k:
        raise ValueError("Q and K must own distinct atom tables")
    return {"params": [q, k], "fourier_width": n}


def _validate(group):
    if group.get("direction", "power") not in ("current", "power"):
        raise ValueError("direction must be current or power")
    if (
        group.get("weight_decay", 0)
        or group.get("amsgrad")
        or group.get("maximize")
        or group.get("differentiable")
    ):
        raise ValueError(
            "SplitFourierAdam requires ordinary minimizing Adam without weight decay"
        )
    if not math.isfinite(group["eps"]) or group["eps"] <= 0:
        raise ValueError("eps must be finite and positive")
    if (
        not isinstance(group["lr"], (int, float))
        or not math.isfinite(group["lr"])
        or group["lr"] < 0
    ):
        raise ValueError("lr must be a finite nonnegative number")
    if (
        len(group["params"]) != 2
        or len(group["betas"]) != 2
        or not all(0 <= b < 1 for b in group["betas"])
    ):
        raise ValueError("invalid paired Adam group")


class SplitFourierAdam(torch.optim.Adam):
    """Adam with a joint direction correction per (query, key) layer pair.

    "current" uses the preconditioned current gradient and the joint Adam
    radius in the Adam metric. "power" retains the original Fourier mixture.

    Supply an iterable of disjoint pairs after placing the model. Other weights
    use a separate optimizer. Only pairs with both gradients receive a correction.
    A single active table takes its ordinary Adam step. For an uncorrected run
    use torch.optim.Adam on the same parameters.
    """

    def __init__(
        self,
        pairs,
        *,
        lr=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        direction="power",
        capturable=False,
        fused=None,
    ):
        groups = [dict(_pair(q, k), direction=direction) for q, k in pairs]
        super().__init__(
            groups, lr=lr, betas=betas, eps=eps, capturable=capturable, fused=fused
        )
        for group in self.param_groups:
            _validate(group)
        self._bound = True
        # GradScaler must unscale p.grad before the instantaneous proposal.
        self._step_supports_amp_scaling = False

    def add_param_group(self, param_group):
        if getattr(self, "_bound", False):
            raise ValueError("supply all Q/K pairs at construction")
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups):
            raise ValueError("Q/K pair count differs")
        for saved, live in zip(groups, self.param_groups, strict=True):
            _validate(saved)
            if saved.get("direction", "power") != live.get("direction", "power"):
                raise ValueError("direction differs from checkpoint")
            if saved.get("fourier_width") != live["fourier_width"]:
                raise ValueError("Q/K width differs from checkpoint")
            for key, p in zip(saved["params"], live["params"], strict=True):
                state = state_dict["state"].get(key)
                if state and (
                    "step" not in state
                    or any(
                        name not in state or state[name].shape != p.shape
                        for name in ("exp_avg", "exp_avg_sq")
                    )
                ):
                    raise ValueError("invalid Q/K Adam state")
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure=None):
        from torchcst._backends.torch.updates.fourier_metric import correct_metric
        from torchcst._backends.torch.updates.fourier_power import correct_pair

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        active = []
        for group in self.param_groups:
            _validate(group)
            q, k = group["params"]
            if (
                q.dtype not in (torch.float32, torch.float64)
                or q.dtype != k.dtype
                or q.device != k.device
            ):
                raise ValueError(
                    "each pair must share a device and float32 or float64 dtype"
                )
            if q.grad is not None and k.grad is not None:
                active.append((group, (q.clone(), k.clone())))
        super().step()
        for group, old in active:
            if group.get("direction", "power") == "current":
                correct_metric(group, self.state, old)
            else:
                correct_pair(group, self.state, old)
        return loss
