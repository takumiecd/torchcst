"""Optional Adam direction and trust-region updates for Split Fourier projections."""

import math

import torch
from torch.optim.optimizer import _get_scalar_dtype

from torchcst.kernels import SplitFourierSpec
from torchcst.nn import CSTLinear

TRUST_MODES = ("lambda_reg", "tr_wscale", "tr_gain", "tr_gain_sq")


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


def _layer(layer):
    if not (
        isinstance(layer, CSTLinear)
        and type(layer.kernel.spec.parameterization) is SplitFourierSpec
    ):
        raise TypeError("expected split_fourier CSTLinear layers")
    return {
        "params": [layer.atoms.p],
        "fourier_out_width": layer.out_features,
        "fourier_in_width": layer.in_features,
    }


def _validate_adam_common(group, *, expected_params, label):
    if (
        group.get("weight_decay", 0)
        or group.get("amsgrad")
        or group.get("maximize")
        or group.get("differentiable")
    ):
        raise ValueError(
            f"{label} requires ordinary minimizing Adam without weight decay"
        )
    if (
        not isinstance(group["eps"], (int, float))
        or isinstance(group["eps"], bool)
        or not math.isfinite(group["eps"])
        or group["eps"] <= 0
    ):
        raise ValueError("eps must be finite and positive")
    if (
        not isinstance(group["lr"], (int, float))
        or isinstance(group["lr"], bool)
        or not math.isfinite(group["lr"])
        or group["lr"] < 0
    ):
        raise ValueError("lr must be a finite nonnegative number")
    if (
        len(group["params"]) != expected_params
        or len(group["betas"]) != 2
        or not all(
            isinstance(b, (int, float)) and not isinstance(b, bool) and 0 <= b < 1
            for b in group["betas"]
        )
    ):
        raise ValueError(f"invalid {label} group")


def _validate(group):
    if group.get("direction", "power") not in ("current", "power"):
        raise ValueError("direction must be current or power")
    _validate_adam_common(group, expected_params=2, label="SplitFourierAdam")


def _validate_trust(group):
    if group.get("mode") not in TRUST_MODES:
        raise ValueError(f"mode must be one of {TRUST_MODES}")
    lam = group.get("lam", 1.0)
    if (
        not isinstance(lam, (int, float))
        or isinstance(lam, bool)
        or not math.isfinite(lam)
        or lam < 0
    ):
        raise ValueError("lam must be a finite nonnegative number")
    for key in ("fourier_out_width", "fourier_in_width"):
        width = group.get(key)
        if (
            not isinstance(width, int)
            or isinstance(width, bool)
            or width < 8
            or width % 4 != 0
        ):
            raise ValueError(f"{key} must be an integer >= 8 divisible by 4")
    _validate_adam_common(group, expected_params=1, label="SplitFourierTrustAdam")


def _state_cuda_ready(p, state, group):
    st = state.get(p)
    if not st:
        return True
    m = st.get("exp_avg")
    v = st.get("exp_avg_sq")
    step = st.get("step")
    if (
        m is None
        or v is None
        or step is None
        or not m.is_contiguous()
        or not v.is_contiguous()
        or m.device != p.device
        or v.device != p.device
        or m.dtype != p.dtype
        or v.dtype != p.dtype
        or m.shape != p.shape
        or v.shape != p.shape
        or step.ndim != 0
        or step.numel() != 1
    ):
        return False
    if step.is_cuda:
        return step.device == p.device and step.dtype in (
            torch.float32,
            torch.float64,
            torch.int64,
        )
    if group.get("capturable"):
        return False
    return True


def _can_use_cuda_pair(group, q, k, state):
    if group.get("fused") is False:
        return False
    if not (q.is_cuda and k.is_cuda):
        return False
    if q.grad is None or k.grad is None:
        return False
    if q.grad.is_sparse or k.grad.is_sparse:
        return False
    if (
        not q.is_contiguous()
        or not k.is_contiguous()
        or q.ndim != 2
        or q.shape[1] != 5
        or q.shape != k.shape
        or q.grad.dtype != q.dtype
        or k.grad.dtype != k.dtype
        or q.grad.device != q.device
        or k.grad.device != k.device
    ):
        return False
    return _state_cuda_ready(q, state, group) and _state_cuda_ready(k, state, group)


def _can_use_cuda_single(group, p, state):
    if group.get("fused") is False:
        return False
    if not p.is_cuda or p.grad is None or p.grad.is_sparse:
        return False
    if (
        not p.is_contiguous()
        or p.ndim != 2
        or p.shape[1] != 5
        or p.grad.dtype != p.dtype
        or p.grad.device != p.device
    ):
        return False
    return _state_cuda_ready(p, state, group)


def _ensure_adam_state(state, p, group):
    st = state[p]
    if len(st) == 0:
        is_fused = bool(group.get("fused"))
        st["step"] = (
            torch.zeros(
                (),
                dtype=_get_scalar_dtype(is_fused=is_fused),
                device=p.device,
            )
            if group.get("capturable") or is_fused
            else torch.tensor(0.0, dtype=_get_scalar_dtype(is_fused=False))
        )
        st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
    return st


def _bias_correction_fp64(beta, step, device):
    if beta == 0:
        return torch.ones((), device=device, dtype=torch.float64)
    return -torch.expm1(step.to(device=device, dtype=torch.float64) * math.log(beta))


def _diagonal_rect_fp64(p64, n_out, n_in):
    coef_out = -0.75 * n_out * n_out / (n_out * n_out - 1)
    coef_in = -0.75 * n_in * n_in / (n_in * n_in - 1)
    a2 = p64[:, 0].square()
    out_s, in_s = p64[:, 2], p64[:, 4]
    return torch.stack(
        (
            torch.ones_like(a2),
            a2 * (1.0 + coef_out * (2.0 * out_s).sin()),
            a2,
            a2 * (1.0 + coef_in * (2.0 * in_s).sin()),
            a2,
        ),
        dim=1,
    )


def _apply_trust_torch(group, history, old):
    """Exact Torch reference step for SplitFourierTrustAdam (CPU or fused=False)."""
    (p,) = group["params"]
    state = history[p]
    beta1, beta2 = group["betas"]
    lr = float(group["lr"])
    eps = float(group["eps"])
    n_out = group["fourier_out_width"]
    n_in = group["fourier_in_width"]
    mode = group["mode"]

    step = state["step"]
    bc1 = _bias_correction_fp64(beta1, step, p.device)
    bc2 = _bias_correction_fp64(beta2, step, p.device)
    m_hat = state["exp_avg"].to(torch.float64) / bc1
    v_denom = state["exp_avg_sq"].to(torch.float64).clamp_min(0.0).sqrt() / bc2.sqrt() + eps

    old64 = old.to(torch.float64)
    d_t = _diagonal_rect_fp64(old64, n_out, n_in)

    if mode == "lambda_reg":
        lam = float(group["lam"])
        delta = -lr * m_hat / (v_denom + lr * lam * d_t)
        p.copy_(old + delta.to(p.dtype))
        return

    p_adam = -lr * m_hat / v_denom
    if p.shape[0] == 0:
        p.copy_(old)
        return

    rho2 = n_out / (3.0 * p.shape[0])
    norm_d0_sq = p_adam[:, 0].square().sum() + rho2 * p_adam[:, 1:].square().sum()
    norm_dt_sq = (d_t * p_adam.square()).sum()
    s_w = torch.where(
        norm_dt_sq > 0,
        (norm_d0_sq / torch.where(norm_dt_sq > 0, norm_dt_sq, 1.0))
        .sqrt()
        .clamp_max(1.0),
        norm_dt_sq.new_ones(()),
    )

    if mode == "tr_wscale":
        scale = s_w
    else:
        e_sym = old64[:, 0].square().sum() / math.sqrt(n_out * n_in)
        if mode == "tr_gain":
            scale = s_w / e_sym.clamp_min(1.0).sqrt()
        else:  # tr_gain_sq
            scale = s_w / e_sym.clamp_min(1.0)

    p.copy_(old + (scale * p_adam).to(p.dtype))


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
        # Private per-group device scratch (never serialized into state_dict).
        self._cuda_scratch = {}
        for group_idx, group in enumerate(self.param_groups):
            q = group["params"][0]
            if q.is_cuda and group.get("fused") is not False:
                self._cuda_scratch[(group_idx, q.device.index)] = torch.zeros(
                    8, dtype=torch.float64, device=q.device
                )

    def _get_scratch(self, group_idx, device):
        key = (group_idx, device.index)
        buf = self._cuda_scratch.get(key)
        if buf is None:
            buf = torch.zeros(8, dtype=torch.float64, device=device)
            self._cuda_scratch[key] = buf
        return buf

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
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        fused_groups = []
        fallback_groups = []
        fallback_active = []
        for group_idx, group in enumerate(self.param_groups):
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
            if _can_use_cuda_pair(group, q, k, self.state):
                fused_groups.append((group_idx, group))
            elif q.grad is not None or k.grad is not None:
                fallback_groups.append(group)
                if q.grad is not None and k.grad is not None:
                    fallback_active.append((group, (q.clone(), k.clone())))

        if fused_groups:
            from torchcst._backends.cuda.algorithms.split_fourier_update import (
                fused_current_pair_step,
                fused_power_pair_step,
            )

            for group_idx, group in fused_groups:
                q, k = group["params"]
                sq = _ensure_adam_state(self.state, q, group)
                sk = _ensure_adam_state(self.state, k, group)
                gq = q.grad if q.grad.is_contiguous() else q.grad.contiguous()
                gk = k.grad if k.grad.is_contiguous() else k.grad.contiguous()
                scratch = self._get_scratch(group_idx, q.device)
                beta1, beta2 = group["betas"]
                if group.get("direction", "power") == "current":
                    fused_current_pair_step(
                        q,
                        k,
                        gq,
                        gk,
                        sq["exp_avg"],
                        sk["exp_avg"],
                        sq["exp_avg_sq"],
                        sk["exp_avg_sq"],
                        sq["step"],
                        sk["step"],
                        scratch,
                        lr=float(group["lr"]),
                        beta1=float(beta1),
                        beta2=float(beta2),
                        eps=float(group["eps"]),
                    )
                else:
                    fused_power_pair_step(
                        q,
                        k,
                        gq,
                        gk,
                        sq["exp_avg"],
                        sk["exp_avg"],
                        sq["exp_avg_sq"],
                        sk["exp_avg_sq"],
                        sq["step"],
                        sk["step"],
                        scratch,
                        lr=float(group["lr"]),
                        beta1=float(beta1),
                        beta2=float(beta2),
                        eps=float(group["eps"]),
                        width_n=int(group["fourier_width"]),
                    )

        if fallback_groups:
            all_groups = self.param_groups
            try:
                self.param_groups = fallback_groups
                super().step()
            finally:
                self.param_groups = all_groups
            if fallback_active:
                from torchcst._backends.torch.updates.fourier_metric import (
                    correct_metric,
                )
                from torchcst._backends.torch.updates.fourier_power import correct_pair

                for group, old in fallback_active:
                    if group.get("direction", "power") == "current":
                        correct_metric(group, self.state, old)
                    else:
                        correct_pair(group, self.state, old)

        return loss


class SplitFourierTrustAdam(torch.optim.Adam):
    """Single-layer diagonal pullback trust-region and lambda-regularized Adam.

    Supports both rectangular and square Split Fourier ``CSTLinear`` layers:
    - ``"lambda_reg"``: coordinatewise diagonal pullback regularization
      ``delta = -lr * m_hat / (V_t + lr * lam * D_t)``.
    - ``"tr_wscale"``: per-layer diagonal weight-step trust scaling ``s_w <= 1``.
    - ``"tr_gain"``: ``s_w / sqrt(max(1, E_sym))`` using symmetric operator energy.
    - ``"tr_gain_sq"``: ``s_w / max(1, E_sym)``.

    Uses fused CUDA kernels automatically on CUDA unless ``fused=False``, while
    keeping exact CPU/FP64 reference and checkpoint parity.
    """

    def __init__(
        self,
        layers,
        *,
        mode="lambda_reg",
        lam=1.0,
        lr=0.01,
        betas=(0.9, 0.999),
        eps=1e-8,
        capturable=False,
        fused=None,
    ):
        layer_list = (
            [layers]
            if isinstance(layers, (CSTLinear, torch.nn.Module))
            else list(layers)
        )
        groups = [dict(_layer(layer), mode=mode, lam=lam) for layer in layer_list]
        super().__init__(
            groups, lr=lr, betas=betas, eps=eps, capturable=capturable, fused=fused
        )
        for group in self.param_groups:
            _validate_trust(group)
            group["lam"] = float(group["lam"])
        self._bound = True
        self._step_supports_amp_scaling = False
        self._cuda_scratch = {}
        for group_idx, group in enumerate(self.param_groups):
            p = group["params"][0]
            if (
                p.is_cuda
                and group.get("fused") is not False
                and group["mode"] != "lambda_reg"
            ):
                self._cuda_scratch[(group_idx, p.device.index)] = torch.zeros(
                    8, dtype=torch.float64, device=p.device
                )

    def _get_scratch(self, group_idx, device):
        key = (group_idx, device.index)
        buf = self._cuda_scratch.get(key)
        if buf is None:
            buf = torch.zeros(8, dtype=torch.float64, device=device)
            self._cuda_scratch[key] = buf
        return buf

    def add_param_group(self, param_group):
        if getattr(self, "_bound", False):
            raise ValueError("supply all Split Fourier layers at construction")
        super().add_param_group(param_group)

    def load_state_dict(self, state_dict):
        groups = state_dict["param_groups"]
        if len(groups) != len(self.param_groups):
            raise ValueError("Split Fourier layer count differs")
        for saved, live in zip(groups, self.param_groups, strict=True):
            _validate_trust(saved)
            if saved.get("mode") != live["mode"]:
                raise ValueError("trust mode differs from checkpoint")
            if (
                saved.get("fourier_out_width") != live["fourier_out_width"]
                or saved.get("fourier_in_width") != live["fourier_in_width"]
            ):
                raise ValueError("Split Fourier layer shape differs from checkpoint")
            for key, p in zip(saved["params"], live["params"], strict=True):
                state = state_dict["state"].get(key)
                if state and (
                    "step" not in state
                    or any(
                        name not in state or state[name].shape != p.shape
                        for name in ("exp_avg", "exp_avg_sq")
                    )
                ):
                    raise ValueError("invalid Split Fourier Adam state")
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        fused_groups = []
        fallback_groups = []
        fallback_active = []
        for group_idx, group in enumerate(self.param_groups):
            _validate_trust(group)
            (p,) = group["params"]
            if p.dtype not in (torch.float32, torch.float64):
                raise ValueError("each layer must use float32 or float64 dtype")
            if _can_use_cuda_single(group, p, self.state):
                fused_groups.append((group_idx, group))
            elif p.grad is not None:
                fallback_groups.append(group)
                fallback_active.append((group, p.clone()))

        if fused_groups:
            from torchcst._backends.cuda.algorithms.split_fourier_update import (
                fused_lambda_reg_step,
                fused_trust_region_step,
            )

            for group_idx, group in fused_groups:
                (p,) = group["params"]
                st = _ensure_adam_state(self.state, p, group)
                g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                beta1, beta2 = group["betas"]
                mode = group["mode"]
                if mode == "lambda_reg":
                    fused_lambda_reg_step(
                        p,
                        g,
                        st["exp_avg"],
                        st["exp_avg_sq"],
                        st["step"],
                        lr=float(group["lr"]),
                        beta1=float(beta1),
                        beta2=float(beta2),
                        eps=float(group["eps"]),
                        lam=float(group["lam"]),
                        n_out=int(group["fourier_out_width"]),
                        n_in=int(group["fourier_in_width"]),
                    )
                else:
                    scratch = self._get_scratch(group_idx, p.device)
                    fused_trust_region_step(
                        p,
                        g,
                        st["exp_avg"],
                        st["exp_avg_sq"],
                        st["step"],
                        scratch,
                        lr=float(group["lr"]),
                        beta1=float(beta1),
                        beta2=float(beta2),
                        eps=float(group["eps"]),
                        n_out=int(group["fourier_out_width"]),
                        n_in=int(group["fourier_in_width"]),
                        mode=mode,
                    )

        if fallback_groups:
            all_groups = self.param_groups
            try:
                self.param_groups = fallback_groups
                super().step()
            finally:
                self.param_groups = all_groups
            for group, old in fallback_active:
                _apply_trust_torch(group, self.state, old)

        return loss
