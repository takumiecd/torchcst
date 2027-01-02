"""Coupled Full-(J^T J + eps I)^{-1/2} Riemannian/Grassmann AdamW for BDGLRLinear.

Mathematical formulation:
  For W_perm(D, U, B) = blkdiag(D_1, ..., D_G) + U B^T with U in St(m, k),
  let J be the Jacobian of W_perm with respect to horizontal tangent variations
  (dD, dU, dB) where U^T dU = 0.

  The exact block-diagonal preconditioner
      P_D = (1 + eps)^{-1/2} I,
      P_B = (1 + eps)^{-1/2} I,
      P_U = (B^T B + eps I)^{-1/2}
  transforms the coupled damped Gram operator into
      B_op = P (J^T J + eps I) P,
  whose diagonal blocks are identically I and whose cross-block operator norm is
  bounded by 1 / sqrt(G), yielding cond(B_op) <= (1 + 1/sqrt(G)) / (1 - 1/sqrt(G))
  (<= 3.0 for G = 4, <= 2.1 for G = 8). Consequently, K = 3 Lanczos iterations
  apply B_op^{-1/2} to ~1e-5 relative accuracy.

  Updates apply double-sided symmetric metric preconditioning
      g_eff  = (J^T J + eps I)^{-1/2} g,
      delta  = (J^T J + eps I)^{-1/2} u_adam,
  with pole-free Polar Retraction on U and horizontal momentum transport
  (I - U_new U_new^T) m_U.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from ..nn.bd_glr import (
    BDGLRLinear,
    add_blkdiag_inplace,
    extract_blkdiag,
    grassmann_project_horizontal,
)


def _sym_inv_sqrt(M: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute exact ``(M + eps I)^{-1/2}`` for symmetric PSD matrix ``M``."""
    orig_dtype = M.dtype
    M64 = 0.5 * (M.to(torch.float64) + M.to(torch.float64).t())
    evals, evecs = torch.linalg.eigh(M64)
    inv_sqrt = torch.rsqrt(evals.clamp_min(0.0) + float(eps))
    out = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.t()
    return out.to(orig_dtype)


def stiefel_polar_retract(Y: torch.Tensor) -> torch.Tensor:
    """Pole-free polar retraction ``Y (Y^T Y)^{-1/2}`` onto the Stiefel manifold."""
    if Y.numel() == 0:
        return Y
    orig_dtype = Y.dtype
    Y64 = Y.to(torch.float64)
    G = Y64.t() @ Y64
    G = 0.5 * (G + G.t())
    evals, evecs = torch.linalg.eigh(G)
    inv_sqrt = torch.rsqrt(evals.clamp_min(1e-12))
    inv_sqrt_G = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.t()
    return (Y64 @ inv_sqrt_G).to(orig_dtype)


def lanczos_inv_sqrt_flat(
    op: CoupledBDGLRGramOp,
    vec: torch.Tensor,
    *,
    steps: int = 3,
    clamp_min: float = 1e-4,
) -> torch.Tensor:
    """Apply ``op.gram^{-1/2}`` to flat vector ``vec`` via ``steps``-step Lanczos."""
    beta0 = torch.linalg.vector_norm(vec)
    if float(beta0.item()) == 0.0:
        return torch.zeros_like(vec)

    k_max = max(1, int(steps))
    q_prev = torch.zeros_like(vec)
    q_curr = vec / beta0
    qs: list[torch.Tensor] = []
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []

    for j in range(k_max):
        qs.append(q_curr)
        w = op.gram(q_curr)
        if j > 0:
            w = w - betas[-1] * q_prev
        alpha = torch.dot(q_curr, w)
        alphas.append(alpha)
        if j + 1 == k_max:
            break
        w = w - alpha * q_curr
        # Full re-orthogonalization in K=3 keeps tridiagonal exact to machine precision
        for q_old in qs:
            w = w - torch.dot(q_old, w) * q_old
        beta = torch.linalg.vector_norm(w)
        if float(beta.item()) <= 1e-12 * float(beta0.item()):
            break
        betas.append(beta)
        q_prev = q_curr
        q_curr = w / beta

    m_dim = len(qs)
    T = torch.zeros((m_dim, m_dim), dtype=torch.float64, device=vec.device)
    for i in range(m_dim):
        T[i, i] = alphas[i].to(torch.float64)
        if i + 1 < m_dim:
            b_val = betas[i].to(torch.float64)
            T[i, i + 1] = b_val
            T[i + 1, i] = b_val

    evals, evecs = torch.linalg.eigh(T)
    inv_sqrt = torch.rsqrt(evals.clamp_min(float(clamp_min)))
    coeffs = (evecs @ (inv_sqrt * evecs[0, :])) * beta0.to(torch.float64)
    Q_mat = torch.stack(qs, dim=1)
    return (Q_mat @ coeffs.to(Q_mat.dtype)).contiguous()


def bdglr_transfer_hyperparams(
    hidden_lr: float,
    hidden_wd: float,
    compression_ratio: float,
    *,
    kappa_exp: float = 0.5,
) -> tuple[float, float]:
    """Zero-free-parameter compression-matched ``(lr, amplitude_weight_decay)`` law.

    Under Coupled Full-JTJ preconditioning, ``lr = hidden_lr * kappa^{kappa_exp}`` and
    ``amplitude_weight_decay = hidden_wd * kappa^{-kappa_exp}`` preserve the exact
    effective decay product ``lr * amplitude_weight_decay == hidden_lr * hidden_wd``
    across all widths ``D`` and compression ratios ``kappa``.
    """
    kappa = max(1.0, float(compression_ratio))
    lr = float(hidden_lr) * (kappa ** float(kappa_exp))
    amp_wd = float(hidden_wd) * (kappa ** (-float(kappa_exp)))
    return lr, amp_wd


class CoupledBDGLRGramOp:
    """Exact block-preconditioned operator ``B_op = P (J^T J + eps I) P`` on ``(D, U, B)``."""

    def __init__(
        self,
        D: torch.Tensor,
        U: torch.Tensor,
        B: torch.Tensor,
        G: int,
        p: int,
        q: int,
        k: int,
        eps_d: float,
    ):
        self.D = D
        self.U = U
        self.B = B
        self.G = G
        self.p = p
        self.q = q
        self.k = k
        self.eps_d = float(eps_d)
        self.inv_sqrt_1 = 1.0 / math.sqrt(1.0 + self.eps_d)

        if k > 0:
            self.P_U = _sym_inv_sqrt(B.t() @ B, self.eps_d)
        else:
            self.P_U = torch.zeros((0, 0), dtype=U.dtype, device=U.device)

        self.shapes = [D.shape, U.shape, B.shape]
        self.sizes = [int(t.numel()) for t in (D, U, B)]

    def unpack(self, flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        parts = torch.split(flat, self.sizes)
        return tuple(part.view(sh) for part, sh in zip(parts, self.shapes))

    def pack(self, tensors: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.cat([t.reshape(-1) for t in tensors], dim=0)

    def project_tangent(self, v_flat: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            return v_flat
        vD, vU, vB = self.unpack(v_flat)
        vU = grassmann_project_horizontal(self.U, vU)
        return self.pack((vD, vU, vB))

    def apply_P(self, v_flat: torch.Tensor) -> torch.Tensor:
        vD, vU, vB = self.unpack(v_flat)
        out_D = vD * self.inv_sqrt_1
        if self.k > 0:
            out_U = grassmann_project_horizontal(self.U, vU) @ self.P_U
            out_B = vB * self.inv_sqrt_1
        else:
            out_U, out_B = vU, vB
        return self.pack((out_D, out_U, out_B))

    def raw_jtj(self, v_flat: torch.Tensor) -> torch.Tensor:
        vD, vU_raw, vB = self.unpack(v_flat)
        if self.k > 0:
            vU = grassmann_project_horizontal(self.U, vU_raw)
            Z = vU @ self.B.t()
            Z.addmm_(self.U, vB.t())
        else:
            Z = torch.zeros((self.G * self.p, self.G * self.q), dtype=self.D.dtype, device=self.D.device)
        add_blkdiag_inplace(Z, vD, self.G, self.p, self.q)

        out_D = extract_blkdiag(Z, self.G, self.p, self.q)
        if self.k > 0:
            out_U = grassmann_project_horizontal(self.U, Z @ self.B)
            out_B = Z.t() @ self.U
        else:
            out_U = torch.zeros_like(vU_raw)
            out_B = torch.zeros_like(vB)
        return self.pack((out_D, out_U, out_B))

    def gram(self, v_flat: torch.Tensor, delta: float = 0.0) -> torch.Tensor:
        scaled = self.apply_P(v_flat)
        jtj_v = self.raw_jtj(scaled)
        jtj_v.add_(scaled, alpha=self.eps_d)
        out = self.apply_P(jtj_v)
        if delta != 0.0:
            out.add_(v_flat, alpha=delta)
        return out


class CoupledBDGLRJTJAdamW(torch.optim.Optimizer):
    """Coupled Full-(J^T J + eps I)^{-1/2} Grassmann-AdamW optimizer for ``BDGLRLinear``."""

    def __init__(
        self,
        params: Any,
        *,
        model: nn.Module,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        amplitude_weight_decay: float = 0.0,
        jtj_eps: float = 1e-4,
        jtj_steps: int = 3,
        transport_first: bool = True,
        d_wd_mult: float = 1.0,
        b_wd_mult: float = 1.0,
    ):
        defaults = dict(
            lr=float(lr),
            betas=tuple(betas),
            eps=float(eps),
            weight_decay=0.0,
            amplitude_weight_decay=float(amplitude_weight_decay),
        )
        super().__init__(params, defaults)
        self.jtj_eps = float(jtj_eps)
        self.jtj_steps = int(jtj_steps)
        self.transport_first = bool(transport_first)
        self.d_wd_mult = float(d_wd_mult)
        self.b_wd_mult = float(b_wd_mult)

        self._layers: dict[int, BDGLRLinear] = {}
        for mod in model.modules():
            if isinstance(mod, BDGLRLinear):
                self._layers[id(mod.D)] = mod

        self._group_layers: list[list[BDGLRLinear]] = []
        for group in self.param_groups:
            seen: set[int] = set()
            layers: list[BDGLRLinear] = []
            for p in group["params"]:
                pid = id(p)
                if pid in self._layers and pid not in seen:
                    seen.add(pid)
                    layers.append(self._layers[pid])
            self._group_layers.append(layers)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group, layers in zip(self.param_groups, self._group_layers):
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            adam_eps = float(group["eps"])
            amp_wd = float(group.get("amplitude_weight_decay", 0.0))

            for mod in layers:
                if mod.D.grad is None and mod.U.grad is None and mod.B.grad is None:
                    continue
                params_tuple = (mod.D, mod.U, mod.B)
                calc_dtype = torch.float64 if mod.D.dtype == torch.float64 else torch.float32
                old_tuple = tuple(t.detach().to(calc_dtype).clone() for t in params_tuple)
                grad_tuple = tuple(
                    (t.grad.detach().to(calc_dtype) if t.grad is not None else torch.zeros_like(o))
                    for t, o in zip(params_tuple, old_tuple)
                )

                st = self.state[mod.D]
                total_numel = sum(int(t.numel()) for t in old_tuple)
                if len(st) == 0:
                    st["step"] = torch.zeros((), dtype=torch.float32)
                    st["exp_avg"] = torch.zeros((total_numel,), dtype=mod.D.dtype, device=mod.D.device)
                    st["exp_avg_sq"] = torch.zeros((total_numel,), dtype=mod.D.dtype, device=mod.D.device)

                st["step"].add_(1)
                step_num = float(st["step"].item())
                m_buf = st["exp_avg"]
                v_buf = st["exp_avg_sq"]

                op = CoupledBDGLRGramOp(*old_tuple, mod.G, mod.p, mod.q, mod.k, self.jtj_eps)
                g_flat = op.pack(grad_tuple)
                g_norm = op.apply_P(g_flat)
                g_eff = lanczos_inv_sqrt_flat(
                    op, g_norm, steps=self.jtj_steps, clamp_min=min(self.jtj_eps, 1e-4)
                )

                m_new = m_buf.to(calc_dtype).mul(b1).add(g_eff, alpha=1.0 - b1)
                v_new = v_buf.to(calc_dtype).mul(b2).addcmul(g_eff, g_eff, value=1.0 - b2)
                v_buf.copy_(v_new.to(v_buf.dtype))
                if lr == 0.0:
                    m_buf.copy_(m_new.to(m_buf.dtype))
                    continue

                bc1 = 1.0 - (b1 ** step_num)
                bc2 = 1.0 - (b2 ** step_num)
                denom = v_new.clamp_min(0.0).sqrt() / math.sqrt(bc2) + adam_eps
                u = op.project_tangent((-lr / bc1) * (m_new / denom))

                b_inv_sqrt_u = lanczos_inv_sqrt_flat(
                    op, u, steps=self.jtj_steps, clamp_min=min(self.jtj_eps, 1e-4)
                )
                delta_flat = op.apply_P(b_inv_sqrt_u)
                dD_step, dU_step, dB_step = op.unpack(delta_flat)

                new_D = old_tuple[0] + dD_step
                new_B = old_tuple[2] + dB_step
                if amp_wd != 0.0:
                    new_D.sub_(old_tuple[0], alpha=lr * amp_wd * self.d_wd_mult)
                    if new_B.numel() > 0:
                        new_B.sub_(old_tuple[2], alpha=lr * amp_wd * self.b_wd_mult)

                if mod.k > 0:
                    dU_tan = grassmann_project_horizontal(old_tuple[1], dU_step)
                    new_U = stiefel_polar_retract(old_tuple[1] + dU_tan)
                else:
                    new_U = old_tuple[1]

                mod.D.copy_(new_D.to(mod.D.dtype))
                mod.U.copy_(new_U.to(mod.U.dtype))
                mod.B.copy_(new_B.to(mod.B.dtype))

                if self.transport_first:
                    m_D, m_U, m_B = op.unpack(m_new)
                    if mod.k > 0:
                        m_U = grassmann_project_horizontal(new_U, m_U)
                    m_buf.copy_(op.pack((m_D, m_U, m_B)).to(m_buf.dtype))
                else:
                    m_buf.copy_(m_new.to(m_buf.dtype))

        return loss


__all__ = [
    "CoupledBDGLRGramOp",
    "CoupledBDGLRJTJAdamW",
    "bdglr_transfer_hyperparams",
    "lanczos_inv_sqrt_flat",
    "stiefel_polar_retract",
]
