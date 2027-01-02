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
  whose diagonal blocks are identically I and whose (U, B) cross-block vanishes
  identically on the horizontal tangent space (Theorem 7).

  Factorized exact Gram application (zero (m, n) materialization):
      out_D[g] = v_D[g] + v_U[g] B[g]^T + U[g] v_B[g]^T,
      out_U    = v_U (B^T B) + (I - U U^T) (blkdiag(v_D) B),
      out_B    = v_B + blkdiag(v_D)^T U.

  When ``batched=True`` (default), identical-shape ``BDGLRLinear`` layers in each
  param group are stacked into a single batched ``(L, ...)`` kernel path for
  eigendecomposition, K-step Lanczos, Polar Retraction, and horizontal momentum transport.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from ..nn.bd_glr import (
    BDGLRLinear,
    grassmann_project_horizontal,
)


def _sym_inv_sqrt(M: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute exact ``(M + eps I)^{-1/2}`` for symmetric PSD matrix ``M``."""
    orig_dtype = M.dtype
    M64 = 0.5 * (M.to(torch.float64) + M.to(torch.float64).transpose(-2, -1))
    evals, evecs = torch.linalg.eigh(M64)
    inv_sqrt = torch.rsqrt(evals.clamp_min(0.0) + float(eps))
    out = (evecs * inv_sqrt.unsqueeze(-2)) @ evecs.transpose(-2, -1)
    return out.to(orig_dtype)


def stiefel_polar_retract(Y: torch.Tensor) -> torch.Tensor:
    """Pole-free polar retraction ``Y (Y^T Y)^{-1/2}`` onto the Stiefel manifold.

    Supports both unbatched ``(m, k)`` and batched ``(L, m, k)`` inputs.
    """
    if Y.numel() == 0:
        return Y
    orig_dtype = Y.dtype
    Y64 = Y.to(torch.float64)
    G = Y64.transpose(-2, -1) @ Y64
    G = 0.5 * (G + G.transpose(-2, -1))
    evals, evecs = torch.linalg.eigh(G)
    inv_sqrt = torch.rsqrt(evals.clamp_min(1e-12))
    inv_sqrt_G = (evecs * inv_sqrt.unsqueeze(-2)) @ evecs.transpose(-2, -1)
    return (Y64 @ inv_sqrt_G).to(orig_dtype)


def _batched_grassmann_project_horizontal(U: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """Batched horizontal Grassmann projection ``(I - U U^T) Z`` for ``(L, m, k)`` tensors."""
    if U.numel() == 0:
        return Z
    return Z - torch.bmm(U, torch.bmm(U.transpose(1, 2), Z))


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
    """Exact factorized block-preconditioned operator ``B_op = P (J^T J + eps I) P`` on ``(D, U, B)``.

    Never materializes an ``(m, n)`` intermediate matrix: applies the exact horizontal
    Gram operator in ``O(G p q k + m k^2)`` time using block-batched GEMMs.
    """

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
            self.BtB = B.t() @ B
            self.P_U = _sym_inv_sqrt(self.BtB, self.eps_d)
            self.U_g = U.view(G, p, k)
            self.B_g = B.view(G, q, k)
        else:
            self.BtB = torch.zeros((0, 0), dtype=U.dtype, device=U.device)
            self.P_U = torch.zeros((0, 0), dtype=U.dtype, device=U.device)
            self.U_g = U.view(G, p, 0)
            self.B_g = B.view(G, q, 0)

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
        if self.k == 0:
            return self.pack((vD, torch.zeros_like(vU_raw), torch.zeros_like(vB)))

        vU = grassmann_project_horizontal(self.U, vU_raw)
        vU_g = vU.view(self.G, self.p, self.k)
        vB_g = vB.view(self.G, self.q, self.k)

        # out_D[g] = vD[g] + vU[g] B[g]^T + U[g] vB[g]^T
        out_D = vD + torch.bmm(vU_g, self.B_g.transpose(1, 2)) + torch.bmm(self.U_g, vB_g.transpose(1, 2))

        # out_U = vU (B^T B) + (I - U U^T) (blkdiag(vD) B)
        vD_B = torch.bmm(vD, self.B_g).reshape(self.G * self.p, self.k)
        out_U = vU @ self.BtB + grassmann_project_horizontal(self.U, vD_B)

        # out_B = vB + blkdiag(vD)^T U
        vDt_U = torch.bmm(vD.transpose(1, 2), self.U_g).reshape(self.G * self.q, self.k)
        out_B = vB + vDt_U

        return self.pack((out_D, out_U, out_B))

    def gram(self, v_flat: torch.Tensor, delta: float = 0.0) -> torch.Tensor:
        scaled = self.apply_P(v_flat)
        jtj_v = self.raw_jtj(scaled)
        jtj_v.add_(scaled, alpha=self.eps_d)
        out = self.apply_P(jtj_v)
        if delta != 0.0:
            out.add_(v_flat, alpha=delta)
        return out


class _BatchedCoupledBDGLRGramOp:
    """Vectorized batched ``B_op = P (J^T J + eps I) P`` across ``L`` same-shape layers."""

    def __init__(
        self,
        D: torch.Tensor,  # (L, G, p, q)
        U: torch.Tensor,  # (L, m, k)
        B: torch.Tensor,  # (L, n, k)
        G: int,
        p: int,
        q: int,
        k: int,
        eps_d: float,
    ):
        self.L = D.shape[0]
        self.D = D
        self.U = U
        self.B = B
        self.G = G
        self.p = p
        self.q = q
        self.k = k
        self.m = G * p
        self.n = G * q
        self.eps_d = float(eps_d)
        self.inv_sqrt_1 = 1.0 / math.sqrt(1.0 + self.eps_d)

        self.dD = G * p * q
        self.dU = self.m * k
        self.dB = self.n * k
        self.sizes = (self.dD, self.dU, self.dB)

        if k > 0:
            self.BtB = torch.bmm(B.transpose(1, 2), B)  # (L, k, k)
            self.P_U = _sym_inv_sqrt(self.BtB, self.eps_d)  # (L, k, k)
            self.U_lg = U.reshape(self.L * G, p, k)
            self.B_lg = B.reshape(self.L * G, q, k)
        else:
            self.BtB = torch.zeros((self.L, 0, 0), dtype=U.dtype, device=U.device)
            self.P_U = torch.zeros((self.L, 0, 0), dtype=U.dtype, device=U.device)
            self.U_lg = U.reshape(self.L * G, p, 0)
            self.B_lg = B.reshape(self.L * G, q, 0)

    def unpack(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pD, pU, pB = torch.split(flat, self.sizes, dim=1)
        return (
            pD.reshape(self.L, self.G, self.p, self.q),
            pU.reshape(self.L, self.m, self.k),
            pB.reshape(self.L, self.n, self.k),
        )

    def pack(self, vD: torch.Tensor, vU: torch.Tensor, vB: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (vD.reshape(self.L, self.dD), vU.reshape(self.L, self.dU), vB.reshape(self.L, self.dB)),
            dim=1,
        )

    def project_tangent(self, v_flat: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            return v_flat
        vD, vU, vB = self.unpack(v_flat)
        vU = _batched_grassmann_project_horizontal(self.U, vU)
        return self.pack(vD, vU, vB)

    def apply_P(self, v_flat: torch.Tensor) -> torch.Tensor:
        vD, vU, vB = self.unpack(v_flat)
        out_D = vD * self.inv_sqrt_1
        if self.k > 0:
            vU_h = _batched_grassmann_project_horizontal(self.U, vU)
            out_U = torch.bmm(vU_h, self.P_U)
            out_B = vB * self.inv_sqrt_1
        else:
            out_U, out_B = vU, vB
        return self.pack(out_D, out_U, out_B)

    def raw_jtj(self, v_flat: torch.Tensor) -> torch.Tensor:
        vD, vU_raw, vB = self.unpack(v_flat)
        if self.k == 0:
            return self.pack(vD, torch.zeros_like(vU_raw), torch.zeros_like(vB))

        vU = _batched_grassmann_project_horizontal(self.U, vU_raw)
        vD_lg = vD.reshape(self.L * self.G, self.p, self.q)
        vU_lg = vU.reshape(self.L * self.G, self.p, self.k)
        vB_lg = vB.reshape(self.L * self.G, self.q, self.k)

        out_D = (
            vD_lg
            + torch.bmm(vU_lg, self.B_lg.transpose(1, 2))
            + torch.bmm(self.U_lg, vB_lg.transpose(1, 2))
        ).reshape(self.L, self.G, self.p, self.q)

        vD_B = torch.bmm(vD_lg, self.B_lg).reshape(self.L, self.m, self.k)
        out_U = torch.bmm(vU, self.BtB) + _batched_grassmann_project_horizontal(self.U, vD_B)

        vDt_U = torch.bmm(vD_lg.transpose(1, 2), self.U_lg).reshape(self.L, self.n, self.k)
        out_B = vB + vDt_U

        return self.pack(out_D, out_U, out_B)

    def gram(self, v_flat: torch.Tensor) -> torch.Tensor:
        scaled = self.apply_P(v_flat)
        jtj_v = self.raw_jtj(scaled)
        jtj_v.add_(scaled, alpha=self.eps_d)
        return self.apply_P(jtj_v)


def _batched_lanczos_inv_sqrt(
    op: _BatchedCoupledBDGLRGramOp,
    vec: torch.Tensor,  # (L, N_tot)
    *,
    steps: int = 3,
    clamp_min: float = 1e-4,
) -> torch.Tensor:
    """Apply ``op.gram^{-1/2}`` across ``L`` layers simultaneously via ``steps``-step Lanczos."""
    L = vec.shape[0]
    k_max = max(1, int(steps))
    beta0 = torch.linalg.vector_norm(vec, dim=1)  # (L,)
    active = beta0 > 0.0
    if not bool(active.any().item()):
        return torch.zeros_like(vec)

    safe_beta0 = torch.where(active, beta0, torch.ones_like(beta0))
    q_prev = torch.zeros_like(vec)
    q_curr = torch.where(active.unsqueeze(1), vec / safe_beta0.unsqueeze(1), torch.zeros_like(vec))

    qs: list[torch.Tensor] = []
    alphas: list[torch.Tensor] = []
    betas: list[torch.Tensor] = []
    step_active = active.clone()
    tol_thresh = 1e-12 * beta0

    for j in range(k_max):
        qs.append(q_curr)
        w = op.gram(q_curr)
        if j > 0:
            w = w - betas[-1].unsqueeze(1) * q_prev
        alpha = (q_curr * w).sum(dim=1)
        # Keep inactive tridiagonal diagonals at 1.0 so batched eigh stays well-conditioned
        alpha_clean = torch.where(step_active, alpha, torch.ones_like(alpha))
        alphas.append(alpha_clean)
        if j + 1 == k_max:
            break
        w = w - alpha.unsqueeze(1) * q_curr
        for q_old in qs:
            proj = (q_old * w).sum(dim=1, keepdim=True)
            w = w - proj * q_old
        beta = torch.linalg.vector_norm(w, dim=1)
        next_active = step_active & (beta > tol_thresh)
        beta_clean = torch.where(next_active, beta, torch.zeros_like(beta))
        betas.append(beta_clean)
        safe_beta = torch.where(next_active, beta, torch.ones_like(beta))
        q_prev = q_curr
        q_curr = torch.where(next_active.unsqueeze(1), w / safe_beta.unsqueeze(1), torch.zeros_like(w))
        step_active = next_active

    m_dim = len(qs)
    T = torch.zeros((L, m_dim, m_dim), dtype=torch.float64, device=vec.device)
    for i in range(m_dim):
        T[:, i, i] = alphas[i].to(torch.float64)
        if i + 1 < m_dim:
            b_val = betas[i].to(torch.float64)
            T[:, i, i + 1] = b_val
            T[:, i + 1, i] = b_val

    evals, evecs = torch.linalg.eigh(T)  # (L, m_dim), (L, m_dim, m_dim)
    inv_sqrt = torch.rsqrt(evals.clamp_min(float(clamp_min)))
    w_vec = (inv_sqrt * evecs[:, 0, :]).unsqueeze(-1)  # (L, m_dim, 1)
    coeffs = torch.bmm(evecs, w_vec).squeeze(-1) * beta0.to(torch.float64).unsqueeze(1)  # (L, m_dim)
    coeffs = torch.where(active.unsqueeze(1), coeffs, torch.zeros_like(coeffs))

    Q_mat = torch.stack(qs, dim=2)  # (L, N_tot, m_dim)
    out = torch.bmm(Q_mat, coeffs.to(Q_mat.dtype).unsqueeze(-1)).squeeze(-1)
    return out.contiguous()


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
        batched: bool = True,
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
        self.batched = bool(batched)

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

    def _step_single(
        self,
        mod: BDGLRLinear,
        lr: float,
        b1: float,
        b2: float,
        adam_eps: float,
        amp_wd: float,
    ) -> None:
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
            return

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

    def _step_bucket(
        self,
        bucket: list[BDGLRLinear],
        lr: float,
        b1: float,
        b2: float,
        adam_eps: float,
        amp_wd: float,
    ) -> None:
        ref = bucket[0]
        G, p, q, k = ref.G, ref.p, ref.q, ref.k
        param_dtype = ref.D.dtype
        device = ref.D.device
        calc_dtype = torch.float64 if param_dtype == torch.float64 else torch.float32
        total_numel = int(ref.D.numel() + ref.U.numel() + ref.B.numel())

        D_old = torch.stack([m.D.detach().to(calc_dtype) for m in bucket], dim=0)
        U_old = torch.stack([m.U.detach().to(calc_dtype) for m in bucket], dim=0)
        B_old = torch.stack([m.B.detach().to(calc_dtype) for m in bucket], dim=0)

        gD = torch.stack(
            [m.D.grad.detach().to(calc_dtype) if m.D.grad is not None else torch.zeros_like(D_old[0]) for m in bucket],
            dim=0,
        )
        gU = torch.stack(
            [m.U.grad.detach().to(calc_dtype) if m.U.grad is not None else torch.zeros_like(U_old[0]) for m in bucket],
            dim=0,
        )
        gB = torch.stack(
            [m.B.grad.detach().to(calc_dtype) if m.B.grad is not None else torch.zeros_like(B_old[0]) for m in bucket],
            dim=0,
        )

        m_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        steps_list: list[float] = []
        for mod in bucket:
            st = self.state[mod.D]
            if len(st) == 0:
                st["step"] = torch.zeros((), dtype=torch.float32)
                st["exp_avg"] = torch.zeros((total_numel,), dtype=param_dtype, device=device)
                st["exp_avg_sq"] = torch.zeros((total_numel,), dtype=param_dtype, device=device)
            st["step"].add_(1)
            steps_list.append(float(st["step"].item()))
            m_list.append(st["exp_avg"].to(calc_dtype))
            v_list.append(st["exp_avg_sq"].to(calc_dtype))

        m_old = torch.stack(m_list, dim=0)
        v_old = torch.stack(v_list, dim=0)
        step_t = torch.tensor(steps_list, dtype=calc_dtype, device=device).unsqueeze(1)

        op = _BatchedCoupledBDGLRGramOp(D_old, U_old, B_old, G, p, q, k, self.jtj_eps)
        g_flat = op.pack(gD, gU, gB)
        g_norm = op.apply_P(g_flat)
        g_eff = _batched_lanczos_inv_sqrt(
            op, g_norm, steps=self.jtj_steps, clamp_min=min(self.jtj_eps, 1e-4)
        )

        m_new = m_old.mul(b1).add(g_eff, alpha=1.0 - b1)
        v_new = v_old.mul(b2).addcmul(g_eff, g_eff, value=1.0 - b2)
        for i, mod in enumerate(bucket):
            self.state[mod.D]["exp_avg_sq"].copy_(v_new[i].to(param_dtype))

        if lr == 0.0:
            for i, mod in enumerate(bucket):
                self.state[mod.D]["exp_avg"].copy_(m_new[i].to(param_dtype))
            return

        bc1 = 1.0 - (b1 ** step_t)
        bc2 = 1.0 - (b2 ** step_t)
        denom = v_new.clamp_min(0.0).sqrt() / bc2.sqrt() + adam_eps
        u = op.project_tangent((-lr / bc1) * (m_new / denom))

        b_inv_sqrt_u = _batched_lanczos_inv_sqrt(
            op, u, steps=self.jtj_steps, clamp_min=min(self.jtj_eps, 1e-4)
        )
        delta_flat = op.apply_P(b_inv_sqrt_u)
        dD_step, dU_step, dB_step = op.unpack(delta_flat)

        new_D = D_old + dD_step
        new_B = B_old + dB_step
        if amp_wd != 0.0:
            new_D.sub_(D_old, alpha=lr * amp_wd * self.d_wd_mult)
            if new_B.numel() > 0:
                new_B.sub_(B_old, alpha=lr * amp_wd * self.b_wd_mult)

        if k > 0:
            dU_tan = _batched_grassmann_project_horizontal(U_old, dU_step)
            new_U = stiefel_polar_retract(U_old + dU_tan)
        else:
            new_U = U_old

        if self.transport_first:
            m_D, m_U, m_B = op.unpack(m_new)
            if k > 0:
                m_U = _batched_grassmann_project_horizontal(new_U, m_U)
            m_store = op.pack(m_D, m_U, m_B)
        else:
            m_store = m_new

        for i, mod in enumerate(bucket):
            mod.D.copy_(new_D[i].to(param_dtype))
            mod.U.copy_(new_U[i].to(param_dtype))
            mod.B.copy_(new_B[i].to(param_dtype))
            self.state[mod.D]["exp_avg"].copy_(m_store[i].to(param_dtype))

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

            active_layers = [
                mod for mod in layers
                if not (mod.D.grad is None and mod.U.grad is None and mod.B.grad is None)
            ]
            if not active_layers:
                continue

            if not self.batched:
                for mod in active_layers:
                    self._step_single(mod, lr, b1, b2, adam_eps, amp_wd)
                continue

            buckets: dict[tuple[int, int, int, int, torch.dtype, torch.device], list[BDGLRLinear]] = {}
            for mod in active_layers:
                key = (mod.G, mod.p, mod.q, mod.k, mod.D.dtype, mod.D.device)
                buckets.setdefault(key, []).append(mod)

            for bucket in buckets.values():
                if len(bucket) == 1:
                    self._step_single(bucket[0], lr, b1, b2, adam_eps, amp_wd)
                else:
                    self._step_bucket(bucket, lr, b1, b2, adam_eps, amp_wd)

        return loss


__all__ = [
    "CoupledBDGLRGramOp",
    "CoupledBDGLRJTJAdamW",
    "bdglr_transfer_hyperparams",
    "lanczos_inv_sqrt_flat",
    "stiefel_polar_retract",
]
