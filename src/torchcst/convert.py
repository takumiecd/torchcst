"""Activation-aware Weighted ALS conversion from dense ``nn.Linear`` to ``BDGLRLinear``.

Solves the exact closed-form activation-weighted projection problem:
    min_{D, U, B} || (W - W_BDGLR(D, U, B)) H^{1/2} ||_F^2,    U^T U = I_k,
where ``H = E[x x^T] + damp * I`` is the input activation covariance matrix.

Because the diagonal blocks ``D_0, ..., D_{G-1}`` have strictly disjoint row supports
(wide/square) or strictly disjoint column supports (transposed tall), each ALS update
for ``D`` given ``(U, B)`` is an exact block-wise linear solve via ``H_{gg}^{-1}``,
guaranteeing monotonic decrease of the exact activation-weighted reconstruction error.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .nn.bd_glr import BDGLRLinear, add_blkdiag_inplace


def _spd_sqrt_and_inv_sqrt(H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    evals, evecs = torch.linalg.eigh(H)
    evals = evals.clamp_min(1e-12 if H.dtype == torch.float64 else 1e-8)
    sqrt_H = (evecs * evals.sqrt().unsqueeze(0)) @ evecs.t()
    inv_sqrt_H = (evecs * evals.rsqrt().unsqueeze(0)) @ evecs.t()
    return sqrt_H, inv_sqrt_H


def _topk_svd_hmt(M: torch.Tensor, k: int, *, niter: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-``k`` SVD returning ``(U_k [m, k], VS_k = V_k S_k [n, k])`` via HMT subspace iteration."""
    m, n = M.shape
    q = min(m, max(k + 24, 2 * k))
    if q >= m:
        Uk, Sk, Vhk = torch.linalg.svd(M, full_matrices=False)
        return Uk[:, :k].contiguous(), (Vhk[:k, :].t() * Sk[:k].unsqueeze(0)).contiguous()
    gen = torch.Generator(device=M.device)
    gen.manual_seed(12345 + m * 17 + n * 31 + k)
    Omega = torch.randn((n, q), dtype=M.dtype, device=M.device, generator=gen)
    Q, _ = torch.linalg.qr(M @ Omega, mode="reduced")
    for _ in range(int(niter)):
        Z, _ = torch.linalg.qr(M.t() @ Q, mode="reduced")
        Q, _ = torch.linalg.qr(M @ Z, mode="reduced")
    B_small = Q.t() @ M
    Ub, Sb, Vhb = torch.linalg.svd(B_small, full_matrices=False)
    Uk = (Q @ Ub[:, :k]).contiguous()
    VSk = (Vhb[:k, :].t() * Sb[:k].unsqueeze(0)).contiguous()
    return Uk, VSk


@torch.no_grad()
def fit_bdglr_weighted_als(
    weight: torch.Tensor,
    input_cov: torch.Tensor | None,
    *,
    G: int,
    p: int,
    q: int,
    k: int,
    transposed: bool,
    pm: torch.Tensor,
    pn: torch.Tensor,
    als_iters: int = 12,
    calc_dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Exact closed-form Weighted ALS fitting ``W_perm ~ blkdiag(D) + U B^T``.

    Returns ``(D, U, B, weighted_rel_mse, frob_rel_mse)`` with ``U^T U = I_k``.
    """
    device = weight.device
    W_c = weight.to(dtype=calc_dtype)
    W_wide = W_c.t().contiguous() if transposed else W_c
    W_p = W_wide.index_select(0, pm).index_select(1, pn)
    m, n = W_p.shape

    D = torch.zeros((G, p, q), dtype=calc_dtype, device=device)
    U = torch.zeros((m, k), dtype=calc_dtype, device=device)
    B = torch.zeros((n, k), dtype=calc_dtype, device=device)

    if input_cov is None:
        for _ in range(als_iters):
            R = W_p.clone()
            add_blkdiag_inplace(R, -D, G, p, q)
            if k > 0:
                U, B = _topk_svd_hmt(R, k)
                E = W_p - U @ B.t()
            else:
                E = W_p
            D = E.view(G, p, G, q).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()
        W_hat = (U @ B.t()) if k > 0 else torch.zeros_like(W_p)
        add_blkdiag_inplace(W_hat, D, G, p, q)
        f_err = float(((W_p - W_hat).pow(2).sum() / W_p.pow(2).sum().clamp_min(1e-30)).item())
        return D, U, B, f_err, f_err

    H_c = input_cov.to(device=device, dtype=calc_dtype)
    if not transposed:
        H_p = H_c.index_select(0, pn).index_select(1, pn)
        H_p = 0.5 * (H_p + H_p.t())
        sqrt_H, inv_sqrt_H = _spd_sqrt_and_inv_sqrt(H_p)
        H_gg_inv = [torch.linalg.inv(H_p[g * q : (g + 1) * q, g * q : (g + 1) * q]) for g in range(G)]

        for _ in range(als_iters):
            R = W_p.clone()
            add_blkdiag_inplace(R, -D, G, p, q)
            if k > 0:
                U, VSk = _topk_svd_hmt(R @ sqrt_H, k)
                B = (inv_sqrt_H @ VSk).contiguous()
                E = W_p - U @ B.t()
            else:
                E = W_p
            M = E @ H_p
            for g in range(G):
                rp, rq = g * p, g * q
                D[g] = M[rp : rp + p, rq : rq + q] @ H_gg_inv[g]

        W_hat = (U @ B.t()) if k > 0 else torch.zeros_like(W_p)
        add_blkdiag_inplace(W_hat, D, G, p, q)
        diff = W_p - W_hat
        w_err = float(((diff @ sqrt_H).pow(2).sum() / (W_p @ sqrt_H).pow(2).sum().clamp_min(1e-30)).item())
        f_err = float((diff.pow(2).sum() / W_p.pow(2).sum().clamp_min(1e-30)).item())
        return D, U, B, w_err, f_err

    H_p = H_c.index_select(0, pm).index_select(1, pm)
    H_p = 0.5 * (H_p + H_p.t())
    sqrt_H, inv_sqrt_H = _spd_sqrt_and_inv_sqrt(H_p)
    H_gg_inv = [torch.linalg.inv(H_p[g * p : (g + 1) * p, g * p : (g + 1) * p]) for g in range(G)]

    for _ in range(als_iters):
        R = W_p.clone()
        add_blkdiag_inplace(R, -D, G, p, q)
        if k > 0:
            Uk, VSk = _topk_svd_hmt(sqrt_H @ R, k)
            Qu, Ru = torch.linalg.qr(inv_sqrt_H @ Uk, mode="reduced")
            U = Qu.contiguous()
            B = (VSk @ Ru.t()).contiguous()
            E = W_p - U @ B.t()
        else:
            E = W_p
        M = H_p @ E
        for g in range(G):
            rp, rq = g * p, g * q
            D[g] = H_gg_inv[g] @ M[rp : rp + p, rq : rq + q]

    W_hat = (U @ B.t()) if k > 0 else torch.zeros_like(W_p)
    add_blkdiag_inplace(W_hat, D, G, p, q)
    diff = W_p - W_hat
    w_err = float(((sqrt_H @ diff).pow(2).sum() / (sqrt_H @ W_p).pow(2).sum().clamp_min(1e-30)).item())
    f_err = float((diff.pow(2).sum() / W_p.pow(2).sum().clamp_min(1e-30)).item())
    return D, U, B, w_err, f_err


@torch.no_grad()
def convert_linear_to_bdglr(
    linear: nn.Linear,
    input_cov: torch.Tensor | None = None,
    *,
    compression_x: float | None = 3.0,
    param_budget: int | None = None,
    num_groups: int = 4,
    perm_mode: Literal["identity", "random", "best"] = "identity",
    als_iters: int = 12,
    calc_dtype: torch.dtype = torch.float64,
) -> tuple[BDGLRLinear, dict[str, float | str]]:
    """Convert a pretrained ``nn.Linear`` into a drop-in ``BDGLRLinear`` via Weighted ALS."""
    device = linear.weight.device
    out_dtype = torch.float32 if linear.weight.dtype in (torch.bfloat16, torch.float16) else linear.weight.dtype
    mod = BDGLRLinear(
        linear.in_features,
        linear.out_features,
        param_budget=param_budget,
        compression_x=None if param_budget is not None else compression_x,
        num_groups=num_groups,
        bias=linear.bias is not None,
        perm_mode="identity" if perm_mode == "identity" else "random",
        device=device,
        dtype=out_dtype,
    )
    if linear.bias is not None and mod.bias is not None:
        mod.bias.copy_(linear.bias.detach().to(mod.bias.dtype))

    id_pm = torch.arange(mod.m, device=device, dtype=torch.long)
    id_pn = torch.arange(mod.n, device=device, dtype=torch.long)
    if perm_mode == "identity":
        cands = [("identity", id_pm, id_pn)]
    elif perm_mode == "random":
        cands = [("random", mod.pm.clone(), mod.pn.clone())]
    elif perm_mode == "best":
        cands = [("identity", id_pm, id_pn), ("random", mod.pm.clone(), mod.pn.clone())]
    else:
        raise ValueError(f"perm_mode must be 'identity', 'random', or 'best', got {perm_mode!r}")

    best = None
    for cname, c_pm, c_pn in cands:
        D, U, B, w_err, f_err = fit_bdglr_weighted_als(
            linear.weight.detach(),
            input_cov,
            G=mod.G,
            p=mod.p,
            q=mod.q,
            k=mod.k,
            transposed=mod.transposed,
            pm=c_pm,
            pn=c_pn,
            als_iters=als_iters,
            calc_dtype=calc_dtype,
        )
        if best is None or w_err < best[4]:
            best = (cname, c_pm, c_pn, (D, U, B), w_err, f_err)

    cname, best_pm, best_pn, (D, U, B), w_err, f_err = best
    inv_pm = torch.empty_like(best_pm)
    inv_pm[best_pm] = torch.arange(mod.m, device=device, dtype=torch.long)
    inv_pn = torch.empty_like(best_pn)
    inv_pn[best_pn] = torch.arange(mod.n, device=device, dtype=torch.long)
    mod.pm.copy_(best_pm)
    mod.pn.copy_(best_pn)
    mod.inv_pm.copy_(inv_pm)
    mod.inv_pn.copy_(inv_pn)
    mod.D.copy_(D.to(mod.D.dtype))
    mod.U.copy_(U.to(mod.U.dtype))
    mod.B.copy_(B.to(mod.B.dtype))

    return mod, {
        "perm_selected": cname,
        "weighted_rel_mse": w_err,
        "frob_rel_mse": f_err,
        "compression_x": mod.compression_ratio,
    }


__all__ = [
    "convert_linear_to_bdglr",
    "fit_bdglr_weighted_als",
]
