"""Block-Diagonal Dense + Global Grassmann Low-Rank (BD-GLR) pure drop-in linear layer.

Represents an arbitrary ``(out_features, in_features)`` linear weight matrix in wide
orientation ``m = min(out_features, in_features)``, ``n = max(out_features, in_features)``:

    W_perm(D, U, B) = blkdiag(D_1, ..., D_G) + U @ B^T,    U in St(m, k) (U^T U = I_k)
    W_wide          = P^T W_perm Q
    W               = W_wide^T  if out_features > in_features else W_wide

With fixed block size ``p = m / G`` (e.g. ``p = 256`` so ``G = m / p``) and fixed rank ``k``,
the parameter count per layer scales strictly linearly as ``P = G p q + k(m + n) = O(D^1)``
(``alpha = 1.0 < 2``), while maintaining full matrix rank ``m`` from step 0 and enabling
exact block-preconditioned Coupled Full-(J^T J + eps I)^{-1/2} Grassmann optimization.

By default (``factorized=True``), forward and backward execute directly in factorized form
via batched block GEMMs and rank-``k`` projections with zero ``(m, n)`` dense weight
materialization, weight-side permutation for the low-rank term (preserving shared input
activations across ``q/k/v`` and ``gate/up``), and an optional fused Triton fast path on CUDA.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _bdglr_fwd_identity_kernel(
        X_ptr,
        D_ptr,
        H_ptr,
        U_ptr,
        Bias_ptr,
        Y_ptr,
        N,
        G,
        P,
        Q,
        K,
        stride_xn,
        stride_dg,
        stride_dp,
        stride_dq,
        stride_hn,
        stride_um,
        stride_yn,
        HAS_BIAS: tl.constexpr,
        HAS_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_p = tl.program_id(1)
        g = tl.program_id(2)

        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rp = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_n = rn < N
        mask_p = rp < P

        acc = tl.zeros((BLOCK_N, BLOCK_P), dtype=tl.float32)

        x_base = X_ptr + rn[:, None] * stride_xn + g * Q
        d_base = D_ptr + g * stride_dg + rp[None, :] * stride_dp
        for q0 in range(0, Q, BLOCK_Q):
            rq = q0 + tl.arange(0, BLOCK_Q)
            mq = rq < Q
            x = tl.load(x_base + rq[None, :], mask=mask_n[:, None] & mq[None, :], other=0.0)
            d = tl.load(d_base + rq[:, None] * stride_dq, mask=mq[:, None] & mask_p[None, :], other=0.0)
            acc = tl.dot(x, d, acc)

        if HAS_K:
            h_base = H_ptr + rn[:, None] * stride_hn
            u_base = U_ptr + (g * P + rp[None, :]) * stride_um
            for k0 in range(0, K, BLOCK_K):
                rk = k0 + tl.arange(0, BLOCK_K)
                mk = rk < K
                h = tl.load(h_base + rk[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0)
                u = tl.load(u_base + rk[:, None], mask=mk[:, None] & mask_p[None, :], other=0.0)
                acc = tl.dot(h, u, acc)

        if HAS_BIAS:
            b = tl.load(Bias_ptr + g * P + rp, mask=mask_p, other=0.0).to(tl.float32)
            acc += b[None, :]

        y_ptrs = Y_ptr + rn[:, None] * stride_yn + (g * P + rp[None, :])
        tl.store(y_ptrs, acc.to(Y_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_p[None, :])


_TRITON_AVAILABLE = _HAS_TRITON


def _can_use_triton_identity(x_2d: torch.Tensor, P: int, Q: int) -> bool:
    return (
        _TRITON_AVAILABLE
        and x_2d.is_cuda
        and x_2d.dtype in (torch.bfloat16, torch.float16)
        and P >= 16
        and Q >= 16
    )


def _triton_bdglr_identity_fwd(
    x_2d: torch.Tensor,
    D_mat: torch.Tensor,  # (G, out_blk, in_blk) where y_blk = x_blk @ D_mat^T
    h: torch.Tensor,
    U_out: torch.Tensor,  # (G*out_blk, k)
    bias: torch.Tensor | None,
    G: int,
    out_blk: int,
    in_blk: int,
    k: int,
) -> torch.Tensor | None:
    global _TRITON_AVAILABLE
    N = x_2d.shape[0]
    y_2d = torch.empty((N, G * out_blk), dtype=x_2d.dtype, device=x_2d.device)
    x_c = x_2d.contiguous()
    h_c = h.contiguous() if k > 0 else x_c
    u_c = U_out.contiguous() if k > 0 else x_c
    b_c = bias.contiguous() if bias is not None else x_c

    BLOCK_N = 64 if N >= 64 else 32
    BLOCK_P = 64 if out_blk >= 64 else 32
    BLOCK_Q = 64 if in_blk >= 64 else 32
    BLOCK_K = 64 if k >= 64 else 32
    grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(out_blk, BLOCK_P), G)
    try:
        _bdglr_fwd_identity_kernel[grid](
            x_c,
            D_mat,
            h_c,
            u_c,
            b_c,
            y_2d,
            N,
            G,
            out_blk,
            in_blk,
            k,
            x_c.stride(0),
            D_mat.stride(0),
            D_mat.stride(1),
            D_mat.stride(2),
            h_c.stride(0),
            u_c.stride(0),
            y_2d.stride(0),
            HAS_BIAS=bias is not None,
            HAS_K=k > 0,
            BLOCK_N=BLOCK_N,
            BLOCK_P=BLOCK_P,
            BLOCK_Q=BLOCK_Q,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=3,
        )
        return y_2d
    except Exception:
        _TRITON_AVAILABLE = False
        return None


def bdglr_param_split(
    out_features: int,
    in_features: int,
    param_budget: int,
    *,
    num_groups: int = 4,
) -> tuple[int, int, int, int]:
    """Compute ``(G, p, q, k)`` strictly satisfying ``G * p * q + k * (m + n) <= param_budget``."""
    m = min(int(out_features), int(in_features))
    n = max(int(out_features), int(in_features))
    if m <= 0 or n <= 0:
        raise ValueError(f"out_features and in_features must be positive, got ({out_features}, {in_features})")
    if param_budget < 0:
        raise ValueError(f"param_budget must be non-negative, got {param_budget}")
    if num_groups <= 0:
        raise ValueError(f"num_groups must be positive, got {num_groups}")

    G = math.gcd(int(num_groups), m, n)
    if G < 1:
        G = 1
    while G < min(m, n) and (m * n) // G > param_budget:
        nxt = G * 2
        if m % nxt == 0 and n % nxt == 0:
            G = nxt
        else:
            break
    p = m // G
    q = n // G
    rem = max(0, int(param_budget) - G * p * q)
    k = min(m, rem // (m + n))
    return G, p, q, k


def add_blkdiag_inplace(
    W_perm: torch.Tensor,
    D: torch.Tensor,
    G: int,
    p: int,
    q: int,
) -> torch.Tensor:
    """Add ``D: (G, p, q)`` onto the ``G`` diagonal blocks of ``W_perm: (G*p, G*q)``."""
    W_view = W_perm.view(G, p, G, q)
    W_view.diagonal(dim1=0, dim2=2).add_(D.permute(1, 2, 0))
    return W_perm


def extract_blkdiag(
    Z_perm: torch.Tensor,
    G: int,
    p: int,
    q: int,
) -> torch.Tensor:
    """Extract the ``G`` diagonal blocks ``(G, p, q)`` from ``Z_perm: (G*p, G*q)``."""
    return Z_perm.view(G, p, G, q).diagonal(dim1=0, dim2=2).permute(2, 0, 1).contiguous()


def grassmann_project_horizontal(U: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
    """Project ``Z`` onto the horizontal Grassmann tangent space ``(I - U U^T) Z``."""
    if U.numel() == 0:
        return Z
    return Z - U @ (U.t() @ Z)


class _BDGLRLinearMaterializedFn(torch.autograd.Function):
    """Reference materialized forward/backward (exact oracle for factorized fast path)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        D: torch.Tensor,
        U: torch.Tensor,
        B: torch.Tensor,
        bias: torch.Tensor | None,
        inv_pm: torch.Tensor,
        inv_pn: torch.Tensor,
        pm: torch.Tensor,
        pn: torch.Tensor,
        no: int,
        ni: int,
        G: int,
        p: int,
        q: int,
        k: int,
        transposed: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, ni)

        if k > 0:
            W_perm = U @ B.t()
        else:
            W_perm = torch.zeros((G * p, G * q), dtype=D.dtype, device=D.device)
        add_blkdiag_inplace(W_perm, D, G, p, q)

        W_wide = W_perm.index_select(0, inv_pm).index_select(1, inv_pn)
        W = W_wide.t().contiguous() if transposed else W_wide
        W_act = W.to(x_2d.dtype)
        b_act = bias.to(x_2d.dtype) if bias is not None else None
        y = F.linear(x_2d, W_act, b_act)

        ctx.save_for_backward(x_2d, W_act, D, U, B, pm, pn)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.meta = (no, ni, G, p, q, k, transposed)
        return y.reshape(*orig_shape[:-1], no)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, W_act, D, U, B, pm, pn = ctx.saved_tensors
        no, ni, G, p, q, k, transposed = ctx.meta
        dy_2d = grad_out.reshape(-1, no)

        dx_2d = dy_2d @ W_act
        dW = (dy_2d.t() @ x_2d).to(D.dtype)
        G_wide = dW.t().contiguous() if transposed else dW
        G_perm = G_wide.index_select(0, pm).index_select(1, pn)

        dD = extract_blkdiag(G_perm, G, p, q)
        if k > 0:
            dU = grassmann_project_horizontal(U, G_perm @ B)
            dB = G_perm.t() @ U
        else:
            dU = torch.zeros_like(U)
            dB = torch.zeros_like(B)

        dbias = dy_2d.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None

        return (
            dx_2d.reshape(*grad_out.shape[:-1], ni),
            dD,
            dU,
            dB,
            dbias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _BDGLRLinearFactorizedFn(torch.autograd.Function):
    """Zero-materialization factorized forward/backward for ``BDGLRLinear``.

    Uses weight-side permutation for the low-rank term (saving shared ``x_2d`` instead
    of unshared permuted activations) and a single-launch fused Triton kernel when
    ``identity_perm=True`` on CUDA BF16/FP16.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        D: torch.Tensor,
        U: torch.Tensor,
        B: torch.Tensor,
        bias: torch.Tensor | None,
        inv_pm: torch.Tensor,
        inv_pn: torch.Tensor,
        pm: torch.Tensor,
        pn: torch.Tensor,
        no: int,
        ni: int,
        G: int,
        p: int,
        q: int,
        k: int,
        transposed: bool,
        identity_perm: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, ni)
        N = x_2d.shape[0]
        act_dtype = x_2d.dtype

        D_act = D if D.dtype == act_dtype else D.to(act_dtype)
        U_act = U if U.dtype == act_dtype else U.to(act_dtype)
        B_act = B if B.dtype == act_dtype else B.to(act_dtype)
        b_act = (bias if bias.dtype == act_dtype else bias.to(act_dtype)) if bias is not None else None

        if not transposed:
            # Wide/square: ni = n = G*q, no = m = G*p
            if identity_perm:
                h = x_2d @ B_act if k > 0 else x_2d.new_empty((N, 0))
                y_2d = _triton_bdglr_identity_fwd(x_2d, D_act, h, U_act, b_act, G, p, q, k) if _can_use_triton_identity(x_2d, p, q) else None
                if y_2d is None:
                    x_g = x_2d.view(N, G, q).transpose(0, 1)
                    y_2d = torch.bmm(x_g, D_act.transpose(1, 2)).transpose(0, 1).reshape(N, no)
                    if k > 0:
                        y_2d = y_2d.addmm(h, U_act.t())
                    if b_act is not None:
                        y_2d = y_2d + b_act
            else:
                B_orig = B_act.index_select(0, inv_pn) if k > 0 else B_act
                U_orig = U_act.index_select(0, inv_pm) if k > 0 else U_act
                h = x_2d @ B_orig if k > 0 else x_2d.new_empty((N, 0))
                x_g = x_2d.index_select(1, pn).view(N, G, q).transpose(0, 1)
                y_p = torch.bmm(x_g, D_act.transpose(1, 2)).transpose(0, 1).reshape(N, no)
                y_2d = y_p.index_select(1, inv_pm)
                if k > 0:
                    y_2d = y_2d.addmm(h, U_orig.t())
                if b_act is not None:
                    y_2d = y_2d + b_act
        else:
            # Tall: ni = m = G*p, no = n = G*q
            if identity_perm:
                h = x_2d @ U_act if k > 0 else x_2d.new_empty((N, 0))
                y_2d = _triton_bdglr_identity_fwd(x_2d, D_act.transpose(1, 2), h, B_act, b_act, G, q, p, k) if _can_use_triton_identity(x_2d, q, p) else None
                if y_2d is None:
                    x_g = x_2d.view(N, G, p).transpose(0, 1)
                    y_2d = torch.bmm(x_g, D_act).transpose(0, 1).reshape(N, no)
                    if k > 0:
                        y_2d = y_2d.addmm(h, B_act.t())
                    if b_act is not None:
                        y_2d = y_2d + b_act
            else:
                U_orig = U_act.index_select(0, inv_pm) if k > 0 else U_act
                B_orig = B_act.index_select(0, inv_pn) if k > 0 else B_act
                h = x_2d @ U_orig if k > 0 else x_2d.new_empty((N, 0))
                x_g = x_2d.index_select(1, pm).view(N, G, p).transpose(0, 1)
                y_p = torch.bmm(x_g, D_act).transpose(0, 1).reshape(N, no)
                y_2d = y_p.index_select(1, inv_pn)
                if k > 0:
                    y_2d = y_2d.addmm(h, B_orig.t())
                if b_act is not None:
                    y_2d = y_2d + b_act

        # Save shared x_2d (never unshared permuted x_p!) + tiny h (N, k)
        ctx.save_for_backward(x_2d, h, D, U, B, inv_pm, inv_pn, pm, pn)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.meta = (no, ni, G, p, q, k, transposed, identity_perm)
        return y_2d.reshape(*orig_shape[:-1], no)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_2d, h, D, U, B, inv_pm, inv_pn, pm, pn = ctx.saved_tensors
        no, ni, G, p, q, k, transposed, identity_perm = ctx.meta
        dy_2d = grad_out.reshape(-1, no)
        N = dy_2d.shape[0]
        act_dtype = dy_2d.dtype
        param_dtype = D.dtype

        D_act = D if D.dtype == act_dtype else D.to(act_dtype)
        U_act = U if U.dtype == act_dtype else U.to(act_dtype)
        B_act = B if B.dtype == act_dtype else B.to(act_dtype)

        if not transposed:
            # Wide/square: ni = n = G*q, no = m = G*p
            if identity_perm:
                dy_g = dy_2d.view(N, G, p).transpose(0, 1)
                x_g = x_2d.view(N, G, q).transpose(0, 1)
                if k > 0:
                    g_u = dy_2d @ U_act
                    dx_2d = _triton_bdglr_identity_fwd(dy_2d, D_act.transpose(1, 2), g_u, B_act, None, G, q, p, k) if _can_use_triton_identity(dy_2d, q, p) else None
                    if dx_2d is None:
                        dx_2d = torch.bmm(dy_g, D_act).transpose(0, 1).reshape(N, ni).addmm(g_u, B_act.t())
                    dU = grassmann_project_horizontal(U, (dy_2d.t() @ h).to(param_dtype))
                    dB = (x_2d.t() @ g_u).to(param_dtype)
                else:
                    dx_2d = _triton_bdglr_identity_fwd(dy_2d, D_act.transpose(1, 2), h, B_act, None, G, q, p, 0) if _can_use_triton_identity(dy_2d, q, p) else None
                    if dx_2d is None:
                        dx_2d = torch.bmm(dy_g, D_act).transpose(0, 1).reshape(N, ni)
                    dU = torch.zeros_like(U)
                    dB = torch.zeros_like(B)
                dD = torch.bmm(dy_g.transpose(1, 2), x_g).to(param_dtype)
            else:
                dy_g = dy_2d.index_select(1, pm).view(N, G, p).transpose(0, 1)
                x_g = x_2d.index_select(1, pn).view(N, G, q).transpose(0, 1)
                dx_2d = torch.bmm(dy_g, D_act).transpose(0, 1).reshape(N, ni).index_select(1, inv_pn)
                if k > 0:
                    U_orig = U_act.index_select(0, inv_pm)
                    B_orig = B_act.index_select(0, inv_pn)
                    g_u = dy_2d @ U_orig
                    dx_2d = dx_2d.addmm(g_u, B_orig.t())
                    dU_raw = (dy_2d.t() @ h).index_select(0, pm).to(param_dtype)
                    dU = grassmann_project_horizontal(U, dU_raw)
                    dB = (x_2d.t() @ g_u).index_select(0, pn).to(param_dtype)
                else:
                    dU = torch.zeros_like(U)
                    dB = torch.zeros_like(B)
                dD = torch.bmm(dy_g.transpose(1, 2), x_g).to(param_dtype)
        else:
            # Tall: ni = m = G*p, no = n = G*q
            if identity_perm:
                dy_g = dy_2d.view(N, G, q).transpose(0, 1)
                x_g = x_2d.view(N, G, p).transpose(0, 1)
                if k > 0:
                    g_b = dy_2d @ B_act
                    dx_2d = _triton_bdglr_identity_fwd(dy_2d, D_act, g_b, U_act, None, G, p, q, k) if _can_use_triton_identity(dy_2d, p, q) else None
                    if dx_2d is None:
                        dx_2d = torch.bmm(dy_g, D_act.transpose(1, 2)).transpose(0, 1).reshape(N, ni).addmm(g_b, U_act.t())
                    dU = grassmann_project_horizontal(U, (x_2d.t() @ g_b).to(param_dtype))
                    dB = (dy_2d.t() @ h).to(param_dtype)
                else:
                    dx_2d = _triton_bdglr_identity_fwd(dy_2d, D_act, h, U_act, None, G, p, q, 0) if _can_use_triton_identity(dy_2d, p, q) else None
                    if dx_2d is None:
                        dx_2d = torch.bmm(dy_g, D_act.transpose(1, 2)).transpose(0, 1).reshape(N, ni)
                    dU = torch.zeros_like(U)
                    dB = torch.zeros_like(B)
                dD = torch.bmm(x_g.transpose(1, 2), dy_g).to(param_dtype)
            else:
                dy_g = dy_2d.index_select(1, pn).view(N, G, q).transpose(0, 1)
                x_g = x_2d.index_select(1, pm).view(N, G, p).transpose(0, 1)
                dx_2d = torch.bmm(dy_g, D_act.transpose(1, 2)).transpose(0, 1).reshape(N, ni).index_select(1, inv_pm)
                if k > 0:
                    B_orig = B_act.index_select(0, inv_pn)
                    U_orig = U_act.index_select(0, inv_pm)
                    g_b = dy_2d @ B_orig
                    dx_2d = dx_2d.addmm(g_b, U_orig.t())
                    dU_raw = (x_2d.t() @ g_b).index_select(0, pm).to(param_dtype)
                    dU = grassmann_project_horizontal(U, dU_raw)
                    dB = (dy_2d.t() @ h).index_select(0, pn).to(param_dtype)
                else:
                    dU = torch.zeros_like(U)
                    dB = torch.zeros_like(B)
                dD = torch.bmm(x_g.transpose(1, 2), dy_g).to(param_dtype)

        dbias = dy_2d.sum(dim=0).to(ctx.bias_dtype) if ctx.has_bias else None

        return (
            dx_2d.reshape(*grad_out.shape[:-1], ni),
            dD,
            dU,
            dB,
            dbias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


_BDGLRLinearFn = _BDGLRLinearFactorizedFn


class BDGLRLinear(nn.Module):
    """Pure drop-in ``nn.Linear`` replacement using Block-Diagonal + Grassmann Low-Rank weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        param_budget: int | None = None,
        compression_x: float | None = None,
        num_groups: int = 4,
        bias: bool = False,
        perm_mode: Literal["random", "identity"] = "random",
        head_energy_frac: float = -1.0,
        residual_scale: float = 1.0,
        factorized: bool = True,
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if param_budget is not None and compression_x is not None:
            raise ValueError("specify at most one of param_budget and compression_x")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.transposed = self.out_features > self.in_features
        self.m = min(self.out_features, self.in_features)
        self.n = max(self.out_features, self.in_features)
        self.factorized = bool(factorized)

        if param_budget is None:
            cx = 3.0 if compression_x is None else float(compression_x)
            if cx <= 0.0:
                raise ValueError(f"compression_x must be positive, got {cx}")
            budget = int(round(float(self.out_features * self.in_features) / cx))
        else:
            budget = int(param_budget)

        G, p, q, k = bdglr_param_split(
            self.out_features, self.in_features, budget, num_groups=int(num_groups)
        )
        self.G = G
        self.p = p
        self.q = q
        self.k = k

        if perm_mode == "identity":
            pm = torch.arange(self.m, device=device, dtype=torch.long)
            pn = torch.arange(self.n, device=device, dtype=torch.long)
            self._identity_perm = True
        elif perm_mode == "random":
            pm = torch.randperm(self.m, device=device)
            pn = torch.randperm(self.n, device=device)
            self._identity_perm = False
        else:
            raise ValueError(f"perm_mode must be 'random' or 'identity', got {perm_mode!r}")

        inv_pm = torch.empty_like(pm)
        inv_pm[pm] = torch.arange(self.m, device=device, dtype=torch.long)
        inv_pn = torch.empty_like(pn)
        inv_pn[pn] = torch.arange(self.n, device=device, dtype=torch.long)
        self.register_buffer("pm", pm)
        self.register_buffer("pn", pn)
        self.register_buffer("inv_pm", inv_pm)
        self.register_buffer("inv_pn", inv_pn)

        # Dense-matched Frobenius energy E[||W||_F^2] = (out_features / 3) * residual_scale^2
        E_total = (float(self.out_features) / 3.0) * (float(residual_scale) ** 2)
        if k > 0 and float(head_energy_frac) >= 0.0:
            head_frac = float(head_energy_frac)
        else:
            head_frac = float(k) / float(self.m) if k > 0 else 0.0
        E_bulk = E_total * max(0.0, 1.0 - head_frac)

        init_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        Q_d, _ = torch.linalg.qr(
            torch.randn((G, q, p), dtype=init_dtype, device=device), mode="reduced"
        )
        D_init = (Q_d.transpose(1, 2).contiguous() * math.sqrt(E_bulk / float(self.m))).to(dtype)

        if k > 0:
            U_init, _ = torch.linalg.qr(
                torch.randn((self.m, k), dtype=init_dtype, device=device), mode="reduced"
            )
            Q_b, _ = torch.linalg.qr(
                torch.randn((self.n, k), dtype=init_dtype, device=device), mode="reduced"
            )
            U_init = U_init.to(dtype)
            B_init = (Q_b * math.sqrt((E_total * head_frac) / float(k))).to(dtype)
        else:
            U_init = torch.zeros((self.m, 0), dtype=dtype, device=device)
            B_init = torch.zeros((self.n, 0), dtype=dtype, device=device)

        self.D = nn.Parameter(D_init)
        self.U = nn.Parameter(U_init.contiguous())
        self.B = nn.Parameter(B_init.contiguous())
        if bias:
            self.bias = nn.Parameter(torch.zeros((self.out_features,), dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    def _refresh_identity_perm_flag(self) -> None:
        id_m = torch.arange(self.m, device=self.pm.device, dtype=self.pm.dtype)
        id_n = torch.arange(self.n, device=self.pn.device, dtype=self.pn.dtype)
        self._identity_perm = bool(torch.equal(self.pm, id_m) and torch.equal(self.pn, id_n))

    @torch.no_grad()
    def set_permutations(self, pm: torch.Tensor, pn: torch.Tensor) -> None:
        """Update row/column permutations and refresh inverse buffers and fast-path flags."""
        self.pm.copy_(pm)
        self.pn.copy_(pn)
        inv_pm = torch.empty_like(self.pm)
        inv_pm[self.pm] = torch.arange(self.m, device=self.pm.device, dtype=self.pm.dtype)
        inv_pn = torch.empty_like(self.pn)
        inv_pn[self.pn] = torch.arange(self.n, device=self.pn.device, dtype=self.pn.dtype)
        self.inv_pm.copy_(inv_pm)
        self.inv_pn.copy_(inv_pn)
        self._refresh_identity_perm_flag()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        self._refresh_identity_perm_flag()

    @property
    def num_weight_params(self) -> int:
        return int(self.D.numel() + self.U.numel() + self.B.numel())

    @property
    def compression_ratio(self) -> float:
        return float(self.out_features * self.in_features) / float(max(1, self.num_weight_params))

    def synthesize_weight(self) -> torch.Tensor:
        """Materialize the exact dense ``(out_features, in_features)`` weight matrix."""
        if self.k > 0:
            W_perm = self.U @ self.B.t()
        else:
            W_perm = torch.zeros((self.m, self.n), dtype=self.D.dtype, device=self.D.device)
        add_blkdiag_inplace(W_perm, self.D, self.G, self.p, self.q)
        if self._identity_perm:
            W_wide = W_perm
        else:
            W_wide = W_perm.index_select(0, self.inv_pm).index_select(1, self.inv_pn)
        return W_wide.t().contiguous() if self.transposed else W_wide

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.factorized:
            return _BDGLRLinearFactorizedFn.apply(
                x,
                self.D,
                self.U,
                self.B,
                self.bias,
                self.inv_pm,
                self.inv_pn,
                self.pm,
                self.pn,
                self.out_features,
                self.in_features,
                self.G,
                self.p,
                self.q,
                self.k,
                self.transposed,
                self._identity_perm,
            )
        return _BDGLRLinearMaterializedFn.apply(
            x,
            self.D,
            self.U,
            self.B,
            self.bias,
            self.inv_pm,
            self.inv_pn,
            self.pm,
            self.pn,
            self.out_features,
            self.in_features,
            self.G,
            self.p,
            self.q,
            self.k,
            self.transposed,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"G={self.G}, p={self.p}, q={self.q}, k={self.k}, "
            f"compression={self.compression_ratio:.2f}x, bias={self.bias is not None}, "
            f"factorized={self.factorized}"
        )


__all__ = [
    "BDGLRLinear",
    "add_blkdiag_inplace",
    "bdglr_param_split",
    "extract_blkdiag",
    "grassmann_project_horizontal",
]
