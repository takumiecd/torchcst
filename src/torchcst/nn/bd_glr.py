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
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F


def bdglr_param_split(
    out_features: int,
    in_features: int,
    param_budget: int,
    *,
    num_groups: int = 4,
) -> tuple[int, int, int, int]:
    """Compute ``(G, p, q, k)`` strictly satisfying ``G * p * q + k * (m + n) <= param_budget``.

    Here ``m = min(out_features, in_features)`` and ``n = max(out_features, in_features)``.
    If the requested ``num_groups`` makes the block-diagonal term alone exceed
    ``param_budget``, ``G`` is doubled until ``(m * n) // G <= param_budget`` (while
    dividing both ``m`` and ``n``).
    """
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


class _BDGLRLinearFn(torch.autograd.Function):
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


class BDGLRLinear(nn.Module):
    """Pure drop-in ``nn.Linear`` replacement using Block-Diagonal + Grassmann Low-Rank weights.

    Parameters
    ----------
    in_features:
        Size of each input sample.
    out_features:
        Size of each output sample.
    param_budget:
        Maximum total parameter budget for ``(D, U, B)``. Mutually exclusive with
        ``compression_x``; if neither is set, defaults to ``compression_x = 3.0``.
    compression_x:
        Target compression ratio ``(out_features * in_features) / param_budget``.
    num_groups:
        Number of diagonal blocks ``G`` (default ``4``).
    bias:
        If ``True``, adds a learnable bias of shape ``(out_features,)``.
    perm_mode:
        ``"random"`` (default for training from scratch) or ``"identity"`` (preserves
        attention-head / channel block alignment for pretrained model conversion).
    head_energy_frac:
        Fraction of initial Frobenius energy assigned to ``U B^T``. If negative (default),
        uses the spectral-isotropic proportion ``k / m``.
    residual_scale:
        Optional multiplicative scale on initial Frobenius energy (e.g. ``1 / sqrt(2L)``).
    """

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
        elif perm_mode == "random":
            pm = torch.randperm(self.m, device=device)
            pn = torch.randperm(self.n, device=device)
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

        # Spectral-isotropic Haar semi-orthogonal init for D_g (p <= q): EffR(blkdiag(D)) == m
        Q_d, _ = torch.linalg.qr(
            torch.randn((G, q, p), dtype=dtype, device=device), mode="reduced"
        )
        D_init = Q_d.transpose(1, 2).contiguous() * math.sqrt(E_bulk / float(self.m))

        if k > 0:
            U_init, _ = torch.linalg.qr(
                torch.randn((self.m, k), dtype=dtype, device=device), mode="reduced"
            )
            Q_b, _ = torch.linalg.qr(
                torch.randn((self.n, k), dtype=dtype, device=device), mode="reduced"
            )
            B_init = Q_b * math.sqrt((E_total * head_frac) / float(k))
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
        W_wide = W_perm.index_select(0, self.inv_pm).index_select(1, self.inv_pn)
        return W_wide.t().contiguous() if self.transposed else W_wide

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _BDGLRLinearFn.apply(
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
            f"compression={self.compression_ratio:.2f}x, bias={self.bias is not None}"
        )


__all__ = [
    "BDGLRLinear",
    "add_blkdiag_inplace",
    "bdglr_param_split",
    "extract_blkdiag",
    "grassmann_project_horizontal",
]
