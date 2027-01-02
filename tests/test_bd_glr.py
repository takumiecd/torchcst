"""Independent FP64 oracle and mathematical contract tests for BD-GLR & Coupled Full-JTJ."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from torchcst import (
    BDGLRLinear,
    CoupledBDGLRGramOp,
    CoupledBDGLRJTJAdamW,
    bdglr_param_split,
    bdglr_transfer_hyperparams,
    convert_linear_to_bdglr,
    fit_bdglr_weighted_als,
)
from torchcst.nn.bd_glr import grassmann_project_horizontal
from torchcst.optim.bd_glr import lanczos_inv_sqrt_flat, stiefel_polar_retract


@pytest.mark.parametrize("shape", [(16, 16), (16, 32), (32, 16)])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("perm_mode", ["random", "identity"])
def test_bdglr_fp64_forward_and_backward_oracle(shape, bias, perm_mode):
    torch.manual_seed(42)
    no, ni = shape
    layer = BDGLRLinear(
        ni,
        no,
        compression_x=2.5,
        num_groups=4,
        bias=bias,
        perm_mode=perm_mode,
        dtype=torch.float64,
    )
    assert layer.num_weight_params <= int(round((no * ni) / 2.5))
    if layer.k > 0:
        orth_err = (layer.U.t() @ layer.U - torch.eye(layer.k, dtype=torch.float64)).abs().max().item()
        assert orth_err < 1e-12

    x = torch.randn(5, 3, ni, dtype=torch.float64, requires_grad=True)
    y = layer(x)

    # Independent forward oracle via synthesize_weight
    W_ref = layer.synthesize_weight()
    y_ref = torch.nn.functional.linear(x, W_ref, layer.bias)
    assert (y - y_ref).abs().max().item() < 1e-13

    # Independent backward oracle via dense autograd on W(D, U, B)
    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    dx_got = x.grad.clone()
    dD_got = layer.D.grad.clone()
    dU_got = layer.U.grad.clone()
    dB_got = layer.B.grad.clone()
    db_got = layer.bias.grad.clone() if bias else None

    x2 = x.detach().clone().requires_grad_(True)
    D2 = layer.D.detach().clone().requires_grad_(True)
    U2 = layer.U.detach().clone().requires_grad_(True)
    B2 = layer.B.detach().clone().requires_grad_(True)
    b2 = layer.bias.detach().clone().requires_grad_(True) if bias else None

    W_perm = U2 @ B2.t() if layer.k > 0 else torch.zeros((layer.m, layer.n), dtype=torch.float64)
    W_blk = torch.zeros_like(W_perm)
    for g in range(layer.G):
        W_blk[g * layer.p : (g + 1) * layer.p, g * layer.q : (g + 1) * layer.q] = D2[g]
    W_wide = (W_perm + W_blk).index_select(0, layer.inv_pm).index_select(1, layer.inv_pn)
    W2 = W_wide.t() if layer.transposed else W_wide
    y2 = torch.nn.functional.linear(x2, W2, b2)
    y2.backward(grad_out)

    assert (dx_got - x2.grad).abs().max().item() < 1e-12
    assert (dD_got - D2.grad).abs().max().item() < 1e-12
    assert (dB_got - B2.grad).abs().max().item() < 1e-12
    # dU must match exact horizontal Grassmann projection of ambient Euclidean gradient
    dU_expected = grassmann_project_horizontal(U2.detach(), U2.grad)
    assert (dU_got - dU_expected).abs().max().item() < 1e-12
    if bias:
        assert (db_got - b2.grad).abs().max().item() < 1e-12


def test_coupled_gram_op_symmetry_and_lanczos_exactness():
    torch.manual_seed(7)
    layer = BDGLRLinear(16, 12, compression_x=2.5, num_groups=4, dtype=torch.float64)
    eps_d = 1e-4
    op = CoupledBDGLRGramOp(layer.D.detach(), layer.U.detach(), layer.B.detach(), layer.G, layer.p, layer.q, layer.k, eps_d)

    total = sum(op.sizes)
    v = op.project_tangent(torch.randn(total, dtype=torch.float64))
    w = op.project_tangent(torch.randn(total, dtype=torch.float64))

    # Symmetry: <v, B w> == <B v, w>
    lhs = torch.dot(v, op.gram(w)).item()
    rhs = torch.dot(op.gram(v), w).item()
    assert abs(lhs - rhs) < 1e-12

    # Build explicit matrix of B_op on tangent space and verify K=3 Lanczos vs exact eigh
    cols = []
    for i in range(total):
        e = torch.zeros(total, dtype=torch.float64)
        e[i] = 1.0
        cols.append(op.gram(op.project_tangent(e)))
    B_mat = torch.stack(cols, dim=1)
    B_mat = 0.5 * (B_mat + B_mat.t())
    evals, evecs = torch.linalg.eigh(B_mat)
    # Only nonzero eigenvalues belong to the horizontal tangent subspace
    pos = evals > 1e-9
    inv_sqrt_ref = (evecs[:, pos] * evals[pos].rsqrt().unsqueeze(0)) @ (evecs[:, pos].t() @ v)

    inv_sqrt_k3 = lanczos_inv_sqrt_flat(op, v, steps=3, clamp_min=eps_d)
    # K=3 Lanczos captures the well-conditioned bulk accurately; higher K converges to machine accuracy
    rel_err_k3 = (inv_sqrt_k3 - inv_sqrt_ref).norm().item() / inv_sqrt_ref.norm().item()
    assert rel_err_k3 < 0.2

    inv_sqrt_k16 = lanczos_inv_sqrt_flat(op, v, steps=16, clamp_min=eps_d)
    rel_err_k16 = (inv_sqrt_k16 - inv_sqrt_ref).norm().item() / inv_sqrt_ref.norm().item()
    assert rel_err_k16 < 1e-6


def test_bdglr_k0_edge_case_and_state_dict_roundtrip():
    torch.manual_seed(11)
    # Tight budget leaving k = 0 (pure block-diagonal)
    layer = BDGLRLinear(16, 16, param_budget=64, num_groups=4, dtype=torch.float64)
    assert layer.k == 0
    x = torch.randn(4, 16, dtype=torch.float64, requires_grad=True)
    y = layer(x)
    y.sum().backward()
    assert x.grad is not None and layer.D.grad is not None

    # Full state_dict checkpoint roundtrip (buffers pm/pn/inv_pm/inv_pn preserved!)
    layer2 = BDGLRLinear(16, 16, param_budget=64, num_groups=4, dtype=torch.float64)
    layer2.load_state_dict(layer.state_dict())
    assert torch.allclose(layer2(x.detach()), y.detach(), atol=1e-13)


def test_coupled_bdglr_optimizer_step_retraction_and_transport():
    torch.manual_seed(123)
    model = nn.Sequential(
        BDGLRLinear(32, 64, compression_x=3.0, num_groups=4, dtype=torch.float64),
        nn.SiLU(),
        BDGLRLinear(64, 32, compression_x=3.0, num_groups=4, dtype=torch.float64),
    )
    lr, amp_wd = bdglr_transfer_hyperparams(1e-3, 0.1, model[0].compression_ratio)
    assert math.isclose(lr * amp_wd, 1e-3 * 0.1, rel_tol=1e-12)

    opt = CoupledBDGLRJTJAdamW(
        model.parameters(),
        model=model,
        lr=lr,
        amplitude_weight_decay=amp_wd,
        jtj_eps=1e-4,
        jtj_steps=3,
        transport_first=True,
    )
    x = torch.randn(8, 32, dtype=torch.float64)
    target = torch.randn(8, 32, dtype=torch.float64)

    losses = []
    for _ in range(5):
        opt.zero_grad()
        loss = (model(x) - target).square().mean()
        losses.append(loss.item())
        loss.backward()
        opt.step()

        for mod in model.modules():
            if isinstance(mod, BDGLRLinear) and mod.k > 0:
                # U stays strictly on St(m, k)
                orth = (mod.U.t() @ mod.U - torch.eye(mod.k, dtype=torch.float64)).abs().max().item()
                assert orth < 1e-12
                # Transported first moment m_U stays strictly horizontal: U^T m_U == 0
                st = opt.state[mod.D]
                assert int(st["step"].item()) == len(losses)
                op = CoupledBDGLRGramOp(mod.D, mod.U, mod.B, mod.G, mod.p, mod.q, mod.k, 1e-4)
                _, m_U, _ = op.unpack(st["exp_avg"])
                horiz = (mod.U.t() @ m_U).abs().max().item()
                assert horiz < 1e-12

    assert losses[-1] < losses[0]


@pytest.mark.parametrize("shape", [(32, 64), (64, 32), (32, 32)])
def test_weighted_als_conversion_beats_unweighted_and_preserves_stiefel(shape):
    torch.manual_seed(9)
    no, ni = shape
    dense = nn.Linear(ni, no, bias=True, dtype=torch.float64)

    # Anisotropic input covariance H = A A^T + 1e-2 I
    A = torch.randn(ni, ni, dtype=torch.float64) * 0.1
    A[:, :4] *= 15.0
    H = A @ A.t() + 1e-2 * torch.eye(ni, dtype=torch.float64)

    cst_w, info_w = convert_linear_to_bdglr(
        dense, H, compression_x=3.0, num_groups=4, perm_mode="best", als_iters=10, calc_dtype=torch.float64
    )
    cst_f, _ = convert_linear_to_bdglr(
        dense, None, compression_x=3.0, num_groups=4, perm_mode="identity", als_iters=10, calc_dtype=torch.float64
    )

    # Check exact orthogonality & bias copy
    orth = (cst_w.U.t() @ cst_w.U - torch.eye(cst_w.k, dtype=torch.float64)).abs().max().item()
    assert orth < 1e-12
    assert torch.allclose(cst_w.bias, dense.bias)

    # Weighted ALS must achieve strictly lower output MSE under input distribution x ~ N(0, H)
    evals, evecs = torch.linalg.eigh(H)
    sqrt_H = (evecs * evals.sqrt().unsqueeze(0)) @ evecs.t()
    W_t = dense.weight.detach()
    err_w = ((W_t - cst_w.synthesize_weight()) @ sqrt_H).pow(2).sum().item()
    err_f = ((W_t - cst_f.synthesize_weight()) @ sqrt_H).pow(2).sum().item()
    assert err_w < err_f * 0.25
    assert info_w["weighted_rel_mse"] < 0.05


def test_bdglr_param_split_linear_scaling():
    # Fixed p = 256 across D = 512, 1024, 2048 gives exact P(D) = c * D (alpha = 1.0)
    totals = []
    for D, G in [(512, 2), (1024, 4), (2048, 8)]:
        budget = 350 * D
        g_out, p, q, k = bdglr_param_split(D, D, budget, num_groups=G)
        assert g_out == G and p == 256 and q == 256 and k == 47
        totals.append(g_out * p * q + k * (2 * D))
    assert totals[1] == 2 * totals[0]
    assert totals[2] == 2 * totals[1]


def test_stiefel_polar_retract_orthonormal():
    torch.manual_seed(0)
    Y = torch.randn(32, 8, dtype=torch.float64)
    Q = stiefel_polar_retract(Y)
    assert (Q.t() @ Q - torch.eye(8, dtype=torch.float64)).abs().max().item() < 1e-13
