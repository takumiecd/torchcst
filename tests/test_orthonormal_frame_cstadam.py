"""Independent oracle and contract tests for Orthonormal Tangent-Frame CSTAdam (Algorithm 1')."""

from __future__ import annotations

import copy

import pytest
import torch

from torchcst import CSTAdam, CSTAdamW, CSTLinear, chart_presets, kernels
from torchcst._backends.torch.kernels.split_fourier import _wave
from torchcst._backends.torch.updates.fourier_moments import _frame_transfer


def _q_factor(n: int, theta: torch.Tensor) -> torch.Tensor:
    return 1.0 - (3.0 * n * n) / (4.0 * (n * n - 1.0)) * torch.sin(2.0 * theta)


def _cone_frame(xi: torch.Tensor, no: int, ni: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent autograd oracle for orthonormal frame U_r (U_r^T U_r = I_5)."""
    zo, to, zi, ti = xi[0], xi[1], xi[2], xi[3]

    def uo_fn(z, th):
        return _wave(torch.stack((z, th))[None], no)[0]

    def ui_fn(z, th):
        return _wave(torch.stack((z, th))[None], ni)[0]

    uo = uo_fn(zo, to)
    ui = ui_fn(zi, ti)
    duo_dz, duo_dt = torch.autograd.functional.jacobian(uo_fn, (zo, to))
    dui_dz, dui_dt = torch.autograd.functional.jacobian(ui_fn, (zi, ti))

    sq_qo = _q_factor(no, to).sqrt()
    sq_qi = _q_factor(ni, ti).sqrt()
    cols = [
        torch.outer(uo, ui).flatten(),
        torch.outer(duo_dz / sq_qo, ui).flatten(),
        torch.outer(duo_dt, ui).flatten(),
        torch.outer(uo, dui_dz / sq_qi).flatten(),
        torch.outer(uo, dui_dt).flatten(),
    ]
    return torch.stack(cols, dim=1), torch.stack(
        (torch.tensor(1.0, dtype=xi.dtype), sq_qo, torch.tensor(1.0, dtype=xi.dtype), sq_qi, torch.tensor(1.0, dtype=xi.dtype))
    )


def _oracle_step(
    points: torch.Tensor,
    weight_grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    step_num: int,
    widths: tuple[int, int],
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    movement_penalty: float = 0.0,
    amplitude_weight_decay: float = 0.0,
    transport_first: bool = True,
    field_ratios: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP64 Algorithm 1' oracle using explicit U_r matrices."""
    no, ni = widths
    b1, b2 = betas
    bc1 = 1.0 - b1**step_num
    bc2 = 1.0 - b2**step_num
    g_vec = weight_grad.flatten()
    ratios = torch.tensor(field_ratios, dtype=points.dtype)

    p_next = points.clone()
    m_next = m.clone()
    v_next = v.clone()
    for r in range(points.shape[0]):
        Um, qm = _cone_frame(points[r, 1:], no, ni)
        gt = Um.T @ g_vec
        if points[r, 0].abs().item() <= 1e-12:
            # Path 1 recovers g_tilde[0] exactly at a=0 and sets g_tilde[1:5]=0.
            gt = gt.clone()
            gt[1:] = 0.0
        mr = b1 * m[r] + (1.0 - b1) * gt
        vr = b2 * v[r] + (1.0 - b2) * gt.square()
        v_next[r] = vr
        if lr == 0.0:
            m_next[r] = mr
            continue
        denom = (vr / bc2).clamp_min(0.0).sqrt() + eps + lr * movement_penalty
        d_tilde = (-lr * (mr / bc1) / denom) * ratios
        new_a = points[r, 0] + d_tilde[0] - (lr * amplitude_weight_decay) * points[r, 0]
        v_perp = d_tilde[1:]
        den_cone = new_a.square() + v_perp.square().sum()
        w = (new_a / den_cone) * v_perp if den_cone.item() > 0.0 else torch.zeros_like(v_perp)
        p_next[r, 0] = new_a
        p_next[r, 1:] = points[r, 1:] + w / qm[1:]
        if transport_first:
            Up, _ = _cone_frame(p_next[r, 1:], no, ni)
            m_next[r] = (Up.T @ Um) @ mr
        else:
            m_next[r] = mr
    return p_next, m_next, v_next


def test_frame_transfer_matches_explicit_orthonormal_frames_and_is_contractive():
    torch.manual_seed(7)
    no, ni = 16, 12
    old = torch.randn(6, 5, dtype=torch.float64) * 2.5
    new = torch.randn(6, 5, dtype=torch.float64) * 2.5
    # Include exact zero amplitude and sign flips: guard-free transport ignores amplitude!
    old[0, 0] = 0.0
    new[1, 0] = 0.0
    old[2, 0] = -0.25
    new[2, 0] = 0.31

    q_closed = _frame_transfer(new, old, (no, ni))
    for r in range(old.shape[0]):
        Um, _ = _cone_frame(old[r, 1:], no, ni)
        Up, _ = _cone_frame(new[r, 1:], no, ni)
        q_exact = Up.T @ Um
        torch.testing.assert_close(q_closed[r], q_exact, rtol=0.0, atol=1e-12)
        op_norm = torch.linalg.svdvals(q_closed[r])[0].item()
        assert op_norm <= 1.0 + 1e-12


@pytest.mark.parametrize("opt_cls", [CSTAdam, CSTAdamW])
@pytest.mark.parametrize("transport_first", [True, False])
@pytest.mark.parametrize("movement_penalty", [None, 0.0, 0.25])
def test_orthonormal_frame_matches_explicit_oracle_cpu_fp64(
    opt_cls, transport_first, movement_penalty
):
    torch.manual_seed(11)
    no, ni, atoms = 12, 8, 5
    layer = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        dtype=torch.float64,
    )
    with torch.no_grad():
        layer.atoms.p.copy_(torch.randn(atoms, 5, dtype=torch.float64) * 0.4)
        layer.atoms.p[:, 0] = torch.tensor([0.35, -0.22, 0.0, 0.17, -0.41], dtype=torch.float64)

    lr = 0.015
    betas = (0.85, 0.92)
    eps = 1e-6
    amp_wd = 0.05 if opt_cls is CSTAdamW else 0.0
    kwargs = {
        "model": layer,
        "lr": lr,
        "betas": betas,
        "eps": eps,
        "movement_penalty": movement_penalty,
        "transport_first": transport_first,
        "orthonormal_frame": True,
        "check_finite": True,
    }
    if opt_cls is CSTAdamW:
        kwargs["amplitude_weight_decay"] = amp_wd
    opt = opt_cls(layer.parameters(), **kwargs)
    assert opt._fourier_options.orthonormal_frame is True
    expected_pen = 0.0 if movement_penalty is None else movement_penalty
    assert opt._fourier_options.movement_penalty == expected_pen

    p_ref = layer.atoms.p.detach().clone()
    m_ref = torch.zeros_like(p_ref)
    v_ref = torch.zeros_like(p_ref)

    for t in range(1, 6):
        x = torch.randn(3, ni, dtype=torch.float64)
        tgt = torch.randn(3, no, dtype=torch.float64)
        opt.zero_grad()
        y = layer(x)
        loss = 0.5 * (y - tgt).square().sum()
        loss.backward()
        grad_before = layer.atoms.p.grad.detach().clone()
        # Exact ambient weight gradient G_W = (y - tgt)^T x
        G_W = (y.detach() - tgt).T @ x
        opt.step()
        # Orthonormal-frame step must not mutate user's coordinate gradient
        torch.testing.assert_close(layer.atoms.p.grad, grad_before, rtol=0.0, atol=0.0)

        p_ref, m_ref, v_ref = _oracle_step(
            p_ref,
            G_W,
            m_ref,
            v_ref,
            t,
            (no, ni),
            lr=lr,
            betas=betas,
            eps=eps,
            movement_penalty=expected_pen,
            amplitude_weight_decay=amp_wd,
            transport_first=transport_first,
        )
        torch.testing.assert_close(layer.atoms.p.detach(), p_ref, rtol=1e-11, atol=1e-11)
        st = opt.state[layer.atoms.p]
        torch.testing.assert_close(st["exp_avg"], m_ref, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(st["exp_avg_sq"], v_ref, rtol=1e-11, atol=1e-11)


def test_orthonormal_frame_folded_external_scale_equivariance_prop2():
    """Proposition 2: y_ext = s W(a, xi) x == y_fold = W(s a, xi) x step-for-step."""
    torch.manual_seed(23)
    no, ni, atoms = 12, 8, 6
    s = 0.125
    eta_ext, eps_ext = 0.01, 1e-6

    ext = CSTLinear(
        chart_presets.regular_grid(no),
        chart_presets.regular_grid(ni),
        atoms=atoms,
        kernel=kernels.split_fourier(),
        dtype=torch.float64,
    )
    fold = copy.deepcopy(ext)
    with torch.no_grad():
        init_p = torch.randn(atoms, 5, dtype=torch.float64) * 0.3
        init_p[:, 0] = torch.tensor([0.24, -0.31, 0.18, -0.27, 0.19, -0.22], dtype=torch.float64)
        ext.atoms.p.copy_(init_p)
        fold.atoms.p.copy_(init_p)
        fold.atoms.p[:, 0].mul_(s)

    opt_ext = CSTAdamW(
        ext.parameters(),
        model=ext,
        lr=eta_ext,
        betas=(0.9, 0.95),
        eps=eps_ext,
        amplitude_weight_decay=0.04,
        orthonormal_frame=True,
    )
    opt_fold = CSTAdamW(
        fold.parameters(),
        model=fold,
        lr=s * eta_ext,
        betas=(0.9, 0.95),
        eps=eps_ext / s,
        amplitude_weight_decay=0.04 / s,
        orthonormal_frame=True,
    )

    for _ in range(10):
        x = torch.randn(4, ni, dtype=torch.float64)
        tgt = torch.randn(4, no, dtype=torch.float64)
        opt_ext.zero_grad()
        opt_fold.zero_grad()
        ye = s * ext(x)
        yf = fold(x)
        torch.testing.assert_close(ye, yf, rtol=1e-12, atol=1e-12)
        (0.5 * (ye - tgt).square().mean()).backward()
        (0.5 * (yf - tgt).square().mean()).backward()
        opt_ext.step()
        opt_fold.step()


def test_orthonormal_frame_validation_and_checkpoint_contract():
    layer = CSTLinear(
        chart_presets.regular_grid(8),
        chart_presets.regular_grid(8),
        atoms=4,
        kernel=kernels.split_fourier(),
    )
    with pytest.raises(ValueError, match="transport_second=False"):
        CSTAdam(layer.parameters(), model=layer, orthonormal_frame=True, transport_second=True)
    with pytest.raises(TypeError, match="bool"):
        CSTAdamW(layer.parameters(), model=layer, orthonormal_frame=1)  # type: ignore[arg-type]

    layer_coord = copy.deepcopy(layer)
    opt_frame = CSTAdamW(layer.parameters(), model=layer, orthonormal_frame=True)
    opt_coord = CSTAdamW(layer_coord.parameters(), model=layer_coord, orthonormal_frame=False)
    sd_frame = opt_frame.state_dict()
    sd_coord = opt_coord.state_dict()
    assert sd_frame["cst"]["split_fourier"]["orthonormal_frame"] is True
    assert "orthonormal_frame" not in sd_coord["cst"]["split_fourier"]
    with pytest.raises(ValueError, match="contract differs"):
        opt_coord.load_state_dict(sd_frame)
    with pytest.raises(ValueError, match="contract differs"):
        opt_frame.load_state_dict(sd_coord)

    # Round-trip checkpoint restore works cleanly
    x = torch.randn(2, 8)
    layer(x).sum().backward()
    opt_frame.step()
    saved = copy.deepcopy(opt_frame.state_dict())
    layer_reloaded = copy.deepcopy(layer)
    opt_reloaded = CSTAdamW(layer_reloaded.parameters(), model=layer_reloaded, orthonormal_frame=True)
    opt_reloaded.load_state_dict(saved)
    torch.testing.assert_close(
        opt_reloaded.state[layer_reloaded.atoms.p]["exp_avg"],
        opt_frame.state[layer.atoms.p]["exp_avg"],
    )


def test_orthonormal_frame_lr_zero_and_mixed_ordinary_params():
    torch.manual_seed(3)
    model = torch.nn.Sequential(
        CSTLinear(
            chart_presets.regular_grid(8),
            chart_presets.regular_grid(8),
            atoms=4,
            kernel=kernels.split_fourier(),
            dtype=torch.float64,
        ),
        torch.nn.Linear(8, 8, dtype=torch.float64),
    )
    opt = CSTAdamW(
        [
            {"params": [model[0].atoms.p], "lr": 0.0, "weight_decay": 0.0},
            {"params": list(model[1].parameters()), "lr": 1e-2, "weight_decay": 0.1},
        ],
        model=model,
        orthonormal_frame=True,
    )
    p0 = model[0].atoms.p.detach().clone()
    w0 = model[1].weight.detach().clone()
    x = torch.randn(2, 8, dtype=torch.float64)
    model(x).square().sum().backward()
    opt.step()
    torch.testing.assert_close(model[0].atoms.p.detach(), p0)
    assert opt.state[model[0].atoms.p]["step"].item() == 1.0
    assert not torch.allclose(model[1].weight.detach(), w0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("num_layers", [1, 3])
def test_orthonormal_frame_cuda_matches_cpu_reference(dtype, num_layers):
    torch.manual_seed(42)
    layers_cpu = torch.nn.ModuleList(
        [
            CSTLinear(
                chart_presets.regular_grid(16),
                chart_presets.regular_grid(12),
                atoms=32,
                kernel=kernels.split_fourier(),
                dtype=dtype,
            )
            for _ in range(num_layers)
        ]
    )
    layers_gpu = copy.deepcopy(layers_cpu).cuda()

    opt_cpu = CSTAdamW(
        layers_cpu.parameters(),
        model=layers_cpu,
        lr=0.01,
        betas=(0.9, 0.95),
        eps=1e-6,
        amplitude_weight_decay=0.03,
        orthonormal_frame=True,
    )
    opt_gpu = CSTAdamW(
        layers_gpu.parameters(),
        model=layers_gpu,
        lr=0.01,
        betas=(0.9, 0.95),
        eps=1e-6,
        amplitude_weight_decay=0.03,
        orthonormal_frame=True,
    )

    atol = 1e-11 if dtype == torch.float64 else 5e-5
    rtol = 1e-11 if dtype == torch.float64 else 5e-5
    for _ in range(5):
        opt_cpu.zero_grad()
        opt_gpu.zero_grad()
        for lc, lg in zip(layers_cpu, layers_gpu, strict=True):
            g = torch.randn_like(lc.atoms.p)
            lc.atoms.p.grad = g.clone()
            lg.atoms.p.grad = g.cuda()
        opt_cpu.step()
        opt_gpu.step()
        for lc, lg in zip(layers_cpu, layers_gpu, strict=True):
            torch.testing.assert_close(lg.atoms.p.cpu(), lc.atoms.p, rtol=rtol, atol=atol)
            torch.testing.assert_close(
                opt_gpu.state[lg.atoms.p]["exp_avg"].cpu(),
                opt_cpu.state[lc.atoms.p]["exp_avg"],
                rtol=rtol,
                atol=atol,
            )
            torch.testing.assert_close(
                opt_gpu.state[lg.atoms.p]["exp_avg_sq"].cpu(),
                opt_cpu.state[lc.atoms.p]["exp_avg_sq"],
                rtol=rtol,
                atol=atol,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_orthonormal_frame_cuda_heterogeneous_foreach_matches_cpu():
    torch.manual_seed(99)
    specs = [(16, 12, 32), (24, 16, 48), (12, 20, 24)]
    layers_cpu = torch.nn.ModuleList(
        [
            CSTLinear(
                chart_presets.regular_grid(no),
                chart_presets.regular_grid(ni),
                atoms=atoms,
                kernel=kernels.split_fourier(),
                dtype=torch.float32,
            )
            for no, ni, atoms in specs
        ]
    )
    layers_gpu = copy.deepcopy(layers_cpu).cuda()

    opt_cpu = CSTAdamW(
        layers_cpu.parameters(),
        model=layers_cpu,
        lr=0.01,
        betas=(0.9, 0.95),
        eps=1e-6,
        amplitude_weight_decay=0.05,
        orthonormal_frame=True,
    )
    opt_gpu = CSTAdamW(
        layers_gpu.parameters(),
        model=layers_gpu,
        lr=0.01,
        betas=(0.9, 0.95),
        eps=1e-6,
        amplitude_weight_decay=0.05,
        orthonormal_frame=True,
    )

    for _ in range(5):
        opt_cpu.zero_grad()
        opt_gpu.zero_grad()
        for lc, lg in zip(layers_cpu, layers_gpu, strict=True):
            g = torch.randn_like(lc.atoms.p)
            lc.atoms.p.grad = g.clone()
            lg.atoms.p.grad = g.cuda()
        opt_cpu.step()
        opt_gpu.step()
        for lc, lg in zip(layers_cpu, layers_gpu, strict=True):
            torch.testing.assert_close(lg.atoms.p.cpu(), lc.atoms.p, rtol=5e-5, atol=5e-5)
            torch.testing.assert_close(
                opt_gpu.state[lg.atoms.p]["exp_avg"].cpu(),
                opt_cpu.state[lc.atoms.p]["exp_avg"],
                rtol=5e-5,
                atol=5e-5,
            )
            torch.testing.assert_close(
                opt_gpu.state[lg.atoms.p]["exp_avg_sq"].cpu(),
                opt_cpu.state[lc.atoms.p]["exp_avg_sq"],
                rtol=5e-5,
                atol=5e-5,
            )
