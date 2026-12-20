"""Independent spatial and transport checks for the signed arc contract."""

import copy
import math
from dataclasses import replace

import pytest
import torch

from torchcst import BalancedArcAdam, CSTLinear, chart_presets, kernels
from torchcst._backends.torch.kernels import balanced_arc as arc
from torchcst._backends.torch.updates import arc_adam


def layer(out=32, inp=48, *, atoms=5, dtype=torch.float64, device="cpu"):
    return CSTLinear(
        chart_presets.regular_grid(out),
        chart_presets.regular_grid(inp),
        kernel=kernels.balanced_arc(),
        atoms=atoms,
        dtype=dtype,
        device=device,
    )


def direct(p, sizes):
    """Independent cosine synthesis, without FFT or analytic derivatives."""
    terms = []
    a = p[:, 0]
    for i, n in enumerate(sizes):
        frame = arc.axis(n, p.device, p.dtype)
        x, u = p[:, 1 + 2 * i], p[:, 2 + 2 * i]
        s = u * arc.SLOPE
        taper = (1 - (s / arc.SPAN) ** 4).clamp_min(0)
        h = arc.RADIUS * taper**3
        hp = -12 * arc.RADIUS * taper**2 * s**3 / arc.SPAN**4
        d = torch.hypot(s, s.new_tensor(arc.WIDTH))
        f = (arc.TOP - d) * taper**3 / 2
        fp = (arc.TOP - d) * hp / (2 * arc.RADIUS) - s * taper**3 / (2 * d)
        angle = torch.atan(fp) + torch.acos(-hp / torch.hypot(fp, torch.ones_like(fp)))
        t = torch.hypot(a, a.new_tensor(arc.EPS))
        b = (arc.EPS * (t + arc.EPS) * (1 - t / arc.REFERENCE).clamp_min(1e-8)).sqrt()
        b = b * (1 - (a / arc.CUTOFF) ** 4).clamp_min(0) ** 3
        turn = 2 * torch.atan2(a, b)
        w = h * (1 + turn.cos())
        correction = (
            arc.COEFF
            * torch.sin(x * frame.frequency)
            * (1 - torch.sin(x * frame.frequency / 2) ** 2 / frame.limit).clamp_min(0)
            ** 3
        )
        coords = torch.stack(
            (
                x + arc.SHIFT,
                s + arc.OFFSET + w * angle.cos(),
                correction,
                f + w * angle.sin(),
                h * turn.sin(),
            ),
            1,
        )
        phi = coords @ frame.rows
        j = torch.arange(n, dtype=p.dtype, device=p.device)
        omega = (2 * j[: n // 2] + 1) * (math.pi / n)
        terms.append((phi[:, None, :] - j[:, None] * omega).cos().mean(2))
    return (terms[0].T * a) @ terms[1]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_full_forward_and_backward(device):
    m = layer(device=device)
    assert m.atom_parameter_dof == 5
    assert m.declaration().kernel == kernels.balanced_arc()
    p = m.atoms.p
    with torch.no_grad():
        p.copy_(
            p.new_tensor(
                [
                    [0, 0.01, 0.1, 0.005, -0.4],
                    [0.007, 0.002, -0.09, 4, 0.5],
                    [-0.06, 7, 0.05, 8, 0.02],
                    [0.1, -0.01, 1.4, 1, 0.08],
                    [0.4, 2, 2, 4, -1.9],
                ]
            )
        )
    x = torch.randn(2, 3, 48, device=device, dtype=p.dtype, requires_grad=True)
    y = m(x)
    w = direct(p, (32, 48))
    ref = x @ w.T
    for actual, expected in [
        (y, ref),
        (m.dense_weight(), w),
        (m.materialized_atoms().sum(0), w),
    ]:
        torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
    cotangent = torch.randn_like(ref)
    for actual, expected in zip(
        torch.autograd.grad(y, (x, p), cotangent),
        torch.autograd.grad(ref, (x, p), cotangent),
    ):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("n", [32, 50, 64, 128, 256, 384, 512])
def test_basis_and_signed_single_site(n):
    m = layer(n, n, atoms=2)
    p = m.atoms.p
    frame = arc.axis(n, p.device, p.dtype)
    torch.testing.assert_close(
        frame.rows @ frame.rows.T / (n / 2),
        torch.eye(5, dtype=p.dtype),
        atol=1e-12,
        rtol=0,
    )
    with torch.no_grad():
        p[:, 0] = p.new_tensor([0.5, -0.8])
        p[:, 1::2] = p.new_tensor([[0, n - 1], [n - 2, 2]]) * frame.speed - arc.SHIFT
        p[:, 2::2] = -arc.OFFSET / arc.SLOPE
    target = p.new_zeros((n, n))
    target[0, -1], target[-2, 2] = 0.5, -0.8
    torch.testing.assert_close(m.dense_weight(), target, atol=1e-12, rtol=0)


def test_default_path_stays_factored(monkeypatch):
    from torchcst._backends.torch.operators import linear

    def forbidden(*args, **kwargs):
        raise AssertionError("dense materialization")

    monkeypatch.setattr(linear, "weight", forbidden)
    torch.manual_seed(9003)
    m = layer(128, 128, atoms=896, dtype=torch.float32)
    x = torch.randn(2, 128, requires_grad=True)
    m(x).sum().backward()
    assert torch.isfinite(m.atoms.p.grad).all()
    assert x.grad is not None


def _dense_jacobian(p):
    # Differentiate the explicit small operator along the five basis vectors.
    return torch.stack(
        [
            torch.autograd.functional.jvp(
                lambda point: direct(point, (32, 48)).flatten(), p, direction[None]
            )[1]
            for direction in torch.eye(5, dtype=p.dtype)
        ],
        1,
    )


def test_transport_matches_dense_jacobian():
    eye = torch.eye(4, dtype=torch.double)

    def block(values):
        p = torch.tensor([values], dtype=torch.double)
        jets = [
            arc_adam._jet(
                p, i, arc.axis(n, p.device, p.dtype), arc.section(p, derivatives=True)
            )
            for i, n in enumerate((32, 48))
        ]
        return jets, _dense_jacobian(p)

    new, j = block([-0.023, 0.01, -0.08, 1.5, 0.12])
    old, k = block([0.051, -0.012, 0.22, 1.3, -0.2])
    gram = j.T @ j
    torch.testing.assert_close(gram, gram.diag().diag(), atol=1e-11, rtol=0)
    aa, zz = arc_adam._cross(new, old, eye)
    dense = j.T @ k
    torch.testing.assert_close(aa[0], dense[:1, :1], atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(zz[0], dense[1:, 1:] + eye / 7, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("mode", ["none", "smooth", "pair"])
def test_checkpoint_relayout_and_zero_amplitude(mode):
    torch.manual_seed(102)
    m = layer()
    p = m.atoms.p
    with torch.no_grad():
        p[0, 0] = 0
        p[1, 0] = 0.03
        p[1, 2::2] = 0.12
    opt = BalancedArcAdam(m, lr=0.01, cooperation=mode)
    opt.step()
    assert not opt.state
    for _ in range(3):
        opt.zero_grad()
        m(torch.randn(2, 48, dtype=p.dtype)).sum().backward()
        opt.step()
    assert p[0, 0] != 0
    assert opt.state[p] is m.atom_state.optimizer_state.fields
    cp = copy.deepcopy((m.state_dict(), opt.state_dict()))
    restored = layer()
    restored.load_state_dict(cp[0])
    other = BalancedArcAdam(restored)
    other.load_state_dict(cp[1])
    assert other.param_groups[0]["cooperation"] == mode
    q = restored.atoms.p
    assert other.state[q] is restored.atom_state.optimizer_state.fields
    order = torch.tensor([3, 0, 1, 4, 2])
    other.zero_grad()
    restored.atom_state.relayout(order)
    p.grad = torch.randn_like(p)
    q.grad = p.grad[order]
    opt.step()
    other.step()
    assert opt.state[p]["step"] == other.state[q]["step"] == 4
    torch.testing.assert_close(q, p[order], atol=1e-11, rtol=1e-11)
    for key in ("ma", "mz", "va", "vz", "previous"):
        torch.testing.assert_close(other.state[q][key], opt.state[p][key][order])


@pytest.mark.parametrize("mode", ["smooth", "pair"])
def test_cooperation_only_changes_the_step(mode):
    torch.manual_seed(102)
    m = layer(atoms=16)
    with torch.no_grad():
        m.atoms.p[:, 0].uniform_(-0.08, 0.08)
        m.atoms.p[:, 2::2].uniform_(-0.3, 0.3)
    p = m.atoms.p
    before = p.detach().clone()
    plain = layer(atoms=before.clone())
    q = plain.atoms.p
    opt = BalancedArcAdam(m, lr=0.01, cooperation=mode)
    base = BalancedArcAdam(plain, lr=0.01)
    p.grad = q.grad = torch.randn_like(p)
    opt.step()
    base.step()
    torch.testing.assert_close(p[:, 1::2], q[:, 1::2], atol=0, rtol=0)
    assert (p - q).abs().max() > 1e-7
    assert ((q - p) * p.grad).sum(1).min() >= -1e-13
    for name in base.state[q]:
        torch.testing.assert_close(opt.state[p][name], base.state[q][name])


def test_layout_and_history_guards():
    for n in (16, 33):
        with pytest.raises(ValueError, match="even lengths"):
            layer(inp=n)
    with pytest.raises(ValueError, match="float32"):
        layer(dtype=torch.float16)
    with pytest.raises(ValueError, match="balanced_arc"):
        replace(kernels.balanced_arc(), revision=1)
    m = layer()
    with pytest.raises(ValueError, match="cooperation"):
        BalancedArcAdam(m, cooperation="wrong")
    with pytest.raises(ValueError, match="betas"):
        BalancedArcAdam(m, betas=(0.8, 1.0))
    opt = BalancedArcAdam(m, lr=0.0)
    p = m.atoms.p
    before = p.detach().clone()
    p.grad = torch.randn_like(p)
    opt.step()
    torch.testing.assert_close(p, before, atol=0, rtol=0)
    assert opt.state[p]["step"] == 1
    cp = copy.deepcopy(opt.state_dict())
    with pytest.raises(ValueError, match="checkpoint"):
        BalancedArcAdam(layer(inp=64)).load_state_dict(cp)
    cp["state"][0]["vz"] = torch.zeros(5, 3, 3)
    with pytest.raises(ValueError, match="vz"):
        opt.load_state_dict(cp)


def test_three_updates_against_dense_jacobians_and_eigendecomposition():
    # Tiny independent oracle for the complete proposal, including both moments.
    def root(matrix):
        values, vectors = torch.linalg.eigh(matrix)
        return (vectors * values.rsqrt()) @ vectors.T

    p = torch.tensor([[0.04, 0.009, 0.1, 1.2, -0.25]], dtype=torch.double)
    model = layer(atoms=p.clone())
    opt = BalancedArcAdam(model, lr=0.007, betas=(0.8, 0.99))
    prev = None
    gradients = [[1, 3, 2, -1, 4], [-1, -3, 1, 4, 2], [2, 3, -1, 0, -4]]
    for step, grad in enumerate(gradients, 1):
        g = p.new_tensor(grad)
        j = _dense_jacobian(p)
        reg = torch.diag(p.new_tensor([0, 1, 1, 1, 1])) / 7
        metric = j.T @ j + reg
        scale = torch.block_diag(root(metric[:1, :1]), root(metric[1:, 1:]))
        white = scale @ g
        if prev is None:
            mean = torch.zeros_like(g)
            second = torch.zeros_like(metric)
        else:
            old, prior = prev
            change = scale @ (j.T @ old + reg) @ prior
            change = torch.block_diag(change[:1, :1], change[1:, 1:])
            mean = change @ mean
            second = change @ second @ change.T
        mean = 0.8 * mean + 0.2 * white
        second = 0.99 * second + 0.01 * torch.outer(white, white)
        v = second / (1 - 0.99**step)
        blocks = []
        for mat in (v[:1, :1], v[1:, 1:]):
            eye = torch.eye(len(mat), dtype=p.dtype)
            blocks.append(root(mat + (0.05 * mat.trace() / len(mat) + 1e-16) * eye))
        p = p - 0.007 * (scale @ torch.block_diag(*blocks) @ mean) / (1 - 0.8**step)
        prev = j, scale
        model.atoms.p.grad = g[None]
        opt.step()
        torch.testing.assert_close(model.atoms.p, p, atol=1e-10, rtol=1e-10)


def test_multiple_tables_and_ordinary_head_have_separate_owners():
    first, second = layer(), layer(48, 32)
    head = torch.nn.Linear(48, 3, dtype=torch.double)
    model = torch.nn.Sequential(first, second, head)
    opt = BalancedArcAdam(model)
    old = [t.detach().clone() for t in model.parameters()]

    def closure():
        opt.zero_grad()
        loss = model(torch.randn(2, 48, dtype=torch.double)).square().sum()
        loss.backward()
        return loss

    assert opt.step(closure).isfinite()
    assert set(opt.state) == {first.atoms.p, second.atoms.p}
    assert all(not torch.equal(t, u) for t, u in zip(old[:2], model.parameters()))
    torch.testing.assert_close(head.weight, old[2])
    torch.testing.assert_close(head.bias, old[3])
    assert head.weight.grad is not None
