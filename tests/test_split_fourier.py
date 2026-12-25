"""Independent cosine-sum and explicit Jacobian oracles for Split Fourier."""

import copy
import math
from dataclasses import replace

import pytest
import torch

from torchcst import (
    CSTAdam,
    CSTAdamW,
    CSTLinear,
    CSTRMSprop,
    SplitFourierAdam,
    chart_presets,
    kernels,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def layer(n=8, m=None, a=7, device="cpu", **kw):
    return CSTLinear(
        chart_presets.regular_grid(n),
        chart_presets.regular_grid(m or n),
        atoms=a,
        kernel=kernels.split_fourier(),
        dtype=torch.double,
        device=device,
        **kw,
    )


def direct(z, n):
    sites = torch.arange(n, device=z.device, dtype=z.dtype)
    omega = (2 * sites[: n // 2] + 1) * (math.pi / n)
    center = z[:, :1] / omega.square().mean().sqrt()
    angle = z[:, 1:]
    band = torch.where(sites[: n // 2] < n // 4, 1.0, -1.0)
    coef = angle.cos() + band * angle.sin()
    phase = (center - sites).unsqueeze(-1) * omega
    return (coef.unsqueeze(1) * phase.cos()).mean(-1)


def atoms(p, n, m):
    return (
        p[:, 0, None, None]
        * direct(p[:, 1:3], n)[:, :, None]
        * direct(p[:, 3:5], m)[:, None, :]
    )


@pytest.mark.parametrize("n,m", [(8, 8), (12, 16), (16, 12), (32, 32)])
@pytest.mark.parametrize("device", DEVICES)
def test_outputs_and_all_gradients(device, n, m):
    op = layer(n, m, device=device)
    p = op.atoms.p
    with torch.no_grad():
        p.copy_(
            torch.linspace(-3, 9, p.numel(), device=device, dtype=p.dtype).view_as(p)
        )
        p[0, 0] = 0
    ref = atoms(p, n, m)
    expected = ref.sum(0)
    torch.testing.assert_close(op.materialized_atoms(), ref)
    torch.testing.assert_close(op.dense_weight(), expected)
    x = torch.randn(2, 3, m, dtype=p.dtype, device=device, requires_grad=True)
    actual = op(x)
    dy = torch.randn_like(actual)
    want = x @ expected.T
    torch.testing.assert_close(actual, want)
    for a, b in zip(
        torch.autograd.grad(actual, (x, p), dy),
        torch.autograd.grad(want, (x, p), dy),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_balanced_cardinality_and_checkpoint():
    for n, m in [(8, 12), (12, 8), (12, 12)]:
        op = layer(n, m, 67)
        p = op.atoms.p
        assert p.shape == (67, 5)
        x = op.materialized_atoms() / p[:, 0, None, None]
        assert ((x > 0.9999999).sum((1, 2)) == 1).all()
        counts = (x > 0.9999999).sum(0)
        assert counts.max() == 1
        for axis in (0, 1):
            sums = counts.sum(axis)
            assert sums.max() - sums.min() <= 1
        torch.testing.assert_close(p[:, 0].square().sum(), p.new_tensor(n / 3))
        new = layer(n, m, 67, atom_init="uniform")
        new.load_state_dict(op.state_dict())
        torch.testing.assert_close(
            new.dense_weight(), op.dense_weight(), atol=0, rtol=0
        )


@pytest.mark.parametrize("n", [4, 6, 9, 10])
def test_grid_contract(n):
    with pytest.raises(ValueError, match="split_fourier"):
        layer(n)


def test_invalid_combinations():
    g = chart_presets.regular_grid(8)
    spec = kernels.split_fourier()
    for bad in (
        chart_presets.regular_grid(8, origin=1),
        chart_presets.regular_grid(8, geometry="flat_torus"),
        chart_presets.regular_grid((4, 4)),
    ):
        with pytest.raises(ValueError, match="split_fourier"):
            CSTLinear(bad, g, atoms=4, kernel=spec)
    with pytest.raises(ValueError, match="float32"):
        CSTLinear(g, g, atoms=4, kernel=spec, dtype=torch.float16)
    with pytest.raises(ValueError, match="at most"):
        layer(a=65)
    for change in (
        {"revision": 1},
        {"parameterization": None},
        {"profiles": spec.profiles[:1]},
    ):
        with pytest.raises(ValueError, match="split_fourier"):
            replace(spec, **change)


def metric(x, n):
    jac = torch.autograd.functional.jacobian(lambda p: atoms(p, n, n).sum(0), x)
    return jac.square().sum((0, 1))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("beta2", [0.98, 1.0 - 1e-9])
def test_power_matches_dense_jacobian_and_adam_state(device, beta2):
    q, k = [layer(a=3, device=device, atom_init="uniform") for _ in range(2)]
    pair = (q.atoms.p, k.atoms.p)
    with torch.no_grad():
        for p in pair:
            p[:, 2::2].copy_(torch.linspace(-1, 2, 6, device=device).view(3, 2))
    opt = SplitFourierAdam([(q, k)], direction="power", lr=0.023, betas=(0.75, beta2))
    ref = [p.detach().clone().requires_grad_() for p in pair]
    adam = torch.optim.Adam(ref, lr=0.023, betas=(0.75, beta2))
    for t in range(1, 5):
        old = torch.stack(ref).detach()
        for i, (p, r) in enumerate(zip(pair, ref, strict=True)):
            p.grad = r.grad = torch.sin(
                1.7 * t
                + i
                + torch.arange(p.numel(), device=device, dtype=p.dtype).view_as(p)
            )
        adam.step()
        opt.step()
        d = torch.stack([metric(x, 8) for x in old])
        proposal = torch.stack(ref).detach() - old
        rms = torch.stack([adam.state[p]["exp_avg_sq"] for p in ref]) / (1 - beta2**t)
        current = -torch.stack([p.grad for p in ref]) / (rms.sqrt() + 1e-8)

        def length(u, d=d):
            return (d.sqrt() * u).norm()

        tau = (old[:, :, 0].square().sum(1) / 8).prod()
        v = proposal / length(proposal) + tau * current / length(current)
        expected = old + v * length(proposal) / length(v)
        for p, r, new in zip(pair, ref, expected, strict=True):
            torch.testing.assert_close(p, new, rtol=1e-9, atol=2e-9)
            for name in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(
                    opt.state[p][name], adam.state[r][name], rtol=0, atol=0
                )
            with torch.no_grad():
                r.copy_(new)


@pytest.mark.parametrize("direction", ["current", "power"])
def test_closure_missing_grad_and_resume(direction):
    q, k = layer(), layer()
    opt = SplitFourierAdam([(q, k)], direction=direction)

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = q(torch.ones(2, 8, dtype=torch.double)).square().sum()
        loss.backward()
        return loss

    assert opt.step(closure).requires_grad
    assert k.atoms.p not in opt.state
    for p in (q.atoms.p, k.atoms.p):
        p.grad = torch.ones_like(p)
    opt.step()
    pairs = layer(), layer()
    resumed = SplitFourierAdam([pairs], direction=direction)
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for a, b in zip((q, k), pairs, strict=True):
        b.load_state_dict(a.state_dict())
        a.atoms.p.grad = b.atoms.p.grad = torch.randn_like(a.atoms.p)
    opt.step()
    resumed.step()
    for a, b in zip((q, k), pairs, strict=True):
        torch.testing.assert_close(a.atoms.p, b.atoms.p, rtol=0, atol=0)


def test_power_contracts():
    q, k = layer(), layer()
    for bad in (q, layer(12), layer(8, 12), layer(a=4)):
        with pytest.raises(ValueError):
            SplitFourierAdam([(q, bad)])
    with pytest.raises(TypeError):
        SplitFourierAdam([(q, torch.nn.Linear(8, 8))])
    with pytest.raises(ValueError):
        SplitFourierAdam([(q, k), (k, layer())])
    opt = SplitFourierAdam([(q, k)])
    with pytest.raises(ValueError, match="width"):
        SplitFourierAdam([(layer(12), layer(12))]).load_state_dict(opt.state_dict())
    with pytest.raises(ValueError, match="construction"):
        opt.add_param_group({"params": [layer().atoms.p]})
    for p in (q.atoms.p, k.atoms.p):
        p.grad = torch.zeros_like(p)
    old = q.atoms.p.clone()
    opt.step()
    torch.testing.assert_close(old, q.atoms.p, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("betas", [(0.75, 0.98), (0.0, 0.0)])
def test_current_joint_metric_and_moments(device, betas):
    # Independent oracle uses the measured Adam displacement and a dense
    # diagonal linear solve on tiny pairs, with different scales on Q and K.
    pairs = [(layer(a=n, device=device), layer(a=n, device=device)) for n in (2, 3)]
    opts = {"lr": 0.07, "betas": betas, "eps": 0.03}
    opt = SplitFourierAdam(pairs, direction="current", **opts)
    params = [x.atoms.p for pair in pairs for x in pair]
    refs = [p.detach().clone().requires_grad_() for p in params]
    adam = torch.optim.Adam(refs, **opts)
    for t in range(1, 6):
        for i, (p, r) in enumerate(zip(params, refs, strict=True)):
            ix = torch.arange(p.numel(), device=device, dtype=p.dtype).view_as(p)
            p.grad = r.grad = (i + 1) ** 2 * (ix + (i + 1) * 0.71 * t).sin()
        before = [p.detach().clone() for p in params]
        adam.step()
        opt.step()
        for i in (0, 2):

            def flat(xs, i=i):
                return torch.cat([v.reshape(-1) for v in xs[i : i + 2]])

            g = flat([p.grad for p in params])
            v = flat([adam.state[r]["exp_avg_sq"] for r in refs]) / (1 - betas[1] ** t)
            M = torch.diag(v.sqrt() + opts["eps"])
            proposal = flat(refs).detach() - flat(before)
            d = flat(params).detach() - flat(before)
            current = torch.linalg.solve(M, -g)

            def length(x, M=M):
                return (x @ M @ x).sqrt()

            torch.testing.assert_close(
                length(d), length(proposal), rtol=1e-10, atol=1e-12
            )
            torch.testing.assert_close(
                d, current * length(proposal) / length(current), rtol=1e-10, atol=1e-12
            )
            assert g @ d <= g @ proposal + 1e-10
        for p, r in zip(params, refs, strict=True):
            assert set(opt.state[p]) == {"exp_avg", "exp_avg_sq", "step"}
            for key, val in opt.state[p].items():
                torch.testing.assert_close(val, adam.state[r][key], atol=0, rtol=0)
            with torch.no_grad():
                r.copy_(p)


@pytest.mark.parametrize("device", DEVICES)
def test_current_alignment_reversal_and_zero(device):
    q, k = layer(device=device), layer(device=device)
    opt = SplitFourierAdam([(q, k)], direction="current", betas=(0.5, 0.75))
    params = [q.atoms.p, k.atoms.p]
    for g in (2.0, 2.0, -1.5, 1.0, -0.1, 0.0):
        old = torch.stack(params).detach()
        for p in params:
            p.grad = torch.full_like(p, g)
        opt.step()
        d = torch.stack(params).detach() - old
        if g == 2.0:
            # Constant gradients imply exact collinearity with Adam.
            torch.testing.assert_close(
                d, torch.full_like(d, -0.01 * g / (abs(g) + 1e-8))
            )
        elif g == -1.5:
            # m reaches zero exactly.
            assert d.count_nonzero() == 0
        elif g == -0.1:
            assert (opt.state[params[0]]["exp_avg"] > 0).all()
            assert (d > 0).all()
        elif g == 0.0:
            assert d.count_nonzero() == 0
            assert int(opt.state[params[0]]["step"]) == 6


def test_direction_checkpoint_guard():
    pair = layer(), layer()
    with pytest.raises(ValueError, match="direction"):
        SplitFourierAdam([pair], direction="invalid")
    current = SplitFourierAdam([pair], direction="current")
    power = SplitFourierAdam([pair], direction="power")
    legacy = copy.deepcopy(power.state_dict())
    del legacy["param_groups"][0]["direction"]
    with pytest.raises(ValueError, match="direction"):
        current.load_state_dict(legacy)
    with pytest.raises(ValueError, match="direction"):
        power.load_state_dict(current.state_dict())
    power.load_state_dict(legacy)
    for x in pair:
        x.atoms.p.grad = torch.ones_like(x.atoms.p)
    power.step()


@pytest.mark.parametrize("device", DEVICES)
def test_power_reads_history_without_rewriting_it(device):
    """Recover the mixed update from the previous EMA and the new gradient."""
    torch.manual_seed(1223)
    q, k = [layer(a=4, device=device) for _ in range(2)]
    params = [q.atoms.p, k.atoms.p]
    beta1, beta2 = 0.9, 0.999
    opt = SplitFourierAdam([(q, k)], lr=0.01, betas=(beta1, beta2))
    x = torch.randn(3, 4, 8, dtype=torch.double, device=device)
    for t in range(1, 5):
        opt.zero_grad(set_to_none=True)
        batch = x.roll(t, dims=-1)
        scores = q(batch) @ k(batch).mT / math.sqrt(8)
        scores.square().mean().backward()
        old = torch.stack(params).detach()
        tau = (old[:, :, 0].square().sum(1) / 8).prod()
        if t == 1:
            torch.testing.assert_close(tau, old.new_tensor(1 / 9))
            previous = torch.zeros_like(old)
        else:
            previous = torch.stack([opt.state[p]["exp_avg"] for p in params])
        g = torch.stack([p.grad for p in params])
        opt.step()
        m = torch.stack([opt.state[p]["exp_avg"] for p in params])
        torch.testing.assert_close(m, beta1 * previous + (1 - beta1) * g)
        v = torch.stack([opt.state[p]["exp_avg_sq"] for p in params])
        scale = -0.01 / ((v / (1 - beta2**t)).sqrt() + 1e-8)
        adam = scale * m / (1 - beta1**t)
        current = scale * g
        d = torch.stack([metric(row, 8) for row in old])

        def norm(z, weight=d):
            return (weight * z.square()).sum().sqrt()

        radius = norm(adam)
        if t == 1:
            expected = adam
        else:
            past = scale * previous / (1 - beta1 ** (t - 1))
            b = beta1 * (1 - beta1 ** (t - 1)) / (1 - beta1**t)
            retained = b / (1 + tau * radius / norm(current))
            assert 0 < retained < b
            direction = retained * past + (1 - retained) * current
            expected = radius * direction / norm(direction)
        torch.testing.assert_close(
            torch.stack(params).detach() - old, expected, rtol=1e-9, atol=1e-12
        )


def _atom_jacobians(point):
    # Materialize all columns independently of the spectral optimizer code.
    def weight(row):
        return atoms(row[None], 8, 12).flatten()

    return torch.vmap(torch.func.jacfwd(weight))(point)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "cls,direction,first,second",
    [
        (CSTAdam, "momentum", True, False),
        (CSTAdam, "gradient", False, True),
        (CSTAdamW, "gradient", True, True),
        (CSTAdamW, "momentum", False, False),
        (CSTRMSprop, None, False, True),
        (CSTRMSprop, None, False, False),
    ],
)
def test_moment_steps_match_explicit_jacobians(device, cls, direction, first, second):
    op = layer(8, 12, a=3, device=device)
    p = op.atoms.p
    lr, penalty, eps = 0.003, 2.5, 1e-5
    decay = 0.2 if cls is CSTAdamW else 0.0
    kwargs = {
        "transport_second": second,
        "movement_penalty": penalty,
        "check_finite": True,
    }
    if direction:
        kwargs.update(betas=(0.7, 0.9), direction=direction, transport_first=first)
    else:
        kwargs.update(alpha=0.9)
    if decay:
        kwargs.update(amplitude_weight_decay=decay)
    opt = cls(op.parameters(), model=op, lr=lr, eps=eps, **kwargs)
    old = p.detach().clone()
    m = torch.zeros_like(old)
    v = torch.zeros_like(old)
    jac = _atom_jacobians(old)
    for t in range(1, 5):
        g = torch.arange(1, 16, dtype=p.dtype, device=device).reshape_as(p).mul(t).cos()
        if t == 4:
            g.zero_()
        p.grad = g.clone()
        d = jac.square().sum(1)
        previous = v
        v = 0.9 * v + 0.1 * g.square()
        if direction:
            m = 0.7 * m + 0.3 * g
            numerator = m / (1 - 0.7**t)
            rms = ((previous if t > 1 else v) / (1 - 0.9 ** max(t - 1, 1))).sqrt()
        else:
            numerator = g
            rms = v.sqrt()
        h = rms + eps + lr * penalty * d
        delta = -lr * numerator / h
        if direction == "gradient":
            current = -lr * g / h
            energy = (d * current.square()).sum()
            delta = (
                current * ((d * delta.square()).sum() / energy).sqrt()
                if energy
                else current
            )
        expected = old + delta
        expected[:, 0] -= lr * decay * old[:, 0]
        new_jac = _atom_jacobians(expected)
        transfer = new_jac.mT @ torch.linalg.pinv(jac).mT
        if first:
            m = (transfer @ m.unsqueeze(-1)).squeeze(-1)
        if second:
            v = (transfer @ torch.diag_embed(v) @ transfer.mT).diagonal(dim1=1, dim2=2)
        opt.step()
        torch.testing.assert_close(p, expected, atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(p.grad, g)
        state = opt.state[p]
        assert state["step"] == t
        if direction:
            torch.testing.assert_close(state["exp_avg"], m, atol=1e-11, rtol=1e-10)
        torch.testing.assert_close(
            state["exp_avg_sq" if direction else "square_avg"],
            v,
            atol=1e-11,
            rtol=1e-10,
        )
        old, jac = expected, new_jac


@pytest.mark.parametrize(
    "cls,plain",
    [
        (CSTAdam, torch.optim.Adam),
        (CSTAdamW, torch.optim.AdamW),
        (CSTRMSprop, torch.optim.RMSprop),
    ],
)
def test_disable_correction_and_resume(cls, plain):
    op = layer()
    model = torch.nn.ModuleList([op, torch.nn.Linear(8, 8).double()])
    p, dense = op.atoms.p, model[1].weight
    ref = [x.detach().clone() for x in (p, dense)]
    kwargs = {"movement_penalty": 0.0, "lr": 0.02}
    if cls is not CSTRMSprop:
        kwargs["transport_first"] = False
    opt = cls([{"params": [p]}, {"params": [dense]}], model=model, **kwargs)
    native = plain(
        [{"params": [ref[0]], "weight_decay": 0.0}, {"params": [ref[1]]}], lr=0.02
    )
    for _ in range(3):
        for x, y in zip((p, dense), ref, strict=True):
            x.grad = torch.randn_like(x)
            y.grad = x.grad.clone()
        opt.step()
        native.step()
        for x, y in zip((p, dense), ref, strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
            torch.testing.assert_close(opt.state[x], native.state[y])
        opt.load_state_dict(copy.deepcopy(opt.state_dict()))


@pytest.mark.parametrize("cls", [CSTAdam, CSTAdamW, CSTRMSprop])
def test_resume_transport_and_zero_amplitude(cls):
    op = layer(a=131, n=512)
    p = op.atoms.p
    with torch.no_grad():
        p[[0, 129], 0] = 0
    kwargs = {"transport_second": True}
    opt = cls(op.parameters(), model=op, **kwargs)
    p.grad = torch.ones_like(p)
    opt.step()
    assert all(torch.isfinite(v).all() for v in opt.state[p].values())
    assert set(opt.state[p]) == (
        {"step", "square_avg"}
        if cls is CSTRMSprop
        else {"step", "exp_avg", "exp_avg_sq"}
    )
    other = layer(a=131, n=512)
    other.load_state_dict(op.state_dict())
    restored = cls(other.parameters(), model=other, **kwargs)
    saved = copy.deepcopy(opt.state_dict())
    restored.load_state_dict(saved)
    other.atoms.p.grad = p.grad.clone()
    restored.step()
    opt.step()
    torch.testing.assert_close(p, other.atoms.p)
    torch.testing.assert_close(opt.state[p], restored.state[other.atoms.p])
    saved["cst"]["split_fourier"]["transport_second"] = False
    with pytest.raises(ValueError, match="contract"):
        restored.load_state_dict(saved)


@pytest.mark.parametrize(
    "options",
    [
        {"movement_penalty": -1},
        {"movement_penalty": float("nan")},
        {"direction": "power"},
        {"transport_first": 1},
        {"transport_second": None},
    ],
)
def test_invalid_moment_options(options):
    op = layer()
    with pytest.raises((TypeError, ValueError)):
        CSTAdam(op.parameters(), model=op, **options)


def test_invalid_group_precedes_dense_updates():
    op = layer()
    model = torch.nn.ModuleList([torch.nn.Linear(8, 8), op])
    opt = CSTAdam(model.parameters(), model=model)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.param_groups[0]["maximize"] = True
    with pytest.raises(ValueError, match="maximize"):
        opt.step()
    assert not opt.state.get(model[0].weight)
