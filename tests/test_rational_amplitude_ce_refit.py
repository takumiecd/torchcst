import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.training.rational_amplitude_ce_refit import (
    MarginMajorizer,
    refit_amplitudes,
)
from torchcst import CSTLinear, chart_presets, kernels
from torchcst._backends.torch.parameterizations.rational_radius import from_state


def test_margin_majorizer_is_convex_tight_at_anchor_and_upper_bounds_ce():
    z0 = torch.tensor([[1.0, -1.0], [-1.0, 2.0]], dtype=torch.float64)
    labels = torch.tensor([0, 2])
    weight = torch.tensor([[0.2, 3.0], [2.0, -1.0], [-1.0, 1.0]], dtype=z0.dtype)
    bias = torch.tensor([0.5, -0.5, 0.25], dtype=z0.dtype)
    upper = MarginMajorizer(z0, labels, weight, bias)

    def ce(z):
        return F.cross_entropy(F.linear(z.relu(), weight, bias), labels)

    for z in (z0, 2 * z0):
        torch.testing.assert_close(upper(z), ce(z), rtol=0.0, atol=1e-14)
    assert upper(-z0) > ce(-z0)
    assert upper(0.25 * z0) <= 0.625 * upper(z0) + 0.375 * upper(-z0)


def test_native_refit_improves_fit_ce_with_exact_radius_and_motion_cap():
    chart = chart_presets.regular_grid(128, geometry="flat_torus")
    layer = CSTLinear(
        charts=(chart, chart),
        atoms=2,
        dtype=torch.float32,
        kernel=kernels.product(
            kernels.cell_mass(), coordinates=kernels.rational_radius()
        ),
    )
    head = nn.Linear(128, 2, bias=False)
    with torch.no_grad():
        layer.atoms.p.copy_(
            torch.tensor([[0.25, 0.5, 11.0, 17.0], [0.5, 0.75, 83.0, 45.0]])
        )
        head.weight[0].fill_(1.0)
        head.weight[1].fill_(-1.0)
    features = torch.stack((torch.ones(128), torch.linspace(0.1, 2.0, 128)))
    labels = torch.zeros(2, dtype=torch.long)
    original = layer.atoms.p.detach().clone()
    radius = from_state(layer.kernel, original)[:, 1]
    initial_weight = layer.dense_weight().detach()
    result = refit_amplitudes(
        layer, head, features, labels, motion_cap=0.1, iterations=4
    )
    assert torch.equal(layer.atoms.p, original)
    assert torch.equal(result.rows[:, 2:], original[:, 2:])
    assert torch.equal(from_state(layer.kernel, result.rows)[:, 1], radius)
    assert result.changed_amplitudes > 0
    assert result.frobenius_motion <= 0.1
    assert result.fit_ce_after < result.fit_ce_before
    with torch.no_grad():
        layer.atoms.p.copy_(result.rows)
        ce = F.cross_entropy(head(layer(features).relu()), labels)
    torch.testing.assert_close(ce, ce.new_tensor(result.fit_ce_after))
    assert float((layer.dense_weight().detach() - initial_weight).norm()) <= 0.100001
