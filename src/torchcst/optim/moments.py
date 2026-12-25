"""Model-aware Adam and RMSprop with optional Split Fourier history transport."""

import torch

from ._fourier_options import FourierOptions
from .optimizer import CSTOptimizer


class _MomentOptimizer(CSTOptimizer):
    def _step_impl(self, loss, *, has_closure):
        return self._step_with_prepared_atoms(loss, has_closure=has_closure)

    def _manifest(self):
        return {**super()._manifest(), **self._fourier_options.metadata(self)}


class CSTAdam(_MomentOptimizer):
    """Adam with a per-table movement penalty on Split Fourier atoms."""

    def __init__(
        self,
        params,
        *,
        model,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        movement_penalty=1.0,
        transport_first=True,
        transport_second=False,
        direction="momentum",
        check_finite=False,
        field_lrs=None,
        **adam_options,
    ):
        options = FourierOptions(
            movement_penalty, transport_first, transport_second, direction
        )
        base = torch.optim.Adam(params, lr=lr, betas=betas, eps=eps, **adam_options)
        super().__init__(
            base, model=model, check_finite=check_finite, field_lrs=field_lrs
        )
        options.bind(self)


class CSTRMSprop(_MomentOptimizer):
    """Uncentered RMSprop with optional diagonal second-moment transport."""

    def __init__(
        self,
        params,
        *,
        model,
        lr=1e-3,
        alpha=0.99,
        eps=1e-8,
        movement_penalty=1.0,
        transport_second=False,
        check_finite=False,
        field_lrs=None,
        **rmsprop_options,
    ):
        options = FourierOptions(movement_penalty, False, transport_second)
        base = torch.optim.RMSprop(
            params, lr=lr, alpha=alpha, eps=eps, **rmsprop_options
        )
        super().__init__(
            base, model=model, check_finite=check_finite, field_lrs=field_lrs
        )
        options.bind(self)
