"""Model-aware Adam and RMSprop with optional Split Fourier history transport."""

import inspect

import torch

from ._fourier_options import FourierOptions
from .optimizer import CSTOptimizer

_RMSPROP_HAS_CAPTURABLE = (
    "capturable" in inspect.signature(torch.optim.RMSprop.__init__).parameters
)


class _MomentOptimizer(CSTOptimizer):
    _is_rmsprop = False

    def _step_impl(self, loss, *, has_closure):
        return self._step_with_prepared_atoms(
            loss,
            has_closure=has_closure,
            allow_fused_fourier=True,
            is_rmsprop=self._is_rmsprop,
        )

    def _manifest(self):
        return {**super()._manifest(), **self._fourier_options.metadata(self)}


class CSTAdam(_MomentOptimizer):
    """Adam with Split Fourier movement penalty or orthonormal tangent-frame updates.

    Set ``orthonormal_frame=True`` for Algorithm 1': Adam in each atom's
    orthonormal tangent frame ``U_r`` with Variable-Projection / Gr(1, N)
    conic retraction, guard-free contractive first-moment transport
    ``U_+^T U_-``, and canonical ``movement_penalty=0.0`` when left unset.
    """

    _is_rmsprop = False

    def __init__(
        self,
        params,
        *,
        model,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        movement_penalty=None,
        transport_first=True,
        transport_second=False,
        orthonormal_frame=False,
        check_finite=False,
        field_lrs=None,
        **adam_options,
    ):
        if type(orthonormal_frame) is not bool:
            raise TypeError("orthonormal_frame must be a bool")
        if movement_penalty is None:
            movement_penalty = 0.0 if orthonormal_frame else 1.0
        options = FourierOptions(
            movement_penalty,
            transport_first,
            transport_second,
            orthonormal_frame=orthonormal_frame,
        )
        base = torch.optim.Adam(params, lr=lr, betas=betas, eps=eps, **adam_options)
        super().__init__(
            base, model=model, check_finite=check_finite, field_lrs=field_lrs
        )
        options.bind(self)


class CSTRMSprop(_MomentOptimizer):
    """Uncentered RMSprop with optional diagonal second-moment transport."""

    _is_rmsprop = True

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
        capturable_fallback = None
        if not _RMSPROP_HAS_CAPTURABLE and "capturable" in rmsprop_options:
            capturable_fallback = bool(rmsprop_options.pop("capturable"))
        base = torch.optim.RMSprop(
            params, lr=lr, alpha=alpha, eps=eps, **rmsprop_options
        )
        if capturable_fallback is not None:
            base.defaults["capturable"] = capturable_fallback
            for group in base.param_groups:
                group.setdefault("capturable", capturable_fallback)
        super().__init__(
            base, model=model, check_finite=check_finite, field_lrs=field_lrs
        )
        options.bind(self)
