"""Shared Split Fourier options for the three model-aware optimizers."""

import math
from dataclasses import dataclass

from torchcst.kernels import SplitFourierSpec


@dataclass(frozen=True)
class FourierOptions:
    movement_penalty: float
    transport_first: bool
    transport_second: bool
    orthonormal_frame: bool = False

    def __post_init__(self):
        value = self.movement_penalty
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("movement_penalty must be finite and nonnegative")
        if (
            type(self.transport_first) is not bool
            or type(self.transport_second) is not bool
            or type(self.orthonormal_frame) is not bool
        ):
            raise TypeError(
                "transport_first, transport_second and orthonormal_frame must be bool"
            )
        if self.orthonormal_frame and self.transport_second:
            raise ValueError(
                "orthonormal_frame preserves isotropic second moments and requires transport_second=False"
            )

    def bind(self, optimizer):
        optimizer._fourier_options = self
        optimizer._fourier_widths = {
            site: tuple(chart.features for chart in site.cst_charts())
            for site in optimizer._sites
            if type(site.kernel.spec.parameterization) is SplitFourierSpec
        }

    def metadata(self, optimizer):
        if not optimizer._fourier_widths:
            return {}
        data = {
            "movement_penalty": self.movement_penalty,
            "transport_first": self.transport_first,
            "transport_second": self.transport_second,
        }
        if self.orthonormal_frame:
            data["orthonormal_frame"] = True
        return {"split_fourier": data}


def validate_group(group):
    if group.get("weight_decay", 0) or group.get("amsgrad") or group.get("maximize"):
        raise ValueError(
            "Split Fourier requires weight_decay=0, amsgrad=False and maximize=False"
        )
    if group.get("centered") or group.get("momentum"):
        raise ValueError(
            "CSTRMSprop requires centered=False and momentum=0 on Split Fourier"
        )
    if not math.isfinite(group["eps"]) or group["eps"] <= 0:
        raise ValueError("Split Fourier requires finite positive eps")
