"""Shared Split Fourier options for the three model-aware optimizers."""

import math
from dataclasses import asdict, dataclass

from torchcst.kernels import SplitFourierSpec


@dataclass(frozen=True)
class FourierOptions:
    movement_penalty: float
    transport_first: bool
    transport_second: bool
    direction: str = "momentum"

    def __post_init__(self):
        value = self.movement_penalty
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("movement_penalty must be finite and nonnegative")
        if self.direction not in ("momentum", "gradient"):
            raise ValueError("direction must be momentum or gradient")
        if (
            type(self.transport_first) is not bool
            or type(self.transport_second) is not bool
        ):
            raise TypeError("transport_first and transport_second must be bool")

    def bind(self, optimizer):
        optimizer._fourier_options = self
        optimizer._fourier_widths = {
            site: tuple(chart.features for chart in site.cst_charts())
            for site in optimizer._sites
            if type(site.kernel.spec.parameterization) is SplitFourierSpec
        }

    def metadata(self, optimizer):
        return {"split_fourier": asdict(self)} if optimizer._fourier_widths else {}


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
