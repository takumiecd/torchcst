"""Immutable launch recipes for Split Fourier CUDA Conv2d algorithms."""

from dataclasses import dataclass

from torchcst._builtin_callbacks import seal_functions as _seal_functions

EXACT_MODES: tuple[str, ...] = (
    "auto",
    "spectral_weight",
    "spatial_direct",
    "matrix_free",
)
NUFFT_MODES: tuple[str, ...] = ("nufft",)
VALID_PRECISIONS: tuple[str, ...] = ("fp32_exact", "tf32", "bf16")
MODE_TO_ENUM: dict[str, int] = {
    "auto": 0,
    "spectral_weight": 1,
    "spatial_direct": 2,
}
PRECISION_TO_ENUM: dict[str, int] = {
    "fp32_exact": 0,
    "tf32": 1,
    "bf16": 2,
}


@dataclass(frozen=True)
class SplitFourierConv2dRecipe:
    """Validated launch settings for exact Split Fourier CUDA Conv2d execution."""

    mode: str = "auto"  # "auto", "spectral_weight", "spatial_direct", "matrix_free"
    precision: str = "fp32_exact"  # "fp32_exact", "tf32", "bf16"
    retain_weight: bool = False


@dataclass(frozen=True)
class SplitFourierConv2dNufftRecipe:
    """Validated launch settings for 1x1 NUFFT Split Fourier CUDA Conv2d execution."""

    mode: str = "nufft"
    precision: str = "fp32_exact"  # "fp32_exact", "tf32", "bf16"
    retain_weight: bool = False


_seal_functions(globals())
