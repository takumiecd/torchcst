"""Immutable launch recipes for Split Fourier CUDA Linear algorithms."""

from dataclasses import dataclass

from torchcst._builtin_callbacks import seal_functions as _seal_functions

EXACT_MODES: tuple[str, ...] = (
    "auto",
    "spectral_weight",
    "spatial_direct",
    "matrix_free",
)
NUFFT_MODES: tuple[str, ...] = ("nufft", "nufft_weight")
VALID_PRECISIONS: tuple[str, ...] = ("fp32_exact", "tf32", "bf16")
PRECISION_TO_ENUM: dict[str, int] = {
    "fp32_exact": 0,
    "tf32": 1,
    "bf16": 2,
}


@dataclass(frozen=True)
class SplitFourierCudaRecipe:
    """Validated launch settings for exact Split Fourier CUDA execution."""

    mode: str = "auto"  # "auto", "spectral_weight", "spatial_direct", "matrix_free"
    precision: str = "fp32_exact"  # "fp32_exact", "tf32", "bf16"
    retain_weight: bool = False


@dataclass(frozen=True)
class SplitFourierNufftRecipe:
    """Validated launch settings for approximate NUFFT Split Fourier CUDA execution.

    For nufft_weight, precision selects the GEMMs. Inputs, outputs, parameter
    gradients and grid transforms remain FP32. BF16 also rounds the spatial
    weight on its final write and retains that same tensor when requested.
    """

    mode: str = "nufft"  # "nufft" (per input row) or "nufft_weight" (2-D synthesis)
    precision: str = "fp32_exact"  # "fp32_exact", "tf32", "bf16"
    retain_weight: bool = False


_seal_functions(globals())
