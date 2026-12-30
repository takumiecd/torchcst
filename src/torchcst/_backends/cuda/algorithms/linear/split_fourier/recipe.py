"""Immutable launch recipes for Split Fourier CUDA Linear algorithms."""

from dataclasses import dataclass

from torchcst._builtin_callbacks import seal_functions as _seal_functions

EXACT_MODES: tuple[str, ...] = (
    "auto",
    "spectral_weight",
    "spatial_direct",
    "matrix_free",
)
REDUCED_GRID_MODES: tuple[str, ...] = ("nufft_weight_compact", "nufft_weight_packed")
NUFFT_MODES: tuple[str, ...] = ("nufft", "nufft_weight", *REDUCED_GRID_MODES)
EXACT_PRECISIONS: tuple[str, ...] = ("fp32_exact", "tf32", "bf16")
PACKED_PRECISIONS: tuple[str, ...] = ("fp32_exact", "tf32", "bf16", "fp8")
VALID_PRECISIONS: tuple[str, ...] = PACKED_PRECISIONS
PRECISION_TO_ENUM: dict[str, int] = {
    "fp32_exact": 0,
    "tf32": 1,
    "bf16": 2,
    "fp8": 3,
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

    For 2-D weight synthesis, precision selects the GEMMs. Atom parameters,
    parameter gradients, and grid transforms remain FP32; precision='bf16' and
    precision='fp8' accept both FP32 and native BF16 activations (returning Y
    and dX in the input activation dtype). The reduced-grid modes multiply in
    the spatial (nufft_weight_compact) or spectral (nufft_weight_packed) basis
    and support both retained weights (retain_weight=True) and zero-retained-
    weight recomputation (retain_weight=False). In nufft_weight_packed,
    precision='fp8' uses CUDA-Graph-safe dynamic per-tensor FP8 (E4M3) scaling
    in the orthonormal half-bin spectral basis on Ada/Hopper/Blackwell GPUs
    (SM >= 8.9) while keeping Atom parameters, dP, and NUFFT grids in FP32.
    """

    mode: str = "nufft"  # Per input row by default. Weight synthesis is opt-in.
    precision: str = "fp32_exact"  # "fp32_exact", "tf32", "bf16", "fp8" (packed only)
    retain_weight: bool = False


_seal_functions(globals())
