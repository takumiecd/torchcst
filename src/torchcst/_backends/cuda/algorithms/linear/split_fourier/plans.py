"""Validated ExecutionPlans and OrderedSelector builder for Split Fourier CUDA."""

from torchcst._backends.schema import ExecutionPlan
from torchcst._builtin_callbacks import seal_functions as _seal_functions

from .recipe import (
    EXACT_MODES,
    EXACT_PRECISIONS,
    NUFFT_MODES,
    PACKED_PRECISIONS,
    VALID_PRECISIONS,
    SplitFourierCudaRecipe,
    SplitFourierNufftRecipe,
)

SPLIT_FOURIER_CUDA_AUTO_FP32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="auto", precision="fp32_exact"),
)
SPLIT_FOURIER_CUDA_AUTO_TF32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="auto", precision="tf32"),
)
SPLIT_FOURIER_CUDA_AUTO_BF16 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="auto", precision="bf16"),
)

SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_FP32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="spectral_weight", precision="fp32_exact"),
)
SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_TF32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="spectral_weight", precision="tf32"),
)
SPLIT_FOURIER_CUDA_SPECTRAL_WEIGHT_BF16 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="spectral_weight", precision="bf16"),
)

SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_FP32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="spatial_direct", precision="fp32_exact"),
)
SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_TF32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="spatial_direct", precision="tf32"),
)
SPLIT_FOURIER_CUDA_SPATIAL_DIRECT_BF16 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="spatial_direct", precision="bf16"),
)

SPLIT_FOURIER_CUDA_MATRIX_FREE_FP32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="matrix_free", precision="fp32_exact"),
)
SPLIT_FOURIER_CUDA_MATRIX_FREE_TF32 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="matrix_free", precision="tf32"),
)
SPLIT_FOURIER_CUDA_MATRIX_FREE_BF16 = ExecutionPlan(
    "cuda_split_fourier",
    "v1",
    SplitFourierCudaRecipe(mode="matrix_free", precision="bf16"),
)

SPLIT_FOURIER_CUDA_NUFFT_FP32 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft", precision="fp32_exact"),
)
SPLIT_FOURIER_CUDA_NUFFT_TF32 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft", precision="tf32"),
)
SPLIT_FOURIER_CUDA_NUFFT_BF16 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft", precision="bf16"),
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_FP32 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft_weight", precision="fp32_exact"),
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_TF32 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft_weight", precision="tf32"),
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_BF16 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft_weight", precision="bf16"),
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_FP32 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(
        mode="nufft_weight", precision="fp32_exact", retain_weight=True
    ),
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_TF32 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft_weight", precision="tf32", retain_weight=True),
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_RETAIN_BF16 = ExecutionPlan(
    "cuda_split_fourier_nufft",
    "v1",
    SplitFourierNufftRecipe(mode="nufft_weight", precision="bf16", retain_weight=True),
)


def _reduced_grid_plan(
    mode: str, precision: str, *, retain_weight: bool
) -> ExecutionPlan:
    return ExecutionPlan(
        "cuda_split_fourier_nufft",
        "v1",
        SplitFourierNufftRecipe(
            mode=mode, precision=precision, retain_weight=retain_weight
        ),
    )


SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_FP32 = _reduced_grid_plan(
    "nufft_weight_compact", "fp32_exact", retain_weight=False
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_TF32 = _reduced_grid_plan(
    "nufft_weight_compact", "tf32", retain_weight=False
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_BF16 = _reduced_grid_plan(
    "nufft_weight_compact", "bf16", retain_weight=False
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP32 = _reduced_grid_plan(
    "nufft_weight_packed", "fp32_exact", retain_weight=False
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_TF32 = _reduced_grid_plan(
    "nufft_weight_packed", "tf32", retain_weight=False
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_BF16 = _reduced_grid_plan(
    "nufft_weight_packed", "bf16", retain_weight=False
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_FP8 = _reduced_grid_plan(
    "nufft_weight_packed", "fp8", retain_weight=False
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_FP32 = _reduced_grid_plan(
    "nufft_weight_compact", "fp32_exact", retain_weight=True
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_TF32 = _reduced_grid_plan(
    "nufft_weight_compact", "tf32", retain_weight=True
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_COMPACT_RETAIN_BF16 = _reduced_grid_plan(
    "nufft_weight_compact", "bf16", retain_weight=True
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP32 = _reduced_grid_plan(
    "nufft_weight_packed", "fp32_exact", retain_weight=True
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_TF32 = _reduced_grid_plan(
    "nufft_weight_packed", "tf32", retain_weight=True
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_BF16 = _reduced_grid_plan(
    "nufft_weight_packed", "bf16", retain_weight=True
)
SPLIT_FOURIER_CUDA_NUFFT_WEIGHT_PACKED_RETAIN_FP8 = _reduced_grid_plan(
    "nufft_weight_packed", "fp8", retain_weight=True
)


def split_fourier_cuda_selector(
    precision: str = "fp32_exact",
    mode: str = "auto",
    *,
    retain_weight: bool = False,
    registry=None,
):
    """Build an OrderedSelector preferring Split Fourier CUDA with Torch fallback."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"invalid precision {precision!r}; expected one of {VALID_PRECISIONS}"
        )
    if mode in NUFFT_MODES:
        allowed = PACKED_PRECISIONS if mode == "nufft_weight_packed" else EXACT_PRECISIONS
        if precision not in allowed:
            raise ValueError(
                f"invalid precision {precision!r} for mode {mode!r}; expected one of {allowed}"
            )
        plan = ExecutionPlan(
            "cuda_split_fourier_nufft",
            "v1",
            SplitFourierNufftRecipe(
                mode=mode, precision=precision, retain_weight=retain_weight
            ),
        )
    elif mode in EXACT_MODES:
        if precision not in EXACT_PRECISIONS:
            raise ValueError(
                f"invalid precision {precision!r} for mode {mode!r}; "
                f"expected one of {EXACT_PRECISIONS}"
            )
        plan = ExecutionPlan(
            "cuda_split_fourier",
            "v1",
            SplitFourierCudaRecipe(
                mode=mode, precision=precision, retain_weight=retain_weight
            ),
        )
    else:
        raise ValueError(
            f"invalid mode {mode!r}; expected one of {(*EXACT_MODES, *NUFFT_MODES)}"
        )

    from torchcst._backends.catalog import get_registry
    from torchcst._backends.dispatch import OrderedSelector
    from torchcst._backends.torch.algorithms.linear.plans import (
        TORCH_FACTORED_LINEAR,
        TORCH_MATERIALIZED_LINEAR,
    )

    active_registry = get_registry() if registry is None else registry
    return OrderedSelector(
        (plan, TORCH_FACTORED_LINEAR, TORCH_MATERIALIZED_LINEAR),
        registry=active_registry,
        revision=f"split-fourier-cuda-{mode}-{precision}-v1",
    )


_seal_functions(globals())
