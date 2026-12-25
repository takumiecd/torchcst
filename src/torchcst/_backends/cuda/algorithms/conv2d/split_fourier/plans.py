"""Validated ExecutionPlans and OrderedSelector builder for Split Fourier CUDA Conv2d."""

from torchcst._backends.schema import ExecutionPlan
from torchcst._builtin_callbacks import seal_functions as _seal_functions

from .recipe import (
    EXACT_MODES,
    VALID_PRECISIONS,
    SplitFourierConv2dNufftRecipe,
    SplitFourierConv2dRecipe,
)

SPLIT_FOURIER_CONV2D_CUDA_AUTO_FP32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="auto", precision="fp32_exact"),
)
SPLIT_FOURIER_CONV2D_CUDA_AUTO_TF32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="auto", precision="tf32"),
)
SPLIT_FOURIER_CONV2D_CUDA_AUTO_BF16 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="auto", precision="bf16"),
)

SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_FP32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="spectral_weight", precision="fp32_exact"),
)
SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_TF32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="spectral_weight", precision="tf32"),
)
SPLIT_FOURIER_CONV2D_CUDA_SPECTRAL_WEIGHT_BF16 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="spectral_weight", precision="bf16"),
)

SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_FP32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="spatial_direct", precision="fp32_exact"),
)
SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_TF32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="spatial_direct", precision="tf32"),
)
SPLIT_FOURIER_CONV2D_CUDA_SPATIAL_DIRECT_BF16 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="spatial_direct", precision="bf16"),
)

SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_FP32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="matrix_free", precision="fp32_exact"),
)
SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_TF32 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="matrix_free", precision="tf32"),
)
SPLIT_FOURIER_CONV2D_CUDA_MATRIX_FREE_BF16 = ExecutionPlan(
    "cuda_split_fourier_conv2d",
    "v1",
    SplitFourierConv2dRecipe(mode="matrix_free", precision="bf16"),
)

SPLIT_FOURIER_CONV2D_CUDA_NUFFT_FP32 = ExecutionPlan(
    "cuda_split_fourier_conv2d_nufft",
    "v1",
    SplitFourierConv2dNufftRecipe(mode="nufft", precision="fp32_exact"),
)
SPLIT_FOURIER_CONV2D_CUDA_NUFFT_TF32 = ExecutionPlan(
    "cuda_split_fourier_conv2d_nufft",
    "v1",
    SplitFourierConv2dNufftRecipe(mode="nufft", precision="tf32"),
)
SPLIT_FOURIER_CONV2D_CUDA_NUFFT_BF16 = ExecutionPlan(
    "cuda_split_fourier_conv2d_nufft",
    "v1",
    SplitFourierConv2dNufftRecipe(mode="nufft", precision="bf16"),
)


def split_fourier_conv2d_cuda_selector(
    precision: str = "fp32_exact",
    mode: str = "auto",
    *,
    retain_weight: bool = False,
    registry=None,
):
    """Build an OrderedSelector preferring Split Fourier CUDA Conv2d with Torch fallback."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"invalid precision {precision!r}; expected one of {VALID_PRECISIONS}"
        )
    if mode == "nufft":
        plan = ExecutionPlan(
            "cuda_split_fourier_conv2d_nufft",
            "v1",
            SplitFourierConv2dNufftRecipe(
                mode="nufft", precision=precision, retain_weight=retain_weight
            ),
        )
    elif mode in EXACT_MODES:
        plan = ExecutionPlan(
            "cuda_split_fourier_conv2d",
            "v1",
            SplitFourierConv2dRecipe(
                mode=mode, precision=precision, retain_weight=retain_weight
            ),
        )
    else:
        raise ValueError(
            f"invalid mode {mode!r}; expected one of {(*EXACT_MODES, 'nufft')}"
        )

    from torchcst._backends.catalog import get_registry
    from torchcst._backends.dispatch import OrderedSelector
    from torchcst._backends.torch.algorithms.conv2d import (
        TORCH_CHANNEL_CONV2D,
        TORCH_FACTORED_CONV2D,
        TORCH_MATERIALIZED_CONV2D,
    )

    active_registry = get_registry() if registry is None else registry
    return OrderedSelector(
        (
            plan,
            TORCH_CHANNEL_CONV2D,
            TORCH_FACTORED_CONV2D,
            TORCH_MATERIALIZED_CONV2D,
        ),
        registry=active_registry,
        revision=f"split-fourier-conv2d-cuda-{mode}-{precision}-v1",
    )


_seal_functions(globals())
