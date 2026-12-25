"""Metadata-only Algorithm contracts for Split Fourier CUDA Conv2d implementations."""

from dataclasses import dataclass

import torch

from torchcst._backends.algorithm import Algorithm
from torchcst._backends.cuda.algorithms.linear.split_fourier.algorithm import (
    _extract_split_fourier_dims,
    _matrix_free_scratch_bytes,
    _nufft_scratch_bytes,
    _spectral_weight_scratch_bytes,
)
from torchcst._backends.cuda.algorithms.linear.split_fourier.algorithm import (
    resolve_exact_mode as _resolve_linear_exact_mode,
)
from torchcst._backends.cuda.algorithms.linear.split_fourier.recipe import (
    SplitFourierCudaRecipe as _LinearRecipe,
)
from torchcst._backends.schema import SupportResult
from torchcst._builtin_callbacks import seal_functions as _seal_functions
from torchcst.operators.conv2d import Conv2dContext, Conv2dInputs

from .recipe import (
    EXACT_MODES,
    NUFFT_MODES,
    VALID_PRECISIONS,
    SplitFourierConv2dNufftRecipe,
    SplitFourierConv2dRecipe,
)

_MIN_COMPUTE_CAPABILITY = (8, 0)
_LARGE_1X1_MIN_WIDTH = 512


def _is_pointwise_1x1(context: Conv2dContext) -> bool:
    return (
        context.kernel_size == (1, 1)
        and context.stride == (1, 1)
        and context.padding == (0, 0)
        and context.dilation == (1, 1)
        and context.groups == 1
    )


def _is_channels_last_metadata(
    shape: tuple[int, ...], strides: tuple[int, ...]
) -> bool:
    """Pure-metadata NHWC (channels_last) contiguity check without touching Tensors."""
    if len(shape) != 4 or len(strides) != 4:
        return False
    n, c, h, w = shape
    sn, sc, sh, sw = strides
    if c <= 1:
        return False
    return (
        sc == 1
        and (w == 1 or sw == c)
        and (h == 1 or sh == w * c)
        and (n == 1 or sn == h * w * c)
    )


def _conv2d_weight_scratch_bytes(
    no: int,
    ni: int,
    taps: int,
    *,
    mode: str,
    precision: str,
    retain_weight: bool,
) -> int:
    """Upper bound on managed scratch bytes for weight-assembled Split Fourier Conv2d."""
    w_elems = taps * no * ni
    bf16_extra = 2 * w_elems if precision == "bf16" else 0
    if mode == "spatial_direct":
        weight_buffers = 8 if retain_weight else 4
    else:
        # spectral_weight / auto: w_hat + w in fwd, dw + dw_hat (+ retained w) in bwd.
        weight_buffers = 12 if retain_weight else 8
    return weight_buffers * w_elems + bf16_extra


def _use_1x1_linear_fast_path(
    context: Conv2dContext, recipe: SplitFourierConv2dRecipe, no: int, ni: int
) -> bool:
    if not _is_pointwise_1x1(context):
        return False
    if recipe.mode == "matrix_free":
        return True
    return (
        recipe.mode == "auto"
        and max(no, ni) >= _LARGE_1X1_MIN_WIDTH
        and _is_channels_last_metadata(context.input_shape, context.input_strides)
    )


def _common_conv2d_supports(
    context, recipe
) -> tuple[list[str], tuple[int, int] | None]:
    if not isinstance(context, Conv2dContext):
        return ["requires a Conv2dContext"], None
    try:
        no, ni = _extract_split_fourier_dims(context.operator)
    except (AttributeError, TypeError, ValueError) as error:
        return [str(error)], None

    reasons: list[str] = []
    if context.atom_layout not in ("patch", "channel_taps"):
        reasons.append(
            f"split_fourier conv2d requires atom_layout 'patch' or 'channel_taps', "
            f"got {context.atom_layout!r}"
        )
    if len(context.input_shape) != 4 or any(d <= 0 for d in context.input_shape):
        reasons.append("split_fourier conv2d requires non-empty 4D [N, C, H, W] input")
    if context.atom_count <= 0:
        reasons.append("split_fourier conv2d requires positive atom_count")
    if context.parameter_dim != 5:
        reasons.append("split_fourier conv2d requires parameters [atoms, 5]")
    if context.groups < 1:
        reasons.append("split_fourier conv2d requires groups >= 1")
    elif len(context.input_shape) == 4:
        ci = context.input_shape[1]
        if ci % context.groups != 0 or no % context.groups != 0:
            reasons.append("in_channels and out_channels must be divisible by groups")
        else:
            ci_g = ci // context.groups
            expected_ni = (
                ci_g if context.atom_layout == "channel_taps" else ci_g * context.taps
            )
            if ni != expected_ni:
                reasons.append(
                    f"input chart features ({ni}) differ from conv2d layout ({expected_ni})"
                )
    if context.atom_layout == "channel_taps" and (
        context.atom_count % context.taps != 0 or context.atom_count < context.taps
    ):
        reasons.append(
            "channel_taps requires atom_count to be a positive multiple of kh * kw"
        )
    if any(k < 1 for k in context.kernel_size):
        reasons.append("kernel_size entries must be positive")
    if any(s < 1 for s in context.stride):
        reasons.append("stride entries must be positive")
    if any(p < 0 for p in context.padding):
        reasons.append("padding entries must be nonnegative")
    if any(d < 1 for d in context.dilation):
        reasons.append("dilation entries must be positive")

    if context.device.type != "cuda":
        reasons.append("split_fourier conv2d CUDA requires a CUDA device")
    elif (
        context.device.compute_capability is None
        or context.device.compute_capability < _MIN_COMPUTE_CAPABILITY
    ):
        reasons.append(
            "split_fourier conv2d CUDA requires compute capability >= (8, 0) (Ampere or newer)"
        )
    if context.parameter_dtype != torch.float32:
        reasons.append("split_fourier conv2d CUDA requires float32 atom parameters")
    if context.execution_mode not in ("eager", "cuda_graph"):
        reasons.append("split_fourier conv2d CUDA requires eager or cuda_graph execution")
    if context.deterministic:
        reasons.append(
            "split_fourier conv2d CUDA requires nondeterministic parallel/atomic reductions"
        )

    if recipe.precision == "fp32_exact":
        if context.dtype != torch.float32:
            reasons.append("split_fourier conv2d fp32_exact requires float32 input")
        if context.precision.autocast:
            reasons.append("split_fourier conv2d fp32_exact does not support autocast")
        if context.precision.allow_tf32:
            reasons.append(
                "split_fourier conv2d fp32_exact requires TF32 (matmul and cuDNN) to be disabled"
            )
    elif recipe.precision == "tf32":
        if context.dtype != torch.float32:
            reasons.append("split_fourier conv2d tf32 requires float32 input")
        if context.precision.autocast:
            reasons.append("split_fourier conv2d tf32 does not support autocast")
    else:
        # precision == "bf16": supports both float32 and bfloat16 inputs, with or without autocast.
        if context.dtype not in (torch.float32, torch.bfloat16):
            reasons.append(
                "split_fourier conv2d bf16 requires float32 or bfloat16 input"
            )

    return reasons, (no, ni)


@dataclass(frozen=True)
class SplitFourierConv2dCudaAlgorithm(Algorithm[SplitFourierConv2dRecipe]):
    """Exact Split Fourier CUDA Conv2d algorithm (patch & channel_taps, NCHW & channels_last)."""

    id: str = "cuda_split_fourier_conv2d"
    revision: str = "v1"
    operation_id: str = "conv2d"
    semantics_id: str = "split_fourier_conv2d_v1"
    recipe_type: type[SplitFourierConv2dRecipe] = SplitFourierConv2dRecipe
    input_type: type = Conv2dInputs

    def validate_recipe(self, recipe: SplitFourierConv2dRecipe) -> None:
        if type(recipe) is not SplitFourierConv2dRecipe:
            raise TypeError("expected a SplitFourierConv2dRecipe")
        if type(recipe.mode) is not str or recipe.mode not in EXACT_MODES:
            if recipe.mode == "nufft":
                raise ValueError(
                    "mode='nufft' uses distinct semantics; use algorithm 'cuda_split_fourier_conv2d_nufft'"
                )
            raise ValueError(
                f"invalid split_fourier conv2d mode {recipe.mode!r}; expected one of {EXACT_MODES}"
            )
        if type(recipe.precision) is not str or recipe.precision not in VALID_PRECISIONS:
            raise ValueError(
                f"invalid split_fourier conv2d precision {recipe.precision!r}; "
                f"expected one of {VALID_PRECISIONS}"
            )
        if type(recipe.retain_weight) is not bool:
            raise ValueError("retain_weight must be a bool")
        if recipe.retain_weight and recipe.mode == "matrix_free":
            raise ValueError(
                "retain_weight=True is incompatible with mode='matrix_free'"
            )

    def workspace_bound(
        self, context: Conv2dContext, recipe: SplitFourierConv2dRecipe
    ) -> int | None:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError):
            return None
        if not isinstance(context, Conv2dContext) or len(context.input_shape) != 4:
            return None
        try:
            no, ni = _extract_split_fourier_dims(context.operator)
        except (AttributeError, TypeError, ValueError):
            return None

        if _use_1x1_linear_fast_path(context, recipe, no, ni):
            n, _, h, w = context.input_shape
            batch = n * h * w
            if recipe.mode == "matrix_free":
                return _matrix_free_scratch_bytes(no, ni, batch)
            lin_recipe = _LinearRecipe(
                mode="auto",
                precision=recipe.precision,
                retain_weight=recipe.retain_weight,
            )
            resolved = _resolve_linear_exact_mode(
                no, ni, batch, lin_recipe, context.workspace_limit_bytes
            )
            if resolved == "spectral_weight":
                return _spectral_weight_scratch_bytes(
                    no,
                    ni,
                    batch,
                    precision=recipe.precision,
                    retain_weight=recipe.retain_weight,
                )
            return _matrix_free_scratch_bytes(no, ni, batch)

        eff_taps = context.taps if context.atom_layout == "channel_taps" else 1
        return _conv2d_weight_scratch_bytes(
            no,
            ni,
            eff_taps,
            mode=recipe.mode,
            precision=recipe.precision,
            retain_weight=recipe.retain_weight,
        )

    def supports(
        self, context: Conv2dContext, recipe: SplitFourierConv2dRecipe
    ) -> SupportResult:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError) as error:
            return SupportResult((str(error),))
        reasons, dims = _common_conv2d_supports(context, recipe)
        if (
            isinstance(context, Conv2dContext)
            and recipe.mode == "matrix_free"
            and not _is_pointwise_1x1(context)
        ):
            reasons.append(
                "mode='matrix_free' requires 1x1 conv2d with stride=(1,1), "
                "padding=(0,0), dilation=(1,1), groups=1"
            )
        if not reasons and dims is not None and context.workspace_limit_bytes is not None:
            bound = self.workspace_bound(context, recipe)
            if bound is not None and bound > context.workspace_limit_bytes:
                reasons.append(
                    f"workspace bound ({bound} bytes) exceeds workspace limit "
                    f"({context.workspace_limit_bytes} bytes)"
                )
        return SupportResult(tuple(reasons))

    def execute(self, state, inputs):
        from .executor import execute_split_fourier_conv2d_cuda

        return execute_split_fourier_conv2d_cuda(
            binding=state.binding,
            context=state.context,
            x=inputs.x,
            mode=state.recipe.mode,
            precision=state.recipe.precision,
            retain_weight=state.recipe.retain_weight,
        )


@dataclass(frozen=True)
class SplitFourierConv2dNufftAlgorithm(Algorithm[SplitFourierConv2dNufftRecipe]):
    """Approximate 1x1 NUFFT Split Fourier CUDA Conv2d algorithm for large channel widths."""

    id: str = "cuda_split_fourier_conv2d_nufft"
    revision: str = "v1"
    operation_id: str = "conv2d"
    semantics_id: str = "split_fourier_conv2d_nufft_v1"
    recipe_type: type[SplitFourierConv2dNufftRecipe] = SplitFourierConv2dNufftRecipe
    input_type: type = Conv2dInputs

    def validate_recipe(self, recipe: SplitFourierConv2dNufftRecipe) -> None:
        if type(recipe) is not SplitFourierConv2dNufftRecipe:
            raise TypeError("expected a SplitFourierConv2dNufftRecipe")
        if type(recipe.mode) is not str or recipe.mode not in NUFFT_MODES:
            raise ValueError(
                f"invalid split_fourier_conv2d_nufft mode {recipe.mode!r}; expected 'nufft'"
            )
        if type(recipe.precision) is not str or recipe.precision not in VALID_PRECISIONS:
            raise ValueError(
                f"invalid split_fourier_conv2d_nufft precision {recipe.precision!r}; "
                f"expected one of {VALID_PRECISIONS}"
            )
        if type(recipe.retain_weight) is not bool:
            raise ValueError("retain_weight must be a bool")
        if recipe.retain_weight:
            raise ValueError("retain_weight=True is incompatible with mode='nufft'")

    def workspace_bound(
        self, context: Conv2dContext, recipe: SplitFourierConv2dNufftRecipe
    ) -> int | None:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError):
            return None
        if not isinstance(context, Conv2dContext) or len(context.input_shape) != 4:
            return None
        try:
            no, ni = _extract_split_fourier_dims(context.operator)
        except (AttributeError, TypeError, ValueError):
            return None
        n, _, h, w = context.input_shape
        return _nufft_scratch_bytes(no, ni, n * h * w)

    def supports(
        self, context: Conv2dContext, recipe: SplitFourierConv2dNufftRecipe
    ) -> SupportResult:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError) as error:
            return SupportResult((str(error),))
        reasons, dims = _common_conv2d_supports(context, recipe)
        if isinstance(context, Conv2dContext) and not _is_pointwise_1x1(context):
            reasons.append(
                "cuda_split_fourier_conv2d_nufft requires 1x1 conv2d with stride=(1,1), "
                "padding=(0,0), dilation=(1,1), groups=1"
            )
        if not reasons and dims is not None and context.workspace_limit_bytes is not None:
            bound = self.workspace_bound(context, recipe)
            if bound is not None and bound > context.workspace_limit_bytes:
                reasons.append(
                    f"workspace bound ({bound} bytes) exceeds workspace limit "
                    f"({context.workspace_limit_bytes} bytes)"
                )
        return SupportResult(tuple(reasons))

    def execute(self, state, inputs):
        from .executor import execute_split_fourier_conv2d_cuda

        return execute_split_fourier_conv2d_cuda(
            binding=state.binding,
            context=state.context,
            x=inputs.x,
            mode="nufft",
            precision=state.recipe.precision,
            retain_weight=False,
        )


_seal_functions(globals())
