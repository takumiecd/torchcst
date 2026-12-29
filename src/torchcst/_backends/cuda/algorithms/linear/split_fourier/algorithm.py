"""Metadata-only Algorithm contracts for Split Fourier CUDA Linear implementations."""

from dataclasses import dataclass

import torch

from torchcst._backends.algorithm import Algorithm
from torchcst._backends.schema import SupportResult
from torchcst._builtin_callbacks import seal_functions as _seal_functions
from torchcst.charts.regular_grid import RegularGridChartSpec
from torchcst.geometry.spec import EuclideanGeometrySpec
from torchcst.kernels.parameterizations import SplitFourierSpec
from torchcst.operators.context import LinearContext
from torchcst.operators.execution import LinearInputs, linear_execution

from .recipe import (
    EXACT_MODES,
    EXACT_PRECISIONS,
    NUFFT_MODES,
    PACKED_PRECISIONS,
    REDUCED_GRID_MODES,
    SplitFourierCudaRecipe,
    SplitFourierNufftRecipe,
)

_AUTO_WEIGHT_MAX_ELEMS = 512 * 512
_MIN_COMPUTE_CAPABILITY = (8, 0)
_MIN_FP8_COMPUTE_CAPABILITY = (8, 9)


def _extract_split_fourier_dims(operator) -> tuple[int, int]:
    """Validate Split Fourier operator declaration and return (out_features, in_features)."""
    kernel = operator.kernel
    if (
        type(kernel.parameterization) is not SplitFourierSpec
        or kernel.revision != 10
        or kernel.composition != "separable"
    ):
        raise ValueError(
            "split_fourier CUDA requires a separable SplitFourierSpec kernel (revision 10)"
        )
    if len(operator.charts) != 2:
        raise ValueError("split_fourier CUDA requires two charts (output, input)")
    dims = []
    for chart in operator.charts:
        if (
            type(chart) is not RegularGridChartSpec
            or chart.revision != 1
            or type(chart.geometry) is not EuclideanGeometrySpec
            or chart.geometry.revision != 1
            or len(chart.grid_shape) != 1
            or chart.origin != (0,)
            or chart.spacing != (1,)
            or chart.features < 8
            or chart.features % 4 != 0
        ):
            raise ValueError(
                "split_fourier CUDA requires two 1D unit Euclidean RegularGrid charts "
                "starting at origin (0,) with spacing (1,) and features >= 8 divisible by 4"
            )
        dims.append(chart.features)
    return dims[0], dims[1]


def _spectral_weight_scratch_bytes(
    no: int, ni: int, batch: int, *, precision: str, retain_weight: bool
) -> int:
    """Upper bound on implementation-managed scratch bytes for spectral_weight."""
    bf16_extra = 2 * (no * ni + batch * max(no, ni)) if precision == "bf16" else 0
    use_spectral_mm = (not retain_weight) and (batch < min(no, ni) // 2)
    if use_spectral_mm:
        return 4 * (2 * no * ni + batch * (no + ni)) + bf16_extra
    weight_buffers = 12 if retain_weight else 8
    return weight_buffers * no * ni + bf16_extra


def _spatial_direct_scratch_bytes(
    no: int, ni: int, batch: int, *, precision: str, retain_weight: bool
) -> int:
    """Upper bound on implementation-managed scratch bytes for spatial_direct."""
    bf16_extra = 2 * (no * ni + batch * max(no, ni)) if precision == "bf16" else 0
    weight_buffers = 8 if retain_weight else 4
    return weight_buffers * no * ni + bf16_extra


def _matrix_free_scratch_bytes(no: int, ni: int, batch: int) -> int:
    """Upper bound on implementation-managed scratch bytes for matrix_free."""
    # Backward holds x_hat [B, ni], dy_hat [B, no], dx_hat [B, ni], plus tile scratch.
    return 4 * batch * (2 * ni + no) + 4 * min(batch, 512) * 256


def _nufft_scratch_bytes(no: int, ni: int, batch: int) -> int:
    """Upper bound on implementation-managed scratch bytes for nufft."""
    # Spectral inputs/outputs plus 2x oversampled grids on both axes.
    return 4 * batch * (2 * ni + no) + 4 * batch * (2 * ni + 2 * no) + 16 * (no + ni)


def resolve_exact_mode(
    no: int,
    ni: int,
    batch: int,
    recipe: SplitFourierCudaRecipe,
    workspace_limit_bytes: int | None = None,
) -> str:
    """Resolve concrete execution mode for SplitFourierCudaRecipe."""
    if recipe.mode != "auto":
        return recipe.mode
    if no * ni <= _AUTO_WEIGHT_MAX_ELEMS and batch >= min(no, ni) // 2:
        sw_bound = _spectral_weight_scratch_bytes(
            no,
            ni,
            batch,
            precision=recipe.precision,
            retain_weight=recipe.retain_weight,
        )
        if workspace_limit_bytes is None or sw_bound <= workspace_limit_bytes:
            return "spectral_weight"
    return "matrix_free"


def _common_supports(context, recipe) -> tuple[list[str], tuple[int, int] | None]:
    if not isinstance(context, LinearContext):
        return ["requires a LinearContext"], None
    try:
        no, ni = _extract_split_fourier_dims(context.operator)
    except (AttributeError, TypeError, ValueError) as error:
        return [str(error)], None

    reasons: list[str] = []
    if context.parameter_dim != 5:
        reasons.append("split_fourier CUDA requires parameters [atoms, 5]")
    if context.device.type != "cuda":
        reasons.append("split_fourier CUDA requires a CUDA device")
    elif (
        context.device.compute_capability is None
        or context.device.compute_capability < _MIN_COMPUTE_CAPABILITY
    ):
        reasons.append(
            "split_fourier CUDA requires compute capability >= (8, 0) (Ampere or newer)"
        )
    elif (
        recipe.precision == "fp8"
        and context.device.compute_capability < _MIN_FP8_COMPUTE_CAPABILITY
    ):
        reasons.append(
            "split_fourier fp8 requires compute capability >= (8, 9) (Ada Lovelace or newer)"
        )
    if context.resolved_parameter_dtype != torch.float32:
        reasons.append("split_fourier CUDA requires float32 atom parameters")
    if context.execution_mode not in ("eager", "cuda_graph"):
        reasons.append("split_fourier CUDA requires eager or cuda_graph execution")
    if context.deterministic:
        reasons.append(
            "split_fourier CUDA requires nondeterministic parallel/atomic reductions"
        )
    if len(context.input_shape) != 2 or context.input_strides != (ni, 1):
        reasons.append("split_fourier CUDA requires a contiguous [M, in_features] input")
    if context.m == 0 or context.atom_count == 0:
        reasons.append("empty inputs/atoms use the module's zero-operator path")

    if recipe.precision == "fp32_exact":
        if context.dtype != torch.float32:
            reasons.append("split_fourier fp32_exact requires float32 input")
        if context.precision.autocast:
            reasons.append("split_fourier fp32_exact does not support autocast")
        if context.precision.allow_tf32:
            reasons.append("split_fourier fp32_exact requires TF32 to be disabled")
    elif recipe.precision == "tf32":
        if context.dtype != torch.float32:
            reasons.append("split_fourier tf32 requires float32 input")
        if context.precision.autocast:
            reasons.append("split_fourier tf32 does not support autocast")
    else:
        # precision in ("bf16", "fp8") explicitly supports both float32 and
        # native bfloat16 inputs (with float32 atom parameters), with
        # autocast=True or autocast=False.
        if context.dtype not in (torch.float32, torch.bfloat16):
            reasons.append(
                f"split_fourier {recipe.precision} requires float32 or bfloat16 input"
            )

    return reasons, (no, ni)


@dataclass(frozen=True)
class SplitFourierCudaAlgorithm(Algorithm[SplitFourierCudaRecipe]):
    """Exact Split Fourier CUDA Linear algorithm (spectral_weight, spatial_direct, matrix_free, auto)."""

    id: str = "cuda_split_fourier"
    revision: str = "v1"
    operation_id: str = "linear"
    semantics_id: str = "split_fourier_v1"
    recipe_type: type[SplitFourierCudaRecipe] = SplitFourierCudaRecipe
    input_type: type = LinearInputs

    def validate_recipe(self, recipe: SplitFourierCudaRecipe) -> None:
        if type(recipe) is not SplitFourierCudaRecipe:
            raise TypeError("expected a SplitFourierCudaRecipe")
        if type(recipe.mode) is not str or recipe.mode not in EXACT_MODES:
            if recipe.mode == "nufft":
                raise ValueError(
                    "mode='nufft' uses distinct semantics; use algorithm 'cuda_split_fourier_nufft'"
                )
            raise ValueError(
                f"invalid split_fourier mode {recipe.mode!r}; expected one of {EXACT_MODES}"
            )
        if type(recipe.precision) is not str or recipe.precision not in EXACT_PRECISIONS:
            raise ValueError(
                f"invalid split_fourier precision {recipe.precision!r}; "
                f"expected one of {EXACT_PRECISIONS}"
            )
        if type(recipe.retain_weight) is not bool:
            raise ValueError("retain_weight must be a bool")
        if recipe.retain_weight and recipe.mode == "matrix_free":
            raise ValueError("retain_weight=True is incompatible with mode='matrix_free'")

    def workspace_bound(
        self, context: LinearContext, recipe: SplitFourierCudaRecipe
    ) -> int | None:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError):
            return None
        if not isinstance(context, LinearContext):
            return None
        try:
            no, ni = _extract_split_fourier_dims(context.operator)
        except (AttributeError, TypeError, ValueError):
            return None
        batch = context.m
        mode = resolve_exact_mode(no, ni, batch, recipe, context.workspace_limit_bytes)
        if mode == "spectral_weight":
            return _spectral_weight_scratch_bytes(
                no,
                ni,
                batch,
                precision=recipe.precision,
                retain_weight=recipe.retain_weight,
            )
        if mode == "spatial_direct":
            return _spatial_direct_scratch_bytes(
                no,
                ni,
                batch,
                precision=recipe.precision,
                retain_weight=recipe.retain_weight,
            )
        return _matrix_free_scratch_bytes(no, ni, batch)

    def supports(
        self, context: LinearContext, recipe: SplitFourierCudaRecipe
    ) -> SupportResult:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError) as error:
            return SupportResult((str(error),))
        reasons, dims = _common_supports(context, recipe)
        if not reasons and dims is not None and context.workspace_limit_bytes is not None:
            bound = self.workspace_bound(context, recipe)
            if bound is not None and bound > context.workspace_limit_bytes:
                reasons.append(
                    f"workspace bound ({bound} bytes) exceeds workspace limit "
                    f"({context.workspace_limit_bytes} bytes)"
                )
        return SupportResult(tuple(reasons))

    def prepare(self, state):
        from torchcst.atoms._native_read_lease import prepare

        prepare()
        state.invalidate()
        operator = state.binding.execution_declaration()
        state.layout = (operator.out_features, operator.in_features)
        state.mark_current()

    def execute(self, state, inputs):
        x, parameters, operator, _ = linear_execution(state, inputs)
        recipe = state.recipe
        workspace_limit = (
            None if state.context is None else state.context.workspace_limit_bytes
        )
        mode = resolve_exact_mode(
            operator.out_features,
            operator.in_features,
            x.shape[0],
            recipe,
            workspace_limit,
        )
        from .executor import execute_split_fourier_cuda

        return execute_split_fourier_cuda(
            x=x,
            parameters=parameters,
            out_features=operator.out_features,
            in_features=operator.in_features,
            mode=mode,
            precision=recipe.precision,
            retain_weight=recipe.retain_weight if mode != "matrix_free" else False,
        )

    def prepare_execution_program(self, dispatcher, cached, inputs, *, plan=None):
        from .prepared import prepare_program

        return prepare_program(dispatcher, cached, inputs, plan=plan)


@dataclass(frozen=True)
class SplitFourierNufftAlgorithm(Algorithm[SplitFourierNufftRecipe]):
    """Approximate NUFFT Split Fourier CUDA Linear algorithm for large widths."""

    id: str = "cuda_split_fourier_nufft"
    revision: str = "v1"
    operation_id: str = "linear"
    semantics_id: str = "split_fourier_nufft_v1"
    recipe_type: type[SplitFourierNufftRecipe] = SplitFourierNufftRecipe
    input_type: type = LinearInputs

    def validate_recipe(self, recipe: SplitFourierNufftRecipe) -> None:
        if type(recipe) is not SplitFourierNufftRecipe:
            raise TypeError("expected a SplitFourierNufftRecipe")
        if type(recipe.mode) is not str or recipe.mode not in NUFFT_MODES:
            raise ValueError(
                f"invalid split_fourier_nufft mode {recipe.mode!r}; "
                f"expected one of {NUFFT_MODES}"
            )
        allowed_precisions = (
            PACKED_PRECISIONS if recipe.mode == "nufft_weight_packed" else EXACT_PRECISIONS
        )
        if type(recipe.precision) is not str or recipe.precision not in allowed_precisions:
            raise ValueError(
                f"invalid split_fourier_nufft precision {recipe.precision!r}; "
                f"expected one of {allowed_precisions}"
            )
        if type(recipe.retain_weight) is not bool:
            raise ValueError("retain_weight must be a bool")
        if recipe.mode == "nufft" and recipe.retain_weight:
            raise ValueError("retain_weight=True is incompatible with mode='nufft'")

    def workspace_bound(
        self, context: LinearContext, recipe: SplitFourierNufftRecipe
    ) -> int | None:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError):
            return None
        if not isinstance(context, LinearContext):
            return None
        try:
            no, ni = _extract_split_fourier_dims(context.operator)
        except (AttributeError, TypeError, ValueError):
            return None
        if recipe.mode != "nufft":
            # The 2-D transform calls a vendor FFT whose workspace depends on its
            # plan. Only the CUDA implementation can determine it for this device.
            return None
        return _nufft_scratch_bytes(no, ni, context.m)

    def supports(
        self, context: LinearContext, recipe: SplitFourierNufftRecipe
    ) -> SupportResult:
        try:
            self.validate_recipe(recipe)
        except (TypeError, ValueError) as error:
            return SupportResult((str(error),))
        reasons, dims = _common_supports(context, recipe)
        if recipe.mode != "nufft" and dims is not None:
            minimum, multiple = (512, 64) if recipe.mode in REDUCED_GRID_MODES else (16, 8)
            if any(n < minimum or n % multiple for n in dims):
                reasons.append(
                    f"{recipe.mode} requires both dimensions >= {minimum} "
                    f"and divisible by {multiple}"
                )
            if max(*dims, context.m, context.atom_count) > 2**31 - 1:
                reasons.append(f"{recipe.mode} requires dimensions and counts that fit int32")
            if context.workspace_limit_bytes is not None:
                reasons.append(f"{recipe.mode} cannot guarantee a fixed FFT workspace limit")
        if not reasons and dims is not None and context.workspace_limit_bytes is not None:
            bound = self.workspace_bound(context, recipe)
            if bound is not None and bound > context.workspace_limit_bytes:
                reasons.append(
                    f"workspace bound ({bound} bytes) exceeds workspace limit "
                    f"({context.workspace_limit_bytes} bytes)"
                )
        return SupportResult(tuple(reasons))

    def prepare(self, state):
        from torchcst.atoms._native_read_lease import prepare

        prepare()
        state.invalidate()
        operator = state.binding.execution_declaration()
        state.layout = (operator.out_features, operator.in_features)
        state.mark_current()

    def execute(self, state, inputs):
        x, parameters, operator, _ = linear_execution(state, inputs)
        recipe = state.recipe
        from .executor import execute_split_fourier_cuda

        return execute_split_fourier_cuda(
            x=x,
            parameters=parameters,
            out_features=operator.out_features,
            in_features=operator.in_features,
            mode=recipe.mode,
            precision=recipe.precision,
            retain_weight=recipe.retain_weight,
        )

    def prepare_execution_program(self, dispatcher, cached, inputs, *, plan=None):
        from .prepared import prepare_program

        return prepare_program(dispatcher, cached, inputs, plan=plan)


_seal_functions(globals())
