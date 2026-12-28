"""Opt-in metadata adapter for radius-native CUDA cell masses."""

from dataclasses import dataclass

import torch

from torchcst._backends.algorithm import Algorithm
from torchcst._backends.schema import SupportResult
from torchcst._builtin_callbacks import seal_functions as _seal_functions
from torchcst.kernels.parameterizations import PolarAmpRadiusSpec, RationalRadiusSpec
from torchcst.kernels.radius_cell_mass import radius_cell_mass_axes
from torchcst.operators.context import LinearContext
from torchcst.operators.execution import LinearInputs, linear_execution

from .plan import MAX_ATOMS, SHARED_MAX_ATOMS, SHARED_MAX_SITES
from .recipe import RadiusCellMassRecipe


def hierarchy_from_operator(operator):
    from .plan import AxisPlan, HierarchyPlan

    axes = radius_cell_mass_axes(operator.charts, operator.kernel)
    parameterization = operator.kernel.parameterization

    def polar_axis(side):
        if type(parameterization) is not PolarAmpRadiusSpec:
            return None
        bounds = (parameterization.output_bounds, parameterization.input_bounds)[side]
        values = (
            parameterization.amplitude_max,
            parameterization.w_c,
            parameterization.kappa,
            parameterization.lower_kappa,
            parameterization.upper_decay_power,
            bounds.minimum,
            bounds.birth,
            bounds.maximum,
            bounds.upper_floor,
        )
        if parameterization.radius_envelope == "closed_polynomial":
            values += (
                parameterization.closed_lower_power,
                parameterization.closed_upper_power,
            )
        if parameterization.radius_envelope == "rational_zero_opening":
            values += (parameterization.zero_opening_scale,)
        return values

    values = [
        AxisPlan(
            site_count=a.site_count,
            base_tile_sites=a.binding.base_tile_sites,
            spacing=a.spacing,
            origin=a.origin,
            modes=a.binding.profile.modes,
            merge_factor=a.binding.merge_factor,
            polar=polar_axis(side),
        )
        for side, a in enumerate(axes)
    ]
    return HierarchyPlan(output=values[0], input=values[1])


@dataclass(frozen=True)
class RadiusCellMassAlgorithm(Algorithm[RadiusCellMassRecipe]):
    id: str = "cuda_radius_cell_mass"
    revision: str = "v1"
    operation_id: str = "linear"
    semantics_id: str = "kernel-atom-sum-v1"
    recipe_type: type = RadiusCellMassRecipe
    input_type: type = LinearInputs

    def validate_recipe(self, recipe):
        if (
            type(recipe) is not RadiusCellMassRecipe
            or type(recipe.moment_method) is not str
            or recipe.moment_method not in ("direct", "merge")
        ):
            raise ValueError("expected a radius recipe with direct or merge moments")
        if type(recipe.save_response) is not bool or not recipe.save_response:
            raise ValueError("radius CUDA currently requires save_response=True")
        if any(
            type(level) is not int or level < 0
            for level in (recipe.input_direct_levels, recipe.output_direct_levels)
        ):
            raise ValueError("direct levels must be nonnegative integers")
        if type(recipe.schedule) is not str or recipe.schedule not in (
            "sequential",
            "overlap",
            "global_batched_cached",
            "global_batched_cached_response4",
            "global_batched_cached_response4_grad4",
            "global_batched_cached_active_moments",
            "global_batched_cached_active_moments_grad4",
            "global_batched_cached_active_moments_grad4_native",
            "global_batched_cached_active_moments_grad4_native_rectangular2048",
            "global_owner_response_coefficients",
            "global_owner_response_derivatives",
            "global_owner_compact_partials",
            "global_owner_compact_keyed",
            "global_owner_compact_fused",
            "global_owner_window17",
            "global_owner_window_fold",
            "global_owner_window_recompute",
            "global_owner_window_fp32",
            "global_owner_window_fp32_geometry",
            "global_owner_window_fp32_geometry_sort32",
            "global_owner_window_fp32_geometry_sort32_flat_c",
            "block_local",
            "block_local_parallel",
            "block_local_cached_parallel",
            "block_local_batched_cached_parallel",
            "block_local_tile_moments",
        ):
            raise ValueError("unsupported radius schedule")
        if (
            type(recipe.output_tile_sites) is not int
            or not 1 <= recipe.output_tile_sites <= 128
        ):
            raise ValueError("output_tile_sites must lie in [1,128]")
        if type(recipe.native_autograd) is not bool or (
            recipe.native_autograd
            and not (
                recipe.schedule.startswith("block_local")
                or recipe.schedule
                in (
                    "global_batched_cached_active_moments_grad4_native",
                    "global_batched_cached_active_moments_grad4_native_rectangular2048",
                    "global_owner_response_coefficients",
                    "global_owner_response_derivatives",
                    "global_owner_compact_partials",
                    "global_owner_compact_keyed",
                    "global_owner_compact_fused",
                    "global_owner_window17",
                    "global_owner_window_fold",
                    "global_owner_window_recompute",
                    "global_owner_window_fp32",
                    "global_owner_window_fp32_geometry",
                    "global_owner_window_fp32_geometry_sort32",
                    "global_owner_window_fp32_geometry_sort32_flat_c",
                )
            )
        ):
            raise ValueError(
                "native_autograd requires a block-local or explicit global-native schedule"
            )
        if type(recipe.native_entry) is not bool or (
            recipe.native_entry and not recipe.native_autograd
        ):
            raise ValueError("native_entry requires native_autograd")
        if (
            recipe.schedule
            == "global_batched_cached_active_moments_grad4_native_rectangular2048"
            and (
                not recipe.native_autograd
                or not recipe.native_entry
                or recipe.moment_method != "merge"
                or recipe.input_direct_levels != 2
                or recipe.output_direct_levels != 2
                or recipe.output_tile_sites != 32
            )
        ):
            raise ValueError(
                "rectangular2048 requires checked global-native merge/direct2/tile32"
            )
        if recipe.schedule in (
            "global_owner_response_coefficients",
            "global_owner_response_derivatives",
            "global_owner_compact_partials",
            "global_owner_compact_keyed",
            "global_owner_compact_fused",
            "global_owner_window17",
            "global_owner_window_fold",
            "global_owner_window_recompute",
            "global_owner_window_fp32",
            "global_owner_window_fp32_geometry",
            "global_owner_window_fp32_geometry_sort32",
            "global_owner_window_fp32_geometry_sort32_flat_c",
        ) and (
            recipe.moment_method != "merge"
            or recipe.input_direct_levels != 2
            or recipe.output_direct_levels != 2
            or recipe.output_tile_sites != 32
            or not recipe.native_autograd
            or not recipe.native_entry
        ):
            raise ValueError(
                "owner response coefficients require merge, cutoffs2, tile32 and native entry"
            )

        if recipe.schedule == "block_local_tile_moments" and (
            recipe.moment_method != "merge"
            or recipe.input_direct_levels != 2
            or recipe.output_direct_levels != 2
            or recipe.output_tile_sites != 32
            or not recipe.native_autograd
            or not recipe.native_entry
        ):
            raise ValueError(
                "local tile moments require merge, direct levels2, tiles32 and native checked entry"
            )

    def _allows_large_cohort(self, context, recipe):
        # Admission is Algorithm-specific; new research Algorithms must not
        # broaden the old public/native recipe simply by reusing its kernels.
        return recipe.schedule in (
            "global_owner_window_fp32_geometry_sort32",
            "global_owner_window_fp32_geometry_sort32_flat_c",
            "global_batched_cached_active_moments_grad4_native_rectangular2048",
        )

    def supports(self, context, recipe):
        try:
            self.validate_recipe(recipe)
        except (ValueError, TypeError) as error:
            return SupportResult((str(error),))
        if not isinstance(context, LinearContext):
            return SupportResult(("requires a LinearContext",))
        try:
            plan = hierarchy_from_operator(context.operator)
            zi = (
                plan.input.active_nodes(recipe.input_direct_levels)
                * plan.input.basis_count
            )
            co = (
                plan.output.active_nodes(recipe.output_direct_levels)
                * plan.output.basis_count
            )
        except (ValueError, TypeError) as error:
            return SupportResult((str(error),))
        reasons = []
        parameterization = context.operator.kernel.parameterization
        if type(parameterization) is RationalRadiusSpec and (
            recipe.schedule != "global_batched_cached_active_moments_grad4_native"
            or not recipe.native_entry
        ):
            reasons.append("rational radius CUDA requires GLOBAL_ACTIVE_GRAD4_NATIVE")
        if (
            plan.input.polar is not None
            and len(plan.input.polar) != 9
            and recipe.schedule
            not in (
                "global_batched_cached_active_moments_grad4_native",
                "global_batched_cached_active_moments_grad4_native_rectangular2048",
            )
        ):
            reasons.append(
                "opt-in envelopes currently require native active-moment schedules"
            )
        scalable = recipe.schedule in (
            "global_owner_window_fp32_geometry_sort32",
            "global_owner_window_fp32_geometry_sort32_flat_c",
        )
        if (
            max(plan.input.site_count, plan.output.site_count) > 1024
            or context.atom_count > 65536
        ) and not self._allows_large_cohort(context, recipe):
            reasons.append(
                "large radius cohorts require the FP32 geometry sort32 routes"
            )
        if (
            recipe.schedule
            == "global_batched_cached_active_moments_grad4_native_rectangular2048"
            and (
                context.atom_count
                != {
                    (512, 2048): 8192,
                    (2048, 512): 8192,
                    (128, 2048): 4096,
                    (2048, 128): 4096,
                }.get((plan.input.site_count, plan.output.site_count))
                or context.m > 256
                or context.dtype != torch.float32
                or any(
                    axis.polar is None
                    or axis.modes != 8
                    or axis.base_tile_sites != 1
                    or axis.merge_factor != 2
                    or axis.spacing != 1
                    or axis.polar[0] > 1
                    or axis.polar[5] < 0.5
                    or axis.polar[7] > 50
                    for axis in (plan.input, plan.output)
                )
            )
        ):
            reasons.append(
                "rectangular2048 requires 512x2048/2048x512 A8192 or 128x2048/2048x128 A4096, M<=256, FP32, Polar M8/base1/merge2/spacing1 and radius[.5,50]"
            )
        if recipe.schedule in (
            "global_owner_response_coefficients",
            "global_owner_response_derivatives",
            "global_owner_compact_partials",
            "global_owner_compact_keyed",
            "global_owner_compact_fused",
            "global_owner_window17",
            "global_owner_window_fold",
            "global_owner_window_recompute",
            "global_owner_window_fp32",
            "global_owner_window_fp32_geometry",
            "global_owner_window_fp32_geometry_sort32",
            "global_owner_window_fp32_geometry_sort32_flat_c",
        ) and (
            context.m > 4
            or plan.input != plan.output
            or any(
                axis.site_count
                not in ((1024, 2048, 4096, 8192, 16384) if scalable else (1024,))
                or axis.polar is None
                or axis.modes != 8
                or axis.base_tile_sites != 1
                or axis.merge_factor != 2
                for axis in (plan.input, plan.output)
            )
        ):
            reasons.append(
                "owner response coefficients require identical power-of-two N1024..16384 Polar M8 base1 merge2 axes and B<=4"
            )
        if recipe.schedule in (
            "global_owner_window_fp32",
            "global_owner_window_fp32_geometry",
            "global_owner_window_fp32_geometry_sort32",
            "global_owner_window_fp32_geometry_sort32_flat_c",
        ) and (
            context.dtype != torch.float32
            or any(
                axis.spacing != 1
                or axis.polar is None
                or axis.polar[0] > 1
                or axis.polar[5] < 0.5
                or axis.polar[7] > 50
                for axis in (plan.input, plan.output)
            )
        ):
            reasons.append(
                "FP32 body requires FP32, spacing1, amplitude<=1 and radius bounds[.5,50]"
            )
        if context.device.type != "cuda":
            reasons.append("requires a CUDA device")
        if context.dtype not in (torch.float32, torch.float64) or (
            context.resolved_parameter_dtype != context.dtype
        ):
            reasons.append("requires matching float32 or float64 input and parameter dtypes")
        if context.atom_count > MAX_ATOMS or context.parameter_dim != 4:
            reasons.append(f"requires at most {MAX_ATOMS} four-column radius atoms")
        work = max(
            plan.input.node_count * plan.input.basis_count,
            plan.output.node_count * plan.output.basis_count,
            context.atom_count,
        )
        if context.m * work > 2**31 - 128:
            reasons.append("exceeds native 32-bit work-index limit")
        if recipe.schedule in (
            "block_local",
            "block_local_parallel",
            "block_local_cached_parallel",
            "block_local_batched_cached_parallel",
            "block_local_tile_moments",
        ):
            if (
                max(plan.input.site_count, plan.output.site_count) > SHARED_MAX_SITES
                or context.atom_count > SHARED_MAX_ATOMS
            ):
                reasons.append(
                    "shared radius schedules require at most 128 sites and 4096 atoms"
                )
            if (
                recipe.schedule != "block_local_tile_moments"
                and 8 * (context.atom_count + max(zi, co)) > 48 * 1024
            ):
                reasons.append("block-local shared storage exceeds 48 KiB")
            if context.m > 65535:
                reasons.append("block-local batch grid exceeds 65535")
            if recipe.schedule == "block_local_cached_parallel":
                for axis, start in (
                    (plan.input, recipe.input_direct_levels),
                    (plan.output, recipe.output_direct_levels),
                ):
                    elements = axis.active_nodes(start) * axis.basis_count
                    minimum = 8 * elements + 32 * ((axis.modes + 3) * 8 + 4)
                    if elements:
                        minimum += axis.basis_count * 33 * 8
                    if minimum > 48 * 1024:
                        reasons.append(
                            "coefficient cache shared storage exceeds 48 KiB"
                        )
                        break
        if recipe.schedule in (
            "block_local_batched_cached_parallel",
            "block_local_tile_moments",
            "global_batched_cached",
            "global_batched_cached_response4",
            "global_batched_cached_response4_grad4",
            "global_batched_cached_active_moments",
            "global_batched_cached_active_moments_grad4",
            "global_batched_cached_active_moments_grad4_native",
            "global_batched_cached_active_moments_grad4_native_rectangular2048",
        ):
            from .expansion_layout import batched_coefficient_layout

            if recipe.schedule.startswith("global_") and context.m > 65535:
                reasons.append("batched expansion batch exceeds 65535")
            try:
                for axis, start in (
                    (plan.input, recipe.input_direct_levels),
                    (plan.output, recipe.output_direct_levels),
                ):
                    batched_coefficient_layout(axis, start, recipe.output_tile_sites)
            except ValueError as error:
                reasons.append(str(error))

        if recipe.schedule == "block_local_tile_moments" and (
            context.m > 32
            or any(
                axis.site_count != 128
                or axis.polar is None
                or axis.modes != 8
                or axis.base_tile_sites != 1
                or axis.merge_factor != 2
                for axis in (plan.input, plan.output)
            )
        ):
            reasons.append(
                "local tile moments require N128 Polar M8 base1 merge2 and B<=32"
            )

        if context.execution_mode != "eager" or context.precision.autocast:
            reasons.append("requires eager execution without autocast")
        if context.workspace_limit_bytes is not None:
            reasons.append("workspace limits require a verified allocation bound")
        if context.deterministic:
            reasons.append("deterministic reductions have not been qualified")
        return SupportResult(tuple(reasons))

    def workspace_bound(self, context, recipe):
        # The executor's complete allocation lifetime has no proven bound yet.
        return None

    def prepare(self, state):
        from torchcst.atoms._native_read_lease import prepare

        prepare()
        state.invalidate()
        operator = state.binding.execution_declaration()
        state.layout = hierarchy_from_operator(operator)
        spec = operator.kernel.parameterization
        if type(spec) is RationalRadiusSpec:
            parameters = state.binding.execution_parameters()
            state.buffers["rational_radius_constants"] = parameters.new_tensor(
                (
                    spec.radius_min,
                    spec.radius_birth,
                    spec.radius_max,
                    spec.amplitude_max,
                ),
                dtype=torch.float64,
            ).unbind()
        state.mark_current()

    def execute(self, state, inputs):
        x, parameters, _, _ = linear_execution(state, inputs)
        from .executor import checked_radius_linear, radius_linear

        constants = state.buffers.get("rational_radius_constants")
        if constants is not None:
            from torchcst._backends.torch.parameterizations.rational_radius import (
                physical_parameters,
            )

            parameters = physical_parameters(parameters, *constants)

        # Only immutable geometry is cached; routing follows current radius values.
        # Initialization remains on the CPU reference before the module moves to CUDA.
        execute = checked_radius_linear if state.recipe.native_entry else radius_linear
        return execute(
            state.layout,
            x,
            parameters,
            recipe=state.recipe,
        )

    def prepare_execution_program(self, dispatcher, cached, inputs, *, plan=None):
        from .prepared import prepare_program

        return prepare_program(dispatcher, cached, inputs, plan=plan)


_seal_functions(globals())
