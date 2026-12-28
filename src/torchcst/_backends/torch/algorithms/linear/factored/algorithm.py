"""Registered Torch implementation with operation-owned validation."""

from dataclasses import dataclass

import torch

from torchcst._backends.algorithm import Algorithm
from torchcst._backends.schema import DefaultRecipe, SupportResult
from torchcst.kernels.parameterizations import SplitFourierSpec
from torchcst.operators.context import LinearContext
from torchcst.operators.execution import (
    LinearInputs,
    linear_execution,
    validate_live_operator,
)


@dataclass(frozen=True)
class FactoredAlgorithm(Algorithm[DefaultRecipe]):
    id: str = "torch_factored"
    revision: str = "v1"
    operation_id: str = "linear"
    semantics_id: str = "kernel-atom-sum-v1"
    recipe_type: type = DefaultRecipe

    input_type: type = LinearInputs

    def validate_recipe(self, recipe):
        if type(recipe) is not DefaultRecipe:
            raise ValueError("reference Algorithm has no tunable recipe")

    def supports(self, context, recipe):
        if not isinstance(context, LinearContext):
            return SupportResult(("requires a LinearContext",))
        if context.resolved_parameter_dtype != context.dtype:
            return SupportResult(("requires matching input and parameter dtypes",))
        op = context.operator
        kernel = op.kernel
        while kernel.composition == "amplitude":
            kernel = kernel.inner
        if kernel.revision in (7, 8) and context.device.type != "cpu":
            return SupportResult(("radius cell-mass reference currently requires CPU",))
        if kernel.revision in (7, 8) and context.dtype not in (
            torch.float32,
            torch.float64,
        ):
            return SupportResult(("radius reference requires float32 or float64",))
        if len(op.charts) != 2 or kernel.composition != "separable":
            return SupportResult(
                ("requires a separable kernel on input/output charts",)
            )
        return SupportResult()

    def workspace_bound(self, context, recipe):
        return None

    def validate_inputs(self, state, inputs):
        super().validate_inputs(state, inputs)
        validate_live_operator(state, inputs)

    def execute(self, state, inputs):
        x, parameters, operator, site = linear_execution(state, inputs)
        from torchcst._backends.torch.operators.dispatch import factored

        if site.execution_declaration() != operator:
            raise ValueError("site configuration differs from Algorithm inputs")
        return factored(site, x, parameters)

    def matches(self, context, recipe):
        if not self.supports(context, recipe).supported:
            return False
        op = context.operator
        if type(op.kernel.parameterization) is SplitFourierSpec:
            return True
        return (
            context.atom_count * (op.in_features + op.out_features)
            <= op.in_features * op.out_features
        )
