"""Linear invocation metadata and validation, independent of Algorithm selection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache

import torch

from torchcst._backends.schema import (
    DeviceInfo,
    PrecisionPolicy,
    RequiredGrads,
)
from torchcst.operators import spec as operators


@dataclass(frozen=True)
class LinearContext:
    operator: operators.OperatorSpec
    input_shape: tuple[int, ...]
    input_strides: tuple[int, ...]
    dtype: torch.dtype
    atom_count: int
    device: DeviceInfo
    parameter_dim: int
    required_grads: RequiredGrads = field(default_factory=RequiredGrads)
    execution_mode: str = "eager"
    deterministic: bool = False
    precision: PrecisionPolicy = field(default_factory=PrecisionPolicy)
    workspace_limit_bytes: int | None = None
    parameter_dtype: torch.dtype | None = None

    def __post_init__(self):
        if not isinstance(self.operator, operators.OperatorSpec):
            raise TypeError("operator must be a common OperatorSpec")
        if type(self.input_shape) is not tuple or type(self.input_strides) is not tuple:
            raise TypeError("shape and strides must be immutable tuples")
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        if self.parameter_dtype is not None and not isinstance(
            self.parameter_dtype, torch.dtype
        ):
            raise TypeError("parameter_dtype must be a torch.dtype or None")
        if (
            not isinstance(self.device, DeviceInfo)
            or not isinstance(self.required_grads, RequiredGrads)
            or not isinstance(self.precision, PrecisionPolicy)
        ):
            raise TypeError("context requires typed device/gradient/precision metadata")
        if type(self.deterministic) is not bool:
            raise ValueError("deterministic must be bool")
        if type(self.parameter_dim) is not int or self.parameter_dim <= 0:
            raise ValueError("parameter dimension must be positive")
        if not self.input_shape or self.input_shape[-1] != self.operator.in_features:
            raise ValueError("input feature dimension differs from operator")
        if any(type(n) is not int or n < 0 for n in self.input_shape):
            raise ValueError("input shape must contain nonnegative integers")
        if len(self.input_strides) != len(self.input_shape) or any(
            type(s) is not int or s < 0 for s in self.input_strides
        ):
            raise ValueError("input strides must match shape")
        if type(self.atom_count) is not int or self.atom_count < 0:
            raise ValueError("atom count must be nonnegative")
        if self.execution_mode not in ("eager", "cuda_graph"):
            raise ValueError("unknown execution mode")
        if self.workspace_limit_bytes is not None and (
            type(self.workspace_limit_bytes) is not int
            or self.workspace_limit_bytes < 0
        ):
            raise ValueError("workspace limit must be nonnegative or None")

    @property
    def operation_id(self):
        return self.operator.operation_id

    @property
    def resolved_parameter_dtype(self) -> torch.dtype:
        """Parameter dtype, defaulting to activation dtype when unspecified."""
        return self.dtype if self.parameter_dtype is None else self.parameter_dtype

    @property
    def m(self):
        return math.prod(self.input_shape[:-1])


@cache
def _cuda_device(index):
    prop = torch.cuda.get_device_properties(index)
    return DeviceInfo(
        "cuda", index, prop.name, (prop.major, prop.minor), prop.multi_processor_count
    )


def compatible_linear_dtypes(
    input_dtype: torch.dtype, parameter_dtype: torch.dtype
) -> bool:
    """Allow matching dtypes, or native bfloat16 activations with float32 parameters."""
    return input_dtype == parameter_dtype or (
        input_dtype == torch.bfloat16 and parameter_dtype == torch.float32
    )


def context_from_metadata(
    operator,
    *,
    input_shape,
    input_strides,
    dtype,
    atom_count,
    parameter_dim,
    device,
    required_grads=None,
    workspace_limit_bytes=None,
    parameter_dtype=None,
):
    cuda = device.type == "cuda"
    info = _cuda_device(device.index) if cuda else DeviceInfo(device.type, device.index)
    return LinearContext(
        operator=operator,
        input_shape=input_shape,
        input_strides=input_strides,
        dtype=dtype,
        atom_count=atom_count,
        parameter_dim=parameter_dim,
        device=info,
        required_grads=RequiredGrads() if required_grads is None else required_grads,
        execution_mode="cuda_graph"
        if cuda and torch.cuda.is_current_stream_capturing()
        else "eager",
        deterministic=torch.are_deterministic_algorithms_enabled(),
        precision=PrecisionPolicy(
            autocast=torch.is_autocast_enabled(),
            allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        )
        if cuda
        else PrecisionPolicy(),
        workspace_limit_bytes=workspace_limit_bytes,
        parameter_dtype=(
            None
            if parameter_dtype is None or parameter_dtype == dtype
            else parameter_dtype
        ),
    )


def context_from_tensors(
    operator, x, parameters, *, workspace_limit_bytes=None, cache_owner=None
):
    """Read fresh input metadata; optionally intern a binding's immutable Context.

    The caller must refresh its live declaration before entering. A cache hit
    skips Context construction/metadata validation, never input validation or
    the declaration guard. Only metadata is retained, not invocation tensors.
    """
    if x.device != parameters.device or not compatible_linear_dtypes(
        x.dtype, parameters.dtype
    ):
        raise ValueError(
            "input and parameters must have the same device and compatible dtypes"
        )
    if parameters.ndim != 2 or parameters.shape[1] <= 0:
        raise ValueError("parameters must have shape [atoms, D] with D > 0")
    namespace = None if cache_owner is None else cache_owner.__dict__
    validated = None if namespace is None else namespace.get("_execution_declaration")
    cacheable = (
        validated is not None
        and validated[0] is not None
        and validated[1] is operator
        and type(x) in (torch.Tensor, torch.nn.Parameter)
        and type(parameters) in (torch.Tensor, torch.nn.Parameter)
        and (workspace_limit_bytes is None or type(workspace_limit_bytes) is int)
        and all(type(n) is int for n in (*x.shape, *x.stride(), *parameters.shape))
    )
    if cacheable:
        cuda = x.device.type == "cuda"
        # These flags remain live even when tensor shape and declaration match.
        key = (
            tuple(x.shape),
            tuple(x.stride()),
            x.dtype,
            parameters.dtype,
            x.device,
            tuple(parameters.shape),
            torch.is_grad_enabled() and x.requires_grad,
            torch.is_grad_enabled() and parameters.requires_grad,
            cuda and torch.cuda.is_current_stream_capturing(),
            torch.are_deterministic_algorithms_enabled(),
            cuda and torch.is_autocast_enabled(),
            cuda and torch.backends.cuda.matmul.allow_tf32,
            workspace_limit_bytes,
        )
        cached = namespace.get("_linear_context_cache")
        if cached is not None and cached[0] is validated and cached[1] == key:
            return cached[2]
    elif namespace is not None:
        namespace.pop("_linear_context_cache", None)
    context = context_from_metadata(
        operator,
        input_shape=tuple(x.shape),
        input_strides=tuple(x.stride()),
        dtype=x.dtype,
        parameter_dtype=parameters.dtype,
        atom_count=len(parameters),
        parameter_dim=parameters.shape[1],
        device=x.device,
        required_grads=RequiredGrads(
            torch.is_grad_enabled() and x.requires_grad,
            torch.is_grad_enabled() and parameters.requires_grad,
        ),
        workspace_limit_bytes=workspace_limit_bytes,
    )
    if cacheable:
        namespace["_linear_context_cache"] = (validated, key, context)
    return context


# Optional prepared execution may specialize only these original definitions.
from torchcst._builtin_callbacks import seal_functions as _seal_functions

_seal_functions(globals())
