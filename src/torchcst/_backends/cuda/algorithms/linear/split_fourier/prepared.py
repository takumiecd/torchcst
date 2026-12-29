"""Binding-owned eager and torch.compile fast path for Split Fourier CUDA Plans.

Bypasses repeated per-call Dispatcher / LinearInputs / placement_signature
overhead while strictly preserving AtomState placement read leases, dynamic
precision/autocast/deterministic contracts, and fullgraph torch.compile tracing
into ``torch.ops.torchcst.split_fourier_packed_fwd``.
"""

from __future__ import annotations

import torch

_HAS_COMPILER_IS_COMPILING = hasattr(
    getattr(torch, "compiler", None), "is_compiling"
)
_BINDING_FORBIDDEN_OVERRIDES = (
    "forward",
    "in_features",
    "out_features",
    "validate_inputs",
    "build_context",
    "execution_parameters",
    "execution_declaration",
    "cst_charts",
    "state_signature",
    "prepared_dispatch_signature",
    "atoms",
    "atom_state",
    "kernel",
    "input_chart",
    "output_chart",
    "chart",
    "input_type",
)
_ATOM_STATE_FORBIDDEN_OVERRIDES = (
    "parameters_for_execution",
    "protect_tensor",
    "guard_result",
)


class PreparedSplitFourierLinear:
    """Fast binding-owned execution program for Split Fourier CUDA Linear."""

    __slots__ = (
        "_binding",
        "_dispatcher",
        "_cached",
        "_state",
        "_algorithm",
        "_recipe",
        "_binding_selector",
        "_dispatcher_selector",
        "_registry",
        "_atom_state",
        "_atoms",
        "_param",
        "_param_shape",
        "_layout_version",
        "_device",
        "_output_chart",
        "_input_chart",
        "_kernel",
        "_fixed_cache",
        "_fixed_signature",
        "_fixed_roots",
        "_out_features",
        "_in_features",
        "_mode",
        "_precision",
        "_retain_weight",
        "_is_exact",
        "_is_nufft_weight",
        "_allowed_input_dtypes",
        "_check_autocast",
        "_check_tf32",
        "_execute_fn",
        "_resolve_exact_mode",
        "_linear_inputs_type",
    )

    def __init__(
        self,
        *,
        binding,
        dispatcher,
        cached,
        state,
        algorithm,
        recipe,
        binding_selector,
        output_chart,
        input_chart,
        kernel,
        fixed_cache,
        fixed_signature,
        out_features: int,
        in_features: int,
        is_exact: bool,
        execute_fn,
        resolve_exact_mode,
        linear_inputs_type,
    ) -> None:
        self._binding = binding
        self._dispatcher = dispatcher
        self._cached = cached
        self._state = state
        self._algorithm = algorithm
        self._recipe = recipe
        self._binding_selector = binding_selector
        self._dispatcher_selector = dispatcher.selector
        self._registry = dispatcher.registry
        self._atom_state = binding.atom_state
        self._atoms = binding.atoms
        self._param = binding.atoms.p
        self._param_shape = tuple(self._param.shape)
        self._layout_version = self._atom_state.layout_version
        self._device = self._param.device
        self._output_chart = output_chart
        self._input_chart = input_chart
        self._kernel = kernel
        self._fixed_cache = fixed_cache
        self._fixed_signature = fixed_signature
        self._fixed_roots = (output_chart, input_chart, kernel)
        self._out_features = out_features
        self._in_features = in_features
        self._mode = recipe.mode
        self._precision = recipe.precision
        self._retain_weight = recipe.retain_weight
        self._is_exact = is_exact
        self._is_nufft_weight = (not is_exact) and (recipe.mode != "nufft")
        self._allowed_input_dtypes = (
            (torch.float32, torch.bfloat16)
            if recipe.precision in ("bf16", "fp8")
            else (torch.float32,)
        )
        self._check_autocast = recipe.precision in ("fp32_exact", "tf32")
        self._check_tf32 = recipe.precision == "fp32_exact"
        self._execute_fn = execute_fn
        self._resolve_exact_mode = resolve_exact_mode
        self._linear_inputs_type = linear_inputs_type

    def _precision_ok(self) -> bool:
        if self._check_autocast and torch.is_autocast_enabled():
            return False
        if self._check_tf32 and torch.backends.cuda.matmul.allow_tf32:
            return False
        return True

    def _eager_guard_ok(self, binding) -> bool:
        if binding is not self._binding:
            return False
        if (
            torch._C._is_torch_function_mode_enabled()
            or torch._C._len_torch_dispatch_stack()
            or torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad._current_level != -1
            or torch._C._get_tracing_state() is not None
            or torch.are_deterministic_algorithms_enabled()
        ):
            return False
        if not self._precision_ok():
            return False
        ns = binding.__dict__
        if (
            ns.get("_prepared_dispatch") is not self._cached
            or ns.get("selector") is not self._binding_selector
        ):
            return False
        modules = binding._modules
        if (
            modules.get("atom_state") is not self._atom_state
            or modules.get("output_chart") is not self._output_chart
            or modules.get("input_chart") is not self._input_chart
            or modules.get("kernel") is not self._kernel
        ):
            return False
        owner = self._atom_state
        if (
            not owner._usable
            or owner.layout_version != self._layout_version
            or owner._modules.get("atoms") is not self._atoms
        ):
            return False
        p = self._atoms._parameters.get("p")
        if (
            p is not self._param
            or p.device != self._device
            or p.dtype is not torch.float32
            or tuple(p.shape) != self._param_shape
            or not p.is_contiguous()
        ):
            return False
        fixed_cache = self._fixed_cache
        if fixed_cache is not None and fixed_cache.guard is not None:
            if fixed_cache.current(self._fixed_roots) is not self._fixed_signature:
                return False
        state = self._state
        if (
            state.binding is not binding
            or state.algorithm is not self._algorithm
            or state.recipe != self._recipe
            or state.source_layout_version != self._layout_version
        ):
            return False
        return True

    def _resolve_mode(self, batch: int) -> str:
        if not self._is_exact:
            return self._mode
        return self._resolve_exact_mode(
            self._out_features, self._in_features, batch, self._recipe, None
        )

    def _execute_flat(self, flat: torch.Tensor) -> torch.Tensor:
        parameters = self._atom_state.parameters_for_execution()
        mode = self._resolve_mode(flat.shape[0])
        out = self._execute_fn(
            x=flat,
            parameters=parameters,
            out_features=self._out_features,
            in_features=self._in_features,
            mode=mode,
            precision=self._precision,
            retain_weight=self._retain_weight if mode != "matrix_free" else False,
        )
        out = self._atom_state.guard_result(out)
        stats = self._binding.__dict__.get("_prepared_dispatch_stats")
        if stats is not None:
            stats["hits"] += 1
        return out

    def run(self, dispatcher, binding, inputs, *, plan=None):
        """Dispatcher.run fast entry point for already-flat 2D LinearInputs."""
        if (
            plan is not None
            or dispatcher.selector is not self._dispatcher_selector
            or dispatcher.registry is not self._registry
            or type(inputs) is not self._linear_inputs_type
        ):
            return None
        x = inputs.x
        if (
            type(x) is not torch.Tensor
            or x.ndim != 2
            or x.shape[1] != self._in_features
            or x.shape[0] == 0
            or (self._is_nufft_weight and x.shape[0] > 2147483647)
            or x.device != self._device
            or x.dtype not in self._allowed_input_dtypes
            or not x.is_contiguous()
        ):
            return None
        if not self._eager_guard_ok(binding):
            return None
        return self._execute_flat(x)

    def forward(self, binding, value: torch.Tensor):
        """CSTLinear.forward fast entry point supporting 2D/N-D eager, Graph & compile."""
        if _HAS_COMPILER_IS_COMPILING and torch.compiler.is_compiling():
            if (
                binding is not self._binding
                or binding.__dict__.get("selector") is not self._binding_selector
                or binding._modules.get("output_chart") is not self._output_chart
                or binding._modules.get("input_chart") is not self._input_chart
                or binding._modules.get("kernel") is not self._kernel
                or value.ndim < 1
                or value.shape[-1] != self._in_features
                or value.device != self._device
                or value.dtype not in self._allowed_input_dtypes
                or not self._precision_ok()
                or torch.are_deterministic_algorithms_enabled()
            ):
                return None
            p = binding.atoms.p
            if (
                p.device != self._device
                or p.dtype is not torch.float32
                or p.ndim != 2
                or p.shape[1] != 5
                or p.shape[0] == 0
            ):
                return None
            flat = (
                value
                if (value.ndim == 2 and value.is_contiguous())
                else value.reshape(-1, self._in_features).contiguous()
            )
            batch = flat.shape[0]
            if batch == 0 or (self._is_nufft_weight and batch > 2147483647):
                return None
            mode = self._resolve_mode(batch)
            out = self._execute_fn(
                x=flat,
                parameters=p,
                out_features=self._out_features,
                in_features=self._in_features,
                mode=mode,
                precision=self._precision,
                retain_weight=self._retain_weight if mode != "matrix_free" else False,
            )
            return out if value.ndim == 2 else out.reshape(*value.shape[:-1], self._out_features)

        if (
            type(value) is not torch.Tensor
            or value.ndim < 1
            or value.shape[-1] != self._in_features
            or value.device != self._device
            or value.dtype not in self._allowed_input_dtypes
        ):
            return None
        if not self._eager_guard_ok(binding):
            return None
        flat = (
            value
            if (value.ndim == 2 and value.is_contiguous())
            else value.reshape(-1, self._in_features).contiguous()
        )
        batch = flat.shape[0]
        if batch == 0 or (self._is_nufft_weight and batch > 2147483647):
            return None
        out = self._execute_flat(flat)
        return (
            out if value.ndim == 2 else out.reshape(*value.shape[:-1], self._out_features)
        )


def prepare_program(dispatcher, cached, inputs, *, plan=None):
    """Build a binding-owned fast program for validated Split Fourier CUDA Plans."""
    from torchcst._backends.dispatch.prepared import PreparedDispatch
    from torchcst._backends.dispatch.runtime import Dispatcher
    from torchcst._backends.dispatch.select import FixedSelector, OrderedSelector
    from torchcst._backends.registry import Registry
    from torchcst._backends.state import AlgorithmState
    from torchcst.atoms import Atoms
    from torchcst.atoms.state import AtomState
    from torchcst.nn.linear import CSTLinear
    from torchcst.operators import metadata
    from torchcst.operators.execution import LinearInputs

    from .algorithm import (
        SplitFourierCudaAlgorithm,
        SplitFourierNufftAlgorithm,
        resolve_exact_mode,
    )
    from .executor import execute_split_fourier_cuda

    if (
        plan is not None
        or type(cached) is not PreparedDispatch
        or type(cached.state) is not AlgorithmState
        or type(dispatcher) is not Dispatcher
        or not isinstance(dispatcher.registry, Registry)
        or type(inputs) is not LinearInputs
    ):
        return None

    state = cached.state
    binding = state.binding
    algorithm = cached.algorithm
    if (
        type(binding) is not CSTLinear
        or not isinstance(
            algorithm, (SplitFourierCudaAlgorithm, SplitFourierNufftAlgorithm)
        )
        or not state.is_current()
        or state.context is None
        or state.context.workspace_limit_bytes is not None
    ):
        return None

    selector = dispatcher.selector
    if type(selector) is FixedSelector:
        if selector.fallback_plan is not None or selector._plan != cached.decision.plan:
            return None
    elif type(selector) is OrderedSelector:
        if (
            selector.preferred is not None
            or not selector.plans
            or selector.plans[0] != cached.decision.plan
        ):
            return None
    else:
        return None

    if (
        any(name in binding.__dict__ for name in _BINDING_FORBIDDEN_OVERRIDES)
        or hasattr(binding, "state_signature")
        or "chart" in binding._modules
        or not metadata._standard_walk(binding)
    ):
        return None

    atom_state = binding.atom_state
    if (
        type(atom_state) is not AtomState
        or any(name in atom_state.__dict__ for name in _ATOM_STATE_FORBIDDEN_OVERRIDES)
        or type(atom_state.atoms) is not Atoms
        or type(atom_state.atoms.p) is not torch.nn.Parameter
        or atom_state.atoms.p.ndim != 2
        or atom_state.atoms.p.shape[0] == 0
        or atom_state.atoms.p.shape[1] != 5
        or atom_state.atoms.p.dtype is not torch.float32
        or not atom_state.atoms.p.is_contiguous()
    ):
        return None

    output_chart = binding._modules.get("output_chart")
    input_chart = binding._modules.get("input_chart")
    kernel = binding._modules.get("kernel")
    if output_chart is None or input_chart is None or kernel is None:
        return None

    operator = binding.execution_declaration()
    decl_entry = binding.__dict__.get("_execution_declaration")
    fixed_signature = (
        decl_entry[0]
        if (isinstance(decl_entry, tuple) and len(decl_entry) >= 1)
        else None
    )
    raw_cache = kernel.__dict__.get("_fixed_signature_cache")
    fixed_cache = (
        raw_cache
        if (
            type(raw_cache) is metadata._FixedSignatureCache
            and fixed_signature is not None
        )
        else None
    )

    return PreparedSplitFourierLinear(
        binding=binding,
        dispatcher=dispatcher,
        cached=cached,
        state=state,
        algorithm=algorithm,
        recipe=state.recipe,
        binding_selector=binding.__dict__.get("selector"),
        output_chart=output_chart,
        input_chart=input_chart,
        kernel=kernel,
        fixed_cache=fixed_cache,
        fixed_signature=fixed_signature,
        out_features=operator.out_features,
        in_features=operator.in_features,
        is_exact=isinstance(algorithm, SplitFourierCudaAlgorithm),
        execute_fn=execute_split_fourier_cuda,
        resolve_exact_mode=resolve_exact_mode,
        linear_inputs_type=LinearInputs,
    )
