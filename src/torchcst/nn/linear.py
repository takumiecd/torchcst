"""A fixed-shape sum of kernel-defined operator atoms."""

from __future__ import annotations

from functools import cache

import torch
from torch import Tensor, nn

from torchcst._backends.catalog import get_registry
from torchcst._backends.dispatch import (
    Dispatcher,
    OrderedSelector,
    Selector,
)
from torchcst._builtin_callbacks import seal_functions as _seal_functions
from torchcst._derivatives import AtomDerivatives, AutogradFrameGeometry
from torchcst.atoms import Atoms
from torchcst.charts import ChartSpec, ChartState, compile_chart
from torchcst.kernels import AtomInit, KernelSpec
from torchcst.kernels.options import KernelOptions
from torchcst.kernels.state import KernelState
from torchcst.operators import Operator
from torchcst.operators.context import context_from_tensors
from torchcst.operators.execution import LinearInputs, validate_linear_inputs

from .module import CSTModule, RepulsionKind


@cache
def _default_selector():
    from torchcst._backends.cuda.algorithms.linear.normalized_euclidean_strip.plans import (
        FULL,
    )
    from torchcst._backends.dispatch.exact import bundled_rational_wide_selector
    from torchcst._backends.torch.algorithms.linear.plans import (
        TORCH_FACTORED_LINEAR,
        TORCH_MATERIALIZED_LINEAR,
        TORCH_NORMALIZED_RADIAL_LINEAR,
    )

    registry = get_registry()
    return OrderedSelector(
        (
            FULL,
            TORCH_NORMALIZED_RADIAL_LINEAR,
            TORCH_FACTORED_LINEAR,
            TORCH_MATERIALIZED_LINEAR,
        ),
        registry=registry,
        revision="linear-bootstrap-v2",
        preferred=bundled_rational_wide_selector(registry),
    )


class CSTLinear(CSTModule):
    r"""Represent a linear map as ``sum(kernel(p[a]))``."""

    def __init__(
        self,
        output_chart: ChartSpec
        | ChartState
        | tuple[ChartSpec | ChartState, ...]
        | None = None,
        input_chart: ChartSpec | ChartState | None = None,
        *,
        charts: tuple[ChartSpec | ChartState, ...]
        | ChartSpec
        | ChartState
        | None = None,
        chart: ChartSpec | ChartState | None = None,
        atoms: int | Tensor | Atoms,
        kernel: KernelSpec,
        kernel_options: KernelOptions | None = None,
        selector: Selector | None = None,
        atom_init: AtomInit = "balanced",
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        from torchcst._backends.torch.kernels import execution as _kernel

        super().__init__()
        if charts is not None:
            if output_chart is not None or input_chart is not None or chart is not None:
                raise ValueError(
                    "charts cannot be combined with output_chart, input_chart, or chart"
                )
            raw_charts = (
                (charts,) if isinstance(charts, (ChartSpec, ChartState)) else charts
            )
        elif chart is not None:
            if output_chart is not None or input_chart is not None:
                raise ValueError(
                    "chart cannot be combined with output_chart or input_chart"
                )
            raw_charts = (chart,)
        elif isinstance(output_chart, tuple):
            if input_chart is not None:
                raise ValueError("charts tuple cannot be combined with input_chart")
            raw_charts = output_chart
        elif output_chart is not None and input_chart is None:
            raw_charts = (output_chart,)
        elif output_chart is not None and input_chart is not None:
            raw_charts = (output_chart, input_chart)
        else:
            raise TypeError("charts must be ChartSpec or ChartState instances")
        if (
            not isinstance(raw_charts, tuple)
            or len(raw_charts) not in (1, 2)
            or not all(isinstance(c, (ChartSpec, ChartState)) for c in raw_charts)
        ):
            raise TypeError("charts must be ChartSpec or ChartState instances")
        compiled = tuple(
            compile_chart(c, device=device, dtype=dtype)
            if isinstance(c, ChartSpec)
            else c
            for c in raw_charts
        )
        single_chart = len(compiled) == 1
        if single_chart and (
            not hasattr(compiled[0], "shape") or len(compiled[0].shape) != 2
        ):
            raise ValueError("a single chart must describe an [out, in] operator")
        if isinstance(atoms, bool) or not isinstance(atoms, (int, Tensor, Atoms)):
            raise TypeError("atoms must be an integer, Tensor, Parameter or Atoms")
        if isinstance(atoms, int) and atoms < 1:
            raise ValueError("atoms must be positive")
        if selector is not None and not isinstance(selector, Selector):
            raise TypeError("selector must implement Selector")
        self.selector = selector
        if not isinstance(kernel, KernelSpec):
            raise TypeError("kernel must be a KernelSpec")
        if atom_init not in ("balanced", "uniform"):
            raise ValueError("atom_init must be 'balanced' or 'uniform'")
        if single_chart:
            self.chart = compiled[0]
        else:
            self.output_chart = compiled[0]
            self.input_chart = compiled[1]
        self.kernel = KernelState(kernel, options=kernel_options)
        kernel = self.kernel
        self.atom_init = atom_init

        reference = (
            atoms.p
            if isinstance(atoms, Atoms)
            else (atoms if isinstance(atoms, Tensor) else compiled[0].reference)
        )
        target_device = device or reference.device
        target_dtype = dtype or reference.dtype
        if not target_dtype.is_floating_point:
            raise TypeError("CSTLinear requires a floating-point dtype")
        self.to(device=target_device, dtype=target_dtype)

        charts = self.cst_charts()
        parameter_dim = _kernel.parameter_dim(kernel, *charts)
        if parameter_dim < 1:
            raise ValueError("kernel.parameter_dim must be positive")
        if isinstance(atoms, int):
            p = _kernel.initialize(kernel, *charts, atoms, mode=atom_init)
            atom_state = Atoms(p)
        elif isinstance(atoms, Atoms):
            atom_state = atoms
            p = atoms.p
        else:
            p = (
                atoms
                if isinstance(atoms, nn.Parameter)
                else atoms.to(device=charts[0].reference.device, dtype=target_dtype)
            )
            atom_state = Atoms(p)
        expected_shape = (atom_state.count, parameter_dim)
        if p.shape != expected_shape:
            raise ValueError(f"atom parameters must have shape {list(expected_shape)}")
        # A device alias such as "cuda" resolves to an indexed device after
        # .to(); compare against the actual chart device, not the alias.
        initialized_device = charts[0].reference.device
        if p.device != initialized_device or p.dtype != target_dtype:
            raise ValueError(
                "atom parameters must match the module device and dtype; convert shared parameters before binding"
            )
        self._bind_atoms(atom_state)
        # A plain view keeps existing Parameter/buffer ownership and state keys.
        self.__dict__["_operator"] = Operator(
            charts=self.cst_charts(), kernel=self.kernel, atoms=self.atoms
        )
        # Bind fixed metadata before Graph capture; parameters remain live.
        self.execution_declaration()

    @property
    def operator(self) -> Operator:
        """The live operator view; declaration snapshots remain explicit."""
        operator = self.__dict__["_operator"]
        charts = self.cst_charts()
        if (
            operator.kernel is not self.kernel
            or operator.atoms is not self.atoms
            or len(operator.charts) != len(charts)
            or any(a is not b for a, b in zip(operator.charts, charts))
        ):
            # Replacing configuration is an explicit boundary, not a per-step
            # scalar snapshot. Ordinary Tensor updates/conversions need no bind.
            operator = Operator(charts=charts, kernel=self.kernel, atoms=self.atoms)
            self.__dict__["_operator"] = operator
        return operator

    def declaration(self):
        """Snapshot the complete linear contract outside forward/Graph capture."""
        return self.operator.declaration()

    def _checkpoint_layout(self) -> dict[str, object]:
        layout = {
            "in_features": self.in_features,
            "out_features": self.out_features,
        }
        if hasattr(self, "chart"):
            layout["chart_mode"] = "single"
        return layout

    @property
    def in_features(self) -> int:
        return (
            self.chart.shape[1] if hasattr(self, "chart") else self.input_chart.features
        )

    @property
    def out_features(self) -> int:
        return (
            self.chart.shape[0]
            if hasattr(self, "chart")
            else self.output_chart.features
        )

    @property
    def atom_count(self) -> int:
        return self.atoms.count

    def materialized_atoms(self) -> Tensor:
        """Return the complete operator contribution of each atom."""

        return self._materialize_atoms(self.atoms.p)

    def _materialize_atoms(self, p: Tensor) -> Tensor:
        return self.operator.materialize_atoms(p)

    def cst_derivatives(self) -> AtomDerivatives:
        """Build the internal atom-structured derivative operator."""
        from torchcst._backends.torch.kernels import execution as _kernel

        if any(chart.trainable for chart in self.cst_charts()):
            raise ValueError("the first derivative engine supports frozen charts only")
        return AtomDerivatives(
            self.atoms,
            self._materialize_atoms,
            factor_atoms=(
                self._factor_atoms
                if _kernel.supports_factorization(self.kernel)
                else None
            ),
        )

    def _factor_atoms(self, p: Tensor) -> tuple[Tensor, Tensor]:
        from torchcst._backends.torch.kernels import execution as _kernel

        if not _kernel.supports_factorization(self.kernel):
            raise NotImplementedError(
                "single-chart kernels have no input/output factors"
            )
        return self.operator.factors(p)

    def cst_frame_geometry(self) -> AutogradFrameGeometry:
        """Build the optimizer-independent representation-frame geometry."""

        return AutogradFrameGeometry(self.cst_derivatives())

    def cst_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return the fixed-shape parameters owned by this CST site."""

        return (self.atoms.p,)

    @property
    def charts(self) -> tuple[ChartState, ...]:
        """Return the tuple of charts observed by this linear operator."""

        return self.cst_charts()

    def cst_charts(self) -> tuple[ChartState, ...]:
        """Return the chart or chart pair observed by this site."""

        return (
            (self.chart,)
            if hasattr(self, "chart")
            else (self.output_chart, self.input_chart)
        )

    def dense_weight(self) -> Tensor:
        """Materialize the canonical sum of complete kernel atoms."""

        return self.operator.weight()

    def repulsion_terms(
        self, *, kind: RepulsionKind = "cosine"
    ) -> tuple[Tensor, Tensor]:
        """Return ``(S, κ)`` for the atom-operator repulsion identity.

        ``S`` has the realized operator shape ``[out, in]``. ``κ`` is a scalar.
        Both are accumulated from the same materialized atoms, so the energy
        ``||S||_F^2 - κ`` equals the off-diagonal pair sum without an
        ``O(K^2)`` Gram matrix. ``kind="raw"`` uses the realized atoms;
        ``kind="cosine"`` uses Frobenius-normalized atoms; ``kind="abs"``
        uses the elementwise absolute atoms. Zero-norm atoms are omitted
        from the cosine sum. For ``abs``, ``κ`` matches raw.
        """

        if kind not in ("cosine", "raw", "abs"):
            raise ValueError("kind must be 'cosine', 'raw', or 'abs'")
        atoms = self.materialized_atoms()
        if kind == "cosine":
            norms = torch.linalg.vector_norm(atoms, dim=(1, 2), keepdim=True)
            scale = torch.where(norms > 0, norms.reciprocal(), torch.zeros_like(norms))
            atoms = atoms * scale
        elif kind == "abs":
            atoms = atoms.abs()
        summed = atoms.sum(dim=0)
        kappa = atoms.square().sum()
        return summed, kappa

    input_type = LinearInputs

    def execution_parameters(self):
        return self.atoms.p

    def validate_inputs(self, inputs):
        validate_linear_inputs(self, inputs)

    def build_context(self, inputs):
        return context_from_tensors(
            self.execution_declaration(), inputs.x, self.atoms.p, cache_owner=self
        )

    def _compile_plan(self):
        """Inspect selector for a static plan without invoking Dispatcher/data_ptr."""
        selector = self.selector
        if selector is None:
            return None
        plan = getattr(selector, "_plan", None)
        if plan is not None:
            return plan
        plans = getattr(selector, "_plans", None)
        if plans:
            return plans[0]
        return None

    def _forward_compiling(self, inputs: Tensor) -> Tensor:
        if inputs.ndim < 1 or inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input shape [..., {self.in_features}], "
                f"got {tuple(inputs.shape)}"
            )
        if not self.atom_state._usable:
            raise RuntimeError("AtomState is invalid after an interrupted relayout")
        _ = self.atom_state.layout_version

        flat = inputs.reshape(-1, self.in_features).contiguous()
        parameters = self.atoms.p
        if len(parameters) == 0 or len(flat) == 0:
            result = (
                flat.new_zeros((len(flat), self.out_features))
                + flat.reshape(-1)[:1].mul(0).sum()
                + parameters.reshape(-1)[:1].mul(0).sum().to(flat.dtype)
            )
            return result.reshape(*inputs.shape[:-1], self.out_features)

        from torchcst.kernels.parameterizations import SplitFourierSpec

        plan = self._compile_plan()
        p_c = parameters.contiguous()
        if (
            plan is not None
            and plan.algorithm_id in ("cuda_split_fourier", "cuda_split_fourier_nufft")
            and p_c.is_cuda
            and flat.is_cuda
            and p_c.dtype == torch.float32
            and flat.dtype in (torch.float32, torch.bfloat16)
            and type(self.kernel.spec.parameterization) is SplitFourierSpec
        ):
            recipe = plan.recipe
            no, ni = self.out_features, self.in_features
            cuda_eligible = False
            if plan.algorithm_id == "cuda_split_fourier" or recipe.mode == "nufft":
                cuda_eligible = no >= 8 and no % 4 == 0 and ni >= 8 and ni % 4 == 0
            elif recipe.mode in ("nufft_weight_compact", "nufft_weight_packed"):
                cuda_eligible = (
                    no >= 512 and no % 64 == 0 and ni >= 512 and ni % 64 == 0
                )
            else:
                cuda_eligible = no >= 16 and no % 8 == 0 and ni >= 16 and ni % 8 == 0

            if cuda_eligible:
                from torchcst._backends.cuda.algorithms.linear.split_fourier.algorithm import (
                    resolve_exact_mode,
                )
                from torchcst._backends.cuda.algorithms.linear.split_fourier.executor import (
                    execute_split_fourier_cuda,
                )

                if plan.algorithm_id == "cuda_split_fourier":
                    mode = resolve_exact_mode(no, ni, flat.shape[0], recipe, None)
                    retain_weight = (
                        recipe.retain_weight if mode != "matrix_free" else False
                    )
                else:
                    mode = recipe.mode
                    retain_weight = recipe.retain_weight
                result = execute_split_fourier_cuda(
                    x=flat,
                    parameters=p_c,
                    out_features=no,
                    in_features=ni,
                    mode=mode,
                    precision=recipe.precision,
                    retain_weight=retain_weight,
                )
                return result.reshape(*inputs.shape[:-1], self.out_features)

        if plan is not None and plan.algorithm_id == "torch_materialized":
            algorithm = "materialized"
        elif plan is not None and plan.algorithm_id == "torch_factored":
            algorithm = "factored"
        else:
            charts = self.cst_charts()
            if (
                len(charts) == 2
                and self.kernel.spec.composition == "separable"
                and (
                    type(self.kernel.spec.parameterization) is SplitFourierSpec
                    or self.atom_count * (self.in_features + self.out_features)
                    <= self.in_features * self.out_features
                )
            ):
                algorithm = "factored"
            else:
                algorithm = "materialized"
        result = self.operator.apply(flat, p_c, algorithm=algorithm)
        return result.reshape(*inputs.shape[:-1], self.out_features)

    def forward(self, inputs: Tensor) -> Tensor:
        if torch.compiler.is_compiling():
            return self._forward_compiling(inputs)

        program = self.__dict__.get("_execution_program")
        if program is not None:
            result = program.forward(self, inputs)
            if result is not None:
                return result

        if inputs.ndim < 1 or inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input shape [..., {self.in_features}], "
                f"got {tuple(inputs.shape)}"
            )

        flat = inputs.reshape(-1, self.in_features).contiguous()
        parameters = self.atoms.p
        if len(parameters) == 0 or len(flat) == 0:
            result = (
                flat.new_zeros((len(flat), self.out_features))
                + flat.reshape(-1)[:1].mul(0).sum()
                + parameters.reshape(-1)[:1].mul(0).sum().to(flat.dtype)
            )
            return self.atom_state.guard_result(
                result.reshape(*inputs.shape[:-1], self.out_features)
            )
        selector = (
            self.selector if self.selector is not None else _default_selector()
        )
        result = Dispatcher(selector=selector).run(self, LinearInputs(flat))
        return result.reshape(*inputs.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"atoms={self.atom_count}, parameter_dim={self.atoms.parameter_dim}, "
            f"atom_init={self.atom_init!r}"
        )


# Optional prepared updates may specialize only these original definitions.
_seal_functions(globals())
