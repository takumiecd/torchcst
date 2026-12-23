"""Fixed-shape continuous operators for PyTorch."""

from . import init, kernels
from ._backends.algorithm import Algorithm
from ._backends.catalog import make_registry as make_algorithm_registry
from ._backends.dispatch import (
    Dispatcher,
    ExecutionBinding,
    FixedSelector,
    OrderedSelector,
    Selector,
)
from ._backends.registry import Registry
from ._backends.schema import DefaultRecipe, ExecutionPlan, SupportResult
from ._backends.state import AlgorithmState
from .atoms import AtomOptimizerState, Atoms, AtomState, OptimizerFieldSpec
from .charts import (
    ChartSpec,
    ChartState,
    ExplicitChartSpec,
    ExplicitChartState,
    ProductChartSpec,
    ProductChartState,
    RegularGridChartSpec,
    RegularGridChartState,
    compile_chart,
)
from .charts import presets as chart_presets
from .geometry import (
    EuclideanGeometrySpec,
    FlatTorusGeometrySpec,
    GeometrySpec,
    GeometryState,
    SphereGeometrySpec,
)
from .geometry import presets as geometry_presets
from .kernels import (
    AmpWidthSpec,
    BandwidthBounds,
    BiweightSpec,
    ChebyshevSpec,
    CoordinateSpec,
    DirectAmpWidthSpec,
    FixedWidthSpec,
    GaussianSpec,
    KernelOptions,
    KernelSpec,
    LogWidthSpec,
    NormalizationSpec,
    PhysicalAmpRadiusSpec,
    PolarAmpRadiusSpec,
    PolarAmpWidthSpec,
    ProfileBinding,
    RadiusBounds,
    RadiusIntegratedProfileBinding,
    RationalRadiusSpec,
    TriangleSpec,
    TriweightSpec,
    WendlandC2Spec,
)
from .nn import CSTConv2d, CSTLinear, CSTModule
from .operators import ChartPairSpec, Operator, OperatorSpec, SingleChartSpec
from .operators.atom_update import AtomUpdateBinding, AtomUpdateInputs
from .operators.execution import LinearBinding, LinearInputs
from .optim import CSTAdamW, CSTOptimizer, OptimizerStateAdapter, SplitFourierAdam
from .patterns import (
    GridPatternSpec,
    LinePatternSpec,
    PatternSpec,
    PatternState,
    PointsPatternSpec,
)
from .patterns import presets as pattern_presets

__all__ = [
    "Algorithm",
    "AlgorithmState",
    "AmpWidthSpec",
    "AtomOptimizerState",
    "AtomState",
    "AtomUpdateBinding",
    "AtomUpdateInputs",
    "Atoms",
    "BandwidthBounds",
    "BiweightSpec",
    "CSTAdamW",
    "CSTConv2d",
    "CSTLinear",
    "CSTModule",
    "CSTOptimizer",
    "ChartPairSpec",
    "ChartSpec",
    "ChartState",
    "ChebyshevSpec",
    "CoordinateSpec",
    "DefaultRecipe",
    "DirectAmpWidthSpec",
    "Dispatcher",
    "EuclideanGeometrySpec",
    "ExecutionBinding",
    "ExecutionPlan",
    "ExplicitChartSpec",
    "ExplicitChartState",
    "FixedSelector",
    "FixedWidthSpec",
    "FlatTorusGeometrySpec",
    "GaussianSpec",
    "GeometrySpec",
    "GeometryState",
    "GridPatternSpec",
    "KernelOptions",
    "KernelSpec",
    "LinePatternSpec",
    "LinearBinding",
    "LinearInputs",
    "LogWidthSpec",
    "NormalizationSpec",
    "Operator",
    "OperatorSpec",
    "OptimizerFieldSpec",
    "OptimizerStateAdapter",
    "OrderedSelector",
    "PatternSpec",
    "PatternState",
    "PhysicalAmpRadiusSpec",
    "PointsPatternSpec",
    "PolarAmpRadiusSpec",
    "PolarAmpWidthSpec",
    "ProductChartSpec",
    "ProductChartState",
    "ProfileBinding",
    "RadiusBounds",
    "RadiusIntegratedProfileBinding",
    "RationalRadiusSpec",
    "Registry",
    "RegularGridChartSpec",
    "RegularGridChartState",
    "Selector",
    "SingleChartSpec",
    "SphereGeometrySpec",
    "SplitFourierAdam",
    "SupportResult",
    "TriangleSpec",
    "TriweightSpec",
    "WendlandC2Spec",
    "chart_presets",
    "compile_chart",
    "geometry_presets",
    "init",
    "kernels",
    "make_algorithm_registry",
    "pattern_presets",
]
