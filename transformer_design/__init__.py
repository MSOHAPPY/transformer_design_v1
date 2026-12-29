"""Oil-immersed distribution transformer electromagnetic design engine (Python refactor of V83)."""
from .data_loader import EngineeringDatabase
from .domain import (
    VectorGroup,
    CoreCrossSection,
    YokeType,
    ConductorMaterial,
    WindingType,
    FidelityMode,
    ImpedanceModelType,
    TankControlMode,
    TransformerSpec,
    MaterialPrices,
    InsulationClearances,
    ProcessConfig,
    DesignVariables,
    EvaluationResult,
)
from .assembly import (
    TransformerEvaluator,
    build_spec_from_gb_standard,
    build_s13_1000_benchmark,
    create_oil_distribution_evaluator,
)
from .optim import DesignCodec, VariableBounds, GridSearchConfig, HierarchicalGridOptimizer

__all__ = [
    "EngineeringDatabase",
    "VectorGroup",
    "CoreCrossSection",
    "YokeType",
    "ConductorMaterial",
    "WindingType",
    "FidelityMode",
    "ImpedanceModelType",
    "TankControlMode",
    "TransformerSpec",
    "MaterialPrices",
    "InsulationClearances",
    "ProcessConfig",
    "DesignVariables",
    "EvaluationResult",
    "TransformerEvaluator",
    "build_spec_from_gb_standard",
    "build_s13_1000_benchmark",
    "create_oil_distribution_evaluator",
    "DesignCodec",
    "VariableBounds",
    "GridSearchConfig",
    "HierarchicalGridOptimizer",
]
