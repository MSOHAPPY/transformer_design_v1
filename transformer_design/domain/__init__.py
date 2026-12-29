"""Domain models package."""
from .spec import (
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
)
from .decision import DesignVariables
from .state import (
    ElectricalBase,
    CoreSectionState,
    MagneticState,
    WindingGeometry,
    CoreFrameState,
    ElectromagneticPerformance,
    WindingThermalState,
    CorrugatedTankState,
    CostSummary,
)
from .result import EvaluationResult

__all__ = [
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
    "ElectricalBase",
    "CoreSectionState",
    "MagneticState",
    "WindingGeometry",
    "CoreFrameState",
    "ElectromagneticPerformance",
    "WindingThermalState",
    "CorrugatedTankState",
    "CostSummary",
    "EvaluationResult",
]
