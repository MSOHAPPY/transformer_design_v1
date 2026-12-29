"""Domain model: Unified evaluation output ready for JSON export and NSGA-II."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple

from .spec import TransformerSpec, ProcessConfig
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


@dataclass(frozen=True)
class EvaluationResult:
    """Complete immutable evaluation output of one transformer design point."""
    spec: TransformerSpec
    config: ProcessConfig
    variables: DesignVariables
    electrical: ElectricalBase
    core_section: CoreSectionState
    magnetic: MagneticState
    lv_winding: WindingGeometry
    hv_winding: WindingGeometry
    core_frame: CoreFrameState
    performance: ElectromagneticPerformance
    lv_thermal: WindingThermalState
    hv_thermal: WindingThermalState
    tank: Optional[CorrugatedTankState]
    cost: CostSummary
    # Normalized constraints: g(x) <= 0 means feasible; g(x) > 0 is normalized violation
    constraints: Dict[str, float]
    is_feasible: bool
    max_violation: float
    warnings: Tuple[str, ...] = ()

    @property
    def objectives(self) -> Dict[str, float]:
        """Standard candidate objectives for multi-objective optimization (NSGA-II)."""
        return {
            "active_material_cost_rmb": self.cost.active_material_cost_rmb,
            "total_cost_rmb": (
                self.cost.total_cost_rmb
                if self.cost.total_cost_rmb is not None
                else self.cost.active_material_cost_rmb
            ),
            "total_loss_w": self.performance.total_loss_w,
            "no_load_loss_w": self.performance.no_load_loss_w,
            "load_loss_w": self.performance.load_loss_w,
            "max_winding_temp_rise_k": max(
                self.hv_thermal.total_temp_rise_k,
                self.lv_thermal.total_temp_rise_k,
            ),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "config": self.config.to_dict(),
            "variables": self.variables.to_dict(),
            "electrical": asdict(self.electrical),
            "core_section": asdict(self.core_section),
            "magnetic": asdict(self.magnetic),
            "lv_winding": asdict(self.lv_winding),
            "hv_winding": asdict(self.hv_winding),
            "core_frame": asdict(self.core_frame),
            "performance": asdict(self.performance),
            "lv_thermal": asdict(self.lv_thermal),
            "hv_thermal": asdict(self.hv_thermal),
            "tank": asdict(self.tank) if self.tank is not None else None,
            "cost": asdict(self.cost),
            "objectives": self.objectives,
            "constraints": dict(self.constraints),
            "is_feasible": self.is_feasible,
            "max_violation": self.max_violation,
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
