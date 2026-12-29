"""Domain model: Decision variables for single-point evaluation or optimization."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class DesignVariables:
    """Explicit physical design vector (independent of any table array index).

    All geometric dimensions are in mm.
    """
    core_diameter_mm: float             # DOO (70..400 mm)
    oblong_extension_mm: float          # LB0 (0 for circular core)
    lv_turns: int                       # N2
    lv_layers: int                      # M2 (equals N2 for foil)
    lv_wire_thickness_mm: float         # A2 (or foil thickness)
    lv_wire_width_mm: float             # B2 (or foil height/width)
    hv_wire_thickness_mm: float         # A1 (or bare round diameter)
    hv_wire_width_mm: float             # B1 (equals A1 for round wire)
    hv_insulated_diameter_mm: float = 0.0  # A01 (used only for round wire)
    hv_radial_strands: int = 1          # A3 (叠绕根数)
    hv_axial_strands: int = 1           # B3 (并绕根数)
    lv_radial_strands: int = 1          # A4 (叠绕根数)
    lv_axial_strands: int = 1           # B4 (并绕根数)
    hv_duct_count: float = 0.5          # CC1 in {0, 0.5, 0.75, 1, 2}
    lv_duct_count: float = 0.5          # CC2 in {0, 0.5, 1}
    # Optional metadata for traceability
    height_coeff_kee: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DesignVariables":
        return cls(**data)
