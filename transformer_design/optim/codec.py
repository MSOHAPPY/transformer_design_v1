"""NSGA-II ready chromosome codec: maps continuous/integer vectors <-> DesignVariables."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from ..data_loader import EngineeringDatabase
from ..domain import CoreCrossSection, WindingType, ProcessConfig, DesignVariables


@dataclass(frozen=True)
class VariableBounds:
    """Search space bounds for mixed-integer optimization (Grid Search or NSGA-II)."""
    core_diameter_min_mm: int = 180
    core_diameter_max_mm: int = 230
    oblong_ext_min_mm: float = 0.0
    oblong_ext_max_mm: float = 0.0
    lv_turns_min: int = 18
    lv_turns_max: int = 34
    lv_layers_min: int = 2
    lv_layers_max: int = 4
    lv_foil_thick_min_mm: float = 0.3
    lv_foil_thick_max_mm: float = 1.6
    lv_foil_width_min_mm: int = 600
    lv_foil_width_max_mm: int = 1100
    flat_aspect_max: float = 6.0


class DesignCodec:
    """Bi-directional codec with monotonic wire ordering and structural repair.

    Sorting discrete flat-wire candidates by (area, aspect_ratio) guarantees smooth
    local neighborhoods under NSGA-II SBX crossover and polynomial mutation.
    """

    def __init__(
        self,
        config: ProcessConfig,
        bounds: VariableBounds,
        db: EngineeringDatabase,
        *,
        hv_duct_count: float = 0.5,
        lv_duct_count: float = 0.5,
        lv_radial_strands: int = 1,
        lv_axial_strands: int = 1,
        hv_radial_strands: int = 1,
        hv_axial_strands: int = 1,
    ) -> None:
        self.config = config
        self.bounds = bounds
        self.db = db
        self.hv_duct_count = hv_duct_count
        self.lv_duct_count = lv_duct_count
        self.lv_radial_strands = lv_radial_strands
        self.lv_axial_strands = lv_axial_strands
        self.hv_radial_strands = hv_radial_strands
        self.hv_axial_strands = hv_axial_strands

        # Build area-sorted flat wire catalog (thickness_mm, width_mm)
        flat_pairs: List[Tuple[float, float]] = []
        for a in db.flat_thicknesses_mm:
            for b in db.flat_widths_mm:
                if b >= a and (b / a) <= bounds.flat_aspect_max:
                    flat_pairs.append((a, b))
        flat_pairs.sort(key=lambda ab: (ab[0] * ab[1], ab[1] / ab[0]))
        self.flat_catalog: Tuple[Tuple[float, float], ...] = tuple(flat_pairs)
        self.round_catalog: Tuple[Tuple[float, float], ...] = db.round_wires

    @property
    def dimension(self) -> int:
        """Vector layout: [core_d, oblong_ext, lv_turns, lv_layers, lv_wire_p1, lv_wire_p2, hv_wire_idx]."""
        return 7

    def get_bounds(self) -> Tuple[List[float], List[float]]:
        """Return (xl, xu) lower/upper vectors ready for pymoo Problem(n_var=7, xl=xl, xu=xu)."""
        b = self.bounds
        ob_hi = b.oblong_ext_max_mm if self.config.core_section == CoreCrossSection.OBLONG else 0.0
        ob_lo = b.oblong_ext_min_mm if self.config.core_section == CoreCrossSection.OBLONG else 0.0

        if self.config.lv_winding_type == WindingType.FOIL:
            lv_p1_lo, lv_p1_hi = b.lv_foil_thick_min_mm, b.lv_foil_thick_max_mm
            lv_p2_lo, lv_p2_hi = float(b.lv_foil_width_min_mm), float(b.lv_foil_width_max_mm)
        else:
            lv_p1_lo, lv_p1_hi = 0.0, float(len(self.flat_catalog) - 1)
            lv_p2_lo, lv_p2_hi = 0.0, 0.0

        hv_hi = (
            float(len(self.round_catalog) - 1)
            if self.config.hv_winding_type == WindingType.ROUND_WIRE
            else float(len(self.flat_catalog) - 1)
        )
        xl = [
            float(b.core_diameter_min_mm),
            float(ob_lo),
            float(b.lv_turns_min),
            float(b.lv_layers_min),
            lv_p1_lo,
            lv_p2_lo,
            0.0,
        ]
        xu = [
            float(b.core_diameter_max_mm),
            float(ob_hi),
            float(b.lv_turns_max),
            float(b.lv_layers_max),
            lv_p1_hi,
            lv_p2_hi,
            hv_hi,
        ]
        return xl, xu

    def decode(self, x: List[float] | Tuple[float, ...]) -> DesignVariables:
        """Decode continuous/mixed chromosome vector into repaired DesignVariables."""
        xl, xu = self.get_bounds()
        xc = [min(max(float(v), lo), hi) for v, lo, hi in zip(x, xl, xu)]

        core_d = float(int(round(xc[0])))
        oblong_ext = (
            float(int(round(xc[1])))
            if self.config.core_section == CoreCrossSection.OBLONG
            else 0.0
        )
        lv_turns = max(1, int(round(xc[2])))

        if self.config.lv_winding_type == WindingType.FOIL:
            lv_layers = lv_turns
            lv_t = round(xc[4], 1)
            lv_w = float(int(round(xc[5] / 10.0)) * 10)
            lv_a4, lv_b4 = 1, 1
        else:
            lv_layers = max(1, int(round(xc[3])))
            idx_lv = min(len(self.flat_catalog) - 1, max(0, int(round(xc[4]))))
            lv_t, lv_w = self.flat_catalog[idx_lv]
            lv_a4, lv_b4 = self.lv_radial_strands, self.lv_axial_strands

        idx_hv = max(0, int(round(xc[6])))
        if self.config.hv_winding_type == WindingType.ROUND_WIRE:
            idx_hv = min(len(self.round_catalog) - 1, idx_hv)
            hv_t, hv_ins_d = self.round_catalog[idx_hv]
            hv_w = hv_t
        else:
            idx_hv = min(len(self.flat_catalog) - 1, idx_hv)
            hv_t, hv_w = self.flat_catalog[idx_hv]
            hv_ins_d = 0.0

        return DesignVariables(
            core_diameter_mm=core_d,
            oblong_extension_mm=oblong_ext,
            lv_turns=lv_turns,
            lv_layers=lv_layers,
            lv_wire_thickness_mm=lv_t,
            lv_wire_width_mm=lv_w,
            hv_wire_thickness_mm=hv_t,
            hv_wire_width_mm=hv_w,
            hv_insulated_diameter_mm=hv_ins_d,
            hv_radial_strands=self.hv_radial_strands,
            hv_axial_strands=self.hv_axial_strands,
            lv_radial_strands=lv_a4,
            lv_axial_strands=lv_b4,
            hv_duct_count=self.hv_duct_count,
            lv_duct_count=self.lv_duct_count,
        )

    def encode(self, v: DesignVariables) -> List[float]:
        """Encode DesignVariables back into chromosome vector (closest catalog match)."""
        if self.config.lv_winding_type == WindingType.FOIL:
            lv_p1, lv_p2 = v.lv_wire_thickness_mm, v.lv_wire_width_mm
        else:
            lv_p1 = float(
                min(
                    range(len(self.flat_catalog)),
                    key=lambda i: (self.flat_catalog[i][0] - v.lv_wire_thickness_mm) ** 2
                    + (self.flat_catalog[i][1] - v.lv_wire_width_mm) ** 2,
                )
            )
            lv_p2 = 0.0

        if self.config.hv_winding_type == WindingType.ROUND_WIRE:
            hv_idx = float(
                min(
                    range(len(self.round_catalog)),
                    key=lambda i: abs(self.round_catalog[i][0] - v.hv_wire_thickness_mm),
                )
            )
        else:
            hv_idx = float(
                min(
                    range(len(self.flat_catalog)),
                    key=lambda i: (self.flat_catalog[i][0] - v.hv_wire_thickness_mm) ** 2
                    + (self.flat_catalog[i][1] - v.hv_wire_width_mm) ** 2,
                )
            )

        return [
            v.core_diameter_mm,
            v.oblong_extension_mm,
            float(v.lv_turns),
            float(v.lv_layers),
            lv_p1,
            lv_p2,
            hv_idx,
        ]
