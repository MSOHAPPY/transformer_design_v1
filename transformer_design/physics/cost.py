"""Stage 8: Active material cost (JI) and full transformer cost (JIm)."""
from __future__ import annotations

from typing import Optional

from ..domain import (
    ProcessConfig,
    ConductorMaterial,
    WindingType,
    FidelityMode,
    WindingGeometry,
    CoreFrameState,
    CorrugatedTankState,
    CostSummary,
)
from .numerics import vba_int


class StandardCostModel:
    """Computes active material cost JI and total transformer cost JIm."""

    @staticmethod
    def _unit_conductor_price(
        mat: ConductorMaterial, wtype: WindingType, config: ProcessConfig
    ) -> float:
        pr = config.prices
        if mat == ConductorMaterial.COPPER:
            if wtype == WindingType.FOIL:
                return pr.copper_foil
            if wtype == WindingType.ROUND_WIRE:
                return pr.copper_round
            return pr.copper_flat
        if wtype == WindingType.FOIL:
            return pr.aluminum_foil
        if wtype == WindingType.ROUND_WIRE:
            return pr.aluminum_round
        return pr.aluminum_flat

    def compute_cost(
        self,
        lv_geom: WindingGeometry,
        hv_geom: WindingGeometry,
        core_frame: CoreFrameState,
        tank: Optional[CorrugatedTankState],
        config: ProcessConfig,
    ) -> CostSummary:
        p_hv = self._unit_conductor_price(config.hv_material, config.hv_winding_type, config)
        p_lv = self._unit_conductor_price(config.lv_material, config.lv_winding_type, config)
        raw_ji = (
            hv_geom.gross_weight_kg * p_hv
            + lv_geom.gross_weight_kg * p_lv
            + core_frame.total_weight_kg * config.prices.silicon_steel
        )
        ji = float(vba_int(raw_ji)) if config.fidelity == FidelityMode.LEGACY_V83 else raw_ji

        jim: Optional[float] = None
        if tank is not None:
            jim = (
                ji
                + config.prices.oil * tank.oil_weight_kg
                + config.prices.tank_steel * tank.tank_total_weight_kg
            ) * config.prices.total_cost_factor

        return CostSummary(
            active_material_cost_rmb=ji,
            total_cost_rmb=jim,
        )
