"""Protocol interfaces enabling drop-in replacement of physics components."""
from __future__ import annotations

from typing import Protocol

from ..data_loader import EngineeringDatabase
from ..domain import (
    TransformerSpec,
    ProcessConfig,
    DesignVariables,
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


class CoreModel(Protocol):
    """Two-phase core plugin: build cross-section before winding, close frame after."""

    def build_section(
        self,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> CoreSectionState: ...

    def assemble_frame(
        self,
        core_section: CoreSectionState,
        hv_geom: WindingGeometry,
        lv_geom: WindingGeometry,
        config: ProcessConfig,
    ) -> CoreFrameState: ...


class CoreLossModel(Protocol):
    """Magnetic flux density, specific core loss, and no-load excitation model."""

    def compute_magnetic_state(
        self,
        spec: TransformerSpec,
        electrical: ElectricalBase,
        core_section: CoreSectionState,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> MagneticState: ...

    def compute_no_load(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        magnetic: MagneticState,
        core_frame: CoreFrameState,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> tuple[float, float, float, float, float, float, float, float, tuple[str, ...]]: ...


class WindingModel(Protocol):
    """Winding geometry, insulation, length, resistance, and conductor mass model."""

    def build_lv(
        self,
        electrical: ElectricalBase,
        core_section: CoreSectionState,
        magnetic: MagneticState,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> WindingGeometry: ...

    def build_hv(
        self,
        spec: TransformerSpec,
        electrical: ElectricalBase,
        core_section: CoreSectionState,
        magnetic: MagneticState,
        lv_geom: WindingGeometry,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> WindingGeometry: ...


class ImpedanceModel(Protocol):
    """Short-circuit reactance & impedance plugin."""

    def compute_impedance(
        self,
        spec: TransformerSpec,
        electrical: ElectricalBase,
        magnetic: MagneticState,
        lv_geom: WindingGeometry,
        hv_geom: WindingGeometry,
        load_loss_w: float,
        config: ProcessConfig,
    ) -> dict[str, float | str]: ...


class WindingThermalModel(Protocol):
    """Winding-to-oil temperature rise model."""

    def compute_lv_thermal(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        lv_geom: WindingGeometry,
        lv_dc_loss_w: float,
        config: ProcessConfig,
    ) -> WindingThermalState: ...

    def compute_hv_thermal(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        hv_geom: WindingGeometry,
        hv_dc_loss_rated_w: float,
        hv_dc_loss_min_tap_w: float,
        config: ProcessConfig,
    ) -> WindingThermalState: ...


class CoolingTankModel(Protocol):
    """Tank geometry, cooling iteration, oil temp rise, pressure, and weights."""

    def compute_tank(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        core_frame: CoreFrameState,
        lv_geom: WindingGeometry,
        hv_geom: WindingGeometry,
        performance: ElectromagneticPerformance,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> CorrugatedTankState: ...


class CostModel(Protocol):
    """Active material cost and full transformer cost calculator."""

    def compute_cost(
        self,
        lv_geom: WindingGeometry,
        hv_geom: WindingGeometry,
        core_frame: CoreFrameState,
        tank: CorrugatedTankState | None,
        config: ProcessConfig,
    ) -> CostSummary: ...
