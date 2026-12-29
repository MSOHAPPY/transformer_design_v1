"""Domain models: Transformer nameplate specification, limits, and process config."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, Optional


class VectorGroup(str, Enum):
    YYN0 = "Yyn0"
    DYN11 = "Dyn11"
    YD11 = "Yd11"
    DD0 = "Dd0"
    YD1 = "Yd1"

    @property
    def hv_connection(self) -> str:
        return "D" if self.value.startswith("D") else "Y"

    @property
    def lv_connection(self) -> str:
        return "d" if "d" in self.value[1:] else "y"


class CoreCrossSection(str, Enum):
    CIRCULAR = "circular"       # 圆形截面 (TXB52005)
    OBLONG = "oblong"           # 长圆形截面 (TX52005)


class YokeType(str, Enum):
    ROUND_YOKE = "round_yoke"   # 圆轭铁心 (TX01)
    D_YOKE = "d_yoke"           # D轭铁心 (TX02)
    LARGE_YOKE = "large_yoke"   # 大轭铁心 (TX03)


class ConductorMaterial(str, Enum):
    COPPER = "copper"
    ALUMINUM = "aluminum"


class WindingType(str, Enum):
    ROUND_WIRE = "round_wire"   # 圆线层式
    FLAT_WIRE = "flat_wire"     # 扁线层式
    FOIL = "foil"               # 箔式


class FidelityMode(str, Enum):
    """Calculation fidelity switch.

    - LEGACY_V83: Replicates VBA V83 formulas, Single-precision quirks, Int/CInt truncation,
      raw FJJY table, and historical coefficients for exact regression parity.
    - ACCURATE: Default modern mode. Keeps the classic electromagnetic equations intact,
      upgrades to IEEE-754 float64 without intermediate truncation, uses cleaned FJJY,
      and applies all audited bug fixes.
    """
    LEGACY_V83 = "legacy_v83"
    ACCURATE = "accurate"


class ImpedanceModelType(str, Enum):
    LEGACY_V83 = "legacy_v83"   # Original V83 DM formula (paired with original KK calibration)
    EXACT_MMF = "exact_mmf"     # Exact piecewise-trapezoidal MMF energy integral


class TankControlMode(str, Enum):
    PRESSURE = "pressure"       # SBS=0: control max working pressure <= 20 kPa
    EXPANSION = "expansion"     # SBS=1: control fin expansion volume >= oil expansion


@dataclass(frozen=True)
class TransformerSpec:
    """Electrical nameplate specification and standard performance targets."""
    model_name: str
    capacity_kva: float
    hv_line_voltage_v: float
    lv_line_voltage_v: float
    vector_group: VectorGroup = VectorGroup.DYN11
    frequency_hz: float = 50.0
    pos_tap_steps: int = 1
    neg_tap_steps: int = 1
    tap_step_pct: float = 5.0
    # Standard performance limits
    pk_std_w: float = 10300.0
    po_std_w: float = 830.0
    uk_std_pct: float = 4.5
    i0_std_pct: float = 0.7
    # Margins / tolerances
    pk_margin: float = 1.0
    po_margin: float = 1.0
    uk_tolerance_pct: float = 3.0       # +/- 3% as in V83 optimization window
    winding_temp_rise_limit_k: float = 25.0
    bm_min_t: float = 1.4
    bm_max_t: float = 1.6
    bm_hard_max_t: float = 1.755
    hv_j_max_a_mm2: float = 3.0
    lv_j_max_a_mm2: float = 3.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["vector_group"] = self.vector_group.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransformerSpec":
        d = dict(data)
        if isinstance(d.get("vector_group"), str):
            d["vector_group"] = VectorGroup(d["vector_group"])
        return cls(**d)


@dataclass(frozen=True)
class MaterialPrices:
    """Unit material prices in RMB/kg and overhead factor."""
    silicon_steel: float = 28.0
    copper_flat: float = 65.0
    copper_round: float = 65.0
    copper_foil: float = 65.0
    aluminum_flat: float = 20.0
    aluminum_round: float = 20.0
    aluminum_foil: float = 20.0
    oil: float = 8.0
    tank_steel: float = 9.0
    total_cost_factor: float = 1.2


@dataclass(frozen=True)
class InsulationClearances:
    """Clearances, margins, and winding fill factors (all dimensions in mm)."""
    core_to_lv_mm: float = 4.0          # C0
    lv_to_hv_gap_mm: float = 7.0        # CZ
    phase_to_phase_mm: float = 8.0      # CM
    window_clearance_mm: float = 20.0   # HKH (空隙总高)
    hv_end_insulation_mm: float = 10.0  # H11D
    end_insulation_diff_mm: float = 3.0 # HGD
    hv_turn_insulation_mm: float = 0.4  # JBA1
    lv_turn_insulation_mm: float = 0.4  # JBA2
    hv_duct_width_mm: float = 3.0       # C1
    lv_duct_width_mm: float = 3.0       # C2
    graded_insulation: bool = True      # JJ = 1 if 分级 else 0
    hv_radial_factor: float = 1.06      # KF1
    hv_axial_factor: float = 1.016      # KH1
    lv_radial_factor: float = 1.09      # KF2
    lv_axial_factor: float = 1.02       # KH2


@dataclass(frozen=True)
class ProcessConfig:
    """Process, material, calculation fidelity, and tank options."""
    steel_grade: str = "30QG120"
    stack_factor: float = 0.95          # KQ
    core_loss_factor: float = 1.1       # KO1 (0 => auto by diameter)
    step_removal_mm: float = 0.0        # QJ (单侧去级厚度)
    core_section: CoreCrossSection = CoreCrossSection.CIRCULAR
    yoke_type: YokeType = YokeType.D_YOKE
    hv_material: ConductorMaterial = ConductorMaterial.COPPER
    hv_winding_type: WindingType = WindingType.FLAT_WIRE
    lv_material: ConductorMaterial = ConductorMaterial.COPPER
    lv_winding_type: WindingType = WindingType.FOIL
    reference_temp_c: float = 75.0      # Tzs
    lv_lead_allowance_m: float = 0.5    # Explicit +0.5m LV lead allowance from V83 LN2
    clearances: InsulationClearances = field(default_factory=InsulationClearances)
    prices: MaterialPrices = field(default_factory=MaterialPrices)
    # Calculation fidelity & plugin selection
    fidelity: FidelityMode = FidelityMode.ACCURATE
    impedance_model: ImpedanceModelType = ImpedanceModelType.LEGACY_V83
    # Tank options
    include_tank: bool = True
    tank_control_mode: TankControlMode = TankControlMode.PRESSURE
    tank_short_side_fins: bool = True   # Db=1
    tank_fin_thickness_mm: float = 1.2  # MD
    tank_fin_pitch_mm: float = 45.0     # QQ
    tank_top_oil_limit_k: float = 53.0  # TYT
    tank_mean_oil_limit_k: float = 40.0
    tank_max_pressure_kpa: float = 20.0
    # Optional overrides (None => auto by capacity as in V83)
    kp_override: Optional[float] = None
    kk_override: Optional[float] = None
    core_table_override: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["core_section"] = self.core_section.value
        d["yoke_type"] = self.yoke_type.value
        d["hv_material"] = self.hv_material.value
        d["hv_winding_type"] = self.hv_winding_type.value
        d["lv_material"] = self.lv_material.value
        d["lv_winding_type"] = self.lv_winding_type.value
        d["fidelity"] = self.fidelity.value
        d["impedance_model"] = self.impedance_model.value
        d["tank_control_mode"] = self.tank_control_mode.value
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProcessConfig":
        d = dict(data)
        if isinstance(d.get("core_section"), str):
            d["core_section"] = CoreCrossSection(d["core_section"])
        if isinstance(d.get("yoke_type"), str):
            d["yoke_type"] = YokeType(d["yoke_type"])
        if isinstance(d.get("hv_material"), str):
            d["hv_material"] = ConductorMaterial(d["hv_material"])
        if isinstance(d.get("hv_winding_type"), str):
            d["hv_winding_type"] = WindingType(d["hv_winding_type"])
        if isinstance(d.get("lv_material"), str):
            d["lv_material"] = ConductorMaterial(d["lv_material"])
        if isinstance(d.get("lv_winding_type"), str):
            d["lv_winding_type"] = WindingType(d["lv_winding_type"])
        if isinstance(d.get("fidelity"), str):
            d["fidelity"] = FidelityMode(d["fidelity"])
        if isinstance(d.get("impedance_model"), str):
            d["impedance_model"] = ImpedanceModelType(d["impedance_model"])
        if isinstance(d.get("tank_control_mode"), str):
            d["tank_control_mode"] = TankControlMode(d["tank_control_mode"])
        if isinstance(d.get("clearances"), dict):
            d["clearances"] = InsulationClearances(**d["clearances"])
        if isinstance(d.get("prices"), dict):
            d["prices"] = MaterialPrices(**d["prices"])
        return cls(**d)
