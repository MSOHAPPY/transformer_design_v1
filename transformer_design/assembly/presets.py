"""Factory presets and standard benchmark builders."""
from __future__ import annotations

from typing import Optional, Tuple

from ..data_loader import EngineeringDatabase
from ..domain import (
    TransformerSpec,
    ProcessConfig,
    DesignVariables,
    VectorGroup,
    CoreCrossSection,
    YokeType,
    ConductorMaterial,
    WindingType,
    FidelityMode,
    ImpedanceModelType,
    TankControlMode,
    InsulationClearances,
    MaterialPrices,
)
from .pipeline import TransformerEvaluator


def build_spec_from_gb_standard(
    series: str,
    capacity_kva: int,
    hv_voltage_v: float = 10000.0,
    lv_voltage_v: float = 400.0,
    vector_group: VectorGroup = VectorGroup.DYN11,
    frequency_hz: float = 50.0,
    db: Optional[EngineeringDatabase] = None,
) -> TransformerSpec:
    """Create a TransformerSpec populated directly from GB S9/S11/S13 standards."""
    repo = db if db is not None else EngineeringDatabase()
    std = repo.get_gb_standard(series, capacity_kva)
    pk_std = std["pk_dyn11_w"] if vector_group == VectorGroup.DYN11 else std["pk_yyn0_w"]
    return TransformerSpec(
        model_name=std["model"],
        capacity_kva=float(capacity_kva),
        hv_line_voltage_v=hv_voltage_v,
        lv_line_voltage_v=lv_voltage_v,
        vector_group=vector_group,
        frequency_hz=frequency_hz,
        pk_std_w=float(pk_std),
        po_std_w=float(std["po_w"]),
        uk_std_pct=float(std["uk_pct"]),
        i0_std_pct=float(std["i0_pct"]),
    )


def build_s13_1000_benchmark(
    fidelity: FidelityMode = FidelityMode.ACCURATE,
    impedance_model: ImpedanceModelType = ImpedanceModelType.LEGACY_V83,
) -> Tuple[TransformerSpec, DesignVariables, ProcessConfig]:
    """Return the exact S13-1000 benchmark case saved in V83 workbook."""
    spec = TransformerSpec(
        model_name="S13-1000",
        capacity_kva=1000.0,
        hv_line_voltage_v=10000.0,
        lv_line_voltage_v=400.0,
        vector_group=VectorGroup.DYN11,
        frequency_hz=50.0,
        pos_tap_steps=1,
        neg_tap_steps=1,
        tap_step_pct=5.0,
        pk_std_w=10300.0,
        po_std_w=830.0,
        uk_std_pct=4.5,
        i0_std_pct=0.7,
        bm_min_t=1.4,
        bm_max_t=1.6,
    )
    variables = DesignVariables(
        core_diameter_mm=205.0,
        oblong_extension_mm=0.0,
        lv_turns=25,
        lv_layers=25,
        lv_wire_thickness_mm=0.7,
        lv_wire_width_mm=870.0,
        hv_wire_thickness_mm=2.5,
        hv_wire_width_mm=6.7,
        hv_insulated_diameter_mm=0.0,
        hv_radial_strands=1,
        hv_axial_strands=1,
        lv_radial_strands=1,
        lv_axial_strands=1,
        hv_duct_count=0.5,
        lv_duct_count=0.5,
    )
    config = ProcessConfig(
        steel_grade="30QG120",
        stack_factor=0.95,
        core_loss_factor=1.1,
        step_removal_mm=0.0,
        core_section=CoreCrossSection.CIRCULAR,
        yoke_type=YokeType.D_YOKE,
        hv_material=ConductorMaterial.COPPER,
        hv_winding_type=WindingType.FLAT_WIRE,
        lv_material=ConductorMaterial.COPPER,
        lv_winding_type=WindingType.FOIL,
        reference_temp_c=75.0,
        lv_lead_allowance_m=0.5,
        clearances=InsulationClearances(),
        prices=MaterialPrices(),
        fidelity=fidelity,
        impedance_model=impedance_model,
        include_tank=True,
        tank_control_mode=TankControlMode.PRESSURE,
        tank_short_side_fins=True,
    )
    return spec, variables, config


def create_oil_distribution_evaluator(
    db: Optional[EngineeringDatabase] = None,
) -> TransformerEvaluator:
    """Create the default 8-stage evaluator for 3-phase oil-immersed distribution transformers."""
    return TransformerEvaluator(db=db)
