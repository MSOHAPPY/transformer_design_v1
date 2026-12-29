"""Domain models: Immutable stage-by-stage physical intermediate states (DAG nodes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ElectricalBase:
    """Stage 1 output: Rated & tap voltages, phase currents, connection flags."""
    hv_conn: str
    lv_conn: str
    u_hv_rated_v: float
    u_hv_max_tap_v: float       # U3
    u_hv_min_tap_v: float       # U5
    u_lv_rated_v: float
    i_hv_phase_a: float         # I1
    i_hv_min_tap_a: float       # I5
    i_lv_phase_a: float         # I2


@dataclass(frozen=True)
class CoreSectionState:
    """Stage 2 output: Core step geometry & net iron cross-sections."""
    table_name: str
    diameter_mm: float
    oblong_extension_mm: float
    step_count: int
    step_widths_mm: Tuple[float, ...]           # A0
    step_thick_full_mm: Tuple[float, ...]       # B0 (untrimmed side)
    step_thick_trimmed_mm: Tuple[float, ...]    # B01 (trimmed side after QJ)
    yoke_widths_mm: Tuple[float, ...]           # E0
    limb_net_area_cm2: float                    # QC
    yoke_net_area_cm2: float                    # QCE


@dataclass(frozen=True)
class MagneticState:
    """Stage 3 output: Volts/turn, flux densities, specific core loss, turns."""
    volts_per_turn_v: float     # ET
    limb_flux_density_t: float  # BM
    yoke_flux_density_t: float  # BME
    limb_unit_loss_w_kg: float  # PM
    yoke_unit_loss_w_kg: float  # PME
    hv_turns_rated: int         # N1
    hv_turns_max_tap: int       # N3
    hv_turns_min_tap: int       # N5
    lv_turns: int               # N2
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class WindingGeometry:
    """Stage 4 output (per winding): Axial, radial, insulation, conductor & resistance."""
    role: str                   # "LV" or "HV"
    material: str
    winding_type: str
    turns_rated: int
    turns_max: int
    turns_min: int
    layers_total: int           # M2 or M1
    turns_per_layer: float      # N8 or N9
    last_layer_turns: float
    layer_split: Tuple[int, ...]        # LV: (M4, M6); HV: (M5, M7, M3)
    segment_thickness_mm: Tuple[float, ...]  # LV: (F4, F6); HV: (F5, F7, F3)
    conductor_thickness_mm: float       # A2 or A1
    conductor_width_mm: float           # B2 or B1
    insulated_diameter_mm: float        # 0 or A01
    turn_insulation_mm: float           # JBA2 or JBA1
    radial_strands: int                 # A4 or A3
    axial_strands: int                  # B4 or B3
    wire_area_mm2: float                # S2 or S1 (single strand/foil)
    total_conductor_area_mm2: float     # S * A_strands * B_strands
    current_density_a_mm2: float        # IM or IN1
    axial_height_mm: float              # H2 or H1
    end_insulation_mm: float            # H22D or H11D
    duct_count: float                   # CC2 or CC1
    duct_width_mm: float                # C2 or C1
    eff_duct_width_mm: float            # C22 or C11
    layer_voltage_v: float              # UC
    layer_insulation_sheets: int        # J0
    layer_insulation_mm: float          # J2 or J1
    graded_insulation_index: int        # JJ2 or JJ1
    segment_insulation_mm: Tuple[float, ...]  # LV: (JJ4, JJ6); HV: (JJ5, JJ3)
    # Radial dimensions (mm)
    inner_diam_window_mm: float         # D22D or D11D
    outer_diam_window_mm: float         # D44D or D33D
    inner_diam_outside_mm: float        # D22C or D11C
    outer_diam_outside_mm: float        # D44C or D33C
    inner_diam_eq_mm: float             # D22 or D11
    outer_diam_eq_mm: float             # D44 or D33
    radial_build_copper_mm: float       # F2 or F1
    radial_build_total_mm: float        # F22 or F11
    eq_radii_mm: Tuple[float, ...]      # LV: (R2, RC2); HV: (R5, RC1, RC3, R3)
    mean_turn_lengths_m: Tuple[float, ...]  # LV: (LM2,); HV: (LM5, LM3)
    wire_length_rated_m: float          # LN2 or LN1
    wire_length_max_m: float            # LN2 or LN3
    wire_length_min_m: float            # LN2 or LN5
    dc_resistance_rated_ohm: float      # RD or RG
    dc_resistance_min_tap_ohm: float    # RD or RG5
    net_weight_kg: float                # G2 or G1
    gross_weight_kg: float              # G4 or G3


@dataclass(frozen=True)
class CoreFrameState:
    """Stage 5 output: Core window dimensions, step heights, and iron weights."""
    winding_total_height_mm: float      # H21
    center_distance_mm: float           # MO
    window_height_mm: float             # HW
    step_window_heights_mm: Tuple[float, ...]  # H0
    limb_weight_kg: float               # GZ
    yoke_weight_kg: float               # GI
    total_weight_kg: float              # GM


@dataclass(frozen=True)
class ElectromagneticPerformance:
    """Stage 6 output: No-load loss/current, load loss, and short-circuit impedance."""
    core_loss_factor_ko: float
    no_load_loss_w: float               # PO
    no_load_current_active_pct: float   # IR
    no_load_current_reactive_pct: float # IX
    no_load_current_pct: float          # IO
    unit_va_limb: float                 # VA
    unit_va_yoke: float                 # VAE
    unit_va_joint: float                # VAB
    hv_dc_loss_rated_w: float           # P1
    hv_dc_loss_min_tap_w: float         # P5
    lv_dc_loss_w: float                 # P2
    stray_loss_factor_kp: float         # KP
    load_loss_w: float                  # PK
    total_loss_w: float                 # PK + PO
    # Short-circuit impedance
    impedance_model: str
    reactance_height_cm: float          # HC
    rogowski_factor: float              # PP (rho)
    reactance_calib_factor_kk: float    # KK
    leakage_d2_cm2: float
    leakage_dc2_cm2: float
    leakage_dz_cm2: float
    leakage_d5_cm2: float
    leakage_dc1_cm2: float
    leakage_dc3_cm2: float
    leakage_d3_cm2: float
    leakage_area_total_cm2: float       # DM
    ux_pct: float
    ur_pct: float
    uk_pct: float
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class WindingThermalState:
    """Stage 7a output (per winding): Surface area, heat flux, temperature rise over oil."""
    role: str
    inner_surface_m2: float
    duct_equiv_coeff: float
    duct_surface_m2: float
    outer_surface_m2: float
    total_surface_m2: float
    heat_flux_w_m2: float               # Q1 or Q2
    base_temp_rise_k: float             # TG or TD
    layer_correction_k: float           # TC or TC2
    insulation_correction_k: float      # TJ or TJ2
    total_temp_rise_k: float            # T1 or T2


@dataclass(frozen=True)
class CorrugatedTankState:
    """Stage 7b output: Corrugated tank geometry, oil temp rise, pressure, deflection & weights."""
    inner_length_mm: float              # LL
    inner_width_mm: float               # LB
    inner_height_mm: float              # LH
    fin_height_mm: float                # BB1
    fin_thickness_mm: float             # MD
    fin_pitch_mm: float                 # QQ
    bottom_basin_height_mm: float       # TH
    long_side_fin_depth_mm: float       # GH
    short_side_fin_depth_mm: float      # GHDB
    long_side_fin_count: int            # AW
    short_side_fin_count: int           # BW
    long_side_formed_len_mm: float      # W5
    short_side_formed_len_mm: float     # W6
    flange_angle_steel: str             # e.g. "75x50x6"
    cooling_area_m2: float              # SG
    oil_mean_temp_rise_k: float         # TP
    top_oil_temp_rise_k: float          # TY
    oil_expansion_kg: float             # DOOG
    fin_expansion_coeff: float          # KGH
    fin_expansion_capacity_kg: float    # GHZ
    max_pressure_kpa: float             # PPA
    max_deflection_mm: float            # FF
    active_part_weight_kg: float        # GQ
    oil_weight_kg: float                # GY
    tank_total_weight_kg: float         # GZ1
    corrugated_sheet_weight_kg: float   # LG
    cover_and_bottom_weight_kg: float   # GT + GD
    accessories_weight_kg: float        # GZ1 - LG - GT - GD
    total_transformer_weight_kg: float  # GBZ
    converged: bool = True


@dataclass(frozen=True)
class CostSummary:
    """Stage 8 output: Material and total transformer cost."""
    active_material_cost_rmb: float     # JI (copper/aluminum + silicon steel)
    total_cost_rmb: Optional[float]     # JIm ((JI + oil + tank_steel) * JCBXS)
