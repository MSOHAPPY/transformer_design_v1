"""Shared winding calculations: wire area, resistivity, SC101B layer insulation, mass."""
from __future__ import annotations

import math
from typing import Tuple

from ...data_loader import EngineeringDatabase
from ...domain import ConductorMaterial, WindingType, FidelityMode
from ..numerics import vba_int, to_single


def flat_wire_corner_radius(thickness_mm: float) -> float:
    """Standard GB/T flat magnet wire corner radius R (mm) per V83 L1700-1704."""
    if thickness_mm >= 3.75:
        return 1.0
    if thickness_mm >= 2.36:
        return 0.8
    if thickness_mm >= 1.7:
        return 0.65
    if thickness_mm >= 1.06:
        return 0.5
    return 0.5 * thickness_mm


def calc_wire_area_mm2(
    winding_type: WindingType,
    thickness_mm: float,
    width_mm: float,
    fidelity: FidelityMode,
) -> float:
    """Calculate single-strand conductor cross-sectional area (mm^2)."""
    if winding_type == WindingType.ROUND_WIRE:
        if fidelity == FidelityMode.LEGACY_V83:
            a = to_single(thickness_mm)
            return vba_int(a * a * 3.14159 / 4.0 * 1000.0) / 1000.0
        return math.pi * thickness_mm * thickness_mm / 4.0

    if winding_type == WindingType.FOIL:
        if fidelity == FidelityMode.LEGACY_V83:
            a = to_single(thickness_mm)
            b = to_single(width_mm)
            return vba_int(a * b * 1000.0) / 1000.0
        return thickness_mm * width_mm

    # FLAT_WIRE
    r = flat_wire_corner_radius(thickness_mm)
    if fidelity == FidelityMode.LEGACY_V83:
        a = to_single(thickness_mm)
        b = to_single(width_mm)
        return to_single(a * b - 0.8584 * r * r)
    return thickness_mm * width_mm - (4.0 - math.pi) * r * r


def calc_resistivity_ohm_mm2_m(
    material: ConductorMaterial,
    temp_c: float,
    db: EngineeringDatabase,
    fidelity: FidelityMode,
) -> float:
    """Conductor resistivity (Ohm*mm^2/m), temperature-corrected in ACCURATE mode."""
    props = db.conductors[material.value]
    rho_75 = float(props["resistivity_75c_ohm_mm2_m"])
    if fidelity == FidelityMode.LEGACY_V83:
        return rho_75
    t_base = float(props["temp_coeff_base_c"])
    t_ref = float(props["ref_temp_c"])
    return rho_75 * (t_base + temp_c) / (t_base + t_ref)


def calc_layer_insulation_sc101b(
    layer_voltage_v: float, fidelity: FidelityMode
) -> Tuple[int, int]:
    """V83 SC101B: map layer voltage UC (V) to (sheet_count J0, graded_table_col JJ0)."""
    thresholds = [
        (800.0, 4, 1),
        (1200.0, 5, 2),
        (1500.0, 6, 3),
        (1800.0, 7, 4),
        (2000.0, 8, 5),
        (2300.0, 9, 6),
        (2800.0, 10, 7),
        (3300.0, 12, 8),
        (3800.0, 13, 9),
        (4300.0, 14, 10),
        (4800.0, 15, 10 if fidelity == FidelityMode.LEGACY_V83 else 11),
    ]
    j0, jj0 = 3, 0
    for thr, v_j0, v_jj0 in thresholds:
        if layer_voltage_v > thr:
            j0, jj0 = v_j0, v_jj0
    return j0, jj0


def lookup_graded_insulation_sheets(
    layer_gaps: int,
    j0: int,
    jj_col: int,
    db: EngineeringDatabase,
    fidelity: FidelityMode,
) -> int:
    """Total 0.08mm paper sheets across `layer_gaps` (= layers - 1) under graded scheme."""
    if layer_gaps <= 0:
        return 0
    if fidelity == FidelityMode.LEGACY_V83:
        table = db.graded_insulation_legacy
        row_idx = min(layer_gaps, len(table) - 1)
        col_idx = min(jj_col, len(table[0]) - 1)
        return table[row_idx][col_idx]

    table = db.graded_insulation_clean
    if layer_gaps < len(table) and jj_col < len(table[0]):
        return table[layer_gaps][jj_col]
    # Closed-form continuation beyond 18 gaps (no IndexError in optimization)
    if j0 <= 4:
        return layer_gaps * j0
    n_odd = (layer_gaps + 1) // 2
    n_even = layer_gaps // 2
    return n_odd * j0 + n_even * math.ceil(j0 / 2.0)


def calc_insulation_weight_factor(
    material: ConductorMaterial,
    winding_type: WindingType,
    thickness_mm: float,
    width_mm: float,
    turn_ins_mm: float,
    wire_area_mm2: float,
) -> float:
    """Gross-to-net weight multiplier KA/KB accounting for turn insulation paper/enamel."""
    if winding_type == WindingType.FOIL:
        return 1.0
    if winding_type == WindingType.ROUND_WIRE:
        ratio = turn_ins_mm * 0.5 / thickness_mm
        coeff = 44.0 if material == ConductorMaterial.COPPER else 145.0
        return 1.0 + (ratio + ratio * ratio) / 100.0 * coeff
    # FLAT_WIRE
    coeff = 17.0 if material == ConductorMaterial.COPPER else 56.0
    return 1.0 + coeff * (turn_ins_mm / 2.0) * (
        thickness_mm + width_mm + 1.57 * turn_ins_mm / 2.0
    ) * 0.01 / wire_area_mm2
