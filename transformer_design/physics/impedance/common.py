"""Shared reactance calibration helpers (HC, KK, Rogowski factor)."""
from __future__ import annotations

import math

from ...domain import TransformerSpec, ProcessConfig, WindingType, FidelityMode, WindingGeometry
from ..numerics import vba_int, vba_cint


def auto_reactance_calib_kk(spec: TransformerSpec, config: ProcessConfig) -> float:
    """Empirical reactance calibration factor KK from V83 L946-983."""
    if config.kk_override is not None and config.kk_override > 0.0:
        return float(config.kk_override)
    p = spec.capacity_kva
    if config.lv_winding_type == WindingType.FOIL:
        kk = 0.96
        if p >= 100: kk = 0.98
        if p > 315: kk = 1.00
        if p > 400: kk = 1.01
        if p > 500: kk = 1.02
        if p > 630: kk = 1.03
        if p > 800: kk = 1.05
        if p > 1000: kk = 1.07
        if p > 1250: kk = 1.08
    else:
        kk = 0.96
        if p >= 100: kk = 1.00
        if p == 315: kk = 1.02
        if p > 315: kk = 1.03
        if p > 400: kk = 1.04
        if p > 500: kk = 1.06
        if p > 630: kk = 1.08
        if p > 800: kk = 1.10
        if p > 1000: kk = 1.12
        if p > 1250: kk = 1.15
    if spec.lv_line_voltage_v > 1000.0:
        kk = 1.02
    return kk


def compute_reactance_height_cm(
    lv_geom: WindingGeometry, hv_geom: WindingGeometry, config: ProcessConfig
) -> float:
    """Compute effective reactance height HC (cm) per V83 L914-916."""
    h1_eff = hv_geom.axial_height_mm - (hv_geom.conductor_width_mm + hv_geom.turn_insulation_mm) * hv_geom.axial_strands
    if config.lv_winding_type == WindingType.FOIL:
        raw_hc = (h1_eff + lv_geom.axial_height_mm) * 0.1 / 2.0
        if config.fidelity == FidelityMode.LEGACY_V83:
            return vba_cint(raw_hc * 100.0) / 100.0
        return raw_hc

    b4 = lv_geom.axial_strands
    if b4 == 4 and lv_geom.layers_total > 1:
        h2_eff = lv_geom.axial_height_mm - (lv_geom.conductor_width_mm + lv_geom.turn_insulation_mm) * 2.0
        return (h1_eff + h2_eff) * 0.1 / 2.0

    h2_eff = lv_geom.axial_height_mm - (lv_geom.conductor_width_mm + lv_geom.turn_insulation_mm) * b4
    raw_hc = (h1_eff + h2_eff) * 0.1 / 2.0
    if config.fidelity == FidelityMode.LEGACY_V83:
        return vba_int(raw_hc * 100.0) / 100.0
    return raw_hc


def compute_rogowski_factor(
    lv_geom: WindingGeometry,
    hv_geom: WindingGeometry,
    cz_mm: float,
    hc_cm: float,
    fidelity: FidelityMode,
) -> float:
    pi_v = 3.14159 if fidelity == FidelityMode.LEGACY_V83 else math.pi
    raw_pp = 1.0 - (lv_geom.radial_build_total_mm + hv_geom.radial_build_total_mm + cz_mm - 0.25) * 0.1 / (pi_v * hc_cm)
    if fidelity == FidelityMode.LEGACY_V83:
        return vba_int(raw_pp * 1000.0) / 1000.0
    return raw_pp
