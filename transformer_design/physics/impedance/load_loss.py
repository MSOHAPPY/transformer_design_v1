"""Stage 6b: Copper DC losses and stray/eddy load loss multiplier KP."""
from __future__ import annotations

from typing import Tuple

from ...domain import TransformerSpec, ProcessConfig, FidelityMode, ElectricalBase, WindingGeometry
from ..numerics import vba_round_half_up


def auto_stray_loss_factor_kp(spec: TransformerSpec, config: ProcessConfig) -> float:
    """Standard V83 capacity-stepped stray loss multiplier KP (L888-902)."""
    if config.kp_override is not None and config.kp_override > 0.0:
        return float(config.kp_override)
    p = spec.capacity_kva
    kp = 1.02
    if p > 100:
        kp = 1.04
    if p > 200:
        kp = 1.05
    if p > 315:
        kp = 1.06
    if p > 400:
        kp = 1.07
    if p >= 630:
        kp = 1.10
    if p >= 800:
        kp = 1.12
    if p >= 1000:
        kp = 1.15
    if p >= 1250:
        kp = 1.18
    if p >= 1600:
        kp = 1.20
    if spec.lv_line_voltage_v > 1000.0 and p > 250.0:
        kp = 1.05
    return kp


def compute_load_loss(
    spec: TransformerSpec,
    electrical: ElectricalBase,
    lv_geom: WindingGeometry,
    hv_geom: WindingGeometry,
    config: ProcessConfig,
) -> Tuple[float, float, float, float, float]:
    """Return (p1_hv_rated_w, p5_hv_min_tap_w, p2_lv_w, kp, pk_w)."""
    p1 = 3.0 * (electrical.i_hv_phase_a ** 2) * hv_geom.dc_resistance_rated_ohm
    p5 = 3.0 * (electrical.i_hv_min_tap_a ** 2) * hv_geom.dc_resistance_min_tap_ohm
    p2 = 3.0 * (electrical.i_lv_phase_a ** 2) * lv_geom.dc_resistance_rated_ohm
    kp = auto_stray_loss_factor_kp(spec, config)
    raw_pk = kp * (p1 + p2)
    pk = float(vba_round_half_up(raw_pk)) if config.fidelity == FidelityMode.LEGACY_V83 else raw_pk
    return p1, p5, p2, kp, pk
