"""Stage 1: Nameplate electrical port conversion (voltages, taps, phase currents)."""
from __future__ import annotations

import math

from ..domain import TransformerSpec, ProcessConfig, FidelityMode, ElectricalBase
from .numerics import vba_round_half_up


def compute_electrical_base(spec: TransformerSpec, config: ProcessConfig) -> ElectricalBase:
    """Compute HV/LV connection flags, tap voltages, and phase currents."""
    hv_conn = spec.vector_group.hv_connection
    lv_conn = spec.vector_group.lv_connection

    u1 = spec.hv_line_voltage_v
    u2 = spec.lv_line_voltage_v
    tap_pos_ratio = 1.0 + spec.pos_tap_steps * spec.tap_step_pct / 100.0
    tap_neg_ratio = 1.0 - spec.neg_tap_steps * spec.tap_step_pct / 100.0

    u3 = u1 * tap_pos_ratio
    u5 = u1 * tap_neg_ratio

    # Preserve GB standard tap snapping from V83 (L272-275)
    if abs(tap_pos_ratio - 1.05) < 1e-9 and spec.pos_tap_steps == spec.neg_tap_steps:
        if u1 == 6000.0:
            u3, u5 = 6300.0, 5700.0
        elif u1 == 6300.0:
            u3, u5 = 6600.0, 6000.0
        elif u1 == 10500.0:
            u3, u5 = 11000.0, 10000.0
        elif u1 == 11000.0:
            u3, u5 = 11550.0, 10450.0

    p_kva = spec.capacity_kva

    if config.fidelity == FidelityMode.LEGACY_V83:
        sqrt3 = 1.732
        if lv_conn == "d":
            i2 = vba_round_half_up(p_kva / (3.0 * u2) * 10000.0) * 0.1
        else:
            i2 = vba_round_half_up(p_kva / (sqrt3 * u2) * 10000.0) * 0.1

        if hv_conn == "D":
            i1 = vba_round_half_up(p_kva / (3.0 * u1) * 100000.0) * 0.01
            i5 = vba_round_half_up(p_kva / (3.0 * u5) * 100000.0) * 0.01
        else:
            i1 = vba_round_half_up(p_kva / (sqrt3 * u1) * 100000.0) * 0.01
            i5 = vba_round_half_up(p_kva / (sqrt3 * u5) * 100000.0) * 0.01
    else:
        sqrt3 = math.sqrt(3.0)
        p_va = p_kva * 1000.0
        i2 = p_va / (3.0 * u2) if lv_conn == "d" else p_va / (sqrt3 * u2)
        if hv_conn == "D":
            i1 = p_va / (3.0 * u1)
            i5 = p_va / (3.0 * u5)
        else:
            i1 = p_va / (sqrt3 * u1)
            i5 = p_va / (sqrt3 * u5)

    return ElectricalBase(
        hv_conn=hv_conn,
        lv_conn=lv_conn,
        u_hv_rated_v=u1,
        u_hv_max_tap_v=u3,
        u_hv_min_tap_v=u5,
        u_lv_rated_v=u2,
        i_hv_phase_a=i1,
        i_hv_min_tap_a=i5,
        i_lv_phase_a=i2,
    )
