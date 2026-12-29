"""Stage 6c (Plugin 1): V83-compatible short-circuit impedance model."""
from __future__ import annotations

import math

from ...domain import (
    TransformerSpec,
    ProcessConfig,
    FidelityMode,
    ElectricalBase,
    MagneticState,
    WindingGeometry,
)
from ..numerics import vba_int, vba_round_half_up
from .common import auto_reactance_calib_kk, compute_reactance_height_cm, compute_rogowski_factor


class LegacyV83ImpedanceModel:
    """Exact V83 leakage-area DM and reactance formula (paired with original KK)."""

    def compute_impedance(
        self,
        spec: TransformerSpec,
        electrical: ElectricalBase,
        magnetic: MagneticState,
        lv_geom: WindingGeometry,
        hv_geom: WindingGeometry,
        load_loss_w: float,
        config: ProcessConfig,
    ) -> dict[str, float | str]:
        fid = config.fidelity
        clr = config.clearances
        hc = compute_reactance_height_cm(lv_geom, hv_geom, config)

        def trunc3(v: float) -> float:
            return vba_int(v * 1000.0) / 1000.0 if fid == FidelityMode.LEGACY_V83 else v

        r2, rc2 = lv_geom.eq_radii_mm
        f2 = lv_geom.radial_build_copper_mm
        m4, m6 = lv_geom.layer_split
        jba2 = lv_geom.turn_insulation_mm
        cc2 = lv_geom.duct_count
        c2 = lv_geom.duct_width_mm
        c22 = lv_geom.eff_duct_width_mm

        if cc2 == 0.0:
            d2 = trunc3((f2 - jba2) * r2 * 0.01 / 3.0)
            dc2 = 0.0
        else:
            d2 = trunc3((f2 - jba2 * 2.0) * r2 * 0.01 / 3.0)
            duct_w = c22 if cc2 == 0.5 else c2
            dc2 = trunc3((duct_w + jba2) * ((m6 / (m4 + m6)) ** 2) * rc2 * 0.01)

        cz = clr.lv_to_hv_gap_mm
        rz = lv_geom.outer_diam_eq_mm / 2.0 + cz / 2.0
        jba1 = hv_geom.turn_insulation_mm
        dz = trunc3((cz + jba2 / 2.0 + jba1 / 2.0) * rz * 0.01)

        r5, rc1, rc3, r3 = hv_geom.eq_radii_mm
        f5, f7, f3 = hv_geom.segment_thickness_mm
        m5, m7, m3 = hv_geom.layer_split
        cc1 = hv_geom.duct_count
        c1 = hv_geom.duct_width_mm
        c11 = hv_geom.eff_duct_width_mm
        n1 = magnetic.hv_turns_rated
        n9 = hv_geom.turns_per_layer
        a1 = hv_geom.conductor_thickness_mm
        j1 = hv_geom.layer_insulation_mm
        tap_pos_frac = spec.pos_tap_steps * spec.tap_step_pct / 100.0

        d3 = trunc3((f3 - jba1 - n1 * tap_pos_frac * (a1 + jba1 + j1) / n9) * r3 * 0.01 / 3.0)
        if cc1 == 0.0:
            d5, dc1, dc3 = 0.0, 0.0, 0.0
        elif cc1 in (0.5, 1.0):
            d5 = trunc3((f5 - jba1) * r5 * 0.01 / 3.0)
            duct_w = c11 if cc1 == 0.5 else c1
            dc1 = trunc3((duct_w + jba1) * (((m3 * n9 - n1 * tap_pos_frac) / n1) ** 2) * rc1 * 0.01)
            dc3 = 0.0
        else:
            d5 = trunc3((f5 + f7 - jba1) * r5 * 0.01 / 3.0)
            dc1 = trunc3((c11 + jba1) * (((m5 + m7) * n9 / n1) ** 2) * rc1 * 0.01)
            dc3 = trunc3((c11 + jba1) * (((m3 * n9 - n1 * tap_pos_frac) / n1) ** 2) * rc3 * 0.01)

        dm = d2 + dc1 + dc2 + dc3 + d3 + d5 + dz
        pp = compute_rogowski_factor(lv_geom, hv_geom, cz, hc, fid)
        kk = auto_reactance_calib_kk(spec, config)

        base_const = 24.8 if fid == FidelityMode.LEGACY_V83 else (4.0 * (math.pi ** 2) * 50.0 * (4.0 * math.pi * 1e-7) * 1e4)
        freq_ratio = spec.frequency_hz / 50.0
        ux = base_const * freq_ratio * magnetic.lv_turns * electrical.i_lv_phase_a * dm * pp * kk / (hc * magnetic.volts_per_turn_v * 10000.0)
        ur = load_loss_w / (10.0 * spec.capacity_kva)
        raw_uk = math.hypot(ux, ur)
        uk = vba_round_half_up(raw_uk * 100.0) * 0.01 if fid == FidelityMode.LEGACY_V83 else raw_uk

        return {
            "impedance_model": "legacy_v83",
            "reactance_height_cm": hc,
            "rogowski_factor": pp,
            "reactance_calib_factor_kk": kk,
            "leakage_d2_cm2": d2,
            "leakage_dc2_cm2": dc2,
            "leakage_dz_cm2": dz,
            "leakage_d5_cm2": d5,
            "leakage_dc1_cm2": dc1,
            "leakage_dc3_cm2": dc3,
            "leakage_d3_cm2": d3,
            "leakage_area_total_cm2": dm,
            "ux_pct": ux,
            "ur_pct": ur,
            "uk_pct": uk,
        }
