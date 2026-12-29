"""Stage 6c (Plugin 2): Exact piecewise-trapezoidal MMF energy integral impedance model."""
from __future__ import annotations

import math

from ...domain import (
    TransformerSpec,
    ProcessConfig,
    ElectricalBase,
    MagneticState,
    WindingGeometry,
)
from .common import auto_reactance_calib_kk, compute_reactance_height_cm, compute_rogowski_factor


class ExactMMFImpedanceModel:
    """Computes exact radial leakage-flux area integral int( (MMF(r)/NI)^2 * r dr ) (cm^2).

    Fixes all three physical distortions identified in V83 DM:
    1. LV duct MMF uses inner fraction M4/M2 (near core) instead of outer M6/M2;
    2. Split winding sections use exact trapezoidal integral (alpha1^2 + alpha1*alpha2 + alpha2^2)/3;
    3. HV duct & outer-section MMF uses actual rated turns N1 without ghost turns from unfilled outer layer.
    """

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
        clr = config.clearances
        hc = compute_reactance_height_cm(lv_geom, hv_geom, config)
        r2, rc2 = lv_geom.eq_radii_mm
        f4, f6 = lv_geom.segment_thickness_mm
        m4, m6 = lv_geom.layer_split
        jba2 = lv_geom.turn_insulation_mm
        cc2 = lv_geom.duct_count
        c22 = lv_geom.eff_duct_width_mm

        # --- LV side: MMF rises from 0 at core side to 1 at main gap ---
        if cc2 == 0.0:
            d2 = (lv_geom.radial_build_copper_mm - jba2) * r2 * 0.01 / 3.0
            dc2 = 0.0
        else:
            alpha_lv = m4 / (m4 + m6)
            r_lv_in = lv_geom.inner_diam_eq_mm / 2.0 + f4 / 2.0
            r_lv_out = lv_geom.inner_diam_eq_mm / 2.0 + f4 + c22 + f6 / 2.0
            f4_eff = max(0.0, f4 - jba2)
            f6_eff = max(0.0, f6 - jba2)
            d_lv_in = f4_eff * r_lv_in * (alpha_lv ** 2 / 3.0) * 0.01
            dc2 = (c22 + jba2) * rc2 * (alpha_lv ** 2) * 0.01
            d_lv_out = f6_eff * r_lv_out * ((1.0 + alpha_lv + alpha_lv ** 2) / 3.0) * 0.01
            d2 = d_lv_in + d_lv_out

        # --- Main gap CZ: MMF = 1.0 ---
        cz = clr.lv_to_hv_gap_mm
        rz = lv_geom.outer_diam_eq_mm / 2.0 + cz / 2.0
        jba1 = hv_geom.turn_insulation_mm
        dz = (cz + jba2 / 2.0 + jba1 / 2.0) * rz * 0.01

        # --- HV side: MMF falls from 1.0 at main gap to 0 at outer surface ---
        r5, rc1, rc3, r3 = hv_geom.eq_radii_mm
        f5, f7, f3 = hv_geom.segment_thickness_mm
        m5, m7, m3 = hv_geom.layer_split
        cc1 = hv_geom.duct_count
        c11 = hv_geom.eff_duct_width_mm
        n1 = float(magnetic.hv_turns_rated)
        n9 = float(hv_geom.turns_per_layer)
        a1 = hv_geom.conductor_thickness_mm
        j1 = hv_geom.layer_insulation_mm
        tap_pos_frac = spec.pos_tap_steps * spec.tap_step_pct / 100.0
        f3_eff = max(0.0, f3 - jba1 - n1 * tap_pos_frac * (a1 + jba1 + j1) / n9)

        if cc1 == 0.0:
            d5, dc1, dc3 = 0.0, 0.0, 0.0
            d3 = f3_eff * r3 * 0.01 / 3.0
        elif cc1 in (0.5, 1.0):
            # Inner M5 layers carry m5*n9 turns; outer M3 carries remaining (N1 - m5*n9) rated turns
            n_in = min(n1, m5 * n9)
            alpha1 = max(0.0, (n1 - n_in) / n1)
            f5_eff = max(0.0, f5 - jba1)
            d5 = f5_eff * r5 * ((1.0 + alpha1 + alpha1 ** 2) / 3.0) * 0.01
            dc1 = (c11 + jba1) * rc1 * (alpha1 ** 2) * 0.01
            dc3 = 0.0
            d3 = f3_eff * r3 * (alpha1 ** 2 / 3.0) * 0.01
        else:
            # Two ducts (CC1 = 0.75 or 2): inner F5 -> duct1 (RC1) -> mid F7 -> duct2 (RC3) -> outer F3
            n_seg1 = min(n1, m5 * n9)
            n_seg2 = min(max(0.0, n1 - n_seg1), m7 * n9)
            alpha1 = max(0.0, (n1 - n_seg1) / n1)
            alpha2 = max(0.0, (n1 - n_seg1 - n_seg2) / n1)
            r_f5 = hv_geom.inner_diam_eq_mm / 2.0 + f5 / 2.0
            r_f7 = rc1 + c11 / 2.0 + f7 / 2.0
            f5_eff = max(0.0, f5 - jba1)
            f7_eff = max(0.0, f7 - jba1)
            d5_seg = f5_eff * r_f5 * ((1.0 + alpha1 + alpha1 ** 2) / 3.0) * 0.01
            d7_seg = f7_eff * r_f7 * ((alpha1 ** 2 + alpha1 * alpha2 + alpha2 ** 2) / 3.0) * 0.01
            d5 = d5_seg + d7_seg
            dc1 = (c11 + jba1) * rc1 * (alpha1 ** 2) * 0.01
            dc3 = (c11 + jba1) * rc3 * (alpha2 ** 2) * 0.01
            d3 = f3_eff * r3 * (alpha2 ** 2 / 3.0) * 0.01

        dm = d2 + dc1 + dc2 + dc3 + d3 + d5 + dz
        pp = compute_rogowski_factor(lv_geom, hv_geom, cz, hc, config.fidelity)
        kk = auto_reactance_calib_kk(spec, config)

        base_const = 4.0 * (math.pi ** 2) * spec.frequency_hz * (4.0 * math.pi * 1e-7) * 1e4
        ux = base_const * magnetic.lv_turns * electrical.i_lv_phase_a * dm * pp * kk / (hc * magnetic.volts_per_turn_v * 10000.0)
        ur = load_loss_w / (10.0 * spec.capacity_kva)
        uk = math.hypot(ux, ur)

        return {
            "impedance_model": "exact_mmf",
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
