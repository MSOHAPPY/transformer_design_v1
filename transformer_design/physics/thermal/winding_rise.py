"""Stage 7a: LV & HV winding-to-oil temperature rise calculation."""
from __future__ import annotations

import math

from ...domain import (
    TransformerSpec,
    ProcessConfig,
    WindingType,
    FidelityMode,
    CoreSectionState,
    WindingGeometry,
    WindingThermalState,
)
from ..numerics import vba_int, vba_round_half_up


class LayerWindingThermalModel:
    """Oil-immersed layer/foil winding-to-oil temperature rise model."""

    def compute_lv_thermal(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        lv_geom: WindingGeometry,
        lv_dc_loss_w: float,
        config: ProcessConfig,
    ) -> WindingThermalState:
        fid = config.fidelity
        is_foil = config.lv_winding_type == WindingType.FOIL
        pi_v = 3.1416 if fid == FidelityMode.LEGACY_V83 else math.pi
        doo = core_section.diameter_mm
        lb0 = core_section.oblong_extension_mm

        if is_foil:
            h22 = lv_geom.axial_height_mm
        else:
            h22 = lv_geom.axial_height_mm - (lv_geom.conductor_width_mm + lv_geom.turn_insulation_mm) * lv_geom.axial_strands

        cc2 = lv_geom.duct_count
        if cc2 == 0.0:
            km2 = 0.0
            ms2 = 1.5
        elif cc2 == 0.5:
            km2 = 0.75 * doo / (doo + lb0)
            ms2 = 2.5
        else:
            km2 = 1.0
            ms2 = 3.5

        _, rc2 = lv_geom.eq_radii_mm
        sx2n = 3.0 * lv_geom.inner_diam_eq_mm * pi_v * 0.5 * h22 * 1e-6
        sx2c = 0.0 if cc2 == 0.0 else 3.0 * rc2 * 2.0 * pi_v * 1.7 * km2 * h22 * 1e-6
        sx2w = 3.0 * lv_geom.outer_diam_eq_mm * pi_v * 0.85 * h22 * 1e-6
        sx2 = sx2n + sx2c + sx2w

        q2 = lv_dc_loss_w / sx2
        raw_td = 0.065 * (q2 ** 0.8)
        td = vba_round_half_up(raw_td * 100.0) * 0.01 if fid == FidelityMode.LEGACY_V83 else raw_td

        m2 = lv_geom.layers_total
        jba2 = lv_geom.turn_insulation_mm
        j2 = lv_geom.layer_insulation_mm
        jj4, jj6 = lv_geom.segment_insulation_mm

        if fid == FidelityMode.LEGACY_V83:
            # Replicate V83 L1027 (note JJ2 index bug only manifests when U2 >= 1000V and graded)
            jc2 = (jba2 + lv_geom.graded_insulation_index / (m2 - 1)) if (config.clearances.graded_insulation and m2 > 1) else (jba2 + j2)
            jc2_cap = min(jc2, 0.64)
            tc2 = vba_round_half_up(0.002 * jc2_cap * (m2 - 2.0 * ms2) * q2 * 100.0) * 0.01
            tj2 = vba_round_half_up(0.002 * (jba2 + j2 - 0.64) * (m2 - ms2) * q2 * 100.0) * 0.01
            if spec.lv_line_voltage_v < 1000.0:
                tc2, tj2 = 0.0, 0.0
            if is_foil:
                tc2 = vba_round_half_up(0.0015 * j2 * (m2 - 2.0 * ms2) * q2 * 100.0) * 0.01
        else:
            # Bug fix #12.5: use actual insulation thickness in mm (jj4 + jj6) instead of table index JJ2
            if is_foil:
                tc2 = 0.0015 * j2 * (m2 - 2.0 * ms2) * q2
                tj2 = 0.0
            elif spec.lv_line_voltage_v < 1000.0:
                tc2, tj2 = 0.0, 0.0
            else:
                if config.clearances.graded_insulation and m2 > 1:
                    eff_layer_ins = (jj4 + jj6) / max(1, m2 - 1)
                else:
                    eff_layer_ins = j2
                jc2_full = jba2 + eff_layer_ins
                jc2_cap = min(jc2_full, 0.64)
                tc2 = 0.002 * jc2_cap * (m2 - 2.0 * ms2) * q2
                tj2 = 0.002 * (jc2_full - 0.64) * (m2 - ms2) * q2

        tc2 = max(0.0, tc2)
        tj2 = 0.0 if m2 == 2 else max(0.0, tj2)
        t2 = td + tj2 + tc2

        return WindingThermalState(
            role="LV",
            inner_surface_m2=sx2n,
            duct_equiv_coeff=km2,
            duct_surface_m2=sx2c,
            outer_surface_m2=sx2w,
            total_surface_m2=sx2,
            heat_flux_w_m2=q2,
            base_temp_rise_k=td,
            layer_correction_k=tc2,
            insulation_correction_k=tj2,
            total_temp_rise_k=t2,
        )

    def compute_hv_thermal(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        hv_geom: WindingGeometry,
        hv_dc_loss_rated_w: float,
        hv_dc_loss_min_tap_w: float,
        config: ProcessConfig,
    ) -> WindingThermalState:
        fid = config.fidelity
        pi_v = 3.1416 if fid == FidelityMode.LEGACY_V83 else math.pi
        doo = core_section.diameter_mm
        lb0 = core_section.oblong_extension_mm
        h1 = hv_geom.axial_height_mm
        cc1 = hv_geom.duct_count
        _, rc1, rc3, _ = hv_geom.eq_radii_mm

        if cc1 == 0.0:
            km1, ms1 = 0.0, 1.0
            sx1c = 0.0
        elif cc1 == 0.5:
            km1, ms1 = 0.75 * doo / (doo + lb0), 2.0
            sx1c = 3.0 * rc1 * 2.0 * pi_v * 1.7 * km1 * h1 * 1e-6
        elif cc1 == 1.0:
            km1, ms1 = 1.0, 3.0
            sx1c = 3.0 * rc1 * 2.0 * pi_v * 1.7 * km1 * h1 * 1e-6
        elif cc1 == 0.75:
            km1, ms1 = 0.75 * doo / (doo + lb0), 2.75
            sx1c = 3.0 * (rc1 * 2.0 + rc3 * 2.0) * pi_v * 1.7 * km1 * h1 * 1e-6
        else:
            km1, ms1 = 1.0, 5.0
            sx1c = 3.0 * (rc1 * 2.0 + rc3 * 2.0) * pi_v * 1.7 * km1 * h1 * 1e-6

        sx1n = 0.0
        sx1w = 3.0 * hv_geom.outer_diam_eq_mm * pi_v * h1 * 1e-6
        sx1 = sx1n + sx1c + sx1w

        loss_for_thermal = (
            hv_dc_loss_min_tap_w
            if (spec.neg_tap_steps * spec.tap_step_pct > 5.0)
            else hv_dc_loss_rated_w
        )
        q1 = float(vba_int(loss_for_thermal / sx1)) if fid == FidelityMode.LEGACY_V83 else (loss_for_thermal / sx1)

        raw_tg = 0.065 * (q1 ** 0.8)
        tg = vba_round_half_up(raw_tg * 100.0) * 0.01 if fid == FidelityMode.LEGACY_V83 else raw_tg

        m1 = hv_geom.layers_total
        _, _, m3 = hv_geom.layer_split
        _, jj3 = hv_geom.segment_insulation_mm
        j1 = hv_geom.layer_insulation_mm

        # Requirement #13.3: LEGACY_V83 keeps hardcoded 0.45; ACCURATE uses actual turn insulation JBA1
        # Bug fix #12.6: guard M3 <= 1 against division by zero
        base_turn_ins = 0.45 if fid == FidelityMode.LEGACY_V83 else hv_geom.turn_insulation_mm
        if config.clearances.graded_insulation:
            layer_ins_avg = (jj3 / (m3 - 1)) if m3 > 1 else j1
            jc = base_turn_ins + layer_ins_avg
        else:
            jc = base_turn_ins + j1

        raw_tj = 0.002 * (jc - 0.64) * (m1 - ms1) * q1
        tj = max(0.0, vba_round_half_up(raw_tj * 100.0) * 0.01 if fid == FidelityMode.LEGACY_V83 else raw_tj)

        jc_cap = min(jc, 0.64)
        raw_tc = 0.002 * jc_cap * (m1 - 2.0 * ms1) * q1
        tc = vba_round_half_up(raw_tc * 100.0) * 0.01 if fid == FidelityMode.LEGACY_V83 else max(0.0, raw_tc)

        t1 = tg + tj + tc

        return WindingThermalState(
            role="HV",
            inner_surface_m2=sx1n,
            duct_equiv_coeff=km1,
            duct_surface_m2=sx1c,
            outer_surface_m2=sx1w,
            total_surface_m2=sx1,
            heat_flux_w_m2=q1,
            base_temp_rise_k=tg,
            layer_correction_k=tc,
            insulation_correction_k=tj,
            total_temp_rise_k=t1,
        )
