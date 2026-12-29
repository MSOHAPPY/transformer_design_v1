"""Stage 4: Concentric LV and HV winding layout models (foil, flat wire, round wire)."""
from __future__ import annotations

import math

from ...data_loader import EngineeringDatabase
from ...domain import (
    TransformerSpec,
    ProcessConfig,
    DesignVariables,
    WindingType,
    FidelityMode,
    ElectricalBase,
    CoreSectionState,
    MagneticState,
    WindingGeometry,
)
from ..numerics import vba_int, vba_cint, vba_round_half_up
from .base import (
    calc_wire_area_mm2,
    calc_resistivity_ohm_mm2_m,
    calc_layer_insulation_sc101b,
    lookup_graded_insulation_sheets,
    calc_insulation_weight_factor,
)


class ConcentricWindingModel:
    """Concentric cylindrical winding model covering foil, flat wire, and round wire."""

    def build_lv(
        self,
        electrical: ElectricalBase,
        core_section: CoreSectionState,
        magnetic: MagneticState,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> WindingGeometry:
        """Build inner (LV) winding geometry, length, resistance, and conductor mass."""
        clr = config.clearances
        fid = config.fidelity
        is_foil = config.lv_winding_type == WindingType.FOIL

        a2 = float(variables.lv_wire_thickness_mm)
        b2 = float(variables.lv_wire_width_mm)
        n2 = int(magnetic.lv_turns)

        if is_foil:
            a4, b4 = 1, 1
            m2 = n2
            jba2 = 0.0
            h2 = b2
            n8 = 1.0
        else:
            a4 = int(variables.lv_radial_strands)
            b4 = int(variables.lv_axial_strands)
            m2 = int(variables.lv_layers)
            jba2 = float(clr.lv_turn_insulation_mm)
            if config.lv_winding_type == WindingType.ROUND_WIRE:
                b2 = a2
            base_turns = n2 / m2 + 1.0
            if a4 > 1 and m2 > 1:
                raw_h2 = (base_turns * (b2 + jba2) * b4 + (b2 + jba2)) * clr.lv_axial_factor
            else:
                raw_h2 = base_turns * (b2 + jba2) * b4 * clr.lv_axial_factor
            h2 = float(vba_round_half_up(raw_h2)) if fid == FidelityMode.LEGACY_V83 else raw_h2

            n8_half = vba_int(n2 / m2 * 2.0) / 2.0
            n8 = n8_half + 0.5 if (n2 / m2) > n8_half else n8_half

        s2 = calc_wire_area_mm2(config.lv_winding_type, a2, b2, fid)
        s2_total = s2 * a4 * b4
        if fid == FidelityMode.LEGACY_V83:
            im = vba_round_half_up(electrical.i_lv_phase_a / s2_total * 1000.0) * 0.001
        else:
            im = electrical.i_lv_phase_a / s2_total

        # Layer voltage & insulation (SC101B)
        uc2 = 2.0 * n8 * magnetic.volts_per_turn_v
        j0_2, jj2 = calc_layer_insulation_sc101b(uc2, fid)
        j2 = 0.16 if is_foil else j0_2 * 0.08

        # Radial geometry
        doo = core_section.diameter_mm
        lb0 = core_section.oblong_extension_mm
        pi_v = 3.14159 if fid == FidelityMode.LEGACY_V83 else math.pi

        d22d = doo + clr.core_to_lv_mm * 2.0
        d22c = doo + clr.core_to_lv_mm * 2.0 + lb0
        yz22 = d22d * pi_v + lb0 * 2.0
        d22 = yz22 / pi_v

        cc2 = float(variables.lv_duct_count)
        c2 = 0.0 if cc2 == 0.0 else float(clr.lv_duct_width_mm)

        def round_half_mm(val: float) -> float:
            if fid == FidelityMode.LEGACY_V83:
                return vba_round_half_up(val * 2.0) / 2.0
            return round(val * 2.0) / 2.0

        if cc2 == 0.0:
            c22 = 0.0
            m4, m6 = m2, 0
            jj4 = 0.0 if m2 == 1 else (m2 - 1) * j2
            jj6 = 0.0
            f4 = round_half_mm((m2 * (a2 + jba2) * a4 + jj4) * clr.lv_radial_factor)
            f6 = 0.0
            f2 = f4
            f22 = f4
            r2 = d22 / 2.0 + f22 / 2.0
            rc2 = 0.0
            d44d = d22d + f2 * 2.0
            d44c = d22c + f2 * 2.0
        elif cc2 == 0.5:
            c22 = (c2 * 0.75 + 1.0 * 0.25) * doo / (doo + lb0)
            if m2 in (1, 2):
                m4 = m2 // 2 if m2 == 2 else 1
                m6 = m2 - m4
                jj4, jj6 = 0.0, 0.0
            else:
                m6 = vba_int(m2 * 0.5)
                m4 = m2 - m6
                jj4 = (m4 - 1) * j2
                jj6 = (m6 - 1) * j2
            f6 = round_half_mm((m6 * (a2 + jba2) * a4 + jj6) * clr.lv_radial_factor)
            f4 = round_half_mm((m4 * (a2 + jba2) * a4 + jj4) * clr.lv_radial_factor)
            f2 = f4 + f6
            f22 = f4 + f6 + c22
            r2 = d22 / 2.0 + f22 / 2.0
            rc2 = d22 / 2.0 + f4 + c22 / 2.0
            d44d = d22d + (f2 + 1.0) * 2.0
            d44c = d22c + (f2 + c2) * 2.0
        elif cc2 == 1.0:
            c22 = c2
            if m2 in (1, 2):
                m4 = m2 // 2 if m2 == 2 else 1
                m6 = m2 - m4
                jj4, jj6 = 0.0, 0.0
            else:
                m6 = vba_int(m2 * 0.5)
                m4 = m2 - m6
                jj4 = (m4 - 1) * j2
                jj6 = (m6 - 1) * j2
            f6 = round_half_mm((m6 * (a2 + jba2) * a4 + jj6) * clr.lv_radial_factor)
            f4 = round_half_mm((m4 * (a2 + jba2) * a4 + jj4) * clr.lv_radial_factor)
            f2 = f4 + f6
            f22 = f4 + f6 + c2
            r2 = d22 / 2.0 + f22 / 2.0
            rc2 = d22 / 2.0 + f4 + c2 / 2.0
            d44d = d22d + (f2 + c2) * 2.0
            d44c = d22c + (f2 + c2) * 2.0
        else:
            raise ValueError(f"Unsupported LV duct count CC2={cc2} (expected 0, 0.5, 1)")

        d44 = (d22 / 2.0 + f22) * 2.0

        # Mean turn length, total length (with explicit lv_lead_allowance_m), resistance
        if fid == FidelityMode.LEGACY_V83:
            lm2 = vba_int(6.283 * r2) / 1000.0
            ln2 = vba_int((n2 * lm2 + config.lv_lead_allowance_m) * 10.0) / 10.0
        else:
            lm2 = 2.0 * math.pi * r2 / 1000.0
            ln2 = n2 * lm2 + config.lv_lead_allowance_m

        rho_e = calc_resistivity_ohm_mm2_m(config.lv_material, config.reference_temp_c, db, fid)
        rd = ln2 * rho_e / s2_total

        # Conductor weight
        rho_m = float(db.conductors[config.lv_material.value]["density_g_cm3"])
        g2 = rho_m * ln2 * s2_total * 3.0 * 0.001
        kb = calc_insulation_weight_factor(
            config.lv_material, config.lv_winding_type, a2, b2, jba2, s2
        )
        if is_foil:
            g4 = g2
        elif fid == FidelityMode.LEGACY_V83:
            g4 = vba_round_half_up(kb * g2 * 10.0) / 10.0
        else:
            g4 = kb * g2

        # Preliminary end insulation (finalized with HV height)
        h1_est = h2 if is_foil else h2 - clr.end_insulation_diff_mm * 2.0
        h22d = ((h1_est + clr.hv_end_insulation_mm * 2.0) - h2) / 2.0

        return WindingGeometry(
            role="LV",
            material=config.lv_material.value,
            winding_type=config.lv_winding_type.value,
            turns_rated=n2,
            turns_max=n2,
            turns_min=n2,
            layers_total=m2,
            turns_per_layer=n8,
            last_layer_turns=n8,
            layer_split=(m4, m6),
            segment_thickness_mm=(f4, f6),
            conductor_thickness_mm=a2,
            conductor_width_mm=b2,
            insulated_diameter_mm=0.0,
            turn_insulation_mm=jba2,
            radial_strands=a4,
            axial_strands=b4,
            wire_area_mm2=s2,
            total_conductor_area_mm2=s2_total,
            current_density_a_mm2=im,
            axial_height_mm=h2,
            end_insulation_mm=h22d,
            duct_count=cc2,
            duct_width_mm=c2,
            eff_duct_width_mm=c22,
            layer_voltage_v=uc2,
            layer_insulation_sheets=j0_2,
            layer_insulation_mm=j2,
            graded_insulation_index=jj2,
            segment_insulation_mm=(jj4, jj6),
            inner_diam_window_mm=d22d,
            outer_diam_window_mm=d44d,
            inner_diam_outside_mm=d22c,
            outer_diam_outside_mm=d44c,
            inner_diam_eq_mm=d22,
            outer_diam_eq_mm=d44,
            radial_build_copper_mm=f2,
            radial_build_total_mm=f22,
            eq_radii_mm=(r2, rc2),
            mean_turn_lengths_m=(lm2,),
            wire_length_rated_m=ln2,
            wire_length_max_m=ln2,
            wire_length_min_m=ln2,
            dc_resistance_rated_ohm=rd,
            dc_resistance_min_tap_ohm=rd,
            net_weight_kg=g2,
            gross_weight_kg=g4,
        )

    def build_hv(
        self,
        spec: TransformerSpec,
        electrical: ElectricalBase,
        core_section: CoreSectionState,
        magnetic: MagneticState,
        lv_geom: WindingGeometry,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> WindingGeometry:
        """Build outer (HV) winding geometry, layers, ducts, length, resistance, and mass."""
        clr = config.clearances
        fid = config.fidelity
        is_round = config.hv_winding_type == WindingType.ROUND_WIRE
        lv_is_foil = config.lv_winding_type == WindingType.FOIL

        a1 = float(variables.hv_wire_thickness_mm)
        if is_round:
            b1 = a1
            a01 = float(variables.hv_insulated_diameter_mm)
            if a01 <= a1:
                a01 = a1 + clr.hv_turn_insulation_mm
            if fid == FidelityMode.LEGACY_V83:
                jba1 = vba_cint((a01 - a1) * 100.0) * 0.01
            else:
                jba1 = a01 - a1
        else:
            b1 = float(variables.hv_wire_width_mm)
            a01 = 0.0
            jba1 = float(clr.hv_turn_insulation_mm)

        # Bug fix #12.1: V83 L267 overwrote A3=1, B3=1 unconditionally
        if fid == FidelityMode.LEGACY_V83:
            a3, b3 = 1, 1
        else:
            a3 = max(1, int(variables.hv_radial_strands))
            b3 = max(1, int(variables.hv_axial_strands))

        s1 = calc_wire_area_mm2(config.hv_winding_type, a1, b1, fid)
        s1_total = s1 * a3 * b3
        if fid == FidelityMode.LEGACY_V83:
            in1 = vba_round_half_up(electrical.i_hv_phase_a / s1_total * 1000.0) * 0.001
        else:
            in1 = electrical.i_hv_phase_a / s1_total

        # Axial height & turns per layer N9
        h2 = lv_geom.axial_height_mm
        if lv_is_foil:
            h1 = h2
            if fid == FidelityMode.LEGACY_V83:
                n9 = vba_cint(h1 / (b1 + jba1) / clr.hv_axial_factor - 1.0)
            else:
                n9 = int(round(h1 / ((b1 + jba1) * b3) / clr.hv_axial_factor - 1.0))
        else:
            h1 = h2 - clr.end_insulation_diff_mm * 2.0
            n9 = vba_int(h1 / ((b1 + jba1) * b3) / clr.hv_axial_factor - 1.0)
        n9 = max(1, n9)

        n1 = magnetic.hv_turns_rated
        n3 = magnetic.hv_turns_max_tap
        n5 = magnetic.hv_turns_min_tap

        m101 = n3 / (n9 + 1.0)
        m1 = vba_int(m101) + 1 if m101 > vba_int(m101) else int(m101)
        m1 = max(1, m1)
        last_layer_turns = float(n3 - n9 * (m1 - 1))

        # Layer voltage & insulation (SC101B)
        uc1 = 2.0 * n9 * magnetic.volts_per_turn_v
        j0_1, jj1 = calc_layer_insulation_sc101b(uc1, fid)
        j1 = j0_1 * 0.08

        # Radial buildup from LV outer + main gap CZ
        doo = core_section.diameter_mm
        lb0 = core_section.oblong_extension_mm
        cz = clr.lv_to_hv_gap_mm

        d11d = lv_geom.outer_diam_window_mm + cz * 2.0
        d11c = lv_geom.outer_diam_outside_mm + cz * 2.0
        d11 = lv_geom.outer_diam_eq_mm + cz * 2.0

        cc1 = float(variables.hv_duct_count)
        c1 = 0.0 if cc1 == 0.0 else float(clr.hv_duct_width_mm)
        graded = clr.graded_insulation

        def seg_ins(layers: int, add_mm: float) -> float:
            gaps = max(0, layers - 1)
            if graded:
                sheets = lookup_graded_insulation_sheets(gaps, j0_1, jj1, db, fid)
                return sheets * 0.08 + add_mm
            return gaps * j1 + add_mm

        def round_half_mm(val: float) -> float:
            if fid == FidelityMode.LEGACY_V83:
                return vba_round_half_up(val * 2.0) / 2.0
            return round(val * 2.0) / 2.0

        wire_rad_pitch = (a1 + jba1) * a3

        if cc1 == 0.0:
            c11 = 0.0
            m5, m7, m3 = 0, 0, m1
            jj5 = 0.0
            jj3 = seg_ins(m3, 0.16)
            f5, f7 = 0.0, 0.0
            f3 = round_half_mm((m3 * wire_rad_pitch + jj3) * clr.hv_radial_factor)
            f1 = f3
            f11 = f3
            r5, rc1, rc3 = 0.0, 0.0, 0.0
            r3 = d11 / 2.0 + f11 / 2.0
            d33d = d11d + f3 * 2.0
            d33c = d11c + f3 * 2.0
        elif cc1 in (0.5, 1.0):
            c11 = c1 if cc1 == 1.0 else (c1 * 0.75 + 1.0 * 0.25) * doo / (doo + lb0)
            m5 = vba_int(m1 / 3.0)
            m7 = 0
            m3 = m1 - m5
            jj5 = seg_ins(m5, 0.08)
            jj3 = seg_ins(m3, 0.08)
            f5 = round_half_mm((m5 * wire_rad_pitch + jj5) * clr.hv_radial_factor)
            f7 = 0.0
            f3 = round_half_mm((m3 * wire_rad_pitch + jj3) * clr.hv_radial_factor)
            f1 = f3 + f5
            f11 = f3 + f5 + c11
            r5 = d11 / 2.0 + f5 / 2.0
            rc1 = d11 / 2.0 + f5 + c11 / 2.0
            rc3 = 0.0
            r3 = rc1 + c11 / 2.0 + f3 / 2.0
            if cc1 == 0.5:
                d33d = d11d + (f1 + 1.0) * 2.0
                d33c = d11c + (f1 + c1) * 2.0
            else:
                d33d = d11d + f11 * 2.0
                d33c = d11c + f11 * 2.0
        elif cc1 in (0.75, 2.0):
            c11 = c1 if cc1 == 2.0 else (c1 * 0.75 + 1.0 * 0.25) * doo / (doo + lb0)
            m5 = vba_int(m1 / 3.0)
            m7 = m5
            m3 = m1 - m5 - m7
            jj5 = seg_ins(m5, 0.08)
            jj3 = seg_ins(m3, 0.08)
            f5 = round_half_mm((m5 * wire_rad_pitch + jj5) * clr.hv_radial_factor)
            f7 = round_half_mm((m7 * wire_rad_pitch + jj5) * clr.hv_radial_factor)
            f3 = round_half_mm((m3 * wire_rad_pitch + jj3) * clr.hv_radial_factor)
            f1 = f3 + f5 + f7
            f11 = f1 + c11 * 2.0
            rc1 = d11 / 2.0 + f5 + c11 / 2.0
            r5 = rc1  # M5 == M7 merged mean radius as in V83 L752
            rc3 = rc1 + c11 / 2.0 + f7 + c11 / 2.0
            r3 = rc3 + c11 / 2.0 + f3 / 2.0
            if cc1 == 0.75:
                d33d = d11d + (f1 + 2.0) * 2.0
                d33c = d11c + (f1 + c1 * 2.0) * 2.0
            else:
                d33d = d11d + (f1 + c1 * 2.0) * 2.0
                d33c = d11c + (f1 + c1 * 2.0) * 2.0
        else:
            raise ValueError(f"Unsupported HV duct count CC1={cc1} (expected 0, 0.5, 0.75, 1, 2)")

        d33 = d11 + f11 * 2.0

        # Mean turn lengths & wire lengths
        if fid == FidelityMode.LEGACY_V83:
            lm3 = vba_int(6.283 * r3) / 1000.0
            lm5 = vba_int(6.283 * r5) / 1000.0
            inner_turns = (m5 + m7) * n9
            ln1 = vba_int((inner_turns * lm5 + (n1 - inner_turns) * lm3) * 10.0) / 10.0
            ln3 = vba_int((inner_turns * lm5 + (n3 - inner_turns) * lm3) * 10.0) / 10.0
            if c1 == 0.0:
                ln5 = vba_int(n5 * lm3 * 10.0) / 10.0
            else:
                ln5 = vba_int((n5 * (lm3 + lm5) / 2.0) * 10.0) / 10.0
        else:
            lm3 = 2.0 * math.pi * r3 / 1000.0
            lm5 = 2.0 * math.pi * r5 / 1000.0
            inner_turns = (m5 + m7) * n9
            ln1 = min(n1, inner_turns) * lm5 + max(0, n1 - inner_turns) * lm3
            ln3 = min(n3, inner_turns) * lm5 + max(0, n3 - inner_turns) * lm3
            # Bug fix #12.9: turn-weighted LN5 instead of crude arithmetic mean (LM3+LM5)/2
            ln5 = min(n5, inner_turns) * lm5 + max(0, n5 - inner_turns) * lm3

        rho_e = calc_resistivity_ohm_mm2_m(config.hv_material, config.reference_temp_c, db, fid)
        if fid == FidelityMode.LEGACY_V83:
            rg = vba_int(ln1 * rho_e / s1_total * 1000.0) / 1000.0
            rg5 = vba_int(ln5 * rho_e / s1_total * 1000.0) / 1000.0
        else:
            rg = ln1 * rho_e / s1_total
            rg5 = ln5 * rho_e / s1_total

        rho_m = float(db.conductors[config.hv_material.value]["density_g_cm3"])
        g1 = s1_total * ln3 * rho_m * 3.0 * 0.001
        ka = calc_insulation_weight_factor(
            config.hv_material, config.hv_winding_type, a1, b1, jba1, s1
        )
        g3 = vba_round_half_up(ka * g1 * 10.0) / 10.0 if fid == FidelityMode.LEGACY_V83 else ka * g1

        return WindingGeometry(
            role="HV",
            material=config.hv_material.value,
            winding_type=config.hv_winding_type.value,
            turns_rated=n1,
            turns_max=n3,
            turns_min=n5,
            layers_total=m1,
            turns_per_layer=float(n9),
            last_layer_turns=last_layer_turns,
            layer_split=(m5, m7, m3),
            segment_thickness_mm=(f5, f7, f3),
            conductor_thickness_mm=a1,
            conductor_width_mm=b1,
            insulated_diameter_mm=a01,
            turn_insulation_mm=jba1,
            radial_strands=a3,
            axial_strands=b3,
            wire_area_mm2=s1,
            total_conductor_area_mm2=s1_total,
            current_density_a_mm2=in1,
            axial_height_mm=h1,
            end_insulation_mm=clr.hv_end_insulation_mm,
            duct_count=cc1,
            duct_width_mm=c1,
            eff_duct_width_mm=c11,
            layer_voltage_v=uc1,
            layer_insulation_sheets=j0_1,
            layer_insulation_mm=j1,
            graded_insulation_index=jj1,
            segment_insulation_mm=(jj5, jj3),
            inner_diam_window_mm=d11d,
            outer_diam_window_mm=d33d,
            inner_diam_outside_mm=d11c,
            outer_diam_outside_mm=d33c,
            inner_diam_eq_mm=d11,
            outer_diam_eq_mm=d33,
            radial_build_copper_mm=f1,
            radial_build_total_mm=f11,
            eq_radii_mm=(r5, rc1, rc3, r3),
            mean_turn_lengths_m=(lm5, lm3),
            wire_length_rated_m=ln1,
            wire_length_max_m=ln3,
            wire_length_min_m=ln5,
            dc_resistance_rated_ohm=rg,
            dc_resistance_min_tap_ohm=rg5,
            net_weight_kg=g1,
            gross_weight_kg=g3,
        )
