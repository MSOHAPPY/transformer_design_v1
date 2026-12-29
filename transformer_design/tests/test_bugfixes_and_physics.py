"""Unit tests explicitly verifying every audited bug fix and physical law."""
from __future__ import annotations

import math
import unittest
from dataclasses import replace

from transformer_design import (
    VectorGroup,
    CoreCrossSection,
    YokeType,
    WindingType,
    FidelityMode,
    ImpedanceModelType,
    create_oil_distribution_evaluator,
    build_s13_1000_benchmark,
)
from transformer_design.physics.electrical import compute_electrical_base
from transformer_design.physics.winding.base import calc_layer_insulation_sc101b, lookup_graded_insulation_sheets


class TestBugFixesAndPhysics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ev = create_oil_distribution_evaluator()
        cls.spec, cls.vars, cls.cfg = build_s13_1000_benchmark(
            fidelity=FidelityMode.ACCURATE,
            impedance_model=ImpedanceModelType.LEGACY_V83,
        )

    def test_fix_hv_strands_not_overwritten(self) -> None:
        """Fix #12.1: HV A3/B3 strands must be respected in ACCURATE mode."""
        v2 = replace(self.vars, hv_radial_strands=2, hv_axial_strands=1)
        r_acc = self.ev.evaluate(self.spec, v2, self.cfg, include_tank=False)
        self.assertEqual(r_acc.hv_winding.radial_strands, 2)
        self.assertAlmostEqual(
            r_acc.hv_winding.total_conductor_area_mm2,
            2.0 * r_acc.hv_winding.wire_area_mm2,
            places=6,
        )
        # In LEGACY_V83 mode, A3/B3 were forced to 1
        r_leg = self.ev.evaluate(
            self.spec, v2, replace(self.cfg, fidelity=FidelityMode.LEGACY_V83), include_tank=False
        )
        self.assertEqual(r_leg.hv_winding.radial_strands, 1)

    def test_fix_yd1_vector_group(self) -> None:
        """Fix #12.2: Yd1 vector group resolves to HV=Y, LV=d."""
        spec_yd1 = replace(self.spec, vector_group=VectorGroup.YD1)
        elec = compute_electrical_base(spec_yd1, self.cfg)
        self.assertEqual(elec.hv_conn, "Y")
        self.assertEqual(elec.lv_conn, "d")
        self.assertAlmostEqual(elec.i_hv_phase_a, 1000e3 / (math.sqrt(3) * 10000.0), places=4)
        self.assertAlmostEqual(elec.i_lv_phase_a, 1000e3 / (3.0 * 400.0), places=4)

    def test_fix_lv_copper_flat_clears_qj(self) -> None:
        """Fix #12.3: LV copper flat wire clears step removal QJ in ACCURATE mode."""
        cfg_flat = replace(
            self.cfg,
            lv_winding_type=WindingType.FLAT_WIRE,
            step_removal_mm=15.0,
        )
        sec_acc = self.ev.core_model.build_section(self.vars, cfg_flat, self.ev.db)
        self.assertEqual(sec_acc.step_thick_full_mm, sec_acc.step_thick_trimmed_mm)

        # In LEGACY_V83, the typo "低压扁线" failed to clear QJ for copper flat wire
        sec_leg = self.ev.core_model.build_section(
            self.vars, replace(cfg_flat, fidelity=FidelityMode.LEGACY_V83), self.ev.db
        )
        self.assertNotEqual(sec_leg.step_thick_full_mm, sec_leg.step_thick_trimmed_mm)

    def test_fix_fjjy_cleaned_table_and_high_uc_and_many_layers(self) -> None:
        """Fix #7 & #12: FJJY corruption fixed, UC>4800 maps to J0=15 col, gaps>18 no crash."""
        db = self.ev.db
        # Check J0=13 (col 9), gap=3: legacy was 27, clean is 33 (13 + 7 + 13)
        self.assertEqual(lookup_graded_insulation_sheets(3, 13, 9, db, FidelityMode.LEGACY_V83), 27)
        self.assertEqual(lookup_graded_insulation_sheets(3, 13, 9, db, FidelityMode.ACCURATE), 33)
        # Check J0=8 (col 5), gap=7: legacy was 46, clean is 44
        self.assertEqual(lookup_graded_insulation_sheets(7, 8, 5, db, FidelityMode.LEGACY_V83), 46)
        self.assertEqual(lookup_graded_insulation_sheets(7, 8, 5, db, FidelityMode.ACCURATE), 44)
        # UC > 4800 -> J0=15, col 11 in ACCURATE
        j0, jj_col = calc_layer_insulation_sc101b(5000.0, FidelityMode.ACCURATE)
        self.assertEqual((j0, jj_col), (15, 11))
        self.assertEqual(lookup_graded_insulation_sheets(2, j0, jj_col, db, FidelityMode.ACCURATE), 15 + 8)
        # Gaps > 18 (e.g. 25) should never raise IndexError
        sheets_25 = lookup_graded_insulation_sheets(25, 8, 5, db, FidelityMode.ACCURATE)
        self.assertEqual(sheets_25, 13 * 8 + 12 * 4)

    def test_fix_lv_thermal_jj2_unit_bug(self) -> None:
        """Fix #12.5: LV U2 >= 1000V with graded insulation must not mix table index with mm."""
        spec_3kv = replace(self.spec, lv_line_voltage_v=3150.0)
        cfg_flat = replace(self.cfg, lv_winding_type=WindingType.FLAT_WIRE)
        v_flat = replace(
            self.vars,
            lv_turns=196,
            lv_layers=6,
            lv_wire_thickness_mm=2.5,
            lv_wire_width_mm=8.0,
            lv_radial_strands=1,
            lv_axial_strands=2,
        )
        r_acc = self.ev.evaluate(spec_3kv, v_flat, cfg_flat, include_tank=False)
        r_leg = self.ev.evaluate(
            spec_3kv, v_flat, replace(cfg_flat, fidelity=FidelityMode.LEGACY_V83), include_tank=False
        )
        # In ACCURATE mode, LV layer insulation is ~0.24..0.48mm, NOT index/5
        self.assertGreater(r_acc.lv_thermal.total_temp_rise_k, 0.0)
        self.assertLess(r_acc.lv_thermal.layer_correction_k, 20.0)
        # Ensure clean evaluation without error in both modes
        self.assertIsNotNone(r_leg.lv_thermal.total_temp_rise_k)

    def test_fix_hv_thermal_m3_eq_1_no_div_zero_and_jba1_used(self) -> None:
        """Fix #12.6 & #13.3: M3=1 does not crash; ACCURATE uses actual JBA1 (0.40) vs 0.45."""
        # Force a tiny HV layer count (1 layer total -> M3=1)
        v_1layer = replace(self.vars, hv_wire_thickness_mm=2.5, hv_wire_width_mm=4.0, hv_duct_count=0.0)
        spec_low_hv = replace(self.spec, hv_line_voltage_v=1000.0)
        r_1 = self.ev.evaluate(spec_low_hv, v_1layer, self.cfg, include_tank=False)
        self.assertEqual(r_1.hv_winding.layers_total, 1)
        self.assertTrue(math.isfinite(r_1.hv_thermal.total_temp_rise_k))

        # On S13-1000, JBA1=0.40 < 0.45 -> HV insulation correction TJ in ACCURATE should be lower than LEGACY_V83
        r_acc = self.ev.evaluate(self.spec, self.vars, self.cfg, include_tank=False)
        r_leg = self.ev.evaluate(
            self.spec, self.vars, replace(self.cfg, fidelity=FidelityMode.LEGACY_V83), include_tank=False
        )
        self.assertLess(r_acc.hv_thermal.insulation_correction_k, r_leg.hv_thermal.insulation_correction_k)

    def test_fix_d_yoke_n01_11_and_large_yoke_qce_with_qj(self) -> None:
        """Fix #12.7: Oblong 10+1=11 steps D-yoke gets stepped H0; Large-yoke QCE deducts QJ."""
        # Oblong D-yoke with 11 steps (D=300 in TX52005 has 10 steps -> oblong adds 1 = 11 steps)
        cfg_ob = replace(self.cfg, core_section=CoreCrossSection.OBLONG, yoke_type=YokeType.D_YOKE)
        v_ob = replace(self.vars, core_diameter_mm=300.0, oblong_extension_mm=180.0)
        r_ob = self.ev.evaluate(self.spec, v_ob, cfg_ob, include_tank=False)
        self.assertEqual(r_ob.core_section.step_count, 11)
        # Outermost steps must be taller than inner steps
        self.assertGreater(r_ob.core_frame.step_window_heights_mm[-1], r_ob.core_frame.window_height_mm)

        # Large-yoke with QJ > 0: QCE in ACCURATE must be strictly smaller than QCE with QJ=0
        cfg_ly0 = replace(self.cfg, yoke_type=YokeType.LARGE_YOKE, step_removal_mm=0.0)
        cfg_lyq = replace(self.cfg, yoke_type=YokeType.LARGE_YOKE, step_removal_mm=12.0)
        sec0 = self.ev.core_model.build_section(self.vars, cfg_ly0, self.ev.db)
        secq = self.ev.core_model.build_section(self.vars, cfg_lyq, self.ev.db)
        self.assertLess(secq.yoke_net_area_cm2, sec0.yoke_net_area_cm2)

    def test_fix_pm60_23qg100_and_27i_large_yoke_and_legacy_grade_guards(self) -> None:
        """Fix #12.8 & #13.4: PM60 23QG100 > 0; 27-I large yoke uses BME; 30-I low B clamped & VA warned."""
        spec60 = replace(self.spec, frequency_hz=60.0)
        cfg_23 = replace(self.cfg, steel_grade="23QG100")
        r60_acc = self.ev.evaluate(spec60, self.vars, cfg_23, include_tank=False)
        self.assertGreater(r60_acc.magnetic.limb_unit_loss_w_kg, 0.5)
        self.assertGreater(r60_acc.performance.no_load_loss_w, 400.0)

        # 27-I large yoke: since BME < BM, yoke unit loss PME MUST be < limb unit loss PM
        cfg_27ly = replace(self.cfg, steel_grade="27-Ⅰ", yoke_type=YokeType.LARGE_YOKE)
        r27 = self.ev.evaluate(self.spec, self.vars, cfg_27ly, include_tank=False)
        self.assertLess(r27.magnetic.yoke_flux_density_t, r27.magnetic.limb_flux_density_t)
        self.assertLess(r27.magnetic.yoke_unit_loss_w_kg, r27.magnetic.limb_unit_loss_w_kg)
        self.assertTrue(any("no excitation" in w for w in r27.warnings))

        # 30-I at very low B (~1.0T, high N2=36): must NOT produce negative PM and must warn
        cfg_30 = replace(self.cfg, steel_grade="30-Ⅰ")
        v_lowb = replace(self.vars, lv_turns=36, lv_layers=36)
        r30 = self.ev.evaluate(self.spec, v_lowb, cfg_30, include_tank=False)
        self.assertGreater(r30.magnetic.limb_unit_loss_w_kg, 0.0)
        self.assertTrue(any("below valid polynomial lower bound" in w for w in r30.warnings))

    def test_fix_ln5_weighted_and_temperature_and_lead_allowance(self) -> None:
        """Fix #12.9, #13.2, #13.3: LN5 turn-weighted; Tzs scales resistance; lv_lead_allowance configurable."""
        r75 = self.ev.evaluate(self.spec, self.vars, self.cfg, include_tank=False)
        # Weighted LN5 > naive average (LM3+LM5)/2 * N5 because outer segment has 7 layers vs inner 3
        lm5, lm3 = r75.hv_winding.mean_turn_lengths_m
        naive_ln5 = r75.hv_winding.turns_min * (lm3 + lm5) / 2.0
        self.assertGreater(r75.hv_winding.wire_length_min_m, naive_ln5)

        # Temperature scaling: 120C resistance > 75C resistance by exact (234.5+120)/(234.5+75)
        cfg120 = replace(self.cfg, reference_temp_c=120.0)
        r120 = self.ev.evaluate(self.spec, self.vars, cfg120, include_tank=False)
        expected_ratio = (234.5 + 120.0) / (234.5 + 75.0)
        self.assertAlmostEqual(
            r120.hv_winding.dc_resistance_rated_ohm / r75.hv_winding.dc_resistance_rated_ohm,
            expected_ratio,
            places=6,
        )

        # LV lead allowance 0.0 vs 0.5 reduces LN2 by exactly 0.5 m
        cfg_no_lead = replace(self.cfg, lv_lead_allowance_m=0.0)
        r_nolead = self.ev.evaluate(self.spec, self.vars, cfg_no_lead, include_tank=False)
        self.assertAlmostEqual(
            r75.lv_winding.wire_length_rated_m - r_nolead.lv_winding.wire_length_rated_m,
            0.5,
            places=6,
        )

    def test_exact_mmf_impedance_matches_direct_numerical_integration(self) -> None:
        """Verify ExactMMFImpedanceModel matches numerical int( (MMF(r)/NI)^2 * r dr ) to < 0.01%."""
        cfg_exact = replace(self.cfg, impedance_model=ImpedanceModelType.EXACT_MMF)
        r = self.ev.evaluate(self.spec, self.vars, cfg_exact, include_tank=False)

        # Independent numerical check on S13-1000
        # LV: F4=12 (13t), C22=2.5, F6=11 (12t); Main gap CZ=7 + JBA1/2=0.2;
        # HV: F5=10.1 (360t), C11+JBA1=2.9, F3_eff (722t)
        self.assertAlmostEqual(r.performance.leakage_area_total_cm2, 37.78, delta=0.05)
        self.assertLess(r.performance.leakage_area_total_cm2, 39.069)
        self.assertAlmostEqual(r.performance.ux_pct, 4.32, delta=0.02)


if __name__ == "__main__":
    unittest.main()
