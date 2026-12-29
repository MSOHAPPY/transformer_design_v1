"""Golden regression tests against the S13-1000 workbook values and performance checks."""
from __future__ import annotations

import json
import time
import unittest
from dataclasses import replace

from transformer_design import (
    FidelityMode,
    ImpedanceModelType,
    create_oil_distribution_evaluator,
    build_s13_1000_benchmark,
)


class TestV83GoldenRegression(unittest.TestCase):
    """Verify 100% parity with S13-1000 saved in 三相油浸变压器优化设计V83.xls."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.evaluator = create_oil_distribution_evaluator()
        cls.spec, cls.vars, cls.cfg_legacy = build_s13_1000_benchmark(
            fidelity=FidelityMode.LEGACY_V83,
            impedance_model=ImpedanceModelType.LEGACY_V83,
        )
        cls.res_legacy = cls.evaluator.evaluate(cls.spec, cls.vars, cls.cfg_legacy)

    def test_electrical_and_magnetic_parity(self) -> None:
        r = self.res_legacy
        self.assertAlmostEqual(r.electrical.i_hv_phase_a, 33.33, places=4)
        self.assertAlmostEqual(r.electrical.i_lv_phase_a, 1443.4, places=4)
        self.assertAlmostEqual(r.core_section.limb_net_area_cm2, 298.167, places=4)
        self.assertAlmostEqual(r.magnetic.volts_per_turn_v, 9.238, places=4)
        self.assertAlmostEqual(r.magnetic.limb_flux_density_t, 1.3942, places=4)
        self.assertAlmostEqual(r.magnetic.limb_unit_loss_w_kg, 0.71274, places=5)
        self.assertEqual(r.magnetic.hv_turns_rated, 1082)
        self.assertEqual(r.magnetic.hv_turns_max_tap, 1136)
        self.assertEqual(r.magnetic.hv_turns_min_tap, 1028)

    def test_winding_geometry_and_weights_parity(self) -> None:
        r = self.res_legacy
        # LV foil
        self.assertAlmostEqual(r.lv_winding.wire_area_mm2, 608.999, places=3)
        self.assertAlmostEqual(r.lv_winding.current_density_a_mm2, 2.37, places=4)
        self.assertEqual(r.lv_winding.layers_total, 25)
        self.assertEqual(r.lv_winding.layer_split, (13, 12))
        self.assertEqual(r.lv_winding.segment_thickness_mm, (12.0, 11.0))
        self.assertAlmostEqual(r.lv_winding.eff_duct_width_mm, 2.5, places=4)
        self.assertAlmostEqual(r.lv_winding.outer_diam_window_mm, 261.0, places=3)
        self.assertAlmostEqual(r.lv_winding.outer_diam_outside_mm, 265.0, places=3)
        self.assertAlmostEqual(r.lv_winding.mean_turn_lengths_m[0], 0.749, places=4)
        self.assertAlmostEqual(r.lv_winding.wire_length_rated_m, 19.2, places=3)
        self.assertAlmostEqual(r.lv_winding.net_weight_kg, 312.1973, places=2)
        self.assertAlmostEqual(r.lv_winding.gross_weight_kg, 312.1973, places=2)

        # HV flat wire
        self.assertAlmostEqual(r.hv_winding.wire_area_mm2, 16.20062, places=4)
        self.assertAlmostEqual(r.hv_winding.current_density_a_mm2, 2.057, places=4)
        self.assertEqual(r.hv_winding.layers_total, 10)
        self.assertEqual(r.hv_winding.turns_per_layer, 120)
        self.assertEqual(r.hv_winding.last_layer_turns, 56)
        self.assertEqual(r.hv_winding.layer_split, (3, 0, 7))
        self.assertEqual(r.hv_winding.segment_thickness_mm, (10.5, 0.0, 24.5))
        self.assertAlmostEqual(r.hv_winding.segment_insulation_mm[0], 1.04, places=4)
        self.assertAlmostEqual(r.hv_winding.segment_insulation_mm[1], 2.96, places=4)
        self.assertAlmostEqual(r.hv_winding.outer_diam_window_mm, 347.0, places=3)
        self.assertAlmostEqual(r.hv_winding.outer_diam_outside_mm, 355.0, places=3)
        self.assertAlmostEqual(r.hv_winding.wire_length_rated_m, 1070.5, places=2)
        self.assertAlmostEqual(r.hv_winding.wire_length_max_m, 1126.2, places=2)
        self.assertAlmostEqual(r.hv_winding.net_weight_kg, 487.1453, places=3)
        self.assertAlmostEqual(r.hv_winding.gross_weight_kg, 496.9, places=2)

    def test_core_frame_losses_impedance_parity(self) -> None:
        r = self.res_legacy
        self.assertAlmostEqual(r.core_frame.center_distance_mm, 355.0, places=3)
        self.assertAlmostEqual(r.core_frame.window_height_mm, 910.0, places=3)
        self.assertEqual(r.core_frame.step_window_heights_mm[7:], (960.0, 1020.0, 1050.0))
        self.assertAlmostEqual(r.core_frame.limb_weight_kg, 627.76, places=2)
        self.assertAlmostEqual(r.core_frame.yoke_weight_kg, 401.57, places=2)
        self.assertAlmostEqual(r.core_frame.total_weight_kg, 1029.33, places=2)

        self.assertEqual(r.performance.no_load_loss_w, 807.0)
        self.assertAlmostEqual(r.performance.no_load_current_active_pct, 0.08, places=4)
        self.assertAlmostEqual(r.performance.no_load_current_reactive_pct, 0.13, places=4)
        self.assertAlmostEqual(r.performance.no_load_current_pct, 0.15, places=4)

        self.assertAlmostEqual(r.hv_winding.dc_resistance_rated_ohm, 1.41, places=4)
        self.assertAlmostEqual(r.lv_winding.dc_resistance_rated_ohm, 0.000673, places=5)
        self.assertAlmostEqual(r.performance.hv_dc_loss_rated_w, 4699.06, places=2)
        self.assertAlmostEqual(r.performance.lv_dc_loss_w, 4207.05, places=1)
        self.assertEqual(r.performance.load_loss_w, 10242.0)

        self.assertAlmostEqual(r.performance.reactance_height_cm, 86.65, places=3)
        self.assertAlmostEqual(r.performance.rogowski_factor, 0.974, places=4)
        self.assertAlmostEqual(r.performance.reactance_calib_factor_kk, 1.05, places=4)
        self.assertAlmostEqual(r.performance.leakage_area_total_cm2, 39.069, places=3)
        self.assertAlmostEqual(r.performance.ux_pct, 4.46696, places=4)
        self.assertAlmostEqual(r.performance.ur_pct, 1.0242, places=4)
        self.assertAlmostEqual(r.performance.uk_pct, 4.58, places=4)

    def test_thermal_tank_and_cost_parity(self) -> None:
        r = self.res_legacy
        self.assertAlmostEqual(r.hv_thermal.total_surface_m2, 6.04647, places=4)
        self.assertAlmostEqual(r.hv_thermal.heat_flux_w_m2, 777.0, places=2)
        self.assertAlmostEqual(r.hv_thermal.base_temp_rise_k, 13.34, places=2)
        self.assertAlmostEqual(r.hv_thermal.layer_correction_k, 5.97, places=2)
        self.assertAlmostEqual(r.hv_thermal.insulation_correction_k, 3.77, places=2)
        self.assertAlmostEqual(r.hv_thermal.total_temp_rise_k, 23.08, places=2)

        self.assertAlmostEqual(r.lv_thermal.total_surface_m2, 5.21708, places=4)
        self.assertAlmostEqual(r.lv_thermal.base_temp_rise_k, 13.75, places=2)
        self.assertAlmostEqual(r.lv_thermal.layer_correction_k, 3.87, places=2)
        self.assertAlmostEqual(r.lv_thermal.total_temp_rise_k, 17.62, places=2)

        t = r.tank
        self.assertIsNotNone(t)
        assert t is not None
        self.assertEqual((t.inner_length_mm, t.inner_width_mm, t.inner_height_mm), (1160.0, 520.0, 1590.0))
        self.assertEqual((t.long_side_fin_depth_mm, t.long_side_fin_count, t.short_side_fin_count), (170.0, 24, 10))
        self.assertEqual(t.fin_height_mm, 1300.0)
        self.assertEqual(t.bottom_basin_height_mm, 231.0)
        self.assertAlmostEqual(t.cooling_area_m2, 21.712, places=3)
        self.assertAlmostEqual(t.oil_mean_temp_rise_k, 38.335, places=2)
        self.assertAlmostEqual(t.top_oil_temp_rise_k, 51.002, places=2)
        self.assertAlmostEqual(t.max_pressure_kpa, 17.3987, places=3)
        self.assertAlmostEqual(t.max_deflection_mm, 1.667, places=2)
        self.assertEqual(t.active_part_weight_kg, 2114.0)
        self.assertEqual(t.oil_weight_kg, 633.0)
        self.assertEqual(t.tank_total_weight_kg, 478.0)
        self.assertAlmostEqual(t.corrugated_sheet_weight_kg, 317.37, places=2)
        self.assertAlmostEqual(t.cover_and_bottom_weight_kg, 81.19, places=2)
        self.assertEqual(t.total_transformer_weight_kg, 3225.0)

        self.assertEqual(r.cost.active_material_cost_rmb, 81412.0)
        self.assertAlmostEqual(r.cost.total_cost_rmb, 108933.6, places=1)
        self.assertTrue(r.is_feasible)

    def test_accurate_and_json_roundtrip_and_speed(self) -> None:
        cfg_acc = replace(self.cfg_legacy, fidelity=FidelityMode.ACCURATE)
        res_acc = self.evaluator.evaluate(self.spec, self.vars, cfg_acc)
        # Double precision fixes 608.999 -> 609.0 exactly
        self.assertAlmostEqual(res_acc.lv_winding.wire_area_mm2, 609.0, places=6)
        self.assertTrue(res_acc.is_feasible)

        # JSON serialization roundtrip
        js = res_acc.to_json()
        parsed = json.loads(js)
        self.assertEqual(parsed["spec"]["model_name"], "S13-1000")
        self.assertIn("constraints", parsed)
        self.assertIn("objectives", parsed)

        # Performance: 1000 stateless evaluations without tank should be << 0.5 s (NSGA-II ready)
        t0 = time.perf_counter()
        for _ in range(1000):
            self.evaluator.evaluate(self.spec, self.vars, cfg_acc, include_tank=False)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, f"1000 evals took {elapsed:.3f}s (too slow for NSGA-II)")


if __name__ == "__main__":
    unittest.main()
