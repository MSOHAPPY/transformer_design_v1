"""Full branch coverage, MDB archive integrity, codec, and grid search tests."""
from __future__ import annotations

import csv
import unittest
from dataclasses import replace
from pathlib import Path

from transformer_design import (
    VectorGroup,
    CoreCrossSection,
    YokeType,
    ConductorMaterial,
    WindingType,
    FidelityMode,
    ImpedanceModelType,
    TankControlMode,
    DesignVariables,
    ProcessConfig,
    VariableBounds,
    DesignCodec,
    GridSearchConfig,
    HierarchicalGridOptimizer,
    create_oil_distribution_evaluator,
    build_s13_1000_benchmark,
    build_spec_from_gb_standard,
)


class TestAllBranchesAndOptim(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ev = create_oil_distribution_evaluator()
        cls.spec, cls.vars, cls.cfg = build_s13_1000_benchmark(
            fidelity=FidelityMode.ACCURATE,
            impedance_model=ImpedanceModelType.LEGACY_V83,
        )

    def test_all_15_mdb_tables_archived_and_readable(self) -> None:
        archive_dir = self.ev.db.data_dir / "mdb_archive"
        expected = {
            "A00", "A11", "B00", "B11", "FJJY", "QSJGSJ1", "YXSJ",
            "TX102005", "TX2005", "TX52005", "TXB52005", "TXC2008",
            "TXG2004", "TXG2010", "TXZ2010",
        }
        found = {p.stem for p in archive_dir.glob("*.csv")}
        self.assertEqual(found, expected)
        for name in expected:
            with (archive_dir / f"{name}.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertGreater(len(rows), 1, f"{name}.csv is empty")

    def test_gb_series_standards_loading(self) -> None:
        for series in ("S9", "S11", "S13"):
            for cap in (30, 100, 400, 1000, 1600):
                sp = build_spec_from_gb_standard(series, cap, db=self.ev.db)
                self.assertEqual(sp.capacity_kva, float(cap))
                self.assertGreater(sp.pk_std_w, 0.0)
                self.assertGreater(sp.po_std_w, 0.0)

    def test_all_core_yoke_winding_duct_and_tank_branches(self) -> None:
        # 1. Oblong core + Round yoke + 60 Hz + Tank expansion mode (SBS=1) + no short-side fins (Db=0)
        cfg1 = replace(
            self.cfg,
            core_section=CoreCrossSection.OBLONG,
            yoke_type=YokeType.ROUND_YOKE,
            tank_control_mode=TankControlMode.EXPANSION,
            tank_short_side_fins=False,
        )
        v1 = replace(self.vars, core_diameter_mm=180.0, oblong_extension_mm=110.0)
        r1 = self.ev.evaluate(replace(self.spec, frequency_hz=60.0), v1, cfg1)
        self.assertIsNotNone(r1.tank)
        assert r1.tank is not None
        self.assertEqual(r1.tank.short_side_fin_depth_mm, 40.0)
        self.assertTrue(r1.tank.converged)
        self.assertGreaterEqual(r1.tank.fin_expansion_capacity_kg, r1.tank.oil_expansion_kg)

        # 2. All HV duct types (0, 0.5, 0.75, 1, 2) and LV duct types (0, 0.5, 1) in both impedance models
        for imp_m in (ImpedanceModelType.LEGACY_V83, ImpedanceModelType.EXACT_MMF):
            cfg_imp = replace(self.cfg, impedance_model=imp_m)
            for cc1 in (0.0, 0.5, 0.75, 1.0, 2.0):
                for cc2 in (0.0, 0.5, 1.0):
                    r = self.ev.evaluate(
                        self.spec,
                        replace(self.vars, hv_duct_count=cc1, lv_duct_count=cc2),
                        cfg_imp,
                        include_tank=False,
                    )
                    self.assertGreater(r.performance.uk_pct, 1.0)
                    self.assertGreater(r.hv_thermal.total_temp_rise_k, 0.0)
                    self.assertGreater(r.lv_thermal.total_temp_rise_k, 0.0)

        # 3. Small S11-200 aluminum round-HV + flat-LV winding + Large yoke
        spec200 = build_spec_from_gb_standard("S11", 200, vector_group=VectorGroup.YYN0, db=self.ev.db)
        cfg200 = ProcessConfig(
            steel_grade="30Q130",
            yoke_type=YokeType.LARGE_YOKE,
            hv_material=ConductorMaterial.ALUMINUM,
            hv_winding_type=WindingType.ROUND_WIRE,
            lv_material=ConductorMaterial.ALUMINUM,
            lv_winding_type=WindingType.FLAT_WIRE,
            fidelity=FidelityMode.ACCURATE,
        )
        v200 = DesignVariables(
            core_diameter_mm=145.0,
            oblong_extension_mm=0.0,
            lv_turns=46,
            lv_layers=2,
            lv_wire_thickness_mm=3.55,
            lv_wire_width_mm=11.2,
            hv_wire_thickness_mm=1.6,
            hv_wire_width_mm=1.6,
            hv_insulated_diameter_mm=1.72,
            lv_radial_strands=2,
            lv_axial_strands=2,
            hv_duct_count=0.5,
            lv_duct_count=0.0,
        )
        r200 = self.ev.evaluate(spec200, v200, cfg200)
        self.assertGreater(r200.performance.load_loss_w, 500.0)
        self.assertGreater(r200.cost.active_material_cost_rmb, 1000.0)
        self.assertIsNotNone(r200.tank)

    def test_nsga2_codec_roundtrip_and_repair(self) -> None:
        bounds = VariableBounds(
            core_diameter_min_mm=190,
            core_diameter_max_mm=220,
            lv_turns_min=20,
            lv_turns_max=30,
        )
        codec = DesignCodec(self.cfg, bounds, self.ev.db)
        xl, xu = codec.get_bounds()
        self.assertEqual(len(xl), codec.dimension)
        self.assertEqual(len(xu), codec.dimension)

        x = codec.encode(self.vars)
        decoded = codec.decode(x)
        self.assertEqual(decoded.core_diameter_mm, self.vars.core_diameter_mm)
        self.assertEqual(decoded.lv_turns, self.vars.lv_turns)
        self.assertEqual(decoded.lv_layers, self.vars.lv_turns)  # foil repair
        self.assertAlmostEqual(decoded.hv_wire_thickness_mm, self.vars.hv_wire_thickness_mm, places=3)
        self.assertAlmostEqual(decoded.hv_wire_width_mm, self.vars.hv_wire_width_mm, places=3)

        # Out-of-bounds chromosome must be clipped/repaired cleanly
        repaired = codec.decode([999.0, 99.0, 1.0, 99.0, 99.0, 9999.0, -5.0])
        self.assertEqual(repaired.core_diameter_mm, 220.0)
        self.assertEqual(repaired.oblong_extension_mm, 0.0)
        res = self.ev.evaluate(self.spec, repaired, self.cfg, include_tank=False)
        self.assertIsNotNone(res.cost.active_material_cost_rmb)

    def test_grid_search_5mm_and_1mm_fine_mode(self) -> None:
        opt = HierarchicalGridOptimizer(self.ev)
        # 5-mm coarse search around D=205
        rep5 = opt.run(
            self.spec,
            self.cfg,
            GridSearchConfig(
                diameter_step_mm=5,
                base_diameter_mm=205,
                diameter_delta_min=-1,
                diameter_delta_max=1,
                kee_min=0.95,
                kee_max=1.15,
                kee_step=0.04,
                hv_layers_min=8,
                hv_layers_max=11,
                top_n=5,
                evaluate_tank_for_top_n=True,
            ),
        )
        self.assertGreater(rep5.feasible_count, 0)
        self.assertGreater(len(rep5.top_solutions), 0)
        # Solutions must be sorted ascending by active material cost and feasible
        costs = [s.cost.active_material_cost_rmb for s in rep5.top_solutions]
        self.assertEqual(costs, sorted(costs))
        self.assertTrue(rep5.top_solutions[0].is_feasible)
        self.assertIsNotNone(rep5.top_solutions[0].tank)

        # 1-mm fine search around D=205 (regression test for V83 L379-380 DD corruption bug!)
        rep1 = opt.run(
            self.spec,
            self.cfg,
            GridSearchConfig(
                diameter_step_mm=1,
                base_diameter_mm=205,
                diameter_delta_min=-2,
                diameter_delta_max=2,
                kee_min=1.00,
                kee_max=1.10,
                kee_step=0.05,
                hv_layers_min=9,
                hv_layers_max=10,
                top_n=3,
                evaluate_tank_for_top_n=False,
            ),
        )
        self.assertGreater(rep1.feasible_count, 0)


if __name__ == "__main__":
    unittest.main()
