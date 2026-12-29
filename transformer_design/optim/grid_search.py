"""V83-compatible hierarchical grid search optimizer (with loop & WW2 bugs fixed)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

from ..assembly.pipeline import TransformerEvaluator
from ..domain import (
    TransformerSpec,
    ProcessConfig,
    DesignVariables,
    CoreCrossSection,
    WindingType,
    EvaluationResult,
)
from ..physics.electrical import compute_electrical_base
from ..physics.numerics import vba_int


@dataclass(frozen=True)
class GridSearchConfig:
    """Controls the hierarchical search space (mirrors V83 UI bounds without bugs)."""
    diameter_step_mm: int = 5           # 5 (coarse) or 1 (fine)
    base_diameter_mm: Optional[int] = None  # None => auto 50*(P/3)^0.25 or 40*(P/3)^0.25
    diameter_delta_min: int = -5        # in steps of diameter_step_mm
    diameter_delta_max: int = 5
    kee_min: float = 0.8
    kee_max: float = 1.3
    kee_step: float = 0.02
    hv_layers_min: int = 6
    hv_layers_max: int = 13
    lv_layers_min: int = 2
    lv_layers_max: int = 4
    lv_radial_strands: int = 1
    lv_axial_strands: int = 1
    hv_radial_strands: int = 1
    hv_axial_strands: int = 1
    hv_duct_count: float = 0.5
    lv_duct_count: float = 0.5
    top_n: int = 10
    enforce_no_load_current: bool = True
    evaluate_tank_for_top_n: bool = True


@dataclass(frozen=True)
class GridSearchReport:
    total_candidates_evaluated: int
    feasible_count: int
    top_solutions: tuple[EvaluationResult, ...]


class HierarchicalGridOptimizer:
    """Replicates V83 layered grid search on top of the decoupled TransformerEvaluator.

    Fixes:
    - Does NOT corrupt outer diameter loop variable DD in 1-mm fine search mode;
    - Uses true LV connection (d vs y) for N2 search range instead of uninitialized `Y`;
    - Optionally enforces I0 <= I0_std (missed in V83);
    - Evaluates tank on final Top-N solutions cleanly without interactive popups.
    """

    WA = 17.452
    WB = 2.5
    WC = 15.5
    WD = 17.17
    WE = 18.0

    def __init__(self, evaluator: TransformerEvaluator) -> None:
        self.evaluator = evaluator

    def _default_base_diameter(self, spec: TransformerSpec, config: ProcessConfig) -> int:
        coeff = 40.0 if config.core_section == CoreCrossSection.OBLONG else 50.0
        return int(math.floor(coeff * ((spec.capacity_kva / 3.0) ** 0.25) / 5.0 + 0.5) * 5)

    def run(
        self,
        spec: TransformerSpec,
        config: ProcessConfig,
        search_cfg: GridSearchConfig,
    ) -> GridSearchReport:
        db = self.evaluator.db
        electrical = compute_electrical_base(spec, config)

        base_d = (
            search_cfg.base_diameter_mm
            if search_cfg.base_diameter_mm is not None
            else self._default_base_diameter(spec, config)
        )
        step_d = max(1, int(search_cfg.diameter_step_mm))
        diameters = [
            max(70, min(400, base_d + k * step_d))
            for k in range(search_cfg.diameter_delta_min, search_cfg.diameter_delta_max + 1)
        ]
        diameters = sorted(set(diameters))

        lv_is_foil = config.lv_winding_type == WindingType.FOIL
        hv_is_round = config.hv_winding_type == WindingType.ROUND_WIRE

        a10 = db.flat_thicknesses_mm
        a20 = db.flat_widths_mm
        round_wires = db.round_wires

        evaluated = 0
        feasible_count = 0
        best_heap: List[EvaluationResult] = []
        seen_costs: set[int] = set()

        # Bug fix #12.2: use true LV connection (d => 1.0, y => sqrt(3))
        ww2 = 1.0 if electrical.lv_conn == "d" else math.sqrt(3.0)
        freq_div = 1.2 if spec.frequency_hz == 60.0 else (spec.frequency_hz / 50.0)

        for doo in diameters:
            if config.core_section == CoreCrossSection.CIRCULAR:
                lb0_candidates = [0.0]
            else:
                lb_hi = int(doo * 0.75)
                lb_lo = doo * 0.55
                lb_step = max(1.0, lb_hi * 0.02)
                lb0_candidates = []
                cur = lb_lo
                while cur <= lb_hi + 1e-9:
                    lb0_candidates.append(cur)
                    cur += lb_step

            for lb0 in lb0_candidates:
                dummy_vars = DesignVariables(
                    core_diameter_mm=float(doo),
                    oblong_extension_mm=lb0,
                    lv_turns=20,
                    lv_layers=20,
                    lv_wire_thickness_mm=1.0,
                    lv_wire_width_mm=500.0,
                    hv_wire_thickness_mm=2.0,
                    hv_wire_width_mm=5.0,
                )
                core_sec = self.evaluator.core_model.build_section(dummy_vars, config, db)
                qc = core_sec.limb_net_area_cm2

                n2_min = max(1, vba_int((45.0 / freq_div) * spec.lv_line_voltage_v / (spec.bm_max_t * ww2 * qc) + 0.2))
                n2_max = max(n2_min, vba_int((45.0 / freq_div) * spec.lv_line_voltage_v / (spec.bm_min_t * ww2 * qc) + 0.2))

                for n2 in range(n2_min, n2_max + 1):
                    et_est = spec.lv_line_voltage_v / (n2 * ww2)
                    bm_est = et_est / (math.sqrt(2.0) * math.pi * spec.frequency_hz * qc * 1e-4)
                    if bm_est > spec.bm_hard_max_t:
                        continue
                    ww1 = 1.0 if electrical.hv_conn == "D" else math.sqrt(3.0)
                    n3_est = int(round(electrical.u_hv_max_tap_v / (ww1 * et_est)))
                    dooo = (doo * math.pi + lb0 * 2.0) / math.pi

                    n_kee = int(round((search_cfg.kee_max - search_cfg.kee_min) / search_cfg.kee_step)) + 1
                    for ik in range(max(1, n_kee)):
                        kee = search_cfg.kee_min + ik * search_cfg.kee_step
                        hh0 = (
                            1.85 * kee * electrical.i_lv_phase_a * n2 * dooo
                            / (et_est * spec.uk_std_pct * 10000.0)
                            * (dooo / 40.0 + 2.0 * spec.uk_std_pct + 4.0 + config.clearances.lv_to_hv_gap_mm)
                        ) * (spec.frequency_hz / 50.0)
                        if hh0 <= 50.0:
                            continue

                        # LV layer & wire grid
                        if lv_is_foil:
                            b2_foil = max(100.0, float(vba_int(hh0 / 10.0) * 10))
                            s22 = electrical.i_lv_phase_a / spec.lv_j_max_a_mm2
                            ab_start = max(0.1, vba_int(s22 / b2_foil * 10.0) / 10.0)
                            az_span = max(1.0, ab_start)
                            lv_wire_list = []
                            t_cur = ab_start
                            while t_cur <= ab_start + az_span + 1e-9:
                                lv_wire_list.append((n2, round(t_cur, 2), b2_foil))
                                t_cur += 0.1
                        else:
                            lv_wire_list = []
                            for m02 in range(search_cfg.lv_layers_min, search_cfg.lv_layers_max + 1, 2):
                                if search_cfg.lv_layers_min > 1 and m02 % 2 != 0:
                                    continue
                                bd = (hh0 + 12.0) / ((n2 / m02 + 1.0) * search_cfg.lv_axial_strands * 1.01) - 0.5
                                if bd <= 0.5:
                                    continue
                                s22 = electrical.i_lv_phase_a / (search_cfg.lv_radial_strands * search_cfg.lv_axial_strands * spec.lv_j_max_a_mm2)
                                ad = s22 / bd
                                if ad <= 0.1:
                                    continue
                                ab_idx = vba_int(math.log(ad) * self.WA + self.WB)
                                bz_idx = vba_int(math.log(bd) * self.WA - self.WC)
                                for az in range(ab_idx, ab_idx + 6):
                                    if az < 1 or bz_idx < 1 or az >= len(a10) or bz_idx >= len(a20):
                                        continue
                                    if (az - bz_idx) > 12 or (bz_idx - az) > 18:
                                        continue
                                    a2_v, b2_v = a10[az], a20[bz_idx]
                                    if b2_v / a2_v > 6.0:
                                        continue
                                    lv_wire_list.append((m02, a2_v, b2_v))

                        # HV wire candidates
                        if hv_is_round:
                            s11 = electrical.i_hv_phase_a / spec.hv_j_max_a_mm2
                            ag = math.sqrt(s11 * 4.0 / math.pi)
                            ac_idx = vba_int(math.log(ag * 10.0) * self.WD - self.WE)
                            hv_wire_groups = [
                                [
                                    (round_wires[ax][0], round_wires[ax][0], round_wires[ax][1])
                                    for ax in range(ac_idx, ac_idx + 6)
                                    if 0 <= ax < len(round_wires)
                                ]
                            ]
                        else:
                            hv_wire_groups = []
                            for m01 in range(search_cfg.hv_layers_min, search_cfg.hv_layers_max + 1):
                                n9_est = vba_int(n3_est / m01 + 1.0)
                                bg = (hh0 - 12.0) / (n9_est + 1.0) / 1.01 - 0.5
                                if bg <= 0.5:
                                    continue
                                s11 = electrical.i_hv_phase_a / (spec.hv_j_max_a_mm2 * search_cfg.hv_radial_strands * search_cfg.hv_axial_strands)
                                ag = s11 / bg
                                if ag <= 0.1:
                                    continue
                                ac_idx = vba_int(math.log(ag) * self.WA + self.WB)
                                bx_idx = vba_int(math.log(bg) * self.WA - self.WC)
                                grp = []
                                for ax in range(ac_idx, ac_idx + 6):
                                    if ax < 1 or bx_idx < 1 or ax >= len(a10) or bx_idx >= len(a20):
                                        continue
                                    if (ax - bx_idx) > 12 or (bx_idx - ax) > 18:
                                        continue
                                    grp.append((a10[ax], a20[bx_idx], 0.0))
                                if grp:
                                    hv_wire_groups.append(grp)

                        # Inner evaluation loop
                        for hv_grp in hv_wire_groups:
                            for m2_v, a2_v, b2_v in lv_wire_list:
                                for a1_v, b1_v, a01_v in hv_grp:
                                    cand = DesignVariables(
                                        core_diameter_mm=float(doo),
                                        oblong_extension_mm=lb0,
                                        lv_turns=n2,
                                        lv_layers=m2_v,
                                        lv_wire_thickness_mm=a2_v,
                                        lv_wire_width_mm=b2_v,
                                        hv_wire_thickness_mm=a1_v,
                                        hv_wire_width_mm=b1_v,
                                        hv_insulated_diameter_mm=a01_v,
                                        hv_radial_strands=search_cfg.hv_radial_strands,
                                        hv_axial_strands=search_cfg.hv_axial_strands,
                                        lv_radial_strands=1 if lv_is_foil else search_cfg.lv_radial_strands,
                                        lv_axial_strands=1 if lv_is_foil else search_cfg.lv_axial_strands,
                                        hv_duct_count=search_cfg.hv_duct_count,
                                        lv_duct_count=search_cfg.lv_duct_count,
                                        height_coeff_kee=round(kee, 3),
                                    )
                                    res = self.evaluator.evaluate(
                                        spec, cand, config, include_tank=False
                                    )
                                    evaluated += 1

                                    # Cost pruning when queue full (mirrors V83 L844-846)
                                    if (
                                        len(best_heap) >= search_cfg.top_n
                                        and res.cost.active_material_cost_rmb
                                        >= best_heap[-1].cost.active_material_cost_rmb
                                    ):
                                        break

                                    c = res.constraints
                                    ok = (
                                        c["no_load_loss"] <= 0.0
                                        and c["load_loss"] <= 0.0
                                        and c["impedance_band"] <= 0.0
                                        and c["lv_temp_rise"] <= 0.0
                                        and c["hv_temp_rise"] <= 0.0
                                        and c["flux_density_upper"] <= 0.0
                                        and (not search_cfg.enforce_no_load_current or c["no_load_current"] <= 0.0)
                                    )
                                    if ok:
                                        feasible_count += 1
                                        cost_key = int(round(res.cost.active_material_cost_rmb))
                                        if cost_key not in seen_costs:
                                            seen_costs.add(cost_key)
                                            best_heap.append(res)
                                            best_heap.sort(key=lambda r: r.cost.active_material_cost_rmb)
                                            if len(best_heap) > search_cfg.top_n:
                                                best_heap.pop()
                                        # First feasible HV wire thickness for this LV wire is cheapest -> break AX
                                        break

        # Optionally evaluate corrugated tank for final Top-N solutions
        final_solutions: List[EvaluationResult] = []
        for sol in best_heap:
            if search_cfg.evaluate_tank_for_top_n and config.include_tank:
                final_solutions.append(
                    self.evaluator.evaluate(spec, sol.variables, config, include_tank=True)
                )
            else:
                final_solutions.append(sol)

        return GridSearchReport(
            total_candidates_evaluated=evaluated,
            feasible_count=feasible_count,
            top_solutions=tuple(final_solutions),
        )
