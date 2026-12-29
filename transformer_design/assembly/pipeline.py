"""Stage orchestration: 8-stage stateless DAG electromagnetic evaluator."""
from __future__ import annotations

from typing import Dict, List, Optional

from ..data_loader import EngineeringDatabase
from ..domain import (
    TransformerSpec,
    ProcessConfig,
    DesignVariables,
    ImpedanceModelType,
    TankControlMode,
    ElectromagneticPerformance,
    CorrugatedTankState,
    EvaluationResult,
)
from ..physics.interfaces import (
    CoreModel,
    CoreLossModel,
    WindingModel,
    ImpedanceModel,
    WindingThermalModel,
    CoolingTankModel,
    CostModel,
)
from ..physics.electrical import compute_electrical_base
from ..physics.core import StackedStepCoreModel, SiliconSteelLossModel
from ..physics.winding import ConcentricWindingModel
from ..physics.impedance import (
    compute_load_loss,
    LegacyV83ImpedanceModel,
    ExactMMFImpedanceModel,
)
from ..physics.thermal import LayerWindingThermalModel, CorrugatedTankModel
from ..physics.cost import StandardCostModel


class TransformerEvaluator:
    """Stateless 8-stage DAG evaluator decoupled from any optimization algorithm.

    Every call to `evaluate()` executes cleanly without side effects or global state,
    returning full physical breakdowns plus normalized constraint violations g(x) <= 0
    suitable for both single-point design verification and NSGA-II Pareto optimization.
    """

    def __init__(
        self,
        db: Optional[EngineeringDatabase] = None,
        core_model: Optional[CoreModel] = None,
        loss_model: Optional[CoreLossModel] = None,
        winding_model: Optional[WindingModel] = None,
        impedance_model: Optional[ImpedanceModel] = None,
        winding_thermal_model: Optional[WindingThermalModel] = None,
        tank_model: Optional[CoolingTankModel] = None,
        cost_model: Optional[CostModel] = None,
    ) -> None:
        self.db = db if db is not None else EngineeringDatabase()
        self.core_model = core_model if core_model is not None else StackedStepCoreModel()
        self.loss_model = loss_model if loss_model is not None else SiliconSteelLossModel()
        self.winding_model = winding_model if winding_model is not None else ConcentricWindingModel()
        self._explicit_impedance_model = impedance_model
        self.winding_thermal_model = (
            winding_thermal_model if winding_thermal_model is not None else LayerWindingThermalModel()
        )
        self.tank_model = tank_model if tank_model is not None else CorrugatedTankModel()
        self.cost_model = cost_model if cost_model is not None else StandardCostModel()

        self._legacy_imp = LegacyV83ImpedanceModel()
        self._exact_imp = ExactMMFImpedanceModel()

    def _select_impedance_model(self, config: ProcessConfig) -> ImpedanceModel:
        if self._explicit_impedance_model is not None:
            return self._explicit_impedance_model
        if config.impedance_model == ImpedanceModelType.EXACT_MMF:
            return self._exact_imp
        return self._legacy_imp

    @staticmethod
    def _compute_constraints(
        spec: TransformerSpec,
        config: ProcessConfig,
        bm: float,
        perf: ElectromagneticPerformance,
        t_lv: float,
        t_hv: float,
        tank: Optional[CorrugatedTankState],
    ) -> Dict[str, float]:
        """Return normalized constraint dictionary g(x) <= 0 (feasible iff all <= 0)."""
        g: Dict[str, float] = {}
        g["no_load_loss"] = (perf.no_load_loss_w - spec.po_std_w * spec.po_margin) / max(1.0, spec.po_std_w)
        g["load_loss"] = (perf.load_loss_w - spec.pk_std_w * spec.pk_margin) / max(1.0, spec.pk_std_w)

        uk_tol_abs = spec.uk_std_pct * (spec.uk_tolerance_pct / 100.0)
        g["impedance_band"] = (abs(perf.uk_pct - spec.uk_std_pct) - uk_tol_abs) / max(0.1, spec.uk_std_pct)

        g["no_load_current"] = (perf.no_load_current_pct - spec.i0_std_pct) / max(0.05, spec.i0_std_pct)
        g["lv_temp_rise"] = (t_lv - spec.winding_temp_rise_limit_k) / max(1.0, spec.winding_temp_rise_limit_k)
        g["hv_temp_rise"] = (t_hv - spec.winding_temp_rise_limit_k) / max(1.0, spec.winding_temp_rise_limit_k)
        g["flux_density_upper"] = (bm - spec.bm_hard_max_t) / spec.bm_hard_max_t
        g["flux_density_window_hi"] = (bm - spec.bm_max_t) / max(0.1, spec.bm_max_t)
        g["flux_density_window_lo"] = (spec.bm_min_t - bm) / max(0.1, spec.bm_min_t)

        if tank is not None:
            g["oil_mean_temp_rise"] = (tank.oil_mean_temp_rise_k - config.tank_mean_oil_limit_k) / config.tank_mean_oil_limit_k
            g["top_oil_temp_rise"] = (tank.top_oil_temp_rise_k - config.tank_top_oil_limit_k) / config.tank_top_oil_limit_k
            if config.tank_control_mode == TankControlMode.EXPANSION:
                g["tank_expansion"] = (tank.oil_expansion_kg - tank.fin_expansion_capacity_kg) / max(1.0, tank.oil_expansion_kg)
            else:
                g["tank_pressure"] = (tank.max_pressure_kpa - config.tank_max_pressure_kpa) / config.tank_max_pressure_kpa
        return g

    def evaluate(
        self,
        spec: TransformerSpec,
        variables: DesignVariables,
        config: ProcessConfig,
        *,
        include_tank: Optional[bool] = None,
    ) -> EvaluationResult:
        """Execute full 8-stage electromagnetic + thermal + cost evaluation."""
        warnings: List[str] = []

        # Stage 1: Electrical base
        electrical = compute_electrical_base(spec, config)

        # Stage 2: Core section (front half)
        core_section = self.core_model.build_section(variables, config, self.db)

        # Stage 3: Flux density, specific loss, turns
        magnetic = self.loss_model.compute_magnetic_state(
            spec, electrical, core_section, variables, config, self.db
        )
        warnings.extend(magnetic.warnings)

        # Stage 4: LV & HV winding geometry, insulation, lengths, resistances, weights
        lv_geom = self.winding_model.build_lv(
            electrical, core_section, magnetic, variables, config, self.db
        )
        hv_geom = self.winding_model.build_hv(
            spec, electrical, core_section, magnetic, lv_geom, variables, config, self.db
        )

        # Stage 5: Core frame closure (window height, center distance, limb/yoke weights)
        core_frame = self.core_model.assemble_frame(core_section, hv_geom, lv_geom, config)

        # Stage 6: No-load, load loss, and short-circuit impedance
        ko, po, ir, ix, io, va, vae, vab, nl_warnings = self.loss_model.compute_no_load(
            spec, core_section, magnetic, core_frame, config, self.db
        )
        warnings.extend(nl_warnings)

        p1, p5, p2, kp, pk = compute_load_loss(spec, electrical, lv_geom, hv_geom, config)

        imp_model = self._select_impedance_model(config)
        imp = imp_model.compute_impedance(
            spec, electrical, magnetic, lv_geom, hv_geom, pk, config
        )

        performance = ElectromagneticPerformance(
            core_loss_factor_ko=ko,
            no_load_loss_w=po,
            no_load_current_active_pct=ir,
            no_load_current_reactive_pct=ix,
            no_load_current_pct=io,
            unit_va_limb=va,
            unit_va_yoke=vae,
            unit_va_joint=vab,
            hv_dc_loss_rated_w=p1,
            hv_dc_loss_min_tap_w=p5,
            lv_dc_loss_w=p2,
            stray_loss_factor_kp=kp,
            load_loss_w=pk,
            total_loss_w=pk + po,
            impedance_model=str(imp["impedance_model"]),
            reactance_height_cm=float(imp["reactance_height_cm"]),
            rogowski_factor=float(imp["rogowski_factor"]),
            reactance_calib_factor_kk=float(imp["reactance_calib_factor_kk"]),
            leakage_d2_cm2=float(imp["leakage_d2_cm2"]),
            leakage_dc2_cm2=float(imp["leakage_dc2_cm2"]),
            leakage_dz_cm2=float(imp["leakage_dz_cm2"]),
            leakage_d5_cm2=float(imp["leakage_d5_cm2"]),
            leakage_dc1_cm2=float(imp["leakage_dc1_cm2"]),
            leakage_dc3_cm2=float(imp["leakage_dc3_cm2"]),
            leakage_d3_cm2=float(imp["leakage_d3_cm2"]),
            leakage_area_total_cm2=float(imp["leakage_area_total_cm2"]),
            ux_pct=float(imp["ux_pct"]),
            ur_pct=float(imp["ur_pct"]),
            uk_pct=float(imp["uk_pct"]),
            warnings=tuple(nl_warnings),
        )

        # Stage 7a: LV & HV winding temperature rise
        lv_thermal = self.winding_thermal_model.compute_lv_thermal(
            spec, core_section, lv_geom, p2, config
        )
        hv_thermal = self.winding_thermal_model.compute_hv_thermal(
            spec, core_section, hv_geom, p1, p5, config
        )

        # Stage 7b: Optional corrugated tank iteration
        run_tank = config.include_tank if include_tank is None else include_tank
        tank: Optional[CorrugatedTankState] = None
        if run_tank:
            tank = self.tank_model.compute_tank(
                spec, core_section, core_frame, lv_geom, hv_geom, performance, config, self.db
            )
            if not tank.converged:
                warnings.append("Corrugated tank fin depth hit upper bound (500 mm) without satisfying all limits.")

        # Stage 8: Cost & continuous constraints
        cost = self.cost_model.compute_cost(lv_geom, hv_geom, core_frame, tank, config)

        constraints = self._compute_constraints(
            spec,
            config,
            magnetic.limb_flux_density_t,
            performance,
            lv_thermal.total_temp_rise_k,
            hv_thermal.total_temp_rise_k,
            tank,
        )
        # Hard feasibility check (excludes soft Bm window bounds when manual design is evaluated outside window)
        hard_keys = [
            "no_load_loss",
            "load_loss",
            "impedance_band",
            "no_load_current",
            "lv_temp_rise",
            "hv_temp_rise",
            "flux_density_upper",
        ]
        if tank is not None:
            hard_keys.extend(
                [k for k in ("oil_mean_temp_rise", "top_oil_temp_rise", "tank_pressure", "tank_expansion") if k in constraints]
            )
        max_violation = max(0.0, *(constraints[k] for k in hard_keys))
        is_feasible = max_violation <= 1e-12

        return EvaluationResult(
            spec=spec,
            config=config,
            variables=variables,
            electrical=electrical,
            core_section=core_section,
            magnetic=magnetic,
            lv_winding=lv_geom,
            hv_winding=hv_geom,
            core_frame=core_frame,
            performance=performance,
            lv_thermal=lv_thermal,
            hv_thermal=hv_thermal,
            tank=tank,
            cost=cost,
            constraints=constraints,
            is_feasible=is_feasible,
            max_violation=max_violation,
            warnings=tuple(warnings),
        )
