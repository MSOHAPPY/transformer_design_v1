"""Stages 3 & 6a: Silicon steel flux density, specific loss (PM), and excitation (VA)."""
from __future__ import annotations

import math
from typing import List, Tuple

from ...data_loader import EngineeringDatabase
from ...domain import (
    TransformerSpec,
    ProcessConfig,
    DesignVariables,
    YokeType,
    FidelityMode,
    ElectricalBase,
    CoreSectionState,
    MagneticState,
    CoreFrameState,
)
from ..numerics import vba_int, vba_cint, vba_round_half_up, eval_poly_desc


class SiliconSteelLossModel:
    """Silicon steel core loss & no-load excitation model backed by silicon_steel.json."""

    def _eval_pm(
        self,
        grade: str,
        bm: float,
        freq_hz: float,
        db: EngineeringDatabase,
        fidelity: FidelityMode,
        *,
        is_yoke_for_27i_legacy: bool = False,
        limb_bm_for_27i_legacy: float = 0.0,
    ) -> Tuple[float, List[str]]:
        warnings: List[str] = []
        grades = db.silicon_steel["grades"]
        if grade not in grades:
            raise KeyError(f"Unknown silicon steel grade: {grade}")
        g = grades[grade]

        # V83 bug replication in LEGACY_V83 mode: PM60 missed 23QG100 (returned 0)
        if fidelity == FidelityMode.LEGACY_V83 and freq_hz == 60.0 and grade == "23QG100":
            return 0.0, ["LEGACY_V83: PM60 missing 23QG100 branch (returned 0.0)"]

        bm_eval = bm
        if fidelity == FidelityMode.ACCURATE:
            b_lo, b_hi = g["valid_bm_range"]
            if bm < b_lo:
                warnings.append(
                    f"Flux density {bm:.4f}T below valid polynomial lower bound {b_lo}T for {grade}; clamped to avoid oscillation."
                )
                bm_eval = b_lo
            elif bm > b_hi:
                warnings.append(
                    f"Flux density {bm:.4f}T exceeds valid upper bound {b_hi}T for {grade}."
                )

        coeffs = g["pm50_poly_desc"]
        scale = float(g.get("pm50_scale", 1.0))
        shift = float(g.get("pm50_bm_shift", 0.0))

        if (
            fidelity == FidelityMode.LEGACY_V83
            and is_yoke_for_27i_legacy
            and grade == "27-Ⅰ"
        ):
            # Replicate V83 L1771/L1879 bug where leading term used BM instead of BME
            x_e = bm_eval + shift
            x_l = limb_bm_for_27i_legacy + shift
            val = (
                coeffs[0] * (x_l ** 4)
                + coeffs[1] * (x_e ** 3)
                + coeffs[2] * (x_e ** 2)
                + coeffs[3] * x_e
                + coeffs[4]
            ) * scale
        else:
            val = eval_poly_desc(coeffs, bm_eval + shift) * scale

        if freq_hz == 60.0:
            val *= float(db.silicon_steel["freq_60hz_factor"])
        elif freq_hz != 50.0:
            # Steinmetz-like approximate frequency scaling if non-50/60 Hz requested
            val *= (freq_hz / 50.0) ** 1.3

        if fidelity == FidelityMode.ACCURATE and val < 0.0:
            warnings.append(f"Clamped negative fitted PM ({val:.4f}) to 0.0 for {grade} at B={bm:.4f}T.")
            val = 0.0

        return val, warnings

    def _eval_va(
        self,
        grade: str,
        bm: float,
        freq_hz: float,
        db: EngineeringDatabase,
        fidelity: FidelityMode,
    ) -> Tuple[float, List[str]]:
        warnings: List[str] = []
        g = db.silicon_steel["grades"][grade]
        if g.get("va50_missing", False):
            msg = (
                f"Grade '{grade}' has no excitation (VA/kg) curve in V83 dataset; "
                "VA defaults to 0.0 (no-load current IX will only reflect core joints)."
            )
            warnings.append(msg)
            return 0.0, warnings

        split_bm = float(g["va50_split_bm"])
        coeffs = g["va50_low_poly_desc"] if bm <= split_bm else g["va50_high_poly_desc"]
        val = eval_poly_desc(coeffs, bm)
        if freq_hz == 60.0:
            val *= float(db.silicon_steel["freq_60hz_factor"])
        elif freq_hz != 50.0:
            val *= (freq_hz / 50.0) ** 1.3
        return max(0.0, val) if fidelity == FidelityMode.ACCURATE else val, warnings

    def _eval_vab(
        self,
        bm_ref: float,
        freq_hz: float,
        db: EngineeringDatabase,
        fidelity: FidelityMode,
    ) -> float:
        sqrt2 = 1.414 if fidelity == FidelityMode.LEGACY_V83 else math.sqrt(2.0)
        bmj = bm_ref / sqrt2
        joint = db.silicon_steel["joint_vab_50hz"]
        coeffs = (
            joint["low_poly_desc"]
            if bmj <= float(joint["split_bmj"])
            else joint["high_poly_desc"]
        )
        val = eval_poly_desc(coeffs, bmj)
        if freq_hz == 60.0:
            val *= float(db.silicon_steel["freq_60hz_factor"])
        elif freq_hz != 50.0:
            val *= (freq_hz / 50.0) ** 1.3
        return max(0.0, val) if fidelity == FidelityMode.ACCURATE else val

    def compute_magnetic_state(
        self,
        spec: TransformerSpec,
        electrical: ElectricalBase,
        core_section: CoreSectionState,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> MagneticState:
        """Stage 3: Compute ET, BM/BME, PM/PME, and HV rated/tap turns."""
        n2 = int(variables.lv_turns)
        qc = core_section.limb_net_area_cm2
        qce = core_section.yoke_net_area_cm2
        f = spec.frequency_hz
        warnings: List[str] = []

        if config.fidelity == FidelityMode.LEGACY_V83:
            if electrical.lv_conn == "d":
                et = vba_round_half_up(electrical.u_lv_rated_v / n2 * 1000.0) * 0.001
            else:
                et = vba_round_half_up(electrical.u_lv_rated_v / (n2 * 1.732) * 1000.0) * 0.001

            freq_scale = (50.0 / 60.0) if f == 60.0 else (50.0 / f)
            bm = vba_int(450000.0 * freq_scale * et / qc) * 0.0001
            if config.yoke_type == YokeType.LARGE_YOKE:
                bme = vba_int(450000.0 * freq_scale * et / qce) * 0.0001
            else:
                bme = bm

            ww1 = 1.0 if electrical.hv_conn == "D" else 1.732
            n1 = vba_int(electrical.u_hv_rated_v / (ww1 * et))
            n3 = vba_int(electrical.u_hv_max_tap_v / (ww1 * et))
            n5 = vba_int(electrical.u_hv_min_tap_v / (ww1 * et))
        else:
            sqrt3 = math.sqrt(3.0)
            et = (
                electrical.u_lv_rated_v / n2
                if electrical.lv_conn == "d"
                else electrical.u_lv_rated_v / (n2 * sqrt3)
            )
            # Exact Faraday's law: ET = sqrt(2)*pi*f*B*A_fe(m^2) = sqrt(2)*pi*f*B*QC*1e-4
            faraday_k = math.sqrt(2.0) * math.pi * f * 1e-4
            bm = et / (faraday_k * qc)
            bme = et / (faraday_k * qce) if config.yoke_type == YokeType.LARGE_YOKE else bm

            ww1 = 1.0 if electrical.hv_conn == "D" else sqrt3
            n1 = int(round(electrical.u_hv_rated_v / (ww1 * et)))
            n3 = int(round(electrical.u_hv_max_tap_v / (ww1 * et)))
            n5 = int(round(electrical.u_hv_min_tap_v / (ww1 * et)))

        pm, w1 = self._eval_pm(config.steel_grade, bm, f, db, config.fidelity)
        warnings.extend(w1)

        if config.yoke_type == YokeType.LARGE_YOKE:
            pme, w2 = self._eval_pm(
                config.steel_grade,
                bme,
                f,
                db,
                config.fidelity,
                is_yoke_for_27i_legacy=True,
                limb_bm_for_27i_legacy=bm,
            )
            warnings.extend(w2)
        else:
            pme = pm

        return MagneticState(
            volts_per_turn_v=et,
            limb_flux_density_t=bm,
            yoke_flux_density_t=bme,
            limb_unit_loss_w_kg=pm,
            yoke_unit_loss_w_kg=pme,
            hv_turns_rated=n1,
            hv_turns_max_tap=n3,
            hv_turns_min_tap=n5,
            lv_turns=n2,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _auto_core_loss_factor(diameter_mm: float, ko_override: float) -> float:
        if ko_override > 0.0:
            return ko_override
        if diameter_mm <= 100.0:
            return 1.25
        if diameter_mm <= 105.0:
            return 1.2 + 0.01 * (105.0 - diameter_mm)
        if diameter_mm <= 125.0:
            return 1.2
        if diameter_mm <= 135.0:
            return 1.15 + 0.005 * (135.0 - diameter_mm)
        return 1.15

    def compute_no_load(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        magnetic: MagneticState,
        core_frame: CoreFrameState,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> Tuple[float, float, float, float, float, float, float, float, Tuple[str, ...]]:
        """Stage 6a: Return (ko, po, ir, ix, io, va, vae, vab, warnings)."""
        ko = self._auto_core_loss_factor(core_section.diameter_mm, config.core_loss_factor)
        raw_po = ko * (
            magnetic.limb_unit_loss_w_kg * core_frame.limb_weight_kg
            + magnetic.yoke_unit_loss_w_kg * core_frame.yoke_weight_kg
        )
        po = float(vba_round_half_up(raw_po)) if config.fidelity == FidelityMode.LEGACY_V83 else raw_po

        p_kva = spec.capacity_kva
        warnings: List[str] = []

        va, w_va = self._eval_va(
            config.steel_grade, magnetic.limb_flux_density_t, spec.frequency_hz, db, config.fidelity
        )
        warnings.extend(w_va)

        sqrt2 = 1.414 if config.fidelity == FidelityMode.LEGACY_V83 else math.sqrt(2.0)

        if config.yoke_type == YokeType.LARGE_YOKE:
            vae, w_vae = self._eval_va(
                config.steel_grade,
                magnetic.yoke_flux_density_t,
                spec.frequency_hz,
                db,
                config.fidelity,
            )
            warnings.extend(w_vae)
            vab = self._eval_vab(
                magnetic.yoke_flux_density_t, spec.frequency_hz, db, config.fidelity
            )
            raw_ix = (
                1.15
                * (
                    va * core_frame.limb_weight_kg
                    + vae * core_frame.yoke_weight_kg
                    + 6.0 * sqrt2 * core_section.limb_net_area_cm2 * vab
                )
                / (p_kva * 10.0)
            )
        else:
            vae = va
            vab = self._eval_vab(
                magnetic.limb_flux_density_t, spec.frequency_hz, db, config.fidelity
            )
            raw_ix = (
                1.15
                * (
                    core_frame.total_weight_kg * va
                    + 6.0 * sqrt2 * core_section.limb_net_area_cm2 * vab
                )
                / (p_kva * 10.0)
            )

        raw_ir = po / (p_kva * 10.0)
        if config.fidelity == FidelityMode.LEGACY_V83:
            ir = vba_round_half_up(raw_ir * 100.0) * 0.01
            if spec.frequency_hz == 60.0:
                ix = vba_cint(raw_ix * 100.0) / 100.0
            else:
                ix = vba_int(raw_ix * 100.0) / 100.0
            io = vba_round_half_up(math.hypot(ix, ir) * 100.0) * 0.01
        else:
            ir = raw_ir
            ix = raw_ix
            io = math.hypot(ix, ir)

        return ko, po, ir, ix, io, va, vae, vab, tuple(warnings)
