"""Stages 2 & 5: Stacked stepped iron core model (circular/oblong, round/D/large yoke)."""
from __future__ import annotations

from typing import List

from ...data_loader import EngineeringDatabase
from ...domain import (
    CoreCrossSection,
    YokeType,
    WindingType,
    FidelityMode,
    ProcessConfig,
    DesignVariables,
    CoreSectionState,
    CoreFrameState,
    WindingGeometry,
)
from ..numerics import vba_int, vba_cint, vba_round_half_up


class StackedStepCoreModel:
    """Three-phase three-limb stacked stepped silicon steel core."""

    STEEL_DENSITY_G_CM3 = 7.65

    @staticmethod
    def _effective_step_removal(config: ProcessConfig) -> float:
        """Clear QJ when non-foil LV winding is selected (fixes V83 copper flat wire typo)."""
        qj = config.step_removal_mm
        if qj <= 0.0:
            return 0.0
        if config.fidelity == FidelityMode.ACCURATE:
            if config.lv_winding_type != WindingType.FOIL:
                return 0.0
        else:
            # In V83 L122: only "低压扁线" (typo for copper flat), Al flat, round wires cleared QJ
            if config.lv_winding_type == WindingType.ROUND_WIRE:
                return 0.0
            if (
                config.lv_winding_type == WindingType.FLAT_WIRE
                and config.lv_material.value == "aluminum"
            ):
                return 0.0
        return qj

    @staticmethod
    def _apply_step_removal(
        b0: List[float], qj: float, round_cint: bool = False
    ) -> List[float]:
        """Apply one-sided step removal QJ starting from outermost step."""
        b01 = list(b0)
        if qj <= 0.0:
            return b01
        ca = 0.0
        for idx in range(len(b0) - 1, -1, -1):
            ca += b0[idx]
            if ca <= qj:
                b01[idx] = 0.0
            else:
                rem = ca - qj
                b01[idx] = float(vba_cint(rem)) if round_cint else rem
                break
        return b01

    def build_section(
        self,
        variables: DesignVariables,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> CoreSectionState:
        """Stage 2: Look up core steps and calculate limb/yoke net iron areas."""
        if config.core_table_override:
            table_name = config.core_table_override
        elif config.core_section == CoreCrossSection.OBLONG:
            table_name = "TX52005"
        else:
            table_name = "TXB52005"

        table = db.get_core_table(table_name)
        d_key = int(round(variables.core_diameter_mm))
        if d_key not in table:
            raise ValueError(
                f"Core diameter {variables.core_diameter_mm} mm not found in table {table_name} "
                f"(valid range {min(table)}..{max(table)} mm)."
            )
        rec = table[d_key]

        if config.core_section == CoreCrossSection.CIRCULAR:
            lb0 = 0.0
            a0 = list(rec.widths_mm)
            b0 = list(rec.half_thicknesses_mm)
        else:
            lb0 = float(variables.oblong_extension_mm)
            a0 = [float(variables.core_diameter_mm)] + list(rec.widths_mm)
            b0 = [lb0 / 2.0] + list(rec.half_thicknesses_mm)

        n_steps = len(a0)
        qj = self._effective_step_removal(config)
        b01 = self._apply_step_removal(b0, qj, round_cint=False)

        kq = config.stack_factor
        qc = sum((b0[i] + b01[i]) * a0[i] * 0.01 for i in range(n_steps)) * kq

        if config.yoke_type == YokeType.LARGE_YOKE:
            # E0(0)=A0(0), E0(j)=A0(j-1)
            e0 = [a0[0]] + [a0[j - 1] for j in range(1, n_steps)]
            if config.fidelity == FidelityMode.LEGACY_V83:
                # Replicate V83 L1542: ignores QJ in QCE by using 2*B0(j)
                qce = sum(2.0 * b0[j] * e0[j] * 0.01 for j in range(n_steps)) * kq
            else:
                # Fix: yoke area consistent with yoke weight GI using (B0 + B01)
                qce = sum((b0[j] + b01[j]) * e0[j] * 0.01 for j in range(n_steps)) * kq
        else:
            e0 = list(a0)
            qce = qc

        return CoreSectionState(
            table_name=table_name,
            diameter_mm=float(variables.core_diameter_mm),
            oblong_extension_mm=lb0,
            step_count=n_steps,
            step_widths_mm=tuple(a0),
            step_thick_full_mm=tuple(b0),
            step_thick_trimmed_mm=tuple(b01),
            yoke_widths_mm=tuple(e0),
            limb_net_area_cm2=qc,
            yoke_net_area_cm2=qce,
        )

    def _compute_d_yoke_offsets(
        self, a0: tuple[float, ...], n_steps: int, fidelity: FidelityMode
    ) -> List[float]:
        """Compute D-yoke step offsets D0(j) for each step j in 0..n_steps-1."""
        d0 = [0.0] * n_steps
        if fidelity == FidelityMode.LEGACY_V83:
            # Exact V83 L1602-1608 table
            mapping = {
                4: (3, [4]),
                5: (4, [5]),
                6: (4, [5, 6]),
                7: (5, [6, 7]),
                8: (5, [6, 7, 8]),
                9: (6, [7, 8, 9]),
                10: (6, [7, 8, 9, 10]),
            }
            if n_steps in mapping:
                ref_idx, idxs = mapping[n_steps]
                for k in idxs:
                    if k < n_steps:
                        d0[k] = a0[ref_idx] - a0[k]
            return d0

        # ACCURATE mode: fixes 0-index bug for n_steps=4,5 and adds n_steps=11 (oblong 10+1)
        if n_steps == 4:
            ref_idx, start_idx = 2, 3
        elif n_steps == 5:
            ref_idx, start_idx = 3, 4
        elif n_steps == 6:
            ref_idx, start_idx = 4, 5
        elif n_steps == 7:
            ref_idx, start_idx = 5, 6
        elif n_steps == 8:
            ref_idx, start_idx = 5, 6
        elif n_steps == 9:
            ref_idx, start_idx = 6, 7
        elif n_steps == 10:
            ref_idx, start_idx = 6, 7
        elif n_steps >= 11:
            ref_idx, start_idx = n_steps - 4, n_steps - 3
        else:
            return d0

        for k in range(start_idx, n_steps):
            d0[k] = a0[ref_idx] - a0[k]
        return d0

    def assemble_frame(
        self,
        core_section: CoreSectionState,
        hv_geom: WindingGeometry,
        lv_geom: WindingGeometry,
        config: ProcessConfig,
    ) -> CoreFrameState:
        """Stage 5: Compute window dimensions, step heights, and iron limb/yoke weights."""
        clr = config.clearances
        h21_lv = lv_geom.axial_height_mm + lv_geom.end_insulation_mm * 2.0
        h21_hv = hv_geom.axial_height_mm + hv_geom.end_insulation_mm * 2.0
        h21 = max(h21_lv, h21_hv)

        mo = hv_geom.outer_diam_window_mm + clr.phase_to_phase_mm
        if config.fidelity == FidelityMode.LEGACY_V83:
            hw = float(vba_int(h21 + clr.window_clearance_mm))
        else:
            hw = h21 + clr.window_clearance_mm

        a0 = core_section.step_widths_mm
        b0 = core_section.step_thick_full_mm
        b01 = core_section.step_thick_trimmed_mm
        e0 = core_section.yoke_widths_mm
        n = core_section.step_count

        if config.yoke_type == YokeType.ROUND_YOKE:
            h0 = [hw + a0[0] - a0[j] for j in range(n)]
            gm0_e = sum(a0[j] * (mo * 2.0 + a0[j]) * (b0[j] + b01[j]) * 2.0 for j in range(n))
        elif config.yoke_type == YokeType.D_YOKE:
            d0 = self._compute_d_yoke_offsets(a0, n, config.fidelity)
            h0 = [hw + d0[j] * 2.0 for j in range(n)]
            gm0_e = sum(a0[j] * (mo * 2.0 + a0[j]) * (b0[j] + b01[j]) * 2.0 for j in range(n))
        elif config.yoke_type == YokeType.LARGE_YOKE:
            ref_e = e0[1] if n > 1 else e0[0]
            h0 = [hw + ref_e - e0[j] for j in range(n)]
            gm0_e = sum(e0[j] * (mo * 2.0 + a0[j]) * (b0[j] + b01[j]) * 2.0 for j in range(n))
        else:
            raise ValueError(f"Unsupported yoke type: {config.yoke_type}")

        gm0_z = sum(a0[j] * h0[j] * (b0[j] + b01[j]) * 3.0 for j in range(n))

        kq = config.stack_factor
        # Volume in mm^3 * 7.65 g/cm^3 * 1e-6 kg/mm^3 * KQ
        if config.fidelity == FidelityMode.LEGACY_V83:
            gz = vba_round_half_up(gm0_z * self.STEEL_DENSITY_G_CM3 * 0.0001 * kq) / 100.0
            gi = vba_round_half_up(gm0_e * self.STEEL_DENSITY_G_CM3 * 0.0001 * kq) / 100.0
        else:
            gz = gm0_z * self.STEEL_DENSITY_G_CM3 * 1e-6 * kq
            gi = gm0_e * self.STEEL_DENSITY_G_CM3 * 1e-6 * kq

        gm = gz + gi

        return CoreFrameState(
            winding_total_height_mm=h21,
            center_distance_mm=mo,
            window_height_mm=hw,
            step_window_heights_mm=tuple(h0),
            limb_weight_kg=gz,
            yoke_weight_kg=gi,
            total_weight_kg=gm,
        )
