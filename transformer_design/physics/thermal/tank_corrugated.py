"""Stage 7b: Corrugated oil tank thermal-hydraulic-structural closed-loop model (BTCM1)."""
from __future__ import annotations

from ...data_loader import EngineeringDatabase
from ...domain import (
    TransformerSpec,
    ProcessConfig,
    TankControlMode,
    CoreSectionState,
    CoreFrameState,
    WindingGeometry,
    ElectromagneticPerformance,
    CorrugatedTankState,
)
from ..numerics import vba_int, vba_round_half_up


class CorrugatedTankModel:
    """Closed-loop corrugated wall tank sizing, cooling, pressure, deflection & weight model."""

    MAX_FIN_DEPTH_MM = 500.0

    def compute_tank(
        self,
        spec: TransformerSpec,
        core_section: CoreSectionState,
        core_frame: CoreFrameState,
        lv_geom: WindingGeometry,
        hv_geom: WindingGeometry,
        performance: ElectromagneticPerformance,
        config: ProcessConfig,
        db: EngineeringDatabase,
    ) -> CorrugatedTankState:
        p = spec.capacity_kva
        u1 = spec.hv_line_voltage_v
        doo = core_section.diameter_mm
        mo = core_frame.center_distance_mm
        hw = core_frame.window_height_mm
        d33d = hv_geom.outer_diam_window_mm
        d33c = hv_geom.outer_diam_outside_mm

        short_side_fins = config.tank_short_side_fins
        ghdb_fixed = 40.0

        # Tank clearances (BTCM1 L2509-2526)
        dbb = 75.0
        if p >= 400: dbb = 90.0
        if p >= 630: dbb = 130.0
        if p >= 1000: dbb = 160.0
        if u1 >= 30000: dbb = 140.0

        dll = 70.0
        if p >= 630: dll = 80.0
        if p >= 1000: dll = 100.0
        if u1 >= 30000: dll = 140.0

        dhh = 145.0
        if p >= 800: dhh = 170.0
        if p >= 1000: dhh = 250.0
        if u1 >= 30000: dhh = 290.0

        dhh1 = 19.0 if p >= 250 else 15.0
        ll = float(vba_int((2.0 * mo + d33d + dll + 5.0) * 0.1) * 10)
        lb = float(vba_int((d33c + dbb + 5.0) * 0.1) * 10)
        lh = float(vba_int((2.0 * doo + hw + dhh + dhh1 + 5.0) * 0.1) * 10)

        md = float(config.tank_fin_thickness_mm)
        qq = float(config.tank_fin_pitch_mm)
        tyt = float(config.tank_top_oil_limit_k)
        tp_limit = float(config.tank_mean_oil_limit_k)
        p_limit = float(config.tank_max_pressure_kpa)

        ab1 = doo + dhh1 + 25.0
        hq = hw / 2.0 + doo + dhh1
        bh = ab1 - 70.0

        rl, rb, rd1 = 60, 40, 6
        if 630 < p < 1250:
            rl, rb, rd1 = 75, 50, 6
        elif p >= 1250:
            rl, rb, rd1 = 75, 50, 8

        bb1 = float(vba_int((lh - rl - bh) / 100.0) * 100)
        if bb1 > 1600.0:
            bb1 = 1600.0
        bb1 = max(200.0, bb1)
        th = lh - rl - bb1 + 16.0

        # Long-side & short-side fin counts
        w1 = ll - 44.0 - 33.0 - md
        zw = w1 - 6.0 - md * 3.0
        cw = vba_round_half_up(zw / qq)
        aw = cw + 1
        while w1 < (cw * qq + 6.0 + md * 3.0) and cw > 1:
            cw -= 1
            aw -= 1
        w2 = cw * qq + 6.0 + md * 3.0
        e1 = float(vba_int((w1 - w2) / 2.0 + 38.5))
        e2 = (e1 - 38.0) + 27.0 + 15.0
        e12 = e1 + e2
        if e1 > qq + 5.0:
            e1 = qq + 5.0
            e2 = e12 - e1

        w3 = lb - 38.0 - 27.0 - md
        zu = w3 - 6.0 - md * 3.0
        dw = vba_round_half_up(zu / qq)
        bw = dw + 1
        while w3 < (dw * qq + 6.0 + md * 2.0) and dw > 1:
            dw -= 1
            bw -= 1
        w4 = dw * qq + 6.0 + md * 2.0
        e3 = float(vba_int((w3 - w4) / 2.0 + 38.5))
        e4 = (e3 - 38.0) + 27.0 + 15.0
        e34 = e3 + e4
        if e3 > qq + 5.0:
            e3 = qq + 5.0
            e4 = e34 - e3

        if e1 < e3:
            e3 = e1
            e4 = e34 - e3
        elif e3 < e1:
            e1 = e3
            e2 = e12 - e1

        nc = (aw + bw) * 2
        ee = qq - 10.0

        # Active part displacement volume
        cu1 = float(db.conductors[hv_geom.material]["oil_displacement_density_g_cm3"])
        cu2 = float(db.conductors[lv_geom.material]["oil_displacement_density_g_cm3"])
        g3 = hv_geom.gross_weight_kg
        g4 = lv_geom.gross_weight_kg
        gm = core_frame.total_weight_kg
        vq = float(vba_int(g3 / cu1 + g4 / cu2 + gm / 7.8))
        vx = ll * lb * lh / 1e6 * 0.9
        gu = float(vba_round_half_up(vx - vq))
        gq = float(vba_round_half_up(1.15 * (g3 + g4 + gm)))
        bt = 8.0 if p >= 1000 else 6.0
        gt = vba_round_half_up((ll * lb * bt / 1e6) * 7.85 * 100.0) / 100.0
        bd1 = 4.0
        gd = vba_round_half_up(((ll * (lb + 2.0 * th) + lb * (2.0 * th)) * bd1 / 1e6) * 7.85 * 100.0) / 100.0

        # Internal closed-loop iteration on fin depth GH (step +5 mm)
        gh = 165.0
        converged = False
        while gh < self.MAX_FIN_DEPTH_MM:
            gh += 5.0
            if bb1 != 1250.0:
                if bb1 in (800.0, 1000.0) and (95.0 < gh < 130.0):
                    gh = 130.0
                if bb1 in (800.0, 1000.0) and (200.0 < gh < 235.0):
                    gh = 235.0

            ghdb = gh if short_side_fins else ghdb_fixed
            r_val = (
                2.8e-8 * (gh ** 4)
                - 3.3305e-5 * (gh ** 3)
                + 0.0148 * (gh ** 2)
                - 3.065 * gh
                + 564.0
            )
            if qq == 40.0:
                r_val *= 0.95
            rr = r_val / 540.0

            sa = ll * lb * 1e-6 * 0.75
            sbc = (
                gh * 2.0 * (aw * 2 - 4) * bb1 * rr
                + ee * (aw * 2 - 4) * bb1 * rr
                + gh * 4.0 * bb1
            ) * 1e-6
            sbd = (
                ghdb * 2.0 * (bw * 2 - 4) * bb1 * rr
                + ee * (bw * 2 - 4) * bb1 * rr
                + ghdb * 4.0 * bb1
            ) * 1e-6
            sb = sbc + sbd
            sc = (lh - bb1) * 2.0 * (ll + lb) * 1e-6
            sd = 0.0
            if qq == 50.0:
                sd = (nc - 8) * bb1 * ee * 1e-6 * 372.0 / 540.0
            elif qq == 55.0:
                sd = (nc - 8) * bb1 * ee * 1e-6 * 395.0 / 540.0
            elif qq == 60.0:
                sd = (nc - 8) * bb1 * ee * 1e-6 * 418.0 / 540.0
            elif qq == 80.0:
                sd = (nc - 8) * bb1 * ee * 1e-6 * 509.0 / 540.0
            elif qq == 100.0:
                sd = (nc - 8) * bb1 * ee * 1e-6

            se = (e1 + e2 + e3 + e4) * 2.0 * 1e-6 * bb1
            sg = vba_round_half_up((sa + sb + sc + sd + se) * 1000.0) / 1000.0

            qt = performance.total_loss_w / sg
            tp = 0.262 * (qt ** 0.8)

            w5 = float(vba_int(cw * qq + e1 + e2 + 3.0 * md + 6.5))
            w6 = float(vba_int(dw * qq + e3 + e4 + 3.0 * md + 6.5))
            hz = bb1 / 2.0 + (lh - bb1 - 65.0)
            kh = hq / hz
            ht = kh + 0.00665 * tp
            tz = 2.0
            for thr, tval in (
                (0.71, 2.5), (0.81, 3.0), (0.89, 3.5), (0.95, 4.0),
                (1.00, 4.5), (1.03, 5.0), (1.06, 6.0), (1.11, 7.0), (1.16, 8.0),
            ):
                if ht >= thr:
                    tz = tval
            ty = 1.2 * tp + tz

            oi = float(
                vba_round_half_up(
                    aw * 2 * (gh / 100.0 * 0.06 * bb1 * 0.9 / 100.0)
                    + bw * 2 * (ghdb / 100.0 * 0.06 * bb1 * 0.9 / 100.0)
                )
            )
            gy = gu + oi
            kf = (
                aw * 2 * (qq + gh + gh - 10.0) * bb1 / 1e6
                + bw * 2 * (qq + ghdb + ghdb - 10.0) * bb1 / 1e6
            )
            el = (e1 + e2 + e3 + e4 - 30.0) * 2.0
            lg = vba_round_half_up(md * (kf + bb1 * el / 1e6) * 7.85 * 100.0) / 100.0
            gz1 = float(vba_round_half_up((gt + lg + gd) * 1.2))
            gbz = float(vba_round_half_up(gq + gy + gz1))

            doog = 50.0 * 0.0007 * (gu + oi)
            kk3 = (md / 1.25) ** 3
            kk0 = 88.9 * kk3
            kk2 = 0.995 / kk3
            bbd = bb1 * 0.01
            ghd = gh * 0.01
            active_fins = nc if short_side_fins else (aw * 2)
            denom = max(1e-6, active_fins * max(0.1, bbd - ghd) * (ghd ** 5))
            ppa = doog / 0.9 * kk0 / denom * 98.04
            ff = ppa / 98.04 * (ghd ** 4) * kk2

            kgh = 0.0012 * (gh ** 2) - 0.3283 * gh + 56.181
            ghz = 0.06 * bbd * ghd * active_fins * 0.9 * kgh / 100.0

            if tp >= tp_limit:
                continue
            if ty > tyt:
                continue
            if config.tank_control_mode == TankControlMode.EXPANSION:
                if doog > ghz:
                    continue
            else:
                if ppa > p_limit:
                    continue
            converged = True
            break

        return CorrugatedTankState(
            inner_length_mm=ll,
            inner_width_mm=lb,
            inner_height_mm=lh,
            fin_height_mm=bb1,
            fin_thickness_mm=md,
            fin_pitch_mm=qq,
            bottom_basin_height_mm=th,
            long_side_fin_depth_mm=gh,
            short_side_fin_depth_mm=ghdb,
            long_side_fin_count=aw,
            short_side_fin_count=bw,
            long_side_formed_len_mm=w5,
            short_side_formed_len_mm=w6,
            flange_angle_steel=f"{rl}X{rb}X{rd1}",
            cooling_area_m2=sg,
            oil_mean_temp_rise_k=tp,
            top_oil_temp_rise_k=ty,
            oil_expansion_kg=doog,
            fin_expansion_coeff=kgh,
            fin_expansion_capacity_kg=ghz,
            max_pressure_kpa=ppa,
            max_deflection_mm=ff,
            active_part_weight_kg=gq,
            oil_weight_kg=gy,
            tank_total_weight_kg=gz1,
            corrugated_sheet_weight_kg=lg,
            cover_and_bottom_weight_kg=round(gt + gd, 2),
            accessories_weight_kg=round(gz1 - lg - gt - gd, 2),
            total_transformer_weight_kg=gbz,
            converged=converged,
        )
