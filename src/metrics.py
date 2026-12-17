"""Market revenue decomposition (R0/R1/R2), 4-stage curtailment attribution, rolling gap, and §8 audit."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data_loader import TimeSeriesDataset
from src.milp_core import DispatchResult
from src.pricing import compute_market_prices, resolve_bess_physics, resolve_poi_limits


# §8 hard acceptance thresholds
AUDIT_THRESHOLDS = {
    "max_mip_gap": 0.001,                # <= 0.1%
    "max_soc_residual_mwh": 1e-5,        # <= 0.00001 MWh
    "max_power_balance_residual_mw": 1e-5,  # <= 0.00001 MW
    "power_mutex_tol_mw": 1e-5,          # unified power tolerance for mutex & POI bounds
    "max_closed_loop_soc_diff_mwh": 1e-5,  # <= 0.00001 MWh
    "max_rev_recon_diff_eur": 0.01,      # <= 0.01 EUR
}


def compute_rolling_gap(
    rolling_metrics: Dict[str, Any],
    rolling_dispatch: DispatchResult,
    full_metrics: Dict[str, Any],
    full_dispatch: DispatchResult,
) -> Dict[str, Any]:
    """Compute §5.5 rolling foresight gap on both total revenue R2 and BESS increment Delta_R_BESS.

    If either rolling or full reference fails acceptance audit, or rolling fell back to full,
    gap fields are explicitly set to None with a clear reason.
    """
    r_sum = rolling_metrics["summary"]
    f_sum = full_metrics["summary"]
    rolling_verified = bool(
        rolling_dispatch.all_windows_verified_optimal and rolling_metrics["audit"]["all_passed"]
    )
    full_verified = bool(
        full_dispatch.all_windows_verified_optimal and full_metrics["audit"]["all_passed"]
    )

    reasons = []
    if not rolling_verified:
        reasons.append("rolling_result_failed_audit")
    if not full_verified:
        reasons.append("full_reference_failed_audit")
    if rolling_dispatch.used_full_fallback:
        reasons.append("rolling_fell_back_to_full")

    gap_valid = len(reasons) == 0
    invalid_reason = "; ".join(reasons)

    def _gap(val_full: float, val_roll: float) -> tuple[Optional[float], Optional[float]]:
        if not gap_valid:
            return None, None
        diff = float(val_full - val_roll)
        if abs(val_full) < 1e-6:
            return diff, None
        return diff, float(diff / abs(val_full) * 100.0)

    r2_diff, r2_pct = _gap(f_sum["r2_hybrid_post_tax_eur"], r_sum["r2_hybrid_post_tax_eur"])
    bess_diff, bess_pct = _gap(f_sum["delta_r_bess_post_tax_eur"], r_sum["delta_r_bess_post_tax_eur"])

    return {
        "gap_valid": gap_valid,
        "gap_invalid_reason": invalid_reason,
        "rolling_verified": rolling_verified,
        "full_reference_verified": full_verified,
        "rolling_used_full_fallback": rolling_dispatch.used_full_fallback,
        "full_solver_status": full_dispatch.status,
        "full_max_mip_gap": full_dispatch.max_mip_gap,
        "full_audit_passed": full_metrics["audit"]["all_passed"],
        "r2_full_post_tax_eur": f_sum["r2_hybrid_post_tax_eur"],
        "r2_rolling_post_tax_eur": r_sum["r2_hybrid_post_tax_eur"],
        "r2_gap_eur": r2_diff,
        "r2_gap_pct": r2_pct,
        "delta_r_bess_full_post_tax_eur": f_sum["delta_r_bess_post_tax_eur"],
        "delta_r_bess_rolling_post_tax_eur": r_sum["delta_r_bess_post_tax_eur"],
        "delta_r_bess_gap_eur": bess_diff,
        "delta_r_bess_gap_pct": bess_pct,
    }


def _run_acceptance_audit(
    dataset: TimeSeriesDataset,
    cfg: Dict[str, Any],
    dispatch: DispatchResult,
    recomputed_report_rev_eur: float,
    revenue_totals: Dict[str, float],
    monthly_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Independent §8 physical & solver verification over the stitched committed dispatch."""
    ts = dispatch.timeseries
    dt = dataset.dt_hours
    phys = resolve_bess_physics(cfg)
    poi = resolve_poi_limits(dataset, cfg)
    topo = cfg["topology"]
    topo_mode = phys.topology_mode

    # 0. Strict finite-value check across all critical dispatch/revenue series BEFORE any max/sum/compare
    critical_cols = [
        "PV_DC_Avail_MW",
        "DA_Price_EUR_MWh",
        "PV_to_Grid_AC_MW",
        "PV_to_Inv_DC_MW",
        "PV_to_BESS_MW",
        "PV_Curtail_Bus_MW",
        "Grid_to_BESS_AC_MW",
        "BESS_Discharge_AC_MW",
        "POI_Export_AC_MW",
        "Cell_Charge_MW",
        "Cell_Discharge_MW",
        "SOC_MWh",
        "Slot_Pre_Tax_Rev_EUR",
        "Slot_IVPEE_Tax_EUR",
        "Slot_Post_Tax_Rev_EUR",
    ]
    nonfinite_details: List[str] = []
    for col in critical_cols:
        arr = ts[col].to_numpy(dtype=float)
        bad_mask = ~np.isfinite(arr)
        if np.any(bad_mask):
            first_idx = int(np.flatnonzero(bad_mask)[0])
            nonfinite_details.append(f"{col}[slot={first_idx}, count={int(np.sum(bad_mask))}]")
    all_series_finite_ok = len(nonfinite_details) == 0

    pv_dc = ts["PV_DC_Avail_MW"].to_numpy(dtype=float)
    x = ts["PV_to_Grid_AC_MW"].to_numpy(dtype=float)
    z = ts["PV_to_Inv_DC_MW"].to_numpy(dtype=float)
    y = ts["PV_to_BESS_MW"].to_numpy(dtype=float)
    c = ts["PV_Curtail_Bus_MW"].to_numpy(dtype=float)
    m = ts["Grid_to_BESS_AC_MW"].to_numpy(dtype=float)
    d = ts["BESS_Discharge_AC_MW"].to_numpy(dtype=float)
    s = ts["POI_Export_AC_MW"].to_numpy(dtype=float)
    cell_ch = ts["Cell_Charge_MW"].to_numpy(dtype=float)
    cell_dis = ts["Cell_Discharge_MW"].to_numpy(dtype=float)
    soc = ts["SOC_MWh"].to_numpy(dtype=float)

    def _safe_max(arr_list: List[np.ndarray]) -> float:
        vals = []
        for a in arr_list:
            if not np.all(np.isfinite(a)):
                return float("nan")
            vals.append(float(np.max(a)))
        return max(vals) if vals else 0.0

    # 1. Independent cell power reconstruction from external y, m, d & efficiency chain
    if topo_mode == "AC":
        cell_ch_indep = phys.eta_ch_ac * (y + m)
        cell_dis_indep = (1.0 / phys.eta_dis_ac) * d
    else:
        a_indep = y + phys.eta_rect * m
        cell_ch_indep = phys.eta_batt_ch * phys.eta_dcdc_ch * a_indep
        cell_dis_indep = (1.0 / phys.eta_out) * d

    max_cell_power_res = _safe_max([np.abs(cell_ch - cell_ch_indep), np.abs(cell_dis - cell_dis_indep)])

    # 2. SOC recursion residual (computed from independent cell power, NOT trusting output cell columns)
    e_prev = np.concatenate([[phys.soc_init_mwh], soc[:-1]])
    soc_expected = e_prev + (cell_ch_indep - cell_dis_indep) * dt if phys.active else e_prev
    max_soc_res = _safe_max([np.abs(soc - soc_expected)])

    # 3. SOC bounds check
    soc_tol = AUDIT_THRESHOLDS["max_soc_residual_mwh"]
    soc_bounds_viol = int(
        ((~np.isfinite(soc)) | (soc < phys.soc_min_mwh - soc_tol) | (soc > phys.soc_max_mwh + soc_tol)).sum()
    )

    # 4. Power balance residual (PV balance + POI export definition + cell power consistency)
    if topo_mode == "AC":
        p_pv_inv = float(topo["poi_gen_limit_mw"]) if topo.get("pv_inverter_ac_limit_mw") is None else float(topo["pv_inverter_ac_limit_mw"])
        a_t = np.minimum(float(topo.get("pv_inverter_eff", 0.985)) * pv_dc, p_pv_inv)
        pv_res = np.abs(x + y + c - a_t)
    else:
        pv_res = np.abs(z + y + c - pv_dc)
        x_res = np.abs(x - phys.eta_inv * z)
        pv_res = np.maximum(pv_res, x_res)
    poi_res = np.abs(s - (x + d))
    max_power_res = _safe_max([pv_res, poi_res, np.abs(cell_ch - cell_ch_indep), np.abs(cell_dis - cell_dis_indep)])

    # 5. Battery port rated limits & local daily cycle limits
    tol = AUDIT_THRESHOLDS["power_mutex_tol_mw"]
    if not phys.active:
        bess_port_viol = int(((y > tol) | (m > tol) | (d > tol)).sum())
    elif topo_mode == "AC":
        bess_port_viol = int(
            (((y + m) > phys.p_ch_limit_mw + tol) | (d > phys.p_dis_limit_mw + tol)).sum()
        )
    else:
        if phys.power_basis == "bus_dc":
            p_bus_ch_max = phys.p_ch_limit_mw
            p_dis_ac_max = phys.p_dis_limit_mw * phys.eta_inv
        elif phys.power_basis == "battery_dc":
            p_bus_ch_max = phys.p_ch_limit_mw / phys.eta_dcdc_ch
            p_dis_ac_max = phys.p_dis_limit_mw * phys.eta_dcdc_dis * phys.eta_inv
        else:  # pcs_ac
            p_bus_ch_max = phys.p_ch_limit_mw * phys.eta_rect
            p_dis_ac_max = phys.p_dis_limit_mw
        a_indep = y + phys.eta_rect * m
        bess_port_viol = int(((a_indep > p_bus_ch_max + tol) | (d > p_dis_ac_max + tol)).sum())

    daily_cycle_viol_days = 0
    max_daily_cycles = cfg["bess"].get("max_daily_cycles")
    if max_daily_cycles is not None and phys.active and phys.cycle_ref_mwh > 1e-9:
        daily_lim = float(max_daily_cycles) * phys.cycle_ref_mwh
        local_dates = dataset.ts_local.date
        thru = cell_dis_indep * dt if phys.cycle_side == "cell_dc" else d * dt
        for d_val in pd.unique(local_dates):
            day_sum = float(np.sum(thru[local_dates == d_val]))
            if (not np.isfinite(day_sum)) or (day_sum > daily_lim + soc_tol):
                daily_cycle_viol_days += 1

    # 6. Mutex & POI limit checks with unified tolerance
    mutex_enforced_ok = bool(cfg.get("solver", {}).get("enforce_mutex", True))
    simul_bess = int(((cell_ch_indep > tol) & (cell_dis_indep > tol)).sum())
    simul_poi = int(((s > tol) & (m > tol)).sum())
    poi_exp_viol = int((s > poi["g_bar"] + tol).sum())
    poi_imp_viol = int((m > poi["m_bar"] + tol).sum())
    poi_viol = poi_exp_viol + poi_imp_viol

    # 7. Closed-loop terminal SOC check
    soc_diff_abs = float(abs(soc[-1] - phys.soc_end_target_mwh)) if phys.active else 0.0
    if phys.active and phys.soc_end_mode == "equal":
        closed_loop_ok = bool(
            np.isfinite(soc_diff_abs) and (soc_diff_abs <= AUDIT_THRESHOLDS["max_closed_loop_soc_diff_mwh"])
        )
    elif phys.active and phys.soc_end_mode == "min":
        closed_loop_ok = bool(
            np.isfinite(soc[-1]) and (soc[-1] >= phys.soc_end_target_mwh - AUDIT_THRESHOLDS["max_closed_loop_soc_diff_mwh"])
        )
    else:
        closed_loop_ok = bool(np.isfinite(soc[-1])) if len(soc) > 0 else True

    # 8. Revenue finiteness, monthly-to-total consistency, and reconciliation diff
    revs_all_finite = all(np.isfinite(v) for v in revenue_totals.values())
    monthly_recon_ok = True
    if revs_all_finite:
        monthly_pairs = [
            ("R0_Post_Tax_EUR", "r0_post"),
            ("R1_Post_Tax_EUR", "r1_post"),
            ("R2_Post_Tax_EUR", "r2_post"),
            ("Delta_R_BESS_Post_Tax_EUR", "delta_bess_post"),
            ("Delta_R_Topo_Post_Tax_EUR", "delta_topo_post"),
            ("Delta_R_Total_Post_Tax_EUR", "delta_total_post"),
        ]
        for m_col, tot_key in monthly_pairs:
            m_sum = float(monthly_df[m_col].sum())
            if (not np.isfinite(m_sum)) or (abs(m_sum - revenue_totals[tot_key]) > AUDIT_THRESHOLDS["max_rev_recon_diff_eur"]):
                monthly_recon_ok = False
                break
    else:
        monthly_recon_ok = False

    rev_diff = float(abs(dispatch.recomputed_net_rev_eur - recomputed_report_rev_eur))
    rev_recon_ok = bool(
        revs_all_finite
        and monthly_recon_ok
        and np.isfinite(rev_diff)
        and (rev_diff <= AUDIT_THRESHOLDS["max_rev_recon_diff_eur"])
    )

    # 9. MIP gap & solver verification
    max_gap = dispatch.max_mip_gap
    mip_gap_ok = bool(
        dispatch.all_windows_verified_optimal
        and dispatch.slot_coverage_exact
        and (max_gap is not None)
        and np.isfinite(max_gap)
        and (max_gap <= AUDIT_THRESHOLDS["max_mip_gap"] + 1e-9)
    )

    checks = {
        "all_series_finite_ok": all_series_finite_ok,
        "revenues_finite_and_consistent_ok": bool(revs_all_finite and monthly_recon_ok),
        "solver_verified_and_mip_gap_ok": mip_gap_ok,
        "slot_coverage_exact_ok": dispatch.slot_coverage_exact,
        "mutex_enforced_ok": mutex_enforced_ok,
        "soc_recursion_ok": bool(np.isfinite(max_soc_res) and max_soc_res <= AUDIT_THRESHOLDS["max_soc_residual_mwh"]),
        "soc_bounds_ok": soc_bounds_viol == 0,
        "power_balance_ok": bool(np.isfinite(max_power_res) and max_power_res <= AUDIT_THRESHOLDS["max_power_balance_residual_mw"]),
        "bess_port_limits_ok": bess_port_viol == 0,
        "daily_cycle_limits_ok": daily_cycle_viol_days == 0,
        "bess_mutex_ok": simul_bess == 0,
        "poi_mutex_ok": simul_poi == 0,
        "poi_limits_ok": poi_viol == 0,
        "closed_loop_soc_ok": closed_loop_ok,
        "revenue_reconciliation_ok": rev_recon_ok,
    }

    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "nonfinite_details": nonfinite_details,
        "configured_mip_gap": dispatch.configured_mip_gap,
        "max_mip_gap": max_gap,
        "max_soc_residual_mwh": max_soc_res,
        "soc_bounds_violation_slots": soc_bounds_viol,
        "max_cell_power_residual_mw": max_cell_power_res,
        "max_power_balance_residual_mw": max_power_res,
        "bess_port_violation_slots": bess_port_viol,
        "daily_cycle_violation_days": daily_cycle_viol_days,
        "simul_bess_slots": simul_bess,
        "simul_poi_slots": simul_poi,
        "poi_violation_slots": poi_viol,
        "terminal_soc_diff_mwh": soc_diff_abs,
        "revenue_reconciliation_diff_eur": rev_diff,
    }


def compute_metrics(
    dataset: TimeSeriesDataset,
    cfg: Dict[str, Any],
    baselines: Dict[str, Any],
    dispatch: DispatchResult,
) -> Dict[str, Any]:
    """Compute R0/R1/R2 market revenue summary, 4-stage curtailment attribution, monthly table, and §8 audit."""
    dt = dataset.dt_hours
    ts = dispatch.timeseries
    r0_sum = baselines["r0"]["summary"]
    r0_ts = baselines["r0"]["timeseries"]
    r1_sum = baselines["r1"]["summary"]
    r1_ts = baselines["r1"]["timeseries"]

    phys = resolve_bess_physics(cfg)
    da = ts["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    pricing = compute_market_prices(da, dataset.ts_local, cfg["market"])

    x = ts["PV_to_Grid_AC_MW"].to_numpy(dtype=float)
    z = ts["PV_to_Inv_DC_MW"].to_numpy(dtype=float)
    y_phys = ts["PV_to_BESS_MW"].to_numpy(dtype=float)
    y_ac_eq = ts["PV_to_BESS_AC_Equiv_MW"].to_numpy(dtype=float)
    m = ts["Grid_to_BESS_AC_MW"].to_numpy(dtype=float)
    d = ts["BESS_Discharge_AC_MW"].to_numpy(dtype=float)
    s = ts["POI_Export_AC_MW"].to_numpy(dtype=float)
    cell_ch = ts["Cell_Charge_MW"].to_numpy(dtype=float)
    cell_dis = ts["Cell_Discharge_MW"].to_numpy(dtype=float)
    soc = ts["SOC_MWh"].to_numpy(dtype=float)
    c_deg = float(cfg["bess"].get("deg_cost_eur_mwh", 0.0))

    # --- 1. Energy volumes (MWh) ---
    pv_dc_avail_mwh = float(np.sum(ts["PV_DC_Avail_MW"].to_numpy(dtype=float)) * dt)
    pv_to_grid_ac_mwh = float(np.sum(x) * dt)
    pv_to_bess_phys_mwh = float(np.sum(y_phys) * dt)
    pv_to_bess_ac_equiv_mwh = float(np.sum(y_ac_eq) * dt)
    grid_to_bess_mwh = float(np.sum(m) * dt)
    bess_dis_ac_mwh = float(np.sum(d) * dt)
    cell_ch_mwh = float(np.sum(cell_ch) * dt)
    cell_dis_mwh = float(np.sum(cell_dis) * dt)
    poi_export_mwh = float(np.sum(s) * dt)

    # Physical losses (§6.2)
    bess_path_loss_mwh = float(np.sum((y_phys + m - cell_ch) + (cell_dis - d)) * dt)
    if phys.topology_mode == "DC":
        pv_direct_inv_loss_mwh = float(np.sum(z - x) * dt)
    else:
        eta_pv_inv = float(cfg["topology"].get("pv_inverter_eff", 0.985))
        pv_direct_inv_loss_mwh = float(np.sum(x * (1.0 / eta_pv_inv - 1.0)) * dt)

    # --- 2. Four-stage curtailment attribution relative to R1 (§6.2) ---
    v0 = r1_ts["V0_AC_Potential_MW"].to_numpy(dtype=float)
    s0 = r1_ts["Export_AC_MW"].to_numpy(dtype=float)
    k1 = r1_ts["K1_Inv_Clip_MW"].to_numpy(dtype=float)
    k2 = r1_ts["K2_POI_Limit_MW"].to_numpy(dtype=float)
    k3 = r1_ts["K3_Grid_Flag_MW"].to_numpy(dtype=float)
    k4 = r1_ts["K4_Econ_Curt_MW"].to_numpy(dtype=float)

    k1_reach = np.zeros_like(k1) if phys.topology_mode == "AC" else k1
    u1 = np.minimum(k1_reach, y_ac_eq)
    rem = np.maximum(0.0, y_ac_eq - u1)
    u2 = np.minimum(k2, rem)
    rem = np.maximum(0.0, rem - u2)
    u3 = np.minimum(k3, rem)
    rem = np.maximum(0.0, rem - u3)
    u4 = np.minimum(k4, rem)
    y_shift = np.maximum(0.0, y_ac_eq - (u1 + u2 + u3 + u4))

    net_curt_reduction_mw = (x + y_ac_eq) - s0
    newly_induced_curt_mw = np.maximum(0.0, s0 - (x + y_ac_eq))

    delta_export_mwh = float(np.sum(s - s0) * dt)
    delta_net_injection_mwh = delta_export_mwh - grid_to_bess_mwh

    # --- 3. Revenues & costs (EUR, pre-tax and post-tax) ---
    pv_direct_gross = float(np.sum(x * da) * dt)
    bess_dis_gross = float(np.sum(d * da) * dt)
    total_export_gross = pv_direct_gross + bess_dis_gross

    sell_fee_eur = float(np.sum(s * pricing["sell_fee"]) * dt)
    gen_toll_eur = float(np.sum(s * pricing["gen_toll"]) * dt)
    ivpee_tax_eur = float(np.sum(s * pricing["tax_per_mwh"]) * dt)

    grid_chg_energy_eur = float(np.sum(m * da) * dt)
    grid_chg_fee_eur = float(np.sum(m * (pricing["buy_fee"] + pricing["grid_chg_tariff"])) * dt)
    total_grid_chg_cost_eur = grid_chg_energy_eur + grid_chg_fee_eur
    deg_cost_eur = float(np.sum(d * c_deg) * dt)

    r2_pre_tax = total_export_gross - sell_fee_eur - gen_toll_eur - total_grid_chg_cost_eur - deg_cost_eur
    r2_post_tax = r2_pre_tax - ivpee_tax_eur

    # Three-way incremental decomposition (§6.1)
    delta_r_bess_post = r2_post_tax - r1_sum["post_tax_net_rev_eur"]
    delta_r_topo_post = r1_sum["post_tax_net_rev_eur"] - r0_sum["post_tax_net_rev_eur"]
    delta_r_total_post = r2_post_tax - r0_sum["post_tax_net_rev_eur"]

    delta_r_bess_pre = r2_pre_tax - r1_sum["pre_tax_net_rev_eur"]
    delta_r_topo_pre = r1_sum["pre_tax_net_rev_eur"] - r0_sum["pre_tax_net_rev_eur"]
    delta_r_total_pre = r2_pre_tax - r0_sum["pre_tax_net_rev_eur"]

    # --- 4. Cycling & inventory ---
    if phys.active and phys.cycle_ref_mwh > 1e-9:
        cyc_num = cell_dis_mwh if phys.cycle_side == "cell_dc" else bess_dis_ac_mwh
        equiv_cycles = cyc_num / phys.cycle_ref_mwh
        avg_daily_cycles = equiv_cycles / dataset.n_days if dataset.n_days > 0 else 0.0
    else:
        equiv_cycles = 0.0
        avg_daily_cycles = 0.0

    soc_start_mwh = phys.soc_init_mwh
    soc_end_mwh = float(soc[-1]) if len(soc) > 0 else soc_start_mwh
    delta_soc_mwh = soc_end_mwh - soc_start_mwh

    # --- 5. Monthly summary by Europe/Madrid local month ---
    local_months = dataset.ts_local.strftime("%Y-%m")
    m_df = pd.DataFrame(
        {
            "Month": local_months,
            "PV_DC_Avail_MWh": ts["PV_DC_Avail_MW"].to_numpy(dtype=float) * dt,
            "R0_Export_MWh": r0_ts["Export_AC_MW"].to_numpy(dtype=float) * dt,
            "R1_Export_MWh": s0 * dt,
            "R2_Export_MWh": s * dt,
            "PV_to_BESS_AC_Equiv_MWh": y_ac_eq * dt,
            "Grid_to_BESS_MWh": m * dt,
            "BESS_Discharge_AC_MWh": d * dt,
            "U1_Inv_Clip_Rec_MWh": u1 * dt,
            "U2_POI_Lim_Rec_MWh": u2 * dt,
            "U3_Grid_Flag_Rec_MWh": u3 * dt,
            "U4_Econ_Curt_Rec_MWh": u4 * dt,
            "PV_Normal_Shift_MWh": y_shift * dt,
            "R0_Pre_Tax_EUR": r0_ts["Pre_Tax_Rev_EUR"].to_numpy(dtype=float),
            "R1_Pre_Tax_EUR": r1_ts["Pre_Tax_Rev_EUR"].to_numpy(dtype=float),
            "R2_Pre_Tax_EUR": ts["Slot_Pre_Tax_Rev_EUR"].to_numpy(dtype=float),
            "R0_Post_Tax_EUR": r0_ts["Post_Tax_Rev_EUR"].to_numpy(dtype=float),
            "R1_Post_Tax_EUR": r1_ts["Post_Tax_Rev_EUR"].to_numpy(dtype=float),
            "R2_Post_Tax_EUR": ts["Slot_Post_Tax_Rev_EUR"].to_numpy(dtype=float),
        }
    )
    monthly = m_df.groupby("Month", as_index=False, sort=True).sum(numeric_only=True)
    monthly["Delta_R_BESS_Pre_Tax_EUR"] = monthly["R2_Pre_Tax_EUR"] - monthly["R1_Pre_Tax_EUR"]
    monthly["Delta_R_Topo_Pre_Tax_EUR"] = monthly["R1_Pre_Tax_EUR"] - monthly["R0_Pre_Tax_EUR"]
    monthly["Delta_R_Total_Pre_Tax_EUR"] = monthly["R2_Pre_Tax_EUR"] - monthly["R0_Pre_Tax_EUR"]
    monthly["Delta_R_BESS_Post_Tax_EUR"] = monthly["R2_Post_Tax_EUR"] - monthly["R1_Post_Tax_EUR"]
    monthly["Delta_R_Topo_Post_Tax_EUR"] = monthly["R1_Post_Tax_EUR"] - monthly["R0_Post_Tax_EUR"]
    monthly["Delta_R_Total_Post_Tax_EUR"] = monthly["R2_Post_Tax_EUR"] - monthly["R0_Post_Tax_EUR"]

    # --- 6. §8 Independent acceptance audit ---
    revenue_totals = {
        "r0_pre": r0_sum["pre_tax_net_rev_eur"],
        "r1_pre": r1_sum["pre_tax_net_rev_eur"],
        "r2_pre": r2_pre_tax,
        "delta_bess_pre": delta_r_bess_pre,
        "delta_topo_pre": delta_r_topo_pre,
        "delta_total_pre": delta_r_total_pre,
        "r0_post": r0_sum["post_tax_net_rev_eur"],
        "r1_post": r1_sum["post_tax_net_rev_eur"],
        "r2_post": r2_post_tax,
        "delta_bess_post": delta_r_bess_post,
        "delta_topo_post": delta_r_topo_post,
        "delta_total_post": delta_r_total_post,
    }
    audit = _run_acceptance_audit(dataset, cfg, dispatch, r2_post_tax, revenue_totals, monthly)

    # Tax metadata
    mkt = cfg["market"]
    ivpee_arr = pricing["ivpee_rate"]
    unique_rates = sorted({round(float(r), 6) for r in ivpee_arr})

    summary = {
        "project_name": cfg.get("project", {}).get("name", ""),
        "topology_mode": phys.topology_mode,
        "charge_mode": str(cfg["charge_mode"]["mode"]).lower(),
        "timezone": dataset.timezone,
        "input_start_local": str(dataset.ts_local[0]),
        "input_end_local": str(dataset.ts_local[-1]),
        "dt_hours": dt,
        "n_slots": dataset.n_slots,
        "n_days": round(dataset.n_days, 4),
        # Equipment & basis
        "energy_input_mwh": phys.energy_input_mwh,
        "energy_basis": phys.energy_basis,
        "e_rated_mwh": phys.e_rated_mwh,
        "e_usable_mwh": phys.e_usable_mwh,
        "power_basis": phys.power_basis,
        "eta_out": phys.eta_out,
        "delta_fcr": phys.delta_fcr,
        "cycle_side": phys.cycle_side,
        "cycle_basis": phys.cycle_basis,
        # Tax metadata
        "ivpee_mode": str(mkt.get("ivpee_mode", "reference_year")).lower(),
        "ivpee_reference_year": mkt.get("reference_year"),
        "ivpee_fixed_rate": mkt.get("fixed_ivpee_rate"),
        "ivpee_rates_applied": ", ".join(f"{r*100:.2f}%" for r in unique_rates),
        # Solver metadata
        "solver_requested": dispatch.requested_solver,
        "solver_backend": dispatch.solver_name,
        "solver_fallback_reason": dispatch.solver_fallback_reason,
        "solve_mode_requested": dispatch.solve_mode,
        "solve_mode_actual": dispatch.actual_solve_mode,
        "solver_status": dispatch.status,
        "blocks_solved": dispatch.blocks_solved,
        "lookback_events": dispatch.lookback_events,
        "used_full_fallback": dispatch.used_full_fallback,
        "configured_mip_gap": dispatch.configured_mip_gap,
        "max_mip_gap": dispatch.max_mip_gap,
        "solve_time_sec": round(dispatch.solve_time_sec, 3),
        "acceptance_audit_passed": audit["all_passed"],
        # Energy & losses
        "pv_dc_avail_mwh": pv_dc_avail_mwh,
        "r0_export_mwh": r0_sum["pv_export_mwh"],
        "r1_export_mwh": r1_sum["pv_export_mwh"],
        "r2_poi_export_mwh": poi_export_mwh,
        "pv_to_grid_ac_mwh": pv_to_grid_ac_mwh,
        "pv_to_bess_phys_mwh": pv_to_bess_phys_mwh,
        "pv_to_bess_ac_equiv_mwh": pv_to_bess_ac_equiv_mwh,
        "grid_to_bess_mwh": grid_to_bess_mwh,
        "bess_discharge_ac_mwh": bess_dis_ac_mwh,
        "cell_charge_mwh": cell_ch_mwh,
        "cell_discharge_mwh": cell_dis_mwh,
        "bess_path_loss_mwh": bess_path_loss_mwh,
        "pv_direct_inv_loss_mwh": pv_direct_inv_loss_mwh,
        "delta_export_vs_r1_mwh": delta_export_mwh,
        "delta_net_injection_vs_r1_mwh": delta_net_injection_mwh,
        # 4-stage curtailment attribution (AC-equiv MWh vs R1)
        "u1_inv_clip_recovery_mwh": float(np.sum(u1) * dt),
        "u2_poi_limit_recovery_mwh": float(np.sum(u2) * dt),
        "u3_grid_flag_recovery_mwh": float(np.sum(u3) * dt),
        "u4_econ_curt_recovery_mwh": float(np.sum(u4) * dt),
        "pv_normal_shift_mwh": float(np.sum(y_shift) * dt),
        "net_curtailment_reduction_mwh": float(np.sum(net_curt_reduction_mw) * dt),
        "newly_induced_curtailment_mwh": float(np.sum(newly_induced_curt_mw) * dt),
        # Inventory & cycles
        "soc_end_mode": phys.soc_end_mode,
        "soc_start_mwh": soc_start_mwh,
        "soc_end_mwh": soc_end_mwh,
        "delta_soc_mwh": delta_soc_mwh,
        "equiv_cycles": equiv_cycles,
        "avg_daily_cycles": avg_daily_cycles,
        # Revenue & cost breakdown (EUR)
        "pv_direct_gross_rev_eur": pv_direct_gross,
        "bess_discharge_gross_rev_eur": bess_dis_gross,
        "total_export_gross_rev_eur": total_export_gross,
        "sell_market_fee_eur": sell_fee_eur,
        "gen_access_toll_eur": gen_toll_eur,
        "ivpee_tax_eur": ivpee_tax_eur,
        "grid_charge_energy_cost_eur": grid_chg_energy_eur,
        "grid_charge_fee_eur": grid_chg_fee_eur,
        "total_grid_charge_cost_eur": total_grid_chg_cost_eur,
        "deg_cost_eur": deg_cost_eur,
        # Three-way increments (Pre-tax & Post-tax)
        "r0_original_pre_tax_eur": r0_sum["pre_tax_net_rev_eur"],
        "r1_no_bess_pre_tax_eur": r1_sum["pre_tax_net_rev_eur"],
        "r2_hybrid_pre_tax_eur": r2_pre_tax,
        "delta_r_bess_pre_tax_eur": delta_r_bess_pre,
        "delta_r_topology_pre_tax_eur": delta_r_topo_pre,
        "delta_r_total_pre_tax_eur": delta_r_total_pre,
        "r0_original_post_tax_eur": r0_sum["post_tax_net_rev_eur"],
        "r1_no_bess_post_tax_eur": r1_sum["post_tax_net_rev_eur"],
        "r2_hybrid_post_tax_eur": r2_post_tax,
        "delta_r_bess_post_tax_eur": delta_r_bess_post,
        "delta_r_topology_post_tax_eur": delta_r_topo_post,
        "delta_r_total_post_tax_eur": delta_r_total_post,
        # Audit highlights
        "max_soc_residual_mwh": audit["max_soc_residual_mwh"],
        "max_power_balance_residual_mw": audit["max_power_balance_residual_mw"],
        "simul_bess_slots": audit["simul_bess_slots"],
        "simul_poi_slots": audit["simul_poi_slots"],
        "poi_violation_slots": audit["poi_violation_slots"],
        "revenue_reconciliation_diff_eur": audit["revenue_reconciliation_diff_eur"],
    }

    attribution_ts = pd.DataFrame(
        {
            "U1_Inv_Clip_Rec_MW": u1,
            "U2_POI_Lim_Rec_MW": u2,
            "U3_Grid_Flag_Rec_MW": u3,
            "U4_Econ_Curt_Rec_MW": u4,
            "PV_Normal_Shift_MW": y_shift,
            "Net_Curt_Reduction_MW": net_curt_reduction_mw,
            "Newly_Induced_Curt_MW": newly_induced_curt_mw,
        }
    )

    return {
        "summary": summary,
        "monthly": monthly,
        "audit": audit,
        "attribution_ts": attribution_ts,
        "r0_summary": r0_sum,
        "r1_summary": r1_sum,
    }
