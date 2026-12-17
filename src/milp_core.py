"""Core MILP optimization engine for Spain Utility-Scale PV + BESS (v1.0: OMIE Spot + Curtailment/Clipping Recovery).

Supports:
- AC-coupled and DC-coupled topologies
- PV-only charging and Grid-allowed (flexible access) charging
- 15-minute and hourly timesteps, real negative OMIE prices, 7% IVPEE, market fees, gen toll
- Mandatory FCR power reserve (delta_FCR), daily cycle limits, SOC closure
- Monthly rolling horizon with 24h lookahead overlap (fast for 35,040-slot 15min runs) or full-horizon solve
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pulp

from src.baseline import compute_effective_export_price
from src.data_loader import TimeSeriesDataset


class SolverError(RuntimeError):
    """Raised when the MILP solver fails to reach an optimal or feasible solution."""


@dataclass
class DispatchResult:
    """Solved dispatch time-series and solver metadata."""

    timeseries: pd.DataFrame
    solver_name: str
    solve_mode: str
    status: str
    solve_time_sec: float
    objective_eur: float
    blocks_solved: int


def _build_solver(solver_cfg: Dict[str, Any]) -> tuple[pulp.LpSolver, str]:
    name = str(solver_cfg.get("name", "highs")).lower()
    time_limit = int(solver_cfg.get("time_limit_sec", 180))
    mip_gap = float(solver_cfg.get("mip_gap", 0.001))
    verbose = bool(solver_cfg.get("verbose", False))

    if name == "highs":
        try:
            kwargs: Dict[str, Any] = {"msg": verbose, "timeLimit": time_limit}
            if mip_gap > 0:
                kwargs["gapRel"] = mip_gap
            solver = pulp.HiGHS(**kwargs)
            if solver.available():
                return solver, "highs"
        except Exception:
            pass

    kwargs = {"msg": verbose, "timeLimit": time_limit}
    if mip_gap > 0:
        kwargs["gapRel"] = mip_gap
    return pulp.PULP_CBC_CMD(**kwargs), "cbc"


def _solve_block(
    timestamps: pd.Series,
    pv_avail: np.ndarray,
    da_price: np.ndarray,
    poi_dem: np.ndarray,
    curt_flag: np.ndarray,
    dt: float,
    cfg: Dict[str, Any],
    soc_init_mwh: float,
    soc_end_min_mwh: Optional[float],
    solver: pulp.LpSolver,
) -> Dict[str, Any]:
    """Build and solve one contiguous horizon block of the PV+BESS MILP."""
    T = len(pv_avail)

    topo = cfg["topology"]
    topo_mode = str(topo["mode"]).upper()
    poi_gen = float(topo["poi_gen_limit_mw"])
    inv_ac = poi_gen if topo.get("inverter_ac_limit_mw") is None else float(topo["inverter_ac_limit_mw"])
    eta_inv = float(topo.get("inverter_eff", 0.985))
    eta_inv_rect = float(topo.get("inverter_rect_eff", 0.985))
    eta_pv_dcdc = float(topo.get("pv_dcdc_eff", 0.99))

    bess = cfg["bess"]
    p_bess = float(bess["power_mw"])
    e_max = float(bess["energy_mwh"])
    soc_min_mwh = float(bess["soc_min"]) * e_max
    soc_max_mwh = float(bess["soc_max"]) * e_max
    eta_ch = float(bess["eta_ch"])
    eta_dis = float(bess["eta_dis"])
    delta_fcr = float(bess.get("delta_fcr", 0.015))
    c_deg = float(bess.get("deg_cost_eur_mwh", 0.0))
    max_daily_cycles = bess.get("max_daily_cycles")
    cycle_basis = str(bess.get("cycle_basis", "rated")).lower()

    market = cfg["market"]
    ivpee = float(market.get("ivpee_rate", 0.07))
    c_fee = float(market.get("market_fee_eur_mwh", 0.03))
    c_toll = float(market.get("gen_access_toll_eur_mwh", 0.50))
    c_grid_chg = float(market.get("grid_charge_tariff_eur_mwh", 0.0))
    allow_econ_curt = bool(market.get("allow_economic_curtailment", True))

    enforce_mutex = bool(cfg.get("solver", {}).get("enforce_mutex", True))

    _, p_exp_net = compute_effective_export_price(da_price, ivpee, c_fee, c_toll)
    p_imp_net = da_price + c_fee + c_grid_chg

    bess_active = (p_bess > 1e-9) and (e_max > 1e-9)
    p_bess_eff = (1.0 - delta_fcr) * p_bess if bess_active else 0.0

    prob = pulp.LpProblem("Spain_Utility_PV_BESS", pulp.LpMaximize)

    # Pre-create arrays of variables
    e_var = [
        pulp.LpVariable(f"e_{t}", lowBound=soc_min_mwh, upBound=soc_max_mwh)
        for t in range(T)
    ]

    if topo_mode == "AC":
        pv_grid = [pulp.LpVariable(f"pvg_{t}", lowBound=0.0, upBound=float(pv_avail[t])) for t in range(T)]
        pv_ch = [
            pulp.LpVariable(f"pvc_{t}", lowBound=0.0, upBound=float(min(pv_avail[t], p_bess_eff)))
            for t in range(T)
        ]
        curt = [pulp.LpVariable(f"curt_{t}", lowBound=0.0, upBound=float(pv_avail[t])) for t in range(T)]
        grid_ch = [
            pulp.LpVariable(f"gch_{t}", lowBound=0.0, upBound=float(min(poi_dem[t], p_bess_eff)))
            for t in range(T)
        ]
        dis_ac = [
            pulp.LpVariable(
                f"dis_{t}",
                lowBound=0.0,
                upBound=0.0 if curt_flag[t] > 0 else float(min(p_bess_eff, poi_gen)),
            )
            for t in range(T)
        ]

        u_ch = (
            [pulp.LpVariable(f"uch_{t}", cat="Binary") for t in range(T)]
            if (enforce_mutex and bess_active)
            else None
        )
        u_exp = [
            pulp.LpVariable(f"uexp_{t}", cat="Binary")
            if (enforce_mutex and bess_active and poi_dem[t] > 1e-9 and curt_flag[t] == 0)
            else None
            for t in range(T)
        ]

        obj_terms = []
        for t in range(T):
            p_exp_t = pv_grid[t] + dis_ac[t]
            p_ch_t = pv_ch[t] + grid_ch[t]
            exp_cap_t = 0.0 if curt_flag[t] > 0 else poi_gen

            # 1. PV balance
            prob += pv_grid[t] + pv_ch[t] + curt[t] == float(pv_avail[t]), f"pv_bal_{t}"
            if not allow_econ_curt and curt_flag[t] == 0:
                max_usable = min(float(pv_avail[t]), poi_gen + p_bess_eff)
                prob += pv_grid[t] + pv_ch[t] >= min(float(pv_avail[t]), poi_gen), f"no_econ_curt_{t}"

            # 2. BESS charge/discharge power & mutex
            if bess_active:
                if u_ch is not None:
                    prob += p_ch_t <= p_bess_eff * u_ch[t], f"ch_cap_{t}"
                    prob += dis_ac[t] <= p_bess_eff * (1 - u_ch[t]), f"dis_cap_{t}"
                else:
                    prob += p_ch_t <= p_bess_eff, f"ch_cap_{t}"
                    prob += dis_ac[t] <= p_bess_eff, f"dis_cap_{t}"

            # 3. POI export/import & mutex
            if u_exp[t] is not None:
                prob += p_exp_t <= exp_cap_t * u_exp[t], f"poi_exp_{t}"
                prob += grid_ch[t] <= float(poi_dem[t]) * (1 - u_exp[t]), f"poi_imp_{t}"
            else:
                prob += p_exp_t <= exp_cap_t, f"poi_exp_{t}"
                if poi_dem[t] <= 1e-9:
                    prob += grid_ch[t] == 0.0, f"poi_imp_zero_{t}"

            # 4. SOC dynamics
            e_prev = soc_init_mwh if t == 0 else e_var[t - 1]
            if bess_active:
                prob += (
                    e_var[t] == e_prev + (eta_ch * p_ch_t - (1.0 / eta_dis) * dis_ac[t]) * dt,
                    f"soc_{t}",
                )
            else:
                prob += e_var[t] == e_prev, f"soc_{t}"

            # Objective term
            obj_terms.append(
                float(p_exp_net[t]) * dt * p_exp_t
                - float(p_imp_net[t]) * dt * grid_ch[t]
                - c_deg * dt * dis_ac[t]
            )

    elif topo_mode == "DC":
        # DC-coupled: PV_Avail_MW is DC power before shared inverter
        p_dis_ac_max = min(p_bess_eff * eta_inv, inv_ac, poi_gen) if bess_active else 0.0
        pv_inv = [
            pulp.LpVariable(
                f"pvi_{t}",
                lowBound=0.0,
                upBound=0.0 if curt_flag[t] > 0 else float(min(pv_avail[t], min(inv_ac, poi_gen) / eta_inv)),
            )
            for t in range(T)
        ]
        pv_ch_dc = [
            pulp.LpVariable(
                f"pvc_{t}",
                lowBound=0.0,
                upBound=float(min(pv_avail[t], p_bess_eff / eta_pv_dcdc)) if bess_active else 0.0,
            )
            for t in range(T)
        ]
        curt = [pulp.LpVariable(f"curt_{t}", lowBound=0.0, upBound=float(pv_avail[t])) for t in range(T)]
        imp_cap = np.minimum(poi_dem, inv_ac)
        grid_ch = [
            pulp.LpVariable(
                f"gch_{t}",
                lowBound=0.0,
                upBound=float(min(imp_cap[t], p_bess_eff / eta_inv_rect)) if bess_active else 0.0,
            )
            for t in range(T)
        ]
        dis_ac = [
            pulp.LpVariable(
                f"dis_{t}",
                lowBound=0.0,
                upBound=0.0 if curt_flag[t] > 0 else float(p_dis_ac_max),
            )
            for t in range(T)
        ]

        u_ch = (
            [pulp.LpVariable(f"uch_{t}", cat="Binary") for t in range(T)]
            if (enforce_mutex and bess_active)
            else None
        )
        u_exp = [
            pulp.LpVariable(f"uexp_{t}", cat="Binary")
            if (enforce_mutex and bess_active and imp_cap[t] > 1e-9 and curt_flag[t] == 0)
            else None
            for t in range(T)
        ]

        obj_terms = []
        for t in range(T):
            p_exp_t = eta_inv * pv_inv[t] + dis_ac[t]
            p_ch_dc_t = eta_pv_dcdc * pv_ch_dc[t] + eta_inv_rect * grid_ch[t]
            exp_cap_t = 0.0 if curt_flag[t] > 0 else min(inv_ac, poi_gen)

            # 1. PV DC balance
            prob += pv_inv[t] + pv_ch_dc[t] + curt[t] == float(pv_avail[t]), f"pv_bal_{t}"
            if not allow_econ_curt and curt_flag[t] == 0:
                min_dc_used = min(float(pv_avail[t]), exp_cap_t / eta_inv)
                prob += pv_inv[t] + pv_ch_dc[t] >= min_dc_used, f"no_econ_curt_{t}"

            # 2. BESS DC charge / AC discharge power & mutex
            if bess_active:
                if u_ch is not None:
                    prob += p_ch_dc_t <= p_bess_eff * u_ch[t], f"ch_cap_{t}"
                    prob += dis_ac[t] <= p_dis_ac_max * (1 - u_ch[t]), f"dis_cap_{t}"
                else:
                    prob += p_ch_dc_t <= p_bess_eff, f"ch_cap_{t}"
                    prob += dis_ac[t] <= p_dis_ac_max, f"dis_cap_{t}"

            # 3. Shared inverter & POI export/import mutex
            if u_exp[t] is not None:
                prob += p_exp_t <= exp_cap_t * u_exp[t], f"poi_exp_{t}"
                prob += grid_ch[t] <= float(imp_cap[t]) * (1 - u_exp[t]), f"poi_imp_{t}"
            else:
                prob += p_exp_t <= exp_cap_t, f"poi_exp_{t}"
                if imp_cap[t] <= 1e-9:
                    prob += grid_ch[t] == 0.0, f"poi_imp_zero_{t}"

            # 4. SOC dynamics
            e_prev = soc_init_mwh if t == 0 else e_var[t - 1]
            if bess_active:
                prob += (
                    e_var[t]
                    == e_prev + (eta_ch * p_ch_dc_t - (1.0 / (eta_inv * eta_dis)) * dis_ac[t]) * dt,
                    f"soc_{t}",
                )
            else:
                prob += e_var[t] == e_prev, f"soc_{t}"

            obj_terms.append(
                float(p_exp_net[t]) * dt * p_exp_t
                - float(p_imp_net[t]) * dt * grid_ch[t]
                - c_deg * dt * dis_ac[t]
            )
    else:
        raise ValueError(f"Unsupported topology mode: {topo_mode}")

    # Terminal SOC constraint (if requested for this block)
    if soc_end_min_mwh is not None and bess_active:
        prob += e_var[T - 1] >= float(soc_end_min_mwh), "soc_terminal"

    # Optional daily equivalent cycle limit (grouped by calendar date)
    if max_daily_cycles is not None and bess_active:
        n_cyc = float(max_daily_cycles)
        if cycle_basis == "usable":
            base_mwh = (float(bess["soc_max"]) - float(bess["soc_min"])) * e_max
        else:
            base_mwh = e_max
        daily_dis_limit_mwh = n_cyc * base_mwh
        dates = timestamps.dt.date.to_numpy()
        unique_dates = pd.unique(dates)
        for d_idx, d_val in enumerate(unique_dates):
            idxs = np.flatnonzero(dates == d_val)
            prob += (
                pulp.lpSum(dis_ac[int(i)] * dt for i in idxs) <= daily_dis_limit_mwh,
                f"daily_cyc_{d_idx}",
            )

    prob += pulp.lpSum(obj_terms), "Total_Net_Market_Revenue"

    # Solve and strictly check status
    prob.solve(solver)
    status_str = pulp.LpStatus.get(prob.status, str(prob.status))
    if status_str not in {"Optimal"}:
        raise SolverError(
            f"MILP block failed to reach Optimal status (status='{status_str}', T={T}, topo={topo_mode})."
        )

    # Extract solution arrays safely
    def _vals(vars_list: List[pulp.LpVariable]) -> np.ndarray:
        return np.array([float(pulp.value(v) or 0.0) for v in vars_list], dtype=float)

    dis_val = _vals(dis_ac)
    grid_ch_val = _vals(grid_ch)
    curt_val = _vals(curt)
    e_val = _vals(e_var)

    if topo_mode == "AC":
        pv_grid_ac = _vals(pv_grid)
        pv_ch_val = _vals(pv_ch)
        bess_ch_total = pv_ch_val + grid_ch_val
    else:
        pv_inv_dc = _vals(pv_inv)
        pv_grid_ac = pv_inv_dc * eta_inv
        pv_ch_val = _vals(pv_ch_dc)  # DC side PV power sent to battery DC/DC
        bess_ch_total = pv_ch_val * eta_pv_dcdc + grid_ch_val * eta_inv_rect

    poi_exp_val = pv_grid_ac + dis_val

    return {
        "status": status_str,
        "objective_eur": float(pulp.value(prob.objective) or 0.0),
        "pv_to_grid_ac_mw": pv_grid_ac,
        "pv_to_bess_mw": pv_ch_val,
        "pv_curt_mw": curt_val,
        "grid_to_bess_ac_mw": grid_ch_val,
        "bess_charge_mw": bess_ch_total,
        "bess_discharge_ac_mw": dis_val,
        "poi_export_ac_mw": poi_exp_val,
        "soc_mwh": e_val,
    }


def solve_dispatch(dataset: TimeSeriesDataset, cfg: Dict[str, Any]) -> DispatchResult:
    """Solve full PV+BESS market dispatch using either monthly rolling or full-horizon MILP."""
    t0 = time.perf_counter()
    df = dataset.df
    dt = dataset.dt_hours
    T = dataset.n_slots

    pv_avail = np.clip(df["PV_Avail_MW"].to_numpy(dtype=float), 0.0, None)
    da_price = df["DA_Price_EUR_MWh"].to_numpy(dtype=float)

    chg_cfg = cfg["charge_mode"]
    chg_mode = str(chg_cfg["mode"]).lower()
    if chg_mode == "pv_only":
        poi_dem = np.zeros(T, dtype=float)
    elif chg_mode == "grid_allowed":
        if dataset.has_poi_dem_col:
            poi_dem = np.clip(df["POI_Dem_Limit_MW"].to_numpy(dtype=float), 0.0, None)
        else:
            poi_dem = np.full(T, float(chg_cfg.get("poi_dem_limit_mw", 0.0)), dtype=float)
    else:
        raise ValueError(f"Unsupported charge_mode: {chg_mode}")

    curt_flag = (
        df["Curtail_Grid_Flag"].to_numpy(dtype=int)
        if dataset.has_curtail_flag_col
        else np.zeros(T, dtype=int)
    )

    bess = cfg["bess"]
    e_max = float(bess["energy_mwh"])
    soc_init_mwh = float(bess["soc_init"]) * e_max
    soc_end_cfg = bess.get("soc_end_min")
    soc_end_min_mwh = soc_init_mwh if soc_end_cfg is None else float(soc_end_cfg) * e_max

    solver_cfg = cfg.get("solver", {})
    solve_mode = str(solver_cfg.get("solve_mode", "monthly")).lower()
    solver, solver_name = _build_solver(solver_cfg)

    # Identify month blocks
    ym_series = df["Timestamp"].dt.to_period("M")
    unique_months = list(pd.unique(ym_series))

    if solve_mode == "full" or len(unique_months) <= 1:
        res = _solve_block(
            timestamps=df["Timestamp"],
            pv_avail=pv_avail,
            da_price=da_price,
            poi_dem=poi_dem,
            curt_flag=curt_flag,
            dt=dt,
            cfg=cfg,
            soc_init_mwh=soc_init_mwh,
            soc_end_min_mwh=soc_end_min_mwh,
            solver=solver,
        )
        blocks_solved = 1
        actual_mode = "full" if solve_mode == "full" else "monthly(1-block)"
        out_arrays = res
        total_obj = res["objective_eur"]
    elif solve_mode == "monthly":
        # Monthly rolling with 24h lookahead overlap to prevent month-end myopic SOC draining
        lookahead_slots = dataset.slots_per_day
        keys = [
            "pv_to_grid_ac_mw",
            "pv_to_bess_mw",
            "pv_curt_mw",
            "grid_to_bess_ac_mw",
            "bess_charge_mw",
            "bess_discharge_ac_mw",
            "poi_export_ac_mw",
            "soc_mwh",
        ]
        out_arrays = {k: np.zeros(T, dtype=float) for k in keys}
        cur_soc_mwh = soc_init_mwh
        blocks_solved = 0

        ym_vals = ym_series.to_numpy()
        for m_idx, ym in enumerate(unique_months):
            m_indices = np.flatnonzero(ym_vals == ym)
            start_i = int(m_indices[0])
            end_i = int(m_indices[-1]) + 1  # exclusive
            is_last = m_idx == len(unique_months) - 1
            win_end = end_i if is_last else min(T, end_i + lookahead_slots)

            res = _solve_block(
                timestamps=df["Timestamp"].iloc[start_i:win_end].reset_index(drop=True),
                pv_avail=pv_avail[start_i:win_end],
                da_price=da_price[start_i:win_end],
                poi_dem=poi_dem[start_i:win_end],
                curt_flag=curt_flag[start_i:win_end],
                dt=dt,
                cfg=cfg,
                soc_init_mwh=cur_soc_mwh,
                soc_end_min_mwh=soc_end_min_mwh if is_last else None,
                solver=solver,
            )
            keep_n = end_i - start_i
            for k in keys:
                out_arrays[k][start_i:end_i] = res[k][:keep_n]
            cur_soc_mwh = float(out_arrays["soc_mwh"][end_i - 1])
            blocks_solved += 1

        actual_mode = "monthly"
        # Recompute exact objective over kept horizon
        market = cfg["market"]
        _, p_exp_net = compute_effective_export_price(
            da_price,
            float(market.get("ivpee_rate", 0.07)),
            float(market.get("market_fee_eur_mwh", 0.03)),
            float(market.get("gen_access_toll_eur_mwh", 0.50)),
        )
        p_imp_net = da_price + float(market.get("market_fee_eur_mwh", 0.03)) + float(
            market.get("grid_charge_tariff_eur_mwh", 0.0)
        )
        c_deg = float(bess.get("deg_cost_eur_mwh", 0.0))
        total_obj = float(
            np.sum(
                p_exp_net * out_arrays["poi_export_ac_mw"] * dt
                - p_imp_net * out_arrays["grid_to_bess_ac_mw"] * dt
                - c_deg * out_arrays["bess_discharge_ac_mw"] * dt
            )
        )
    else:
        raise ValueError(f"Unsupported solve_mode: {solve_mode}. Use 'monthly' or 'full'.")

    # Build rich dispatch DataFrame
    market = cfg["market"]
    ivpee = float(market.get("ivpee_rate", 0.07))
    c_fee = float(market.get("market_fee_eur_mwh", 0.03))
    c_toll = float(market.get("gen_access_toll_eur_mwh", 0.50))
    c_grid_chg = float(market.get("grid_charge_tariff_eur_mwh", 0.0))
    c_deg = float(bess.get("deg_cost_eur_mwh", 0.0))

    _, p_exp_net = compute_effective_export_price(da_price, ivpee, c_fee, c_toll)
    p_imp_net = da_price + c_fee + c_grid_chg

    slot_exp_rev_net = p_exp_net * out_arrays["poi_export_ac_mw"] * dt
    slot_imp_cost = p_imp_net * out_arrays["grid_to_bess_ac_mw"] * dt
    slot_deg_cost = c_deg * out_arrays["bess_discharge_ac_mw"] * dt
    slot_net_rev = slot_exp_rev_net - slot_imp_cost - slot_deg_cost

    soc_pct = out_arrays["soc_mwh"] / e_max if e_max > 1e-9 else np.zeros(T)

    ts_out = pd.DataFrame(
        {
            "Timestamp": df["Timestamp"].values,
            "PV_Avail_MW": pv_avail,
            "DA_Price_EUR_MWh": da_price,
            "POI_Dem_Limit_MW": poi_dem,
            "Curtail_Grid_Flag": curt_flag,
            "PV_to_Grid_AC_MW": out_arrays["pv_to_grid_ac_mw"],
            "PV_to_BESS_MW": out_arrays["pv_to_bess_mw"],
            "PV_Curtail_MW": out_arrays["pv_curt_mw"],
            "Grid_to_BESS_AC_MW": out_arrays["grid_to_bess_ac_mw"],
            "BESS_Charge_MW": out_arrays["bess_charge_mw"],
            "BESS_Discharge_AC_MW": out_arrays["bess_discharge_ac_mw"],
            "POI_Export_AC_MW": out_arrays["poi_export_ac_mw"],
            "SOC_MWh": out_arrays["soc_mwh"],
            "SOC_pu": soc_pct,
            "Slot_Net_Rev_EUR": slot_net_rev,
        }
    )

    elapsed = time.perf_counter() - t0
    return DispatchResult(
        timeseries=ts_out,
        solver_name=solver_name,
        solve_mode=actual_mode,
        status="Optimal",
        solve_time_sec=elapsed,
        objective_eur=total_obj,
        blocks_solved=blocks_solved,
    )
