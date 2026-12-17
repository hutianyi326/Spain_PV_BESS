"""Market revenue breakdown, physical verification checks, and monthly summary aggregation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_loader import TimeSeriesDataset
from src.milp_core import DispatchResult


def compute_metrics(
    dataset: TimeSeriesDataset,
    cfg: Dict[str, Any],
    baseline: Dict[str, Any],
    dispatch: DispatchResult,
) -> Dict[str, Any]:
    """Compute comprehensive market revenue summary, baseline comparison, and physical audit."""
    dt = dataset.dt_hours
    ts = dispatch.timeseries
    base_sum = baseline["summary"]
    base_ts = baseline["timeseries"]

    market = cfg["market"]
    ivpee = float(market.get("ivpee_rate", 0.07))
    c_fee = float(market.get("market_fee_eur_mwh", 0.03))
    c_toll = float(market.get("gen_access_toll_eur_mwh", 0.50))
    c_grid_chg = float(market.get("grid_charge_tariff_eur_mwh", 0.0))

    bess = cfg["bess"]
    e_max = float(bess["energy_mwh"])
    c_deg = float(bess.get("deg_cost_eur_mwh", 0.0))
    usable_mwh = (float(bess["soc_max"]) - float(bess["soc_min"])) * e_max

    da = ts["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    pv_grid = ts["PV_to_Grid_AC_MW"].to_numpy(dtype=float)
    pv_bess = ts["PV_to_BESS_MW"].to_numpy(dtype=float)
    pv_curt = ts["PV_Curtail_MW"].to_numpy(dtype=float)
    grid_ch = ts["Grid_to_BESS_AC_MW"].to_numpy(dtype=float)
    bess_ch = ts["BESS_Charge_MW"].to_numpy(dtype=float)
    bess_dis = ts["BESS_Discharge_AC_MW"].to_numpy(dtype=float)
    poi_exp = ts["POI_Export_AC_MW"].to_numpy(dtype=float)

    # Energy volumes (MWh)
    pv_avail_mwh = float(np.sum(ts["PV_Avail_MW"].to_numpy(dtype=float)) * dt)
    pv_to_grid_mwh = float(np.sum(pv_grid) * dt)
    pv_to_bess_mwh = float(np.sum(pv_bess) * dt)
    pv_curt_mwh = float(np.sum(pv_curt) * dt)
    grid_to_bess_mwh = float(np.sum(grid_ch) * dt)
    bess_charge_mwh = float(np.sum(bess_ch) * dt)
    bess_discharge_mwh = float(np.sum(bess_dis) * dt)
    poi_export_mwh = float(np.sum(poi_exp) * dt)

    # Gross revenues and costs (EUR)
    pv_direct_gross_eur = float(np.sum(pv_grid * da) * dt)
    bess_dis_gross_eur = float(np.sum(bess_dis * da) * dt)
    total_export_gross_eur = pv_direct_gross_eur + bess_dis_gross_eur

    ivpee_tax_eur = float(np.sum(np.where(da > 0.0, poi_exp * da * ivpee, 0.0)) * dt)
    export_fee_eur = float(np.sum(poi_exp * c_fee) * dt)
    gen_toll_eur = float(np.sum(poi_exp * c_toll) * dt)

    grid_charge_energy_cost_eur = float(np.sum(grid_ch * da) * dt)
    grid_charge_fee_eur = float(np.sum(grid_ch * (c_fee + c_grid_chg)) * dt)
    total_grid_charge_cost_eur = grid_charge_energy_cost_eur + grid_charge_fee_eur

    deg_cost_eur = float(np.sum(bess_dis * c_deg) * dt)

    net_market_rev_eur = (
        total_export_gross_eur
        - ivpee_tax_eur
        - export_fee_eur
        - gen_toll_eur
        - total_grid_charge_cost_eur
        - deg_cost_eur
    )

    # Comparison vs Pure-PV baseline
    incremental_net_rev_eur = net_market_rev_eur - base_sum["net_market_rev_eur"]
    curtailment_reduction_mwh = base_sum["total_curtailment_mwh"] - pv_curt_mwh

    # Cycling metrics
    equiv_cycles_rated = bess_discharge_mwh / e_max if e_max > 1e-9 else 0.0
    equiv_cycles_usable = bess_discharge_mwh / usable_mwh if usable_mwh > 1e-9 else 0.0
    avg_daily_cycles_rated = equiv_cycles_rated / dataset.n_days if dataset.n_days > 0 else 0.0

    # Physical & mutex audit
    simul_bess_slots = int(((bess_ch > 1e-5) & (bess_dis > 1e-5)).sum())
    simul_poi_slots = int(((poi_exp > 1e-5) & (grid_ch > 1e-5)).sum())

    # Captured prices
    captured_price_gross = total_export_gross_eur / poi_export_mwh if poi_export_mwh > 1e-9 else 0.0
    captured_price_net = net_market_rev_eur / poi_export_mwh if poi_export_mwh > 1e-9 else 0.0
    avg_grid_charge_price = (
        total_grid_charge_cost_eur / grid_to_bess_mwh if grid_to_bess_mwh > 1e-9 else 0.0
    )
    avg_bess_dis_price = (
        bess_dis_gross_eur / bess_discharge_mwh if bess_discharge_mwh > 1e-9 else 0.0
    )

    # Monthly breakdown table
    m_df = pd.DataFrame(
        {
            "Month": pd.to_datetime(ts["Timestamp"]).dt.strftime("%Y-%m"),
            "PV_Avail_MWh": ts["PV_Avail_MW"] * dt,
            "PV_Baseline_Export_MWh": base_ts["PV_Baseline_Export_MW"] * dt,
            "PV_Baseline_Curt_MWh": base_ts["PV_Baseline_Total_Curt_MW"] * dt,
            "PV_Baseline_Net_Rev_EUR": base_ts["PV_Baseline_Net_Rev_EUR"],
            "Hybrid_Export_MWh": ts["POI_Export_AC_MW"] * dt,
            "PV_to_BESS_MWh": ts["PV_to_BESS_MW"] * dt,
            "Grid_to_BESS_MWh": ts["Grid_to_BESS_AC_MW"] * dt,
            "BESS_Discharge_MWh": ts["BESS_Discharge_AC_MW"] * dt,
            "Hybrid_Curt_MWh": ts["PV_Curtail_MW"] * dt,
            "Hybrid_Net_Rev_EUR": ts["Slot_Net_Rev_EUR"],
        }
    )
    monthly = m_df.groupby("Month", as_index=False).sum(numeric_only=True)
    monthly["Incremental_Net_Rev_EUR"] = (
        monthly["Hybrid_Net_Rev_EUR"] - monthly["PV_Baseline_Net_Rev_EUR"]
    )
    monthly["Curtailment_Reduced_MWh"] = (
        monthly["PV_Baseline_Curt_MWh"] - monthly["Hybrid_Curt_MWh"]
    )

    summary = {
        "project_name": cfg.get("project", {}).get("name", ""),
        "topology_mode": str(cfg["topology"]["mode"]).upper(),
        "charge_mode": str(cfg["charge_mode"]["mode"]).lower(),
        "dt_hours": dt,
        "n_slots": dataset.n_slots,
        "n_days": round(dataset.n_days, 4),
        "poi_gen_limit_mw": float(cfg["topology"]["poi_gen_limit_mw"]),
        "bess_power_mw": float(bess["power_mw"]),
        "bess_energy_mwh": e_max,
        "solver_name": dispatch.solver_name,
        "solve_mode": dispatch.solve_mode,
        "solver_status": dispatch.status,
        "solve_time_sec": round(dispatch.solve_time_sec, 3),
        # Energy metrics
        "pv_avail_mwh": pv_avail_mwh,
        "pv_to_grid_mwh": pv_to_grid_mwh,
        "pv_to_bess_mwh": pv_to_bess_mwh,
        "pv_curt_mwh": pv_curt_mwh,
        "grid_to_bess_mwh": grid_to_bess_mwh,
        "bess_charge_mwh": bess_charge_mwh,
        "bess_discharge_mwh": bess_discharge_mwh,
        "poi_export_mwh": poi_export_mwh,
        "curtailment_reduction_mwh": curtailment_reduction_mwh,
        # Revenue & cost breakdown (EUR)
        "baseline_pv_net_rev_eur": base_sum["net_market_rev_eur"],
        "pv_direct_gross_rev_eur": pv_direct_gross_eur,
        "bess_discharge_gross_rev_eur": bess_dis_gross_eur,
        "total_export_gross_rev_eur": total_export_gross_eur,
        "ivpee_tax_eur": ivpee_tax_eur,
        "export_market_fee_eur": export_fee_eur,
        "gen_access_toll_eur": gen_toll_eur,
        "grid_charge_energy_cost_eur": grid_charge_energy_cost_eur,
        "grid_charge_fee_eur": grid_charge_fee_eur,
        "total_grid_charge_cost_eur": total_grid_charge_cost_eur,
        "deg_cost_eur": deg_cost_eur,
        "hybrid_net_market_rev_eur": net_market_rev_eur,
        "incremental_net_rev_eur": incremental_net_rev_eur,
        "incremental_rev_pct": (
            incremental_net_rev_eur / abs(base_sum["net_market_rev_eur"]) * 100.0
            if abs(base_sum["net_market_rev_eur"]) > 1e-9
            else 0.0
        ),
        # Price & cycling metrics
        "baseline_captured_price_net_eur_mwh": base_sum["captured_price_net_eur_mwh"],
        "hybrid_captured_price_gross_eur_mwh": captured_price_gross,
        "hybrid_captured_price_net_eur_mwh": captured_price_net,
        "avg_bess_discharge_price_eur_mwh": avg_bess_dis_price,
        "avg_grid_charge_price_eur_mwh": avg_grid_charge_price,
        "equiv_cycles_rated": equiv_cycles_rated,
        "equiv_cycles_usable": equiv_cycles_usable,
        "avg_daily_cycles_rated": avg_daily_cycles_rated,
        # Audit
        "simul_bess_charge_discharge_slots": simul_bess_slots,
        "simul_poi_export_import_slots": simul_poi_slots,
    }

    return {"summary": summary, "monthly": monthly, "baseline_summary": base_sum}
