"""Pure-PV baseline (no BESS) market revenue calculator for Spain utility-scale PV."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_loader import TimeSeriesDataset


def compute_effective_export_price(
    da_price: np.ndarray,
    ivpee_rate: float,
    market_fee: float,
    gen_access_toll: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (after_tax_da_price, net_export_price) arrays in EUR/MWh.

    IVPEE applies only to positive wholesale revenues; negative prices are not tax-credited.
    """
    da = np.asarray(da_price, dtype=float)
    after_tax_da = np.where(da > 0.0, (1.0 - ivpee_rate) * da, da)
    net_export = after_tax_da - market_fee - gen_access_toll
    return after_tax_da, net_export


def compute_pv_baseline(dataset: TimeSeriesDataset, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compute optimal pure-PV (without BESS) dispatch and market revenue."""
    df = dataset.df
    dt = dataset.dt_hours

    topo = cfg["topology"]
    topo_mode = str(topo["mode"]).upper()
    poi_gen = float(topo["poi_gen_limit_mw"])
    inv_ac = poi_gen if topo.get("inverter_ac_limit_mw") is None else float(topo["inverter_ac_limit_mw"])
    eta_inv = float(topo.get("inverter_eff", 0.985))

    market = cfg["market"]
    ivpee = float(market.get("ivpee_rate", 0.07))
    c_fee = float(market.get("market_fee_eur_mwh", 0.03))
    c_toll = float(market.get("gen_access_toll_eur_mwh", 0.50))
    allow_econ_curt = bool(market.get("allow_economic_curtailment", True))

    pv_avail = np.clip(df["PV_Avail_MW"].to_numpy(dtype=float), 0.0, None)
    da_price = df["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    curt_flag = (
        df["Curtail_Grid_Flag"].to_numpy(dtype=int)
        if dataset.has_curtail_flag_col
        else np.zeros(len(df), dtype=int)
    )

    after_tax_da, net_exp_price = compute_effective_export_price(da_price, ivpee, c_fee, c_toll)

    if topo_mode == "AC":
        export_cap = np.where(curt_flag > 0, 0.0, poi_gen)
        max_phys_exp_ac = np.minimum(pv_avail, export_cap)
        tech_curt_mw = np.maximum(0.0, pv_avail - max_phys_exp_ac)
        if allow_econ_curt:
            pv_exp_ac = np.where(net_exp_price >= 0.0, max_phys_exp_ac, 0.0)
            econ_curt_mw = max_phys_exp_ac - pv_exp_ac
        else:
            pv_exp_ac = max_phys_exp_ac
            econ_curt_mw = np.zeros_like(pv_exp_ac)
        total_curt_mw = tech_curt_mw + econ_curt_mw
    elif topo_mode == "DC":
        export_cap = np.where(curt_flag > 0, 0.0, min(inv_ac, poi_gen))
        max_phys_exp_ac = np.minimum(pv_avail * eta_inv, export_cap)
        # Technical clipping expressed on DC side (same basis as PV_Avail_MW)
        tech_curt_mw = np.maximum(0.0, pv_avail - max_phys_exp_ac / eta_inv)
        if allow_econ_curt:
            pv_exp_ac = np.where(net_exp_price >= 0.0, max_phys_exp_ac, 0.0)
            econ_curt_mw = (max_phys_exp_ac - pv_exp_ac) / eta_inv
        else:
            pv_exp_ac = max_phys_exp_ac
            econ_curt_mw = np.zeros_like(pv_exp_ac)
        total_curt_mw = tech_curt_mw + econ_curt_mw
    else:
        raise ValueError(f"Unsupported topology mode: {topo_mode}")

    exp_mwh = pv_exp_ac * dt
    gross_rev = exp_mwh * da_price
    ivpee_tax = np.where(da_price > 0.0, exp_mwh * da_price * ivpee, 0.0)
    market_fees = exp_mwh * c_fee
    gen_tolls = exp_mwh * c_toll
    net_rev = exp_mwh * net_exp_price

    timeseries = pd.DataFrame(
        {
            "Timestamp": df["Timestamp"].values,
            "PV_Baseline_Export_MW": pv_exp_ac,
            "PV_Baseline_Tech_Curt_MW": tech_curt_mw,
            "PV_Baseline_Econ_Curt_MW": econ_curt_mw,
            "PV_Baseline_Total_Curt_MW": total_curt_mw,
            "PV_Baseline_Net_Rev_EUR": net_rev,
        }
    )

    summary = {
        "pv_avail_mwh": float(np.sum(pv_avail) * dt),
        "pv_export_mwh": float(np.sum(exp_mwh)),
        "tech_curtailment_mwh": float(np.sum(tech_curt_mw) * dt),
        "econ_curtailment_mwh": float(np.sum(econ_curt_mw) * dt),
        "total_curtailment_mwh": float(np.sum(total_curt_mw) * dt),
        "gross_export_rev_eur": float(np.sum(gross_rev)),
        "ivpee_tax_eur": float(np.sum(ivpee_tax)),
        "market_fees_eur": float(np.sum(market_fees)),
        "gen_access_toll_eur": float(np.sum(gen_tolls)),
        "net_market_rev_eur": float(np.sum(net_rev)),
        "captured_price_gross_eur_mwh": (
            float(np.sum(gross_rev) / np.sum(exp_mwh)) if np.sum(exp_mwh) > 1e-9 else 0.0
        ),
        "captured_price_net_eur_mwh": (
            float(np.sum(net_rev) / np.sum(exp_mwh)) if np.sum(exp_mwh) > 1e-9 else 0.0
        ),
    }

    return {"summary": summary, "timeseries": timeseries}
