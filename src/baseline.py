"""Pure-PV counterfactual baselines (R0: original plant, R1: target topology without BESS) & 4-stage curtailment."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_loader import TimeSeriesDataset
from src.pricing import _resolve_nonneg_limit, compute_market_prices, resolve_poi_limits


def _eval_no_bess_plant(
    dataset: TimeSeriesDataset,
    cfg: Dict[str, Any],
    topo_mode: str,
    eta_p: float,
    inv_ac_limit_mw: float,
    poi_gen_permit_mw: float,
) -> Dict[str, Any]:
    """Evaluate a no-BESS PV plant from shared DC unclipped availability D_t."""
    df = dataset.df
    dt = dataset.dt_hours

    pv_dc = np.clip(df["PV_DC_Avail_MW"].to_numpy(dtype=float), 0.0, None)
    da = df["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    pricing = compute_market_prices(da, dataset.ts_local, cfg["market"])
    allow_econ_curt = bool(cfg["market"].get("allow_economic_curtailment", True))

    poi = resolve_poi_limits(dataset, cfg, override_poi_gen_mw=poi_gen_permit_mw)
    l_gen = poi["l_gen"]
    curt_flag = poi["curt_flag"]

    # §6.2 sequential curtailment stages (all in AC-equivalent MW)
    v0 = eta_p * pv_dc
    v1 = np.minimum(v0, inv_ac_limit_mw)
    v2 = np.minimum(v1, np.minimum(poi_gen_permit_mw, l_gen))
    v3 = (1.0 - curt_flag) * v2  # H_t: max physically exportable AC power

    pi_t = pricing["net_export_post_tax"]
    if allow_econ_curt:
        s0 = np.where(pi_t >= 0.0, v3, 0.0)
    else:
        s0 = v3.copy()
    v4 = s0

    # Potential curtailment by stage (AC-equivalent MW)
    k1_inv_clip = v0 - v1
    k2_poi_limit = v1 - v2
    k3_grid_flag = v2 - v3
    k4_econ_curt = v3 - v4

    exp_mwh = s0 * dt
    gross_rev = exp_mwh * da
    pre_tax_rev = exp_mwh * pricing["net_export_pre_tax"]
    ivpee_tax = exp_mwh * pricing["tax_per_mwh"]
    sell_fees = exp_mwh * pricing["sell_fee"]
    gen_tolls = exp_mwh * pricing["gen_toll"]
    post_tax_rev = exp_mwh * pi_t

    ts_df = pd.DataFrame(
        {
            "Timestamp_UTC": dataset.ts_utc,
            "Timestamp_Local": dataset.ts_local,
            "PV_DC_Avail_MW": pv_dc,
            "V0_AC_Potential_MW": v0,
            "H_Max_Export_MW": v3,
            "Export_AC_MW": s0,
            "K1_Inv_Clip_MW": k1_inv_clip,
            "K2_POI_Limit_MW": k2_poi_limit,
            "K3_Grid_Flag_MW": k3_grid_flag,
            "K4_Econ_Curt_MW": k4_econ_curt,
            "Pre_Tax_Rev_EUR": pre_tax_rev,
            "IVPEE_Tax_EUR": ivpee_tax,
            "Post_Tax_Rev_EUR": post_tax_rev,
        }
    )

    total_exp_mwh = float(np.sum(exp_mwh))
    summary = {
        "topology_mode": topo_mode,
        "pv_dc_avail_mwh": float(np.sum(pv_dc) * dt),
        "pv_ac_potential_mwh": float(np.sum(v0) * dt),
        "pv_export_mwh": total_exp_mwh,
        "k1_inv_clip_mwh": float(np.sum(k1_inv_clip) * dt),
        "k2_poi_limit_mwh": float(np.sum(k2_poi_limit) * dt),
        "k3_grid_flag_mwh": float(np.sum(k3_grid_flag) * dt),
        "k4_econ_curt_mwh": float(np.sum(k4_econ_curt) * dt),
        "total_curt_ac_equiv_mwh": float(np.sum(v0 - s0) * dt),
        "gross_export_rev_eur": float(np.sum(gross_rev)),
        "sell_market_fee_eur": float(np.sum(sell_fees)),
        "gen_access_toll_eur": float(np.sum(gen_tolls)),
        "pre_tax_net_rev_eur": float(np.sum(pre_tax_rev)),
        "ivpee_tax_eur": float(np.sum(ivpee_tax)),
        "post_tax_net_rev_eur": float(np.sum(post_tax_rev)),
        "captured_price_gross_eur_mwh": (
            float(np.sum(gross_rev) / total_exp_mwh) if total_exp_mwh > 1e-9 else 0.0
        ),
        "captured_price_net_eur_mwh": (
            float(np.sum(post_tax_rev) / total_exp_mwh) if total_exp_mwh > 1e-9 else 0.0
        ),
    }

    return {"summary": summary, "timeseries": ts_df}


def _resolve_eff(val: Any, default_val: float, name: str) -> float:
    out = float(default_val if val is None else val)
    if not np.isfinite(out) or not (0.0 < out <= 1.0):
        raise ValueError(f"{name} must be finite and in (0, 1], got {val!r}.")
    return out


def compute_baselines(dataset: TimeSeriesDataset, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Compute both R0 (original pre-retrofit plant) and R1 (target topology without BESS)."""
    topo = cfg["topology"]
    topo_mode = str(topo["mode"]).upper()
    poi_gen_target = float(topo["poi_gen_limit_mw"])

    # R0: original plant (always AC PV plant before hybridization retrofit)
    orig = cfg.get("original_plant") or {}
    orig_poi = _resolve_nonneg_limit(orig.get("poi_gen_limit_mw"), poi_gen_target, "original_plant.poi_gen_limit_mw")
    default_pv_inv = _resolve_nonneg_limit(
        topo.get("pv_inverter_ac_limit_mw"), orig_poi, "topology.pv_inverter_ac_limit_mw"
    )
    orig_inv_ac = _resolve_nonneg_limit(
        orig.get("pv_inverter_ac_limit_mw"), default_pv_inv, "original_plant.pv_inverter_ac_limit_mw"
    )
    default_pv_eff = _resolve_eff(topo.get("pv_inverter_eff"), 0.985, "topology.pv_inverter_eff")
    orig_inv_eff = _resolve_eff(orig.get("pv_inverter_eff"), default_pv_eff, "original_plant.pv_inverter_eff")

    r0 = _eval_no_bess_plant(
        dataset=dataset,
        cfg=cfg,
        topo_mode="AC_ORIGINAL",
        eta_p=orig_inv_eff,
        inv_ac_limit_mw=orig_inv_ac,
        poi_gen_permit_mw=orig_poi,
    )

    # R1: target topology without BESS
    if topo_mode == "AC":
        r1_inv_ac = _resolve_nonneg_limit(
            topo.get("pv_inverter_ac_limit_mw"), poi_gen_target, "topology.pv_inverter_ac_limit_mw"
        )
        r1_eta_p = default_pv_eff
    elif topo_mode == "DC":
        r1_inv_ac = _resolve_nonneg_limit(
            topo.get("shared_inverter_export_mw"), poi_gen_target, "topology.shared_inverter_export_mw"
        )
        r1_eta_p = _resolve_eff(topo.get("shared_inverter_eff"), 0.985, "topology.shared_inverter_eff")
    else:
        raise ValueError(f"Unsupported topology mode: {topo_mode}")

    r1 = _eval_no_bess_plant(
        dataset=dataset,
        cfg=cfg,
        topo_mode=topo_mode,
        eta_p=r1_eta_p,
        inv_ac_limit_mw=r1_inv_ac,
        poi_gen_permit_mw=poi_gen_target,
    )

    return {"r0": r0, "r1": r1}
