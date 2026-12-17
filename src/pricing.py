"""Unified market pricing, RDL 18/2026 IVPEE tax schedule, and physical parameter resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_loader import TimeSeriesDataset


# RDL 18/2026 & Ley 15/2012 marginal IVPEE coefficients on positive taxable revenue (2026+)
IVPEE_2026_QUARTERLY = {
    1: 0.063,  # 7% * (1 - 10%)
    2: 0.000,  # 7% * (1 - 100%)
    3: 0.049,  # 7% * (1 - 30%)
    4: 0.042,  # 7% * (1 - 40%)
}


@dataclass
class ResolvedBessPhysics:
    """Resolved internal BESS physics (cell-rated energy & port-converted power limits)."""

    active: bool
    topology_mode: str
    energy_input_mwh: float
    energy_basis: str
    e_rated_mwh: float
    e_usable_mwh: float
    soc_min: float
    soc_max: float
    dod: float
    soc_min_mwh: float
    soc_max_mwh: float
    soc_init: float
    soc_init_mwh: float
    soc_end_mode: str
    soc_end_target: float
    soc_end_target_mwh: float
    eta_out: float
    # AC-coupled efficiencies
    eta_ch_ac: float
    eta_dis_ac: float
    # DC-coupled efficiencies (each stage counted once)
    eta_inv: float
    eta_rect: float
    eta_dcdc_ch: float
    eta_dcdc_dis: float
    eta_batt_ch: float
    eta_batt_dis: float
    # Power limits (after single delta_fcr derating)
    power_basis: str
    delta_fcr: float
    p_ch_limit_mw: float   # AC: PCS AC charge limit; DC: bus_dc / battery_dc / pcs_ac limit
    p_dis_limit_mw: float  # AC: PCS AC dis limit; DC: bus_dc / battery_dc / pcs_ac limit
    # Cycle reference
    cycle_side: str
    cycle_basis: str
    cycle_ref_mwh: float


def _rate_for_year_quarter(year: int, quarter: int) -> float:
    if year < 2026:
        raise ValueError(
            f"No built-in IVPEE rate for year {year} (< 2026). "
            "Use ivpee_mode='reference_year' (>= 2026) or 'fixed'."
        )
    if year == 2026:
        return IVPEE_2026_QUARTERLY[quarter]
    if year == 2027:
        return 0.035
    return 0.0


def compute_ivpee_rates(ts_local: pd.DatetimeIndex, market_cfg: Dict[str, Any]) -> np.ndarray:
    """Return per-slot marginal IVPEE tax rate k_t based on local delivery timestamp."""
    mode = str(market_cfg.get("ivpee_mode", "reference_year")).lower()
    quarters = ts_local.quarter.to_numpy(dtype=int)

    if mode == "fixed":
        fixed_r = market_cfg.get("fixed_ivpee_rate")
        if fixed_r is None:
            raise ValueError("market.fixed_ivpee_rate must be set when ivpee_mode='fixed'.")
        return np.full(len(ts_local), float(fixed_r), dtype=float)

    if mode == "reference_year":
        ref_yr = market_cfg.get("reference_year")
        if ref_yr is None or int(ref_yr) < 2026:
            raise ValueError(f"market.reference_year must be >= 2026, got {ref_yr}.")
        yr = int(ref_yr)
        return np.array([_rate_for_year_quarter(yr, int(q)) for q in quarters], dtype=float)

    if mode == "calendar":
        years = ts_local.year.to_numpy(dtype=int)
        return np.array(
            [_rate_for_year_quarter(int(y), int(q)) for y, q in zip(years, quarters)],
            dtype=float,
        )

    raise ValueError(f"Unsupported market.ivpee_mode='{mode}'.")


def compute_market_prices(
    da_price: np.ndarray,
    ts_local: pd.DatetimeIndex,
    market_cfg: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Unified pricing & tax calculation shared by baseline, MILP, and metrics."""
    da = np.asarray(da_price, dtype=float)
    k_t = compute_ivpee_rates(ts_local, market_cfg)
    f_sell = float(market_cfg.get("sell_market_fee_eur_mwh", 0.03))
    f_buy = float(market_cfg.get("buy_market_fee_eur_mwh", 0.03))
    g_toll = float(market_cfg.get("gen_access_toll_eur_mwh", 0.50))
    h_grid = float(market_cfg.get("grid_charge_tariff_eur_mwh", 0.0))

    pos_da = np.maximum(da, 0.0)
    tax_per_mwh = k_t * pos_da
    net_export_pre_tax = da - f_sell - g_toll
    net_export_post_tax = net_export_pre_tax - tax_per_mwh
    net_import_cost = da + f_buy + h_grid

    return {
        "da_price": da,
        "ivpee_rate": k_t,
        "tax_per_mwh": tax_per_mwh,
        "sell_fee": f_sell,
        "buy_fee": f_buy,
        "gen_toll": g_toll,
        "grid_chg_tariff": h_grid,
        "net_export_pre_tax": net_export_pre_tax,
        "net_export_post_tax": net_export_post_tax,
        "net_import_cost": net_import_cost,
    }


def _resolve_nonneg_limit(val: Any, default_val: float, name: str) -> float:
    """Return float(default_val) ONLY when val is None; explicit 0.0 is strictly preserved."""
    if val is None:
        return float(default_val)
    out = float(val)
    if not np.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return out


def resolve_poi_limits(
    dataset: TimeSeriesDataset,
    cfg: Dict[str, Any],
    override_poi_gen_mw: float | None = None,
) -> Dict[str, np.ndarray]:
    """Compute effective export cap G_t, demand cap M_t, and topology-capped (G_bar_t, M_bar_t)."""
    df = dataset.df
    T = dataset.n_slots
    topo = cfg["topology"]
    topo_mode = str(topo["mode"]).upper()
    poi_gen_permit = _resolve_nonneg_limit(
        topo["poi_gen_limit_mw"] if override_poi_gen_mw is None else override_poi_gen_mw,
        0.0,
        "topology.poi_gen_limit_mw",
    )

    curt_flag = (
        df["Curtail_Grid_Flag"].to_numpy(dtype=int)
        if dataset.has_curtail_flag_col
        else np.zeros(T, dtype=int)
    )
    l_gen = (
        np.clip(df["POI_Gen_Limit_MW"].to_numpy(dtype=float), 0.0, None)
        if dataset.has_poi_gen_col
        else np.full(T, poi_gen_permit, dtype=float)
    )
    g_t = (1.0 - curt_flag) * np.minimum(poi_gen_permit, l_gen)

    chg_cfg = cfg["charge_mode"]
    chg_mode = str(chg_cfg["mode"]).lower()
    if chg_mode == "pv_only":
        m_t = np.zeros(T, dtype=float)
    elif chg_mode == "grid_allowed":
        dem_permit = _resolve_nonneg_limit(chg_cfg.get("poi_dem_permit_mw"), 0.0, "charge_mode.poi_dem_permit_mw")
        dem_default_val = _resolve_nonneg_limit(
            chg_cfg.get("poi_dem_default_mw"), dem_permit, "charge_mode.poi_dem_default_mw"
        )
        l_dem = (
            np.clip(df["POI_Dem_Limit_MW"].to_numpy(dtype=float), 0.0, None)
            if dataset.has_poi_dem_col
            else np.full(T, dem_default_val, dtype=float)
        )
        m_t = np.minimum(dem_permit, l_dem)
    else:
        raise ValueError(f"Unsupported charge_mode: {chg_mode}")

    if topo_mode == "AC":
        g_bar = g_t
        m_bar = m_t
        inv_exp = _resolve_nonneg_limit(
            topo.get("pv_inverter_ac_limit_mw"), poi_gen_permit, "topology.pv_inverter_ac_limit_mw"
        )
        inv_rect = np.inf
    else:
        inv_exp = _resolve_nonneg_limit(
            topo.get("shared_inverter_export_mw"), poi_gen_permit, "topology.shared_inverter_export_mw"
        )
        inv_rect = _resolve_nonneg_limit(
            topo.get("shared_inverter_rect_mw"), inv_exp, "topology.shared_inverter_rect_mw"
        )
        g_bar = np.minimum(g_t, inv_exp)
        m_bar = np.minimum(m_t, inv_rect)

    return {
        "curt_flag": curt_flag,
        "l_gen": l_gen,
        "poi_gen_permit": poi_gen_permit,
        "g_t": g_t,
        "m_t": m_t,
        "g_bar": g_bar,
        "m_bar": m_bar,
        "inv_exp_mw": inv_exp,
        "inv_rect_mw": inv_rect,
    }


def resolve_bess_physics(cfg: Dict[str, Any]) -> ResolvedBessPhysics:
    """Resolve cell-rated energy E, one-way efficiencies, and port-specific power limits."""
    topo = cfg["topology"]
    topo_mode = str(topo["mode"]).upper()
    bess = cfg["bess"]

    eta_ch_ac = float(bess.get("eta_ch_ac", 0.92))
    eta_dis_ac = float(bess.get("eta_dis_ac", 0.92))
    eta_inv = float(topo.get("shared_inverter_eff", 0.985))
    eta_rect = float(topo.get("shared_inverter_rect_eff", 0.985))
    eta_dcdc_ch = float(topo.get("bess_dcdc_ch_eff", 0.99))
    eta_dcdc_dis = float(topo.get("bess_dcdc_dis_eff", 0.99))
    eta_batt_ch = float(bess.get("eta_batt_ch", 0.94))
    eta_batt_dis = float(bess.get("eta_batt_dis", 0.94))

    eta_out = eta_dis_ac if topo_mode == "AC" else (eta_batt_dis * eta_dcdc_dis * eta_inv)

    soc_min = float(bess.get("soc_min", 0.10))
    soc_max = float(bess.get("soc_max", 0.90))
    dod = soc_max - soc_min

    e_input = float(bess.get("energy_mwh", 0.0))
    e_basis = str(bess.get("energy_basis", "rated_cell_dc")).lower()
    if e_basis == "rated_cell_dc":
        e_rated = e_input
    elif e_basis == "usable_cell_dc":
        e_rated = e_input / dod
    elif e_basis == "deliverable_ac":
        e_rated = e_input / (dod * eta_out)
    else:
        raise ValueError(f"Unsupported bess.energy_basis='{e_basis}'.")

    e_usable = dod * e_rated
    soc_min_mwh = soc_min * e_rated
    soc_max_mwh = soc_max * e_rated

    soc_init = soc_min if bess.get("soc_init") is None else float(bess["soc_init"])
    soc_init_mwh = soc_init * e_rated
    soc_end_mode = str(bess.get("soc_end_mode", "equal")).lower()
    soc_end_target = soc_init if bess.get("soc_end_target") is None else float(bess["soc_end_target"])
    soc_end_target_mwh = soc_end_target * e_rated

    p_nom = float(bess.get("power_mw", 0.0))
    p_ch_nom = p_nom if bess.get("power_ch_mw") is None else float(bess["power_ch_mw"])
    p_dis_nom = p_nom if bess.get("power_dis_mw") is None else float(bess["power_dis_mw"])
    delta_fcr = float(bess.get("delta_fcr", 0.015))
    p_ch_eff = (1.0 - delta_fcr) * p_ch_nom
    p_dis_eff = (1.0 - delta_fcr) * p_dis_nom
    power_basis = str(bess.get("power_basis", "pcs_ac")).lower()

    active = (e_rated > 1e-9) and (p_ch_eff > 1e-9) and (p_dis_eff > 1e-9)

    cycle_side = str(bess.get("cycle_side", "cell_dc")).lower()
    cycle_basis = str(bess.get("cycle_basis", "usable")).lower()
    if cycle_side == "cell_dc":
        cycle_ref = e_usable if cycle_basis == "usable" else e_rated
    else:
        cycle_ref = (e_usable * eta_out) if cycle_basis == "usable" else (e_rated * eta_out)

    return ResolvedBessPhysics(
        active=active,
        topology_mode=topo_mode,
        energy_input_mwh=e_input,
        energy_basis=e_basis,
        e_rated_mwh=e_rated,
        e_usable_mwh=e_usable,
        soc_min=soc_min,
        soc_max=soc_max,
        dod=dod,
        soc_min_mwh=soc_min_mwh,
        soc_max_mwh=soc_max_mwh,
        soc_init=soc_init,
        soc_init_mwh=soc_init_mwh,
        soc_end_mode=soc_end_mode,
        soc_end_target=soc_end_target,
        soc_end_target_mwh=soc_end_target_mwh,
        eta_out=eta_out,
        eta_ch_ac=eta_ch_ac,
        eta_dis_ac=eta_dis_ac,
        eta_inv=eta_inv,
        eta_rect=eta_rect,
        eta_dcdc_ch=eta_dcdc_ch,
        eta_dcdc_dis=eta_dcdc_dis,
        eta_batt_ch=eta_batt_ch,
        eta_batt_dis=eta_batt_dis,
        power_basis=power_basis,
        delta_fcr=delta_fcr,
        p_ch_limit_mw=p_ch_eff,
        p_dis_limit_mw=p_dis_eff,
        cycle_side=cycle_side,
        cycle_basis=cycle_basis,
        cycle_ref_mwh=cycle_ref,
    )
