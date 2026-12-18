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
        if fixed_r is None or isinstance(fixed_r, bool):
            raise ValueError("market.fixed_ivpee_rate must be set to a number in [0, 1) when ivpee_mode='fixed'.")
        r_val = float(fixed_r)
        if not np.isfinite(r_val) or not (0.0 <= r_val < 1.0):
            raise ValueError(f"market.fixed_ivpee_rate must be finite and in [0, 1), got {fixed_r!r}.")
        return np.full(len(ts_local), r_val, dtype=float)

    if mode == "reference_year":
        ref_yr = market_cfg.get("reference_year")
        if ref_yr is None or isinstance(ref_yr, bool) or not isinstance(ref_yr, int) or ref_yr < 2026:
            raise ValueError(f"market.reference_year must be an integer >= 2026, got {ref_yr!r}.")
        return np.array([_rate_for_year_quarter(ref_yr, int(q)) for q in quarters], dtype=float)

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
    f_sell = _resolve_nonneg_limit(
        market_cfg.get("sell_market_fee_eur_mwh"), 0.03, "market.sell_market_fee_eur_mwh"
    )
    f_buy = _resolve_nonneg_limit(
        market_cfg.get("buy_market_fee_eur_mwh"), 0.03, "market.buy_market_fee_eur_mwh"
    )
    g_toll = _resolve_nonneg_limit(
        market_cfg.get("gen_access_toll_eur_mwh"), 0.50, "market.gen_access_toll_eur_mwh"
    )
    h_grid = _resolve_nonneg_limit(
        market_cfg.get("grid_charge_tariff_eur_mwh"), 0.0, "market.grid_charge_tariff_eur_mwh"
    )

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
    if isinstance(val, bool):
        raise ValueError(f"{name} must be numeric (not bool), got {val!r}.")
    out = float(val)
    if not np.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return out


def _resolve_unit_interval(val: Any, default_val: float, name: str, *, min_inclusive: bool = False, max_inclusive: bool = True) -> float:
    """Resolve a finite scalar within (0, 1], [0, 1), or [0, 1]."""
    raw = default_val if val is None else val
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be numeric (not bool), got {raw!r}.")
    out = float(raw)
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite, got {raw!r}.")
    lo_ok = (out >= 0.0) if min_inclusive else (out > 0.0)
    hi_ok = (out <= 1.0) if max_inclusive else (out < 1.0)
    if not (lo_ok and hi_ok):
        lb = "[" if min_inclusive else "("
        rb = "]" if max_inclusive else ")"
        raise ValueError(f"{name} must be in {lb}0, 1{rb}, got {raw!r}.")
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

    eta_ch_ac = _resolve_unit_interval(bess.get("eta_ch_ac"), 0.92, "bess.eta_ch_ac")
    eta_dis_ac = _resolve_unit_interval(bess.get("eta_dis_ac"), 0.92, "bess.eta_dis_ac")
    eta_inv = _resolve_unit_interval(topo.get("shared_inverter_eff"), 0.985, "topology.shared_inverter_eff")
    eta_rect = _resolve_unit_interval(topo.get("shared_inverter_rect_eff"), 0.985, "topology.shared_inverter_rect_eff")
    eta_dcdc_ch = _resolve_unit_interval(topo.get("bess_dcdc_ch_eff"), 0.99, "topology.bess_dcdc_ch_eff")
    eta_dcdc_dis = _resolve_unit_interval(topo.get("bess_dcdc_dis_eff"), 0.99, "topology.bess_dcdc_dis_eff")
    eta_batt_ch = _resolve_unit_interval(bess.get("eta_batt_ch"), 0.94, "bess.eta_batt_ch")
    eta_batt_dis = _resolve_unit_interval(bess.get("eta_batt_dis"), 0.94, "bess.eta_batt_dis")

    eta_out = eta_dis_ac if topo_mode == "AC" else (eta_batt_dis * eta_dcdc_dis * eta_inv)

    soc_min = _resolve_unit_interval(bess.get("soc_min"), 0.10, "bess.soc_min", min_inclusive=True)
    soc_max = _resolve_unit_interval(bess.get("soc_max"), 0.90, "bess.soc_max", min_inclusive=True)
    if not (soc_min < soc_max):
        raise ValueError(f"SOC bounds must satisfy soc_min < soc_max (got {soc_min}, {soc_max}).")
    dod = soc_max - soc_min

    if "energy_mwh" in bess and bess["energy_mwh"] is None:
        raise ValueError("bess.energy_mwh must not be null.")
    e_input = _resolve_nonneg_limit(bess.get("energy_mwh"), 0.0, "bess.energy_mwh")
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

    soc_init = _resolve_unit_interval(bess.get("soc_init"), soc_min, "bess.soc_init", min_inclusive=True)
    if not (soc_min - 1e-9 <= soc_init <= soc_max + 1e-9):
        raise ValueError(f"bess.soc_init={soc_init} outside [{soc_min}, {soc_max}].")
    soc_init_mwh = soc_init * e_rated
    soc_end_mode = str(bess.get("soc_end_mode", "equal")).lower()
    soc_end_target = _resolve_unit_interval(
        bess.get("soc_end_target"), soc_init, "bess.soc_end_target", min_inclusive=True
    )
    if not (soc_min - 1e-9 <= soc_end_target <= soc_max + 1e-9):
        raise ValueError(f"bess.soc_end_target={soc_end_target} outside [{soc_min}, {soc_max}].")
    soc_end_target_mwh = soc_end_target * e_rated

    if "power_mw" in bess and bess["power_mw"] is None:
        raise ValueError("bess.power_mw must not be null.")
    p_nom = _resolve_nonneg_limit(bess.get("power_mw"), 0.0, "bess.power_mw")
    p_ch_nom = _resolve_nonneg_limit(bess.get("power_ch_mw"), p_nom, "bess.power_ch_mw")
    p_dis_nom = _resolve_nonneg_limit(bess.get("power_dis_mw"), p_nom, "bess.power_dis_mw")
    delta_fcr = _resolve_unit_interval(
        bess.get("delta_fcr"), 0.015, "bess.delta_fcr", min_inclusive=True, max_inclusive=False
    )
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
