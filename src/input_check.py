"""Strict input and configuration diagnostic checks for v1.1.3."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.data_loader import TimeSeriesDataset


@dataclass
class CheckReport:
    """Structured diagnostic report for input data and configuration."""

    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def format_text(self) -> str:
        lines = ["=== Input & Config Diagnostic Report (v1.1) ==="]
        for msg in self.info:
            lines.append(f"  [INFO] {msg}")
        for msg in self.warnings:
            lines.append(f"  [WARN] {msg}")
        for msg in self.errors:
            lines.append(f"  [ERROR] {msg}")
        status = "PASS" if self.ok else "FAIL"
        lines.append(
            f"=== Result: {status} ({len(self.errors)} errors, {len(self.warnings)} warnings) ==="
        )
        return "\n".join(lines)


def _check_float(
    mapping: Dict[str, Any],
    key: str,
    full_name: str,
    report: CheckReport,
    *,
    default: Optional[float] = None,
    allow_none: bool = False,
    min_val: Optional[float] = None,
    min_inclusive: bool = True,
    max_val: Optional[float] = None,
    max_inclusive: bool = True,
) -> Optional[float]:
    """Validate a numeric config field strictly (rejects bool, non-numeric, NaN, inf, and out-of-range)."""
    if key not in mapping:
        raw = default
    else:
        raw = mapping[key]

    if raw is None:
        if allow_none:
            return default
        report.errors.append(f"{full_name} must be a finite number, got null.")
        return None

    if isinstance(raw, bool):
        report.errors.append(f"{full_name} must be numeric (not bool), got {raw!r}.")
        return None

    try:
        val = float(raw)
    except (TypeError, ValueError):
        report.errors.append(f"{full_name} must be numeric, got {raw!r}.")
        return None

    if not np.isfinite(val):
        report.errors.append(f"{full_name} must be finite, got {raw!r}.")
        return None

    if min_val is not None:
        if min_inclusive and val < min_val:
            report.errors.append(f"{full_name} must be >= {min_val}, got {val}.")
            return None
        if not min_inclusive and val <= min_val:
            report.errors.append(f"{full_name} must be > {min_val}, got {val}.")
            return None

    if max_val is not None:
        if max_inclusive and val > max_val:
            report.errors.append(f"{full_name} must be <= {max_val}, got {val}.")
            return None
        if not max_inclusive and val >= max_val:
            report.errors.append(f"{full_name} must be < {max_val}, got {val}.")
            return None

    return val


def validate_inputs(dataset: TimeSeriesDataset, cfg: Dict[str, Any]) -> CheckReport:
    """Validate time-series integrity, physical bounds, tax mode, and permit consistency."""
    report = CheckReport()
    df = dataset.df
    dt = dataset.dt_hours

    local_dates = dataset.ts_local.date
    unique_dates, date_counts = np.unique(local_dates, return_counts=True)
    report.info.append(
        f"Source: {dataset.source_path} | rows={dataset.n_slots}, dt={dt} h, "
        f"duration={dataset.n_days:.2f} days, local_days({dataset.timezone})={len(unique_dates)} "
        f"(slots/day min={int(date_counts.min())}, max={int(date_counts.max())})"
    )
    if np.isclose(dt, 1.0):
        report.warnings.append(
            "Hourly resolution (dt=1.0 h) is an approximation; 15-min (dt=0.25 h) is required for formal acceptance."
        )
    if dataset.used_legacy_pv_alias:
        report.warnings.append(
            "Input used legacy column 'PV_Avail_MW' mapped to 'PV_DC_Avail_MW'. "
            "Confirm values represent unclipped DC-side PV availability."
        )

    # 1. PV DC availability
    pv = df["PV_DC_Avail_MW"].to_numpy(dtype=float)
    if not np.all(np.isfinite(pv)):
        report.errors.append("PV_DC_Avail_MW contains non-finite values.")
    elif (pv < -1e-9).any():
        report.errors.append(
            f"PV_DC_Avail_MW has {int((pv < -1e-9).sum())} negative values (min={pv.min():.4f} MW)."
        )

    # 2. Wholesale price checks (negative prices are valid and expected in Spain)
    price = df["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    if not np.all(np.isfinite(price)):
        report.errors.append("DA_Price_EUR_MWh contains non-finite values.")
    else:
        n_neg = int((price < 0.0).sum())
        report.info.append(
            f"DA_Price_EUR_MWh: min={price.min():.2f}, median={np.median(price):.2f}, "
            f"max={price.max():.2f} EUR/MWh | negative slots={n_neg} ({n_neg/len(price)*100:.1f}%)"
        )
        if price.min() < -500 or price.max() > 4000:
            report.warnings.append(
                f"DA_Price_EUR_MWh has extreme values [{price.min():.2f}, {price.max():.2f}]; "
                "verify units are EUR/MWh."
            )

    # 3. Topology & permit checks
    topo = cfg.get("topology") or {}
    topo_mode = str(topo.get("mode", "AC")).upper()
    if topo_mode not in {"AC", "DC"}:
        report.errors.append(f"topology.mode must be 'AC' or 'DC', got '{topo_mode}'.")

    poi_gen = _check_float(
        topo, "poi_gen_limit_mw", "topology.poi_gen_limit_mw", report,
        default=0.0, min_val=0.0, min_inclusive=False,
    )

    for lim_key in [
        "pv_inverter_ac_limit_mw",
        "shared_inverter_export_mw",
        "shared_inverter_rect_mw",
    ]:
        _check_float(
            topo, lim_key, f"topology.{lim_key}", report,
            default=None, allow_none=True, min_val=0.0,
        )

    orig = cfg.get("original_plant") or {}
    for orig_key in ["pv_inverter_ac_limit_mw", "poi_gen_limit_mw"]:
        _check_float(
            orig, orig_key, f"original_plant.{orig_key}", report,
            default=None, allow_none=True, min_val=0.0,
        )
    _check_float(
        orig, "pv_inverter_eff", "original_plant.pv_inverter_eff", report,
        default=None, allow_none=True, min_val=0.0, min_inclusive=False, max_val=1.0,
    )

    for eff_key in [
        "pv_inverter_eff",
        "shared_inverter_eff",
        "shared_inverter_rect_eff",
        "bess_dcdc_ch_eff",
        "bess_dcdc_dis_eff",
    ]:
        _check_float(
            topo, eff_key, f"topology.{eff_key}", report,
            default=1.0, min_val=0.0, min_inclusive=False, max_val=1.0,
        )

    if dataset.has_poi_gen_col:
        gen_lim = df["POI_Gen_Limit_MW"].to_numpy(dtype=float)
        if not np.all(np.isfinite(gen_lim)):
            report.errors.append("POI_Gen_Limit_MW contains non-finite values.")
        elif (gen_lim < -1e-9).any():
            report.errors.append("POI_Gen_Limit_MW has negative values.")
        elif poi_gen is not None:
            over_gen = int((gen_lim > poi_gen + 1e-9).sum())
            if over_gen > 0:
                report.warnings.append(
                    f"POI_Gen_Limit_MW exceeds permit poi_gen_limit_mw ({poi_gen:.3f} MW) in {over_gen} slots; "
                    "will be truncated to permit limit."
                )

    # 4. Charge mode & demand permit checks
    chg_cfg = cfg.get("charge_mode") or {}
    chg_mode = str(chg_cfg.get("mode", "pv_only")).lower()
    if chg_mode not in {"pv_only", "grid_allowed"}:
        report.errors.append(f"charge_mode.mode must be 'pv_only' or 'grid_allowed', got '{chg_mode}'.")

    dem_permit = _check_float(
        chg_cfg, "poi_dem_permit_mw", "charge_mode.poi_dem_permit_mw", report,
        default=0.0, min_val=0.0,
    )
    _check_float(
        chg_cfg, "poi_dem_default_mw", "charge_mode.poi_dem_default_mw", report,
        default=None, allow_none=True, min_val=0.0,
    )
    if chg_mode == "grid_allowed" and dem_permit is not None and dem_permit <= 0:
        report.warnings.append(
            "charge_mode is 'grid_allowed' but poi_dem_permit_mw == 0; grid charging is effectively disabled."
        )

    if dataset.has_poi_dem_col:
        dem_col = df["POI_Dem_Limit_MW"].to_numpy(dtype=float)
        if not np.all(np.isfinite(dem_col)):
            report.errors.append("POI_Dem_Limit_MW contains non-finite values.")
        elif (dem_col < -1e-9).any():
            report.errors.append("POI_Dem_Limit_MW has negative values.")
        elif chg_mode == "pv_only" and (dem_col > 1e-9).any():
            report.warnings.append(
                "POI_Dem_Limit_MW has positive values while charge_mode='pv_only'; "
                "grid charging remains strictly forced to 0."
            )
        elif chg_mode == "grid_allowed" and dem_permit is not None:
            over_dem = int((dem_col > dem_permit + 1e-9).sum())
            if over_dem > 0:
                report.warnings.append(
                    f"POI_Dem_Limit_MW exceeds permit poi_dem_permit_mw ({dem_permit:.3f} MW) in {over_dem} slots; "
                    "will be truncated to permit limit."
                )

    # 5. BESS parameters
    bess = cfg.get("bess") or {}
    _check_float(bess, "energy_mwh", "bess.energy_mwh", report, default=0.0, min_val=0.0)
    _check_float(bess, "power_mw", "bess.power_mw", report, default=0.0, min_val=0.0)
    _check_float(bess, "power_ch_mw", "bess.power_ch_mw", report, default=None, allow_none=True, min_val=0.0)
    _check_float(bess, "power_dis_mw", "bess.power_dis_mw", report, default=None, allow_none=True, min_val=0.0)
    _check_float(bess, "deg_cost_eur_mwh", "bess.deg_cost_eur_mwh", report, default=0.0, min_val=0.0)
    _check_float(
        bess, "max_daily_cycles", "bess.max_daily_cycles", report,
        default=None, allow_none=True, min_val=0.0,
    )

    e_basis = str(bess.get("energy_basis", "rated_cell_dc")).lower()
    if e_basis not in {"rated_cell_dc", "usable_cell_dc", "deliverable_ac"}:
        report.errors.append(f"Invalid bess.energy_basis='{e_basis}'.")

    p_basis = str(bess.get("power_basis", "pcs_ac")).lower()
    if p_basis not in {"pcs_ac", "bus_dc", "battery_dc"}:
        report.errors.append(f"Invalid bess.power_basis='{p_basis}'.")
    if topo_mode == "AC" and p_basis != "pcs_ac":
        report.errors.append(f"AC topology requires bess.power_basis='pcs_ac', got '{p_basis}'.")

    soc_min = _check_float(bess, "soc_min", "bess.soc_min", report, default=0.1, min_val=0.0, max_val=1.0)
    soc_max = _check_float(bess, "soc_max", "bess.soc_max", report, default=0.9, min_val=0.0, max_val=1.0)
    soc_bounds_valid = soc_min is not None and soc_max is not None and soc_min < soc_max
    if soc_min is not None and soc_max is not None and not (soc_min < soc_max):
        report.errors.append(f"SOC bounds must satisfy 0 <= soc_min < soc_max <= 1 (got {soc_min}, {soc_max}).")

    soc_init = _check_float(
        bess, "soc_init", "bess.soc_init", report,
        default=soc_min, allow_none=True, min_val=0.0, max_val=1.0,
    )
    if soc_bounds_valid and soc_init is not None:
        if not (soc_min - 1e-9 <= soc_init <= soc_max + 1e-9):
            report.errors.append(f"bess.soc_init={soc_init} outside [{soc_min}, {soc_max}].")

    soc_end_mode = str(bess.get("soc_end_mode", "equal")).lower()
    if soc_end_mode not in {"equal", "free", "min"}:
        report.errors.append(f"Invalid bess.soc_end_mode='{soc_end_mode}'.")

    soc_end_target = _check_float(
        bess, "soc_end_target", "bess.soc_end_target", report,
        default=soc_init, allow_none=True, min_val=0.0, max_val=1.0,
    )
    if soc_bounds_valid and soc_end_target is not None:
        if not (soc_min - 1e-9 <= soc_end_target <= soc_max + 1e-9):
            report.errors.append(f"bess.soc_end_target={soc_end_target} outside [{soc_min}, {soc_max}].")

    for eff_key in ["eta_ch_ac", "eta_dis_ac", "eta_batt_ch", "eta_batt_dis"]:
        _check_float(
            bess, eff_key, f"bess.{eff_key}", report,
            default=0.92, min_val=0.0, min_inclusive=False, max_val=1.0,
        )

    _check_float(
        bess, "delta_fcr", "bess.delta_fcr", report,
        default=0.015, min_val=0.0, max_val=1.0, max_inclusive=False,
    )

    cyc_side = str(bess.get("cycle_side", "cell_dc")).lower()
    cyc_basis = str(bess.get("cycle_basis", "usable")).lower()
    if cyc_side not in {"cell_dc", "ac_export"}:
        report.errors.append(f"Invalid bess.cycle_side='{cyc_side}'.")
    if cyc_basis not in {"rated", "usable"}:
        report.errors.append(f"Invalid bess.cycle_basis='{cyc_basis}'.")

    # 6. Market fees & IVPEE tax mode checks
    market = cfg.get("market") or {}
    for fee_key, fee_default in [
        ("sell_market_fee_eur_mwh", 0.03),
        ("buy_market_fee_eur_mwh", 0.03),
        ("gen_access_toll_eur_mwh", 0.50),
        ("grid_charge_tariff_eur_mwh", 0.0),
    ]:
        _check_float(market, fee_key, f"market.{fee_key}", report, default=fee_default, min_val=0.0)

    ivpee_mode = str(market.get("ivpee_mode", "reference_year")).lower()
    if ivpee_mode not in {"calendar", "reference_year", "fixed"}:
        report.errors.append(f"Invalid market.ivpee_mode='{ivpee_mode}'.")
    elif ivpee_mode == "calendar":
        min_yr = int(dataset.ts_local.year.min())
        if min_yr < 2026:
            report.errors.append(
                f"market.ivpee_mode='calendar' encountered timestamp year {min_yr} (< 2026). "
                "Pre-2026 tax rates are not built-in; switch to ivpee_mode='reference_year' (e.g. 2026) or 'fixed'."
            )
    elif ivpee_mode == "reference_year":
        ref_yr = market.get("reference_year")
        if ref_yr is None or isinstance(ref_yr, bool) or not isinstance(ref_yr, int) or ref_yr < 2026:
            report.errors.append(f"market.reference_year must be an integer >= 2026, got {ref_yr!r}.")
    elif ivpee_mode == "fixed":
        _check_float(
            market, "fixed_ivpee_rate", "market.fixed_ivpee_rate", report,
            default=None, allow_none=False, min_val=0.0, max_val=1.0, max_inclusive=False,
        )

    # 7. Solver checks
    solver = cfg.get("solver") or {}
    solve_mode = str(solver.get("solve_mode", "rolling_2d")).lower()
    if solve_mode not in {"rolling_2d", "full"}:
        report.errors.append(f"solver.solve_mode must be 'rolling_2d' or 'full', got '{solve_mode}'.")
    wt_pol = str(solver.get("window_terminal_policy", "free")).lower()
    if wt_pol not in {"free", "salvage_value", "target_soc"}:
        report.errors.append(f"Invalid solver.window_terminal_policy='{wt_pol}'.")

    _check_float(solver, "mip_gap", "solver.mip_gap", report, default=0.001, min_val=0.0)
    _check_float(
        solver, "time_limit_sec", "solver.time_limit_sec", report,
        default=180.0, min_val=0.0, min_inclusive=False,
    )
    _check_float(
        solver, "terminal_salvage_eur_mwh", "solver.terminal_salvage_eur_mwh", report,
        default=0.0,
    )
    term_tgt = _check_float(
        solver, "terminal_target_soc", "solver.terminal_target_soc", report,
        default=None, allow_none=True, min_val=0.0, max_val=1.0,
    )
    if wt_pol == "target_soc" and soc_bounds_valid and term_tgt is not None:
        if not (soc_min - 1e-9 <= term_tgt <= soc_max + 1e-9):
            report.errors.append(f"solver.terminal_target_soc={term_tgt} outside [{soc_min}, {soc_max}].")

    win_days = solver.get("window_days", 2)
    step_days = solver.get("step_days", 1)
    if isinstance(win_days, bool) or not isinstance(win_days, int) or win_days < 1:
        report.errors.append(f"solver.window_days must be a positive integer, got {win_days!r}.")
    if isinstance(step_days, bool) or not isinstance(step_days, int) or step_days < 1:
        report.errors.append(f"solver.step_days must be a positive integer, got {step_days!r}.")
    if (
        isinstance(win_days, int)
        and isinstance(step_days, int)
        and not isinstance(win_days, bool)
        and not isinstance(step_days, bool)
        and step_days > win_days
    ):
        report.errors.append(f"solver.step_days ({step_days}) must be <= solver.window_days ({win_days}).")

    if not bool(solver.get("enforce_mutex", True)):
        report.warnings.append(
            "solver.enforce_mutex is False; formal acceptance requires enforce_mutex=True."
        )

    return report
