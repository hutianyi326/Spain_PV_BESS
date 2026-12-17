"""Strict input and configuration diagnostic checks for v1.1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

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
        report.warnings.append("Hourly resolution (dt=1.0 h) is an approximation; 15-min (dt=0.25 h) is required for formal acceptance.")
    if dataset.used_legacy_pv_alias:
        report.warnings.append(
            "Input used legacy column 'PV_Avail_MW' mapped to 'PV_DC_Avail_MW'. "
            "Confirm values represent unclipped DC-side PV availability."
        )

    # 1. PV DC availability
    pv = df["PV_DC_Avail_MW"].to_numpy(dtype=float)
    if (pv < -1e-9).any():
        report.errors.append(f"PV_DC_Avail_MW has {int((pv < -1e-9).sum())} negative values (min={pv.min():.4f} MW).")

    # 2. Wholesale price checks (negative prices are valid and expected in Spain)
    price = df["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    n_neg = int((price < 0.0).sum())
    report.info.append(
        f"DA_Price_EUR_MWh: min={price.min():.2f}, median={np.median(price):.2f}, "
        f"max={price.max():.2f} EUR/MWh | negative slots={n_neg} ({n_neg/len(price)*100:.1f}%)"
    )
    if price.min() < -500 or price.max() > 4000:
        report.warnings.append(
            f"DA_Price_EUR_MWh has extreme values [{price.min():.2f}, {price.max():.2f}]; verify units are EUR/MWh."
        )

    # 3. Topology & permit checks
    topo = cfg.get("topology", {})
    topo_mode = str(topo.get("mode", "AC")).upper()
    if topo_mode not in {"AC", "DC"}:
        report.errors.append(f"topology.mode must be 'AC' or 'DC', got '{topo_mode}'.")

    poi_gen = float(topo.get("poi_gen_limit_mw", 0.0))
    if not np.isfinite(poi_gen) or poi_gen <= 0:
        report.errors.append(f"topology.poi_gen_limit_mw must be finite and > 0, got {poi_gen}.")

    for lim_key in [
        "pv_inverter_ac_limit_mw",
        "shared_inverter_export_mw",
        "shared_inverter_rect_mw",
    ]:
        raw_lim = topo.get(lim_key)
        if raw_lim is not None:
            try:
                val_lim = float(raw_lim)
            except (TypeError, ValueError):
                report.errors.append(f"topology.{lim_key} must be numeric, got {raw_lim!r}.")
            else:
                if not np.isfinite(val_lim) or val_lim < 0.0:
                    report.errors.append(f"topology.{lim_key} must be finite and >= 0, got {val_lim}.")

    orig = cfg.get("original_plant") or {}
    for orig_key in ["pv_inverter_ac_limit_mw", "poi_gen_limit_mw"]:
        raw_orig = orig.get(orig_key)
        if raw_orig is not None:
            try:
                val_orig = float(raw_orig)
            except (TypeError, ValueError):
                report.errors.append(f"original_plant.{orig_key} must be numeric, got {raw_orig!r}.")
            else:
                if not np.isfinite(val_orig) or val_orig < 0.0:
                    report.errors.append(f"original_plant.{orig_key} must be finite and >= 0, got {val_orig}.")
    raw_orig_eff = orig.get("pv_inverter_eff")
    if raw_orig_eff is not None:
        try:
            val_orig_eff = float(raw_orig_eff)
        except (TypeError, ValueError):
            report.errors.append(f"original_plant.pv_inverter_eff must be numeric, got {raw_orig_eff!r}.")
        else:
            if not np.isfinite(val_orig_eff) or not (0.0 < val_orig_eff <= 1.0):
                report.errors.append(
                    f"original_plant.pv_inverter_eff must be finite and in (0, 1], got {val_orig_eff}."
                )

    for eff_key in [
        "pv_inverter_eff",
        "shared_inverter_eff",
        "shared_inverter_rect_eff",
        "bess_dcdc_ch_eff",
        "bess_dcdc_dis_eff",
    ]:
        val = float(topo.get(eff_key, 1.0))
        if not np.isfinite(val) or not (0.0 < val <= 1.0):
            report.errors.append(f"topology.{eff_key} must be finite and in (0, 1], got {val}.")

    if dataset.has_poi_gen_col:
        gen_lim = df["POI_Gen_Limit_MW"].to_numpy(dtype=float)
        if (gen_lim < -1e-9).any():
            report.errors.append("POI_Gen_Limit_MW has negative values.")
        over_gen = int((gen_lim > poi_gen + 1e-9).sum())
        if over_gen > 0:
            report.warnings.append(
                f"POI_Gen_Limit_MW exceeds permit poi_gen_limit_mw ({poi_gen:.3f} MW) in {over_gen} slots; "
                "will be truncated to permit limit."
            )

    # 4. Charge mode & demand permit checks
    chg_cfg = cfg.get("charge_mode", {})
    chg_mode = str(chg_cfg.get("mode", "pv_only")).lower()
    if chg_mode not in {"pv_only", "grid_allowed"}:
        report.errors.append(f"charge_mode.mode must be 'pv_only' or 'grid_allowed', got '{chg_mode}'.")

    dem_permit = float(chg_cfg.get("poi_dem_permit_mw", 0.0))
    if dem_permit < 0:
        report.errors.append(f"charge_mode.poi_dem_permit_mw must be >= 0, got {dem_permit}.")
    if chg_mode == "grid_allowed" and dem_permit <= 0:
        report.warnings.append("charge_mode is 'grid_allowed' but poi_dem_permit_mw == 0; grid charging is effectively disabled.")

    if dataset.has_poi_dem_col:
        dem_col = df["POI_Dem_Limit_MW"].to_numpy(dtype=float)
        if (dem_col < -1e-9).any():
            report.errors.append("POI_Dem_Limit_MW has negative values.")
        if chg_mode == "pv_only" and (dem_col > 1e-9).any():
            report.warnings.append(
                "POI_Dem_Limit_MW has positive values while charge_mode='pv_only'; grid charging remains strictly forced to 0."
            )
        elif chg_mode == "grid_allowed":
            over_dem = int((dem_col > dem_permit + 1e-9).sum())
            if over_dem > 0:
                report.warnings.append(
                    f"POI_Dem_Limit_MW exceeds permit poi_dem_permit_mw ({dem_permit:.3f} MW) in {over_dem} slots; "
                    "will be truncated to permit limit."
                )

    # 5. BESS parameters
    bess = cfg.get("bess", {})
    e_in = float(bess.get("energy_mwh", 0.0))
    p_in = float(bess.get("power_mw", 0.0))
    if e_in < 0 or p_in < 0:
        report.errors.append("bess.energy_mwh and bess.power_mw must be >= 0.")

    e_basis = str(bess.get("energy_basis", "rated_cell_dc")).lower()
    if e_basis not in {"rated_cell_dc", "usable_cell_dc", "deliverable_ac"}:
        report.errors.append(f"Invalid bess.energy_basis='{e_basis}'.")

    p_basis = str(bess.get("power_basis", "pcs_ac")).lower()
    if p_basis not in {"pcs_ac", "bus_dc", "battery_dc"}:
        report.errors.append(f"Invalid bess.power_basis='{p_basis}'.")
    if topo_mode == "AC" and p_basis != "pcs_ac":
        report.errors.append(f"AC topology requires bess.power_basis='pcs_ac', got '{p_basis}'.")

    soc_min = float(bess.get("soc_min", 0.1))
    soc_max = float(bess.get("soc_max", 0.9))
    if not (0.0 <= soc_min < soc_max <= 1.0):
        report.errors.append(f"SOC bounds must satisfy 0 <= soc_min < soc_max <= 1 (got {soc_min}, {soc_max}).")
    soc_init = soc_min if bess.get("soc_init") is None else float(bess["soc_init"])
    if not (soc_min - 1e-9 <= soc_init <= soc_max + 1e-9):
        report.errors.append(f"soc_init={soc_init} outside [{soc_min}, {soc_max}].")

    soc_end_mode = str(bess.get("soc_end_mode", "equal")).lower()
    if soc_end_mode not in {"equal", "free", "min"}:
        report.errors.append(f"Invalid bess.soc_end_mode='{soc_end_mode}'.")

    for eff_key in ["eta_ch_ac", "eta_dis_ac", "eta_batt_ch", "eta_batt_dis"]:
        val = float(bess.get(eff_key, 0.92))
        if not (0.0 < val <= 1.0):
            report.errors.append(f"bess.{eff_key} must be in (0, 1], got {val}.")

    delta_fcr = float(bess.get("delta_fcr", 0.015))
    if not (0.0 <= delta_fcr < 1.0):
        report.errors.append(f"bess.delta_fcr must be in [0, 1), got {delta_fcr}.")

    cyc_side = str(bess.get("cycle_side", "cell_dc")).lower()
    cyc_basis = str(bess.get("cycle_basis", "usable")).lower()
    if cyc_side not in {"cell_dc", "ac_export"}:
        report.errors.append(f"Invalid bess.cycle_side='{cyc_side}'.")
    if cyc_basis not in {"rated", "usable"}:
        report.errors.append(f"Invalid bess.cycle_basis='{cyc_basis}'.")

    # 6. IVPEE tax mode checks
    market = cfg.get("market", {})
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
        if ref_yr is None or int(ref_yr) < 2026:
            report.errors.append(f"market.reference_year must be >= 2026, got {ref_yr}.")
    elif ivpee_mode == "fixed":
        fixed_r = market.get("fixed_ivpee_rate")
        if fixed_r is None or not (0.0 <= float(fixed_r) < 1.0):
            report.errors.append(f"market.fixed_ivpee_rate must be in [0, 1), got {fixed_r}.")

    # 7. Solver checks
    solver = cfg.get("solver", {})
    solve_mode = str(solver.get("solve_mode", "rolling_2d")).lower()
    if solve_mode not in {"rolling_2d", "full"}:
        report.errors.append(f"solver.solve_mode must be 'rolling_2d' or 'full', got '{solve_mode}'.")
    wt_pol = str(solver.get("window_terminal_policy", "free")).lower()
    if wt_pol not in {"free", "salvage_value", "target_soc"}:
        report.errors.append(f"Invalid solver.window_terminal_policy='{wt_pol}'.")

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
