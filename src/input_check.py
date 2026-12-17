"""Input diagnostic checks inspired by PV_BESS_Reference/src/input_check.py."""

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
        lines = ["=== Input & Config Diagnostic Report ==="]
        for msg in self.info:
            lines.append(f"  [INFO] {msg}")
        for msg in self.warnings:
            lines.append(f"  [WARN] {msg}")
        for msg in self.errors:
            lines.append(f"  [ERROR] {msg}")
        status = "PASS" if self.ok else "FAIL"
        lines.append(f"=== Result: {status} ({len(self.errors)} errors, {len(self.warnings)} warnings) ===")
        return "\n".join(lines)


def validate_inputs(dataset: TimeSeriesDataset, cfg: Dict[str, Any]) -> CheckReport:
    """Validate time-series integrity, physical bounds, and configuration consistency."""
    report = CheckReport()
    df = dataset.df
    dt = dataset.dt_hours

    report.info.append(
        f"Source: {dataset.source_path} | rows={dataset.n_slots}, dt={dt} h "
        f"({dataset.slots_per_day} slots/day), duration={dataset.n_days:.2f} days"
    )

    # 1. Timestamp monotonicity and duplicates
    ts = df["Timestamp"]
    if not ts.is_monotonic_increasing:
        report.errors.append("Timestamp column is not monotonically increasing (out-of-order rows detected).")
    dup_count = int(ts.duplicated().sum())
    if dup_count > 0:
        report.errors.append(f"Timestamp column contains {dup_count} duplicate timestamps.")

    diffs = ts.diff().dropna().dt.total_seconds()
    expected_sec = dt * 3600.0
    gap_mask = (diffs - expected_sec).abs() > 1.0
    n_gaps = int(gap_mask.sum())
    if n_gaps > 0:
        # DST spring-forward in Spain (CET -> CEST) creates 1 gap of 1 hour per year; warn rather than error
        report.warnings.append(
            f"Detected {n_gaps} irregular timestamp intervals (expected {expected_sec:.0f}s; "
            f"may include European DST transitions or missing slots)."
        )

    # 2. PV availability checks
    pv = df["PV_Avail_MW"].to_numpy(dtype=float)
    neg_pv = int((pv < -1e-6).sum())
    if neg_pv > 0:
        report.errors.append(f"PV_Avail_MW has {neg_pv} negative values (min={pv.min():.4f} MW).")
    elif (pv < 0).any():
        report.warnings.append("PV_Avail_MW has tiny negative noise (> -1e-6 MW); will be clipped to 0.")

    # 3. Price checks (real negative prices are expected in Spain!)
    price = df["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    n_neg_price = int((price < 0).sum())
    n_zero_price = int((np.isclose(price, 0.0)).sum())
    report.info.append(
        f"DA_Price_EUR_MWh: min={price.min():.2f}, median={np.median(price):.2f}, "
        f"max={price.max():.2f} EUR/MWh | negative slots={n_neg_price} ({n_neg_price/len(price)*100:.1f}%), "
        f"zero slots={n_zero_price}"
    )
    if price.min() < -500 or price.max() > 4000:
        report.warnings.append(
            f"DA_Price_EUR_MWh has extreme values [{price.min():.2f}, {price.max():.2f}] EUR/MWh; "
            "verify units are EUR/MWh (not EUR/kWh or cents)."
        )

    # 4. Optional flexible demand limit checks
    if dataset.has_poi_dem_col:
        dem = df["POI_Dem_Limit_MW"].to_numpy(dtype=float)
        if (dem < -1e-6).any():
            report.errors.append(f"POI_Dem_Limit_MW has negative values (min={dem.min():.4f} MW).")
        report.info.append(
            f"Flexible demand column detected: min={dem.min():.2f}, max={dem.max():.2f} MW"
        )

    # 5. Config checks
    topo = cfg.get("topology", {})
    topo_mode = str(topo.get("mode", "AC")).upper()
    if topo_mode not in {"AC", "DC"}:
        report.errors.append(f"topology.mode must be 'AC' or 'DC', got '{topo_mode}'.")

    poi_gen = float(topo.get("poi_gen_limit_mw", 0.0))
    if poi_gen <= 0:
        report.errors.append(f"topology.poi_gen_limit_mw must be > 0, got {poi_gen}.")

    inv_ac = topo.get("inverter_ac_limit_mw")
    if topo_mode == "DC":
        inv_ac_val = poi_gen if inv_ac is None else float(inv_ac)
        if inv_ac_val <= 0:
            report.errors.append(f"topology.inverter_ac_limit_mw must be > 0 in DC mode, got {inv_ac_val}.")
        eff_inv = float(topo.get("inverter_eff", 0.985))
        if pv.max() * eff_inv > min(inv_ac_val, poi_gen):
            clipped_slots = int((pv * eff_inv > min(inv_ac_val, poi_gen)).sum())
            report.info.append(
                f"DC coupling clipping detected: max PV_DC={pv.max():.2f} MW, "
                f"{clipped_slots} slots exceed AC export limit ({min(inv_ac_val, poi_gen):.2f} MW) -> clipping recovery active."
            )
    else:
        if pv.max() > poi_gen * 1.001:
            over_slots = int((pv > poi_gen).sum())
            report.info.append(
                f"AC coupling: {over_slots} slots have PV_Avail_MW > POI_gen ({poi_gen:.2f} MW); "
                "excess PV can charge BESS or be curtailed."
            )

    chg_mode = str(cfg.get("charge_mode", {}).get("mode", "pv_only")).lower()
    if chg_mode not in {"pv_only", "grid_allowed"}:
        report.errors.append(f"charge_mode.mode must be 'pv_only' or 'grid_allowed', got '{chg_mode}'.")

    bess = cfg.get("bess", {})
    p_bess = float(bess.get("power_mw", 0.0))
    e_bess = float(bess.get("energy_mwh", 0.0))
    if p_bess < 0 or e_bess < 0:
        report.errors.append("bess.power_mw and bess.energy_mwh must be >= 0.")
    if (p_bess == 0) != (e_bess == 0):
        report.warnings.append("One of bess.power_mw / bess.energy_mwh is 0; BESS will be inactive.")

    soc_min = float(bess.get("soc_min", 0.1))
    soc_max = float(bess.get("soc_max", 0.9))
    soc_init = float(bess.get("soc_init", 0.5))
    soc_end = bess.get("soc_end_min")
    soc_end_val = soc_init if soc_end is None else float(soc_end)
    if not (0.0 <= soc_min <= soc_max <= 1.0):
        report.errors.append(f"Invalid SOC bounds: soc_min={soc_min}, soc_max={soc_max}.")
    if not (soc_min <= soc_init <= soc_max):
        report.errors.append(f"soc_init={soc_init} outside [{soc_min}, {soc_max}].")
    if not (soc_min <= soc_end_val <= soc_max):
        report.errors.append(f"soc_end_min={soc_end_val} outside [{soc_min}, {soc_max}].")

    eta_ch = float(bess.get("eta_ch", 0.92))
    eta_dis = float(bess.get("eta_dis", 0.92))
    if not (0.0 < eta_ch <= 1.0 and 0.0 < eta_dis <= 1.0):
        report.errors.append(f"Invalid efficiencies: eta_ch={eta_ch}, eta_dis={eta_dis}.")

    delta_fcr = float(bess.get("delta_fcr", 0.015))
    if not (0.0 <= delta_fcr < 1.0):
        report.errors.append(f"bess.delta_fcr must be in [0, 1), got {delta_fcr}.")

    market = cfg.get("market", {})
    ivpee = float(market.get("ivpee_rate", 0.07))
    if not (0.0 <= ivpee < 1.0):
        report.errors.append(f"market.ivpee_rate must be in [0, 1), got {ivpee}.")

    return report
