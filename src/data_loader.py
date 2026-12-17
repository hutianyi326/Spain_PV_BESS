"""Data loading and configuration utilities for Spain Utility-Scale PV + BESS MILP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import yaml


REQUIRED_COLUMNS = [
    "Timestamp",
    "PV_Avail_MW",
    "DA_Price_EUR_MWh",
]

OPTIONAL_COLUMNS = [
    "POI_Dem_Limit_MW",
    "Curtail_Grid_Flag",
]

COLUMN_ALIASES = {
    "timestamp": "Timestamp",
    "time": "Timestamp",
    "datetime": "Timestamp",
    "pv_avail_mw": "PV_Avail_MW",
    "pv_mw": "PV_Avail_MW",
    "pv_dc_avail_mw": "PV_Avail_MW",
    "pv_ac_avail_mw": "PV_Avail_MW",
    "da_price_eur_mwh": "DA_Price_EUR_MWh",
    "omie_price_eur_mwh": "DA_Price_EUR_MWh",
    "grid_price_eur_mwh": "DA_Price_EUR_MWh",
    "poi_dem_limit_mw": "POI_Dem_Limit_MW",
    "curtail_grid_flag": "Curtail_Grid_Flag",
}


class DataValidationError(ValueError):
    """Raised when input time-series data fails structural or numerical validation."""


@dataclass
class TimeSeriesDataset:
    """Normalized time-series input for the MILP solver."""

    df: pd.DataFrame
    dt_hours: float
    slots_per_day: int
    n_slots: int
    n_days: float
    has_poi_dem_col: bool
    has_curtail_flag_col: bool
    source_path: str


def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def deep_merge_config(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively merge override dictionary into base dictionary."""
    result = dict(base)
    if not override:
        return result
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge_config(result[k], v)
        elif v is not None:
            result[k] = v
    return result


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: Dict[str, str] = {}
    for col in df.columns:
        clean = str(col).strip()
        lower = clean.lower().replace(" ", "_")
        if clean in REQUIRED_COLUMNS or clean in OPTIONAL_COLUMNS:
            rename_map[col] = clean
        elif lower in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[lower]
        else:
            rename_map[col] = clean
    return df.rename(columns=rename_map)


def _infer_dt_hours(timestamps: pd.Series) -> tuple[float, int]:
    """Infer timestep duration (hours) and slots_per_day from sorted timestamps."""
    if len(timestamps) < 2:
        return 1.0, 24
    diffs_sec = timestamps.diff().dropna().dt.total_seconds()
    positive_diffs = diffs_sec[diffs_sec > 0]
    if positive_diffs.empty:
        raise DataValidationError("Timestamps do not advance; all intervals are <= 0.")
    median_sec = float(positive_diffs.median())
    dt_hours = round(median_sec / 3600.0, 6)
    if dt_hours <= 0:
        raise DataValidationError(f"Invalid inferred dt_hours={dt_hours}")
    slots_per_day = int(round(24.0 / dt_hours))
    if slots_per_day <= 0:
        slots_per_day = 24
    return dt_hours, slots_per_day


def load_timeseries(
    file_path: str | Path,
    sheet_name: str | int = 0,
    dt_hours_override: Optional[float] = None,
) -> TimeSeriesDataset:
    """Load CSV or Excel time-series file and normalize required/optional columns."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Input data file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, encoding="utf-8-sig")
    elif suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=sheet_name)
    else:
        raise DataValidationError(f"Unsupported file format '{suffix}'. Use .csv or .xlsx.")

    df = _normalize_columns(df)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"Missing required columns: {missing}. "
            f"Required: {REQUIRED_COLUMNS}. Found: {list(df.columns)}"
        )

    # Drop completely empty trailing rows
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise DataValidationError("Input dataset has 0 valid rows.")

    # Parse timestamps
    ts = pd.to_datetime(df["Timestamp"], errors="coerce")
    bad_ts = ts.isna()
    if bad_ts.any():
        bad_rows = (np.flatnonzero(bad_ts.to_numpy()) + 2).tolist()[:5]
        raise DataValidationError(
            f"Found {int(bad_ts.sum())} invalid/blank Timestamp cells (rows: {bad_rows})."
        )
    df["Timestamp"] = ts

    # Convert required numeric columns strictly (no silent zero-fill)
    for col in ["PV_Avail_MW", "DA_Price_EUR_MWh"]:
        raw_col = df[col]
        num_col = pd.to_numeric(raw_col, errors="coerce")
        bad = num_col.isna()
        if bad.any():
            bad_rows = (np.flatnonzero(bad.to_numpy()) + 2).tolist()[:5]
            raise DataValidationError(
                f"Column '{col}' has {int(bad.sum())} blank or non-numeric cells (rows: {bad_rows})."
            )
        df[col] = num_col.astype(float)

    has_poi_dem = "POI_Dem_Limit_MW" in df.columns
    if has_poi_dem:
        num_dem = pd.to_numeric(df["POI_Dem_Limit_MW"], errors="coerce")
        if num_dem.isna().any():
            bad_rows = (np.flatnonzero(num_dem.isna().to_numpy()) + 2).tolist()[:5]
            raise DataValidationError(
                f"Column 'POI_Dem_Limit_MW' has {int(num_dem.isna().sum())} blank/non-numeric cells (rows: {bad_rows})."
            )
        df["POI_Dem_Limit_MW"] = num_dem.astype(float)

    has_curt_flag = "Curtail_Grid_Flag" in df.columns
    if has_curt_flag:
        num_flag = pd.to_numeric(df["Curtail_Grid_Flag"], errors="coerce")
        if num_flag.isna().any():
            bad_rows = (np.flatnonzero(num_flag.isna().to_numpy()) + 2).tolist()[:5]
            raise DataValidationError(
                f"Column 'Curtail_Grid_Flag' has {int(num_flag.isna().sum())} blank/non-numeric cells (rows: {bad_rows})."
            )
        df["Curtail_Grid_Flag"] = (num_flag.astype(float) > 0.5).astype(int)

    # Sort check (do not silently reorder if out-of-order; flag in validator, but compute dt safely)
    inferred_dt, slots_per_day = _infer_dt_hours(df["Timestamp"])
    dt_hours = float(dt_hours_override) if dt_hours_override is not None else inferred_dt
    if dt_hours <= 0:
        raise DataValidationError(f"dt_hours must be positive, got {dt_hours}")
    slots_per_day = int(round(24.0 / dt_hours))

    n_slots = len(df)
    n_days = float(n_slots * dt_hours / 24.0)

    return TimeSeriesDataset(
        df=df,
        dt_hours=dt_hours,
        slots_per_day=slots_per_day,
        n_slots=n_slots,
        n_days=n_days,
        has_poi_dem_col=has_poi_dem,
        has_curtail_flag_col=has_curt_flag,
        source_path=str(path),
    )
