"""Data loading, timezone normalization (UTC + Europe/Madrid), and config utilities for v1.1."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import yaml


REQUIRED_COLUMNS = [
    "Timestamp",
    "PV_DC_Avail_MW",
    "DA_Price_EUR_MWh",
]

OPTIONAL_COLUMNS = [
    "POI_Gen_Limit_MW",
    "POI_Dem_Limit_MW",
    "Curtail_Grid_Flag",
]

COLUMN_ALIASES = {
    "timestamp": "Timestamp",
    "time": "Timestamp",
    "datetime": "Timestamp",
    "timestamp_utc": "Timestamp",
    "pv_dc_avail_mw": "PV_DC_Avail_MW",
    "pv_avail_mw": "PV_DC_Avail_MW",  # Legacy alias; validated as DC unclipped source
    "da_price_eur_mwh": "DA_Price_EUR_MWh",
    "omie_price_eur_mwh": "DA_Price_EUR_MWh",
    "grid_price_eur_mwh": "DA_Price_EUR_MWh",
    "poi_gen_limit_mw": "POI_Gen_Limit_MW",
    "poi_dem_limit_mw": "POI_Dem_Limit_MW",
    "curtail_grid_flag": "Curtail_Grid_Flag",
}


class DataValidationError(ValueError):
    """Raised when input time-series data fails structural, timezone, or numerical validation."""


@dataclass
class TimeSeriesDataset:
    """Normalized time-series input with both UTC and local Europe/Madrid axes."""

    df: pd.DataFrame
    ts_utc: pd.DatetimeIndex
    ts_local: pd.DatetimeIndex
    timezone: str
    dt_hours: float
    n_slots: int
    n_days: float
    has_poi_gen_col: bool
    has_poi_dem_col: bool
    has_curtail_flag_col: bool
    used_legacy_pv_alias: bool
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


def _normalize_columns(df: pd.DataFrame, confirm_legacy_pv_dc: bool = False) -> tuple[pd.DataFrame, bool]:
    rename_map: Dict[str, str] = {}
    used_legacy_pv = False
    clean_cols = [str(c).strip() for c in df.columns]
    has_explicit_dc = "PV_DC_Avail_MW" in clean_cols or any(
        c.lower().replace(" ", "_") == "pv_dc_avail_mw" for c in clean_cols
    )
    for col in df.columns:
        clean = str(col).strip()
        lower = clean.lower().replace(" ", "_")
        if clean in REQUIRED_COLUMNS or clean in OPTIONAL_COLUMNS:
            rename_map[col] = clean
        elif lower in COLUMN_ALIASES:
            target = COLUMN_ALIASES[lower]
            if lower == "pv_avail_mw":
                if not has_explicit_dc and not confirm_legacy_pv_dc:
                    raise DataValidationError(
                        "Input uses legacy column 'PV_Avail_MW' without explicit confirmation that it "
                        "represents unclipped DC PV availability. Rename column to 'PV_DC_Avail_MW', "
                        "or pass --confirm-legacy-pv-dc (or project.confirm_legacy_pv_dc: true) after verifying."
                    )
                if not has_explicit_dc:
                    used_legacy_pv = True
                    rename_map[col] = target
                else:
                    rename_map[col] = clean
            else:
                rename_map[col] = target
        else:
            rename_map[col] = clean
    return df.rename(columns=rename_map), used_legacy_pv


def _parse_timestamps_to_utc_and_local(
    raw_ts: pd.Series,
    timezone: str = "Europe/Madrid",
    naive_tz: str = "UTC",
) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Parse timestamps strictly into UTC and local timezone.

    Supports:
    - ISO timestamps with explicit Z or +01:00 / +02:00 offset (preferred for DST disambiguation).
    - Timezone-naive timestamps interpreted as `naive_tz` (default UTC; if local naive with ambiguous
      DST fallback duplicates, raises DataValidationError).
    """
    if isinstance(raw_ts.dtype, pd.DatetimeTZDtype):
        ts_utc = pd.DatetimeIndex(raw_ts).tz_convert("UTC")
        return ts_utc, ts_utc.tz_convert(timezone)

    # Try parsing as tz-aware UTC first (handles mixed +01:00 / +02:00 offsets cleanly)
    str_vals = raw_ts.astype(str).str.strip()
    has_tz_info = str_vals.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)

    if has_tz_info.all():
        parsed = pd.to_datetime(raw_ts, utc=True, errors="coerce")
        if parsed.isna().any():
            bad_rows = (np.flatnonzero(parsed.isna().to_numpy()) + 2).tolist()[:5]
            raise DataValidationError(
                f"Found {int(parsed.isna().sum())} invalid tz-aware Timestamp cells (rows: {bad_rows})."
            )
        ts_utc = pd.DatetimeIndex(parsed)
        return ts_utc, ts_utc.tz_convert(timezone)

    if has_tz_info.any():
        raise DataValidationError(
            "Timestamp column mixes timezone-aware and timezone-naive values. "
            "Use consistent UTC/offset ISO-8601 timestamps."
        )

    # All naive
    parsed = pd.to_datetime(raw_ts, errors="coerce")
    if parsed.isna().any():
        bad_rows = (np.flatnonzero(parsed.isna().to_numpy()) + 2).tolist()[:5]
        raise DataValidationError(
            f"Found {int(parsed.isna().sum())} invalid/blank Timestamp cells (rows: {bad_rows})."
        )
    idx = pd.DatetimeIndex(parsed)
    try:
        localized = idx.tz_localize(naive_tz, ambiguous="raise", nonexistent="raise")
    except Exception as exc:
        raise DataValidationError(
            f"Cannot disambiguate naive timestamps in timezone '{naive_tz}': {exc}. "
            "Provide explicit UTC ('Z') or offset ('+01:00'/' +02:00') timestamps."
        ) from exc
    ts_utc = localized.tz_convert("UTC")
    return ts_utc, ts_utc.tz_convert(timezone)


def _infer_and_verify_dt(ts_utc: pd.DatetimeIndex, dt_override: Optional[float]) -> float:
    """Infer dt_hours from UTC intervals and verify strict monotonicity & continuity."""
    if len(ts_utc) < 2:
        dt = float(dt_override) if dt_override is not None else 0.25
        if not np.isfinite(dt) or (not np.isclose(dt, 0.25) and not np.isclose(dt, 1.0)):
            raise DataValidationError(
                f"Unsupported timestep dt_hours={dt}. v1.1 supports 0.25 h (15-min) or 1.0 h (hourly)."
            )
        return 0.25 if np.isclose(dt, 0.25) else 1.0

    # Use total_seconds() so ns / us / ms / s DatetimeIndex precisions all work identically
    diffs_sec = ts_utc.to_series().diff().iloc[1:].dt.total_seconds().to_numpy(dtype=float)
    if np.any(diffs_sec <= 0):
        bad_idx = np.flatnonzero(diffs_sec <= 0)
        rows = (bad_idx + 3).tolist()[:5]
        raise DataValidationError(
            f"UTC timestamps are not strictly increasing (duplicates or out-of-order at rows: {rows})."
        )

    unique_diffs, counts = np.unique(np.round(diffs_sec, 3), return_counts=True)
    dominant_sec = float(unique_diffs[np.argmax(counts)])
    dt = float(dt_override) if dt_override is not None else round(dominant_sec / 3600.0, 6)

    if not np.isfinite(dt) or (not np.isclose(dt, 0.25) and not np.isclose(dt, 1.0)):
        raise DataValidationError(
            f"Unsupported timestep dt_hours={dt}. v1.1 supports 0.25 h (15-min) or 1.0 h (hourly)."
        )
    dt = 0.25 if np.isclose(dt, 0.25) else 1.0
    expected_sec = dt * 3600.0

    # Strict UTC continuity: any gap or irregular interval is a hard error!
    bad_gap = np.abs(diffs_sec - expected_sec) > 1e-3
    if np.any(bad_gap):
        gap_idx = np.flatnonzero(bad_gap)
        rows = (gap_idx + 3).tolist()[:5]
        raise DataValidationError(
            f"Detected {int(np.sum(bad_gap))} UTC continuity gaps/irregular intervals "
            f"(expected {expected_sec:.0f}s; first rows: {rows})."
        )
    return dt


def _parse_numeric_strict(df: pd.DataFrame, col: str) -> np.ndarray:
    num = pd.to_numeric(df[col], errors="coerce")
    arr = num.to_numpy(dtype=float)
    bad = np.isnan(arr) | np.isinf(arr)
    if np.any(bad):
        bad_rows = (np.flatnonzero(bad) + 2).tolist()[:5]
        raise DataValidationError(
            f"Column '{col}' has {int(np.sum(bad))} blank, non-numeric, or non-finite cells (rows: {bad_rows})."
        )
    return arr


def load_timeseries(
    file_path: str | Path,
    sheet_name: str | int = 0,
    dt_hours_override: Optional[float] = None,
    timezone: str = "Europe/Madrid",
    naive_tz: str = "UTC",
    confirm_legacy_pv_dc: bool = False,
) -> TimeSeriesDataset:
    """Load CSV or Excel time-series file with strict UTC continuity and local trading-day axis."""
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

    df, used_legacy_pv = _normalize_columns(df, confirm_legacy_pv_dc=confirm_legacy_pv_dc)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(
            f"Missing required columns: {missing}. "
            f"Required: {REQUIRED_COLUMNS}. Found: {list(df.columns)}"
        )

    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise DataValidationError("Input dataset has 0 valid rows.")

    ts_utc, ts_local = _parse_timestamps_to_utc_and_local(
        df["Timestamp"], timezone=timezone, naive_tz=naive_tz
    )
    dt_hours = _infer_and_verify_dt(ts_utc, dt_hours_override)

    df = df.copy()
    df["Timestamp_UTC"] = ts_utc
    df["Timestamp_Local"] = ts_local
    df["Local_Date"] = ts_local.date
    df["PV_DC_Avail_MW"] = _parse_numeric_strict(df, "PV_DC_Avail_MW")
    df["DA_Price_EUR_MWh"] = _parse_numeric_strict(df, "DA_Price_EUR_MWh")

    has_poi_gen = "POI_Gen_Limit_MW" in df.columns
    if has_poi_gen:
        df["POI_Gen_Limit_MW"] = _parse_numeric_strict(df, "POI_Gen_Limit_MW")

    has_poi_dem = "POI_Dem_Limit_MW" in df.columns
    if has_poi_dem:
        df["POI_Dem_Limit_MW"] = _parse_numeric_strict(df, "POI_Dem_Limit_MW")

    has_curt_flag = "Curtail_Grid_Flag" in df.columns
    if has_curt_flag:
        flag_arr = _parse_numeric_strict(df, "Curtail_Grid_Flag")
        if not np.all(np.isin(flag_arr, [0.0, 1.0])):
            raise DataValidationError("Column 'Curtail_Grid_Flag' must contain only 0 or 1.")
        df["Curtail_Grid_Flag"] = flag_arr.astype(int)

    n_slots = len(df)
    n_days = float(n_slots * dt_hours / 24.0)

    return TimeSeriesDataset(
        df=df,
        ts_utc=ts_utc,
        ts_local=ts_local,
        timezone=timezone,
        dt_hours=dt_hours,
        n_slots=n_slots,
        n_days=n_days,
        has_poi_gen_col=has_poi_gen,
        has_poi_dem_col=has_poi_dem,
        has_curtail_flag_col=has_curt_flag,
        used_legacy_pv_alias=used_legacy_pv,
        source_path=str(path),
    )
