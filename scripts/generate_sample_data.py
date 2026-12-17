"""Generate a realistic synthetic 15-minute Spanish PV (DC unclipped) + OMIE sample dataset (v1.1)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_csv(
    out_path: str | Path,
    start_local: str = "2026-04-01 00:00:00",
    days: int = 7,
    seed: int = 42,
    pv_dc_peak_mw: float = 62.0,
    poi_gen_mw: float = 50.0,
    poi_dem_mw: float = 20.0,
) -> Path:
    """Create a 15-min UTC-stamped Spanish spring dataset with DC oversizing, negative prices, and curtailment."""
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start_local, tz="Europe/Madrid").tz_convert("UTC")
    end_ts = (pd.Timestamp(start_local, tz="Europe/Madrid") + pd.Timedelta(days=days)).tz_convert("UTC")
    ts_utc = pd.date_range(start_ts, end_ts, freq="15min", inclusive="left")
    ts_local = ts_utc.tz_convert("Europe/Madrid")
    n_slots = len(ts_utc)

    hours = (ts_local.hour + ts_local.minute / 60.0).to_numpy(dtype=float)
    unique_dates = list(pd.unique(ts_local.date))
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    day_idx = np.array([date_to_idx[d] for d in ts_local.date], dtype=int)

    # Unclipped DC-side PV availability (shared by AC, DC, and R0 original plant)
    cloud_factor = np.where(day_idx == 3, 0.55, 1.0)
    solar_bell = np.maximum(0.0, np.sin((hours - 6.5) / 13.0 * np.pi)) ** 1.35
    pv_dc_mw = np.round(
        pv_dc_peak_mw * solar_bell * cloud_factor * (1.0 + rng.normal(0.0, 0.02, n_slots)), 3
    )
    pv_dc_mw = np.clip(pv_dc_mw, 0.0, pv_dc_peak_mw * 1.05)
    pv_dc_mw[(hours < 6.5) | (hours > 19.5)] = 0.0

    # Spanish spring OMIE duck curve with midday negative prices
    base_price = (
        42.0
        - 48.0 * np.exp(-0.5 * ((hours - 13.5) / 2.2) ** 2)
        + 72.0 * np.exp(-0.5 * ((hours - 20.5) / 1.6) ** 2)
        + 18.0 * np.exp(-0.5 * ((hours - 7.5) / 1.2) ** 2)
    )
    day_shift = np.array([0.0, -4.0, 5.0, 8.0, -6.0, -2.0, 3.0])[day_idx % 7]
    da_price = np.round(base_price + day_shift + rng.normal(0.0, 2.5, n_slots), 2)

    # Time-varying export limit (partial curtailment on Day 3 midday to 35 MW)
    poi_gen_lim = np.where(
        (day_idx == 2) & (hours >= 12.0) & (hours < 14.0),
        round(poi_gen_mw * 0.7, 2),
        poi_gen_mw,
    )

    # CNMC Flexible Access demand limit: restricted during evening peak (19:00-22:00)
    poi_dem_lim = np.where((hours >= 19.0) & (hours < 22.0), round(poi_dem_mw * 0.25, 2), poi_dem_mw)

    # 2-hour mandatory zero-export grid curtailment on Day 2 (13:00-15:00)
    curtail_flag = np.where((day_idx == 1) & (hours >= 13.0) & (hours < 15.0), 1, 0)

    df = pd.DataFrame(
        {
            "Timestamp": ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": pv_dc_mw,
            "DA_Price_EUR_MWh": da_price,
            "POI_Gen_Limit_MW": poi_gen_lim,
            "POI_Dem_Limit_MW": poi_dem_lim,
            "Curtail_Grid_Flag": curtail_flag,
        }
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    return out


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent.parent / "data" / "sample_input_15min.csv"
    saved = generate_sample_csv(default_out, days=7)
    print(f"Generated v1.1 sample dataset: {saved}")
