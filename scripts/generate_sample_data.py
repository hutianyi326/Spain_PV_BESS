"""Generate a realistic synthetic 15-minute Spanish PV + OMIE sample dataset for testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sample_csv(out_path: str | Path, days: int = 7, seed: int = 42) -> Path:
    """Create a 15-min synthetic Spanish spring dataset with midday clipping & negative OMIE prices."""
    rng = np.random.default_rng(seed)
    n_slots = days * 96
    timestamps = pd.date_range("2026-04-01 00:00:00", periods=n_slots, freq="15min")

    hours = (timestamps.hour + timestamps.minute / 60.0).to_numpy(dtype=float)
    day_idx = np.arange(n_slots) // 96

    # Synthetic PV profile with DC oversizing up to ~62 MW (against 50 MW POI/inverter)
    # Day 4 is cloudy to exercise grid-charging arbitrage
    cloud_factor = np.where(day_idx == 3, 0.55, 1.0)
    solar_bell = np.maximum(0.0, np.sin((hours - 6.5) / 13.0 * np.pi)) ** 1.35
    pv_avail_mw = np.round(62.0 * solar_bell * cloud_factor * (1.0 + rng.normal(0.0, 0.02, n_slots)), 3)
    pv_avail_mw = np.clip(pv_avail_mw, 0.0, 65.0)
    pv_avail_mw[(hours < 6.5) | (hours > 19.5)] = 0.0

    # Synthetic Spanish OMIE spring duck curve:
    # Night: ~35-50 EUR/MWh; Midday solar trough: -5 to +5 EUR/MWh; Evening peak (19-22h): 90-130 EUR/MWh
    base_price = (
        42.0
        - 48.0 * np.exp(-0.5 * ((hours - 13.5) / 2.2) ** 2)
        + 72.0 * np.exp(-0.5 * ((hours - 20.5) / 1.6) ** 2)
        + 18.0 * np.exp(-0.5 * ((hours - 7.5) / 1.2) ** 2)
    )
    day_shift = np.array([0.0, -4.0, 5.0, 8.0, -6.0, -2.0, 3.0])[day_idx % 7]
    da_price = np.round(base_price + day_shift + rng.normal(0.0, 2.5, n_slots), 2)

    # CNMC Flexible Access demand limit: 20 MW normally, restricted to 5 MW during evening peak (19:00-22:00)
    poi_dem_limit = np.where((hours >= 19.0) & (hours < 22.0), 5.0, 20.0)

    # One 2-hour mandatory grid curtailment event on Day 2 (13:00-15:00)
    curtail_flag = np.where((day_idx == 1) & (hours >= 13.0) & (hours < 15.0), 1, 0)

    df = pd.DataFrame(
        {
            "Timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "PV_Avail_MW": pv_avail_mw,
            "DA_Price_EUR_MWh": da_price,
            "POI_Dem_Limit_MW": poi_dem_limit,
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
    print(f"Generated sample dataset: {saved}")
