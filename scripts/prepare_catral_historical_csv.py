"""Prepare Catral 15-min strict UTC CSV from data/historical_data_spain.xlsx."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_XLSX = ROOT / "data" / "historical_data_spain.xlsx"
OUT_CSV = ROOT / "data" / "catral_202511_202610_15min_utc.csv"

PV_INV_EFF = 0.985

# Official OMIE marginalpdbc_20261025.1 Spain (col6) prices for P13..P16 (2nd 02:00..02:45 CET = 01:00..01:45 UTC)
FALL_DST_MISSING_CET_SLOTS = [
    (datetime(2026, 10, 25, 1, 0, tzinfo=timezone.utc), 0.0, 142.23),
    (datetime(2026, 10, 25, 1, 15, tzinfo=timezone.utc), 0.0, 139.60),
    (datetime(2026, 10, 25, 1, 30, tzinfo=timezone.utc), 0.0, 130.59),
    (datetime(2026, 10, 25, 1, 45, tzinfo=timezone.utc), 0.0, 120.60),
]

SPRING_DST_SKIP_START = datetime(2026, 3, 29, 2, 0)
SPRING_DST_SKIP_END = datetime(2026, 3, 29, 2, 45)
CEST_START_LOCAL = datetime(2026, 3, 29, 3, 0)
CEST_END_LOCAL = datetime(2026, 10, 25, 2, 45)


def main() -> None:
    wb = openpyxl.load_workbook(SRC_XLSX, read_only=True)
    ws = wb["Historical_data"]

    records = []
    skipped_spring = 0

    for row in ws.iter_rows(min_row=3, values_only=True):
        dt_local: datetime = row[0]
        pv_mwh = row[1]
        da_price = row[4]

        # 1. Drop 4 nonexistent Spring DST local slots (2026-03-29 02:00..02:45)
        if SPRING_DST_SKIP_START <= dt_local <= SPRING_DST_SKIP_END:
            assert da_price is None, f"Expected None DA at {dt_local}, got {da_price}"
            skipped_spring += 1
            continue

        assert pv_mwh is not None, f"Unexpected None PV at {dt_local}"
        assert da_price is not None, f"Unexpected None DA at {dt_local}"

        # 2. Convert Spain local time to explicit UTC
        # Excel's 2026-10-25 02:00..02:45 verified against OMIE P09..P12 = CEST (UTC+2)
        if CEST_START_LOCAL <= dt_local <= CEST_END_LOCAL:
            offset_hours = 2
        else:
            offset_hours = 1
        dt_utc = (dt_local - timedelta(hours=offset_hours)).replace(tzinfo=timezone.utc)

        pv_ac_mw = float(pv_mwh) * 4.0
        pv_dc_mw = pv_ac_mw / PV_INV_EFF
        da_clean = round(float(da_price), 2)

        records.append((dt_utc, pv_dc_mw, da_clean))

        # 3. Immediately after 2026-10-25 02:45 CEST (= 00:45 UTC), insert the 4 missing CET slots
        if dt_local == CEST_END_LOCAL:
            records.extend(FALL_DST_MISSING_CET_SLOTS)

    assert skipped_spring == 4, f"Expected 4 skipped spring slots, got {skipped_spring}"

    records.sort(key=lambda x: x[0])
    df = pd.DataFrame(
        {
            "Timestamp": [r[0].strftime("%Y-%m-%dT%H:%M:%SZ") for r in records],
            "PV_DC_Avail_MW": [round(r[1], 8) for r in records],
            "DA_Price_EUR_MWh": [r[2] for r in records],
        }
    )

    # Strict self-checks
    ts_utc = pd.to_datetime(df["Timestamp"], utc=True)
    diffs = ts_utc.diff().iloc[1:].dt.total_seconds().to_numpy()
    assert len(df) == 35040, f"Expected 35040 rows, got {len(df)}"
    assert np.all(diffs == 900.0), f"Non-900s UTC intervals detected: {np.unique(diffs)}"
    assert not df.isna().any().any(), "Unexpected NaNs in cleaned output"
    assert (df["PV_DC_Avail_MW"] >= 0).all(), "Negative PV values detected"

    ts_local = ts_utc.dt.tz_convert("Europe/Madrid")
    day_counts = ts_local.dt.date.value_counts()
    assert int(day_counts[datetime(2026, 3, 29).date()]) == 92
    assert int(day_counts[datetime(2026, 10, 25).date()]) == 100
    assert (day_counts.drop([datetime(2026, 3, 29).date(), datetime(2026, 10, 25).date()]) == 96).all()

    ac_mwh_check = float((df["PV_DC_Avail_MW"] * PV_INV_EFF * 0.25).sum())
    df.to_csv(OUT_CSV, index=False)

    print(f"Saved cleaned CSV: {OUT_CSV}")
    print(f"  Rows: {len(df)} | Range UTC: {df['Timestamp'].iloc[0]} -> {df['Timestamp'].iloc[-1]}")
    print(f"  Local days: {len(day_counts)} (min={day_counts.min()}, max={day_counts.max()})")
    print(f"  PV DC max: {df['PV_DC_Avail_MW'].max():.4f} MW | Reconstructed AC energy: {ac_mwh_check:.2f} MWh")
    print(
        f"  DA Price: min={df['DA_Price_EUR_MWh'].min():.2f}, mean={df['DA_Price_EUR_MWh'].mean():.2f}, "
        f"max={df['DA_Price_EUR_MWh'].max():.2f} EUR/MWh | neg_slots={int((df['DA_Price_EUR_MWh'] < 0).sum())}"
    )


if __name__ == "__main__":
    main()
