"""Layer 1 (Static Ceiling) & Layer 2 (Fixed OMIE + Residual Headroom) aFRR/mFRR verification for Catral."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_XLSX = ROOT / "data" / "historical_data_spain.xlsx"
S1_XLSX = ROOT / "output" / "Catral_FirstRun_7MWh_DelivAC" / "S1_pv_only" / "AC_pv_only_results.xlsx"
S2_XLSX = ROOT / "output" / "Catral_FirstRun_7MWh_DelivAC" / "S2_grid_allowed" / "AC_grid_allowed_results.xlsx"

SPRING_SKIP_START = datetime(2026, 3, 29, 2, 0)
SPRING_SKIP_END = datetime(2026, 3, 29, 2, 45)
CEST_START = datetime(2026, 3, 29, 3, 0)
CEST_END = datetime(2026, 10, 25, 2, 45)

P_PCS = 3.50
P_POI_GEN = 3.50
P_POI_DEM_S2 = 3.50
ETA_CH = 0.92
ETA_DIS = 0.92
SOC_MIN = 0.9510869565217391
SOC_MAX = 8.559782608695652
DT = 0.25


def load_aligned_ancillary() -> pd.DataFrame:
    wb = openpyxl.load_workbook(SRC_XLSX, read_only=True)
    ws = wb["Historical_data"]
    recs = []
    # Columns: 0=dt, 4=da, 9=p_band_up, 10=p_band_dn, 11=sys_band_up, 12=sys_band_dn,
    # 13=sys_e_up, 14=sys_e_dn, 15=p_e_up, 16=p_e_dn, 17=p_mfrr_up, 18=p_mfrr_dn
    for r in ws.iter_rows(min_row=3, values_only=True):
        dt_local: datetime = r[0]
        if SPRING_SKIP_START <= dt_local <= SPRING_SKIP_END:
            continue
        offset = 2 if (CEST_START <= dt_local <= CEST_END) else 1
        dt_utc = (dt_local - timedelta(hours=offset)).replace(tzinfo=timezone.utc)
        recs.append(
            (
                dt_utc,
                dt_local.hour,
                dt_local.strftime("%Y-%m"),
                r[9],
                r[10],
                r[11],
                r[12],
                r[13],
                r[14],
                r[15],
                r[16],
                r[17],
                r[18],
            )
        )
        if dt_local == CEST_END:
            # Insert 4 Fall DST CET slots (missing in Excel -> NaN for ancillary)
            for minute in (0, 15, 30, 45):
                recs.append(
                    (
                        datetime(2026, 10, 25, 1, minute, tzinfo=timezone.utc),
                        2,
                        "2026-10",
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                )

    recs.sort(key=lambda x: x[0])
    df = pd.DataFrame(
        recs,
        columns=[
            "ts_utc",
            "local_hour",
            "ym",
            "p_band_up",
            "p_band_dn",
            "sys_band_up",
            "sys_band_dn",
            "sys_e_up",
            "sys_e_dn",
            "p_e_up",
            "p_e_dn",
            "p_mfrr_up",
            "p_mfrr_dn",
        ],
    )
    for c in df.columns[3:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Activation ratios
    df["alpha_up"] = np.clip(df["sys_e_up"] / (df["sys_band_up"] * DT), 0.0, 1.0)
    df["alpha_dn"] = np.clip(df["sys_e_dn"] / (df["sys_band_dn"] * DT), 0.0, 1.0)

    # Complete 10-month mask: 2025-11 through 2026-08
    m10 = df["ym"] <= "2026-08"
    df["is_10m"] = m10

    # Conservative imputation for missing slots: same local_hour median from complete 10 months
    for col in ["p_band_up", "p_band_dn", "alpha_up", "alpha_dn", "p_e_up", "p_e_dn"]:
        hr_med = df.loc[m10].groupby("local_hour")[col].median()
        df[f"{col}_imp"] = df[col].fillna(df["local_hour"].map(hr_med))

    return df


def run_layer2(name: str, xlsx_path: Path, anc: pd.DataFrame, pv_only: bool) -> None:
    ts = pd.read_excel(xlsx_path, sheet_name="Dispatch_Timeseries")
    assert len(ts) == len(anc) == 35040

    da = ts["DA_Price_EUR_MWh"].to_numpy(float)
    x = ts["PV_to_Grid_AC_MW"].to_numpy(float)
    y = ts["PV_to_BESS_AC_Equiv_MW"].to_numpy(float)
    m = ts["Grid_to_BESS_AC_MW"].to_numpy(float)
    d = ts["BESS_Discharge_AC_MW"].to_numpy(float)
    soc_end = ts["SOC_MWh"].to_numpy(float)
    # Slot-start SOC
    soc_start = np.empty_like(soc_end)
    soc_start[0] = SOC_MIN
    soc_start[1:] = soc_end[:-1]

    q = d - (y + m)  # net BESS AC output (+ discharge, - charge)
    s = x + d - m    # net POI AC export (+ export, - import)

    # Power headroom (strictly feasible without violating PCS, POI, or pv_only)
    r_up_power = np.minimum(P_PCS - q, P_POI_GEN - s)
    if pv_only:
        # Strict pv_only: net POI export s - r_dn >= 0, and BESS-only downward <= P_pcs + q
        r_dn_power = np.minimum(s, P_PCS + q)
    else:
        r_dn_power = np.minimum(s + P_POI_DEM_S2, P_PCS + q)

    r_up_power = np.clip(r_up_power, 0.0, P_PCS)
    r_dn_power = np.clip(r_dn_power, 0.0, P_PCS)

    e_avail_up_ac = np.maximum(0.0, soc_start - SOC_MIN) * ETA_DIS  # MWh AC deliverable
    e_avail_dn_ac = np.maximum(0.0, SOC_MAX - soc_start) / ETA_CH   # MWh AC absorbable

    print(f"\n==================== LAYER 2: {name} ({'pv_only' if pv_only else 'grid_allowed'}) ====================")
    for hold_min in (15, 30, 60):
        t_hold = hold_min / 60.0
        # Cross-zero energy sustainment limits
        d_cap_e = e_avail_up_ac / t_hold
        ch_cap_e = e_avail_dn_ac / t_hold
        r_up = np.clip(np.minimum(r_up_power, np.maximum(0.0, d_cap_e - q)), 0.0, P_PCS)
        r_dn = np.clip(np.minimum(r_dn_power, np.maximum(0.0, ch_cap_e + q)), 0.0, P_PCS)

        # Compute under 2 data treatments:
        # (A) Complete 10 months (2025-11..2026-08) annualized x (365/304)
        # (B) Full year with conservative 10m same-hour median imputation
        for tag, mask, scale, suffix in [
            ("10m_annualized", anc["is_10m"].to_numpy(), 365.0 / 304.0, ""),
            ("12m_cons_imput", np.ones(len(anc), dtype=bool), 1.0, "_imp"),
        ]:
            pb_u = anc[f"p_band_up{suffix}"].to_numpy(float)[mask]
            pb_d = anc[f"p_band_dn{suffix}"].to_numpy(float)[mask]
            au = anc[f"alpha_up{suffix}"].to_numpy(float)[mask]
            ad = anc[f"alpha_dn{suffix}"].to_numpy(float)[mask]
            pe_u = anc[f"p_e_up{suffix}"].to_numpy(float)[mask]
            pe_d = anc[f"p_e_dn{suffix}"].to_numpy(float)[mask]
            da_m = da[mask]
            ru_m = r_up[mask]
            rd_m = r_dn[mask]

            rev_cap_up = float(np.nansum(ru_m * pb_u * DT)) * scale
            rev_cap_dn = float(np.nansum(rd_m * pb_d * DT)) * scale
            rev_cap = rev_cap_up + rev_cap_dn

            # Activation energy net premium above DA:
            # 1) Bid-floored (only activated if energy price better than DA opportunity cost, conservative/rational bidding)
            # 2) Raw forced (band winner forced to follow system activation at marginal energy price minus DA)
            e_up_mwh = ru_m * DT * au
            e_dn_mwh = rd_m * DT * ad
            rev_e_up_raw = float(np.nansum(e_up_mwh * (pe_u - da_m))) * scale
            rev_e_dn_raw = float(np.nansum(e_dn_mwh * (da_m - pe_d))) * scale
            rev_e_up_pos = float(np.nansum(e_up_mwh * np.maximum(pe_u - da_m, 0.0))) * scale
            rev_e_dn_pos = float(np.nansum(e_dn_mwh * np.maximum(da_m - pe_d, 0.0))) * scale

            tot_raw = rev_cap + rev_e_up_raw + rev_e_dn_raw
            tot_pos = rev_cap + rev_e_up_pos + rev_e_dn_pos

            # Also check mFRR incremental energy spread (assuming 10% activation when mFRR beats DA & aFRR, purely indicative)
            print(
                f"  T_hold={hold_min:2d}m | {tag:14s} | avg_r_up={ru_m.mean():.2f} MW, avg_r_dn={rd_m.mean():.2f} MW | "
                f"Cap={rev_cap:8,.0f} (Up {rev_cap_up:6,.0f} + Dn {rev_cap_dn:6,.0f}) | "
                f"E_net(raw/pos)={rev_e_up_raw+rev_e_dn_raw:7,.0f}/{rev_e_up_pos+rev_e_dn_pos:7,.0f} | "
                f"TOT(100%): raw={tot_raw:8,.0f}, pos={tot_pos:8,.0f} | "
                f"70%cap×83%rep: {tot_raw*0.70*0.83:7,.0f} ~ {tot_pos*0.70*0.83:7,.0f}"
            )
            if hold_min == 30 and tag == "12m_cons_imput":
                print(
                    f"     [Detail T_hold=30m, 12m_imp] Activated MWh: Up={float(np.nansum(e_up_mwh)):.1f}, Dn={float(np.nansum(e_dn_mwh)):.1f} | "
                    f"E_up(raw/pos)={rev_e_up_raw:,.0f}/{rev_e_up_pos:,.0f}, E_dn(raw/pos)={rev_e_dn_raw:,.0f}/{rev_e_dn_pos:,.0f}"
                )
                print(
                    f"     [Capture x Rep-Split Matrix on TOT_raw={tot_raw:,.0f} EUR]:\n"
                    f"       Capture 100%: Gross={tot_raw:7,.0f} | After 17% rep (83%)={tot_raw*0.83:7,.0f}\n"
                    f"       Capture  80%: Gross={tot_raw*0.80:7,.0f} | After 17% rep (83%)={tot_raw*0.80*0.83:7,.0f}\n"
                    f"       Capture  70%: Gross={tot_raw*0.70:7,.0f} | After 17% rep (83%)={tot_raw*0.70*0.83:7,.0f}\n"
                    f"       Capture  60%: Gross={tot_raw*0.60:7,.0f} | After 17% rep (83%)={tot_raw*0.60*0.83:7,.0f}"
                )


def main() -> None:
    anc = load_aligned_ancillary()
    m10 = anc["is_10m"].to_numpy()
    print("=== DATA INTEGRITY CHECK (2025-11..2026-08 = 10 complete months) ===")
    for col in ["p_band_up", "p_band_dn", "sys_band_up", "sys_band_dn", "sys_e_up", "sys_e_dn", "p_e_up", "p_e_dn"]:
        print(f"  {col:12s}: 10m nulls={int(anc.loc[m10, col].isna().sum()):4d} | 12m nulls={int(anc[col].isna().sum()):4d}")

    print("\n==================== LAYER 1: STATIC THEORETICAL CEILING (3.5 MW) ====================")
    for tag, mask, scale, suffix in [
        ("10m_annualized (no imput)", m10, 365.0 / 304.0, ""),
        ("12m_conservative_imput", np.ones(len(anc), dtype=bool), 1.0, "_imp"),
        ("12m_raw_observed_only (missing=0)", np.ones(len(anc), dtype=bool), 1.0, ""),
    ]:
        pb_u = anc[f"p_band_up{suffix}"].to_numpy(float)[mask]
        pb_d = anc[f"p_band_dn{suffix}"].to_numpy(float)[mask]
        cap_u = float(np.nansum(P_PCS * pb_u * DT)) * scale
        cap_d = float(np.nansum(P_PCS * pb_d * DT)) * scale
        print(f"  {tag:34s} | Up(3.5MW)={cap_u:9,.0f} | Dn(3.5MW)={cap_d:9,.0f} | Both={cap_u+cap_d:9,.0f} EUR/yr")

    # Also check Layer 1 PV-only daytime ceiling for Downward (slots where PV_ac > 0 in S1)
    ts1 = pd.read_excel(S1_XLSX, sheet_name="Dispatch_Timeseries")
    pv_ac = ts1["PV_to_Grid_AC_MW"].to_numpy(float) + ts1["PV_to_BESS_AC_Equiv_MW"].to_numpy(float) + ts1["PV_Curtail_Bus_MW"].to_numpy(float)
    pb_d_imp = anc["p_band_dn_imp"].to_numpy(float)
    dn_pv_only_cap_max = float(np.nansum(np.minimum(pv_ac, P_PCS) * pb_d_imp * DT))
    print(f"  L1 PV-only daytime downward ceiling (if ALL PV_ac offered as Dn, 12m_imp): {dn_pv_only_cap_max:,.0f} EUR/yr (vs unconstrained 3.5MW: {float(np.nansum(P_PCS*pb_d_imp*DT)):,.0f} EUR/yr)")

    # Check mFRR frequency of extreme positive spread above DA & aFRR
    da = ts1["DA_Price_EUR_MWh"].to_numpy(float)
    mu = anc["p_mfrr_up"].to_numpy(float)
    md = anc["p_mfrr_dn"].to_numpy(float)
    peu = anc["p_e_up"].to_numpy(float)
    ped = anc["p_e_dn"].to_numpy(float)
    mfrr_u_beats = np.nan_to_num(mu - np.maximum(da, np.nan_to_num(peu, nan=da)), nan=0.0)
    mfrr_d_beats = np.nan_to_num(np.minimum(da, np.nan_to_num(ped, nan=da)) - md, nan=0.0)
    print(
        f"  mFRR check: slots where mFRR_up > max(DA,aFRR_up)+10 EUR: {int((mfrr_u_beats > 10).sum())} "
        f"(avg extra={mfrr_u_beats[mfrr_u_beats > 10].mean() if (mfrr_u_beats > 10).any() else 0:.1f} EUR/MWh) | "
        f"mFRR_dn < min(DA,aFRR_dn)-10 EUR: {int((mfrr_d_beats > 10).sum())}"
    )

    run_layer2("S1_AC_pv_only_7MWh", S1_XLSX, anc, pv_only=True)
    run_layer2("S2_AC_grid_allowed_7MWh", S2_XLSX, anc, pv_only=False)


if __name__ == "__main__":
    main()
