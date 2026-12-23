"""Scenario 1 vs Scenario 2 comparison & PPT commercial contract reconciliation for Catral."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "output" / "Catral_FirstRun_7MWh_DelivAC"

S1_DIR = OUT_BASE / "S1_pv_only"
S2_DIR = OUT_BASE / "S2_grid_allowed"

SELL_FEE = 0.03
BUY_FEE = 0.03
GEN_TOLL = 0.50
DT = 0.25


def analyze_scenario(label: str, sc_dir: Path, prefix: str) -> dict:
    with (sc_dir / f"{prefix}_summary.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    summary = meta["summary"]
    monthly = pd.read_excel(sc_dir / f"{prefix}_results.xlsx", sheet_name="Monthly_Summary")
    ts = pd.read_excel(sc_dir / f"{prefix}_results.xlsx", sheet_name="Dispatch_Timeseries")

    da = ts["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    pos_da = np.maximum(da, 0.0)
    k_t = ts["IVPEE_Rate"].to_numpy(dtype=float)

    e_pv_grid = ts["PV_to_Grid_AC_MW"].to_numpy(dtype=float) * DT
    e_pv_bess = ts["PV_to_BESS_AC_Equiv_MW"].to_numpy(dtype=float) * DT
    e_grid_bess = ts["Grid_to_BESS_AC_MW"].to_numpy(dtype=float) * DT
    e_bess_dis = ts["BESS_Discharge_AC_MW"].to_numpy(dtype=float) * DT
    e_pv_curt = ts["PV_Curtail_Bus_MW"].to_numpy(dtype=float) * DT
    e_r0_exp = ts["R0_Export_AC_MW"].to_numpy(dtype=float) * DT

    # Detailed energy diagnostics
    e_pv_bess_pos = float(e_pv_bess[da > 0].sum())
    e_pv_bess_nonpos = float(e_pv_bess[da <= 0].sum())
    e_grid_bess_pos = float(e_grid_bess[da > 0].sum())
    e_grid_bess_nonpos = float(e_grid_bess[da <= 0].sum())
    # Grid charging during negative DA while PV is simultaneously curtailed
    neg_grid_while_pv_curt_mask = (da < 0) & (e_grid_bess > 1e-6) & (e_pv_curt > 1e-6)
    e_grid_bess_neg_with_pv_curt = float(e_grid_bess[neg_grid_while_pv_curt_mask].sum())
    e_pv_curt_during_neg_grid = float(e_pv_curt[neg_grid_while_pv_curt_mask].sum())
    neg_grid_earn_eur = float((-da[da < 0] * e_grid_bess[da < 0]).sum())

    # Weighted average prices
    tot_ch_ac = float((e_pv_bess + e_grid_bess).sum())
    tot_dis_ac = float(e_bess_dis.sum())
    avg_dis_price = float((da * e_bess_dis).sum() / tot_dis_ac) if tot_dis_ac > 0 else 0.0
    avg_pv_ch_price = float((da * e_pv_bess).sum() / e_pv_bess.sum()) if e_pv_bess.sum() > 0 else 0.0
    avg_pv_ch_floor0_price = float((pos_da * e_pv_bess).sum() / e_pv_bess.sum()) if e_pv_bess.sum() > 0 else 0.0
    avg_grid_ch_price = float((da * e_grid_bess).sum() / e_grid_bess.sum()) if e_grid_bess.sum() > 0 else 0.0
    avg_all_ch_floor0_price = (
        float(((pos_da * e_pv_bess) + (da * e_grid_bess)).sum() / tot_ch_ac) if tot_ch_ac > 0 else 0.0
    )

    # --- PPT Commercial Contract Reconciliation (solBESS_pilot_EN.pdf p.8, p.10, p.11, p.13) ---
    # 1. Internal PV-to-BESS transfer (OMIE price with €0 floor)
    c_pv_transfer_floor0 = float((pos_da * e_pv_bess).sum())
    # 2. Grid charging cost
    c_grid_spot_only = float((da * e_grid_bess).sum())
    c_grid_with_fee = float(((da + BUY_FEE) * e_grid_bess).sum())
    # 3. BESS discharge revenue
    rev_bess_dis_omie = float((da * e_bess_dis).sum())
    fee_bess_dis_sell_toll = float(((SELL_FEE + GEN_TOLL) * e_bess_dis).sum())
    ivpee_bess_dis = float((k_t * pos_da * e_bess_dis).sum())

    # Tier 1: Pure OMIE Spread (no 0.50 toll, no 0.03 fee, before IVPEE -> directly comparable to PPT €263k)
    margin_t1_pure_omie = rev_bess_dis_omie - c_pv_transfer_floor0 - c_grid_spot_only
    # Tier 2: Pre-tax net of market fee (0.03) & gen access toll (0.50) on BESS discharge and buy fee (0.03) on grid charge
    margin_t2_pre_tax_net_fees = rev_bess_dis_omie - fee_bess_dis_sell_toll - c_pv_transfer_floor0 - c_grid_with_fee
    # Tier 3: Post-tax net of IVPEE 2026 on BESS discharge
    margin_t3_post_tax = margin_t2_pre_tax_net_fees - ivpee_bess_dis

    # SPV PV revenue under contract vs R0 baseline
    # Under contract (p.8): SPV keeps 100% PV output (PV direct to grid + PV to BESS at max(DA,0))
    spv_pv_direct_post_tax = float(
        (((da - SELL_FEE - GEN_TOLL) - k_t * pos_da) * e_pv_grid).sum()
    )
    spv_pv_transfer_net_vs_r0 = (spv_pv_direct_post_tax + c_pv_transfer_floor0) - summary["r0_original_post_tax_eur"]
    # Exact mathematical bridge: Delta_R_BESS (post-tax) == margin_t3_post_tax + spv_pv_transfer_net_vs_r0
    bridge_check = (margin_t3_post_tax + spv_pv_transfer_net_vs_r0) - summary["delta_r_bess_post_tax_eur"]

    # Also compute exact R0 vs Hybrid PV-side fee/tax savings on shifted PV:
    # When PV_to_BESS avoids direct export at positive price, R0 would have paid (0.53 + k_t*DA) on that PV;
    # Contract pays SPV full max(DA,0) without deducting 0.53+k_t*DA, OR if R0 curtailed at 0 < net_price < 0 (i.e. 0 < DA < 0.53/(1-k_t)), SPV still gets max(DA,0)!
    # Let's quantify both cleanly!
    spv_pv_direct_omie = float((da * e_pv_grid).sum())
    spv_pv_total_omie_gross = spv_pv_direct_omie + c_pv_transfer_floor0

    # Monthly table
    ts["YearMonth"] = ts["Local_Date"].astype(str).str.slice(0, 7)
    ts["e_pv_bess"] = e_pv_bess
    ts["e_grid_bess"] = e_grid_bess
    ts["e_bess_dis"] = e_bess_dis
    ts["c_pv_transfer"] = pos_da * e_pv_bess
    ts["c_grid_spot"] = da * e_grid_bess
    ts["rev_bess_omie"] = da * e_bess_dis
    ts["margin_t1"] = ts["rev_bess_omie"] - ts["c_pv_transfer"] - ts["c_grid_spot"]
    ts["delta_post_tax"] = ts["Slot_Post_Tax_Rev_EUR"] - ts["R0_Post_Tax_Rev_EUR"]
    ts["r0_pre_tax_slot"] = (da - SELL_FEE - GEN_TOLL) * e_r0_exp
    ts["delta_pre_tax"] = ts["Slot_Pre_Tax_Rev_EUR"] - ts["r0_pre_tax_slot"]

    m_agg = (
        ts.groupby("YearMonth", sort=True)
        .agg(
            da_mean=("DA_Price_EUR_MWh", "mean"),
            pv_to_bess_mwh=("e_pv_bess", "sum"),
            grid_to_bess_mwh=("e_grid_bess", "sum"),
            bess_dis_mwh=("e_bess_dis", "sum"),
            r0_post_tax=("R0_Post_Tax_Rev_EUR", "sum"),
            r2_post_tax=("Slot_Post_Tax_Rev_EUR", "sum"),
            delta_bess_pre_tax=("delta_pre_tax", "sum"),
            delta_bess_post_tax=("delta_post_tax", "sum"),
            contract_margin_t1_omie=("margin_t1", "sum"),
        )
        .reset_index()
    )
    m_agg["cycles_equiv"] = m_agg["bess_dis_mwh"] / 7.0  # deliverable_ac 7.0 MWh/cycle

    return {
        "label": label,
        "summary": summary,
        "monthly_model": monthly,
        "monthly_detail": m_agg,
        "diagnostics": {
            "e_pv_bess_mwh": float(e_pv_bess.sum()),
            "e_pv_bess_pos_mwh": e_pv_bess_pos,
            "e_pv_bess_nonpos_mwh": e_pv_bess_nonpos,
            "e_grid_bess_mwh": float(e_grid_bess.sum()),
            "e_grid_bess_pos_mwh": e_grid_bess_pos,
            "e_grid_bess_nonpos_mwh": e_grid_bess_nonpos,
            "e_grid_bess_neg_with_pv_curt_mwh": e_grid_bess_neg_with_pv_curt,
            "e_pv_curt_during_neg_grid_mwh": e_pv_curt_during_neg_grid,
            "neg_grid_earn_eur": neg_grid_earn_eur,
            "tot_ch_ac_mwh": tot_ch_ac,
            "tot_dis_ac_mwh": tot_dis_ac,
            "realized_rte": tot_dis_ac / tot_ch_ac if tot_ch_ac > 0 else 0.0,
            "avg_dis_price": avg_dis_price,
            "avg_pv_ch_price": avg_pv_ch_price,
            "avg_pv_ch_floor0_price": avg_pv_ch_floor0_price,
            "avg_grid_ch_price": avg_grid_ch_price,
            "avg_all_ch_floor0_price": avg_all_ch_floor0_price,
            "spread_dis_vs_ch_eur_mwh": avg_dis_price - avg_all_ch_floor0_price,
            "margin_t1_per_dis_mwh": margin_t1_pure_omie / tot_dis_ac if tot_dis_ac > 0 else 0.0,
        },
        "contract": {
            "rev_bess_dis_omie": rev_bess_dis_omie,
            "c_pv_transfer_floor0": c_pv_transfer_floor0,
            "c_grid_spot_only": c_grid_spot_only,
            "c_grid_with_fee": c_grid_with_fee,
            "fee_bess_dis_sell_toll": fee_bess_dis_sell_toll,
            "ivpee_bess_dis": ivpee_bess_dis,
            "margin_t1_pure_omie": margin_t1_pure_omie,
            "solbess_80_t1": 0.80 * margin_t1_pure_omie,
            "spv_20_t1": 0.20 * margin_t1_pure_omie,
            "margin_t2_pre_tax_net_fees": margin_t2_pre_tax_net_fees,
            "solbess_80_t2": 0.80 * margin_t2_pre_tax_net_fees,
            "spv_20_t2": 0.20 * margin_t2_pre_tax_net_fees,
            "margin_t3_post_tax": margin_t3_post_tax,
            "solbess_80_t3": 0.80 * margin_t3_post_tax,
            "spv_20_t3": 0.20 * margin_t3_post_tax,
            "spv_pv_direct_post_tax": spv_pv_direct_post_tax,
            "spv_pv_total_omie_gross": spv_pv_total_omie_gross,
            "spv_pv_transfer_net_vs_r0": spv_pv_transfer_net_vs_r0,
            "bridge_check_eur": bridge_check,
        },
    }


def main() -> None:
    s1 = analyze_scenario("S1_AC_pv_only_7MWh", S1_DIR, "AC_pv_only")
    s2 = analyze_scenario("S2_AC_grid_allowed_7MWh", S2_DIR, "AC_grid_allowed")

    for sc in (s1, s2):
        sm = sc["summary"]
        dg = sc["diagnostics"]
        ct = sc["contract"]
        print(f"\n==================== {sc['label']} ====================")
        print(f"Audit PASS: {sm['acceptance_audit_passed']} | Solver: {sm['solver_status']} | Max MIP gap: {sm['max_mip_gap']}")
        print(f"R0 Pre-tax / Post-tax:       {sm['r0_original_pre_tax_eur']:10.2f} / {sm['r0_original_post_tax_eur']:10.2f} EUR")
        print(f"R2 Pre-tax / Post-tax:       {sm['r2_hybrid_pre_tax_eur']:10.2f} / {sm['r2_hybrid_post_tax_eur']:10.2f} EUR")
        print(f"Delta_BESS Pre-tax / Post:   {sm['delta_r_bess_pre_tax_eur']:10.2f} / {sm['delta_r_bess_post_tax_eur']:10.2f} EUR")
        print(f"IVPEE Tax (Hybrid / R0):     {sm['ivpee_tax_eur']:10.2f} / {sm['r0_original_pre_tax_eur'] - sm['r0_original_post_tax_eur']:10.2f} EUR")
        print(f"PV Direct Export AC:         {sm['pv_to_grid_ac_mwh']:10.2f} MWh | R0 Export: {sm['r0_export_mwh']:.2f} MWh")
        print(f"PV->BESS AC:                 {dg['e_pv_bess_mwh']:10.2f} MWh (DA>0: {dg['e_pv_bess_pos_mwh']:.2f}, DA<=0: {dg['e_pv_bess_nonpos_mwh']:.2f})")
        print(f"Grid->BESS AC:               {dg['e_grid_bess_mwh']:10.2f} MWh (DA>0: {dg['e_grid_bess_pos_mwh']:.2f}, DA<=0: {dg['e_grid_bess_nonpos_mwh']:.2f})")
        print(f"  of which Neg-DA Grid Chg while PV Curtailed: {dg['e_grid_bess_neg_with_pv_curt_mwh']:.2f} MWh (PV curt: {dg['e_pv_curt_during_neg_grid_mwh']:.2f} MWh, neg-DA grid rev: {dg['neg_grid_earn_eur']:.2f} EUR)")
        print(f"BESS Discharge AC:           {dg['tot_dis_ac_mwh']:10.2f} MWh | Realized RTE: {dg['realized_rte']*100:.2f}%")
        print(f"Cycles (cell_dc/usable):     {sm['equiv_cycles']:10.2f} ({sm['avg_daily_cycles']:.3f} /day)")
        print(f"Avg Discharge Price:         {dg['avg_dis_price']:10.2f} EUR/MWh")
        print(f"Avg PV Chg (raw / €0 floor): {dg['avg_pv_ch_price']:10.2f} / {dg['avg_pv_ch_floor0_price']:.2f} EUR/MWh")
        print(f"Avg Grid Chg Price:          {dg['avg_grid_ch_price']:10.2f} EUR/MWh")
        print(f"Avg All Chg (€0 floor PV):   {dg['avg_all_ch_floor0_price']:10.2f} EUR/MWh | Pure OMIE Margin/Dis MWh: {dg['margin_t1_per_dis_mwh']:.2f} EUR/MWh")
        print("--- PPT Commercial Contract Reconciliation ---")
        print(f"  BESS Discharge Gross OMIE: {ct['rev_bess_dis_omie']:10.2f} EUR")
        print(f"  (-) PV->BESS (€0 floor):   {ct['c_pv_transfer_floor0']:10.2f} EUR")
        print(f"  (-) Grid Charge (spot):    {ct['c_grid_spot_only']:10.2f} EUR (with 0.03 fee: {ct['c_grid_with_fee']:.2f} EUR)")
        print(f"  [Tier 1] Pure OMIE Margin: {ct['margin_t1_pure_omie']:10.2f} EUR -> solBESS 80%: {ct['solbess_80_t1']:10.2f} | SPV 20%: {ct['spv_20_t1']:9.2f}")
        print(f"  [Tier 2] Pre-tax Net Fees: {ct['margin_t2_pre_tax_net_fees']:10.2f} EUR -> solBESS 80%: {ct['solbess_80_t2']:10.2f} | SPV 20%: {ct['spv_20_t2']:9.2f}")
        print(f"  [Tier 3] Post-tax (IVPEE): {ct['margin_t3_post_tax']:10.2f} EUR -> solBESS 80%: {ct['solbess_80_t3']:10.2f} | SPV 20%: {ct['spv_20_t3']:9.2f}")
        print(f"  SPV PV gain over R0 (due to €0 floor & avoided R0 fees/IVPEE on shifted PV): {ct['spv_pv_transfer_net_vs_r0']:+10.2f} EUR")
        print(f"  Exact Bridge Check (Tier3 + SPV_PV_gain - Delta_BESS_post_tax): {ct['bridge_check_eur']:+.6f} EUR")

    # S2 - S1 delta
    print("\n==================== S2 vs S1 INCREMENTAL (Grid Charging Value) ====================")
    d_pre = s2["summary"]["delta_r_bess_pre_tax_eur"] - s1["summary"]["delta_r_bess_pre_tax_eur"]
    d_post = s2["summary"]["delta_r_bess_post_tax_eur"] - s1["summary"]["delta_r_bess_post_tax_eur"]
    d_t1 = s2["contract"]["margin_t1_pure_omie"] - s1["contract"]["margin_t1_pure_omie"]
    d_t3 = s2["contract"]["margin_t3_post_tax"] - s1["contract"]["margin_t3_post_tax"]
    d_cyc = s2["summary"]["equiv_cycles"] - s1["summary"]["equiv_cycles"]
    print(f"  Whole-Plant Delta_BESS (Pre-tax):  {d_pre:+10.2f} EUR ({d_pre/s1['summary']['delta_r_bess_pre_tax_eur']*100:+.1f}%)")
    print(f"  Whole-Plant Delta_BESS (Post-tax): {d_post:+10.2f} EUR ({d_post/s1['summary']['delta_r_bess_post_tax_eur']*100:+.1f}%)")
    print(f"  Contract Margin Tier 1 (OMIE):     {d_t1:+10.2f} EUR ({d_t1/s1['contract']['margin_t1_pure_omie']*100:+.1f}%)")
    print(f"  Contract Margin Tier 3 (Post-tax): {d_t3:+10.2f} EUR ({d_t3/s1['contract']['margin_t3_post_tax']*100:+.1f}%)")
    print(f"  Additional Annual Cycles:          {d_cyc:+10.2f} cycles/yr")

    # Print monthly comparison table
    m1 = s1["monthly_detail"].set_index("YearMonth")
    m2 = s2["monthly_detail"].set_index("YearMonth")
    m_comp = pd.DataFrame(
        {
            "YearMonth": m1.index,
            "Avg_DA_EUR_MWh": m1["da_mean"].values,
            "S1_PV_Chg_MWh": m1["pv_to_bess_mwh"].values,
            "S1_Dis_MWh": m1["bess_dis_mwh"].values,
            "S1_Cycles": m1["cycles_equiv"].values,
            "S1_Delta_PreTax_EUR": m1["delta_bess_pre_tax"].values,
            "S1_Delta_PostTax_EUR": m1["delta_bess_post_tax"].values,
            "S1_Contract_T1_OMIE_EUR": m1["contract_margin_t1_omie"].values,
            "S2_PV_Chg_MWh": m2["pv_to_bess_mwh"].values,
            "S2_Grid_Chg_MWh": m2["grid_to_bess_mwh"].values,
            "S2_Dis_MWh": m2["bess_dis_mwh"].values,
            "S2_Cycles": m2["cycles_equiv"].values,
            "S2_Delta_PreTax_EUR": m2["delta_bess_pre_tax"].values,
            "S2_Delta_PostTax_EUR": m2["delta_bess_post_tax"].values,
            "S2_Contract_T1_OMIE_EUR": m2["contract_margin_t1_omie"].values,
            "S2_minus_S1_PostTax_EUR": (m2["delta_bess_post_tax"] - m1["delta_bess_post_tax"]).values,
        }
    )
    print("\n=== MONTHLY COMPARISON ===")
    print(m_comp.to_string(index=False, float_format=lambda x: f"{x:8.2f}"))

    # Export combined Excel report
    comp_rows = [
        ("拓扑 / 充电模式", "AC / pv_only", "AC / grid_allowed", "—"),
        ("储能规模（交流可交付）", "3.5 MW / 7.0 MWh", "3.5 MW / 7.0 MWh", "—"),
        ("需求侧购电许可上限 (MW)", 0.0, 3.5, 3.5),
        ("全年等效循环次数 (次/年)", round(s1["summary"]["equiv_cycles"], 2), round(s2["summary"]["equiv_cycles"], 2), round(d_cyc, 2)),
        ("日均等效循环次数 (次/日)", round(s1["summary"]["avg_daily_cycles"], 3), round(s2["summary"]["avg_daily_cycles"], 3), round(s2["summary"]["avg_daily_cycles"] - s1["summary"]["avg_daily_cycles"], 3)),
        ("光伏直供上网电量 (MWh AC)", round(s1["summary"]["pv_to_grid_ac_mwh"], 2), round(s2["summary"]["pv_to_grid_ac_mwh"], 2), round(s2["summary"]["pv_to_grid_ac_mwh"] - s1["summary"]["pv_to_grid_ac_mwh"], 2)),
        ("光伏向储能充电量 (MWh AC)", round(s1["diagnostics"]["e_pv_bess_mwh"], 2), round(s2["diagnostics"]["e_pv_bess_mwh"], 2), round(s2["diagnostics"]["e_pv_bess_mwh"] - s1["diagnostics"]["e_pv_bess_mwh"], 2)),
        ("电网向储能充电量 (MWh AC)", round(s1["diagnostics"]["e_grid_bess_mwh"], 2), round(s2["diagnostics"]["e_grid_bess_mwh"], 2), round(s2["diagnostics"]["e_grid_bess_mwh"] - s1["diagnostics"]["e_grid_bess_mwh"], 2)),
        ("储能交流放电上网量 (MWh AC)", round(s1["diagnostics"]["tot_dis_ac_mwh"], 2), round(s2["diagnostics"]["tot_dis_ac_mwh"], 2), round(s2["diagnostics"]["tot_dis_ac_mwh"] - s1["diagnostics"]["tot_dis_ac_mwh"], 2)),
        ("经济弃光回收量 U4 (MWh AC)", round(s1["summary"]["u4_econ_curt_recovery_mwh"], 2), round(s2["summary"]["u4_econ_curt_recovery_mwh"], 2), round(s2["summary"]["u4_econ_curt_recovery_mwh"] - s1["summary"]["u4_econ_curt_recovery_mwh"], 2)),
        ("光伏正价移峰量 Shift (MWh AC)", round(s1["summary"]["pv_normal_shift_mwh"], 2), round(s2["summary"]["pv_normal_shift_mwh"], 2), round(s2["summary"]["pv_normal_shift_mwh"] - s1["summary"]["pv_normal_shift_mwh"], 2)),
        ("原站纯光收益 R0（税前, €）", round(s1["summary"]["r0_original_pre_tax_eur"], 2), round(s2["summary"]["r0_original_pre_tax_eur"], 2), 0.0),
        ("原站纯光收益 R0（税后, €）", round(s1["summary"]["r0_original_post_tax_eur"], 2), round(s2["summary"]["r0_original_post_tax_eur"], 2), 0.0),
        ("混合总收益 R2（税前, €）", round(s1["summary"]["r2_hybrid_pre_tax_eur"], 2), round(s2["summary"]["r2_hybrid_pre_tax_eur"], 2), round(d_pre, 2)),
        ("混合总收益 R2（税后, €）", round(s1["summary"]["r2_hybrid_post_tax_eur"], 2), round(s2["summary"]["r2_hybrid_post_tax_eur"], 2), round(d_post, 2)),
        ("全站储能增量 ΔR_BESS（税前, €）", round(s1["summary"]["delta_r_bess_pre_tax_eur"], 2), round(s2["summary"]["delta_r_bess_pre_tax_eur"], 2), round(d_pre, 2)),
        ("全站储能增量 ΔR_BESS（税后, €）", round(s1["summary"]["delta_r_bess_post_tax_eur"], 2), round(s2["summary"]["delta_r_bess_post_tax_eur"], 2), round(d_post, 2)),
        ("IVPEE 发电税总额 (€)", round(s1["summary"]["ivpee_tax_eur"], 2), round(s2["summary"]["ivpee_tax_eur"], 2), round(s2["summary"]["ivpee_tax_eur"] - s1["summary"]["ivpee_tax_eur"], 2)),
        ("§8 验收审计通过", str(s1["summary"]["acceptance_audit_passed"]), str(s2["summary"]["acceptance_audit_passed"]), "—"),
    ]
    df_comp = pd.DataFrame(comp_rows, columns=["指标", "情景1_仅光充 (S1)", "情景2_允许网充 (S2)", "差异 (S2 - S1)"])

    ppt_rows = [
        ("电池放电 OMIE 毛收入 (€)", round(s1["contract"]["rev_bess_dis_omie"], 2), round(s2["contract"]["rev_bess_dis_omie"], 2)),
        ("(-) 光充内部转移款 €0 floor (€)", round(s1["contract"]["c_pv_transfer_floor0"], 2), round(s2["contract"]["c_pv_transfer_floor0"], 2)),
        ("(-) 网充购电现货支出 (€)", round(s1["contract"]["c_grid_spot_only"], 2), round(s2["contract"]["c_grid_spot_only"], 2)),
        ("【档1】纯 OMIE 价差毛利（对标 PPT €263k, €）", round(s1["contract"]["margin_t1_pure_omie"], 2), round(s2["contract"]["margin_t1_pure_omie"], 2)),
        ("  其中：solBESS 80% (€)", round(s1["contract"]["solbess_80_t1"], 2), round(s2["contract"]["solbess_80_t1"], 2)),
        ("  其中：SPV 20% (€)", round(s1["contract"]["spv_20_t1"], 2), round(s2["contract"]["spv_20_t1"], 2)),
        ("(-) 放电市场费+接入费 (0.53 €/MWh) & 网充买电费 (0.03) (€)", round(s1["contract"]["fee_bess_dis_sell_toll"], 2), round(s2["contract"]["fee_bess_dis_sell_toll"] + (s2["contract"]["c_grid_with_fee"] - s2["contract"]["c_grid_spot_only"]), 2)),
        ("【档2】扣市场/接入费税前毛利 (€)", round(s1["contract"]["margin_t2_pre_tax_net_fees"], 2), round(s2["contract"]["margin_t2_pre_tax_net_fees"], 2)),
        ("  其中：solBESS 80% (€)", round(s1["contract"]["solbess_80_t2"], 2), round(s2["contract"]["solbess_80_t2"], 2)),
        ("  其中：SPV 20% (€)", round(s1["contract"]["spv_20_t2"], 2), round(s2["contract"]["spv_20_t2"], 2)),
        ("(-) 电池放电对应 IVPEE 发电税 (€)", round(s1["contract"]["ivpee_bess_dis"], 2), round(s2["contract"]["ivpee_bess_dis"], 2)),
        ("【档3】扣 IVPEE 税后电池毛利 (€)", round(s1["contract"]["margin_t3_post_tax"], 2), round(s2["contract"]["margin_t3_post_tax"], 2)),
        ("  其中：solBESS 80% (€)", round(s1["contract"]["solbess_80_t3"], 2), round(s2["contract"]["solbess_80_t3"], 2)),
        ("  其中：SPV 20% (€)", round(s1["contract"]["spv_20_t3"], 2), round(s2["contract"]["spv_20_t3"], 2)),
        ("对账桥接：SPV 光伏侧相对 R0 额外净得 (€)", round(s1["contract"]["spv_pv_transfer_net_vs_r0"], 2), round(s2["contract"]["spv_pv_transfer_net_vs_r0"], 2)),
        ("对账核验：档3 + SPV光伏侧净得 = ΔR_BESS税后 (€)", round(s1["contract"]["margin_t3_post_tax"] + s1["contract"]["spv_pv_transfer_net_vs_r0"], 2), round(s2["contract"]["margin_t3_post_tax"] + s2["contract"]["spv_pv_transfer_net_vs_r0"], 2)),
        ("对标 PPT 首年 OMIE 报价 €263,000（档1差额, €）", round(s1["contract"]["margin_t1_pure_omie"] - 263000.0, 2), round(s2["contract"]["margin_t1_pure_omie"] - 263000.0, 2)),
        ("度电纯 OMIE 毛利 (€/MWh 放电)", round(s1["diagnostics"]["margin_t1_per_dis_mwh"], 2), round(s2["diagnostics"]["margin_t1_per_dis_mwh"], 2)),
        ("平均放电电价 (€/MWh)", round(s1["diagnostics"]["avg_dis_price"], 2), round(s2["diagnostics"]["avg_dis_price"], 2)),
        ("平均充电电价 (€/MWh, 光充€0保底)", round(s1["diagnostics"]["avg_all_ch_floor0_price"], 2), round(s2["diagnostics"]["avg_all_ch_floor0_price"], 2)),
    ]
    df_ppt = pd.DataFrame(ppt_rows, columns=["商业合同对账项", "情景1_仅光充 (S1)", "情景2_允许网充 (S2)"])

    out_xlsx = OUT_BASE / "Catral_S1_vs_S2_Comparison_and_PPT_Reconciliation.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        df_comp.to_excel(writer, sheet_name="Scenario_Comparison", index=False)
        df_ppt.to_excel(writer, sheet_name="PPT_Contract_Reconciliation", index=False)
        m_comp.to_excel(writer, sheet_name="Monthly_Comparison", index=False)
    print(f"\nSaved combined workbook: {out_xlsx}")


if __name__ == "__main__":
    main()
