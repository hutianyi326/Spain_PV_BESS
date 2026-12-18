"""Comprehensive v1.1 regression & §8 acceptance test suite for Spain Utility-Scale PV + BESS MILP."""

from __future__ import annotations

import copy
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pulp
import pytest

from scripts.generate_sample_data import generate_sample_csv
from src.baseline import compute_baselines
from src.data_loader import DataValidationError, _infer_and_verify_dt, load_config, load_timeseries
from src.input_check import validate_inputs
from src.metrics import compute_metrics, compute_rolling_gap
from src.milp_core import _build_solver, parse_cbc_log, solve_dispatch
from src.pricing import compute_ivpee_rates, resolve_bess_physics


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CFG_PATH = ROOT / "config" / "default_config.yaml"
CATRAL_CFG_PATH = ROOT / "config" / "catral_phase1.yaml"


@pytest.fixture
def sample_dataset(tmp_path: Path):
    csv_path = generate_sample_csv(tmp_path / "sample_4d.csv", days=4, seed=7)
    return load_timeseries(csv_path)


@pytest.fixture
def base_cfg():
    return load_config(DEFAULT_CFG_PATH)


@pytest.mark.parametrize("topology", ["AC", "DC"])
@pytest.mark.parametrize("charge_mode", ["pv_only", "grid_allowed"])
def test_four_scenarios_optimal_and_hard_audit(sample_dataset, base_cfg, topology, charge_mode):
    cfg = copy.deepcopy(base_cfg)
    cfg["topology"]["mode"] = topology
    cfg["charge_mode"]["mode"] = charge_mode
    cfg["solver"]["solve_mode"] = "rolling_2d"

    report = validate_inputs(sample_dataset, cfg)
    assert report.ok, report.format_text()

    baselines = compute_baselines(sample_dataset, cfg)
    dispatch = solve_dispatch(sample_dataset, cfg)
    metrics = compute_metrics(sample_dataset, cfg, baselines, dispatch)
    s = metrics["summary"]

    # §8 hard acceptance audit must pass 100%
    assert metrics["audit"]["all_passed"], metrics["audit"]
    assert s["acceptance_audit_passed"] is True

    # Three-way incremental identity: Delta_Total == Delta_BESS + Delta_Topology
    assert s["delta_r_total_post_tax_eur"] == pytest.approx(
        s["delta_r_bess_post_tax_eur"] + s["delta_r_topology_post_tax_eur"], abs=1e-6
    )
    assert s["delta_r_total_pre_tax_eur"] == pytest.approx(
        s["delta_r_bess_pre_tax_eur"] + s["delta_r_topology_pre_tax_eur"], abs=1e-6
    )

    # 4-stage curtailment attribution non-overlapping identity: U1+U2+U3+U4+Shift == PV_to_BESS_AC_equiv
    u_sum = (
        s["u1_inv_clip_recovery_mwh"]
        + s["u2_poi_limit_recovery_mwh"]
        + s["u3_grid_flag_recovery_mwh"]
        + s["u4_econ_curt_recovery_mwh"]
        + s["pv_normal_shift_mwh"]
    )
    assert u_sum == pytest.approx(s["pv_to_bess_ac_equiv_mwh"], abs=1e-5)
    if topology == "AC":
        assert s["u1_inv_clip_recovery_mwh"] == pytest.approx(0.0, abs=1e-9)

    if charge_mode == "pv_only":
        assert s["grid_to_bess_mwh"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("topology", ["AC", "DC"])
def test_zero_bess_gives_zero_bess_increment(sample_dataset, base_cfg, topology):
    cfg = copy.deepcopy(base_cfg)
    cfg["topology"]["mode"] = topology
    cfg["bess"]["energy_mwh"] = 0.0
    cfg["bess"]["power_mw"] = 0.0
    if topology == "DC":
        # Different inverter efficiency than original_plant so Delta_Topology != 0 while Delta_BESS == 0
        cfg["topology"]["shared_inverter_eff"] = 0.96

    baselines = compute_baselines(sample_dataset, cfg)
    dispatch = solve_dispatch(sample_dataset, cfg)
    metrics = compute_metrics(sample_dataset, cfg, baselines, dispatch)
    s = metrics["summary"]

    assert metrics["audit"]["all_passed"]
    assert s["delta_r_bess_post_tax_eur"] == pytest.approx(0.0, abs=1e-5)
    assert s["delta_r_bess_pre_tax_eur"] == pytest.approx(0.0, abs=1e-5)
    if topology == "DC":
        assert abs(s["delta_r_topology_post_tax_eur"]) > 1.0


def test_over_permit_truncation_and_pv_only_positive_demand(tmp_path: Path, base_cfg):
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=24, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0] * 6 + [60.0] * 12 + [0.0] * 6,
            "DA_Price_EUR_MWh": [10.0] * 6 + [50.0] * 12 + [90.0] * 6,
            "POI_Gen_Limit_MW": [80.0] * 24,  # exceeds 50 MW permit -> warning + truncate
            "POI_Dem_Limit_MW": [30.0] * 24,  # positive demand under pv_only -> warning + 0
        }
    )
    csv_path = tmp_path / "over_permit.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    cfg = copy.deepcopy(base_cfg)
    cfg["charge_mode"]["mode"] = "pv_only"
    report = validate_inputs(ds, cfg)
    assert report.ok
    assert any("exceeds permit poi_gen_limit_mw" in w for w in report.warnings)
    assert any("pv_only" in w for w in report.warnings)

    baselines = compute_baselines(ds, cfg)
    dispatch = solve_dispatch(ds, cfg)
    metrics = compute_metrics(ds, cfg, baselines, dispatch)
    assert metrics["audit"]["all_passed"]
    assert metrics["summary"]["grid_to_bess_mwh"] == pytest.approx(0.0, abs=1e-6)
    assert dispatch.timeseries["POI_Export_AC_MW"].max() <= cfg["topology"]["poi_gen_limit_mw"] + 1e-5


def test_negative_price_terminal_closed_vs_open(tmp_path: Path, base_cfg):
    # Audit counterexample: 2 hours with no PV, prices 0 and -50 EUR/MWh, grid_allowed
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=2, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0, 0.0],
            "DA_Price_EUR_MWh": [0.0, -50.0],
        }
    )
    csv_path = tmp_path / "neg_term.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    # Default closed loop (e_0 = e_T = soc_min * E): cannot hoard inventory at terminal
    cfg_closed = copy.deepcopy(base_cfg)
    cfg_closed["charge_mode"]["mode"] = "grid_allowed"
    cfg_closed["bess"]["soc_end_mode"] = "equal"
    res_closed = solve_dispatch(ds, cfg_closed)
    met_closed = compute_metrics(ds, cfg_closed, compute_baselines(ds, cfg_closed), res_closed)
    assert met_closed["audit"]["all_passed"]
    assert met_closed["summary"]["delta_soc_mwh"] == pytest.approx(0.0, abs=1e-6)

    # Open terminal explicitly discloses inventory increase delta_soc_mwh > 0
    cfg_open = copy.deepcopy(cfg_closed)
    cfg_open["bess"]["soc_end_mode"] = "free"
    res_open = solve_dispatch(ds, cfg_open)
    met_open = compute_metrics(ds, cfg_open, compute_baselines(ds, cfg_open), res_open)
    assert met_open["audit"]["all_passed"]
    assert met_open["summary"]["delta_soc_mwh"] > 10.0


def test_cross_month_no_pv_and_end_curtailment_lookback(tmp_path: Path, base_cfg):
    # 4 days: Day 1 sunny (charges high), Day 2 high morning price + evening charge,
    # Day 3-4: mandatory grid curtailment flag = 1 so BESS cannot discharge on Day 3-4!
    # With rolling_2d (Day 1+2 doesn't see Day 3-4 curtailment), Day 2 might end with high SOC,
    # triggering backward lookback when Day 3+4 hits terminal e_T = soc_min!
    ts = pd.date_range("2026-01-30T00:00:00Z", periods=96, freq="1h")
    hours = ts.tz_convert("Europe/Madrid").hour.to_numpy()
    day_idx = np.arange(96) // 24
    pv = np.where((day_idx <= 1) & (hours >= 9) & (hours <= 16), 30.0, 0.0)
    price = np.where((hours >= 19) & (hours <= 22), 120.0, np.where((hours >= 11) & (hours <= 15), 5.0, 40.0))
    # Force Day 2 late night charging by setting cheap price at hour 22-23 of Day 2, and full curtailment on Day 3-4
    price[(day_idx == 1) & (hours >= 20)] = -30.0
    curt_flag = np.where(day_idx >= 2, 1, 0)

    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": pv,
            "DA_Price_EUR_MWh": price,
            "Curtail_Grid_Flag": curt_flag,
        }
    )
    csv_path = tmp_path / "lookback.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    cfg = copy.deepcopy(base_cfg)
    cfg["charge_mode"]["mode"] = "grid_allowed"
    cfg["solver"]["solve_mode"] = "rolling_2d"

    res = solve_dispatch(ds, cfg)
    met = compute_metrics(ds, cfg, compute_baselines(ds, cfg), res)
    assert met["audit"]["all_passed"], met["audit"]
    assert met["summary"]["delta_soc_mwh"] == pytest.approx(0.0, abs=1e-5)
    assert res.lookback_events >= 1 or res.used_full_fallback


def test_energy_and_power_bases_and_cycle_bases(tmp_path: Path):
    # Catral 7 MWh check: rated_cell_dc -> 5.152 MWh AC; deliverable_ac -> 7.000 MWh AC
    cfg_catral = load_config(CATRAL_CFG_PATH)
    cfg_catral["bess"]["delta_fcr"] = 0.0
    cfg_catral["bess"]["max_daily_cycles"] = 1.0
    cfg_catral["charge_mode"]["mode"] = "grid_allowed"
    cfg_catral["charge_mode"]["poi_dem_permit_mw"] = 3.5
    cfg_catral["charge_mode"]["poi_dem_default_mw"] = 3.5
    cfg_catral["solver"]["solve_mode"] = "full"

    ts = pd.date_range("2026-04-01T00:00:00Z", periods=8, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0] * 8,
            "DA_Price_EUR_MWh": [1.0, 1.0, 1.0, 1.0, 200.0, 200.0, 200.0, 200.0],
        }
    )
    csv_path = tmp_path / "cycle_test.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    # 1) rated_cell_dc: 7 MWh * 0.8 * 0.92 = 5.152 MWh AC, exactly 1.00 usable cell_dc cycle
    res_rated = solve_dispatch(ds, cfg_catral)
    met_rated = compute_metrics(ds, cfg_catral, compute_baselines(ds, cfg_catral), res_rated)
    assert met_rated["summary"]["bess_discharge_ac_mwh"] == pytest.approx(5.152, abs=1e-3)
    assert met_rated["summary"]["equiv_cycles"] == pytest.approx(1.0, abs=1e-4)

    # 2) deliverable_ac: 7 MWh AC deliverable -> discharges exactly 7.0 MWh AC
    cfg_deliv = copy.deepcopy(cfg_catral)
    cfg_deliv["bess"]["energy_basis"] = "deliverable_ac"
    cfg_deliv["bess"]["cycle_side"] = "ac_export"
    res_deliv = solve_dispatch(ds, cfg_deliv)
    met_deliv = compute_metrics(ds, cfg_deliv, compute_baselines(ds, cfg_deliv), res_deliv)
    assert met_deliv["summary"]["bess_discharge_ac_mwh"] == pytest.approx(7.0, abs=1e-3)
    assert met_deliv["summary"]["equiv_cycles"] == pytest.approx(1.0, abs=1e-4)

    # 3) DC power_basis conversion check
    for pb in ["pcs_ac", "bus_dc", "battery_dc"]:
        cfg_dc = copy.deepcopy(cfg_catral)
        cfg_dc["topology"]["mode"] = "DC"
        cfg_dc["bess"]["power_basis"] = pb
        phys = resolve_bess_physics(cfg_dc)
        assert phys.active
        res_dc = solve_dispatch(ds, cfg_dc)
        assert res_dc.all_windows_verified_optimal


def test_ivpee_modes_2026_quarterly_cross_year_and_pre2026_rejection(tmp_path: Path, base_cfg):
    # Dates spanning 2026 Q1, Q2, Q3, Q4, 2027, 2028
    ts_local = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-02-15 12:00", tz="Europe/Madrid"),
            pd.Timestamp("2026-05-15 12:00", tz="Europe/Madrid"),
            pd.Timestamp("2026-08-15 12:00", tz="Europe/Madrid"),
            pd.Timestamp("2026-11-15 12:00", tz="Europe/Madrid"),
            pd.Timestamp("2027-06-15 12:00", tz="Europe/Madrid"),
            pd.Timestamp("2028-06-15 12:00", tz="Europe/Madrid"),
        ]
    )
    rates = compute_ivpee_rates(ts_local, {"ivpee_mode": "calendar"})
    np.testing.assert_allclose(rates, [0.063, 0.0, 0.049, 0.042, 0.035, 0.0], atol=1e-9)

    # Historical 2024 timestamps mapped to reference_year=2026
    ts_2024 = pd.DatetimeIndex(
        [
            pd.Timestamp("2024-01-10 12:00", tz="Europe/Madrid"),
            pd.Timestamp("2024-04-10 12:00", tz="Europe/Madrid"),
        ]
    )
    rates_ref = compute_ivpee_rates(ts_2024, {"ivpee_mode": "reference_year", "reference_year": 2026})
    np.testing.assert_allclose(rates_ref, [0.063, 0.0], atol=1e-9)

    # Fixed override
    rates_fix = compute_ivpee_rates(ts_2024, {"ivpee_mode": "fixed", "fixed_ivpee_rate": 0.07})
    np.testing.assert_allclose(rates_fix, [0.07, 0.07], atol=1e-9)

    # Calendar mode must reject pre-2026 timestamps
    with pytest.raises(ValueError, match="2024"):
        compute_ivpee_rates(ts_2024, {"ivpee_mode": "calendar"})


def test_dst_92_96_100_slot_days_and_utc_validation(tmp_path: Path, base_cfg):
    # Spring DST in Madrid: 2026-03-29 has 92 slots (23h); 2-day window (29+30) = 188 slots
    spring_csv = generate_sample_csv(tmp_path / "spring_dst.csv", start_local="2026-03-29 00:00:00", days=3, seed=1)
    ds_spring = load_timeseries(spring_csv)
    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["solve_mode"] = "rolling_2d"
    res_spring = solve_dispatch(ds_spring, cfg)
    assert res_spring.window_logs[0].n_commit_slots == 92
    assert res_spring.window_logs[0].n_window_slots == 188
    assert compute_metrics(ds_spring, cfg, compute_baselines(ds_spring, cfg), res_spring)["audit"]["all_passed"]

    # Autumn DST in Madrid: 2026-10-25 has 100 slots (25h); 2-day window (25+26) = 196 slots
    autumn_csv = generate_sample_csv(tmp_path / "autumn_dst.csv", start_local="2026-10-25 00:00:00", days=3, seed=2)
    ds_autumn = load_timeseries(autumn_csv)
    res_autumn = solve_dispatch(ds_autumn, cfg)
    assert res_autumn.window_logs[0].n_commit_slots == 100
    assert res_autumn.window_logs[0].n_window_slots == 196
    assert compute_metrics(ds_autumn, cfg, compute_baselines(ds_autumn, cfg), res_autumn)["audit"]["all_passed"]

    # UTC gap must raise DataValidationError
    df_gap = pd.read_csv(spring_csv).drop(index=5).reset_index(drop=True)
    gap_csv = tmp_path / "gap.csv"
    df_gap.to_csv(gap_csv, index=False)
    with pytest.raises(DataValidationError, match="UTC continuity gaps"):
        load_timeseries(gap_csv)

    # Duplicate timestamp must raise DataValidationError
    df_dup = pd.read_csv(spring_csv)
    df_dup.loc[3, "Timestamp"] = df_dup.loc[2, "Timestamp"]
    dup_csv = tmp_path / "dup.csv"
    df_dup.to_csv(dup_csv, index=False)
    with pytest.raises(DataValidationError, match="strictly increasing"):
        load_timeseries(dup_csv)


def test_solver_timeout_unverified_cbc_and_near_zero_rolling_gap(tmp_path: Path, base_cfg):
    csv_path = generate_sample_csv(tmp_path / "small.csv", days=3, seed=9)
    ds = load_timeseries(csv_path)

    # 1) Simulate timeout-feasible (status=Optimal, sol_status=IntegerFeasible) -> must NOT pass verification
    def _fake_timeout_solve(prob, solver):
        prob.solve(solver)
        prob.sol_status = pulp.LpSolutionIntegerFeasible

    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["solve_mode"] = "full"
    with mock.patch("src.milp_core._solve_pulp_problem", side_effect=_fake_timeout_solve):
        res_to = solve_dispatch(ds, cfg)
        met_to = compute_metrics(ds, cfg, compute_baselines(ds, cfg), res_to)
        assert res_to.all_windows_verified_optimal is False
        assert met_to["audit"]["all_passed"] is False

    # 2) CBC backend execution
    cfg_cbc = copy.deepcopy(base_cfg)
    cfg_cbc["solver"]["name"] = "cbc"
    cfg_cbc["solver"]["solve_mode"] = "full"
    res_cbc = solve_dispatch(ds, cfg_cbc)
    assert res_cbc.solver_name == "cbc"
    assert res_cbc.all_windows_verified_optimal is True

    # 3) Rolling gap with near-zero denominator -> pct is None
    zero_df = pd.DataFrame(
        {
            "Timestamp": pd.date_range("2026-04-01T00:00:00Z", periods=24, freq="1h").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0] * 24,
            "DA_Price_EUR_MWh": [0.0] * 24,
        }
    )
    z_csv = tmp_path / "zero.csv"
    zero_df.to_csv(z_csv, index=False)
    ds_z = load_timeseries(z_csv)
    b_z = compute_baselines(ds_z, cfg)
    r_roll = solve_dispatch(ds_z, cfg, solve_mode_override="rolling_2d")
    r_full = solve_dispatch(ds_z, cfg, solve_mode_override="full")
    gap = compute_rolling_gap(
        compute_metrics(ds_z, cfg, b_z, r_roll),
        r_roll,
        compute_metrics(ds_z, cfg, b_z, r_full),
        r_full,
    )
    assert gap["gap_valid"] is True
    assert gap["r2_gap_pct"] is None
    assert gap["delta_r_bess_gap_pct"] is None


def test_catral_phase1_config_smoke(tmp_path: Path):
    cfg = load_config(CATRAL_CFG_PATH)
    csv_path = generate_sample_csv(
        tmp_path / "catral_7d.csv",
        days=7,
        seed=11,
        pv_dc_peak_mw=4.17,
        poi_gen_mw=3.5,
        poi_dem_mw=0.0,
    )
    ds = load_timeseries(csv_path)
    report = validate_inputs(ds, cfg)
    assert report.ok, report.format_text()

    baselines = compute_baselines(ds, cfg)
    dispatch = solve_dispatch(ds, cfg)
    metrics = compute_metrics(ds, cfg, baselines, dispatch)
    assert metrics["audit"]["all_passed"], metrics["audit"]
    assert metrics["summary"]["grid_to_bess_mwh"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["summary"]["delta_r_bess_post_tax_eur"] >= 0.0


# --- v1.1.1 Audit Counterexample Regression Tests ---


def test_p0_dc_zero_inverter_limits_preserved(tmp_path: Path, base_cfg):
    # Counterexample 1a: shared_inverter_rect_mw=0 must block grid charging -> 0 EUR
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=2, freq="1h")
    df1 = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0, 0.0],
            "DA_Price_EUR_MWh": [-50.0, 100.0],
        }
    )
    p1 = tmp_path / "dc_zero_rect.csv"
    df1.to_csv(p1, index=False)
    ds1 = load_timeseries(p1)

    cfg1 = copy.deepcopy(base_cfg)
    cfg1["topology"]["mode"] = "DC"
    cfg1["topology"]["shared_inverter_rect_mw"] = 0.0
    cfg1["charge_mode"]["mode"] = "grid_allowed"
    cfg1["solver"]["solve_mode"] = "full"

    assert validate_inputs(ds1, cfg1).ok
    b1 = compute_baselines(ds1, cfg1)
    d1 = solve_dispatch(ds1, cfg1)
    m1 = compute_metrics(ds1, cfg1, b1, d1)
    assert m1["audit"]["all_passed"]
    assert m1["summary"]["grid_to_bess_mwh"] == pytest.approx(0.0, abs=1e-6)
    assert m1["summary"]["r2_hybrid_post_tax_eur"] == pytest.approx(0.0, abs=1e-6)

    # Counterexample 1b: shared_inverter_export_mw=0 -> R1 and R2 both 0 EUR
    df2 = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [5.0, 0.0],
            "DA_Price_EUR_MWh": [100.0, 5.0],
        }
    )
    p2 = tmp_path / "dc_zero_exp.csv"
    df2.to_csv(p2, index=False)
    ds2 = load_timeseries(p2)

    cfg2 = copy.deepcopy(base_cfg)
    cfg2["topology"]["mode"] = "DC"
    cfg2["topology"]["shared_inverter_export_mw"] = 0.0
    cfg2["solver"]["solve_mode"] = "full"

    b2 = compute_baselines(ds2, cfg2)
    d2 = solve_dispatch(ds2, cfg2)
    m2 = compute_metrics(ds2, cfg2, b2, d2)
    assert m2["audit"]["all_passed"]
    assert m2["summary"]["r1_no_bess_post_tax_eur"] == pytest.approx(0.0, abs=1e-6)
    assert m2["summary"]["r2_hybrid_post_tax_eur"] == pytest.approx(0.0, abs=1e-6)

    # Negative / non-finite limit rejected by validator
    cfg_bad = copy.deepcopy(base_cfg)
    cfg_bad["topology"]["shared_inverter_rect_mw"] = -1.0
    assert not validate_inputs(ds1, cfg_bad).ok


def test_p0_failed_audit_gates_rolling_gap_and_cli_nonzero_exit(tmp_path: Path, base_cfg):
    import subprocess
    import sys

    ts = pd.date_range("2026-04-01T00:00:00Z", periods=2, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0, 0.0],
            "DA_Price_EUR_MWh": [-50.0, -50.0],
        }
    )
    csv_path = tmp_path / "mutex_off.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    cfg = copy.deepcopy(base_cfg)
    cfg["topology"]["mode"] = "AC"
    cfg["charge_mode"]["mode"] = "grid_allowed"
    cfg["solver"]["enforce_mutex"] = False

    b = compute_baselines(ds, cfg)
    d_roll = solve_dispatch(ds, cfg, solve_mode_override="rolling_2d")
    m_roll = compute_metrics(ds, cfg, b, d_roll)
    d_full = solve_dispatch(ds, cfg, solve_mode_override="full")
    m_full = compute_metrics(ds, cfg, b, d_full)

    assert m_roll["audit"]["all_passed"] is False
    assert m_full["audit"]["all_passed"] is False
    gap = compute_rolling_gap(m_roll, d_roll, m_full, d_full)
    assert gap["gap_valid"] is False
    assert gap["r2_gap_eur"] is None
    assert gap["r2_gap_pct"] is None
    assert gap["delta_r_bess_gap_eur"] is None

    # CLI must exit with non-zero code (2) when acceptance audit fails
    import yaml

    bad_cfg_path = tmp_path / "mutex_off.yaml"
    with bad_cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "run_spain_pv_bess.py"),
            "--input",
            str(csv_path),
            "--config",
            str(bad_cfg_path),
            "--compare-full",
            "--output-dir",
            str(tmp_path / "out_fail"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2


def test_p1_cbc_native_log_parsing_and_no_config_echo(tmp_path: Path, base_cfg):
    # 1) Exact optimal log -> actual_gap=0.0, verified=True
    nat, gap, ok = parse_cbc_log(
        "Result - Optimal solution found\nObjective value: 123.45\n",
        has_binaries=True,
        mip_gap_limit=0.0007321,
    )
    assert gap == 0.0 and ok is True and "Optimal solution found" in nat

    # 2) Gap-stopped log -> real gap computed from bound & obj, NOT config echo
    nat, gap, ok = parse_cbc_log(
        "Result - Optimal solution found (within gap tolerance)\n"
        "Objective value: 1000.0\nLower bound: 1000.5\n",
        has_binaries=True,
        mip_gap_limit=0.001,
    )
    assert gap == pytest.approx(0.0005, abs=1e-9) and ok is True

    # 3) Stopped on time limit -> verified=False
    nat, gap, ok = parse_cbc_log(
        "Result - Stopped on time limit\nObjective value: 1000.0\nLower bound: 1010.0\n",
        has_binaries=True,
        mip_gap_limit=0.001,
    )
    assert ok is False and gap == pytest.approx(0.01, abs=1e-9)

    # 4) Missing log -> gap=None, verified=False
    nat, gap, ok = parse_cbc_log(None, has_binaries=True, mip_gap_limit=0.001)
    assert gap is None and ok is False

    # 5) Real CBC solve with unusual mip_gap=0.0007321 must report real gap (0.0), NOT 0.0007321
    csv_path = generate_sample_csv(tmp_path / "cbc_2slot.csv", days=1, seed=5)
    ds = load_timeseries(csv_path)
    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["name"] = "cbc"
    cfg["solver"]["mip_gap"] = 0.0007321
    cfg["solver"]["solve_mode"] = "full"
    res = solve_dispatch(ds, cfg)
    assert res.solver_name == "cbc"
    assert res.configured_mip_gap == pytest.approx(0.0007321)
    assert res.max_mip_gap == pytest.approx(0.0, abs=1e-9)
    assert res.all_windows_verified_optimal is True


def test_p1_independent_battery_port_audit_catches_tampered_cell_columns(sample_dataset, base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["solve_mode"] = "full"
    b = compute_baselines(sample_dataset, cfg)
    d = solve_dispatch(sample_dataset, cfg)
    m_clean = compute_metrics(sample_dataset, cfg, b, d)
    assert m_clean["audit"]["all_passed"] is True

    # Fault injection: zero out Cell_Charge_MW / Cell_Discharge_MW and freeze SOC while keeping y, m, d intact
    d_tampered = copy.deepcopy(d)
    d_tampered.timeseries["Cell_Charge_MW"] = 0.0
    d_tampered.timeseries["Cell_Discharge_MW"] = 0.0
    d_tampered.timeseries["SOC_MWh"] = d_tampered.timeseries["SOC_MWh"].iloc[-1]
    m_tampered = compute_metrics(sample_dataset, cfg, b, d_tampered)
    assert m_tampered["audit"]["all_passed"] is False
    assert m_tampered["audit"]["checks"]["soc_recursion_ok"] is False
    assert m_tampered["audit"]["checks"]["power_balance_ok"] is False


def test_p1_legacy_pv_avail_blocked_unless_explicitly_confirmed(tmp_path: Path):
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=4, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_Avail_MW": [0.0, 10.0, 20.0, 0.0],
            "DA_Price_EUR_MWh": [30.0, 20.0, 40.0, 80.0],
        }
    )
    p = tmp_path / "legacy_pv.csv"
    df.to_csv(p, index=False)

    with pytest.raises(DataValidationError, match="PV_Avail_MW"):
        load_timeseries(p, confirm_legacy_pv_dc=False)

    ds_ok = load_timeseries(p, confirm_legacy_pv_dc=True)
    assert ds_ok.used_legacy_pv_alias is True
    assert "PV_DC_Avail_MW" in ds_ok.df.columns


def test_edge_step_days_exceeds_window_days_and_us_precision(tmp_path: Path, base_cfg):
    csv_path = generate_sample_csv(tmp_path / "step_chk.csv", days=3, seed=3)
    ds = load_timeseries(csv_path)

    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["window_days"] = 2
    cfg["solver"]["step_days"] = 3
    assert not validate_inputs(ds, cfg).ok
    with pytest.raises(ValueError, match="step_days"):
        solve_dispatch(ds, cfg)

    # Microsecond-precision DatetimeIndex must infer 1.0 h, NOT 0.001 h
    ts_us = pd.date_range("2026-04-01T00:00:00Z", periods=4, freq="1h").as_unit("us")
    assert _infer_and_verify_dt(ts_us, None) == pytest.approx(1.0)

    # Single-row invalid dt_override must be rejected
    ts_one = pd.date_range("2026-04-01T00:00:00Z", periods=1, freq="1h")
    with pytest.raises(DataValidationError, match="Unsupported timestep"):
        _infer_and_verify_dt(ts_one, 0.5)


# --- v1.1.2 Re-Review Counterexample Regression Tests ---


def test_rereview_1_original_plant_eff_validation(tmp_path: Path, base_cfg):
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=2, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [5.0, 0.0],
            "DA_Price_EUR_MWh": [100.0, 5.0],
        }
    )
    p = tmp_path / "orig_eff.csv"
    df.to_csv(p, index=False)
    ds = load_timeseries(p)

    for bad_eff in [1.5, 0.0, -0.5, float("nan"), float("inf")]:
        cfg = copy.deepcopy(base_cfg)
        cfg["original_plant"]["pv_inverter_eff"] = bad_eff
        assert not validate_inputs(ds, cfg).ok
        with pytest.raises(ValueError, match="pv_inverter_eff"):
            compute_baselines(ds, cfg)


def test_rereview_2_nan_inf_injection_caught_by_audit(tmp_path: Path, base_cfg):
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=2, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0, 0.0],
            "DA_Price_EUR_MWh": [-50.0, 100.0],
        }
    )
    p = tmp_path / "nan_inj.csv"
    df.to_csv(p, index=False)
    ds = load_timeseries(p)

    cfg = copy.deepcopy(base_cfg)
    cfg["charge_mode"]["mode"] = "grid_allowed"
    cfg["solver"]["solve_mode"] = "full"
    b = compute_baselines(ds, cfg)
    d = solve_dispatch(ds, cfg)
    assert compute_metrics(ds, cfg, b, d)["audit"]["all_passed"] is True

    for col in ["Cell_Discharge_MW", "Cell_Charge_MW", "POI_Export_AC_MW", "SOC_MWh"]:
        for bad_val in [float("nan"), float("inf"), float("-inf")]:
            d_bad = copy.deepcopy(d)
            d_bad.timeseries.loc[0, col] = bad_val
            m_bad = compute_metrics(ds, cfg, b, d_bad)
            assert m_bad["audit"]["all_passed"] is False
            assert m_bad["audit"]["checks"]["all_series_finite_ok"] is False
            assert any(col in s and "slot=0" in s for s in m_bad["audit"]["nonfinite_details"])


def test_rereview_3_cbc_pure_lp_zero_bess_passes(tmp_path: Path, base_cfg):
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=2, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [5.0, 0.0],
            "DA_Price_EUR_MWh": [100.0, 5.0],
        }
    )
    p = tmp_path / "cbc_lp.csv"
    df.to_csv(p, index=False)
    ds = load_timeseries(p)

    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["name"] = "cbc"
    cfg["solver"]["solve_mode"] = "full"
    cfg["bess"]["energy_mwh"] = 0.0
    cfg["bess"]["power_mw"] = 0.0

    b = compute_baselines(ds, cfg)
    d = solve_dispatch(ds, cfg)
    m = compute_metrics(ds, cfg, b, d)
    assert d.solver_name == "cbc"
    assert d.all_windows_verified_optimal is True
    assert m["audit"]["all_passed"] is True
    assert m["summary"]["r2_hybrid_post_tax_eur"] == pytest.approx(
        m["summary"]["r1_no_bess_post_tax_eur"], abs=1e-5
    )


def test_rereview_4_multiday_step_partial_lookback_preserves_coverage(tmp_path: Path, base_cfg):
    # Exact re-review counterexample: 96h from 2026-04-01 Madrid, no PV, grid_allowed,
    # price=-50 at hour 47 (last hour of day 2), 0 elsewhere, Curtail_Grid_Flag=1 on hours 48..95,
    # window_days=2, step_days=2 -> partial lookback [24, 96) must retain prefix [0, 24)!
    start_utc = pd.Timestamp("2026-04-01 00:00:00", tz="Europe/Madrid").tz_convert("UTC")
    ts = pd.date_range(start_utc, periods=96, freq="1h")
    prices = [0.0] * 96
    prices[47] = -50.0
    curt_flag = [0] * 48 + [1] * 48

    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0] * 96,
            "DA_Price_EUR_MWh": prices,
            "Curtail_Grid_Flag": curt_flag,
        }
    )
    p = tmp_path / "step2_lookback.csv"
    df.to_csv(p, index=False)
    ds = load_timeseries(p)

    cfg = copy.deepcopy(base_cfg)
    cfg["charge_mode"]["mode"] = "grid_allowed"
    cfg["solver"]["solve_mode"] = "rolling_2d"
    cfg["solver"]["window_days"] = 2
    cfg["solver"]["step_days"] = 2

    b = compute_baselines(ds, cfg)
    d = solve_dispatch(ds, cfg)
    m = compute_metrics(ds, cfg, b, d)
    assert d.slot_coverage_exact is True
    assert m["audit"]["all_passed"] is True, m["audit"]
    assert d.lookback_events >= 1
    assert any("retained_prefix" in w.note for w in d.window_logs if w.active_in_final)
    assert [w.window_idx for w in d.window_logs] == list(range(len(d.window_logs)))


# --- v1.1.3 Validation Hardening & Lookback Edge Regression Tests ---


@pytest.mark.parametrize(
    "section,key,bad_val",
    [
        ("bess", "energy_mwh", float("nan")),
        ("bess", "energy_mwh", float("inf")),
        ("bess", "energy_mwh", None),
        ("bess", "energy_mwh", True),
        ("bess", "power_mw", float("nan")),
        ("bess", "power_mw", -5.0),
        ("bess", "power_mw", "abc"),
        ("bess", "power_mw", None),
        ("bess", "power_ch_mw", -5.0),
        ("bess", "power_ch_mw", float("nan")),
        ("bess", "power_dis_mw", -2.0),
        ("bess", "power_dis_mw", float("inf")),
        ("bess", "max_daily_cycles", -1.0),
        ("bess", "max_daily_cycles", float("nan")),
        ("bess", "deg_cost_eur_mwh", -100.0),
        ("bess", "deg_cost_eur_mwh", float("nan")),
        ("bess", "soc_end_target", 0.99),
        ("bess", "soc_end_target", float("nan")),
        ("market", "sell_market_fee_eur_mwh", float("nan")),
        ("market", "sell_market_fee_eur_mwh", -1.0),
        ("market", "buy_market_fee_eur_mwh", -0.5),
        ("market", "gen_access_toll_eur_mwh", -500.0),
        ("market", "grid_charge_tariff_eur_mwh", -10.0),
        ("market", "reference_year", True),
        ("charge_mode", "poi_dem_permit_mw", float("nan")),
        ("charge_mode", "poi_dem_permit_mw", float("inf")),
        ("charge_mode", "poi_dem_default_mw", -1.0),
        ("charge_mode", "poi_dem_default_mw", float("nan")),
        ("solver", "mip_gap", -0.01),
        ("solver", "mip_gap", float("nan")),
        ("solver", "time_limit_sec", 0.0),
        ("solver", "time_limit_sec", float("nan")),
        ("solver", "terminal_salvage_eur_mwh", float("nan")),
    ],
)
def test_v113_config_numeric_validation_rejects_bad_values(tmp_path: Path, base_cfg, section, key, bad_val):
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=4, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [10.0, 10.0, 0.0, 0.0],
            "DA_Price_EUR_MWh": [-20.0, 10.0, 120.0, 120.0],
        }
    )
    p = tmp_path / "cfg_val.csv"
    df.to_csv(p, index=False)
    ds = load_timeseries(p)

    cfg = copy.deepcopy(base_cfg)
    cfg[section][key] = bad_val
    report = validate_inputs(ds, cfg)
    assert not report.ok, f"Expected validation failure for {section}.{key}={bad_val!r}"

    # Direct solve_dispatch must also fail cleanly with ValueError (never silent BESS shutdown or PulpError)
    with pytest.raises(ValueError):
        solve_dispatch(ds, cfg, solve_mode_override="full")


def test_v113_terminal_target_soc_validation(tmp_path: Path, base_cfg):
    ts = pd.date_range("2026-04-01T00:00:00Z", periods=24, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0] * 24,
            "DA_Price_EUR_MWh": [50.0] * 24,
        }
    )
    p = tmp_path / "tgt_soc.csv"
    df.to_csv(p, index=False)
    ds = load_timeseries(p)

    cfg = copy.deepcopy(base_cfg)
    cfg["solver"]["window_terminal_policy"] = "target_soc"
    cfg["solver"]["terminal_target_soc"] = 0.95  # exceeds soc_max=0.90
    assert not validate_inputs(ds, cfg).ok


def test_v113_mip_gap_zero_explicitly_passed():
    s_highs, backend_h, _ = _build_solver({"name": "highs", "mip_gap": 0.0, "time_limit_sec": 30})
    assert backend_h == "highs"
    assert s_highs.gapRel == 0.0

    s_cbc, backend_c, _ = _build_solver({"name": "cbc", "mip_gap": 0.0, "time_limit_sec": 30})
    assert backend_c == "cbc"
    assert s_cbc.optionsDict["gapRel"] == 0.0


def test_v113_lookback_reaches_day_zero_for_non_power_of_two_d_ptr(tmp_path: Path, base_cfg):
    # 6 days (d_ptr = 0..5), window_days=2, step_days=1, window_terminal_policy="target_soc"
    # Force an intermediate-window lookback at d_ptr=3 (win days 3..4, NOT the final window!)
    # where days 1, 2, 3, 4 are fully curtailed (flag=1) so only reaching back to day 0 can recover!
    # Day 0 has negative price at hour 22 to charge above target_soc=0.10, then days 1-4 cannot export.
    start_utc = pd.Timestamp("2026-04-01 00:00:00", tz="Europe/Madrid").tz_convert("UTC")
    ts = pd.date_range(start_utc, periods=6 * 24, freq="1h")
    prices = [0.0] * (6 * 24)
    # Day 0 charges? Wait: with target_soc=0.10 on every window end, force via mocked infeasible on d_ptr=3
    # for lb_day in (2, 1), succeeding at lb_day=0, so we directly prove the loop hits lb_day=0 instead of
    # skipping straight to full fallback (days 0..5)!
    df = pd.DataFrame(
        {
            "Timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "PV_DC_Avail_MW": [0.0] * (6 * 24),
            "DA_Price_EUR_MWh": prices,
        }
    )
    p = tmp_path / "lb_d0.csv"
    df.to_csv(p, index=False)
    ds = load_timeseries(p)

    cfg = copy.deepcopy(base_cfg)
    cfg["charge_mode"]["mode"] = "pv_only"
    cfg["solver"]["solve_mode"] = "rolling_2d"
    cfg["solver"]["window_days"] = 2
    cfg["solver"]["step_days"] = 1

    from src import milp_core

    real_solve_win = milp_core._solve_window
    seen_starts_for_day5_end = []

    def _wrapped_solve_window(*args, **kwargs):
        ts_loc = kwargs["ts_local"]
        start_day = ts_loc[0].day
        end_day = ts_loc[-1].day
        if end_day == 5:  # window covering days 3..4 (Apr 4..5), i.e. d_ptr=3 (not final day Apr 6!)
            seen_starts_for_day5_end.append(start_day)
            if start_day in {4, 3, 2}:  # d_ptr=3 (Apr 4), lb=2 (Apr 3), lb=1 (Apr 2) -> fail
                return {
                    "feasible": False,
                    "backend": "highs",
                    "fallback_reason": "",
                    "status": "Infeasible",
                    "sol_status": "Infeasible",
                    "native_status": "kInfeasible",
                    "actual_mip_gap": None,
                    "verified_optimal": False,
                    "solve_time_sec": 0.0,
                }
        return real_solve_win(*args, **kwargs)

    with mock.patch("src.milp_core._solve_window", side_effect=_wrapped_solve_window):
        res = solve_dispatch(ds, cfg)

    assert seen_starts_for_day5_end == [4, 3, 2, 1]  # Must try Apr 1 (lb_day=0)!
    assert res.used_full_fallback is False  # Recovered via lb_day=0 without falling back to full 6 days
    assert res.lookback_events == 1
    assert res.slot_coverage_exact is True
    assert [w.window_idx for w in res.window_logs] == list(range(len(res.window_logs)))
