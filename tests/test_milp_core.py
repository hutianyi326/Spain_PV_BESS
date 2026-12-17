"""Unit tests for Spain Utility-Scale PV + BESS MILP model (v1.0)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.generate_sample_data import generate_sample_csv
from src.baseline import compute_pv_baseline
from src.data_loader import load_config, load_timeseries
from src.input_check import validate_inputs
from src.metrics import compute_metrics
from src.milp_core import solve_dispatch


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CFG_PATH = ROOT / "config" / "default_config.yaml"


@pytest.fixture
def sample_dataset(tmp_path: Path):
    csv_path = generate_sample_csv(tmp_path / "sample_3d.csv", days=3, seed=7)
    return load_timeseries(csv_path)


@pytest.fixture
def base_cfg():
    return load_config(DEFAULT_CFG_PATH)


@pytest.mark.parametrize("topology", ["AC", "DC"])
@pytest.mark.parametrize("charge_mode", ["pv_only", "grid_allowed"])
def test_four_scenarios_optimal_and_physical(sample_dataset, base_cfg, topology, charge_mode):
    cfg = copy.deepcopy(base_cfg)
    cfg["topology"]["mode"] = topology
    cfg["charge_mode"]["mode"] = charge_mode
    cfg["solver"]["solve_mode"] = "full"

    report = validate_inputs(sample_dataset, cfg)
    assert report.ok, report.format_text()

    baseline = compute_pv_baseline(sample_dataset, cfg)
    dispatch = solve_dispatch(sample_dataset, cfg)
    metrics = compute_metrics(sample_dataset, cfg, baseline, dispatch)
    s = metrics["summary"]

    assert dispatch.status == "Optimal"
    # No simultaneous charge/discharge or POI export/import
    assert s["simul_bess_charge_discharge_slots"] == 0
    assert s["simul_poi_export_import_slots"] == 0

    # Hybrid must beat or match pure-PV baseline
    assert s["hybrid_net_market_rev_eur"] >= s["baseline_pv_net_rev_eur"] - 1e-4

    # PV-only mode must strictly prohibit grid charging
    if charge_mode == "pv_only":
        assert s["grid_to_bess_mwh"] == pytest.approx(0.0, abs=1e-6)

    # SOC bounds and terminal SOC closure
    ts = dispatch.timeseries
    e_max = cfg["bess"]["energy_mwh"]
    assert ts["SOC_MWh"].min() >= cfg["bess"]["soc_min"] * e_max - 1e-5
    assert ts["SOC_MWh"].max() <= cfg["bess"]["soc_max"] * e_max + 1e-5
    assert ts["SOC_MWh"].iloc[-1] >= cfg["bess"]["soc_init"] * e_max - 1e-5

    # Mandatory curtailment flag slots must have zero POI export
    curt_mask = ts["Curtail_Grid_Flag"] == 1
    if curt_mask.any():
        assert ts.loc[curt_mask, "POI_Export_AC_MW"].max() <= 1e-6

    # Objective matches recomputed net market revenue
    assert dispatch.objective_eur == pytest.approx(s["hybrid_net_market_rev_eur"], rel=1e-5, abs=1e-2)


@pytest.mark.parametrize("topology", ["AC", "DC"])
def test_grid_allowed_dominates_pv_only(sample_dataset, base_cfg, topology):
    cfg_pv = copy.deepcopy(base_cfg)
    cfg_pv["topology"]["mode"] = topology
    cfg_pv["charge_mode"]["mode"] = "pv_only"
    cfg_pv["solver"]["solve_mode"] = "full"

    cfg_grid = copy.deepcopy(cfg_pv)
    cfg_grid["charge_mode"]["mode"] = "grid_allowed"

    res_pv = solve_dispatch(sample_dataset, cfg_pv)
    res_grid = solve_dispatch(sample_dataset, cfg_grid)
    assert res_grid.objective_eur >= res_pv.objective_eur - 1e-3


def test_negative_price_curtailment_and_no_phantom_arbitrage(tmp_path: Path, base_cfg):
    # 4 hours all at -20 EUR/MWh, followed by 4 hours at +100 EUR/MWh
    ts = pd.date_range("2026-05-01 00:00:00", periods=8, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts,
            "PV_Avail_MW": [10.0, 10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0],
            "DA_Price_EUR_MWh": [-20.0, -20.0, -20.0, -20.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
    csv_path = tmp_path / "neg_price.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    cfg = copy.deepcopy(base_cfg)
    cfg["topology"]["mode"] = "AC"
    cfg["charge_mode"]["mode"] = "grid_allowed"
    cfg["solver"]["solve_mode"] = "full"

    baseline = compute_pv_baseline(ds, cfg)
    # Pure PV must curtail all 4 negative-price hours -> 0 revenue, 0 export
    assert baseline["summary"]["pv_export_mwh"] == pytest.approx(0.0, abs=1e-6)
    assert baseline["summary"]["net_market_rev_eur"] == pytest.approx(0.0, abs=1e-6)

    dispatch = solve_dispatch(ds, cfg)
    metrics = compute_metrics(ds, cfg, baseline, dispatch)
    # Must not simultaneously charge and discharge during negative prices
    assert metrics["summary"]["simul_bess_charge_discharge_slots"] == 0
    assert metrics["summary"]["simul_poi_export_import_slots"] == 0
    # Must earn strongly positive revenue by charging at -20 and discharging at +100
    assert metrics["summary"]["hybrid_net_market_rev_eur"] > 0.0


def test_dc_coupling_clipping_recovery(tmp_path: Path, base_cfg):
    # PV DC is 65 MW while shared inverter AC limit is 50 MW -> pure PV clips >14 MW DC
    ts = pd.date_range("2026-06-01 10:00:00", periods=6, freq="1h")
    df = pd.DataFrame(
        {
            "Timestamp": ts,
            "PV_Avail_MW": [65.0, 65.0, 65.0, 0.0, 0.0, 0.0],
            "DA_Price_EUR_MWh": [30.0, 30.0, 30.0, 120.0, 120.0, 120.0],
        }
    )
    csv_path = tmp_path / "dc_clip.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    cfg = copy.deepcopy(base_cfg)
    cfg["topology"]["mode"] = "DC"
    cfg["topology"]["poi_gen_limit_mw"] = 50.0
    cfg["topology"]["inverter_ac_limit_mw"] = 50.0
    cfg["bess"]["soc_init"] = 0.20
    cfg["charge_mode"]["mode"] = "pv_only"
    cfg["solver"]["solve_mode"] = "full"

    baseline = compute_pv_baseline(ds, cfg)
    assert baseline["summary"]["tech_curtailment_mwh"] > 30.0

    dispatch = solve_dispatch(ds, cfg)
    metrics = compute_metrics(ds, cfg, baseline, dispatch)
    # DC-coupled BESS should recover clipped DC energy and reduce curtailment to ~0
    assert metrics["summary"]["curtailment_reduction_mwh"] > 30.0
    assert metrics["summary"]["pv_curt_mwh"] < 1e-4


def test_monthly_rolling_cross_month_continuity(tmp_path: Path, base_cfg):
    # Span across April 30 -> May 2 (2 calendar months, 1h resolution)
    ts = pd.date_range("2026-04-30 00:00:00", periods=72, freq="1h")
    hours = ts.hour.to_numpy(dtype=float)
    pv = np.maximum(0.0, 45.0 * np.sin((hours - 6) / 12.0 * np.pi))
    pv[(hours < 6) | (hours > 18)] = 0.0
    price = np.where((hours >= 11) & (hours <= 15), 5.0, np.where((hours >= 19) & (hours <= 22), 110.0, 45.0))
    df = pd.DataFrame({"Timestamp": ts, "PV_Avail_MW": pv, "DA_Price_EUR_MWh": price})
    csv_path = tmp_path / "cross_month.csv"
    df.to_csv(csv_path, index=False)
    ds = load_timeseries(csv_path)

    cfg = copy.deepcopy(base_cfg)
    cfg["topology"]["mode"] = "AC"
    cfg["charge_mode"]["mode"] = "pv_only"
    cfg["solver"]["solve_mode"] = "monthly"

    dispatch = solve_dispatch(ds, cfg)
    assert dispatch.blocks_solved == 2
    assert dispatch.status == "Optimal"

    # Check SOC continuity at the month boundary (index 23 -> 24)
    ts_df = dispatch.timeseries
    eta_ch = cfg["bess"]["eta_ch"]
    eta_dis = cfg["bess"]["eta_dis"]
    expected_soc_24 = (
        ts_df["SOC_MWh"].iloc[23]
        + eta_ch * ts_df["BESS_Charge_MW"].iloc[24]
        - (1.0 / eta_dis) * ts_df["BESS_Discharge_AC_MW"].iloc[24]
    )
    assert ts_df["SOC_MWh"].iloc[24] == pytest.approx(expected_soc_24, abs=1e-5)
