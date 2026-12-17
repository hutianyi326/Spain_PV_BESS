"""CLI entry point for Spain Utility-Scale PV + BESS MILP Optimizer (v1.0)."""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from src.baseline import compute_pv_baseline
from src.data_loader import DataValidationError, deep_merge_config, load_config, load_timeseries
from src.exporter import export_matrix_comparison, export_run_results
from src.input_check import validate_inputs
from src.metrics import compute_metrics
from src.milp_core import SolverError, solve_dispatch


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "default_config.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spain Utility-Scale PV + BESS (Hibridacion) MILP Optimizer (v1.0: OMIE Spot + Curtailment/Clipping)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_spain_pv_bess.py --input data/sample_input_15min.csv --check
  python run_spain_pv_bess.py --input data/sample_input_15min.csv --topology AC --charge-mode pv_only
  python run_spain_pv_bess.py --input data/sample_input_15min.csv --matrix
        """,
    )
    parser.add_argument("--input", type=str, required=True, help="Path to CSV or Excel time-series file")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config file")
    parser.add_argument("--sheet", type=str, default="0", help="Excel sheet name or 0-based index (default: 0)")
    parser.add_argument("--dt-hours", type=float, default=None, help="Override timestep hours (e.g. 0.25 or 1.0)")

    # Scenario overrides
    parser.add_argument("--topology", type=str, choices=["AC", "DC"], default=None, help="Override topology.mode")
    parser.add_argument("--charge-mode", type=str, choices=["pv_only", "grid_allowed"], default=None, help="Override charge_mode.mode")
    parser.add_argument("--poi-gen-mw", type=float, default=None, help="Override topology.poi_gen_limit_mw")
    parser.add_argument("--inv-ac-mw", type=float, default=None, help="Override topology.inverter_ac_limit_mw (DC mode)")
    parser.add_argument("--power-mw", type=float, default=None, help="Override bess.power_mw")
    parser.add_argument("--energy-mwh", type=float, default=None, help="Override bess.energy_mwh")
    parser.add_argument("--solve-mode", type=str, choices=["monthly", "full"], default=None, help="Override solver.solve_mode")
    parser.add_argument("--solver", type=str, choices=["highs", "cbc"], default=None, help="Override solver.name")

    # Execution controls
    parser.add_argument("--check", action="store_true", help="Run input & config diagnostic checks only")
    parser.add_argument("--matrix", action="store_true", help="Run all 4 combinations: AC/DC x pv_only/grid_allowed")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory path")
    return parser.parse_args()


def _apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {
        "topology": {},
        "charge_mode": {},
        "bess": {},
        "solver": {},
    }
    if args.topology is not None:
        overrides["topology"]["mode"] = args.topology
    if args.poi_gen_mw is not None:
        overrides["topology"]["poi_gen_limit_mw"] = args.poi_gen_mw
    if args.inv_ac_mw is not None:
        overrides["topology"]["inverter_ac_limit_mw"] = args.inv_ac_mw
    if args.charge_mode is not None:
        overrides["charge_mode"]["mode"] = args.charge_mode
    if args.power_mw is not None:
        overrides["bess"]["power_mw"] = args.power_mw
    if args.energy_mwh is not None:
        overrides["bess"]["energy_mwh"] = args.energy_mwh
    if args.solve_mode is not None:
        overrides["solver"]["solve_mode"] = args.solve_mode
    if args.solver is not None:
        overrides["solver"]["name"] = args.solver
    return deep_merge_config(cfg, overrides)


def _print_summary(label: str, summary: Dict[str, Any]) -> None:
    print(f"\n--- Scenario: {label} ({summary['topology_mode']} | {summary['charge_mode']}) ---")
    print(f"  Solver: {summary['solver_name']} ({summary['solve_mode']}), status={summary['solver_status']}, time={summary['solve_time_sec']:.2f}s")
    print(f"  PV Available:           {summary['pv_avail_mwh']:10.2f} MWh")
    print(f"  POI Total Export:       {summary['poi_export_mwh']:10.2f} MWh (PV direct: {summary['pv_to_grid_mwh']:.2f}, BESS dis: {summary['bess_discharge_mwh']:.2f})")
    print(f"  PV -> BESS Charge:      {summary['pv_to_bess_mwh']:10.2f} MWh | Grid -> BESS: {summary['grid_to_bess_mwh']:.2f} MWh")
    print(f"  Curtailment Reduced:    {summary['curtailment_reduction_mwh']:10.2f} MWh (remaining: {summary['pv_curt_mwh']:.2f} MWh)")
    print(f"  Pure-PV Net Rev:        {summary['baseline_pv_net_rev_eur']:10.2f} EUR")
    print(f"  Hybrid Net Market Rev:  {summary['hybrid_net_market_rev_eur']:10.2f} EUR")
    print(f"  Incremental Value:      {summary['incremental_net_rev_eur']:+10.2f} EUR ({summary['incremental_rev_pct']:+.2f}%)")
    print(f"  IVPEE Tax:              {summary['ivpee_tax_eur']:10.2f} EUR | Grid Chg Cost: {summary['total_grid_charge_cost_eur']:.2f} EUR")
    print(f"  Cycles (rated/usable):  {summary['equiv_cycles_rated']:.2f} / {summary['equiv_cycles_usable']:.2f} | Mutex violations (BESS/POI): {summary['simul_bess_charge_discharge_slots']}/{summary['simul_poi_export_import_slots']}")


def run_single(dataset, cfg: Dict[str, Any], out_dir: Path, label: str) -> Dict[str, Any]:
    report = validate_inputs(dataset, cfg)
    if not report.ok:
        print(report.format_text())
        raise DataValidationError(f"Validation failed for scenario '{label}'.")

    baseline = compute_pv_baseline(dataset, cfg)
    dispatch = solve_dispatch(dataset, cfg)
    metrics = compute_metrics(dataset, cfg, baseline, dispatch)
    files = export_run_results(out_dir, label, cfg, baseline, dispatch, metrics)
    _print_summary(label, metrics["summary"])
    print(f"  Saved: {files['excel']}")
    return metrics["summary"]


def main() -> int:
    args = parse_args()
    sheet: str | int = int(args.sheet) if args.sheet.isdigit() else args.sheet

    try:
        base_cfg = load_config(args.config)
        cfg = _apply_cli_overrides(base_cfg, args)
        dataset = load_timeseries(args.input, sheet_name=sheet, dt_hours_override=args.dt_hours)
    except (FileNotFoundError, DataValidationError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    report = validate_inputs(dataset, cfg)
    print(report.format_text())
    if args.check:
        return 0 if report.ok else 1
    if not report.ok:
        return 1

    project_name = cfg.get("project", {}).get("name", "Spain_PV_BESS")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) if args.output_dir else Path("output") / f"{project_name}_{stamp}"

    try:
        if args.matrix:
            summaries: List[Dict[str, Any]] = []
            combos = [
                ("AC", "pv_only"),
                ("AC", "grid_allowed"),
                ("DC", "pv_only"),
                ("DC", "grid_allowed"),
            ]
            for topo_mode, chg_mode in combos:
                sc_cfg = copy.deepcopy(cfg)
                sc_cfg["topology"]["mode"] = topo_mode
                sc_cfg["charge_mode"]["mode"] = chg_mode
                label = f"{topo_mode}_{chg_mode}"
                summaries.append(run_single(dataset, sc_cfg, out_dir, label))
            comp_file = export_matrix_comparison(out_dir, summaries)
            print(f"\n[OK] Matrix comparison saved to: {comp_file}")
        else:
            label = f"{cfg['topology']['mode']}_{cfg['charge_mode']['mode']}"
            run_single(dataset, cfg, out_dir, label)
    except (SolverError, DataValidationError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
