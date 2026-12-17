"""CLI entry point for Spain Utility-Scale PV + BESS MILP Optimizer (v1.1)."""

from __future__ import annotations

import argparse
import copy
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.baseline import compute_baselines
from src.data_loader import DataValidationError, deep_merge_config, load_config, load_timeseries
from src.exporter import export_matrix_comparison, export_run_results
from src.input_check import validate_inputs
from src.metrics import compute_metrics, compute_rolling_gap
from src.milp_core import SolverError, solve_dispatch


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "default_config.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Spain Utility-Scale PV + BESS (Hibridacion) MILP Optimizer (v1.1)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_spain_pv_bess.py --input data/sample_input_15min.csv --check
  python run_spain_pv_bess.py --input data/sample_input_15min.csv --config config/catral_phase1.yaml
  python run_spain_pv_bess.py --input data/sample_input_15min.csv --matrix --compare-full
        """,
    )
    parser.add_argument("--input", type=str, required=True, help="Path to CSV or Excel time-series file")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config file")
    parser.add_argument("--sheet", type=str, default="0", help="Excel sheet name or 0-based index (default: 0)")
    parser.add_argument("--dt-hours", type=float, default=None, help="Override timestep hours (0.25 or 1.0)")
    parser.add_argument("--naive-tz", type=str, default="UTC", help="Timezone for naive timestamps (default: UTC)")
    parser.add_argument(
        "--confirm-legacy-pv-dc",
        action="store_true",
        help="Explicitly confirm legacy 'PV_Avail_MW' column is unclipped DC PV availability",
    )

    # Scenario overrides
    parser.add_argument("--topology", type=str, choices=["AC", "DC"], default=None, help="Override topology.mode")
    parser.add_argument("--charge-mode", type=str, choices=["pv_only", "grid_allowed"], default=None, help="Override charge_mode.mode")
    parser.add_argument("--poi-gen-mw", type=float, default=None, help="Override topology.poi_gen_limit_mw")
    parser.add_argument("--power-mw", type=float, default=None, help="Override bess.power_mw")
    parser.add_argument("--energy-mwh", type=float, default=None, help="Override bess.energy_mwh")
    parser.add_argument("--energy-basis", type=str, choices=["rated_cell_dc", "usable_cell_dc", "deliverable_ac"], default=None)
    parser.add_argument("--power-basis", type=str, choices=["pcs_ac", "bus_dc", "battery_dc"], default=None)
    parser.add_argument("--ivpee-mode", type=str, choices=["reference_year", "calendar", "fixed"], default=None)
    parser.add_argument("--reference-year", type=int, default=None)
    parser.add_argument("--solve-mode", type=str, choices=["rolling_2d", "full"], default=None, help="Override solver.solve_mode")
    parser.add_argument("--solver", type=str, choices=["highs", "cbc"], default=None, help="Override solver.name")

    # Execution controls
    parser.add_argument("--check", action="store_true", help="Run input & config diagnostic checks only")
    parser.add_argument("--matrix", action="store_true", help="Run all 4 combinations: AC/DC x pv_only/grid_allowed")
    parser.add_argument("--compare-full", action="store_true", help="Also run full-horizon reference solve to compute rolling gap")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory path")
    return parser.parse_args()


def _apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {
        "topology": {},
        "charge_mode": {},
        "bess": {},
        "market": {},
        "solver": {},
    }
    if args.topology is not None:
        overrides["topology"]["mode"] = args.topology
    if args.poi_gen_mw is not None:
        overrides["topology"]["poi_gen_limit_mw"] = args.poi_gen_mw
    if args.charge_mode is not None:
        overrides["charge_mode"]["mode"] = args.charge_mode
    if args.power_mw is not None:
        overrides["bess"]["power_mw"] = args.power_mw
    if args.energy_mwh is not None:
        overrides["bess"]["energy_mwh"] = args.energy_mwh
    if args.energy_basis is not None:
        overrides["bess"]["energy_basis"] = args.energy_basis
    if args.power_basis is not None:
        overrides["bess"]["power_basis"] = args.power_basis
    if args.ivpee_mode is not None:
        overrides["market"]["ivpee_mode"] = args.ivpee_mode
    if args.reference_year is not None:
        overrides["market"]["reference_year"] = args.reference_year
    if args.solve_mode is not None:
        overrides["solver"]["solve_mode"] = args.solve_mode
    if args.solver is not None:
        overrides["solver"]["name"] = args.solver
    return deep_merge_config(cfg, overrides)


def _print_summary(label: str, summary: Dict[str, Any], rolling_gap: Optional[Dict[str, Any]]) -> None:
    print(f"\n--- Scenario: {label} ({summary['topology_mode']} | {summary['charge_mode']}) ---")
    print(
        f"  Solver: {summary['solver_backend']} ({summary['solve_mode_actual']}), "
        f"status={summary['solver_status']}, blocks={summary['blocks_solved']}, "
        f"time={summary['solve_time_sec']:.2f}s, audit_pass={summary['acceptance_audit_passed']}"
    )
    print(f"  IVPEE: {summary['ivpee_mode']} (applied: {summary['ivpee_rates_applied']}) | Tax: {summary['ivpee_tax_eur']:.2f} EUR")
    print(
        f"  R0 (Original PV):       {summary['r0_original_post_tax_eur']:10.2f} EUR "
        f"(pre-tax: {summary['r0_original_pre_tax_eur']:.2f})"
    )
    print(
        f"  R1 (No-BESS Target):    {summary['r1_no_bess_post_tax_eur']:10.2f} EUR "
        f"(Delta_Topo: {summary['delta_r_topology_post_tax_eur']:+.2f})"
    )
    print(
        f"  R2 (Hybrid Total):      {summary['r2_hybrid_post_tax_eur']:10.2f} EUR "
        f"(Delta_BESS: {summary['delta_r_bess_post_tax_eur']:+.2f} | Delta_Total: {summary['delta_r_total_post_tax_eur']:+.2f})"
    )
    print(
        f"  Attribution (MWh AC):   U1_clip={summary['u1_inv_clip_recovery_mwh']:.2f}, "
        f"U2_poi={summary['u2_poi_limit_recovery_mwh']:.2f}, U3_flag={summary['u3_grid_flag_recovery_mwh']:.2f}, "
        f"U4_econ={summary['u4_econ_curt_recovery_mwh']:.2f}, Shift={summary['pv_normal_shift_mwh']:.2f}"
    )
    print(
        f"  SOC (start->end):       {summary['soc_start_mwh']:.3f} -> {summary['soc_end_mwh']:.3f} MWh "
        f"(dE={summary['delta_soc_mwh']:+.5f}) | Cycles: {summary['equiv_cycles']:.2f} ({summary['cycle_side']}/{summary['cycle_basis']})"
    )
    if rolling_gap is not None:
        if rolling_gap["gap_valid"]:
            r2_pct = f"{rolling_gap['r2_gap_pct']:.2f}%" if rolling_gap["r2_gap_pct"] is not None else "N/A"
            b_pct = f"{rolling_gap['delta_r_bess_gap_pct']:.2f}%" if rolling_gap["delta_r_bess_gap_pct"] is not None else "N/A"
            print(
                f"  Rolling vs Full Gap:    R2_gap={rolling_gap['r2_gap_eur']:+.2f} EUR ({r2_pct}) | "
                f"BESS_gap={rolling_gap['delta_r_bess_gap_eur']:+.2f} EUR ({b_pct}) "
                f"[ref_verified={rolling_gap['full_reference_verified']}]"
            )
        else:
            print(
                f"  Rolling vs Full Gap:    N/A (invalid: {rolling_gap['gap_invalid_reason']})"
            )


def run_single(
    dataset,
    cfg: Dict[str, Any],
    out_dir: Path,
    label: str,
    compare_full: bool = False,
) -> tuple[Dict[str, Any], bool]:
    report = validate_inputs(dataset, cfg)
    if not report.ok:
        print(report.format_text())
        raise DataValidationError(f"Validation failed for scenario '{label}'.")

    baselines = compute_baselines(dataset, cfg)
    dispatch = solve_dispatch(dataset, cfg)
    metrics = compute_metrics(dataset, cfg, baselines, dispatch)

    rolling_gap: Optional[Dict[str, Any]] = None
    full_ref_audit: Optional[Dict[str, Any]] = None
    full_ref_logs = None
    scenario_passed = bool(metrics["audit"]["all_passed"])

    if compare_full and dispatch.solve_mode != "full":
        full_dispatch = solve_dispatch(dataset, cfg, solve_mode_override="full")
        full_metrics = compute_metrics(dataset, cfg, baselines, full_dispatch)
        rolling_gap = compute_rolling_gap(metrics, dispatch, full_metrics, full_dispatch)
        full_ref_audit = full_metrics["audit"]
        full_ref_logs = full_dispatch.window_logs
        scenario_passed = scenario_passed and bool(full_metrics["audit"]["all_passed"])

    files = export_run_results(
        out_dir,
        label,
        cfg,
        baselines,
        dispatch,
        metrics,
        rolling_gap=rolling_gap,
        full_ref_audit=full_ref_audit,
        full_ref_window_logs=full_ref_logs,
    )
    _print_summary(label, metrics["summary"], rolling_gap)
    print(f"  Saved: {files['excel']}")
    if not scenario_passed:
        print(f"  [FAIL] Scenario '{label}' did NOT pass acceptance audit!", file=sys.stderr)

    row = dict(metrics["summary"])
    if rolling_gap is not None:
        row["rolling_gap_valid"] = rolling_gap["gap_valid"]
        row["rolling_gap_invalid_reason"] = rolling_gap["gap_invalid_reason"]
        row["r2_gap_vs_full_eur"] = rolling_gap["r2_gap_eur"]
        row["r2_gap_vs_full_pct"] = rolling_gap["r2_gap_pct"]
        row["delta_r_bess_gap_vs_full_eur"] = rolling_gap["delta_r_bess_gap_eur"]
        row["delta_r_bess_gap_vs_full_pct"] = rolling_gap["delta_r_bess_gap_pct"]
    return row, scenario_passed


def main() -> int:
    args = parse_args()
    sheet: str | int = int(args.sheet) if args.sheet.isdigit() else args.sheet

    try:
        base_cfg = load_config(args.config)
        cfg = _apply_cli_overrides(base_cfg, args)
        tz = str(cfg.get("project", {}).get("timezone", "Europe/Madrid"))
        confirm_legacy = bool(
            args.confirm_legacy_pv_dc or cfg.get("project", {}).get("confirm_legacy_pv_dc", False)
        )
        dataset = load_timeseries(
            args.input,
            sheet_name=sheet,
            dt_hours_override=args.dt_hours,
            timezone=tz,
            naive_tz=args.naive_tz,
            confirm_legacy_pv_dc=confirm_legacy,
        )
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

    all_passed = True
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
                row, passed = run_single(dataset, sc_cfg, out_dir, label, compare_full=args.compare_full)
                summaries.append(row)
                all_passed = all_passed and passed
            comp_file = export_matrix_comparison(out_dir, summaries)
            print(f"\n[OK] Matrix comparison saved to: {comp_file}")
        else:
            label = f"{cfg['topology']['mode']}_{cfg['charge_mode']['mode']}"
            _, all_passed = run_single(dataset, cfg, out_dir, label, compare_full=args.compare_full)
    except (SolverError, DataValidationError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if not all_passed:
        print("[ERROR] Acceptance audit failed for one or more scenarios (exiting with code 2).", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
