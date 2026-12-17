"""Excel and JSON exporters for Spain Utility-Scale PV + BESS MILP v1.1."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.milp_core import DispatchResult


def _flatten_dict(d: Dict[str, Any], prefix: str = "") -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            rows.extend(_flatten_dict(v, prefix=key))
        else:
            rows.append({"Parameter": key, "Value": v})
    return rows


def _strip_tz_for_excel(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            out[col] = out[col].astype(str)
    return out


def export_run_results(
    output_dir: str | Path,
    run_label: str,
    cfg: Dict[str, Any],
    baselines: Dict[str, Any],
    dispatch: DispatchResult,
    metrics: Dict[str, Any],
    rolling_gap: Optional[Dict[str, Any]] = None,
    full_ref_audit: Optional[Dict[str, Any]] = None,
    full_ref_window_logs: Optional[List[Any]] = None,
) -> Dict[str, str]:
    """Export single-scenario Excel workbook and JSON summary."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xlsx_path = out_dir / f"{run_label}_results.xlsx"
    json_path = out_dir / f"{run_label}_summary.json"

    summary_df = pd.DataFrame([{"Metric": k, "Value": v} for k, v in metrics["summary"].items()])
    audit_rows = [
        {"Check": k, "Passed": v} for k, v in metrics["audit"]["checks"].items()
    ] + [
        {"Check": k, "Passed": v}
        for k, v in metrics["audit"].items()
        if k not in {"checks"}
    ]
    audit_df = pd.DataFrame(audit_rows)

    win_log_df = pd.DataFrame([asdict(w) for w in dispatch.window_logs])
    cfg_df = pd.DataFrame(_flatten_dict(cfg))

    merged_ts = dispatch.timeseries.copy()
    r0_ts = baselines["r0"]["timeseries"]
    r1_ts = baselines["r1"]["timeseries"]
    merged_ts["R0_Export_AC_MW"] = r0_ts["Export_AC_MW"].values
    merged_ts["R0_Post_Tax_Rev_EUR"] = r0_ts["Post_Tax_Rev_EUR"].values
    merged_ts["R1_Export_AC_MW"] = r1_ts["Export_AC_MW"].values
    merged_ts["R1_Post_Tax_Rev_EUR"] = r1_ts["Post_Tax_Rev_EUR"].values
    for col in metrics["attribution_ts"].columns:
        merged_ts[col] = metrics["attribution_ts"][col].values

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Market_Summary", index=False)
        metrics["monthly"].to_excel(writer, sheet_name="Monthly_Summary", index=False)
        audit_df.to_excel(writer, sheet_name="Acceptance_Audit", index=False)
        if rolling_gap is not None:
            gap_df = pd.DataFrame([{"Metric": k, "Value": v} for k, v in rolling_gap.items()])
            gap_df.to_excel(writer, sheet_name="Rolling_vs_Full", index=False)
        if full_ref_audit is not None:
            full_audit_rows = [
                {"Check": k, "Passed": v} for k, v in full_ref_audit["checks"].items()
            ] + [
                {"Check": k, "Passed": v}
                for k, v in full_ref_audit.items()
                if k not in {"checks"}
            ]
            pd.DataFrame(full_audit_rows).to_excel(writer, sheet_name="Full_Ref_Audit", index=False)
        _strip_tz_for_excel(merged_ts).to_excel(writer, sheet_name="Dispatch_Timeseries", index=False)
        win_log_df.to_excel(writer, sheet_name="Solver_Window_Log", index=False)
        if full_ref_window_logs is not None:
            pd.DataFrame([asdict(w) for w in full_ref_window_logs]).to_excel(
                writer, sheet_name="Full_Ref_Window_Log", index=False
            )
        cfg_df.to_excel(writer, sheet_name="Config_Parameters", index=False)

    payload = {
        "run_label": run_label,
        "summary": metrics["summary"],
        "audit": metrics["audit"],
        "rolling_gap": rolling_gap,
        "full_ref_audit": full_ref_audit,
        "full_ref_window_logs": [asdict(w) for w in full_ref_window_logs] if full_ref_window_logs is not None else None,
        "r0_summary": baselines["r0"]["summary"],
        "r1_summary": baselines["r1"]["summary"],
        "window_logs": [asdict(w) for w in dispatch.window_logs],
        "config": cfg,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    return {"excel": str(xlsx_path), "json": str(json_path)}


def export_matrix_comparison(
    output_dir: str | Path,
    scenario_summaries: List[Dict[str, Any]],
) -> str:
    """Export side-by-side comparison table across multiple topology/charge-mode scenarios."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / "scenario_matrix_comparison.xlsx"
    df = pd.DataFrame(scenario_summaries)
    with pd.ExcelWriter(comp_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Scenario_Comparison", index=False)
    return str(comp_path)
