"""Excel and JSON exporters for Spain Utility-Scale PV + BESS MILP results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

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


def export_run_results(
    output_dir: str | Path,
    run_label: str,
    cfg: Dict[str, Any],
    baseline: Dict[str, Any],
    dispatch: DispatchResult,
    metrics: Dict[str, Any],
) -> Dict[str, str]:
    """Export single-scenario Excel workbook and JSON summary."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xlsx_path = out_dir / f"{run_label}_results.xlsx"
    json_path = out_dir / f"{run_label}_summary.json"

    summary_rows = [{"Metric": k, "Value": v} for k, v in metrics["summary"].items()]
    summary_df = pd.DataFrame(summary_rows)

    base_rows = [{"Metric": k, "Value": v} for k, v in baseline["summary"].items()]
    base_df = pd.DataFrame(base_rows)

    cfg_df = pd.DataFrame(_flatten_dict(cfg))

    # Merge baseline export/curt/rev alongside hybrid dispatch for easy slot-by-slot comparison
    merged_ts = dispatch.timeseries.copy()
    base_ts = baseline["timeseries"]
    for col in [
        "PV_Baseline_Export_MW",
        "PV_Baseline_Tech_Curt_MW",
        "PV_Baseline_Econ_Curt_MW",
        "PV_Baseline_Net_Rev_EUR",
    ]:
        merged_ts[col] = base_ts[col].values

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Market_Summary", index=False)
        metrics["monthly"].to_excel(writer, sheet_name="Monthly_Summary", index=False)
        base_df.to_excel(writer, sheet_name="PV_Baseline_Summary", index=False)
        merged_ts.to_excel(writer, sheet_name="Dispatch_Timeseries", index=False)
        cfg_df.to_excel(writer, sheet_name="Config_Parameters", index=False)

    payload = {
        "run_label": run_label,
        "summary": metrics["summary"],
        "baseline_summary": baseline["summary"],
        "config": cfg,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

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
