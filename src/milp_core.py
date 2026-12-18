"""Core MILP optimization engine for Spain Utility-Scale PV + BESS (v1.1.1).

Implements:
- Unified DC unclipped PV source D_t for both AC and DC coupled topologies
- Port-aware BESS energy_basis & power_basis, single efficiency accounting per stage
- Europe/Madrid local trading-day rolling horizon (window_days=2, step_days=1) + full mode
- Terminal SOC closure (default e_0 = e_T = SOC_min * E_rated) + lookback/fallback with active/superseded audit logs
- Strict solver verification for HiGHS (native status + mip_gap) and CBC (parsed native log; unverified if unavailable)
"""

from __future__ import annotations

import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pulp

from src.data_loader import TimeSeriesDataset
from src.pricing import (
    ResolvedBessPhysics,
    _resolve_nonneg_limit,
    compute_market_prices,
    resolve_bess_physics,
    resolve_poi_limits,
)


class SolverError(RuntimeError):
    """Raised when the MILP solver fails to find a feasible or verified solution."""


@dataclass
class WindowLog:
    """Per-window solver audit record with lookback/superseded tracking."""

    window_idx: int
    backend: str
    fallback_reason: str
    start_idx: int
    end_idx: int
    commit_start_idx: int
    commit_end_idx: int
    n_window_slots: int
    n_commit_slots: int
    start_local: str
    end_local: str
    status: str
    sol_status: str
    native_status: str
    configured_mip_gap: float
    actual_mip_gap: Optional[float]
    verified_optimal: bool
    active_in_final: bool
    superseded_by_window: Optional[int]
    solve_time_sec: float
    note: str = ""


@dataclass
class DispatchResult:
    """Solved dispatch time-series, solver metadata, and per-window logs."""

    timeseries: pd.DataFrame
    solver_name: str
    requested_solver: str
    solver_fallback_reason: str
    solve_mode: str
    actual_solve_mode: str
    status: str
    all_windows_verified_optimal: bool
    configured_mip_gap: float
    max_mip_gap: Optional[float]
    solve_time_sec: float
    recomputed_net_rev_eur: float
    recomputed_pre_tax_rev_eur: float
    blocks_solved: int
    lookback_events: int
    used_full_fallback: bool
    slot_coverage_exact: bool
    window_logs: List[WindowLog] = field(default_factory=list)


_NUM_RE = r"([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"


def parse_cbc_log(
    log_text: Optional[str],
    has_binaries: bool,
    mip_gap_limit: float,
) -> tuple[str, Optional[float], bool]:
    """Parse CBC native log for termination status, real relative MIP gap, and optimality proof.

    Returns (native_status, actual_mip_gap, verified_optimal).
    If log is unavailable or lacks verifiable bound/termination proof, returns (..., None, False).
    """
    if not log_text or not log_text.strip():
        return "cbc:log_unavailable", None, False

    res_match = re.search(r"Result\s*-\s*(.+)", log_text)
    if not res_match:
        # Pure LP (no integer variables) in CBC outputs "Optimal - objective value ..." / "Optimal objective ..."
        if not has_binaries:
            lower_all = log_text.lower()
            if any(bad in lower_all for bad in ("infeasible", "unbounded", "stopped")):
                return "cbc:lp_non_optimal", None, False
            lp_opt = re.search(
                rf"(?:Optimal\s*-\s*objective value|Optimal objective)\s+{_NUM_RE}",
                log_text,
            )
            if lp_opt:
                return "cbc:lp_optimal", 0.0, True
        return "cbc:result_not_found", None, False

    result_line = res_match.group(1).strip()
    native_status = f"cbc:{result_line}"

    obj_match = re.search(rf"Objective value:\s*{_NUM_RE}", log_text)
    bnd_match = re.search(rf"(?:Lower|Upper) bound:\s*{_NUM_RE}", log_text)
    obj_val = float(obj_match.group(1)) if obj_match else None
    bnd_val = float(bnd_match.group(1)) if bnd_match else None

    if not has_binaries:
        if "optimal solution found" in result_line.lower():
            return native_status, 0.0, True
        return native_status, None, False

    lower_res = result_line.lower()
    if "stopped" in lower_res or "infeasible" in lower_res or "unbounded" in lower_res:
        gap = (
            abs(bnd_val - obj_val) / max(abs(obj_val), 1e-10)
            if (obj_val is not None and bnd_val is not None)
            else None
        )
        return native_status, gap, False

    if "optimal solution found" in lower_res:
        if "within gap tolerance" in lower_res:
            if obj_val is not None and bnd_val is not None:
                gap = abs(bnd_val - obj_val) / max(abs(obj_val), 1e-10)
                return native_status, gap, bool(gap <= mip_gap_limit + 1e-9)
            return native_status, None, False
        # Exact optimal proven by CBC
        if obj_val is not None and bnd_val is not None:
            gap = abs(bnd_val - obj_val) / max(abs(obj_val), 1e-10)
            return native_status, gap, bool(gap <= mip_gap_limit + 1e-9)
        return native_status, 0.0, True

    return native_status, None, False


def _build_solver(
    solver_cfg: Dict[str, Any],
    cbc_log_path: Optional[str] = None,
) -> tuple[pulp.LpSolver, str, str]:
    """Return (solver_instance, actual_backend_name, fallback_reason)."""
    requested = str(solver_cfg.get("name", "highs")).lower()
    raw_tl = solver_cfg.get("time_limit_sec", 180)
    if raw_tl is None or isinstance(raw_tl, bool):
        raise ValueError(f"solver.time_limit_sec must be a finite number > 0, got {raw_tl!r}.")
    tl_val = float(raw_tl)
    if not np.isfinite(tl_val) or tl_val <= 0.0:
        raise ValueError(f"solver.time_limit_sec must be finite and > 0, got {raw_tl!r}.")
    time_limit = tl_val
    mip_gap = _resolve_nonneg_limit(solver_cfg.get("mip_gap"), 0.001, "solver.mip_gap")
    verbose = bool(solver_cfg.get("verbose", False))

    if requested == "highs":
        try:
            kwargs: Dict[str, Any] = {"msg": verbose, "timeLimit": time_limit}
            if mip_gap >= 0.0:
                kwargs["gapRel"] = mip_gap
            solver = pulp.HiGHS(**kwargs)
            if solver.available():
                return solver, "highs", ""
            fallback_reason = "HiGHS unavailable; fell back to CBC"
        except Exception as exc:
            fallback_reason = f"HiGHS init error ({exc}); fell back to CBC"
    else:
        fallback_reason = ""

    kwargs = {"msg": verbose, "timeLimit": time_limit}
    if mip_gap >= 0.0:
        kwargs["gapRel"] = mip_gap
    if cbc_log_path:
        kwargs["logPath"] = cbc_log_path
    return pulp.PULP_CBC_CMD(**kwargs), "cbc", fallback_reason


def _extract_solver_diagnostics(
    prob: pulp.LpProblem,
    backend: str,
    has_binaries: bool,
    mip_gap_limit: float,
    cbc_log_text: Optional[str] = None,
) -> tuple[str, str, str, Optional[float], bool]:
    """Inspect PuLP status, sol_status, native termination status, and actual MIP gap."""
    status_str = pulp.LpStatus.get(prob.status, str(prob.status))
    sol_status_str = pulp.LpSolution.get(prob.sol_status, str(prob.sol_status))
    is_pulp_opt = (prob.status == pulp.LpStatusOptimal) and (
        prob.sol_status == pulp.LpSolutionOptimal
    )

    if backend == "highs" and getattr(prob, "solverModel", None) is not None:
        h = prob.solverModel
        native_status = status_str
        actual_gap: Optional[float] = 0.0 if not has_binaries else None
        try:
            native_status = str(h.getModelStatus())
        except Exception:
            native_status = status_str
        try:
            info = h.getInfo()
            raw_gap = getattr(info, "mip_gap", None)
            if not has_binaries:
                actual_gap = 0.0
            elif raw_gap is not None and np.isfinite(float(raw_gap)):
                actual_gap = abs(float(raw_gap))
        except Exception:
            pass

        is_native_opt = "kOptimal" in native_status
        gap_ok = (actual_gap is not None) and (actual_gap <= mip_gap_limit + 1e-9)
        verified_optimal = bool(is_native_opt and is_pulp_opt and gap_ok)
        return status_str, sol_status_str, native_status, actual_gap, verified_optimal

    if backend == "cbc":
        native_status, actual_gap, cbc_ok = parse_cbc_log(cbc_log_text, has_binaries, mip_gap_limit)
        verified_optimal = bool(is_pulp_opt and cbc_ok)
        return status_str, sol_status_str, native_status, actual_gap, verified_optimal

    return status_str, sol_status_str, f"{backend}:{status_str}", None, False


def _solve_pulp_problem(prob: pulp.LpProblem, solver: pulp.LpSolver) -> None:
    """Thin wrapper around prob.solve(solver) for clean testability."""
    prob.solve(solver)


def _solve_window(
    ts_local: pd.DatetimeIndex,
    pv_dc: np.ndarray,
    pricing: Dict[str, np.ndarray],
    g_bar: np.ndarray,
    m_bar: np.ndarray,
    h_max_export: np.ndarray,
    curt_flag: np.ndarray,
    dt: float,
    cfg: Dict[str, Any],
    phys: ResolvedBessPhysics,
    soc_init_mwh: float,
    is_final_window: bool,
    solver_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Build and solve one contiguous MILP window."""
    t_start = time.perf_counter()
    T = len(pv_dc)

    topo = cfg["topology"]
    topo_mode = phys.topology_mode
    allow_econ_curt = bool(cfg["market"].get("allow_economic_curtailment", True))
    if "deg_cost_eur_mwh" in cfg["bess"] and cfg["bess"]["deg_cost_eur_mwh"] is None:
        raise ValueError("bess.deg_cost_eur_mwh must not be null.")
    c_deg = _resolve_nonneg_limit(cfg["bess"].get("deg_cost_eur_mwh"), 0.0, "bess.deg_cost_eur_mwh")
    raw_cyc = cfg["bess"].get("max_daily_cycles")
    max_daily_cycles = (
        None if raw_cyc is None else _resolve_nonneg_limit(raw_cyc, 0.0, "bess.max_daily_cycles")
    )

    enforce_mutex = bool(solver_cfg.get("enforce_mutex", True))
    if "mip_gap" in solver_cfg and solver_cfg["mip_gap"] is None:
        raise ValueError("solver.mip_gap must not be null.")
    mip_gap_limit = _resolve_nonneg_limit(solver_cfg.get("mip_gap"), 0.001, "solver.mip_gap")
    wt_policy = str(solver_cfg.get("window_terminal_policy", "free")).lower()
    raw_salvage = solver_cfg.get("terminal_salvage_eur_mwh", 0.0)
    if raw_salvage is None or isinstance(raw_salvage, bool):
        raise ValueError(f"solver.terminal_salvage_eur_mwh must be finite numeric, got {raw_salvage!r}.")
    salvage_val = float(raw_salvage)
    if not np.isfinite(salvage_val):
        raise ValueError(f"solver.terminal_salvage_eur_mwh must be finite, got {raw_salvage!r}.")
    wt_target_soc = solver_cfg.get("terminal_target_soc")
    if wt_policy == "target_soc" and wt_target_soc is not None:
        if isinstance(wt_target_soc, bool):
            raise ValueError(f"solver.terminal_target_soc must be numeric, got {wt_target_soc!r}.")
        wt_tgt_f = float(wt_target_soc)
        if not np.isfinite(wt_tgt_f) or not (phys.soc_min - 1e-9 <= wt_tgt_f <= phys.soc_max + 1e-9):
            raise ValueError(
                f"solver.terminal_target_soc={wt_target_soc!r} outside [{phys.soc_min}, {phys.soc_max}]."
            )

    pi_t = pricing["net_export_post_tax"]
    p_imp_t = pricing["net_import_cost"]

    prob = pulp.LpProblem("Spain_Utility_PV_BESS_v1_1", pulp.LpMaximize)

    e_var = [
        pulp.LpVariable(f"e_{t}", lowBound=phys.soc_min_mwh, upBound=phys.soc_max_mwh)
        for t in range(T)
    ]

    has_binaries = False
    obj_terms = []

    if topo_mode == "AC":
        eta_pv_inv = float(topo.get("pv_inverter_eff", 0.985))
        p_pv_inv = _resolve_nonneg_limit(
            topo.get("pv_inverter_ac_limit_mw"),
            float(topo["poi_gen_limit_mw"]),
            "topology.pv_inverter_ac_limit_mw",
        )
        pv_ac_avail = np.minimum(eta_pv_inv * pv_dc, p_pv_inv)

        x_var = [
            pulp.LpVariable(f"x_{t}", lowBound=0.0, upBound=float(min(pv_ac_avail[t], g_bar[t])))
            for t in range(T)
        ]
        y_var = [
            pulp.LpVariable(
                f"y_{t}",
                lowBound=0.0,
                upBound=float(min(pv_ac_avail[t], phys.p_ch_limit_mw)) if phys.active else 0.0,
            )
            for t in range(T)
        ]
        c_var = [
            pulp.LpVariable(f"c_{t}", lowBound=0.0, upBound=float(pv_ac_avail[t]))
            for t in range(T)
        ]
        m_var = [
            pulp.LpVariable(
                f"m_{t}",
                lowBound=0.0,
                upBound=float(min(m_bar[t], phys.p_ch_limit_mw)) if phys.active else 0.0,
            )
            for t in range(T)
        ]
        d_var = [
            pulp.LpVariable(
                f"d_{t}",
                lowBound=0.0,
                upBound=float(min(phys.p_dis_limit_mw, g_bar[t])) if phys.active else 0.0,
            )
            for t in range(T)
        ]

        u_var = (
            [pulp.LpVariable(f"u_{t}", cat="Binary") for t in range(T)]
            if (enforce_mutex and phys.active)
            else None
        )
        v_var = [
            pulp.LpVariable(f"v_{t}", cat="Binary")
            if (enforce_mutex and phys.active and m_bar[t] > 1e-9 and g_bar[t] > 1e-9)
            else None
            for t in range(T)
        ]
        if u_var is not None or any(v is not None for v in v_var):
            has_binaries = True

        for t in range(T):
            s_t = x_var[t] + d_var[t]
            ch_ac_t = y_var[t] + m_var[t]
            C_t = phys.eta_ch_ac * ch_ac_t
            B_t = (1.0 / phys.eta_dis_ac) * d_var[t]

            prob += x_var[t] + y_var[t] + c_var[t] == float(pv_ac_avail[t]), f"pv_bal_{t}"
            if not allow_econ_curt:
                prob += x_var[t] + y_var[t] >= float(h_max_export[t]), f"no_econ_curt_{t}"

            if phys.active:
                if u_var is not None:
                    prob += ch_ac_t <= phys.p_ch_limit_mw * u_var[t], f"ch_cap_{t}"
                    prob += d_var[t] <= phys.p_dis_limit_mw * (1 - u_var[t]), f"dis_cap_{t}"
                else:
                    prob += ch_ac_t <= phys.p_ch_limit_mw, f"ch_cap_{t}"
                    prob += d_var[t] <= phys.p_dis_limit_mw, f"dis_cap_{t}"

            if v_var[t] is not None:
                prob += s_t <= float(g_bar[t]) * v_var[t], f"poi_exp_{t}"
                prob += m_var[t] <= float(m_bar[t]) * (1 - v_var[t]), f"poi_imp_{t}"
            else:
                prob += s_t <= float(g_bar[t]), f"poi_exp_{t}"
                if m_bar[t] <= 1e-9:
                    prob += m_var[t] == 0.0, f"poi_imp_zero_{t}"

            e_prev = soc_init_mwh if t == 0 else e_var[t - 1]
            if phys.active:
                prob += e_var[t] == e_prev + (C_t - B_t) * dt, f"soc_{t}"
            else:
                prob += e_var[t] == e_prev, f"soc_{t}"

            obj_terms.append(
                float(pi_t[t]) * dt * s_t
                - float(p_imp_t[t]) * dt * m_var[t]
                - c_deg * dt * d_var[t]
            )

        B_exprs = [(1.0 / phys.eta_dis_ac) * d_var[t] for t in range(T)]

    elif topo_mode == "DC":
        eta_i = phys.eta_inv
        eta_r = phys.eta_rect
        eta_dc_ch = phys.eta_dcdc_ch
        eta_dc_dis = phys.eta_dcdc_dis
        eta_b_ch = phys.eta_batt_ch
        eta_b_dis = phys.eta_batt_dis

        if phys.power_basis == "bus_dc":
            p_bus_ch_max = phys.p_ch_limit_mw
            p_dis_ac_max = phys.p_dis_limit_mw * eta_i
        elif phys.power_basis == "battery_dc":
            p_bus_ch_max = phys.p_ch_limit_mw / eta_dc_ch
            p_dis_ac_max = phys.p_dis_limit_mw * eta_dc_dis * eta_i
        elif phys.power_basis == "pcs_ac":
            p_bus_ch_max = phys.p_ch_limit_mw * eta_r
            p_dis_ac_max = phys.p_dis_limit_mw
        else:
            raise ValueError(f"Unsupported DC power_basis: {phys.power_basis}")

        z_var = [
            pulp.LpVariable(f"z_{t}", lowBound=0.0, upBound=float(min(pv_dc[t], g_bar[t] / eta_i)))
            for t in range(T)
        ]
        y_var = [
            pulp.LpVariable(
                f"y_{t}",
                lowBound=0.0,
                upBound=float(min(pv_dc[t], p_bus_ch_max)) if phys.active else 0.0,
            )
            for t in range(T)
        ]
        c_var = [
            pulp.LpVariable(f"c_{t}", lowBound=0.0, upBound=float(pv_dc[t]))
            for t in range(T)
        ]
        m_var = [
            pulp.LpVariable(
                f"m_{t}",
                lowBound=0.0,
                upBound=float(min(m_bar[t], p_bus_ch_max / eta_r)) if phys.active else 0.0,
            )
            for t in range(T)
        ]
        d_var = [
            pulp.LpVariable(
                f"d_{t}",
                lowBound=0.0,
                upBound=float(min(p_dis_ac_max, g_bar[t])) if phys.active else 0.0,
            )
            for t in range(T)
        ]

        u_var = (
            [pulp.LpVariable(f"u_{t}", cat="Binary") for t in range(T)]
            if (enforce_mutex and phys.active)
            else None
        )
        v_var = [
            pulp.LpVariable(f"v_{t}", cat="Binary")
            if (enforce_mutex and phys.active and m_bar[t] > 1e-9 and g_bar[t] > 1e-9)
            else None
            for t in range(T)
        ]
        if u_var is not None or any(v is not None for v in v_var):
            has_binaries = True

        inv_dis_factor = 1.0 / (eta_i * eta_dc_dis * eta_b_dis)
        ch_cell_factor = eta_b_ch * eta_dc_ch

        for t in range(T):
            x_t = eta_i * z_var[t]
            s_t = x_t + d_var[t]
            a_t = y_var[t] + eta_r * m_var[t]
            C_t = ch_cell_factor * a_t
            B_t = inv_dis_factor * d_var[t]

            prob += z_var[t] + y_var[t] + c_var[t] == float(pv_dc[t]), f"pv_bal_{t}"
            if not allow_econ_curt:
                prob += x_t + eta_i * y_var[t] >= float(h_max_export[t]), f"no_econ_curt_{t}"

            if phys.active:
                if u_var is not None:
                    prob += a_t <= p_bus_ch_max * u_var[t], f"ch_cap_{t}"
                    prob += d_var[t] <= p_dis_ac_max * (1 - u_var[t]), f"dis_cap_{t}"
                else:
                    prob += a_t <= p_bus_ch_max, f"ch_cap_{t}"
                    prob += d_var[t] <= p_dis_ac_max, f"dis_cap_{t}"

            if v_var[t] is not None:
                prob += s_t <= float(g_bar[t]) * v_var[t], f"poi_exp_{t}"
                prob += m_var[t] <= float(m_bar[t]) * (1 - v_var[t]), f"poi_imp_{t}"
            else:
                prob += s_t <= float(g_bar[t]), f"poi_exp_{t}"
                if m_bar[t] <= 1e-9:
                    prob += m_var[t] == 0.0, f"poi_imp_zero_{t}"

            e_prev = soc_init_mwh if t == 0 else e_var[t - 1]
            if phys.active:
                prob += e_var[t] == e_prev + (C_t - B_t) * dt, f"soc_{t}"
            else:
                prob += e_var[t] == e_prev, f"soc_{t}"

            obj_terms.append(
                float(pi_t[t]) * dt * s_t
                - float(p_imp_t[t]) * dt * m_var[t]
                - c_deg * dt * d_var[t]
            )

        B_exprs = [inv_dis_factor * d_var[t] for t in range(T)]
    else:
        raise ValueError(f"Unsupported topology mode: {topo_mode}")

    if phys.active:
        if is_final_window:
            if phys.soc_end_mode == "equal":
                prob += e_var[T - 1] == phys.soc_end_target_mwh, "soc_terminal_eq"
            elif phys.soc_end_mode == "min":
                prob += e_var[T - 1] >= phys.soc_end_target_mwh, "soc_terminal_min"
        else:
            if wt_policy == "salvage_value" and abs(salvage_val) > 1e-12:
                obj_terms.append(salvage_val * e_var[T - 1])
            elif wt_policy == "target_soc":
                tgt = phys.soc_init_mwh if wt_target_soc is None else float(wt_target_soc) * phys.e_rated_mwh
                prob += e_var[T - 1] == tgt, "window_target_soc"

    if max_daily_cycles is not None and phys.active:
        n_cyc = float(max_daily_cycles)
        daily_lim_mwh = n_cyc * phys.cycle_ref_mwh
        local_dates = ts_local.date
        for d_idx, d_val in enumerate(pd.unique(local_dates)):
            idxs = np.flatnonzero(local_dates == d_val)
            if phys.cycle_side == "cell_dc":
                prob += (
                    pulp.lpSum(B_exprs[int(i)] * dt for i in idxs) <= daily_lim_mwh,
                    f"daily_cyc_{d_idx}",
                )
            else:
                prob += (
                    pulp.lpSum(d_var[int(i)] * dt for i in idxs) <= daily_lim_mwh,
                    f"daily_cyc_{d_idx}",
                )

    prob += pulp.lpSum(obj_terms), "Window_Net_Market_Revenue"

    # Prepare solver (attach temporary logPath when using CBC so real MIP gap is parsed)
    cbc_log_file: Optional[str] = None
    cbc_log_text: Optional[str] = None
    try:
        # First probe which backend will be used
        _, probe_backend, _ = _build_solver(solver_cfg)
        if probe_backend == "cbc":
            fd, cbc_log_file = tempfile.mkstemp(prefix="solbess_cbc_", suffix=".log")
            os.close(fd)
        solver, backend, fallback_reason = _build_solver(solver_cfg, cbc_log_path=cbc_log_file)
        _solve_pulp_problem(prob, solver)
        if backend == "cbc" and cbc_log_file and os.path.exists(cbc_log_file):
            with open(cbc_log_file, "r", encoding="utf-8", errors="replace") as lf:
                cbc_log_text = lf.read()
    finally:
        if cbc_log_file and os.path.exists(cbc_log_file):
            try:
                os.remove(cbc_log_file)
            except OSError:
                pass

    elapsed = time.perf_counter() - t_start
    status_str, sol_status_str, native_status, actual_gap, verified_opt = (
        _extract_solver_diagnostics(prob, backend, has_binaries, mip_gap_limit, cbc_log_text=cbc_log_text)
    )

    if status_str in {"Infeasible", "Unbounded", "Undefined"} or prob.sol_status in {
        pulp.LpSolutionInfeasible,
        pulp.LpSolutionNoSolutionFound,
        pulp.LpSolutionUnbounded,
    }:
        return {
            "feasible": False,
            "backend": backend,
            "fallback_reason": fallback_reason,
            "status": status_str,
            "sol_status": sol_status_str,
            "native_status": native_status,
            "actual_mip_gap": actual_gap,
            "verified_optimal": False,
            "solve_time_sec": elapsed,
        }

    def _vals(vlist: List[pulp.LpVariable]) -> np.ndarray:
        return np.array([float(pulp.value(v) or 0.0) for v in vlist], dtype=float)

    y_val = _vals(y_var)
    c_val = _vals(c_var)
    m_val = _vals(m_var)
    d_val = _vals(d_var)
    e_val = _vals(e_var)

    if topo_mode == "AC":
        x_val = _vals(x_var)
        z_val = np.zeros(T, dtype=float)
        cell_ch_mw = phys.eta_ch_ac * (y_val + m_val)
        cell_dis_mw = (1.0 / phys.eta_dis_ac) * d_val
        pv_to_bess_ac_eq = y_val
    else:
        z_val = _vals(z_var)
        x_val = phys.eta_inv * z_val
        a_val = y_val + phys.eta_rect * m_val
        cell_ch_mw = phys.eta_batt_ch * phys.eta_dcdc_ch * a_val
        cell_dis_mw = (1.0 / phys.eta_out) * d_val
        pv_to_bess_ac_eq = phys.eta_inv * y_val

    s_val = x_val + d_val

    return {
        "feasible": True,
        "backend": backend,
        "fallback_reason": fallback_reason,
        "status": status_str,
        "sol_status": sol_status_str,
        "native_status": native_status,
        "actual_mip_gap": actual_gap,
        "verified_optimal": verified_opt,
        "solve_time_sec": elapsed,
        "pv_to_grid_ac_mw": x_val,
        "pv_to_inv_dc_mw": z_val,
        "pv_to_bess_mw": y_val,
        "pv_to_bess_ac_equiv_mw": pv_to_bess_ac_eq,
        "pv_curt_bus_mw": c_val,
        "grid_to_bess_ac_mw": m_val,
        "bess_discharge_ac_mw": d_val,
        "poi_export_ac_mw": s_val,
        "cell_charge_mw": cell_ch_mw,
        "cell_discharge_mw": cell_dis_mw,
        "soc_mwh": e_val,
    }


def _compute_h_max_export(dataset: TimeSeriesDataset, cfg: Dict[str, Any], poi: Dict[str, np.ndarray]) -> np.ndarray:
    pv_dc = np.clip(dataset.df["PV_DC_Avail_MW"].to_numpy(dtype=float), 0.0, None)
    topo = cfg["topology"]
    topo_mode = str(topo["mode"]).upper()
    if topo_mode == "AC":
        p_pv_inv = _resolve_nonneg_limit(
            topo.get("pv_inverter_ac_limit_mw"),
            float(topo["poi_gen_limit_mw"]),
            "topology.pv_inverter_ac_limit_mw",
        )
        a_t = np.minimum(float(topo.get("pv_inverter_eff", 0.985)) * pv_dc, p_pv_inv)
        return np.minimum(a_t, poi["g_bar"])
    eta_i = float(topo.get("shared_inverter_eff", 0.985))
    return np.minimum(eta_i * pv_dc, poi["g_bar"])


def solve_dispatch(
    dataset: TimeSeriesDataset,
    cfg: Dict[str, Any],
    solve_mode_override: Optional[str] = None,
) -> DispatchResult:
    """Solve PV+BESS dispatch via rolling_2d (Europe/Madrid trading days) or full-horizon MILP."""
    t0 = time.perf_counter()
    df = dataset.df
    dt = dataset.dt_hours
    T = dataset.n_slots

    pv_dc = np.clip(df["PV_DC_Avail_MW"].to_numpy(dtype=float), 0.0, None)
    da_price = df["DA_Price_EUR_MWh"].to_numpy(dtype=float)
    pricing = compute_market_prices(da_price, dataset.ts_local, cfg["market"])
    poi = resolve_poi_limits(dataset, cfg)
    phys = resolve_bess_physics(cfg)
    h_max_export = _compute_h_max_export(dataset, cfg, poi)

    solver_cfg = cfg.get("solver", {})
    requested_solver = str(solver_cfg.get("name", "highs")).lower()
    if "mip_gap" in solver_cfg and solver_cfg["mip_gap"] is None:
        raise ValueError("solver.mip_gap must not be null.")
    configured_mip_gap = _resolve_nonneg_limit(solver_cfg.get("mip_gap"), 0.001, "solver.mip_gap")
    solve_mode = str(solve_mode_override or solver_cfg.get("solve_mode", "rolling_2d")).lower()

    raw_win = solver_cfg.get("window_days", 2)
    raw_step = solver_cfg.get("step_days", 1)
    if isinstance(raw_win, bool) or not isinstance(raw_win, int) or raw_win < 1:
        raise ValueError(f"solver.window_days must be a positive integer, got {raw_win!r}.")
    if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 1:
        raise ValueError(f"solver.step_days must be a positive integer, got {raw_step!r}.")
    if raw_step > raw_win:
        raise ValueError(f"solver.step_days ({raw_step}) must be <= solver.window_days ({raw_win}).")
    window_days = raw_win
    step_days = raw_step

    local_dates = dataset.ts_local.date
    unique_dates = list(pd.unique(local_dates))
    day_bounds: List[tuple[int, int]] = []
    for d_val in unique_dates:
        idxs = np.flatnonzero(local_dates == d_val)
        day_bounds.append((int(idxs[0]), int(idxs[-1]) + 1))

    keys = [
        "pv_to_grid_ac_mw",
        "pv_to_inv_dc_mw",
        "pv_to_bess_mw",
        "pv_to_bess_ac_equiv_mw",
        "pv_curt_bus_mw",
        "grid_to_bess_ac_mw",
        "bess_discharge_ac_mw",
        "poi_export_ac_mw",
        "cell_charge_mw",
        "cell_discharge_mw",
        "soc_mwh",
    ]
    out_arrays = {k: np.zeros(T, dtype=float) for k in keys}
    window_logs: List[WindowLog] = []
    lookback_events = 0
    used_full_fallback = False

    def _mark_superseded(replace_start: int, replace_end: int, by_idx: int) -> List[WindowLog]:
        retained: List[WindowLog] = []
        for w in window_logs:
            if w.active_in_final and w.n_commit_slots > 0:
                if w.commit_start_idx < replace_end and w.commit_end_idx > replace_start:
                    w.active_in_final = False
                    w.superseded_by_window = by_idx
                    # Preserve uncovered prefix/suffix intervals when multi-day step_days is partially replaced
                    if w.commit_start_idx < replace_start:
                        retained.append(
                            WindowLog(
                                window_idx=-1,
                                backend=w.backend,
                                fallback_reason=w.fallback_reason,
                                start_idx=w.start_idx,
                                end_idx=w.end_idx,
                                commit_start_idx=w.commit_start_idx,
                                commit_end_idx=replace_start,
                                n_window_slots=w.n_window_slots,
                                n_commit_slots=replace_start - w.commit_start_idx,
                                start_local=str(dataset.ts_local[w.commit_start_idx]),
                                end_local=str(dataset.ts_local[replace_start - 1]),
                                status=w.status,
                                sol_status=w.sol_status,
                                native_status=w.native_status,
                                configured_mip_gap=w.configured_mip_gap,
                                actual_mip_gap=w.actual_mip_gap,
                                verified_optimal=w.verified_optimal,
                                active_in_final=True,
                                superseded_by_window=None,
                                solve_time_sec=0.0,
                                note=f"retained_prefix_of_window_{w.window_idx}_after_lookback_{by_idx}",
                            )
                        )
                    if w.commit_end_idx > replace_end:
                        retained.append(
                            WindowLog(
                                window_idx=-1,
                                backend=w.backend,
                                fallback_reason=w.fallback_reason,
                                start_idx=w.start_idx,
                                end_idx=w.end_idx,
                                commit_start_idx=replace_end,
                                commit_end_idx=w.commit_end_idx,
                                n_window_slots=w.n_window_slots,
                                n_commit_slots=w.commit_end_idx - replace_end,
                                start_local=str(dataset.ts_local[replace_end]),
                                end_local=str(dataset.ts_local[w.commit_end_idx - 1]),
                                status=w.status,
                                sol_status=w.sol_status,
                                native_status=w.native_status,
                                configured_mip_gap=w.configured_mip_gap,
                                actual_mip_gap=w.actual_mip_gap,
                                verified_optimal=w.verified_optimal,
                                active_in_final=True,
                                superseded_by_window=None,
                                solve_time_sec=0.0,
                                note=f"retained_suffix_of_window_{w.window_idx}_after_lookback_{by_idx}",
                            )
                        )
        return retained

    def _slice_pricing(s: int, e: int) -> Dict[str, np.ndarray]:
        return {
            "da_price": pricing["da_price"][s:e],
            "ivpee_rate": pricing["ivpee_rate"][s:e],
            "tax_per_mwh": pricing["tax_per_mwh"][s:e],
            "net_export_pre_tax": pricing["net_export_pre_tax"][s:e],
            "net_export_post_tax": pricing["net_export_post_tax"][s:e],
            "net_import_cost": pricing["net_import_cost"][s:e],
        }

    def _run_full(note: str = "") -> None:
        res = _solve_window(
            ts_local=dataset.ts_local,
            pv_dc=pv_dc,
            pricing=pricing,
            g_bar=poi["g_bar"],
            m_bar=poi["m_bar"],
            h_max_export=h_max_export,
            curt_flag=poi["curt_flag"],
            dt=dt,
            cfg=cfg,
            phys=phys,
            soc_init_mwh=phys.soc_init_mwh,
            is_final_window=True,
            solver_cfg=solver_cfg,
        )
        new_idx = len(window_logs)
        if res["feasible"]:
            _mark_superseded(0, T, new_idx)
        window_logs.append(
            WindowLog(
                window_idx=new_idx,
                backend=res["backend"],
                fallback_reason=res["fallback_reason"],
                start_idx=0,
                end_idx=T,
                commit_start_idx=0,
                commit_end_idx=T if res["feasible"] else 0,
                n_window_slots=T,
                n_commit_slots=T if res["feasible"] else 0,
                start_local=str(dataset.ts_local[0]),
                end_local=str(dataset.ts_local[-1]),
                status=res["status"],
                sol_status=res["sol_status"],
                native_status=res["native_status"],
                configured_mip_gap=configured_mip_gap,
                actual_mip_gap=res["actual_mip_gap"],
                verified_optimal=res["verified_optimal"],
                active_in_final=bool(res["feasible"]),
                superseded_by_window=None,
                solve_time_sec=res["solve_time_sec"],
                note=note,
            )
        )
        if not res["feasible"]:
            raise SolverError(
                f"Full-horizon MILP infeasible/failed (status={res['status']}, native={res['native_status']})."
            )
        for k in keys:
            out_arrays[k][:] = res[k]

    if solve_mode == "full" or len(unique_dates) <= window_days:
        _run_full(note="single_horizon")
        actual_solve_mode = "full" if solve_mode == "full" else f"rolling_2d(single_window:{len(unique_dates)}d)"
    elif solve_mode == "rolling_2d":
        actual_solve_mode = "rolling_2d"
        n_days_local = len(day_bounds)
        d_ptr = 0
        day_start_soc: Dict[int, float] = {0: phys.soc_init_mwh}

        while d_ptr < n_days_local:
            win_end_day = min(n_days_local, d_ptr + window_days)
            win_start = day_bounds[d_ptr][0]
            win_end = day_bounds[win_end_day - 1][1]
            is_final = win_end == T

            if is_final:
                commit_end_day = n_days_local
            else:
                commit_end_day = min(n_days_local, d_ptr + step_days)
            commit_end = day_bounds[commit_end_day - 1][1]

            cur_soc = day_start_soc[d_ptr]
            res = _solve_window(
                ts_local=dataset.ts_local[win_start:win_end],
                pv_dc=pv_dc[win_start:win_end],
                pricing=_slice_pricing(win_start, win_end),
                g_bar=poi["g_bar"][win_start:win_end],
                m_bar=poi["m_bar"][win_start:win_end],
                h_max_export=h_max_export[win_start:win_end],
                curt_flag=poi["curt_flag"][win_start:win_end],
                dt=dt,
                cfg=cfg,
                phys=phys,
                soc_init_mwh=cur_soc,
                is_final_window=is_final,
                solver_cfg=solver_cfg,
            )

            if res["feasible"]:
                keep_n = commit_end - win_start
                for k in keys:
                    out_arrays[k][win_start:commit_end] = res[k][:keep_n]
                for d_commit in range(d_ptr, commit_end_day):
                    if d_commit + 1 < n_days_local:
                        end_slot_d = day_bounds[d_commit][1] - 1
                        day_start_soc[d_commit + 1] = float(out_arrays["soc_mwh"][end_slot_d])

                note = ""
                if is_final:
                    note = (
                        "final_window_joint_commit_all_remaining_days"
                        if (commit_end_day - d_ptr) > step_days
                        else "final_window"
                    )
                window_logs.append(
                    WindowLog(
                        window_idx=len(window_logs),
                        backend=res["backend"],
                        fallback_reason=res["fallback_reason"],
                        start_idx=win_start,
                        end_idx=win_end,
                        commit_start_idx=win_start,
                        commit_end_idx=commit_end,
                        n_window_slots=win_end - win_start,
                        n_commit_slots=keep_n,
                        start_local=str(dataset.ts_local[win_start]),
                        end_local=str(dataset.ts_local[win_end - 1]),
                        status=res["status"],
                        sol_status=res["sol_status"],
                        native_status=res["native_status"],
                        configured_mip_gap=configured_mip_gap,
                        actual_mip_gap=res["actual_mip_gap"],
                        verified_optimal=res["verified_optimal"],
                        active_in_final=True,
                        superseded_by_window=None,
                        solve_time_sec=res["solve_time_sec"],
                        note=note,
                    )
                )
                d_ptr = commit_end_day
            else:
                window_logs.append(
                    WindowLog(
                        window_idx=len(window_logs),
                        backend=res["backend"],
                        fallback_reason=res["fallback_reason"],
                        start_idx=win_start,
                        end_idx=win_end,
                        commit_start_idx=win_start,
                        commit_end_idx=win_start,
                        n_window_slots=win_end - win_start,
                        n_commit_slots=0,
                        start_local=str(dataset.ts_local[win_start]),
                        end_local=str(dataset.ts_local[win_end - 1]),
                        status=res["status"],
                        sol_status=res["sol_status"],
                        native_status=res["native_status"],
                        configured_mip_gap=configured_mip_gap,
                        actual_mip_gap=res["actual_mip_gap"],
                        verified_optimal=False,
                        active_in_final=False,
                        superseded_by_window=None,
                        solve_time_sec=res["solve_time_sec"],
                        note="infeasible_trigger_lookback",
                    )
                )
                recovered = False
                back_step = 1
                while d_ptr > 0:
                    lb_day = max(0, d_ptr - back_step)
                    lb_start = day_bounds[lb_day][0]
                    lb_soc = day_start_soc[lb_day]
                    lb_res = _solve_window(
                        ts_local=dataset.ts_local[lb_start:win_end],
                        pv_dc=pv_dc[lb_start:win_end],
                        pricing=_slice_pricing(lb_start, win_end),
                        g_bar=poi["g_bar"][lb_start:win_end],
                        m_bar=poi["m_bar"][lb_start:win_end],
                        h_max_export=h_max_export[lb_start:win_end],
                        curt_flag=poi["curt_flag"][lb_start:win_end],
                        dt=dt,
                        cfg=cfg,
                        phys=phys,
                        soc_init_mwh=lb_soc,
                        is_final_window=is_final,
                        solver_cfg=solver_cfg,
                    )
                    new_idx = len(window_logs)
                    if lb_res["feasible"]:
                        keep_n = commit_end - lb_start
                        retained_logs = _mark_superseded(lb_start, commit_end, new_idx)
                        for k in keys:
                            out_arrays[k][lb_start:commit_end] = lb_res[k][:keep_n]
                        for d_commit in range(lb_day, commit_end_day):
                            if d_commit + 1 < n_days_local:
                                end_slot_d = day_bounds[d_commit][1] - 1
                                day_start_soc[d_commit + 1] = float(out_arrays["soc_mwh"][end_slot_d])
                        lookback_events += 1
                        covered_full = (lb_start == 0) and (commit_end == T)
                        if covered_full:
                            used_full_fallback = True
                            actual_solve_mode = "full_fallback_from_rolling_2d"
                        window_logs.append(
                            WindowLog(
                                window_idx=new_idx,
                                backend=lb_res["backend"],
                                fallback_reason=lb_res["fallback_reason"],
                                start_idx=lb_start,
                                end_idx=win_end,
                                commit_start_idx=lb_start,
                                commit_end_idx=commit_end,
                                n_window_slots=win_end - lb_start,
                                n_commit_slots=keep_n,
                                start_local=str(dataset.ts_local[lb_start]),
                                end_local=str(dataset.ts_local[win_end - 1]),
                                status=lb_res["status"],
                                sol_status=lb_res["sol_status"],
                                native_status=lb_res["native_status"],
                                configured_mip_gap=configured_mip_gap,
                                actual_mip_gap=lb_res["actual_mip_gap"],
                                verified_optimal=lb_res["verified_optimal"],
                                active_in_final=True,
                                superseded_by_window=None,
                                solve_time_sec=lb_res["solve_time_sec"],
                                note=(
                                    f"lookback_covered_full_horizon_days_{lb_day}_to_{commit_end_day - 1}"
                                    if covered_full
                                    else f"lookback_replaced_days_{lb_day}_to_{commit_end_day - 1}"
                                ),
                            )
                        )
                        for r_log in retained_logs:
                            r_log.window_idx = len(window_logs)
                            window_logs.append(r_log)
                        d_ptr = commit_end_day
                        recovered = True
                        break
                    else:
                        # Record every failed lookback expansion attempt
                        window_logs.append(
                            WindowLog(
                                window_idx=new_idx,
                                backend=lb_res["backend"],
                                fallback_reason=lb_res["fallback_reason"],
                                start_idx=lb_start,
                                end_idx=win_end,
                                commit_start_idx=lb_start,
                                commit_end_idx=lb_start,
                                n_window_slots=win_end - lb_start,
                                n_commit_slots=0,
                                start_local=str(dataset.ts_local[lb_start]),
                                end_local=str(dataset.ts_local[win_end - 1]),
                                status=lb_res["status"],
                                sol_status=lb_res["sol_status"],
                                native_status=lb_res["native_status"],
                                configured_mip_gap=configured_mip_gap,
                                actual_mip_gap=lb_res["actual_mip_gap"],
                                verified_optimal=False,
                                active_in_final=False,
                                superseded_by_window=None,
                                solve_time_sec=lb_res["solve_time_sec"],
                                note=f"lookback_infeasible_from_day_{lb_day}",
                            )
                        )
                    if lb_day == 0:
                        break
                    back_step *= 2

                if not recovered:
                    used_full_fallback = True
                    actual_solve_mode = "full_fallback_from_rolling_2d"
                    _run_full(note="full_fallback_after_rolling_infeasible")
                    break
    else:
        raise ValueError(f"Unsupported solve_mode: {solve_mode}. Use 'rolling_2d' or 'full'.")

    # Verify exact single-coverage of all [0, T) slots across active_in_final windows
    coverage = np.zeros(T, dtype=int)
    active_logs = [w for w in window_logs if w.active_in_final and w.n_commit_slots > 0]
    for w in active_logs:
        coverage[w.commit_start_idx : w.commit_end_idx] += 1
    slot_coverage_exact = bool(np.all(coverage == 1))

    c_deg = float(cfg["bess"].get("deg_cost_eur_mwh", 0.0))
    s_arr = out_arrays["poi_export_ac_mw"]
    m_arr = out_arrays["grid_to_bess_ac_mw"]
    d_arr = out_arrays["bess_discharge_ac_mw"]

    slot_pre_tax = (
        pricing["net_export_pre_tax"] * s_arr
        - pricing["net_import_cost"] * m_arr
        - c_deg * d_arr
    ) * dt
    slot_tax = pricing["tax_per_mwh"] * s_arr * dt
    slot_post_tax = slot_pre_tax - slot_tax

    soc_pu = out_arrays["soc_mwh"] / phys.e_rated_mwh if phys.e_rated_mwh > 1e-9 else np.zeros(T)

    ts_out = pd.DataFrame(
        {
            "Timestamp_UTC": dataset.ts_utc,
            "Timestamp_Local": dataset.ts_local,
            "Local_Date": dataset.ts_local.date,
            "PV_DC_Avail_MW": pv_dc,
            "DA_Price_EUR_MWh": da_price,
            "IVPEE_Rate": pricing["ivpee_rate"],
            "POI_Gen_Cap_MW": poi["g_bar"],
            "POI_Dem_Cap_MW": poi["m_bar"],
            "Curtail_Grid_Flag": poi["curt_flag"],
            "PV_to_Grid_AC_MW": out_arrays["pv_to_grid_ac_mw"],
            "PV_to_Inv_DC_MW": out_arrays["pv_to_inv_dc_mw"],
            "PV_to_BESS_MW": out_arrays["pv_to_bess_mw"],
            "PV_to_BESS_AC_Equiv_MW": out_arrays["pv_to_bess_ac_equiv_mw"],
            "PV_Curtail_Bus_MW": out_arrays["pv_curt_bus_mw"],
            "Grid_to_BESS_AC_MW": m_arr,
            "BESS_Discharge_AC_MW": d_arr,
            "POI_Export_AC_MW": s_arr,
            "Cell_Charge_MW": out_arrays["cell_charge_mw"],
            "Cell_Discharge_MW": out_arrays["cell_discharge_mw"],
            "SOC_MWh": out_arrays["soc_mwh"],
            "SOC_pu": soc_pu,
            "Slot_Pre_Tax_Rev_EUR": slot_pre_tax,
            "Slot_IVPEE_Tax_EUR": slot_tax,
            "Slot_Post_Tax_Rev_EUR": slot_post_tax,
        }
    )

    all_verified = bool(active_logs) and slot_coverage_exact and all(w.verified_optimal for w in active_logs)
    gaps = [w.actual_mip_gap for w in active_logs]
    max_gap = max(gaps) if (gaps and all(g is not None for g in gaps)) else None
    backend_used = active_logs[-1].backend if active_logs else requested_solver
    fb_reason = active_logs[-1].fallback_reason if active_logs else ""

    overall_status = "Optimal_Verified" if all_verified else "Unverified_Or_Suboptimal"

    return DispatchResult(
        timeseries=ts_out,
        solver_name=backend_used,
        requested_solver=requested_solver,
        solver_fallback_reason=fb_reason,
        solve_mode=solve_mode,
        actual_solve_mode=actual_solve_mode,
        status=overall_status,
        all_windows_verified_optimal=all_verified,
        configured_mip_gap=configured_mip_gap,
        max_mip_gap=max_gap,
        solve_time_sec=time.perf_counter() - t0,
        recomputed_net_rev_eur=float(np.sum(slot_post_tax)),
        recomputed_pre_tax_rev_eur=float(np.sum(slot_pre_tax)),
        blocks_solved=len(active_logs),
        lookback_events=lookback_events,
        used_full_fallback=used_full_fallback,
        slot_coverage_exact=slot_coverage_exact,
        window_logs=window_logs,
    )
