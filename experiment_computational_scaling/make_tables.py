"""Rebuild the tables of Section 8 from results/summary.csv. Solves nothing.

    python make_tables.py             # prints the tables and writes them to tables/*.csv

    computational_scaling   wall time, or the optimality gap at the 24-hour cutoff
    bd_run_details          the Benders runs in detail

The paper's third table (memory) is not rebuilt: it holds estimates, not logged measurements.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "tables"
CANDIDATE_NODES = {1: 41, 2: 72, 3: 103}


def outcome(run):
    """Seconds for a solved run, otherwise how it stood at the cutoff."""
    if run.status == "OPTIMAL":
        return f"{run.wall_time_s:,.0f}"
    if run.status == "OUT_OF_MEMORY":
        return "OOM"
    return "no inc." if np.isnan(run.gap_pct) else f"{run.gap_pct:.2f}%"


def computational_scaling(runs):
    table = runs.assign(outcome=runs.apply(outcome, axis=1)).pivot(
        index=["grids", "days"], columns="formulation", values="outcome")
    return table[["MonolithicCoupled", "MonolithicDaywise", "BDCoupled", "BDDaywise"]]


def bd_run_details(runs):
    rows = []
    for formulation in ("BDCoupled", "BDDaywise"):
        part = runs[runs.formulation == formulation].sort_values(["grids", "days"])
        for run in part.itertuples():
            candidates = CANDIDATE_NODES[run.grids]
            boundaries = run.configurations * (run.days - 1) if formulation == "BDCoupled" else 0
            solved = run.status == "OPTIMAL"
            rows.append({
                "formulation": formulation, "grids": run.grids, "days": run.days,
                "subproblems": run.configurations * run.days,
                "complicating_variables": candidates * (1 + boundaries),
                "iterations": int(run.iterations),
                "wall_time_s": round(run.wall_time_s) if solved else "--",
                "runtime_s": round(run.runtime_s) if solved else "--",
                "subproblem_time_pct":
                    f"{100 * run.subproblem_time_s / run.runtime_s:.1f}" if solved else "--",
                "gap_pct": "no inc." if np.isnan(run.gap_pct) else f"{run.gap_pct:.2f}"})
    return pd.DataFrame(rows).set_index(["formulation", "grids", "days"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    runs = pd.read_csv(HERE / "results" / "summary.csv")
    for build in (computational_scaling, bd_run_details):
        table = build(runs)
        table.to_csv(OUT / f"{build.__name__}.csv")
        print(f"\n{build.__name__}\n{table.to_string()}")
