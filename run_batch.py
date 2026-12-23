#!/usr/bin/env python3
"""
Repeat the pipeline over several seeds and aggregate the results.

Usage
-----
    # 20 runs on one instance
    python run_batch.py --instance data/Leuven1.vrp

    # several instances, fewer repetitions, results in a chosen folder
    python run_batch.py --instance data/Leuven1.vrp data/Antwerp1.vrp \
                        --runs 5 --outdir results

Outputs
-------
    <outdir>/<instance>_s<seed>.json   one file per run (written by run.py)
    <outdir>/runs.csv                  one row per run
    <outdir>/summary.csv               one row per instance: mean and std
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

RUN_FIELDS = ["instance", "n_customers", "seed", "rho", "reduced_nodes",
              "cost", "vehicles", "feasible", "bks", "gap_pct",
              "reduction_time_s", "filo2_time_s", "expansion_time_s",
              "total_time_s", "quantum_cpu_s", "classical_cpu_s",
              "quantum_frac_work", "nn_fallback_routes"]


def mean_std(values):
    """Mean and (sample) standard deviation; std is 0.0 for a single value."""
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def row_from_json(path: Path) -> dict:
    d = json.loads(path.read_text())
    p, r, s = d["params"], d["reduction"], d["solution"]
    return {
        "instance": d["instance"], "n_customers": d["n_customers"],
        "seed": p["seed"], "rho": p["rho"],
        "reduced_nodes": r["reduced_nodes"],
        "cost": s["distance"], "vehicles": s["vehicles"],
        "feasible": s["feasible"], "bks": d["bks"], "gap_pct": d["gap_pct"],
        "reduction_time_s": round(r["time_s"], 2),
        "filo2_time_s": round(d["reduced_solution"]["time_s"], 2),
        "expansion_time_s": round(s["time_s"], 2),
        "total_time_s": round(d["total_time_s"], 2),
        "quantum_cpu_s": round(s["quantum_cpu_s"], 2),
        "classical_cpu_s": round(s["classical_cpu_s"], 2),
        "quantum_frac_work": round(s["quantum_frac_work"], 4),
        "nn_fallback_routes": s["nn_fallback_routes"],
    }


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instance", nargs="+", required=True,
                   help="One or more .vrp files (or names looked up in data/)")
    p.add_argument("--runs", type=int, default=20,
                   help="Independent runs per instance, seeds 0..runs-1 "
                        "(default: 20, as reported in the paper)")
    p.add_argument("--outdir", default="results", help="Output directory")
    p.add_argument("--force", action="store_true",
                   help="Recompute runs whose JSON already exists")
    p.add_argument("--python", default=sys.executable,
                   help="Interpreter used to launch run.py")
    # forwarded verbatim to run.py
    p.add_argument("--rho", type=float, default=None)
    p.add_argument("--size-cap", type=int, default=None)
    p.add_argument("--neighbors", type=int, default=None)
    p.add_argument("--filo2-iterations", type=int, default=None)
    p.add_argument("--time-limit", type=int, default=None)
    p.add_argument("--filo2-exe", default=None)
    p.add_argument("--n-jobs", type=int, default=None)
    p.add_argument("--tsp-solver", choices=("hybrid", "lkh", "concorde"), default=None)
    p.add_argument("--lkh-exe", default=None)
    p.add_argument("--concorde-exe", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for inst in args.instance:
        path = Path(inst)
        if not path.exists():
            path = ROOT / "data" / f"{inst}.vrp"
        if not path.exists():
            sys.exit(f"Instance not found: {inst}")
        for seed in range(args.runs):
            jobs.append((path, seed))

    print(f"{len(jobs)} runs: {len(args.instance)} instance(s) x {args.runs} seeds")
    t_start = time.time()

    for i, (path, seed) in enumerate(jobs, 1):
        out_json = outdir / f"{path.stem}_s{seed}.json"
        if out_json.exists() and not args.force:
            print(f"[{i}/{len(jobs)}] {path.stem} seed {seed}: already done")
            continue
        cmd = [args.python, str(ROOT / "run.py"), "--instance", str(path),
               "--seed", str(seed), "--quiet",
               "--out", str(out_json),
               "--sol", str(outdir / f"{path.stem}_s{seed}.sol")]
        for flag, value in (("--rho", args.rho),
                            ("--size-cap", args.size_cap),
                            ("--neighbors", args.neighbors),
                            ("--filo2-iterations", args.filo2_iterations),
                            ("--time-limit", args.time_limit),
                            ("--filo2-exe", args.filo2_exe),
                            ("--n-jobs", args.n_jobs),
                            ("--tsp-solver", args.tsp_solver),
                            ("--lkh-exe", args.lkh_exe),
                            ("--concorde-exe", args.concorde_exe)):
            if value is not None:
                cmd += [flag, str(value)]

        print(f"[{i}/{len(jobs)}] {path.stem} seed {seed}...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            # Report and carry on: one failed run should not lose the batch.
            print(f"    FAILED (exit {proc.returncode})")
            print("    " + (proc.stderr.strip().splitlines() or ["<no stderr>"])[-1])
            continue
        tail = [l for l in proc.stdout.splitlines() if l.startswith("cost")]
        if tail:
            print("    " + tail[0])

    # ---- aggregate ------------------------------------------------------- #
    rows = []
    for f in sorted(outdir.glob("*.json")):
        try:
            rows.append(row_from_json(f))
        except (KeyError, json.JSONDecodeError):
            print(f"[warn] skipping unreadable {f.name}")
    if not rows:
        sys.exit("No results to aggregate.")

    runs_csv = outdir / "runs.csv"
    with open(runs_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        w.writeheader()
        w.writerows(rows)

    by_instance = {}
    for r in rows:
        by_instance.setdefault(r["instance"], []).append(r)

    summary_csv = outdir / "summary.csv"
    with open(summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "n_customers", "n_runs", "feasible_runs", "bks",
                    "gap_mean", "gap_std", "gap_best",
                    "cost_mean", "cost_std",
                    "total_time_mean_s", "total_time_std_s",
                    "quantum_frac_work_mean", "quantum_frac_work_std"])
        print()
        print(f"{'instance':<22}{'runs':>5}{'gap mean':>10}{'gap std':>9}"
              f"{'time mean':>11}{'QA share':>10}")
        for name, rs in sorted(by_instance.items()):
            gaps = [r["gap_pct"] for r in rs if r["gap_pct"] is not None]
            g_m, g_s = mean_std(gaps)
            c_m, c_s = mean_std([r["cost"] for r in rs])
            t_m, t_s = mean_std([r["total_time_s"] for r in rs])
            q_m, q_s = mean_std([r["quantum_frac_work"] for r in rs])
            w.writerow([name, rs[0]["n_customers"], len(rs),
                        sum(1 for r in rs if r["feasible"]), rs[0]["bks"],
                        g_m, g_s, min(gaps) if gaps else None,
                        c_m, c_s, t_m, t_s, q_m, q_s])
            print(f"{name:<22}{len(rs):>5}"
                  + (f"{g_m:>9.2f}%{g_s:>9.2f}" if g_m is not None else f"{'n/a':>19}")
                  + f"{t_m:>10.1f}s{q_m * 100:>9.1f}%")

    print()
    print(f"written {runs_csv} and {summary_csv} "
          f"({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
