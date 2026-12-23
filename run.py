#!/usr/bin/env python3
"""
QUASAR: run the full pipeline on one CVRP instance.

Three stages, as described in the paper:

  1. Greedy reduction              -> reduced CVRP instance   (Python, this repo)
  2. Reduced CVRP solved by FILO2  -> routes over groups       (external binary)
  3. Route expansion, one TSP per vehicle, solved by the hybrid
     classical-quantum solver      -> customer-level solution  (external binary)

The defaults are the paper's configuration: rho 0.7 for n <= 30,000 customers and
0.5 above, size cap 4, 10 neighbours, FILO2 with 100,000 iterations.

Usage
-----
    python run.py --instance data/X-n513-k21.vrp
    python run.py --instance data/Leuven1.vrp --seed 3 --n-jobs 8

"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cvrp_loader import load_cvrp_instance
from greedy_reduction import GreedyReduction
from filo2_solver import DEFAULT_FILO2_ITERATIONS, Filo2Solver
from solution_expansion_hybrid_pimc import TSP_SOLVERS, expand_solution_hybrid_pimc

# Stage-3 hybrid_tsp hyperparameters of the paper (Appendix A). The pool and sample sizes are
# capped per route: N_I = min(500, max(10, 2N)), N_S = min(250, N_I).
HYBRID_PARAMS = dict(pool_size=500, sample_size=250, threshold=0.9, patience=3, local_steps=1,
                     qa_g0=300.0, qa_t=3.33, qa_p=30, qa_steps=500,
                     m_neighbors=20, sa_preannealing=1)

# Compression ratio of the paper: 0.7 up to this many customers (Belgian instances, n <= 30k),
# 0.5 above (Italian instances, n >= 100k).
RHO_SMALL, RHO_LARGE, RHO_SMALL_MAX_N = 0.7, 0.5, 30_000



def compute_w_optimal(instance) -> int:
    """Largest number of smallest-demand customers that fit one vehicle."""
    cumulative, count = 0, 0
    for demand in np.sort(instance.customer_demands):
        if cumulative + demand <= instance.capacity:
            cumulative += demand
            count += 1
        else:
            break
    return count


def default_rho(n: int) -> float:
    """Compression ratio used in the paper for an instance with n customers."""
    return RHO_SMALL if n <= RHO_SMALL_MAX_N else RHO_LARGE


def load_bks(path: Path) -> dict:
    """Parse bks.csv -> {instance_stem: cost}. Lines `<name>,<cost>`, # comments."""
    bks = {}
    if not path.exists():
        return bks
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) >= 2:
                try:
                    bks[Path(parts[0].strip()).stem] = int(float(parts[1].strip()))
                except ValueError:
                    pass
    return bks


def write_sol(path: Path, routes, cost: int) -> None:
    """Write the solution in CVRPLIB format (Route #i: ... / Cost <total>)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"Route #{i}: " + " ".join(str(c) for c in r.tour)
             for i, r in enumerate(routes, start=1)]
    lines.append(f"Cost {int(cost)}")
    path.write_text("\n".join(lines) + "\n")


def np_convert(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


# --------------------------------------------------------------------------- #

def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--instance", required=True,
                   help="Path to a .vrp file (or a name looked up in data/)")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed of the pipeline: FILO2 and the per-route TSP runs "
                        "(the greedy reduction uses no randomness)")
    # Stage 1
    p.add_argument("--rho", type=float, default=None,
                   help="Target compression ratio, reduced nodes / customers, in (0, 1] "
                        f"(default, as in the paper: {RHO_SMALL} for n <= {RHO_SMALL_MAX_N:,}, "
                        f"{RHO_LARGE} above)")
    p.add_argument("--size-cap", type=int, default=4,
                   help="Maximum customers per group, s, also limited by W (default: 4)")
    p.add_argument("--neighbors", type=int, default=10,
                   help="Candidate neighbours per customer, m (default: 10)")
    # Stage 2
    p.add_argument("--filo2-iterations", type=int, default=DEFAULT_FILO2_ITERATIONS,
                   help="FILO2 core-optimization iterations (default: %(default)s, "
                        "FILO2's default). Deterministic given the seed.")
    p.add_argument("--time-limit", type=int, default=None,
                   help="Use a FILO2 time budget in seconds instead of a fixed number "
                        "of iterations. Not reproducible; needs FILO2 built with "
                        "-DENABLE_TIMELIMIT=1 (pass it with --filo2-exe)")
    p.add_argument("--filo2-exe", default=str(ROOT / "filo2" / "build" / "filo2"))
    # Stage 3
    p.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1,
                   help="Route TSPs solved concurrently (default: all cores)")
    p.add_argument("--omp-threads", type=int, default=1,
                   help="OpenMP threads per hybrid_tsp child (default: 1)")
    p.add_argument("--hybrid-exe", default=str(ROOT / "hybrid-solver" / "hybrid_tsp"))
    p.add_argument("--tsp-solver", choices=TSP_SOLVERS, default="hybrid",
                   help="Route TSP solver: hybrid_tsp (default, the hybrid classical-quantum "
                        "algorithm) or a classical baseline: LKH-3, Concorde (exact)")
    p.add_argument("--lkh-exe", default=str(ROOT / "LKH-3" / "LKH"),
                   help="LKH-3 binary, used with --tsp-solver lkh")
    p.add_argument("--lkh-runs", type=int, default=10,
                   help="LKH RUNS, restarts per route TSP (default: 10, LKH's default)")
    p.add_argument("--lkh-initial-period", type=int, default=1000,
                   help="LKH INITIAL_PERIOD, length of the subgradient ascent (default: 1000)")
    p.add_argument("--concorde-exe", default=str(ROOT / "concorde" / "concorde"),
                   help="Concorde binary, used with --tsp-solver concorde")
    p.add_argument("--tsp-time-limit", type=int, default=120,
                   help="Safety timeout per route TSP, seconds")
    # bookkeeping
    p.add_argument("--bks", default=str(ROOT / "bks.csv"))
    p.add_argument("--out", default=None,
                   help="Output JSON (default: results/<instance>_s<seed>.json)")
    p.add_argument("--sol", default=None,
                   help="Output .sol (default: results/<instance>_s<seed>.sol)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    path = Path(args.instance)
    if not path.exists():
        path = ROOT / "data" / f"{args.instance}.vrp"
    if not path.exists():
        sys.exit(f"Instance not found: {args.instance}")
    name = path.stem

    tsp_exe = {"hybrid": [(args.hybrid_exe, "hybrid_tsp", "cd hybrid-solver && make")],
               "lkh": [(args.lkh_exe, "LKH-3", "bash scripts/build_lkh3.sh")],
               "concorde": [(args.concorde_exe, "Concorde",
                             "bash scripts/build_concorde.sh")]}[args.tsp_solver]
    for exe, what, how in [(args.filo2_exe, "FILO2", "bash scripts/build_filo2.sh")] + tsp_exe:
        if not Path(exe).is_file():
            sys.exit(f"{what} binary not found at '{exe}'. Build it first: {how}")

    bks = load_bks(Path(args.bks)).get(name)
    t_start = time.time()

    # ---- Stage 1: greedy reduction ---------------------------------------- #
    instance = load_cvrp_instance(path)
    n = instance.dimension - 1
    W = compute_w_optimal(instance)
    rho = args.rho if args.rho is not None else default_rho(n)
    size_cap = min(args.size_cap, W)

    print(f"=== {name}: n={n:,}  capacity={instance.capacity}  seed={args.seed} ===")
    t0 = time.time()
    print(f"[1/3] greedy reduction: target rho={rho:.3f}  size cap={size_cap}  "
          f"neighbours={args.neighbors}  max group demand={instance.capacity}")
    reduction = GreedyReduction(rho, size_cap=size_cap,
                                neighbors=args.neighbors).reduce(instance)
    t_reduce = time.time() - t0
    print(f"      {n:,} -> {reduction.reduced_customers:,} nodes "
          f"({len(reduction.clusters):,} groups, "
          f"{len(reduction.unassigned_customers):,} singletons) in {t_reduce:.1f}s")

    # ---- Stage 2: reduced CVRP -------------------------------------------- #
    if args.time_limit is not None:
        print(f"[2/3] FILO2 on the reduced instance ({args.time_limit}s budget)")
        solver = Filo2Solver(time_limit=args.time_limit,
                             filo2_executable=args.filo2_exe, seed=args.seed)
    else:
        print(f"[2/3] FILO2 on the reduced instance "
              f"({args.filo2_iterations:,} iterations)")
        solver = Filo2Solver(iterations=args.filo2_iterations,
                             filo2_executable=args.filo2_exe, seed=args.seed)
    t0 = time.time()
    reduced = solver.solve_from_reduction_result(reduction)
    t_solve = time.time() - t0
    print(f"      distance={reduced.total_distance:,}  "
          f"vehicles={reduced.num_trucks_used}  in {t_solve:.1f}s")

    # ---- Stage 3: expansion, one TSP per vehicle -------------------------- #
    print(f"[3/3] expanding {reduced.num_trucks_used} routes with {args.tsp_solver} "
          f"({args.n_jobs} workers x {args.omp_threads} OpenMP thread)")
    t0 = time.time()
    expanded = expand_solution_hybrid_pimc(
        instance, reduction, reduced,
        hybrid_executable=args.hybrid_exe,
        tsp_time_limit=args.tsp_time_limit,
        n_jobs=args.n_jobs, omp_threads_per_job=args.omp_threads,
        seed=args.seed,
        tsp_solver=args.tsp_solver, lkh_executable=args.lkh_exe,
        lkh_runs=args.lkh_runs, lkh_initial_period=args.lkh_initial_period,
        concorde_executable=args.concorde_exe,
        **HYBRID_PARAMS,
        verbose=not args.quiet,
    )
    t_expand = time.time() - t0
    print(f"      distance={expanded.total_distance:,}  "
          f"vehicles={expanded.num_vehicles}  in {t_expand:.1f}s")

    # ---- feasibility ------------------------------------------------------ #
    served = [c for r in expanded.routes for c in r.tour]
    feasible = len(served) == n and len(set(served)) == n
    overloaded = sum(1 for r in expanded.routes
                     if int(sum(instance.demands[c] for c in r.tour)) > instance.capacity)
    feasible = feasible and overloaded == 0
    if not feasible:
        print(f"[warning] infeasible: {len(served)}/{n} served, "
              f"{overloaded} routes over capacity")
    fallbacks = sum(1 for r in expanded.routes if r.fallback)
    if fallbacks:
        print(f"[warning] {fallbacks} routes fell back to nearest neighbour "
              f"({args.tsp_solver} timeout or failure): the run is not reproducible")

    q = float(np.sum(expanded.pimc_times)) if expanded.pimc_times else 0.0
    c = float(np.sum(expanded.classical_times)) if expanded.classical_times else 0.0
    qa_frac = q / (q + c) if (q + c) > 0 else 0.0
    total = time.time() - t_start
    gap = ((expanded.total_distance - bks) / bks * 100) if bks else None

    print("-" * 58)
    print(f"cost      {expanded.total_distance:,}" + (f"   gap {gap:+.2f}% vs BKS {bks:,}"
                                                      if gap is not None else ""))
    print(f"feasible  {feasible}")
    print(f"time      {total:.1f}s total "
          f"(reduction {t_reduce:.1f} + FILO2 {t_solve:.1f} + expand {t_expand:.1f})")
    print(f"QA share  {qa_frac * 100:.1f}% of TSP-solving CPU work")

    out = Path(args.out) if args.out else ROOT / "results" / f"{name}_s{args.seed}.json"
    sol = Path(args.sol) if args.sol else ROOT / "results" / f"{name}_s{args.seed}.sol"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_sol(sol, expanded.routes, expanded.total_distance)
    with open(out, "w") as f:
        json.dump({
            "instance": name, "n_customers": n, "capacity": int(instance.capacity),
            "params": {"rho": rho, "size_cap": size_cap, "neighbors": args.neighbors,
                       "W": W, "seed": args.seed,
                       "filo2_iterations": (args.filo2_iterations
                                            if args.time_limit is None else None),
                       "filo2_time_limit": args.time_limit,
                       "n_jobs": args.n_jobs, "omp_threads": args.omp_threads,
                       "tsp_solver": args.tsp_solver,
                       "lkh_runs": (args.lkh_runs if args.tsp_solver == "lkh"
                                    else None),
                       "lkh_initial_period": (args.lkh_initial_period
                                              if args.tsp_solver == "lkh" else None)},
            "reduction": {"reduced_nodes": reduction.reduced_customers,
                          "groups": len(reduction.clusters),
                          "singletons": int(len(reduction.unassigned_customers)),
                          "time_s": t_reduce,
                          "stats": reduction.stats},
            "reduced_solution": {"distance": int(reduced.total_distance),
                                 "vehicles": reduced.num_trucks_used,
                                 "time_s": t_solve},
            "solution": {"distance": int(expanded.total_distance),
                         "vehicles": expanded.num_vehicles,
                         "feasible": feasible, "overloaded_routes": overloaded,
                         "nn_fallback_routes": fallbacks,
                         "time_s": t_expand,
                         "tsp_stage_wall_s": expanded.tsp_solve_time,
                         "quantum_cpu_s": q, "classical_cpu_s": c,
                         "quantum_frac_work": qa_frac,
                         # Per-route durations: scheduling them with the LPT rule
                         # predicts the stage-3 wall-clock time at other core counts.
                         "tsp_times_s": expanded.solver_total_times,
                         "pimc_times_s": expanded.pimc_times},
            "bks": bks, "gap_pct": gap, "total_time_s": total,
        }, f, default=np_convert, indent=1)
    print(f"written   {out}  {sol}")


if __name__ == "__main__":
    main()
