# QUASAR: Quantum-ready Algorithm for Scalable Vehicle Routing

Source code of QUASAR, a three-stage heuristic for large-scale Capacitated Vehicle
Routing Problems (CVRP):

1. **Greedy reduction** (Python, `src/greedy_reduction.py`): nearby customers are
   merged, Kruskal-style, into small groups subject to a size cap and the vehicle
   capacity. Each group becomes a virtual node at its centroid, giving a reduced CVRP
   with about `ρn` nodes.
2. **Reduced CVRP** (`src/filo2_solver.py`): solved with FILO2 (Accorsi and Vigo,
   2024), invoked as an external process.
3. **Route expansion** (`src/solution_expansion_hybrid_pimc.py`): each vehicle route
   is expanded back to its original customers and becomes an independent TSP. The TSPs
   are solved concurrently, one process per route, by a hybrid classical–quantum
   algorithm (`hybrid-solver/`) whose quantum step is a Path-Integral Monte Carlo
   (PIMC) simulation of quantum annealing, or by a classical solver (LKH-3, Concorde).

## Requirements

- Python 3.9+ with `numpy` and `scipy` (`pip install -r requirements.txt`).
- A C++17 compiler with OpenMP support. On macOS, OpenMP requires `libomp`
  (`brew install libomp`); the Makefile picks it up when invoked as `make CXX=clang++`.
- CMake 3.22+ and git (for FILO2).
- Optional, for the classical TSP baselines: `curl` and a C compiler (LKH-3, Concorde).

## Build

```bash
# 1. the hybrid classical-quantum TSP solver -> hybrid-solver/hybrid_tsp
cd hybrid-solver && make && cd ..          

# 2. FILO2 -> filo2/build/filo2 (fetched from github.com/acco93/filo2 at a pinned commit)
bash scripts/build_filo2.sh

# optional: classical TSP solvers for stage 3
bash scripts/build_lkh3.sh                 # -> LKH-3/LKH
bash scripts/build_concorde.sh             # -> concorde/concorde
```


FILO2 selects its termination criterion at compile time. The default build runs a
fixed number of core-optimization iterations, which makes QUASAR reproducible (see
[Reproducibility](#reproducibility)). A time-limited build is only needed for
`--time-limit`:

```bash
TIMELIMIT=1 bash scripts/build_filo2.sh    # -> filo2/build-timelimit/filo2
python run.py --instance Leuven1 --time-limit 60 --filo2-exe filo2/build-timelimit/filo2
```

## Run

```bash
python run.py --instance data/X-n513-k21.vrp --n-jobs 8   # small smoke test (~1 min)
```

`run.py`'s defaults are the configuration reported in the paper. Each run writes
`results/<instance>_s<seed>.json` (parameters, timings, cost, gap to the BKS,
feasibility, quantum/classical CPU split, per-route TSP times) and
`results/<instance>_s<seed>.sol` in the CVRPLIB solution format (override with
`--out` and `--sol`).

The paper reports 20 independent runs per instance (seeds 0–19). `run_batch.py`
performs them, one `run.py` process per seed, and aggregates the results into
`runs.csv` (one row per run) and `summary.csv` (mean and standard deviation per
instance):

```bash
python run_batch.py --instance data/Leuven1.vrp                      # seeds 0-19
python run_batch.py --instance Leuven1 Antwerp1 --runs 5 --outdir results
```

### Configuration of the paper

| stage | parameter | value |
|---|---|---|
| 1. reduction | target compression ratio `ρ` (reduced nodes / customers) | 0.7 for n ≤ 30,000 (Belgian instances), 0.5 above (Italian instances, n ≥ 99,999) (`--rho`) |
| | maximum customers per group `s` | 4 (`--size-cap`, also bounded by `W`, the largest number of customers fitting one vehicle) |
| | candidate neighbours per customer `m` | 10 (`--neighbors`) |
| | maximum demand per group | `Q` |
| 2. reduced CVRP | FILO2 core-optimization iterations | 100,000 (`--filo2-iterations`, FILO2's default) |
| | other FILO2 parameters | FILO2's defaults |
| 3. expansion | parallelism | one process per route (`--n-jobs` routes at a time), 1 OpenMP thread each |
| | safety timeout per route | 120 s (`--tsp-time-limit`) |
| | initial pool size `N_I` | `min(500, max(10, 2N))`, `N` = nodes of the route TSP (customers + depot) |
| | sample size `N_S` | `min(250, N_I)` |
| | confidence threshold `τ` | 0.9 |
| | patience `F` | 3 |
| | local-search steps `γ` | 1 |
| | initial transverse field `Γ0` | 300 |
| | physical temperature `Tp` | 3.33 |
| | Trotter slices `P` | 30 |
| | Monte Carlo time `σ` | 500 |
| | neighbour-list size `M` | 20 |
| all stages | seed | `--seed` (default 0) |

The stage-3 hyperparameters are fixed in `HYBRID_PARAMS` in `run.py`. Run
`python run.py --help` for all options.


## Reproducibility

Given the instance, the parameters and `--seed`, a run is deterministic: two runs
produce the same `.sol` file, whatever the machine load, `--n-jobs` or the number of
OpenMP threads.

The experiments of the paper ran on an HPC system (two 56-core Intel Sapphire
Rapids CPUs per node).

## Code layout

```
run.py                       runs QUASAR on one instance
run_batch.py                 repeats run.py over seeds and aggregates (mean, std)
src/cvrp_loader.py           CVRPLIB parser
src/greedy_reduction.py      stage 1: greedy reduction
src/filo2_solver.py          stage 2: FILO2 wrapper
src/solution_expansion_hybrid_pimc.py
                             stage 3: route expansion, parallel calls to the TSP solver
hybrid-solver/               hybrid_tsp: C++17/OpenMP hybrid classical-quantum TSP solver
                             (classical tour pool, edge-frequency sampling, contraction
                             of stable edges, PIMC simulation of quantum annealing)
scripts/                     build scripts for FILO2, LKH-3 and Concorde
data/                        instances
bks.csv                      best known solutions
```

Distances are rounded Euclidean distances, `floor(d + 0.5)` (CVRPLIB/TSPLIB
`EUC_2D`), in both Python and C++.

## Instances

`data/` contains the sixteen instances of the paper, from 3,000 to 1,000,000
customers, with their best known solution (BKS) values in `bks.csv`:

- the ten Belgian instances of Arnold, Gendreau and Sörensen (2019), from 3,000 to
  30,000 customers, from CVRPLIB (http://vrp.galgos.inf.puc-rio.br);
- the six Italian instances distributed with FILO2 (Accorsi and Vigo, 2024), from
  100,000 to 1,000,000 customers.

Software versions used for the experiments: Python 3.11, NumPy 2.x, SciPy 1.1x,
CMake 3.27, g++ 12.2.0.
