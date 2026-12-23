#!/usr/bin/env python3
"""
Solution Expansion Module with Hybrid PIMC TSP Solver

Expands solutions from reduced CVRP instances back to the original instance
and solves TSP for each route using the C++ Hybrid Classical + PIMC solver.

The hybrid solver combines:
1. Classical pool generation with 2-opt local search
2. Edge frequency analysis to identify fixed edges
3. Graph contraction to reduce problem size
4. PIMC (Path Integral Monte Carlo) quantum annealing for sub-TSP
5. Tour expansion and pool update
"""

import numpy as np
import math
import time
import subprocess
import tempfile
import os
import re
import shutil
import itertools
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Dict, Set, Optional
from dataclasses import dataclass, field
from cvrp_loader import CVRPInstance
from greedy_reduction import ReductionResult


TSP_SOLVERS = ("hybrid", "lkh", "concorde")
HELD_KARP_MAX = 12   # routes up to this many customers: exact by dynamic programming if Concorde fails


@dataclass
class TSPSolution:
    """Solution for a single TSP instance."""
    tour: List[int]          
    total_distance: int      
    solve_time: float        
    is_optimal: bool         
    pimc_time: float = 0.0   
    solver_total_time: float = 0.0  
    classical_time: float = 0.0     
    # True when hybrid_tsp timed out or failed and the nearest-neighbour tour was
    # used instead. Depends on wall-clock time, so it breaks reproducibility.
    fallback: bool = False
    # True when Concorde failed and the (also optimal) Held-Karp tour was used instead
    concorde_failed: bool = False


@dataclass
class ExpandedSolution:
    """Complete expanded solution for the original CVRP instance."""
    routes: List[TSPSolution]        # List of TSP solutions for each route
    total_distance: int              # Sum of all route distances
    total_customers: int             # Total customers served
    num_vehicles: int               # Number of vehicles used
    expansion_time: float           # Time for expansion process
    tsp_solve_time: float          # Wall-clock for all TSP solving 
    pimc_time: float               # Sum over routes of PIMC quantum-annealing time
    original_instance: CVRPInstance # Reference to original instance
    pimc_times: List[float] = field(default_factory=list)        
    classical_times: List[float] = field(default_factory=list)   # classical compute
    solver_total_times: List[float] = field(default_factory=list)  


class SolutionExpanderHybridPIMC:
    """
    Expands solutions from reduced CVRP back to original instance using Hybrid PIMC TSP solver.
    """

    def __init__(self,
                 tsp_time_limit: int = 60,
                 hybrid_executable: str = None,
                 # Hybrid algorithm parameters
                 pool_size: int = 50,
                 sample_size: int = 30,
                 threshold: float = 0.95,
                 patience: int = 10,
                 local_steps: int = 100,
                 # PIMC parameters
                 qa_g0: float = 300.0,
                 qa_t: float = 3.33,
                 qa_p: int = 30,
                 qa_steps: int = 1000,
                 m_neighbors: int = 20,
                 sa_preannealing: int = 100,
                 # Parallelism (across independent per-route TSPs)
                 n_jobs: int = 1,
                 omp_threads_per_job: Optional[int] = None,
                 seed: int = 0,
                 # Route TSP solver: "hybrid" (hybrid_tsp) or a classical baseline
                 tsp_solver: str = "hybrid",
                 lkh_executable: Optional[str] = None,
                 lkh_runs: int = 1,
                 lkh_initial_period: Optional[int] = None,
                 concorde_executable: Optional[str] = None,
                 verbose: bool = True):
        """
        Initialize solution expander with Hybrid PIMC solver.

        Args:
            tsp_time_limit: Safety timeout in seconds for each TSP
            hybrid_executable: Path to compiled hybrid_tsp executable
            tsp_solver: "hybrid" solves each route TSP with hybrid_tsp; the purely
                classical baselines are "lkh" (LKH-3, Helsgaun) and "concorde" (Concorde,
                exact). The hybrid parameters below are ignored with a classical solver.
            lkh_executable: Path to the LKH binary (default: <repo>/LKH-3/LKH,
                then LKH on the PATH)
            lkh_runs: LKH RUNS parameter (independent restarts per route)
            lkh_initial_period: LKH INITIAL_PERIOD parameter (length of the subgradient
                ascent that builds the candidate sets); None: LKH's default, max(n/2, 100),
                too short for routes far from the depot
            concorde_executable: Path to the Concorde binary (default:
                <repo>/concorde/concorde, then concorde on the PATH)

            Hybrid algorithm parameters:
            pool_size: Number of solutions in the pool (N_I)
            sample_size: Number of solutions sampled for edge frequency analysis (N_S)
            threshold: Edge fixing threshold (edges with freq >= threshold are fixed)
            patience: Convergence patience (stop after K iterations without improvement)
            local_steps: Number of local search steps for pool generation

            PIMC parameters:
            qa_g0: Initial transverse field strength (gamma_0)
            qa_t: Temperature for PIMC
            qa_p: Number of Trotter slices
            qa_steps: Number of QA Monte Carlo steps
            m_neighbors: Neighborhood size for 2-opt moves
            sa_preannealing: SA pre-annealing steps before PIMC

            seed: base seed; each route TSP gets a seed derived from it and from
                the route's customers (see `route_seed`)
        """
        self.tsp_time_limit = tsp_time_limit
        self.pool_size = pool_size
        self.sample_size = sample_size
        self.threshold = threshold
        self.patience = patience
        self.local_steps = local_steps
        self.qa_g0 = qa_g0
        self.qa_t = qa_t
        self.qa_p = qa_p
        self.qa_steps = qa_steps
        self.m_neighbors = m_neighbors
        self.sa_preannealing = sa_preannealing
        self.n_jobs = max(1, int(n_jobs))
        self.omp_threads_per_job = omp_threads_per_job
        self.seed = int(seed)
        self.verbose = verbose
        if tsp_solver not in TSP_SOLVERS:
            raise ValueError(f"tsp_solver must be one of {TSP_SOLVERS}, not {tsp_solver!r}")
        self.tsp_solver = tsp_solver
        self.lkh_runs = max(1, int(lkh_runs))
        self.lkh_initial_period = None if lkh_initial_period is None else int(lkh_initial_period)

        project_root = Path(__file__).parent.parent
        if tsp_solver == "concorde":
            if concorde_executable is None:
                concorde_executable = project_root / "concorde" / "concorde"
                if not concorde_executable.exists():
                    concorde_executable = shutil.which("concorde") or concorde_executable
            self.concorde_executable = str(concorde_executable)
            if not Path(self.concorde_executable).is_file():
                raise FileNotFoundError(
                    f"Concorde executable not found at {self.concorde_executable}. Build it with "
                    "bash scripts/build_concorde.sh")
            self.hybrid_executable = None
            return
        if tsp_solver == "lkh":
            if lkh_executable is None:
                lkh_executable = project_root / "LKH-3" / "LKH"
                if not lkh_executable.exists():
                    lkh_executable = shutil.which("LKH") or lkh_executable
            self.lkh_executable = str(lkh_executable)
            if not Path(self.lkh_executable).is_file():
                raise FileNotFoundError(
                    f"LKH executable not found at {self.lkh_executable}. "
                    "Build LKH-3 with bash scripts/build_lkh3.sh, or "
                    "pass its path with --lkh-exe."
                )
            self.hybrid_executable = None
            return

        # Find executable
        if hybrid_executable is None:
            hybrid_executable = project_root / "hybrid-solver" / "hybrid_tsp"

        self.hybrid_executable = str(hybrid_executable)

        # Check if executable exists
        if not Path(self.hybrid_executable).exists():
            raise FileNotFoundError(
                f"Hybrid PIMC executable not found at {self.hybrid_executable}. "
                "Please compile it first:\n"
                "  cd hybrid-solver && make"
            )

    def expand_solution(self,
                       original_instance: CVRPInstance,
                       reduction_result: ReductionResult,
                       reduced_solution) -> ExpandedSolution:
        """
        Expand a reduced solution back to the original instance.

        Args:
            original_instance: Original CVRP instance
            reduction_result: Result from the reduction algorithm
            reduced_solution: Solution on reduced instance 

        Returns:
            ExpandedSolution with TSP solutions for each route
        """
        start_time = time.time()

        # Step 1 Map reduced customers to original customers
        reduced_to_original_map = self._create_customer_mapping(reduction_result)

        # Step 2 Expand each route to its original customers 
        tasks = [] 
        for route_idx, reduced_route in enumerate(reduced_solution.routes):
            if not reduced_route:  # Skip empty routes
                continue
            expanded_customers = self._expand_route(reduced_route, reduced_to_original_map)
            if expanded_customers:
                tasks.append((route_idx, expanded_customers))

        num_routes = len(tasks)
        tsp_start_time = time.time()

        # Step 3 Solve the per-route TSPs, sequentially or in parallel.
        results = {}  # route_idx -> TSPSolution
        if self.n_jobs > 1 and num_routes > 1:
            max_workers = min(self.n_jobs, num_routes)
            if self.verbose:
                print(f"  Solving {num_routes} route TSPs with {max_workers} parallel workers"
                      f"{'' if self.omp_threads_per_job is None else f' (OMP_NUM_THREADS={self.omp_threads_per_job} each)'}...")

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(self._solve_route_tsp_hybrid_pimc,
                                    original_instance, customers, route_idx): route_idx
                    for route_idx, customers in tasks
                }
                completed = 0
                for future in as_completed(future_to_idx):
                    route_idx = future_to_idx[future]
                    tsp_solution = future.result()
                    results[route_idx] = tsp_solution
                    completed += 1
                    if self.verbose:
                        print(f"  Route {route_idx + 1} [{completed}/{num_routes}]: "
                              f"{len(tsp_solution.tour)} customers -> "
                              f"distance: {tsp_solution.total_distance} ({tsp_solution.solve_time:.1f}s)")
        else:
            for route_idx, customers in tasks:
                if self.verbose:
                    print(f"  Route {route_idx + 1}/{num_routes}: {len(customers)} customers", end="")
                tsp_solution = self._solve_route_tsp_hybrid_pimc(
                    original_instance, customers, route_idx
                )
                results[route_idx] = tsp_solution
                if self.verbose:
                    print(f" -> distance: {tsp_solution.total_distance} ({tsp_solution.solve_time:.1f}s)")

        tsp_solve_time = time.time() - tsp_start_time

        expanded_routes = []
        total_distance = 0
        total_customers = 0
        total_pimc_time = 0.0
        pimc_times = []
        classical_times = []
        solver_total_times = []
        for route_idx, _ in tasks:
            tsp_solution = results[route_idx]
            expanded_routes.append(tsp_solution)
            total_distance += tsp_solution.total_distance
            total_customers += len(tsp_solution.tour)
            total_pimc_time += tsp_solution.pimc_time
            pimc_times.append(tsp_solution.pimc_time)
            classical_times.append(tsp_solution.classical_time)
            solver_total_times.append(tsp_solution.solver_total_time)

        expansion_time = time.time() - start_time - tsp_solve_time

        return ExpandedSolution(
            routes=expanded_routes,
            total_distance=total_distance,
            total_customers=total_customers,
            num_vehicles=len(expanded_routes),
            expansion_time=expansion_time,
            tsp_solve_time=tsp_solve_time,
            pimc_time=total_pimc_time,
            original_instance=original_instance,
            pimc_times=pimc_times,
            classical_times=classical_times,
            solver_total_times=solver_total_times,
        )

    def _create_customer_mapping(self, reduction_result: ReductionResult) -> Dict[int, Set[int]]:
        """
        Create mapping from reduced customer indices to original customer sets.

        Args:
            reduction_result: Result from reduction algorithm

        Returns: Dictionary mapping reduced customer index to set of original customer indices
        """
        mapping = {}

        # Map cluster centroids to their original customers
        reduced_idx = 0
        for cluster in reduction_result.clusters:
            mapping[reduced_idx] = cluster.customers.copy()
            reduced_idx += 1

        # Map unassigned customers to themselves
        for customer_id in reduction_result.unassigned_customers:
            mapping[reduced_idx] = {customer_id}
            reduced_idx += 1

        return mapping

    def _expand_route(self,
                     reduced_route: List[int],
                     mapping: Dict[int, Set[int]]) -> Set[int]:
        """
        Expand a route from reduced instance to original customers.

        Args:
            reduced_route: Route in reduced instance (0-based customer indices)
            mapping: Mapping from reduced to original customers

        Returns:
            Set of original customer indices for this route
        """
        expanded_customers = set()

        for reduced_customer_idx in reduced_route:
            if reduced_customer_idx in mapping:
                expanded_customers.update(mapping[reduced_customer_idx])

        return expanded_customers

    def _solve_route_tsp_hybrid_pimc(self,
                                     original_instance: CVRPInstance,
                                     customers: Set[int],
                                     route_idx: int) -> TSPSolution:
        """
        Solve TSP for a single route using Hybrid PIMC C++ solver.

        Args:
            original_instance: Original CVRP instance
            customers: Set of customer indices to visit
            route_idx: Route index for logging

        Returns: TSPSolution with optimal tour
        """
        if len(customers) <= 1:
            # Trivial case
            customer_list = list(customers)
            if len(customer_list) == 0:
                return TSPSolution([], 0, 0.0, True)
            else:
                # Single customer: depot -> customer -> depot
                depot_coords = original_instance.depot_coordinates
                customer_coords = original_instance.coordinates[customer_list[0]]
                distance = self._euclidean_distance(depot_coords, customer_coords) * 2
                return TSPSolution(customer_list, distance, 0.0, True)

        if len(customers) == 2:
            # Two customers: simple calculation
            customer_list = sorted(list(customers))
            depot_coords = original_instance.depot_coordinates
            c1_coords = original_instance.coordinates[customer_list[0]]
            c2_coords = original_instance.coordinates[customer_list[1]]

            # depot -> c1 -> c2 -> depot
            d1 = self._euclidean_distance(depot_coords, c1_coords)
            d2 = self._euclidean_distance(c1_coords, c2_coords)
            d3 = self._euclidean_distance(c2_coords, depot_coords)
            distance = d1 + d2 + d3

            return TSPSolution(customer_list, distance, 0.0, True)

        # Convert customers to list
        customer_list = sorted(list(customers))

        try:
            if self.tsp_solver == "concorde" and len(customer_list) < 4:
                # Concorde needs >= 5 nodes: enumerate the 3! orders instead (also optimal)
                return self._solve_tsp_enumerate(original_instance, customer_list)

            # Create temporary TSP file in TSPLIB format
            with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.tsp') as f:
                tsp_file = f.name

                # Write TSPLIB format header
                f.write(f"NAME: route_{route_idx}\n")
                f.write(f"TYPE: TSP\n")
                f.write(f"DIMENSION: {len(customer_list) + 1}\n")  # +1 for depot
                f.write(f"EDGE_WEIGHT_TYPE: EUC_2D\n")
                f.write(f"NODE_COORD_SECTION\n")

                # Write depot as node 1
                depot_coords = original_instance.depot_coordinates
                f.write(f"1 {depot_coords[0]} {depot_coords[1]}\n")

                # Write customers as nodes 2..N
                for i, customer_idx in enumerate(customer_list):
                    coords = original_instance.coordinates[customer_idx]
                    f.write(f"{i + 2} {coords[0]} {coords[1]}\n")

                f.write("EOF\n")

            if self.tsp_solver == "lkh":
                return self._solve_tsp_file_lkh(original_instance, tsp_file, customer_list)
            if self.tsp_solver == "concorde":
                try:
                    return self._solve_tsp_file_concorde(original_instance, tsp_file, customer_list)
                except RuntimeError:
                    # Concorde fails on a few small routes (seen: 4-8 customers a few hundred
                    # metres apart, far from the depot): solve them exactly by dynamic programming
                    if len(customer_list) > HELD_KARP_MAX:
                        raise
                    solution = self._solve_tsp_held_karp(original_instance, customer_list)
                    solution.concorde_failed = True
                    return solution

            # Adjust parameters based on problem size
            n = len(customer_list) + 1
            pool_size = min(self.pool_size, max(10, n * 2))
            sample_size = min(self.sample_size, pool_size)

            # For small problems, reduce iterations
            if n <= 10:
                qa_steps = min(500, self.qa_steps)
                local_steps = min(50, self.local_steps)
                patience = min(5, self.patience)
            else:
                qa_steps = self.qa_steps
                local_steps = self.local_steps
                patience = self.patience

            # Call Hybrid PIMC solver
            solve_start = time.time()

            cmd = [
                self.hybrid_executable,
                tsp_file,
                "--pool-size", str(pool_size),
                "--sample-size", str(sample_size),
                "--threshold", str(self.threshold),
                "--patience", str(patience),
                "--local-steps", str(local_steps),
                "--qa-g0", str(self.qa_g0),
                "--qa-t", str(self.qa_t),
                "--qa-p", str(self.qa_p),
                "--qa-steps", str(qa_steps),
                "--m-neighbors", str(min(self.m_neighbors, n - 1)),
                "--sa-preannealing", str(self.sa_preannealing),
                "--seed", str(self.route_seed(customer_list)),
                "--quiet"
            ]


            env = None
            if self.omp_threads_per_job is not None:
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = str(self.omp_threads_per_job)

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.tsp_time_limit,
                env=env
            )
            solve_time = time.time() - solve_start

            # Clean up temporary file
            os.unlink(tsp_file)

            if result.returncode != 0:
                raise RuntimeError(f"Hybrid PIMC solver failed: {result.stderr}")


            distance = None
            tour = None
            solver_total_ms = 0.0
            pimc_ms = 0.0

            for line in result.stdout.split('\n'):
                if "SOLVE_TIME_MS:" in line:
   
                    m_total = re.search(r"SOLVE_TIME_MS:\s*([\d.]+)", line)
                    m_pimc = re.search(r"PIMC_TIME_MS:\s*([\d.]+)", line)
                    if m_total:
                        solver_total_ms = float(m_total.group(1))
                    if m_pimc:
                        pimc_ms = float(m_pimc.group(1))
                elif "DISTANCE:" in line:
                    parts = line.split("DISTANCE:")
                    if len(parts) > 1:
                        distance = float(parts[1].strip())
                elif "TOUR:" in line:
                    
                    parts = line.split("TOUR:")
                    if len(parts) > 1:
                        tour_str = parts[1].strip()
                        if tour_str:
                            tour_indices = [int(x) for x in tour_str.split()]

                            if 0 in tour_indices:
                                depot_pos = tour_indices.index(0)
                                tour_indices = tour_indices[depot_pos:] + tour_indices[:depot_pos]

                            tour = [customer_list[idx - 1] for idx in tour_indices if idx > 0]

            if distance is None or tour is None:
                raise RuntimeError(f"Failed to parse PIMC output (distance={distance}, tour={'found' if tour else 'missing'}): {result.stdout}")

            actual_distance = self._calculate_tour_distance(original_instance, tour)
            # Verify distances match (for debugging)
            if abs(distance - actual_distance) > 1:
                if self.verbose:
                    print(f"  [WARNING] Distance mismatch: C++={distance:.0f} vs Python={actual_distance}")


            pimc_time = pimc_ms / 1000.0
            solver_total_time = solver_total_ms / 1000.0
            classical_time = max(0.0, solver_total_time - pimc_time)

            return TSPSolution(
                tour=tour,  # Tour from PIMC solver
                total_distance=actual_distance,  # Verified distance of the tour
                solve_time=solve_time,
                is_optimal=True,  # PIMC solver provides optimized solution
                pimc_time=pimc_time,
                solver_total_time=solver_total_time,
                classical_time=classical_time,
            )

        except subprocess.TimeoutExpired:
            if self.verbose:
                print(f" [TIMEOUT]", end="")
            # Clean up temp file if it exists
            if 'tsp_file' in locals():
                try:
                    os.unlink(tsp_file)
                except:
                    pass

            # Fallback to nearest neighbor
            tour = self._construct_tour_nn(original_instance, customer_list)
            distance = self._calculate_tour_distance(original_instance, tour)
            return TSPSolution(
                tour=tour,
                total_distance=distance,
                solve_time=self.tsp_time_limit,
                is_optimal=False,
                fallback=True,
            )

        except Exception as e:
            if self.verbose:
                print(f" [ERROR: {e}]", end="")
            # Clean up temp file if it exists
            if 'tsp_file' in locals():
                try:
                    os.unlink(tsp_file)
                except:
                    pass

            tour = self._construct_tour_nn(original_instance, customer_list)
            distance = self._calculate_tour_distance(original_instance, tour)
            return TSPSolution(
                tour=tour,
                total_distance=distance,
                solve_time=0.0,
                is_optimal=False,
                fallback=True,
            )

    def _solve_tsp_file_lkh(self,
                            original_instance: CVRPInstance,
                            tsp_file: str,
                            customer_list: List[int]) -> TSPSolution:
        """Solve the route TSP written to `tsp_file` (depot = node 1) with LKH.

        Removes `tsp_file`. Timeouts and failures propagate to the caller, which
        falls back to the nearest-neighbour tour as for hybrid_tsp.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            par_file = os.path.join(tmpdir, "route.par")
            tour_file = os.path.join(tmpdir, "route.tour")
            with open(par_file, "w") as f:
                f.write(f"PROBLEM_FILE = {tsp_file}\n")
                f.write(f"OUTPUT_TOUR_FILE = {tour_file}\n")
                f.write(f"RUNS = {self.lkh_runs}\n")
                if self.lkh_initial_period is not None:
                    f.write(f"INITIAL_PERIOD = {self.lkh_initial_period}\n")
                # LKH's SEED is an unsigned int
                f.write(f"SEED = {self.route_seed(customer_list) % (2 ** 31)}\n")
                f.write("TRACE_LEVEL = 0\n")

            solve_start = time.time()
            try:
                result = subprocess.run(
                    [self.lkh_executable, par_file],
                    capture_output=True,
                    text=True,
                    timeout=self.tsp_time_limit,
                )
            finally:
                os.unlink(tsp_file)
            solve_time = time.time() - solve_start

            if result.returncode != 0 or not os.path.exists(tour_file):
                raise RuntimeError(f"LKH failed (exit {result.returncode}): "
                                   f"{result.stdout[-500:]}{result.stderr[-500:]}")

            # TOUR_SECTION lists 1-based node ids, terminated by -1
            nodes = []
            with open(tour_file) as f:
                in_section = False
                for line in f:
                    line = line.strip()
                    if line == "TOUR_SECTION":
                        in_section = True
                    elif in_section:
                        if line == "-1" or line == "EOF":
                            break
                        nodes.append(int(line))

        if sorted(nodes) != list(range(1, len(customer_list) + 2)):
            raise RuntimeError(f"LKH returned an invalid tour of {len(nodes)} nodes")
        depot_pos = nodes.index(1)
        nodes = nodes[depot_pos:] + nodes[:depot_pos]
        tour = [customer_list[node - 2] for node in nodes[1:]]

        return TSPSolution(
            tour=tour,
            total_distance=self._calculate_tour_distance(original_instance, tour),
            solve_time=solve_time,
            is_optimal=True,
            pimc_time=0.0,
            solver_total_time=solve_time,
            classical_time=solve_time,
        )

    def _solve_tsp_file_concorde(self,
                                 original_instance: CVRPInstance,
                                 tsp_file: str,
                                 customer_list: List[int]) -> TSPSolution:
        """Solve the route TSP written to `tsp_file` (depot = node 1) to optimality with
        Concorde. Removes `tsp_file`; timeouts and failures propagate as for LKH."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sol_file = os.path.join(tmpdir, "route.sol")
            solve_start = time.time()
            try:
                # cwd: Concorde writes its work files (.sav, .pul, ...) next to it; -x deletes them
                result = subprocess.run(
                    [self.concorde_executable, "-x",
                     "-s", str(self.route_seed(customer_list) % (2 ** 31)),
                     "-o", sol_file, tsp_file],
                    capture_output=True, text=True, timeout=self.tsp_time_limit, cwd=tmpdir,
                )
            finally:
                os.unlink(tsp_file)
            solve_time = time.time() - solve_start
            # Concorde can exit with a nonzero code after solving: success = the optimum is
            # reported and the tour written (the tour itself is checked below)
            if "Optimal Solution:" not in result.stdout or not os.path.exists(sol_file):
                raise RuntimeError(f"Concorde failed (exit {result.returncode}): "
                                   f"{result.stdout[-500:]}{result.stderr[-500:]}")
            # first the number of nodes, then the tour as 0-based node ids
            tokens = [int(x) for x in open(sol_file).read().split()]

        nodes = tokens[1:1 + tokens[0]]
        if sorted(nodes) != list(range(len(customer_list) + 1)):
            raise RuntimeError(f"Concorde returned an invalid tour of {len(nodes)} nodes")
        depot_pos = nodes.index(0)
        nodes = nodes[depot_pos:] + nodes[:depot_pos]
        tour = [customer_list[node - 1] for node in nodes[1:]]
        return TSPSolution(
            tour=tour,
            total_distance=self._calculate_tour_distance(original_instance, tour),
            solve_time=solve_time, is_optimal=True,
            solver_total_time=solve_time, classical_time=solve_time,
        )

    def _solve_tsp_enumerate(self,
                             original_instance: CVRPInstance,
                             customer_list: List[int]) -> TSPSolution:
        """Optimal tour of a route with very few customers, by enumerating the orders."""
        solve_start = time.time()
        tour = list(min(itertools.permutations(customer_list),
                        key=lambda t: self._calculate_tour_distance(original_instance, t)))
        solve_time = time.time() - solve_start
        return TSPSolution(
            tour=tour,
            total_distance=self._calculate_tour_distance(original_instance, tour),
            solve_time=solve_time, is_optimal=True,
            solver_total_time=solve_time, classical_time=solve_time,
        )

    def _solve_tsp_held_karp(self,
                             original_instance: CVRPInstance,
                             customer_list: List[int]) -> TSPSolution:
        """Optimal tour of a small route by Held-Karp dynamic programming, O(2^n n^2)."""
        solve_start = time.time()
        n = len(customer_list)
        pts = [original_instance.depot_coordinates] + [original_instance.coordinates[c]
                                                       for c in customer_list]
        d = [[self._euclidean_distance(a, b) for b in pts] for a in pts]
        # best[mask][j]: shortest path from the depot through the customers in mask, ending at
        # customer j (in mask); customer j is bit j - 1
        inf = float("inf")
        best = [[inf] * (n + 1) for _ in range(1 << n)]
        prev = [[0] * (n + 1) for _ in range(1 << n)]
        for j in range(1, n + 1):
            best[1 << (j - 1)][j] = d[0][j]
        for mask in range(1, 1 << n):
            for j in range(1, n + 1):
                cost = best[mask][j]
                if cost == inf:
                    continue
                for k in range(1, n + 1):
                    if mask & (1 << (k - 1)):
                        continue
                    nxt = mask | (1 << (k - 1))
                    if cost + d[j][k] < best[nxt][k]:
                        best[nxt][k] = cost + d[j][k]
                        prev[nxt][k] = j
        full = (1 << n) - 1
        last = min(range(1, n + 1), key=lambda j: (best[full][j] + d[j][0], j))
        nodes, mask = [], full
        while last:
            nodes.append(last)
            last, mask = prev[mask][last], mask & ~(1 << (last - 1))
        tour = [customer_list[j - 1] for j in reversed(nodes)]
        solve_time = time.time() - solve_start
        return TSPSolution(
            tour=tour,
            total_distance=self._calculate_tour_distance(original_instance, tour),
            solve_time=solve_time, is_optimal=True,
            solver_total_time=solve_time, classical_time=solve_time,
        )

    def route_seed(self, customer_list: List[int]) -> int:
        """Seed of the hybrid_tsp run for one route.

        Derived from the base seed and the route's smallest customer id (routes
        are disjoint, so it identifies the route) rather than from the route's
        position, so the same customer set always gets the same seed.
        """
        # int(): customer ids can be numpy integers, and with numpy >= 2 a numpy int64 % 2**63
        # overflows (with numpy 1.x it silently became a float of the same value).
        return (self.seed * 1_000_003 + int(min(customer_list))) % (2 ** 63)

    def _construct_tour_nn(self, instance: CVRPInstance, customer_list: List[int]) -> List[int]:
        """
        Construct a tour using nearest neighbor heuristic starting from depot.

        Args:
            instance: CVRP instance
            customer_list: List of customer indices to visit

        Returns:
            Ordered list of customer indices forming a tour
        """
        if not customer_list:
            return []

        if len(customer_list) == 1:
            return customer_list.copy()

        tour = []
        remaining = set(customer_list)
        current_pos = instance.depot_coordinates

        while remaining:
            # Find nearest unvisited customer
            nearest = None
            min_dist = float('inf')

            for customer_idx in remaining:
                coords = instance.coordinates[customer_idx]
                dist = self._euclidean_distance(current_pos, coords)
                if dist < min_dist:
                    min_dist = dist
                    nearest = customer_idx

            tour.append(nearest)
            remaining.remove(nearest)
            current_pos = instance.coordinates[nearest]

        return tour

    def _calculate_tour_distance(self, instance: CVRPInstance, tour: List[int]) -> int:
        """
        Calculate total tour distance including depot.

        Args:
            instance: CVRP instance
            tour: List of customer indices in visit order

        Returns:
            Total distance of the tour
        """
        if not tour:
            return 0

        depot_coords = instance.depot_coordinates
        total = 0

        # Depot to first customer
        total += self._euclidean_distance(depot_coords, instance.coordinates[tour[0]])

        # Between customers
        for i in range(len(tour) - 1):
            c1 = instance.coordinates[tour[i]]
            c2 = instance.coordinates[tour[i + 1]]
            total += self._euclidean_distance(c1, c2)

        # Last customer to depot
        total += self._euclidean_distance(instance.coordinates[tour[-1]], depot_coords)

        return total

    def _euclidean_distance(self, coord1: np.ndarray, coord2: np.ndarray) -> int:
        """Calculate rounded Euclidean distance between two points."""
        dx = float(coord1[0]) - float(coord2[0])
        dy = float(coord1[1]) - float(coord2[1])
        exact_dist = math.sqrt(dx * dx + dy * dy)
        return int(math.floor(exact_dist + 0.5))


# Convenience function
def expand_solution_hybrid_pimc(original_instance: CVRPInstance,
                                reduction_result: ReductionResult,
                                reduced_solution,
                                tsp_time_limit: int = 60,
                                hybrid_executable: str = None,
                                # Hybrid algorithm parameters
                                pool_size: int = 50,
                                sample_size: int = 30,
                                threshold: float = 0.95,
                                patience: int = 10,
                                local_steps: int = 100,
                                # PIMC parameters
                                qa_g0: float = 300.0,
                                qa_t: float = 3.33,
                                qa_p: int = 30,
                                qa_steps: int = 1000,
                                m_neighbors: int = 20,
                                sa_preannealing: int = 100,
                                n_jobs: int = 1,
                                omp_threads_per_job: Optional[int] = None,
                                seed: int = 0,
                                tsp_solver: str = "hybrid",
                                lkh_executable: Optional[str] = None,
                                lkh_runs: int = 1,
                                lkh_initial_period: Optional[int] = None,
                                concorde_executable: Optional[str] = None,
                                verbose: bool = True) -> ExpandedSolution:
    """
    Convenience function to expand a reduced solution using Hybrid PIMC.

    Args:
        original_instance: Original CVRP instance
        reduction_result: Reduction result
        reduced_solution: Solution on reduced instance 
        tsp_time_limit: Safety timeout for each TSP solve
        hybrid_executable: Path to Hybrid PIMC executable

        Hybrid parameters:
        pool_size: Pool size (N_I)
        sample_size: Sample size for frequency analysis (N_S)
        threshold: Edge fixing threshold
        patience: Convergence patience (K)
        local_steps: Local search steps

        PIMC parameters:
        qa_g0: Initial gamma
        qa_t: Temperature
        qa_p: Trotter slices
        qa_steps: QA MC steps
        m_neighbors: Neighborhood size
        sa_preannealing: SA pre-annealing steps

        tsp_solver: "hybrid" (hybrid_tsp) or a classical baseline: "lkh", "concorde"
        lkh_executable: Path to the LKH binary
        lkh_runs: LKH restarts per route
        lkh_initial_period: LKH INITIAL_PERIOD (None: LKH's default)
        concorde_executable: Path to the Concorde binary

    Returns: ExpandedSolution with complete tours
    """
    expander = SolutionExpanderHybridPIMC(
        tsp_time_limit=tsp_time_limit,
        hybrid_executable=hybrid_executable,
        pool_size=pool_size,
        sample_size=sample_size,
        threshold=threshold,
        patience=patience,
        local_steps=local_steps,
        qa_g0=qa_g0,
        qa_t=qa_t,
        qa_p=qa_p,
        qa_steps=qa_steps,
        m_neighbors=m_neighbors,
        sa_preannealing=sa_preannealing,
        n_jobs=n_jobs,
        omp_threads_per_job=omp_threads_per_job,
        seed=seed,
        tsp_solver=tsp_solver,
        lkh_executable=lkh_executable,
        lkh_runs=lkh_runs,
        lkh_initial_period=lkh_initial_period,
        concorde_executable=concorde_executable,
        verbose=verbose
    )
    return expander.expand_solution(original_instance, reduction_result, reduced_solution)
