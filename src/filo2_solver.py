#!/usr/bin/env python3

import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from cvrp_loader import CVRPInstance
from greedy_reduction import ReductionResult


@dataclass
class Filo2Solution:

    num_trucks_used: int
    total_distance: int
    routes: List[List[int]]  
    solve_time: float
    is_optimal: bool  


# Default location of the compiled binary: <repo>/filo2/build/filo2
_DEFAULT_FILO2 = Path(__file__).resolve().parent.parent / "filo2" / "build" / "filo2"

# FILO2's own default number of core-optimization iterations.
DEFAULT_FILO2_ITERATIONS = 100000


class Filo2Solver:
    """FILO2 solver for reduced CVRP instances.

    FILO2 has two mutually exclusive builds, chosen at compile time:

    - iteration-based (default build): the core optimization runs a fixed number
      of iterations (--coreopt-iterations). Given the seed, the result is
      deterministic, so the reduced routes are reproducible.
    - time-based (-DENABLE_TIMELIMIT=1): the core optimization runs for a time
      budget (--optimization-seconds). The number of iterations depends on the
      machine speed and load, so the same seed gives different routes.

    Args:
        iterations: core-optimization iterations (iteration-based build).
        time_limit: optimization budget in seconds (time-based build). At most
            one of `iterations` and `time_limit` may be given; with neither,
            DEFAULT_FILO2_ITERATIONS iterations are used.
        filo2_executable: path to the compiled `filo2` binary, built in the mode
            matching the argument above. Defaults to <repo>/filo2/build/filo2.
        seed: random seed passed to FILO2.
        extra_args: optional list of additional CLI tokens forwarded verbatim
            (e.g. ["--granular-neighbors", "50"]).
    """

    def __init__(self,
                 iterations: Optional[int] = None,
                 time_limit: Optional[int] = None,
                 filo2_executable: Optional[str] = None,
                 seed: int = 0,
                 extra_args: Optional[List[str]] = None):
        if iterations is not None and time_limit is not None:
            raise ValueError("Give at most one of `iterations` and `time_limit`.")
        if iterations is None and time_limit is None:
            iterations = DEFAULT_FILO2_ITERATIONS
        self.iterations = int(iterations) if iterations is not None else None
        self.time_limit = int(time_limit) if time_limit is not None else None
        self.filo2_executable = str(filo2_executable) if filo2_executable else str(_DEFAULT_FILO2)
        self.seed = int(seed)
        self.extra_args = list(extra_args) if extra_args else []

        if not os.path.isfile(self.filo2_executable):
            raise FileNotFoundError(
                f"FILO2 executable not found at '{self.filo2_executable}'. "
                f"See README.md, section Build."
            )
    # Public API s
    def solve_from_reduction_result(self,
                                    reduction_result: ReductionResult,
                                    max_trucks: Optional[int] = None) -> Filo2Solution:
        return self.solve_reduced_instance(reduction_result.reduced_instance, max_trucks)

    def solve_reduced_instance(self,
                              reduced_instance: CVRPInstance,
                              max_trucks: Optional[int] = None) -> Filo2Solution:
        """Solve a reduced CVRP instance with FILO2."""
        with tempfile.TemporaryDirectory(prefix="filo2_") as tmpdir:
            tmpdir_path = Path(tmpdir)
            instance_name = (reduced_instance.name or "reduced").replace(" ", "_")
            instance_path = tmpdir_path / f"{instance_name}.vrp"
            self._write_cvrplib(reduced_instance, instance_path)

            # FILO2 needs the output directory to end with a separator; it writes
            # <outpath><basename>_seed-<seed>.vrp.sol and ..._seed-<seed>.out
            outpath = str(tmpdir_path) + os.sep
            if self.iterations is not None:
                budget = ["--coreopt-iterations", str(self.iterations)]
            else:
                budget = ["--optimization-seconds", str(self.time_limit)]
            cmd = [
                self.filo2_executable,
                str(instance_path),
                "--outpath", outpath,
                "--seed", str(self.seed),
                *budget,
                *self.extra_args,
            ]

            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.time_limit + 600 if self.time_limit is not None else None,
            )
            # FILO2 rejects the flag of the other build with exit code 0.
            if "unknown argument" in proc.stdout:
                mode = "iteration-based" if self.iterations is not None else "time-based"
                raise RuntimeError(
                    f"'{self.filo2_executable}' was not built as {mode} FILO2 "
                    f"(see README.md, section Build).\nOutput:\n{proc.stdout}"
                )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FILO2 exited with code {proc.returncode}.\n"
                    f"Command: {' '.join(cmd)}\n"
                    f"Output:\n{proc.stdout}"
                )

            basename = instance_path.name  # e.g. "reduced.vrp"
            sol_file = tmpdir_path / f"{basename}_seed-{self.seed}.vrp.sol"
            out_file = tmpdir_path / f"{basename}_seed-{self.seed}.out"

            if not sol_file.exists():
                raise RuntimeError(
                    f"FILO2 did not produce a solution file at '{sol_file}'.\n"
                    f"Output:\n{proc.stdout}"
                )

            routes, sol_cost = self._parse_solution(sol_file)
            solve_time = self._parse_out_time(out_file)

            return Filo2Solution(
                num_trucks_used=len(routes),
                total_distance=sol_cost,
                routes=routes,
                solve_time=solve_time,
                is_optimal=False,
            )

    # I/O helpers

    @staticmethod
    def _write_cvrplib(instance: CVRPInstance, path: Path) -> None:

        coords = instance.coordinates
        demands = instance.demands
        dim = instance.dimension

        lines = [
            f"NAME : {instance.name or 'reduced'}",
            "COMMENT : reduced CVRP instance (QUASAR greedy reduction)",
            "TYPE : CVRP",
            f"DIMENSION : {dim}",
            "EDGE_WEIGHT_TYPE : EUC_2D",
            f"CAPACITY : {int(instance.capacity)}",
            "NODE_COORD_SECTION",
        ]
        # 1-based node ids; depot first (its index in the array is depot_idx==0).
        for i in range(dim):
            x = float(coords[i][0])
            y = float(coords[i][1])
            lines.append(f"{i + 1} {x:.6f} {y:.6f}")

        lines.append("DEMAND_SECTION")
        for i in range(dim):
            lines.append(f"{i + 1} {int(demands[i])}")

        lines.append("DEPOT_SECTION")
        lines.append("1")
        lines.append("-1")
        lines.append("EOF")

        path.write_text("\n".join(lines) + "\n")

    @staticmethod
    def _parse_solution(sol_file: Path) -> tuple[List[List[int]], int]:

        routes: List[List[int]] = []
        cost = 0
        for line in sol_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("Route"):
                _, _, rest = line.partition(":")
                customers = [int(tok) - 1 for tok in rest.split()]
                if customers:
                    routes.append(customers)
            elif line.startswith("Cost"):
                m = re.search(r"[-+]?\d+", line)
                if m:
                    cost = int(round(float(m.group(0))))
        return routes, cost

    @staticmethod
    def _parse_out_time(out_file: Path) -> float:
        """Parse the elapsed time (seconds) from FILO2's `.out` file (cost<TAB>time)."""
        try:
            content = out_file.read_text().split()
            if len(content) >= 2:
                return float(content[1])
        except (OSError, ValueError):
            pass
        return 0.0


# Convenience functions 
def solve_reduced_cvrp(reduced_instance: CVRPInstance,
                      iterations: Optional[int] = None,
                      time_limit: Optional[int] = None,
                      filo2_executable: Optional[str] = None,
                      seed: int = 0) -> Filo2Solution:
    """Convenience function to solve a reduced CVRP instance with FILO2."""
    solver = Filo2Solver(iterations=iterations, time_limit=time_limit,
                         filo2_executable=filo2_executable, seed=seed)
    return solver.solve_reduced_instance(reduced_instance)


def solve_from_reduction(reduction_result: ReductionResult,
                        iterations: Optional[int] = None,
                        time_limit: Optional[int] = None,
                        filo2_executable: Optional[str] = None,
                        seed: int = 0) -> Filo2Solution:
    """Convenience function to solve directly from a reduction result with FILO2."""
    solver = Filo2Solver(iterations=iterations, time_limit=time_limit,
                         filo2_executable=filo2_executable, seed=seed)
    return solver.solve_from_reduction_result(reduction_result)
