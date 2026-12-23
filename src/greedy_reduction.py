#!/usr/bin/env python3
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import numpy as np
from scipy.spatial import cKDTree

from cvrp_loader import CVRPInstance


@dataclass
class Cluster:
    """A group of customers, represented in the reduced instance by its centroid."""
    centroid: np.ndarray  # centroid position
    customers: Set[int]   # set of customer indices in the group
    total_demand: int     # total demand of the customers in the group


@dataclass
class ReductionResult:
    """Result of the reduction: reduced instance and group -> customers mapping."""
    reduced_instance: CVRPInstance
    original_customers: int
    reduced_customers: int
    clusters: List[Cluster]
    unassigned_customers: np.ndarray
    reduction_ratio: float
    stats: Optional[Dict] = None


def create_reduced_instance(original_instance: CVRPInstance,
                            clusters: List[Cluster],
                            unassigned: np.ndarray) -> CVRPInstance:
    """
    Create the reduced CVRP instance: depot, one node per group (at its centroid,
    with the group's total demand), then one node per singleton customer.

    Args:
        original_instance: Original CVRP instance
        clusters: List of non-empty groups
        unassigned: Numpy array of the singleton customer IDs

    Returns: New CVRPInstance with reduced number of customers
    """
    new_dimension = 1 + len(clusters) + len(unassigned)

    new_coordinates = np.zeros((new_dimension, 2), dtype=np.float32)
    new_demands = np.zeros(new_dimension, dtype=np.int32)

    new_coordinates[0] = original_instance.coordinates[0]
    new_demands[0] = 0  # Depot has zero demand

    current_idx = 1

    for cluster in clusters:
        new_coordinates[current_idx] = cluster.centroid
        new_demands[current_idx] = cluster.total_demand
        current_idx += 1

    for customer_id in np.sort(unassigned):
        new_coordinates[current_idx] = original_instance.coordinates[customer_id]
        new_demands[current_idx] = original_instance.demands[customer_id]
        current_idx += 1

    return CVRPInstance(
        name=f"{original_instance.name}_reduced",
        comment=f"Reduced from {original_instance.dimension} to {new_dimension} nodes",
        dimension=new_dimension,
        capacity=original_instance.capacity,
        coordinates=new_coordinates,
        demands=new_demands,
        depot_idx=0,
        optimal_value=None,  
        num_vehicles=None,   # To be determined
        edge_weight_type=original_instance.edge_weight_type
    )


class GreedyReduction:
    def __init__(self, rho: float, size_cap: int = 4, neighbors: int = 10,
                 max_group_demand: int = None):
        """
        Args:
            rho: target reduction ratio, reduced nodes / customers, in (0, 1].
            size_cap: maximum number of customers in a group.
            neighbors: candidate neighbours per customer.
            max_group_demand: maximum total demand of a group (default: Q).
        """
        if not 0 < rho <= 1:
            raise ValueError(f"rho must be in (0, 1], not {rho}")
        self.rho = rho
        self.size_cap = size_cap
        self.neighbors = neighbors
        self.max_group_demand = max_group_demand

    def reduce(self, instance: CVRPInstance) -> ReductionResult:
        n = instance.dimension - 1
        groups = self._build_groups(instance)

        clusters, grouped = [], np.zeros(n + 1, dtype=bool)
        for members in groups:
            pos = instance.coordinates[members].astype(np.float64)
            clusters.append(Cluster(
                centroid=pos.mean(axis=0).astype(np.float32),
                customers=set(members),
                total_demand=int(instance.demands[members].sum()),
            ))
            grouped[members] = True
        unassigned = (np.flatnonzero(~grouped[1:]) + 1).astype(np.int32)

        reduced_instance = create_reduced_instance(instance, clusters, unassigned)
        reduced = len(clusters) + len(unassigned)
        sizes = [len(c.customers) for c in clusters]
        return ReductionResult(
            reduced_instance=reduced_instance,
            original_customers=n,
            reduced_customers=reduced,
            clusters=clusters,
            unassigned_customers=unassigned,
            reduction_ratio=reduced / n if n > 0 else 1.0,
            stats={
                "method": "greedy",
                "target_rho": self.rho,
                "size_cap": self.size_cap,
                "neighbors": self.neighbors,
                "groups": len(clusters),
                "group_size_mean": float(np.mean(sizes)) if sizes else 0.0,
                "group_size_max": max(sizes) if sizes else 0,
                "unassigned": int(len(unassigned)),
            },
        )

    def _candidate_pairs(self, instance: CVRPInstance):
        """Pairs (a, b), a < b, with a in the neighbours of b or vice versa, sorted."""
        n = instance.dimension - 1
        coords = instance.coordinates[1:].astype(np.float64)
        k = min(self.neighbors, n - 1)
        dist, idx = cKDTree(coords).query(coords, k=k + 1)
        i = np.repeat(np.arange(1, n + 1), k)
        j = idx[:, 1:].ravel() + 1
        d = dist[:, 1:].ravel()
        a, b = np.minimum(i, j), np.maximum(i, j)
        _, first = np.unique(a * (n + 1) + b, return_index=True)
        a, b, d = a[first], b[first], d[first]
        order = np.lexsort((b, a, d))
        return a[order].tolist(), b[order].tolist()

    def _build_groups(self, instance: CVRPInstance):
        n = instance.dimension - 1
        if n < 2:
            return []
        cap = int(instance.capacity if self.max_group_demand is None
                  else min(instance.capacity, self.max_group_demand))
        wanted = int(round(n * (1 - self.rho)))

        parent = list(range(n + 1))
        size = [1] * (n + 1)
        demand = instance.demands.astype(int).tolist()

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        merges = 0
        for a, b in zip(*self._candidate_pairs(instance)):
            if merges >= wanted:
                break
            ra, rb = find(a), find(b)
            if (ra == rb or size[ra] + size[rb] > self.size_cap
                    or demand[ra] + demand[rb] > cap):
                continue
            parent[rb] = ra
            size[ra] += size[rb]
            demand[ra] += demand[rb]
            merges += 1

        members = {}
        for c in range(1, n + 1):
            members.setdefault(find(c), []).append(c)
        return [m for _, m in sorted(members.items()) if len(m) > 1]
