#pragma once
#include "Types.hpp"
#include "TSPProblem.hpp"
#include <vector>
#include <utility>
#include <random>

// ── Simulated Annealing ────────────────────────────────────────────────────
void simulated_annealing_optimization(
    const TSPProblem& problem,
    const HybridConfig& config,
    std::vector<int>& tour_list,
    std::vector<int>& pos_in_tour,
    TourMatrix& tour_matrix,
    float initial_temperature,
    float final_temperature,
    int annealing_steps,
    std::mt19937& rng
);

void local_search_2opt(
    const TSPProblem& problem,
    const HybridConfig& config,
    std::vector<int>& tour_list,
    std::vector<int>& pos_in_tour,
    TourMatrix& tour_matrix,
    int max_iterations,
    std::mt19937& rng
);

// ── Step 1: initial pool ────────────────────────────────────────────────────
std::vector<PoolEntry> generate_classical_pool(
    const TSPProblem& problem,
    const HybridConfig& config
);

// ── Step 2: edge frequency analysis ─────────────────────────────────────────
EdgeAnalysis analyze_edge_frequencies(
    const std::vector<PoolEntry>& pool,
    int N_S,
    float threshold,
    int N
);

// ── Step 3: graph contraction ───────────────────────────────────────────────
ContractionResult contract_graph(
    const std::vector<std::pair<int,int>>& fixed_edges,
    int N
);

// ── Step 4: sub-TSP construction ────────────────────────────────────────────
SubTSP build_sub_tsp(
    const TSPProblem& original_problem,
    const ContractionResult& contraction
);

// ── Step 5: parallel PIMC (Red-Black OpenMP) ────────────────────────────────
std::pair<std::vector<int>, float> quantum_annealing(
    const TSPProblem& problem,
    const HybridConfig& config,
    int monte_carlo_steps,
    float initial_quantum_field,
    float classic_temperature,
    int num_trotter_slices,
    int sa_preannealing_steps,
    uint64_t seed
);

std::vector<int> solve_sub_tsp_pimc(
    const SubTSP& sub_tsp,
    const HybridConfig& config,
    uint64_t seed
);

// ── Step 6: tour expansion ──────────────────────────────────────────────────
std::vector<int> expand_tour(
    const std::vector<int>& sub_tour,
    const SubTSP& sub_tsp,
    const ContractionResult& contraction,
    const TSPProblem& original_problem
);

// ── Step 7: pool update ─────────────────────────────────────────────────────
void update_pool(
    std::vector<PoolEntry>& pool,
    const std::vector<int>& new_tour,
    float new_energy,
    int N_I
);

// ── Main solver ─────────────────────────────────────────────────────────────
std::pair<std::vector<int>, float> hybrid_solve(
    const TSPProblem& problem,
    HybridConfig& config,
    bool verbose = true
);
