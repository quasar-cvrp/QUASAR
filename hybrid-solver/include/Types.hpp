#pragma once
#include "Matrix.hpp"
#include <vector>
#include <string>
#include <utility>

// ── Base type ───────────────────────────────────────────────────────────────
// TourMatrix = Matrix<uint8_t>, DistMatrix = Matrix<int32_t> (from Matrix.hpp)
using TrotterSlices = std::vector<TourMatrix>;

// ── Base structures ─────────────────────────────────────────────────────────

// ── Hybrid structures ───────────────────────────────────────────────────────

struct SuperNode {
    int id;
    std::vector<int> cities;
    int endpoint_A;
    int endpoint_B;
    float internal_distance;
};

struct SubTSPEntity {
    bool is_super_node;
    int original_id;
};

struct PoolEntry {
    std::vector<int> tour;
    float energy;
    int age;
    bool operator<(const PoolEntry& other) const { return energy < other.energy; }
};

struct EdgeAnalysis {
    Matrix<float> frequency_matrix;
    std::vector<std::pair<int,int>> fixed_edges;
    int num_fixed;
};

struct ContractionResult {
    std::vector<SuperNode> super_nodes;
    std::vector<int> free_cities;
    std::vector<int> city_to_super_node;
    int N_sub;
};

struct SubTSP {
    int N_sub;
    DistMatrix sub_weights;
    std::vector<SubTSPEntity> entity_map;
};

// ── Configuration ───────────────────────────────────────────────────────────
struct HybridConfig {
    // Pool
    int    N_I                  = 50;
    int    N_S                  = 30;
    float  threshold            = 0.95f;
    int    K                    = 10;
    int    sa_local_search_steps = 100;
    float  stagnation_threshold = 0.0f;

    // PIMC
    float  QA_G0          = 300.0f;
    float  QA_T           = 3.33f;
    int    QA_P           = 30;
    int    QA_steps       = 1000;
    int    M_neighbors    = 20;
    int    sa_preannealing = 100;
    bool   use_fast_exp   = false;
    bool   use_fast_rng   = false;

    // Base seed: every random stream of the solver is derived from it, so a run
    // is reproducible and does not depend on the number of OpenMP threads.
    uint64_t seed         = 0;
};
