#include "Utils.hpp"
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <random>


std::mt19937 gen(std::random_device{}());

// ── Tour conversions ────────────────────────────────────────────────────────

std::vector<int> tour_matrix_to_list(const TourMatrix& matrix) {
    int N = matrix.rows();
    std::vector<int> tour_list;
    tour_list.reserve(N);
    std::vector<bool> visited(N, false);

    int current = 0;
    tour_list.push_back(current);
    visited[current] = true;

    for (int step = 0; step < N - 1; ++step) {
        bool found = false;
        for (int next = 0; next < N; ++next) {
            if (matrix[current][next] == 1 && !visited[next]) {
                current = next;
                tour_list.push_back(current);
                visited[current] = true;
                found = true;
                break;
            }
        }
        if (!found) {
            for (int k = 0; k < N; ++k)
                if (!visited[k]) { current = k; tour_list.push_back(k); visited[k] = true; break; }
        }
    }
    return tour_list;
}

TourMatrix list_to_tour_matrix(const std::vector<int>& tour_list, int N) {
    TourMatrix matrix(N, N, 0);
    for (size_t i = 0; i < tour_list.size(); ++i) {
        int u = tour_list[i];
        int v = tour_list[(i + 1) % N];
        matrix[u][v] = matrix[v][u] = 1;
    }
    return matrix;
}

TourMatrix generate_random_tour(int N, std::mt19937& rng) {
    std::vector<int> nodes(N);
    std::iota(nodes.begin(), nodes.end(), 0);
    std::shuffle(nodes.begin(), nodes.end(), rng);
    return list_to_tour_matrix(nodes, N);
}

// ── 2-opt moves ─────────────────────────────────────────────────────────────

void apply_move_inplace(TourMatrix& matrix, int i, int j, int k, int l) {
    matrix[i][j] = matrix[j][i] = 0;
    matrix[k][l] = matrix[l][k] = 0;
    matrix[i][k] = matrix[k][i] = 1;
    matrix[j][l] = matrix[l][j] = 1;
}

void apply_move_list(std::vector<int>& tour, int idx_start, int idx_end) {
    int N = tour.size();
    int dist  = (idx_end - idx_start + N) % N;
    int swaps = (dist + 1) / 2;
    for (int s = 0; s < swaps; ++s) {
        int l = (idx_start + s) % N;
        int r = (idx_end - s + N) % N;
        std::swap(tour[l], tour[r]);
    }
}

// ── Energy computation ──────────────────────────────────────────────────────

float calculate_tour_energy(const std::vector<int>& tour, const DistMatrix& weights) {
    float energy = 0.0f;
    int N = tour.size();
    for (int i = 0; i < N; ++i)
        energy += (float)weights[tour[i]][tour[(i + 1) % N]];
    return energy;
}

float calculate_tour_energy_matrix(const TourMatrix& tour, const DistMatrix& weights) {
    float energy = 0.0f;
    int N = tour.rows();
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            if (tour[i][j]) energy += (float)weights[i][j];
    return energy;
}

float calculate_total_energy(const DistMatrix& weights, const TrotterSlices& tours, float J_perp) {
    float H = 0.0f;
    int P = tours.size();
    int N = tours[0].rows();
    for (const auto& tour : tours)
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j)
                if (tour[i][j]) H += (float)weights[i][j];
    if (P > 1 && J_perp != 0.0f) {
        for (int p = 0; p < P; ++p) {
            int prev_p = (p - 1 + P) % P;
            for (int r = 0; r < N; ++r)
                for (int c = r + 1; c < N; ++c) {
                    int s_curr = 2 * tours[p][r][c] - 1;
                    int s_prev = 2 * tours[prev_p][r][c] - 1;
                    H -= J_perp * (float)s_curr * (float)s_prev;
                }
        }
    }
    return H;
}

// ── Validation ──────────────────────────────────────────────────────────────

bool tour_valid(const std::vector<int>& tour, int N) {
    if ((int)tour.size() != N) return false;
    std::vector<bool> visited(N, false);
    for (int city : tour) {
        if (city < 0 || city >= N || visited[city]) return false;
        visited[city] = true;
    }
    return true;
}

// ── Printing ────────────────────────────────────────────────────────────────

void print_config(const HybridConfig& config) {
    std::cout << "=== Hybrid TSP Configuration ===" << std::endl;
    std::cout << "Pool size (N_I):    " << config.N_I << std::endl;
    std::cout << "Sample size (N_S):  " << config.N_S << std::endl;
    std::cout << "Edge threshold:     " << config.threshold << std::endl;
    std::cout << "Patience (K):       " << config.K << std::endl;
    std::cout << "Local search steps: " << config.sa_local_search_steps << std::endl;
    std::cout << "Stagnation thresh:  " << std::fixed << std::setprecision(2)
              << (config.stagnation_threshold * 100) << "%" << std::endl;
    std::cout << "--- PIMC (Parallelo Red-Black) ---" << std::endl;
    std::cout << "QA_G0:       " << config.QA_G0 << std::endl;
    std::cout << "QA_T:        " << config.QA_T
              << " (PT=" << config.QA_P * config.QA_T << ")" << std::endl;
    std::cout << "QA_P:        " << config.QA_P << std::endl;
    std::cout << "QA_steps:    " << config.QA_steps << std::endl;
    std::cout << "M_neighbors: " << config.M_neighbors << std::endl;
    std::cout << "SA pre-ann:  " << config.sa_preannealing << std::endl;
    // DIFF
    // Show whether Schraudolph's fast exponentiation is active.
    std::cout << "Fast Exp:    " << (config.use_fast_exp ? "ENABLED (Schraudolph)" : "DISABLED (std::exp)") << std::endl;
    std::cout << "=================================" << std::endl;
}

void print_pool_stats(const std::vector<PoolEntry>& pool) {
    if (pool.empty()) return;
    float sum = 0, min_e = pool[0].energy, max_e = pool[0].energy;
    for (const auto& e : pool) {
        sum   += e.energy;
        min_e  = std::min(min_e, e.energy);
        max_e  = std::max(max_e, e.energy);
    }
    std::cout << "Pool: min=" << min_e
              << ", avg=" << std::fixed << std::setprecision(1) << (sum / (float)pool.size())
              << ", max=" << max_e << std::endl;
}

void print_contraction_stats(const ContractionResult& contraction, int original_N) {
    std::cout << "Contraction: " << contraction.super_nodes.size() << " super-nodes, "
              << contraction.free_cities.size() << " free cities -> N_sub="
              << contraction.N_sub << " (from " << original_N << ")" << std::endl;
}
