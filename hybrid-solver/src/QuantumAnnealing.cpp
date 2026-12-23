#include "Solvers.hpp"
#include "Utils.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <limits>
#include <random>
#include <omp.h>

template <typename RNG, bool UseFastExp>
void pimc_core(
    const TSPProblem& problem,
    const HybridConfig& config,
    int monte_carlo_steps,
    int num_trotter_slices,
    int num_cities,
    int num_neighbors,
    int moves_per_slice_step,
    float inv_effective_temperature,
    float initial_quantum_field,
    Matrix<int>& slice_adj,
    Matrix<int>& slices_tour_indices,
    Matrix<int>& slices_city_lookups,
    std::vector<RNG>& slice_random_engines,
    int sa_preannealing_steps,
    float effective_temperature
) {
    #pragma omp parallel
    {
        // Parallelised pre-annealing 
        if (sa_preannealing_steps > 0) {
            const float T_start = 5.0f * effective_temperature;

            for (int s = 0; s < sa_preannealing_steps; ++s) {
                float current_temperature = T_start - (T_start - effective_temperature)
                                             * ((float)s / sa_preannealing_steps);
                float inv_temperature = 1.0f / current_temperature;

                #pragma omp for schedule(static, 1)
                for (int p = 0; p < num_trotter_slices; ++p) {
                    auto& local_random_engine = slice_random_engines[p];
                    std::uniform_int_distribution<> city_index_dist(0, num_cities - 1);
                    std::uniform_int_distribution<> neighbor_rank_dist(0, num_neighbors - 1);
                    std::uniform_real_distribution<float> probability_dist(0.0f, 1.0f);

                    for (int attempt = 0; attempt < moves_per_slice_step; ++attempt) {
                        int idx_i  = city_index_dist(local_random_engine);
                        int city_i = slices_tour_indices[p][idx_i];
                        int idx_j  = (idx_i + 1 == num_cities) ? 0 : idx_i + 1;
                        int city_j = slices_tour_indices[p][idx_j];

                        int city_l = problem.nearest_neighbors[city_j][neighbor_rank_dist(local_random_engine)];
                        int idx_l  = slices_city_lookups[p][city_l];
                        int idx_k  = (idx_l == 0) ? num_cities - 1 : idx_l - 1;
                        int city_k = slices_tour_indices[p][idx_k];

                        if (idx_k == idx_i || idx_k == idx_j || idx_l == idx_i || idx_l == idx_j)
                            continue;

                        float delta_energy = (float)(problem.weights[city_i][city_k] + problem.weights[city_j][city_l])
                                            - (float)(problem.weights[city_i][city_j] + problem.weights[city_k][city_l]);

                        if (delta_energy > 0) {
                            if (delta_energy * inv_temperature > 20.0f) continue;
                            
                            float prob;
                            if constexpr (UseFastExp) prob = fast_exp(-delta_energy * inv_temperature);
                            else                      prob = std::exp(-delta_energy * inv_temperature);
                            
                            if (prob < probability_dist(local_random_engine)) continue;
                        }

                        auto update_adj = [&](int p_idx, int u, int old_v, int new_v) {
                            if (slice_adj[p_idx][2 * u] == old_v) slice_adj[p_idx][2 * u] = new_v;
                            else slice_adj[p_idx][2 * u + 1] = new_v;
                        };
                        update_adj(p, city_i, city_j, city_k);
                        update_adj(p, city_j, city_i, city_l);
                        update_adj(p, city_k, city_l, city_i);
                        update_adj(p, city_l, city_k, city_j);

                        int num_swaps = ((idx_k - idx_j + num_cities) % num_cities + 1) / 2;
                        for (int sw = 0; sw < num_swaps; ++sw) {
                            int left       = (idx_j + sw) % num_cities;
                            int right      = (idx_k - sw + num_cities) % num_cities;
                            int city_left  = slices_tour_indices[p][left];
                            int city_right = slices_tour_indices[p][right];
                            slices_tour_indices[p][left]        = city_right;
                            slices_tour_indices[p][right]       = city_left;
                            slices_city_lookups[p][city_right]  = left;
                            slices_city_lookups[p][city_left]   = right;
                        }
                    }
                }
            }
        }

        for (int step = 0; step < monte_carlo_steps; ++step) {
            static float quantum_coupling;
            static float two_gamma;

            #pragma omp single
            {
                float current_field = initial_quantum_field * (1.0f - (float)step / monte_carlo_steps);
                if (current_field < 1e-5f) current_field = 1e-5f;

                float coupling_arg = std::tanh(current_field * inv_effective_temperature);
                if (coupling_arg <= 0) coupling_arg = 1e-10f;
                quantum_coupling = (-effective_temperature / 2.0f) * std::log(coupling_arg);
                two_gamma = 2.0f * quantum_coupling;
            } 

            // Red-black sweep: a slice only couples to p-1 and p+1, so slices of the
            // same colour can be updated concurrently. With an odd number of slices
            // the ring closes on two even slices (P-1 and 0), so P-1 gets a third
            // colour of its own.
            const bool odd_ring = (num_trotter_slices % 2 == 1) && num_trotter_slices > 1;
            const int num_phases = odd_ring ? 3 : 2;
            for (int phase = 0; phase < num_phases; ++phase) {
                const int p_begin = (phase == 2) ? num_trotter_slices - 1 : phase;
                const int p_end   = (phase == 2 || !odd_ring) ? num_trotter_slices
                                                              : num_trotter_slices - 1;
                #pragma omp for schedule(static, 1)
                for (int p = p_begin; p < p_end; p += 2) {
                    const int prev_p_idx = (p == 0)                      ? num_trotter_slices - 1 : p - 1;
                    const int next_p_idx = (p == num_trotter_slices - 1) ? 0                      : p + 1;

                    auto& local_random_engine = slice_random_engines[p];
                    std::uniform_int_distribution<> city_index_dist(0, num_cities - 1);
                    std::uniform_int_distribution<> neighbor_rank_dist(0, num_neighbors - 1);
                    std::uniform_real_distribution<float> probability_dist(0.0f, 1.0f);

                    for (int attempt = 0; attempt < moves_per_slice_step; ++attempt) {
                        int idx_i  = city_index_dist(local_random_engine);
                        int city_i = slices_tour_indices[p][idx_i];
                        int idx_j  = (idx_i + 1 == num_cities) ? 0 : idx_i + 1;
                        int city_j = slices_tour_indices[p][idx_j];

                        int city_l = problem.nearest_neighbors[city_j][neighbor_rank_dist(local_random_engine)];
                        int idx_l  = slices_city_lookups[p][city_l];
                        int idx_k  = (idx_l == 0) ? num_cities - 1 : idx_l - 1;
                        int city_k = slices_tour_indices[p][idx_k];

                        if (idx_k == idx_i || idx_k == idx_j || idx_l == idx_i || idx_l == idx_j)
                            continue;

                        float delta_potential = (float)(problem.weights[city_i][city_k] + problem.weights[city_j][city_l])
                                               - (float)(problem.weights[city_i][city_j] + problem.weights[city_k][city_l]);

                        auto get_spin_sum = [&](int slice_idx, int u, int v) {
                            bool edge_exists = (slice_adj[slice_idx][2 * u] == v || slice_adj[slice_idx][2 * u + 1] == v);
                            return 2 * (int)edge_exists - 1;
                        };

                        float delta_kinetic = two_gamma * (float)(
                            (get_spin_sum(prev_p_idx, city_i, city_j) + get_spin_sum(next_p_idx, city_i, city_j)) + 
                            (get_spin_sum(prev_p_idx, city_k, city_l) + get_spin_sum(next_p_idx, city_k, city_l)) - 
                            (get_spin_sum(prev_p_idx, city_i, city_k) + get_spin_sum(next_p_idx, city_i, city_k)) - 
                            (get_spin_sum(prev_p_idx, city_j, city_l) + get_spin_sum(next_p_idx, city_j, city_l))
                        );

                        float total_energy_variation = delta_potential + delta_kinetic;

                        if (total_energy_variation > 0) {
                            if (total_energy_variation * inv_effective_temperature > 20.0f) continue;
                            
                            float prob;
                            if constexpr (UseFastExp) prob = fast_exp(-total_energy_variation * inv_effective_temperature);
                            else                      prob = std::exp(-total_energy_variation * inv_effective_temperature);
                            
                            if (prob < probability_dist(local_random_engine)) continue;
                        }

                        auto update_adj_p = [&](int u, int old_v, int new_v) {
                            if (slice_adj[p][2 * u] == old_v) slice_adj[p][2 * u] = new_v;
                            else slice_adj[p][2 * u + 1] = new_v;
                        };
                        update_adj_p(city_i, city_j, city_k);
                        update_adj_p(city_j, city_i, city_l);
                        update_adj_p(city_k, city_l, city_i);
                        update_adj_p(city_l, city_k, city_j);

                        int num_swaps = ((idx_k - idx_j + num_cities) % num_cities + 1) / 2;
                        for (int sw = 0; sw < num_swaps; ++sw) {
                            int left  = (idx_j + sw) % num_cities;
                            int right = (idx_k - sw + num_cities) % num_cities;
                            int c_l   = slices_tour_indices[p][left];
                            int c_r   = slices_tour_indices[p][right];
                            slices_tour_indices[p][left]     = c_r;
                            slices_tour_indices[p][right]    = c_l;
                            slices_city_lookups[p][c_r]      = left;
                            slices_city_lookups[p][c_l]      = right;
                        }
                    }
                }
            }
        }
    }
}

std::pair<std::vector<int>, float> quantum_annealing(
    const TSPProblem& problem,
    const HybridConfig& config,
    int monte_carlo_steps,
    float initial_quantum_field,
    float classic_temperature,
    int num_trotter_slices,
    int sa_preannealing_steps,
    uint64_t seed
) {
    const int    num_cities               = problem.N;
    const int    num_neighbors            = std::min(problem.M_neighbors, num_cities - 1);
    const int    moves_per_slice_step     = num_neighbors * num_cities;
    const float  effective_temperature    = static_cast<float>(num_trotter_slices) * classic_temperature;
    const float  inv_effective_temperature = 1.0f / effective_temperature;

    // Stream 0 initialises the tour, streams 1..P drive the Trotter slices.
    std::mt19937 initial_gen(derive_seed(seed, 0, 0));
    
    Matrix<int> slice_adj(num_trotter_slices, num_cities * 2);
    Matrix<int> slices_tour_indices(num_trotter_slices, num_cities);
    Matrix<int> slices_city_lookups(num_trotter_slices, num_cities);

    {
        TourMatrix initial_tour_mat = generate_random_tour(num_cities, initial_gen);
        std::vector<int> initial_tour_list = tour_matrix_to_list(initial_tour_mat);
        for (int p = 0; p < num_trotter_slices; ++p) {
            for (int idx = 0; idx < num_cities; ++idx) {
                int u = initial_tour_list[idx];
                int v = initial_tour_list[(idx + 1) % num_cities];
                int w = initial_tour_list[(idx - 1 + num_cities) % num_cities];
                slices_tour_indices[p][idx] = u;
                slices_city_lookups[p][u] = idx;
                slice_adj[p][2 * u] = v;
                slice_adj[p][2 * u + 1] = w;
            }
        }
    }

    auto dispatch_pimc = [&](auto& random_engines) {
        if (config.use_fast_exp) {
            pimc_core<std::decay_t<decltype(random_engines[0])>, true>(
                problem, config, monte_carlo_steps, num_trotter_slices, num_cities,
                num_neighbors, moves_per_slice_step, inv_effective_temperature,
                initial_quantum_field, slice_adj, slices_tour_indices,
                slices_city_lookups, random_engines, sa_preannealing_steps,
                effective_temperature);
        } else {
            pimc_core<std::decay_t<decltype(random_engines[0])>, false>(
                problem, config, monte_carlo_steps, num_trotter_slices, num_cities,
                num_neighbors, moves_per_slice_step, inv_effective_temperature,
                initial_quantum_field, slice_adj, slices_tour_indices,
                slices_city_lookups, random_engines, sa_preannealing_steps,
                effective_temperature);
        }
    };

    if (config.use_fast_rng) {
        std::vector<Xoroshiro128PlusPlus> slice_random_engines(num_trotter_slices);
        for (int p = 0; p < num_trotter_slices; ++p)
            slice_random_engines[p].seed_rng(derive_seed(seed, 1 + p, 0));
        dispatch_pimc(slice_random_engines);
    } else {
        std::vector<std::mt19937> slice_random_engines(num_trotter_slices);
        for (int p = 0; p < num_trotter_slices; ++p)
            slice_random_engines[p].seed(static_cast<std::mt19937::result_type>(derive_seed(seed, 1 + p, 0)));
        dispatch_pimc(slice_random_engines);
    }

    // Best slice
    double minimum_tour_length = std::numeric_limits<double>::max();
    int best_p = 0;
    for (int p = 0; p < num_trotter_slices; ++p) {
        double current_length = 0.0;
        const auto& tour = slices_tour_indices[p];
        for (int i = 0; i < num_cities; ++i) {
            int u = tour[i];
            int v = tour[(i + 1 == num_cities) ? 0 : i + 1];
            current_length += problem.weights[u][v];
        }
        if (current_length < minimum_tour_length) { minimum_tour_length = current_length; best_p = p; }
    }
    std::vector<int> best_tour(num_cities);
    std::copy(slices_tour_indices[best_p], slices_tour_indices[best_p] + num_cities, best_tour.begin());
    return {best_tour, minimum_tour_length};
}
