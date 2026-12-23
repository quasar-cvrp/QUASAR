#include "Solvers.hpp"
#include "Utils.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <limits>
#include <chrono>
#include <random>
#include <omp.h>

// Simulated Annealing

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
) {
    int num_cities    = problem.N;
    int num_neighbors = std::min(problem.M_neighbors, num_cities - 1);

    std::uniform_int_distribution<> city_index_dist(0, num_cities - 1);
    std::uniform_int_distribution<> neighbor_rank_dist(0, num_neighbors - 1);
    std::uniform_real_distribution<float> probability_dist(0.0f, 1.0f);

    int moves_per_temperature_step = num_neighbors * num_cities;

    for (int step = 0; step < annealing_steps; ++step) {
        float current_temperature = initial_temperature - (initial_temperature - final_temperature) * ((float)step / annealing_steps);
        const float inv_temperature = 1.0f / current_temperature;

        for (int attempt = 0; attempt < moves_per_temperature_step; ++attempt) {
            int idx_i  = city_index_dist(rng);
            int city_i = tour_list[idx_i];
            int idx_j  = (idx_i + 1 == num_cities) ? 0 : idx_i + 1;
            int city_j = tour_list[idx_j];

            // city_l chosen among the k nearest neighbours of city_j.
            int city_l = problem.nearest_neighbors[city_j][neighbor_rank_dist(rng)];
            int idx_l  = pos_in_tour[city_l];
            int idx_k  = (idx_l == 0) ? num_cities - 1 : idx_l - 1;
            int city_k = tour_list[idx_k];

            if (idx_k == idx_i || idx_k == idx_j || idx_l == idx_i || idx_l == idx_j)
                continue;

            // cost delta of the 2-opt move: removes (i,j) and (k,l), inserts (i,k) and (j,l)
            float delta_energy = (float)(problem.weights[city_i][city_k] + problem.weights[city_j][city_l]) -
                                  (float)(problem.weights[city_i][city_j] + problem.weights[city_k][city_l]);

            if (delta_energy > 0) {
                if (delta_energy * inv_temperature > 20.0f) continue; // fast reject: prob < 2e-9
                
                // Integrated fast_exp (Schraudolph) as a toggleable option.
                float prob = config.use_fast_exp ? fast_exp(-delta_energy * inv_temperature) 
                                                  : std::exp(-delta_energy * inv_temperature);
                if (prob < probability_dist(rng)) continue;
            }

            apply_move_inplace(tour_matrix, city_i, city_j, city_k, city_l);
            // reverses the segment [idx_j, idx_k] in the tour and updates the position lookup
            int num_swaps = ((idx_k - idx_j + num_cities) % num_cities + 1) / 2;
            for (int s = 0; s < num_swaps; ++s) {
                int left       = (idx_j + s) % num_cities;
                int right      = (idx_k - s + num_cities) % num_cities;
                int city_left  = tour_list[left];
                int city_right = tour_list[right];
                tour_list[left]         = city_right;
                tour_list[right]        = city_left;
                pos_in_tour[city_right] = left;
                pos_in_tour[city_left]  = right;
            }
        }
    }
}

void local_search_2opt(
    const TSPProblem& problem,
    const HybridConfig& config,
    std::vector<int>& tour_list,
    std::vector<int>& pos_in_tour,
    TourMatrix& tour_matrix,
    int max_iterations,
    std::mt19937& rng
) {
    simulated_annealing_optimization(
        problem, config, tour_list, pos_in_tour, tour_matrix,
        0.01f, 0.001f, max_iterations, rng
    );
}

// Step 1: initial pool 

std::vector<PoolEntry> generate_classical_pool(
    const TSPProblem& problem,
    const HybridConfig& config
) {
    int N_I = config.N_I;
    int local_search_steps = config.sa_local_search_steps;
    std::vector<PoolEntry> pool(N_I);

    // Parallelized initial pool generation using OpenMP.
    // Each pool entry has its own RNG stream, derived from the base seed and the
    // entry index, so the pool does not depend on how entries map to threads.
    #pragma omp parallel
    {
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < N_I; ++i) {
            std::mt19937 local_gen(derive_seed(config.seed, STREAM_POOL, i));
            TourMatrix tour_matrix = generate_random_tour(problem.N, local_gen);
            std::vector<int> tour_list = tour_matrix_to_list(tour_matrix);

            std::vector<int> pos_in_tour(problem.N);
            for (int idx = 0; idx < problem.N; ++idx)
                pos_in_tour[tour_list[idx]] = idx;

            simulated_annealing_optimization(
                problem, config, tour_list, pos_in_tour, tour_matrix,
                100.0f, 0.1f, local_search_steps, local_gen
            );

            float energy = calculate_tour_energy(tour_list, problem.weights);
            pool[i] = {tour_list, energy, 0};
        }
    }
    std::sort(pool.begin(), pool.end());
    return pool;
}

// Step 2: edge frequency analysis

EdgeAnalysis analyze_edge_frequencies(
    const std::vector<PoolEntry>& pool,
    int N_S,
    float threshold,
    int N
) {
    EdgeAnalysis result;
    result.frequency_matrix.assign(N, N, 0.0f);

    int sample_size = std::min(N_S, (int)pool.size());
    std::vector<int> indices(pool.size());
    std::iota(indices.begin(), indices.end(), 0);
    std::shuffle(indices.begin(), indices.end(), gen);

    // Parallelized edge frequency counting.
    // Each thread accumulates frequencies for its subset of samples.
    // The normalization and fixed edge identification are also parallelized.
    #pragma omp parallel
    {
        // Thread-local matrix to avoid write conflicts (false sharing/locking)
        // Initialised to zero.
        Matrix<float> local_freq(N, N, 0.0f);

        #pragma omp for schedule(dynamic)
        for (int i = 0; i < sample_size; ++i) {
            const auto& tour = pool[indices[i]].tour;
            for (size_t j = 0; j < tour.size(); ++j) {
                int a = tour[j];
                int b = tour[(j + 1) % tour.size()];
                local_freq[a][b] += 1.0f;
                local_freq[b][a] += 1.0f;
            }
        }

        // Manual reduction: sums the local matrices into the global one
        #pragma omp critical
        {
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < N; ++c) {
                    if (local_freq[r][c] > 0) {
                        result.frequency_matrix[r][c] += local_freq[r][c];
                    }
                }
            }
        }
    }

    // normalises and fixes the edges whose frequency exceeds the threshold
    int total_fixed = 0;
    #pragma omp parallel for reduction(+:total_fixed) schedule(static)
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            result.frequency_matrix[i][j] /= sample_size;
            result.frequency_matrix[j][i]  = result.frequency_matrix[i][j];
            if (result.frequency_matrix[i][j] >= threshold) {
                #pragma omp critical
                result.fixed_edges.push_back({i, j});
                total_fixed++;
            }
        }
    }
    // The parallel loop appends in thread order: sort so that the contraction
    // (which walks the adjacency lists built from this vector) is deterministic.
    std::sort(result.fixed_edges.begin(), result.fixed_edges.end());
    result.num_fixed = total_fixed;
    return result;
}

// Step 3: graph contraction

ContractionResult contract_graph(
    const std::vector<std::pair<int,int>>& fixed_edges,
    int N
) {
    ContractionResult result;
    result.city_to_super_node.assign(N, -1);

    std::vector<std::vector<int>> adj(N);
    for (const auto& edge : fixed_edges) {
        adj[edge.first].push_back(edge.second);
        adj[edge.second].push_back(edge.first);
    }

    std::vector<int> degree(N, 0);
    for (int i = 0; i < N; ++i) degree[i] = adj[i].size();

    std::vector<bool> visited(N, false);
    int super_node_id = 0;

    // Chains (nodes with degree 1 as endpoints)
    for (int start = 0; start < N; ++start) {
        if (degree[start] == 1 && !visited[start]) {
            SuperNode sn;
            sn.id = super_node_id++;
            int current = start;
            while (current != -1) {
                visited[current] = true;
                sn.cities.push_back(current);
                result.city_to_super_node[current] = sn.id;
                int next = -1;
                for (int neighbor : adj[current])
                    if (!visited[neighbor]) { next = neighbor; break; }
                current = next;
            }
            if (sn.cities.size() >= 2) {
                sn.endpoint_A = sn.cities.front();
                sn.endpoint_B = sn.cities.back();
                result.super_nodes.push_back(sn);
            } else {
                result.city_to_super_node[sn.cities[0]] = -1;
                super_node_id--;
            }
        }
    }

    // Cycles (all with degree 2)
    for (int start = 0; start < N; ++start) {
        if (degree[start] == 2 && !visited[start]) {
            SuperNode sn;
            sn.id = super_node_id++;
            int current = start;
            while (!visited[current]) {
                visited[current] = true;
                sn.cities.push_back(current);
                result.city_to_super_node[current] = sn.id;
                for (int neighbor : adj[current])
                    if (!visited[neighbor]) { current = neighbor; break; }
            }
            if (sn.cities.size() >= 2) {
                sn.endpoint_A = sn.cities.front();
                sn.endpoint_B = sn.cities.back();
                result.super_nodes.push_back(sn);
            } else {
                for (int city : sn.cities) result.city_to_super_node[city] = -1;
                super_node_id--;
            }
        }
    }

    for (int i = 0; i < N; ++i)
        if (result.city_to_super_node[i] == -1)
            result.free_cities.push_back(i);

    result.N_sub = result.free_cities.size() + result.super_nodes.size();
    return result;
}

// Step 4: sub-TSP construction

SubTSP build_sub_tsp(
    const TSPProblem& original_problem,
    const ContractionResult& contraction
) {
    SubTSP result;
    result.N_sub = contraction.N_sub;
    result.entity_map.reserve(result.N_sub);

    for (int city : contraction.free_cities)
        result.entity_map.push_back({false, city});
    for (const auto& sn : contraction.super_nodes)
        result.entity_map.push_back({true, sn.id});

    // distance between entities: if a super-node is involved, take the min over its endpoints
    result.sub_weights.assign(result.N_sub, result.N_sub, 0);

    // Parallelized Sub-TSP weight matrix computation.
    // Using schedule(dynamic) because distance calculation complexity varies 
    // depending on whether entities are free cities or super-nodes.
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < result.N_sub; ++i) {
        for (int j = i + 1; j < result.N_sub; ++j) {
            int32_t dist = std::numeric_limits<int32_t>::max();
            const auto& ei = result.entity_map[i];
            const auto& ej = result.entity_map[j];

            if (!ei.is_super_node && !ej.is_super_node) {
                dist = original_problem.weights[ei.original_id][ej.original_id];
            } else if (!ei.is_super_node && ej.is_super_node) {
                int city = ei.original_id;
                const auto& sn = contraction.super_nodes[ej.original_id];
                dist = std::min(original_problem.weights[city][sn.endpoint_A],
                                original_problem.weights[city][sn.endpoint_B]);
            } else if (ei.is_super_node && !ej.is_super_node) {
                const auto& sn = contraction.super_nodes[ei.original_id];
                int city = ej.original_id;
                dist = std::min(original_problem.weights[sn.endpoint_A][city],
                                original_problem.weights[sn.endpoint_B][city]);
            } else {
                const auto& sn1 = contraction.super_nodes[ei.original_id];
                const auto& sn2 = contraction.super_nodes[ej.original_id];
                dist = std::min({
                    original_problem.weights[sn1.endpoint_A][sn2.endpoint_A],
                    original_problem.weights[sn1.endpoint_A][sn2.endpoint_B],
                    original_problem.weights[sn1.endpoint_B][sn2.endpoint_A],
                    original_problem.weights[sn1.endpoint_B][sn2.endpoint_B]
                });
            }
            result.sub_weights[i][j] = result.sub_weights[j][i] = dist;
        }
    }
    return result;
}

// Step 5: solve the sub-TSP with PIMC 

std::vector<int> solve_sub_tsp_pimc(
    const SubTSP& sub_tsp,
    const HybridConfig& config,
    uint64_t seed
) {
    TSPProblem sub_problem;
    sub_problem.set_from_matrix(sub_tsp.sub_weights);
    int M = std::min(config.M_neighbors, sub_tsp.N_sub - 1);
    sub_problem.set_M_neighbors(M);

    auto [tour, energy] = quantum_annealing(
        sub_problem,
        config,
        config.QA_steps,
        config.QA_G0,
        config.QA_T,
        config.QA_P,
        config.sa_preannealing,
        seed
    );
    return tour;
}

// Step 6: tour expansion 

std::vector<int> expand_tour(
    const std::vector<int>& sub_tour,
    const SubTSP& sub_tsp,
    const ContractionResult& contraction,
    const TSPProblem& original_problem
) {
    std::vector<int> full_tour;
    full_tour.reserve(original_problem.N);
    int N_sub = sub_tour.size();
    if (N_sub == 0) return full_tour;

    int start_offset = 0;
    for (int i = 0; i < N_sub; ++i) {
        if (!sub_tsp.entity_map[sub_tour[i]].is_super_node) { start_offset = i; break; }
    }

    std::vector<int> rotated(N_sub);
    for (int i = 0; i < N_sub; ++i)
        rotated[i] = sub_tour[(i + start_offset) % N_sub];

    for (int pos = 0; pos < N_sub; ++pos) {
        const auto& entity = sub_tsp.entity_map[rotated[pos]];
        if (!entity.is_super_node) {
            full_tour.push_back(entity.original_id);
        } else {
            const SuperNode& sn = contraction.super_nodes[entity.original_id];
            if (full_tour.empty()) {
                for (int city : sn.cities) full_tour.push_back(city);
            } else {
                // enter from the endpoint closest to the last inserted city
                int prev_exit = full_tour.back();
                if (original_problem.weights[prev_exit][sn.endpoint_A]
                 <= original_problem.weights[prev_exit][sn.endpoint_B]) {
                    for (int city : sn.cities) full_tour.push_back(city);
                } else {
                    for (int i = (int)sn.cities.size() - 1; i >= 0; --i)
                        full_tour.push_back(sn.cities[i]);
                }
            }
        }
    }
    return full_tour;
}

// Step 7: pool update 

void update_pool(
    std::vector<PoolEntry>& pool,
    const std::vector<int>& new_tour,
    float new_energy,
    int N_I
) {
    for (auto& entry : pool) entry.age++;
    pool.push_back({new_tour, new_energy, 0});
    std::sort(pool.begin(), pool.end());
    if ((int)pool.size() > N_I) pool.resize(N_I); // drops the tours with the highest energy
}

// Main solver 

std::pair<std::vector<int>, float> hybrid_solve(
    const TSPProblem& problem,
    HybridConfig& config,
    bool verbose
) {
    // QA_P is used as given: it is a model parameter, so it must not depend on
    // the number of available cores (that would make results machine-dependent).
    gen.seed(static_cast<std::mt19937::result_type>(derive_seed(config.seed, 0, 0)));

    if (verbose) {
        std::cout << "\n=== Hybrid Classical + PIMC Solver (Parallel) ===" << std::endl;
        std::cout << "Problem: " << problem.name << " (N=" << problem.N << ")" << std::endl;
        print_config(config);
    }

    auto start_time = std::chrono::high_resolution_clock::now();
    long long pimc_time_ms = 0, local_search_time_ms = 0;

    if (verbose) std::cout << "\n[Step 1] Generating initial pool..." << std::endl;
    auto ls_start = std::chrono::high_resolution_clock::now();
    std::vector<PoolEntry> pool = generate_classical_pool(problem, config);
    local_search_time_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - ls_start).count();

    if (verbose) print_pool_stats(pool);

    float best_energy = pool[0].energy;
    std::vector<int> best_tour = pool[0].tour;
    int stagnation_counter = 0, iteration = 0;

    while (stagnation_counter < config.K) {
        iteration++;
        if (verbose)
            std::cout << "\n--- Iteration " << iteration
                      << " (stagnation: " << stagnation_counter << "/" << config.K << ") ---" << std::endl;

        // Pool refinement with local search (POSSIBLE PARALLELIZATION)
        if (verbose) std::cout << "[Step 1.5] Refining pool..." << std::endl;
        auto ls_ref_start = std::chrono::high_resolution_clock::now();
        bool pool_improved = false;
        int refinement_steps = std::max(1, config.sa_local_search_steps / 2);
        
  
        // Parallelized pool refinement loop.
        // Using reduction(|:pool_improved) to safely track if any thread found a better tour.
        // Local RNGs are used to allow concurrent execution of local_search_2opt.
        #pragma omp parallel reduction(|:pool_improved)
        {
            #pragma omp for schedule(dynamic)
            for (int i = 0; i < (int)pool.size(); ++i) {
                std::mt19937 local_gen(derive_seed(config.seed, STREAM_REFINE, iteration, i));
                auto& entry = pool[i];
                float old_energy = entry.energy;
                TourMatrix tour_matrix = list_to_tour_matrix(entry.tour, problem.N);
                std::vector<int> pos_in_tour(problem.N);
                for (int j = 0; j < (int)entry.tour.size(); ++j)
                    pos_in_tour[entry.tour[j]] = j;
                
                local_search_2opt(problem, config, entry.tour, pos_in_tour, tour_matrix, refinement_steps, local_gen);
                entry.energy = calculate_tour_energy(entry.tour, problem.weights);
                if (entry.energy < old_energy) pool_improved = true;
            }
        }
        local_search_time_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now() - ls_ref_start).count();

        if (pool_improved) {
            std::sort(pool.begin(), pool.end());
            if (pool[0].energy < best_energy) {
                best_energy = pool[0].energy;
                best_tour   = pool[0].tour;
                stagnation_counter = 0;
                if (verbose) std::cout << "*** LS new best: " << best_energy << " (+0.00%) ***" << std::endl;
            } else stagnation_counter++;
        } else stagnation_counter++;

        // Step 2
        EdgeAnalysis edge_analysis = analyze_edge_frequencies(
            pool, config.N_S, config.threshold, problem.N);
        if (verbose)
            std::cout << "[Step 2] Fixed edges: " << edge_analysis.num_fixed
                      << " (threshold=" << config.threshold << ")" << std::endl;

        // Step 3
        ContractionResult contraction = contract_graph(edge_analysis.fixed_edges, problem.N);
        if (verbose) print_contraction_stats(contraction, problem.N);

        if (contraction.N_sub < 3) {
            if (verbose) std::cout << "Problem fully contracted. Done." << std::endl;
            break;
        }

        // Step 4
        SubTSP sub_tsp = build_sub_tsp(problem, contraction);
        if (verbose) std::cout << "[Step 4] Sub-TSP N_sub=" << sub_tsp.N_sub << std::endl;

        // Step 5 (parallel PIMC)
        if (verbose) std::cout << "[Step 5] PIMC (parallel)..." << std::endl;
        auto pimc_start = std::chrono::high_resolution_clock::now();
        std::vector<int> sub_tour = solve_sub_tsp_pimc(
            sub_tsp, config, derive_seed(config.seed, STREAM_PIMC, iteration));
        pimc_time_ms += std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::high_resolution_clock::now() - pimc_start).count();

        // Step 6
        std::vector<int> full_tour = expand_tour(sub_tour, sub_tsp, contraction, problem);
        if (!tour_valid(full_tour, problem.N)) {
            if (verbose) std::cout << "Warning: invalid expanded tour. Skipping." << std::endl;
            stagnation_counter++;
            continue;
        }

        double new_energy = calculate_tour_energy(full_tour, problem.weights);
        if (verbose) std::cout << "[Step 6] Expanded tour energy: " << new_energy << std::endl;

        // Step 7
        update_pool(pool, full_tour, new_energy, config.N_I);
        if (verbose) print_pool_stats(pool);

        if (pool[0].energy < best_energy) {
            best_energy = pool[0].energy;
            best_tour   = pool[0].tour;
            stagnation_counter = 0;
            if (verbose) std::cout << "*** PIMC new best! ***" << std::endl;
        } else {
            stagnation_counter++;
        }
    }

    auto end_time     = std::chrono::high_resolution_clock::now();
    auto total_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        end_time - start_time).count();
    long long classical_time_ms = total_time_ms - pimc_time_ms;
    double pimc_pct = total_time_ms > 0 ? 100.0 * pimc_time_ms / total_time_ms : 0.0;
    double ls_pct   = total_time_ms > 0 ? 100.0 * local_search_time_ms / total_time_ms : 0.0;

    if (verbose) {
        std::cout << "\n=== Hybrid Solver Complete ===" << std::endl;
        std::cout << "Best energy:      " << best_energy << std::endl;
        std::cout << "Total iterations: " << iteration << std::endl;
        std::cout << "Total time:       " << total_time_ms << " ms" << std::endl;
        std::cout << "  PIMC time:      " << pimc_time_ms << " ms ("
                  << std::fixed << std::setprecision(1) << pimc_pct << "%)" << std::endl;
        std::cout << "  Classical time: " << classical_time_ms << " ms ("
                  << std::fixed << std::setprecision(1)
                  << (100.0 * classical_time_ms / total_time_ms) << "%)" << std::endl;
        std::cout << "  - Local search: " << local_search_time_ms << " ms ("
                  << std::fixed << std::setprecision(1) << ls_pct << "%)" << std::endl;
        std::cout << "==============================" << std::endl;
    } else {
        std::cout << "TIMING: " << total_time_ms << "ms PIMC:"
                  << std::fixed << std::setprecision(1) << pimc_pct
                  << "% LS:" << ls_pct << "%" << std::endl;
    }

    // Machine-readable timing for the Python harness, always emitted regardless
    // of verbosity. total = full hybrid_solve wall time; pimc = time spent inside
    // the PIMC quantum-annealing step (the part a real QPU would replace). The
    // classical share is total - pimc.
    std::cout << "SOLVE_TIME_MS: " << total_time_ms
              << " PIMC_TIME_MS: " << pimc_time_ms << std::endl;

    return {best_tour, best_energy};
}
