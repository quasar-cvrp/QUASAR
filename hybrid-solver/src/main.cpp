#include "TSPProblem.hpp"
#include "Solvers.hpp"
#include "Utils.hpp"
#include <iostream>
#include <iomanip>
#include <string>

static void print_usage(const char* prog_name) {
    std::cout << "Usage: " << prog_name << " <tsp_file> [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --pool-size N       Pool size (default: 50)\n";
    std::cout << "  --sample-size N     Sample size for frequency analysis (default: 30)\n";
    std::cout << "  --threshold T       Edge fixing threshold (default: 0.95)\n";
    std::cout << "  --patience K        Convergence patience (default: 10)\n";
    std::cout << "  --local-steps N     Local search steps (default: 100)\n";
    std::cout << "  --stagnation-pct P  Min improvement % to reset stagnation (default: 0)\n";
    std::cout << "  --qa-g0 G           Initial gamma (default: 300)\n";
    std::cout << "  --qa-t T            Temperature (default: 3.33)\n";
    std::cout << "  --qa-p P            Trotter slices (default: 30)\n";
    std::cout << "  --qa-steps S        QA MC steps (default: 1000)\n";
    std::cout << "  --m-neighbors M     Neighborhood pruning (default: 20)\n";
    std::cout << "  --sa-preannealing S SA pre-annealing steps (default: 100)\n";
    std::cout << "  --fast-exp          Use fast exponential approximation (Schraudolph)\n";
    std::cout << "  --fast-rng          Use Xoshiro256++ instead of Mersenne Twister\n";
    std::cout << "  --seed S            Base random seed (default: 0); same seed -> same tour\n";
    std::cout << "  --quiet             Suppress verbose output\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string filename = argv[1];
    HybridConfig config;
    bool verbose = true;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if      (arg == "--pool-size"       && i + 1 < argc) config.N_I                  = std::stoi(argv[++i]);
        else if (arg == "--sample-size"     && i + 1 < argc) config.N_S                  = std::stoi(argv[++i]);
        else if (arg == "--threshold"       && i + 1 < argc) config.threshold             = std::stod(argv[++i]);
        else if (arg == "--patience"        && i + 1 < argc) config.K                    = std::stoi(argv[++i]);
        else if (arg == "--local-steps"     && i + 1 < argc) config.sa_local_search_steps = std::stoi(argv[++i]);
        else if (arg == "--stagnation-pct"  && i + 1 < argc) config.stagnation_threshold  = std::stod(argv[++i]) / 100.0;
        else if (arg == "--qa-g0"           && i + 1 < argc) config.QA_G0                = std::stod(argv[++i]);
        else if (arg == "--qa-t"            && i + 1 < argc) config.QA_T                 = std::stod(argv[++i]);
        else if (arg == "--qa-p"            && i + 1 < argc) config.QA_P                 = std::stoi(argv[++i]);
        else if (arg == "--qa-steps"        && i + 1 < argc) config.QA_steps             = std::stoi(argv[++i]);
        else if (arg == "--m-neighbors"     && i + 1 < argc) config.M_neighbors          = std::stoi(argv[++i]);
        else if (arg == "--sa-preannealing" && i + 1 < argc) config.sa_preannealing      = std::stoi(argv[++i]);
        else if (arg == "--fast-exp")                          config.use_fast_exp          = true;
        else if (arg == "--fast-rng")                          config.use_fast_rng          = true;
        else if (arg == "--seed"            && i + 1 < argc) config.seed                 = std::stoull(argv[++i]);
        else if (arg == "--quiet")                            verbose                      = false;
        else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
    }

    TSPProblem problem;
    if (!problem.load_from_file(filename)) {
        std::cerr << "Failed to load TSP problem from " << filename << "\n";
        return 1;
    }
    problem.set_M_neighbors(config.M_neighbors);

    auto result     = hybrid_solve(problem, config, verbose);
    auto& best_tour = result.first;
    double best_energy = result.second;

    // Fixed notation: the default 6 significant digits would print large tour
    // lengths as e.g. 1.23457e+06.
    std::cout << "\nDISTANCE: " << std::fixed << std::setprecision(0) << best_energy << "\n";
    std::cout << "TOUR:";
    for (int city : best_tour) std::cout << " " << city;
    std::cout << "\n";
    // hybrid_solve() emits the real timing as "SOLVE_TIME_MS: <t> PIMC_TIME_MS: <p>".
    return 0;
}
