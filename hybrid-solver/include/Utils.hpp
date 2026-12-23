#pragma once
#include "Types.hpp"
#include "TSPProblem.hpp"
#include <random>
#include <cstdint>
#include <numeric>

// Fast exponential approximation (Schraudolph method).
// Approximates exp(x) by manipulating IEEE 754 float bits.
// Much faster than std::exp but with slight precision loss.
inline float fast_exp(float x) {
    union { float f; int32_t i; } u;
    // Constant for single precision: 2^23 / ln(2) = 12102203, 127 * 2^23 = 1065353216
    u.i = (int32_t)(x * 12102203.0f + 1065353216.0f);
    return u.f;
}

// ── Xoroshiro128++ (Even Faster RNG) ───────────────────────────────────────
// Smaller state (128-bit) and fewer operations than xoshiro256++.
// Optimized for 64-bit systems and parallel Monte Carlo.
class Xoroshiro128PlusPlus {
public:
    using result_type = uint64_t;
    static constexpr uint64_t min() { return 0; }
    static constexpr uint64_t max() { return UINT64_MAX; }

    Xoroshiro128PlusPlus() : Xoroshiro128PlusPlus(std::random_device{}()) {}
    Xoroshiro128PlusPlus(uint64_t seed) { seed_rng(seed); }

    void seed_rng(uint64_t seed) {
        // SplitMix64 to initialize 128-bit state
        for (int i = 0; i < 2; ++i) {
            seed += 0x9e3779b97f4a7c15;
            uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
            z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
            s[i] = z ^ (z >> 31);
        }
    }

    uint64_t operator()() {
        const uint64_t s0 = s[0];
        uint64_t s1 = s[1];
        const uint64_t result = rotl(s0 + s1, 17) + s0;

        s1 ^= s0;
        s[0] = rotl(s0, 49) ^ s1 ^ (s1 << 21); // a, b
        s[1] = rotl(s1, 28); // c

        return result;
    }

private:
    uint64_t s[2];
    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }
};

// Global generator (used by the classical SA and local search)
extern std::mt19937 gen;

// ── Reproducible seeding ────────────────────────────────────────────────────
// Independent random streams, one per (purpose, index), derived from the base
// seed with SplitMix64. Seeding per work item (pool entry, Trotter slice)
// rather than per thread makes the result independent of OpenMP scheduling.
enum SeedStream : uint64_t {
    STREAM_POOL   = 1,
    STREAM_REFINE = 2,
    STREAM_PIMC   = 3,
};

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) * 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

inline uint64_t derive_seed(uint64_t base, uint64_t stream, uint64_t a, uint64_t b = 0) {
    return splitmix64(splitmix64(splitmix64(splitmix64(base) ^ stream) ^ a) ^ b);
}

// ── Tour conversions ────────────────────────────────────────────────────────
std::vector<int> tour_matrix_to_list(const TourMatrix& matrix);
TourMatrix       list_to_tour_matrix(const std::vector<int>& tour_list, int N);
// DIFF: Added rng for thread-safe parallel execution
TourMatrix       generate_random_tour(int N, std::mt19937& rng);

// ── 2-opt moves ─────────────────────────────────────────────────────────────
void apply_move_inplace(TourMatrix& matrix, int i, int j, int k, int l);
void apply_move_list(std::vector<int>& tour, int idx_start, int idx_end);

// ── Energy computation ──────────────────────────────────────────────────────
float calculate_tour_energy(const std::vector<int>& tour, const DistMatrix& weights);
float calculate_tour_energy_matrix(const TourMatrix& tour, const DistMatrix& weights);
float calculate_total_energy(const DistMatrix& weights, const TrotterSlices& tours, float J_perp);

// ── Validation and printing ─────────────────────────────────────────────────
bool tour_valid(const std::vector<int>& tour, int N);
void print_config(const HybridConfig& config);
void print_pool_stats(const std::vector<PoolEntry>& pool);
void print_contraction_stats(const ContractionResult& contraction, int original_N);
