#include "TSPProblem.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <cmath>
#include <algorithm>

static const float PI  = 3.14159265358979323846f;
static const float RRR = 6378.388f;

static float convert_to_radians(float x) {
    int deg = (int)x;
    float min = x - deg;
    return PI * (deg + 5.0f * min / 3.0f) / 180.0f;
}

static int nint(float x) {
    return (int)(x + 0.5f);
}

std::string TSPProblem::parse_header_value(const std::string& line) {
    size_t colon_pos = line.find(':');
    return (colon_pos != std::string::npos) ? line.substr(colon_pos + 1) : "";
}

void TSPProblem::compute_nearest_neighbors() {
   
   // assign instead of resize to allocate contiguous memory
    nearest_neighbors.assign(N, M_neighbors, -1);

   
    // Parallelized nearest neighbors computation.
    // Each city's neighbor list is independent, making it a perfect candidate 
    // for parallelization. This significantly speeds up problem initialization.
    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < N; ++i) {
        std::vector<std::pair<float, int>> distances;
        distances.reserve(N - 1);
        for (int j = 0; j < N; ++j)
      
      // changed to matrix for better memory management
            if (i != j) distances.push_back({(float)weights[i][j], j});
        
        std::sort(distances.begin(), distances.end());
        
        for (int k = 0; k < M_neighbors && k < (int)distances.size(); ++k)
            nearest_neighbors[i][k] = distances[k].second;
    }
}

// Changed in order to use SoA instead of AoS 
void TSPProblem::compute_weights() {
    weights.assign(N, N, 0);

    // Parallelized and vectorized weight matrix computation.
    // Using collapse(2) to flatten the nested loops and simd to hint the compiler 
    // to use vector instructions (AVX/SSE) for the EUC_2D distance calculation.
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        #pragma omp simd
        for (int j = i + 1; j < N; ++j) {
            int32_t dist = 0;
            if (edge_weight_type == "EUC_2D") {
                float xd = x_coords[i] - x_coords[j];
                float yd = y_coords[i] - y_coords[j];
                //DIFF
                // Added +0.5 to round to the nearest integer.
                // rewrote to enhance vectorization.
                dist = (int32_t)(std::sqrt(xd * xd + yd * yd) + 0.5f);
            } else if (edge_weight_type == "GEO") {
                float lat1 = convert_to_radians(x_coords[i]);
                float lon1 = convert_to_radians(y_coords[i]);
                float lat2 = convert_to_radians(x_coords[j]);
                float lon2 = convert_to_radians(y_coords[j]);
                float q1 = std::cos(lon1 - lon2);
                float q2 = std::cos(lat1 - lat2);
                float q3 = std::cos(lat1 + lat2);
                dist = static_cast<int32_t>(RRR * std::acos(0.5f * ((1.0f + q1) * q2 - (1.0f - q1) * q3)) + 1.0f);
            } else {
                float xd = x_coords[i] - x_coords[j];
                float yd = y_coords[i] - y_coords[j];
                dist = static_cast<int32_t>(std::round(std::sqrt(xd * xd + yd * yd)));
            }
            weights[i][j] = weights[j][i] = dist;
        }
    }
}

bool TSPProblem::load_from_file(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        return false;
    }

    std::string line;
    bool coord_section = false;
    while (std::getline(file, line)) {
        if (line.find("EOF") != std::string::npos) break;
        if (!coord_section) {
            if      (line.find("NAME") != std::string::npos) name = parse_header_value(line);
            else if (line.find("DIMENSION") != std::string::npos) {
                N = std::stoi(parse_header_value(line));
                x_coords.reserve(N);
                y_coords.reserve(N);
            } else if (line.find("EDGE_WEIGHT_TYPE") != std::string::npos) {
                edge_weight_type = parse_header_value(line);
                edge_weight_type.erase(
                    std::remove_if(edge_weight_type.begin(), edge_weight_type.end(), ::isspace),
                    edge_weight_type.end());
            } else if (line.find("NODE_COORD_SECTION") != std::string::npos) {
                coord_section = true;
            }
        } else {
            std::stringstream ss(line);
            int id; float x, y;
            if (ss >> id >> x >> y) {
                x_coords.push_back(x);
                y_coords.push_back(y);
            }
        }
    }
    file.close();

    if (x_coords.size() != (size_t)N && !x_coords.empty()) N = x_coords.size();
    compute_weights();
    return true;
}

void TSPProblem::set_M_neighbors(int M) {
    M_neighbors = std::min(M, N - 1);
    compute_nearest_neighbors();
}

void TSPProblem::set_from_matrix(const DistMatrix& weight_matrix) {
    N = weight_matrix.rows();
    weights = weight_matrix;
    edge_weight_type = "EXPLICIT";
    name = "sub_tsp";
    x_coords.clear();
    y_coords.clear();
}
