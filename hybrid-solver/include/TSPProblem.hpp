#pragma once
#include "Types.hpp"
#include <string>
#include <vector>

class TSPProblem {
public:
    int N;
    std::string name;
    std::string edge_weight_type;
    DistMatrix weights;
    std::vector<float> x_coords;
    std::vector<float> y_coords;
    Matrix<int> nearest_neighbors;
    int M_neighbors;

    TSPProblem() : N(0), M_neighbors(20) {}

    bool load_from_file(const std::string& filename);
    void set_M_neighbors(int M);
    void set_from_matrix(const DistMatrix& weight_matrix);

private:
    std::string parse_header_value(const std::string& line);
    void compute_nearest_neighbors();
    void compute_weights();
};
