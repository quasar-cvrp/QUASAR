#pragma once
#include <vector>
#include <cstdint>
#include <cstddef>

template <typename T>
class Matrix {
public:
    Matrix() : rows_(0), cols_(0) {}
    Matrix(int rows, int cols, T initial_value = T())
        : rows_(rows), cols_(cols), data_(rows * cols, initial_value) {}

    void assign(int rows, int cols, T value) {
        rows_ = rows;
        cols_ = cols;
        data_.assign(rows * cols, value);
    }

    // Direct inline access: faster than the double [][] dereference
    T& operator()(int r, int c) {
        return data_[r * cols_ + c];
    }

    const T& operator()(int r, int c) const {
        return data_[r * cols_ + c];
    }

    T* operator[](int r) {
        return &data_[r * cols_];
    }

    const T* operator[](int r) const {
        return &data_[r * cols_];
    }

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    size_t size() const { return data_.size(); }
    std::vector<T>& data() { return data_; }
    const std::vector<T>& data() const { return data_; }

private:
    int rows_;
    int cols_;
    std::vector<T> data_;
};

using TourMatrix = Matrix<uint8_t>;
using DistMatrix = Matrix<int32_t>;
