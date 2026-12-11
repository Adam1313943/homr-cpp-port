// homr C++ 移植：對應 homr/transformer/utils.py（softmax，沿最後一維）。
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace homr {

// z 視為 [rows, cols] 的連續陣列，對每一列做 softmax（Python softmax(z, dim=-1)）。
inline std::vector<double> softmax(const std::vector<double>& z, size_t cols) {
  std::vector<double> out(z.size());
  for (size_t r = 0; r + cols <= z.size(); r += cols) {
    double m = *std::max_element(z.begin() + r, z.begin() + r + cols);
    double sum = 0;
    for (size_t c = 0; c < cols; ++c) sum += (out[r + c] = std::exp(z[r + c] - m));
    for (size_t c = 0; c < cols; ++c) out[r + c] /= sum;
  }
  return out;
}

}  // namespace homr
