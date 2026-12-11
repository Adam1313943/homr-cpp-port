// 對應 homr/find_peaks.py
#pragma once

#include <optional>
#include <vector>

namespace homr {

std::vector<long> find_peaks(const std::vector<double>& x, std::optional<double> height = {},
                             std::optional<double> distance = {},
                             std::optional<double> prominence = {});

}  // namespace homr
