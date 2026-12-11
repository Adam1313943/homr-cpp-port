// 對應 homr/system_repair.py
#pragma once

#include <vector>

#include "geom/model.h"

namespace homr {

using Layout = std::vector<bool>;

// system_repair._layout：每個 staff 的 is_grandstaff
Layout _layout(const MultiStaff& row);

std::vector<MultiStaff> repair_systems(std::vector<MultiStaff> staffs);

}  // namespace homr
