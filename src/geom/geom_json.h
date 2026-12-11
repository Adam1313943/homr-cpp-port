// 與 tools/golden_dump.py 相同結構的 JSON 輸出（box_json / symbol_json / staff_json / multistaff_json），
// 供比對 golden 用。
#pragma once

#include <nlohmann/json.hpp>
#include <vector>

#include "geom/model.h"

namespace homr {

nlohmann::json box_json(const AngledBoundingBox& b);
nlohmann::json box_json(const BoundingBox& b);
nlohmann::json symbol_json(const SymbolOnStaff& s);
nlohmann::json staff_json(const Staff& st);
nlohmann::json multistaff_json(const std::vector<MultiStaff>& ms);

}  // namespace homr
