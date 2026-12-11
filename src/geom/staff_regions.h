// 對應 homr/staff_regions.py（1.0.0：參數改成 Staff，只考慮水平重疊的 staff）
#pragma once

#include <vector>

#include "geom/model.h"

namespace homr {

inline bool _overlaps_horizontally(const Staff& staff, const Staff& other) {
  return !(other.min_x > staff.max_x || staff.min_x > other.max_x);
}

class StaffRegions {
 public:
  explicit StaffRegions(const std::vector<MultiStaff>& staffs) {
    for (const auto& ms : staffs)
      for (const auto& s : ms.staffs) this->staffs.push_back(s);
  }

  double get_start_of_closest_staff_above(const Staff& staff) const {
    bool any = false;
    double best = 0;
    for (const auto& other : staffs) {
      if (other->min_y < staff.min_y && _overlaps_horizontally(staff, *other)) {
        if (!any || other->max_y > best) best = other->max_y;
        any = true;
      }
    }
    return any ? best : 0;
  }

  double get_start_of_closest_staff_below(const Staff& staff) const {
    bool any = false;
    double best = 0;
    for (const auto& other : staffs) {
      if (other->max_y > staff.max_y && _overlaps_horizontally(staff, *other)) {
        if (!any || other->min_y < best) best = other->min_y;
        any = true;
      }
    }
    return any ? best : 1e12;
  }

  std::vector<StaffPtr> staffs;
};

}  // namespace homr
