// 對應 homr/bar_line_detection.py 中 1.0.0 新增的 add_bar_lines_to_staffs
// （prepare_bar_line_image、detect_bar_lines 仍在 geom/note_detection.{h,cpp}）
#pragma once

#include <vector>

#include "geom/bounding_boxes.h"
#include "geom/model.h"

namespace homr {

// 小節線上下涵蓋 staff 的頂線與底線（容差 0.5 unit）時，在每個符合的 staff 加入
// BarLine(box, (x, 中線 y))。原地修改 staffs 的 symbols。
void add_bar_lines_to_staffs(const std::vector<StaffPtr>& staffs,
                             const std::vector<RotatedBoundingBox>& bar_lines);

}  // namespace homr
