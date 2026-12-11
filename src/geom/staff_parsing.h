// 對應 homr/staff_parsing.py 中「送進 transformer 前的影像準備」與版面相關部分。
// parse_staff_image / parse_staffs / _measure_rests_like / _clean_up_voice 不在此模組。
#pragma once

#include <array>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "geom/model.h"
#include "geom/point_mapping.h"
#include "geom/staff_dewarping.h"
#include "geom/staff_regions.h"
#include "geom/system_repair.h"

namespace homr {

constexpr int tr_omr_max_height = 256;  // default_config.max_height
constexpr int tr_omr_max_width = 1280;  // default_config.max_width

// 回傳 (width, height)，對應 Python 回傳的 np.array([w, h])
cv::Size get_tr_omr_canvas_size(int height, int width, int margin_top = 0, int margin_bottom = 0);
int _canvas_y_offset(int resized_height, int margin_top = 0, int margin_bottom = 0);
cv::Mat center_image_on_canvas(const cv::Mat& image, cv::Size canvas_size, int margin_top = 0,
                               int margin_bottom = 0);
cv::Mat add_image_into_tr_omr_canvas(const cv::Mat& image);
// 會原地修改 gray（與 Python 相同），也回傳它
cv::Mat remove_black_contours_at_edges_of_image(cv::Mat gray, double unit_size);
std::array<long, 4> _calculate_region(const Staff& staff, const StaffRegions& regions);
// dewarp 為 nullptr 代表 None；region 為左上角 (x, y)
StaffPtr _dewarp_staff(const Staff& staff, const StaffDewarping* dewarp, cv::Point2d region, double scaling);

struct PreparedStaff {
  cv::Mat image;                  // 256x1280 CV_8UC1（preprocessed 為灰階時）
  StaffPtr transformed_staff;     // 轉換到該影像座標的 staff
  PointMapping to_page;           // 影像座標 → 頁面（preprocessed）座標
};

// prepare_staff_image(debug, index, staff, staff_image, regions)
PreparedStaff prepare_staff_image(int index, const Staff& staff, const cv::Mat& preprocessed_image,
                                  const StaffRegions& regions);

// _slots_in_layout / _assign_parts（std::nullopt 代表 None）
std::optional<std::vector<int>> _slots_in_layout(const Layout& row, const Layout& layout);
std::optional<std::vector<std::vector<int>>> _assign_parts(const std::vector<MultiStaff>& staffs);

}  // namespace homr
