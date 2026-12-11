#include "geom/bar_line_detection.h"

#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace homr {

void add_bar_lines_to_staffs(const std::vector<StaffPtr>& staffs,
                             const std::vector<RotatedBoundingBox>& bar_lines) {
  for (const auto& bar_line : bar_lines) {
    // corners = cv2.boxPoints(bar_line.box)：float32
    cv::Mat corners;
    cv::boxPoints(bar_line.box.to_cv(), corners);
    // float(corners[:, 0].mean())：numpy 對 float32 依序累加、再以 float32 除以 4
    float sum = 0.0f;
    float top_f = corners.at<float>(0, 1), bottom_f = corners.at<float>(0, 1);
    for (int i = 0; i < 4; i++) {
      sum = sum + corners.at<float>(i, 0);
      top_f = std::min(top_f, corners.at<float>(i, 1));
      bottom_f = std::max(bottom_f, corners.at<float>(i, 1));
    }
    const double x = static_cast<double>(sum / 4.0f);
    const double top = top_f, bottom = bottom_f;
    for (const auto& staff : staffs) {
      const StaffPoint* point = staff->get_at(x);
      if (point == nullptr) continue;
      const double unit = (point->y.back() - point->y.front()) / static_cast<double>(point->y.size() - 1);
      if (top <= point->y.front() + 0.5 * unit && bottom >= point->y.back() - 0.5 * unit) {
        const double middle = (point->y.front() + point->y.back()) / 2;
        staff->add_symbol(std::make_shared<BarLine>(bar_line, cv::Point2d(x, middle)));
      }
    }
  }
}

}  // namespace homr
