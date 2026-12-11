// 對應 homr/point_mapping.py（seg、geom 共用；原本兩份分別定義、型別衝突，統一於此）
#pragma once

#include <functional>
#include <vector>

#include <opencv2/core.hpp>

namespace homr {

using PointMapping = std::function<cv::Point2d(cv::Point2d)>;

inline PointMapping identity_mapping() {
  return [](cv::Point2d p) { return p; };
}

// 裁切左上角 (x, y) 的反向映射
inline PointMapping undo_crop(double x, double y) {
  return [x, y](cv::Point2d p) { return cv::Point2d(p.x + x, p.y + y); };
}

// undo_resize(shape_before, shape_after)：shape 為 numpy 形狀 (rows, cols)
inline PointMapping undo_resize(double rows_before, double cols_before, double rows_after,
                                double cols_after) {
  double scale_x = cols_after / cols_before;
  double scale_y = rows_after / rows_before;
  return [scale_x, scale_y](cv::Point2d p) { return cv::Point2d(p.x / scale_x, p.y / scale_y); };
}

// 依序套用（最後一個轉換的反向放最前面）
inline PointMapping chain(std::vector<PointMapping> mappings) {
  return [mappings](cv::Point2d p) {
    for (const auto& m : mappings) p = m(p);
    return p;
  };
}

}  // namespace homr
