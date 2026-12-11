// 對應 homr/bounding_boxes.py
//
// Python 的類別階層 AnyPolygon → BoundingBox / AngledBoundingBox → RotatedBoundingBox /
// BoundingEllipse 在這裡簡化為：
//   - BoundingBox：軸對齊框 (x1, y1, x2, y2)
//   - AngledBoundingBox：旋轉框，kind 區分 RotatedBoundingBox 與 BoundingEllipse
//     （兩者只在 polygon 計算與 make_box_thicker 的行為不同）
// 相等比較：Python AngledBoundingBox.__eq__ 比較 box tuple → operator== 比較 box。
#pragma once

#include <array>
#include <memory>
#include <opencv2/core.hpp>
#include <vector>

namespace homr {

using Contour = std::vector<cv::Point>;
using ContourPtr = std::shared_ptr<const Contour>;

ContourPtr make_contour(Contour c);
ContourPtr empty_contour();

// Python 的 RotatedRect tuple ((cx, cy), (w, h), angle)，以 double 保存
struct RotRect {
  double cx = 0, cy = 0, w = 0, h = 0, angle = 0;
  bool operator==(const RotRect& o) const {
    return cx == o.cx && cy == o.cy && w == o.w && h == o.h && angle == o.angle;
  }
  bool operator!=(const RotRect& o) const { return !(*this == o); }
  cv::RotatedRect to_cv() const;
  static RotRect from_cv(const cv::RotatedRect& r);
};

class BoundingBox {
 public:
  BoundingBox(std::array<double, 4> box, ContourPtr contours, int debug_id = 0);

  std::array<double, 4> box;
  ContourPtr contours;
  int debug_id;
  cv::Point2d center;
  cv::Point2d size;  // (w, h)
  RotRect rotated_box;
  std::vector<cv::Point> polygon;

  cv::Mat extract(const cv::Mat& img) const;
  BoundingBox increase_size_in_each_dimension(int increase, cv::Size image_size) const;
};

enum class BoxKind { Rotated, Ellipse };

class AngledBoundingBox {
 public:
  // 對應 AngledBoundingBox.__init__（含角度正規化）
  AngledBoundingBox(BoxKind kind, const RotRect& box, ContourPtr contours,
                    std::vector<cv::Point> polygon, int debug_id);

  BoxKind kind;
  RotRect box;  // 正規化後
  ContourPtr contours;
  std::vector<cv::Point> polygon;
  int debug_id;
  cv::Point2d center;
  cv::Point2d size;
  double angle;
  cv::Point2d top_left, bottom_left, top_right, bottom_right;

  bool is_ellipse() const { return kind == BoxKind::Ellipse; }

  bool is_overlapping(const AngledBoundingBox& other) const;
  bool is_overlapping(const BoundingBox& other) const;
  bool is_overlapping_with_any(const std::vector<AngledBoundingBox>& others) const;

  bool operator==(const AngledBoundingBox& o) const { return box == o.box; }
  bool operator!=(const AngledBoundingBox& o) const { return !(box == o.box); }

  // ---- RotatedBoundingBox 方法 ----
  bool is_intersecting(const AngledBoundingBox& other) const;
  AngledBoundingBox ensure_min_dimension(int min_width, int min_height) const;
  // RotatedBoundingBox.make_box_thicker（thickness<=0 回傳自己）或
  // BoundingEllipse.make_box_thicker（依 kind）
  AngledBoundingBox make_box_thicker(int thickness) const;
  AngledBoundingBox move_to_x_horizontal_by(double x_delta) const;
  // 兩種 kind 都回傳 RotatedBoundingBox
  AngledBoundingBox make_box_taller(double thickness) const;
  AngledBoundingBox make_box_taller_keep_center(int thickness) const;
  double get_center_extrapolated(double x) const;
  bool is_overlapping_extrapolated(const AngledBoundingBox& other, double unit_size) const;

 private:
  bool can_shapes_possibly_touch(double cx2, double cy2, double w2, double h2) const;
};

using RotatedBoundingBox = AngledBoundingBox;
using BoundingEllipse = AngledBoundingBox;

// RotatedBoundingBox(box, contours, debug_id)
RotatedBoundingBox make_rotated_bounding_box(const RotRect& box, ContourPtr contours,
                                             int debug_id = 0);
// BoundingEllipse(box, contours, debug_id)
BoundingEllipse make_bounding_ellipse(const RotRect& box, ContourPtr contours, int debug_id = 0);

bool do_polygons_overlap(const std::vector<cv::Point>& poly1, const std::vector<cv::Point>& poly2);

struct SizeLimit {
  double w, h;
};

std::vector<RotatedBoundingBox> create_rotated_bounding_boxes(
    const cv::Mat& img, bool skip_merging = false, const SizeLimit* min_size = nullptr,
    const SizeLimit* max_size = nullptr, const int* thicken_boxes = nullptr);

RotatedBoundingBox create_rotated_bounding_box(const Contour& contour, int debug_id);

std::vector<BoundingEllipse> create_bounding_ellipses(const cv::Mat& img,
                                                      bool skip_merging = false,
                                                      const SizeLimit* min_size = nullptr,
                                                      const SizeLimit* max_size = nullptr);

// merge_overlaying_bounding_boxes（_merge_groups_optimized）
std::vector<std::vector<AngledBoundingBox>> merge_overlaying_bounding_boxes(
    const std::vector<AngledBoundingBox>& boxes);

}  // namespace homr
