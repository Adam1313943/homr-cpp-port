// 對應 homr/staff_dewarping.py（不含訓練用的 warp_image_randomly*）
#pragma once

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

#include "geom/model.h"

namespace homr {

class DelaunayTriangulation {
 public:
  explicit DelaunayTriangulation(const std::vector<cv::Point2f>& points);  // n<3 丟例外
  std::vector<cv::Point2f> points;
  std::vector<std::array<int, 3>> simplices;
  int find_simplex(cv::Point2f point) const;  // -1 = 找不到
};

class PiecewiseAffineTransform {
 public:
  void estimate(const std::vector<cv::Point2f>& src, const std::vector<cv::Point2f>& dst);
  cv::Point2d transform_point(cv::Point2d point) const;
  cv::Point2d inverse_transform_point(cv::Point2d point) const;
  cv::Mat warp_image(const cv::Mat& image, int fill_color = 1, int order = 1) const;

  std::vector<cv::Point2f> src_points, dst_points;
  std::unique_ptr<DelaunayTriangulation> triangulation;
  std::vector<std::optional<cv::Mat>> affine_matrices;  // 2x3 CV_64F
};

class StaffDewarping {
 public:
  explicit StaffDewarping(std::shared_ptr<PiecewiseAffineTransform> t) : tform(std::move(t)) {}
  cv::Mat dewarp(const cv::Mat& image, int fill_color = 1, int order = 1) const;
  cv::Point2d dewarp_point(cv::Point2d p) const;
  cv::Point2d undewarp_point(cv::Point2d p) const;
  std::shared_ptr<PiecewiseAffineTransform> tform;
};

using PointLines = std::vector<std::vector<cv::Point>>;

void calculate_span_and_optimal_points(const Staff& staff, const cv::Mat& image, PointLines& span_points,
                                       PointLines& optimal_points);
StaffDewarping calculate_dewarp_transformation(const cv::Mat& image, PointLines source, PointLines destination);
StaffDewarping dewarp_staff_image(const cv::Mat& image, const Staff& staff, int index);

}  // namespace homr
