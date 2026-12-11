// 對應 homr/staff_detection.py
#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "geom/bounding_boxes.h"
#include "geom/model.h"

namespace homr {

cv::Mat prepare_staff_image_for_detection(const cv::Mat& img);  // staff_detection.prepare_staff_image
cv::Mat make_lines_stronger(const cv::Mat& img, cv::Size kernel_size);

class StaffLineSegment {
 public:
  StaffLineSegment(int debug_id, std::vector<RotatedBoundingBox> staff_fragments);
  int debug_id;
  std::vector<RotatedBoundingBox> staff_fragments;  // 依 box.cx 穩定排序
  double min_x, max_x, min_y, max_y;

  StaffLineSegment merge(const StaffLineSegment& other) const;
  const RotatedBoundingBox* get_at(double x) const;
  bool is_overlapping(const StaffLineSegment& other) const;
};

class StaffAnchor {
 public:
  StaffAnchor(std::vector<StaffLineSegment> staff_lines, RotatedBoundingBox symbol);
  std::vector<StaffLineSegment> staff_lines;
  std::vector<double> unit_sizes;
  double average_unit_size;
  RotatedBoundingBox symbol;
  double max_y, min_y;
  long zone_start, zone_stop;
};
using StaffAnchorPtr = std::shared_ptr<const StaffAnchor>;

class RawStaff {
 public:
  RawStaff(int staff_id, std::vector<StaffLineSegment> lines, std::vector<StaffAnchorPtr> anchors);
  RotatedBoundingBox rb;
  int staff_id;
  std::vector<StaffLineSegment> lines;
  std::vector<StaffAnchorPtr> anchors;
  double min_x, max_x, min_y, max_y;

  RawStaff merge(const RawStaff& other) const;
  bool is_overlapping(const RawStaff& other) const { return rb.is_overlapping(other.rb); }
  // Python RawStaff 繼承 AngledBoundingBox.__eq__：比較 box
  bool operator==(const RawStaff& o) const { return rb == o.rb; }
};

std::vector<StaffLineSegment> connect_staff_lines(const std::vector<RotatedBoundingBox>& staff_lines,
                                                  double unit_size);

std::vector<StaffAnchor> find_staff_anchors(const std::vector<RotatedBoundingBox>& staff_lines,
                                            const std::vector<RotatedBoundingBox>& anchor_symbols,
                                            bool are_clefs = false);

std::vector<RawStaff> find_raw_staffs_by_connecting_line_fragments(
    const std::vector<StaffAnchorPtr>& anchors, const std::vector<RotatedBoundingBox>& staff_fragments);

std::vector<RawStaff> remove_duplicate_staffs(const std::vector<RawStaff>& staffs);
std::vector<RawStaff> merge_staffs_in_same_row(std::vector<RawStaff> staffs, const cv::Mat* ink);

std::vector<StaffPtr> resample_staffs(const std::vector<RawStaff>& staffs);

std::vector<RotatedBoundingBox> break_wide_fragments(const std::vector<RotatedBoundingBox>& fragments,
                                                     int limit = 100);

std::optional<double> estimate_unit_size_from_clefs(
    const std::vector<RotatedBoundingBox>& staff_fragments,
    const std::vector<RotatedBoundingBox>& clefs_keys);

// image：staff mask（0/1），symbols：symbols mask（可為空 Mat，代表 None）
std::vector<StaffPtr> detect_staff(const cv::Mat& image,
                                   const std::vector<RotatedBoundingBox>& staff_fragments,
                                   const std::vector<RotatedBoundingBox>& clefs_keys,
                                   const std::vector<RotatedBoundingBox>& likely_bar_or_rests_lines,
                                   const cv::Mat& symbols = cv::Mat());

}  // namespace homr
