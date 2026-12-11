#include "geom/staff_parsing.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "geom/constants.h"
#include "geom/image_utils.h"
#include "geom/np_utils.h"

namespace homr {

cv::Size get_tr_omr_canvas_size(int height, int width, int margin_top, int margin_bottom) {
  int max_h = tr_omr_max_height - margin_top - margin_bottom;
  double ratio = static_cast<double>(max_h) / tr_omr_max_width;
  if (static_cast<double>(height) / width > ratio) {
    return cv::Size(static_cast<int>(static_cast<double>(width) / height * max_h), max_h);
  }
  return cv::Size(tr_omr_max_width, static_cast<int>(static_cast<double>(height) / width * tr_omr_max_width));
}

int _canvas_y_offset(int resized_height, int margin_top, int margin_bottom) {
  int max_h = tr_omr_max_height - margin_top - margin_bottom;
  return static_cast<int>(py_floordiv_int(max_h - resized_height, 2)) + margin_top;
}

cv::Mat center_image_on_canvas(const cv::Mat& image, cv::Size canvas_size, int margin_top, int margin_bottom) {
  cv::Mat resized;
  cv::resize(image, resized, canvas_size);
  bool gray = image.channels() == 1;
  cv::Mat canvas(tr_omr_max_height, tr_omr_max_width, gray ? CV_8UC1 : CV_8UC3, cv::Scalar::all(255));
  int x_offset = 0;
  int y_offset = _canvas_y_offset(resized.rows, margin_top, margin_bottom);
  // numpy 指派：目標 slice 會被裁切至畫布內；尺寸不合時 numpy 會丟錯
  cv::Rect roi(x_offset, y_offset, resized.cols, resized.rows);
  resized.copyTo(canvas(roi));
  return canvas;
}

cv::Mat add_image_into_tr_omr_canvas(const cv::Mat& image) {
  return center_image_on_canvas(image, get_tr_omr_canvas_size(image.rows, image.cols));
}

cv::Mat remove_black_contours_at_edges_of_image(cv::Mat gray, double unit_size) {
  cv::Mat thresh;
  cv::threshold(gray, thresh, 97, 255, cv::THRESH_BINARY);
  thresh = 255 - thresh;
  std::vector<std::vector<cv::Point>> contours;
  std::vector<cv::Vec4i> hierarchy;
  cv::findContours(thresh, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
  double threshold = constants::black_spot_removal_threshold(unit_size);
  for (const auto& cnt : contours) {
    cv::Rect r = cv::boundingRect(cnt);
    int x = r.x, y = r.y, w = r.width, h = r.height;
    if (w < threshold || h < threshold) continue;
    bool at_edge = x == 0 || y == 0 || x + w == gray.cols || y + h == gray.rows;
    if (!at_edge) continue;
    const double average_gray_intensity = 127;
    cv::Mat sub = thresh(r);
    double s = 0;
    for (int yy = 0; yy < sub.rows; yy++) {
      const uchar* row = sub.ptr<uchar>(yy);
      for (int xx = 0; xx < sub.cols; xx++) s += row[xx];
    }
    double mean = s / static_cast<double>(static_cast<long>(sub.rows) * sub.cols);
    if (mean < average_gray_intensity) continue;
    gray(r).setTo(cv::Scalar::all(255));
  }
  return gray;
}

std::array<long, 4> _calculate_region(const Staff& staff, const StaffRegions& regions) {
  double x_min = staff.min_x - 2 * staff.average_unit_size;
  double x_max = staff.max_x + 2 * staff.average_unit_size;
  double y_min = std::max(staff.min_y - 4 * staff.average_unit_size,
                          regions.get_start_of_closest_staff_above(staff));
  double y_max = std::min(staff.max_y + 4 * staff.average_unit_size,
                          regions.get_start_of_closest_staff_below(staff));
  return {static_cast<long>(x_min), static_cast<long>(y_min), static_cast<long>(x_max), static_cast<long>(y_max)};
}

StaffPtr _dewarp_staff(const Staff& staff, const StaffDewarping* dewarp, cv::Point2d region, double scaling) {
  auto t = [dewarp, region, scaling](cv::Point2d p) {
    double x = p.x, y = p.y;
    x -= region.x;
    y -= region.y;
    if (dewarp != nullptr) {
      cv::Point2d d = dewarp->dewarp_point(cv::Point2d(x, y));
      x = d.x;
      y = d.y;
    }
    x = x * scaling;
    y = y * scaling;
    return cv::Point2d(x, y);
  };
  return staff.transform_coordinates(t);
}

PreparedStaff prepare_staff_image(int index, const Staff& staff_in, const cv::Mat& preprocessed_image,
                                  const StaffRegions& regions) {
  std::array<long, 4> region_i = _calculate_region(staff_in, regions);
  cv::Size image_dimensions = get_tr_omr_canvas_size(static_cast<int>(region_i[3] - region_i[1]),
                                                     static_cast<int>(region_i[2] - region_i[0]));
  double scaling_factor =
      static_cast<double>(image_dimensions.height) / static_cast<double>(region_i[3] - region_i[1]);
  cv::Size page_shape = preprocessed_image.size();
  cv::Mat staff_image;
  cv::resize(preprocessed_image, staff_image,
             cv::Size(static_cast<int>(preprocessed_image.cols * scaling_factor),
                      static_cast<int>(preprocessed_image.rows * scaling_factor)));
  PointMapping undo_scaling =
      undo_resize(page_shape.height, page_shape.width, staff_image.rows, staff_image.cols);
  double region[4];
  for (int i = 0; i < 4; i++) region[i] = std::nearbyint(static_cast<double>(region_i[i]) * scaling_factor);
  double step1[4] = {region[0] - 10, region[1] - 50, region[2] + 10, region[3] + 50};
  cv::Point top_left;
  staff_image = crop_image_and_return_new_top(staff_image, step1[0], step1[1], step1[2], step1[3], top_left);
  PointMapping undo_crop1 = undo_crop(top_left.x, top_left.y);
  double step2[4] = {region[0] - top_left.x, region[1] - top_left.y, region[2] - top_left.x, region[3] - top_left.y};
  cv::Point2d top_left_scaled(static_cast<double>(top_left.x) / scaling_factor,
                              static_cast<double>(top_left.y) / scaling_factor);
  StaffPtr staff = _dewarp_staff(staff_in, nullptr, top_left_scaled, scaling_factor);
  StaffDewarping dewarp = dewarp_staff_image(staff_image, *staff, index);
  staff_image = dewarp.dewarp(staff_image);
  cv::Point top_left2;
  staff_image = crop_image_and_return_new_top(staff_image, step2[0], step2[1], step2[2], step2[3], top_left2)
                    .clone();
  PointMapping undo_crop2 = undo_crop(top_left2.x, top_left2.y);

  staff_image = remove_black_contours_at_edges_of_image(staff_image, staff->average_unit_size);
  cv::Size before_canvas_shape = staff_image.size();
  staff_image = center_image_on_canvas(staff_image, image_dimensions);
  int content_rows = image_dimensions.height, content_cols = image_dimensions.width;
  const int canvas_y_offset = _canvas_y_offset(content_rows);
  auto dewarp_ptr = std::make_shared<StaffDewarping>(dewarp);
  PointMapping undewarp = [dewarp_ptr](cv::Point2d p) { return dewarp_ptr->undewarp_point(p); };
  PointMapping to_page = chain({
      undo_crop(0, -canvas_y_offset),
      undo_resize(before_canvas_shape.height, before_canvas_shape.width, content_rows, content_cols),
      undo_crop2,
      undewarp,
      undo_crop1,
      undo_scaling,
  });
  // 1.0.0：回傳的 staff 是 staff 影像（transformer 輸入）座標
  const double scale_x = static_cast<double>(content_cols) / static_cast<double>(before_canvas_shape.width);
  const double scale_y = static_cast<double>(content_rows) / static_cast<double>(before_canvas_shape.height);
  const cv::Point2d tl2(top_left2.x, top_left2.y);
  auto to_staff_image = [dewarp_ptr, tl2, scale_x, scale_y, canvas_y_offset](cv::Point2d point) {
    const cv::Point2d d = dewarp_ptr->dewarp_point(point);
    return cv::Point2d((d.x - tl2.x) * scale_x, (d.y - tl2.y) * scale_y + canvas_y_offset);
  };
  StaffPtr transformed = staff->transform_coordinates(to_staff_image);
  return PreparedStaff{staff_image, transformed, to_page};
}

std::optional<std::vector<int>> _slots_in_layout(const Layout& row, const Layout& layout) {
  int n = static_cast<int>(layout.size());
  int k = static_cast<int>(row.size());
  std::vector<std::vector<int>> matches;
  if (k > n) return std::nullopt;
  // itertools.combinations(range(n), k)：字典序
  std::vector<int> idx(k);
  for (int i = 0; i < k; i++) idx[i] = i;
  while (true) {
    bool ok = true;
    for (int i = 0; i < k; i++)
      if (layout[idx[i]] != row[i]) ok = false;
    if (ok) matches.push_back(idx);
    int i = k - 1;
    while (i >= 0 && idx[i] == i + n - k) i--;
    if (i < 0) break;
    idx[i]++;
    for (int j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
  }
  if (matches.size() == 1) return matches[0];
  return std::nullopt;
}

std::optional<std::vector<std::vector<int>>> _assign_parts(const std::vector<MultiStaff>& staffs) {
  std::vector<Layout> layouts;
  for (const auto& row : staffs) {
    Layout l = _layout(row);
    if (std::find(layouts.begin(), layouts.end(), l) == layouts.end()) layouts.push_back(l);
  }
  if (layouts.empty()) throw std::runtime_error("max() arg is an empty sequence");
  // max(set, key=len)：若有多個同長度的不同 layout，下一步一定回傳 None，所以取哪一個不影響結果
  Layout largest = layouts[0];
  for (const auto& l : layouts)
    if (l.size() > largest.size()) largest = l;
  for (const auto& l : layouts)
    if (l.size() == largest.size() && l != largest) return std::nullopt;
  std::vector<std::vector<int>> result;
  for (const auto& row : staffs) {
    auto slots = _slots_in_layout(_layout(row), largest);
    if (!slots.has_value()) return std::nullopt;
    result.push_back(*slots);
  }
  return result;
}

}  // namespace homr
