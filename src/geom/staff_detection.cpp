#include "geom/staff_detection.h"

#include <algorithm>
#include <set>
#include <cmath>
#include <limits>
#include <map>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "geom/constants.h"
#include "geom/find_peaks.h"
#include "geom/np_utils.h"

namespace homr {

namespace {
inline long py_int(double v) { return static_cast<long>(v); }

// set(a).issubset(set(b))，以 box 相等判斷（RotatedBoundingBox.__hash__/__eq__）
bool is_subset(const std::vector<RotatedBoundingBox>& a, const std::vector<RotatedBoundingBox>& b) {
  for (const auto& x : a) {
    if (std::find(b.begin(), b.end(), x) == b.end()) return false;
  }
  return true;
}

// Python range(start, stop, step) 的元素
std::vector<long> py_range(long start, long stop, long step) {
  std::vector<long> r;
  if (step > 0) {
    for (long v = start; v < stop; v += step) r.push_back(v);
  } else {
    for (long v = start; v > stop; v += step) r.push_back(v);
  }
  return r;
}
}  // namespace

cv::Mat prepare_staff_image_for_detection(const cv::Mat& img) {
  cv::Mat k1 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 3));
  cv::Mat out;
  cv::erode(img, out, k1);
  cv::Mat k2 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 3));
  cv::Mat res;
  cv::dilate(out, res, k2);
  return res;
}

cv::Mat make_lines_stronger(const cv::Mat& img, cv::Size kernel_size) {
  cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, kernel_size);
  cv::Mat d;
  cv::dilate(img, d, kernel);
  cv::Mat t;
  cv::threshold(d, t, 0.1, 1, cv::THRESH_BINARY);
  return t;
}

// ---------------- StaffLineSegment ----------------

StaffLineSegment::StaffLineSegment(int id, std::vector<RotatedBoundingBox> fragments)
    : debug_id(id) {
  if (fragments.empty()) throw std::runtime_error("StaffLineSegment: empty");
  min_x = std::numeric_limits<double>::infinity();
  max_x = -std::numeric_limits<double>::infinity();
  min_y = std::numeric_limits<double>::infinity();
  max_y = -std::numeric_limits<double>::infinity();
  bool first = true;
  for (const auto& l : fragments) {
    double a = l.center.x - l.size.x / 2;
    double b = l.center.x + l.size.x / 2;
    double c = l.center.y - l.size.y / 2;
    double d = l.center.y + l.size.y / 2;
    if (first || a < min_x) min_x = a;
    if (first || b > max_x) max_x = b;
    if (first || c < min_y) min_y = c;
    if (first || d > max_y) max_y = d;
    first = false;
  }
  staff_fragments = std::move(fragments);
  std::stable_sort(staff_fragments.begin(), staff_fragments.end(),
                   [](const RotatedBoundingBox& a, const RotatedBoundingBox& b) {
                     return a.box.cx < b.box.cx;
                   });
}

StaffLineSegment StaffLineSegment::merge(const StaffLineSegment& other) const {
  std::vector<RotatedBoundingBox> lines = staff_fragments;
  for (const auto& f : other.staff_fragments) {
    if (std::find(lines.begin(), lines.end(), f) == lines.end()) lines.push_back(f);
  }
  return StaffLineSegment(debug_id, lines);
}

const RotatedBoundingBox* StaffLineSegment::get_at(double x) const {
  const double tolerance = constants::staff_line_segment_x_tolerance;
  for (const auto& f : staff_fragments) {
    if (x >= f.center.x - f.size.x / 2 - tolerance && x <= f.center.x + f.size.x / 2 + tolerance)
      return &f;
  }
  return nullptr;
}

bool StaffLineSegment::is_overlapping(const StaffLineSegment& other) const {
  for (const auto& l : staff_fragments)
    for (const auto& o : other.staff_fragments)
      if (l.is_overlapping(o)) return true;
  return false;
}

// ---------------- StaffAnchor ----------------

StaffAnchor::StaffAnchor(std::vector<StaffLineSegment> lines, RotatedBoundingBox sym)
    : staff_lines(std::move(lines)), symbol(std::move(sym)) {
  std::vector<double> y_positions;
  for (const auto& l : staff_lines)
    y_positions.push_back(l.staff_fragments[0].get_center_extrapolated(symbol.center.x));
  std::stable_sort(y_positions.begin(), y_positions.end());
  for (std::size_t i = 1; i < y_positions.size(); i++)
    unit_sizes.push_back(std::abs(y_positions[i] - y_positions[i - 1]));
  average_unit_size = unit_sizes.empty() ? 0.0 : np::mean(unit_sizes);
  max_y = staff_lines[0].max_y;
  min_y = staff_lines[0].min_y;
  for (const auto& l : staff_lines) {
    if (l.max_y > max_y) max_y = l.max_y;
    if (l.min_y < min_y) min_y = l.min_y;
  }
  const int max_number_of_ledger_lines = 5;
  zone_start = py_int(min_y - max_number_of_ledger_lines * average_unit_size);
  zone_stop = py_int(max_y + max_number_of_ledger_lines * average_unit_size);
}

// ---------------- RawStaff ----------------

namespace {
Contour get_all_contours(const std::vector<StaffLineSegment>& lines) {
  Contour r;
  for (const auto& l : lines)
    for (const auto& f : l.staff_fragments) r.insert(r.end(), f.contours->begin(), f.contours->end());
  return r;
}

RotatedBoundingBox raw_staff_box(const std::vector<StaffLineSegment>& lines, int staff_id) {
  Contour c = get_all_contours(lines);
  RotRect r = RotRect::from_cv(cv::minAreaRect(c));
  return make_rotated_bounding_box(r, make_contour(std::move(c)), staff_id);
}
}  // namespace

RawStaff::RawStaff(int id, std::vector<StaffLineSegment> l, std::vector<StaffAnchorPtr> a)
    : rb(raw_staff_box(l, id)), staff_id(id), lines(std::move(l)), anchors(std::move(a)) {
  min_x = rb.center.x - rb.size.x / 2;
  max_x = rb.center.x + rb.size.x / 2;
  min_y = rb.center.y - rb.size.y / 2;
  max_y = rb.center.y + rb.size.y / 2;
}

RawStaff RawStaff::merge(const RawStaff& other) const {
  std::vector<StaffLineSegment> new_lines;
  for (std::size_t i = 0; i < lines.size(); i++) new_lines.push_back(other.lines.at(i).merge(lines[i]));
  std::vector<StaffAnchorPtr> a = anchors;
  a.insert(a.end(), other.anchors.begin(), other.anchors.end());
  return RawStaff(staff_id, new_lines, a);
}

namespace {
int get_staff_for_anchor(const StaffAnchor& anchor, const std::vector<RawStaff>& staffs) {
  for (std::size_t s = 0; s < staffs.size(); s++) {
    for (std::size_t i = 0; i < anchor.staff_lines.size(); i++) {
      if (is_subset(anchor.staff_lines[i].staff_fragments, staffs[s].lines.at(i).staff_fragments))
        return static_cast<int>(s);
    }
  }
  return -1;
}

// list.remove(x)：移除第一個 == x 的元素
template <typename T>
void py_list_remove(std::vector<T>& v, const T& x) {
  for (auto it = v.begin(); it != v.end(); ++it) {
    if (*it == x) {
      v.erase(it);
      return;
    }
  }
  throw std::runtime_error("list.remove(x): x not in list");
}
}  // namespace

std::vector<RawStaff> find_raw_staffs_by_connecting_line_fragments(
    const std::vector<StaffAnchorPtr>& anchors,
    const std::vector<RotatedBoundingBox>& staff_fragments) {
  std::vector<RawStaff> staffs;
  int staff_id = 0;
  for (const auto& anchor : anchors) {
    int existing = get_staff_for_anchor(*anchor, staffs);
    std::vector<RotatedBoundingBox> fragments;
    for (const auto& f : staff_fragments) {
      if (f.center.y >= anchor->zone_start && f.center.y <= anchor->zone_stop) fragments.push_back(f);
    }
    auto connected = connect_staff_lines(fragments, anchor->average_unit_size);
    std::vector<StaffLineSegment> staff_lines;
    for (const auto& anchor_line : anchor->staff_lines) {
      std::vector<const StaffLineSegment*> matching;
      for (const auto& line : connected) {
        if (is_subset(anchor_line.staff_fragments, line.staff_fragments)) matching.push_back(&line);
      }
      if (matching.size() == 1) {
        staff_lines.push_back(*matching[0]);
      } else {
        staff_lines.push_back(anchor_line);
      }
    }
    if (existing >= 0) {
      RawStaff existing_staff = staffs[existing];
      py_list_remove(staffs, existing_staff);
      staffs.push_back(existing_staff.merge(RawStaff(staff_id, staff_lines, {anchor})));
    } else {
      staffs.push_back(RawStaff(staff_id, staff_lines, {anchor}));
    }
    staff_id += 1;
  }
  return staffs;
}

std::vector<RawStaff> remove_duplicate_staffs(const std::vector<RawStaff>& staffs) {
  std::vector<RawStaff> result;
  for (const auto& staff : staffs) {
    std::vector<const RawStaff*> overlapping;
    for (const auto& other : result)
      if (staff.is_overlapping(other)) overlapping.push_back(&other);
    if (overlapping.empty()) {
      result.push_back(staff);
      continue;
    }
    const std::size_t staff_duplicates = 2;
    if (overlapping.size() >= staff_duplicates) continue;
    if (overlapping[0]->anchors.size() < staff.anchors.size()) {
      RawStaff ov = *overlapping[0];
      std::vector<RawStaff> nr;
      for (const auto& s : result)
        if (!(s == ov)) nr.push_back(s);
      result = std::move(nr);
      result.push_back(staff);
    }
  }
  return result;
}

namespace {
bool gap_has_ink(const RawStaff& left, const RawStaff& right, const cv::Mat& ink) {
  long x0 = std::max(py_int(left.max_x), 0L);
  long x1 = py_int(right.min_x);
  long y0 = std::max(py_int(std::min(left.min_y, right.min_y)), 0L);
  long y1 = py_int(std::max(left.max_y, right.max_y));
  if (x1 <= x0) return true;
  long ys, ye, xs, xe;
  np_slice(y0, y1, ink.rows, ys, ye);
  np_slice(x0, x1, ink.cols, xs, xe);
  long ncols = xe - xs;
  if (ncols <= 0) return false;  // mean([]) = nan，nan >= 0.5 為 False
  long with_ink = 0;
  for (long x = xs; x < xe; x++) {
    bool any = false;
    for (long y = ys; y < ye; y++) {
      if (ink.at<uchar>(static_cast<int>(y), static_cast<int>(x)) > 0) {
        any = true;
        break;
      }
    }
    if (any) with_ink++;
  }
  // np.mean(bool 陣列) = count / n（整數加總精確）
  double mean = static_cast<double>(with_ink) / static_cast<double>(ncols);
  return mean >= 0.5;
}

bool continues(const RawStaff& left, const RawStaff& right) {
  std::vector<double> units;
  for (const auto& a : left.anchors) units.push_back(a->average_unit_size);
  for (const auto& a : right.anchors) units.push_back(a->average_unit_size);
  double unit_size = np::mean(units);
  double gap = right.min_x - left.max_x;
  const int max_gap_in_unit_sizes = 15;
  if (unit_size <= 0 || gap < 0 || gap > max_gap_in_unit_sizes * unit_size) return false;
  if (left.lines.size() != right.lines.size()) throw std::runtime_error("zip strict");
  int lines_which_line_up = 0;
  for (std::size_t i = 0; i < left.lines.size(); i++) {
    const auto& left_line = left.lines[i];
    const auto& right_line = right.lines[i];
    const auto& left_end = left_line.staff_fragments.back();
    const auto& right_start = right_line.staff_fragments.front();
    double left_y = left_end.get_center_extrapolated(left_line.max_x);
    double right_y = right_start.get_center_extrapolated(right_line.min_x);
    if (std::abs(left_y - right_y) <= unit_size / 2) lines_which_line_up += 1;
  }
  return lines_which_line_up >= constants::number_of_lines_on_a_staff - 1;
}
}  // namespace

std::vector<RawStaff> merge_staffs_in_same_row(std::vector<RawStaff> staffs, const cv::Mat* ink) {
  std::vector<RawStaff> result = std::move(staffs);
  std::stable_sort(result.begin(), result.end(),
                   [](const RawStaff& a, const RawStaff& b) { return a.min_x < b.min_x; });
  std::size_t i = 0;
  while (i < result.size()) {
    int right_idx = -1;
    for (std::size_t j = i + 1; j < result.size(); j++) {
      if (continues(result[i], result[j]) && (ink == nullptr || gap_has_ink(result[i], result[j], *ink))) {
        right_idx = static_cast<int>(j);
        break;
      }
    }
    if (right_idx < 0) {
      i += 1;
      continue;
    }
    RawStaff right = result[right_idx];
    RawStaff merged = result[i].merge(right);
    py_list_remove(result, right);
    result[i] = merged;
  }
  return result;
}

// ---------------- connect_staff_lines ----------------

std::vector<StaffLineSegment> connect_staff_lines(const std::vector<RotatedBoundingBox>& staff_lines,
                                                  double unit_size) {
  std::vector<RotatedBoundingBox> sorted_rl = staff_lines;
  // sorted(..., key=bottom_left[0], reverse=True)：穩定（相同 key 保持原順序）
  std::stable_sort(sorted_rl.begin(), sorted_rl.end(),
                   [](const RotatedBoundingBox& a, const RotatedBoundingBox& b) {
                     return a.bottom_left.x > b.bottom_left.x;
                   });
  std::vector<std::vector<RotatedBoundingBox>> result;
  std::vector<std::size_t> active;  // result 的索引（Python 中兩個 list 共用同一個 list 物件）
  double last_cleanup_at_x = 0;
  while (!sorted_rl.empty()) {
    RotatedBoundingBox current = sorted_rl.back();
    sorted_rl.pop_back();
    double x = current.bottom_left.x;
    if (x - last_cleanup_at_x > constants::max_line_gap_size(unit_size)) {
      std::vector<std::size_t> keep;
      for (std::size_t idx : active) {
        if (x - result[idx].back().bottom_right.x < constants::max_line_gap_size(unit_size))
          keep.push_back(idx);
      }
      active = keep;
      last_cleanup_at_x = x;
    }
    bool is_short = current.box.w < constants::is_short_line(unit_size);
    if (is_short) continue;
    bool connected = false;
    for (std::size_t idx : active) {
      if (result[idx].back().is_overlapping_extrapolated(current, unit_size)) {
        result[idx].push_back(current);
        connected = true;
      }
    }
    if (!connected) {
      result.push_back({current});
      active.push_back(result.size() - 1);
    }
  }
  std::vector<std::size_t> order(result.size());
  for (std::size_t i = 0; i < order.size(); i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return result[a][0].box.cy < result[b][0].box.cy;
  });
  std::vector<StaffLineSegment> out;
  for (std::size_t i = 0; i < order.size(); i++)
    out.emplace_back(static_cast<int>(i), result[order[i]]);
  return out;
}

// ---------------- anchors ----------------

namespace {
double extrapolated_line_y(const StaffLineSegment& line, double x) {
  const RotatedBoundingBox* f = line.get_at(x);
  if (f == nullptr) f = &line.staff_fragments[0];
  return f->get_center_extrapolated(x);
}

bool are_lines_crossing(const std::vector<StaffLineSegment>& lines) {
  for (std::size_t i = 0; i < lines.size(); i++) {
    for (std::size_t j = i + 1; j < lines.size(); j++) {
      double overlap_start = std::max(lines[i].min_x, lines[j].min_x);
      double overlap_stop = std::min(lines[i].max_x, lines[j].max_x);
      if (overlap_start >= overlap_stop) continue;
      double delta_start =
          extrapolated_line_y(lines[i], overlap_start) - extrapolated_line_y(lines[j], overlap_start);
      double delta_stop =
          extrapolated_line_y(lines[i], overlap_stop) - extrapolated_line_y(lines[j], overlap_stop);
      if (delta_start == 0 || delta_stop == 0 || (delta_start > 0) != (delta_stop > 0)) return true;
    }
  }
  return false;
}

bool are_lines_parallel(const std::vector<StaffLineSegment>& lines, double unit_size) {
  std::vector<double> all_angles;
  std::vector<const RotatedBoundingBox*> all_fragments;
  for (const auto& l : lines)
    for (const auto& f : l.staff_fragments) {
      all_angles.push_back(f.angle);
      all_fragments.push_back(&f);
    }
  if (all_angles.empty()) return false;
  double average_angle = np::mean(all_angles);
  for (const auto* f : all_fragments) {
    if (std::abs(f->angle - average_angle) > constants::max_angle_for_lines_to_be_parallel &&
        f->size.x > constants::is_short_connected_line(unit_size))
      return false;
  }
  return true;
}

bool begins_or_ends_on_one_staff_line(const RotatedBoundingBox& line,
                                      const std::vector<StaffLineSegment>& staff_lines,
                                      double unit_size) {
  for (const auto& sl : staff_lines) {
    const RotatedBoundingBox* f = sl.get_at(line.center.x);
    if (f == nullptr) continue;
    double staff_y = f->get_center_extrapolated(line.center.x);
    if (std::abs(staff_y - line.center.y) < unit_size) return true;
  }
  return false;
}
}  // namespace

std::vector<StaffAnchor> find_staff_anchors(const std::vector<RotatedBoundingBox>& staff_lines,
                                            const std::vector<RotatedBoundingBox>& anchor_symbols,
                                            bool are_clefs) {
  std::vector<StaffAnchor> result;
  for (const auto& center_symbol : anchor_symbols) {
    std::vector<RotatedBoundingBox> adjacent;
    if (are_clefs) {
      adjacent = {center_symbol.move_to_x_horizontal_by(-10), center_symbol,
                  center_symbol.move_to_x_horizontal_by(10), center_symbol.move_to_x_horizontal_by(30),
                  center_symbol.move_to_x_horizontal_by(60), center_symbol.move_to_x_horizontal_by(80)};
    } else {
      adjacent = {center_symbol.move_to_x_horizontal_by(-10), center_symbol.move_to_x_horizontal_by(-5),
                  center_symbol, center_symbol.move_to_x_horizontal_by(5),
                  center_symbol.move_to_x_horizontal_by(10)};
    }
    for (const auto& symbol : adjacent) {
      long estimated_unit_size =
          py_round_int(symbol.size.y / (constants::number_of_lines_on_a_staff - 1));
      RotatedBoundingBox thickened = symbol.make_box_taller(static_cast<double>(estimated_unit_size));
      std::vector<RotatedBoundingBox> overlapping;
      for (const auto& line : staff_lines)
        if (line.is_intersecting(thickened)) overlapping.push_back(line);
      auto connected_lines = connect_staff_lines(overlapping, static_cast<double>(estimated_unit_size));
      if (connected_lines.size() > static_cast<std::size_t>(constants::number_of_lines_on_a_staff)) {
        std::vector<StaffLineSegment> f;
        for (const auto& l : connected_lines)
          if ((l.max_x - l.min_x) >
              constants::is_short_connected_line(static_cast<double>(estimated_unit_size)))
            f.push_back(l);
        connected_lines = std::move(f);
      }
      if (connected_lines.size() != static_cast<std::size_t>(constants::number_of_lines_on_a_staff))
        continue;
      if (!are_lines_parallel(connected_lines, static_cast<double>(estimated_unit_size))) continue;
      if (are_lines_crossing(connected_lines)) continue;
      if (!are_clefs &&
          !begins_or_ends_on_one_staff_line(symbol, connected_lines,
                                            static_cast<double>(estimated_unit_size)))
        continue;
      result.emplace_back(connected_lines, symbol);
    }
  }
  return result;
}

// ---------------- resample ----------------

namespace {
std::vector<StaffPoint> resample_staff_segment(const StaffAnchor& anchor, const RawStaff& staff,
                                               const std::vector<long>& axis_range) {
  std::vector<StaffPoint> out;
  double x0 = anchor.symbol.center.x;
  std::vector<double> centers;
  std::vector<double> angles;
  for (const auto& line : anchor.staff_lines) {
    centers.push_back(line.staff_fragments[0].get_center_extrapolated(x0));
    angles.push_back(line.staff_fragments[0].angle);
  }
  StaffPoint previous_point(x0, centers, np::mean(angles));
  for (long xi : axis_range) {
    double x = static_cast<double>(xi);
    std::vector<const RotatedBoundingBox*> lines;
    for (const auto& l : staff.lines) lines.push_back(l.get_at(x));
    std::vector<std::optional<double>> axis_center;
    std::vector<double> center_values;
    bool all_none = true;
    for (const auto* l : lines) {
      if (l != nullptr) {
        double c = l->get_center_extrapolated(x);
        axis_center.push_back(c);
        center_values.push_back(c);
        all_none = false;
      } else {
        axis_center.push_back(std::nullopt);
      }
    }
    if (all_none) continue;
    std::vector<double> deltas = np::diff(center_values);
    for (std::size_t i = 0; i < deltas.size(); i++) {
      if (deltas[i] < 0.5 * anchor.average_unit_size) {
        axis_center.at(i) = std::nullopt;
        axis_center.at(i + 1) = std::nullopt;
      }
    }
    for (std::size_t i = 0; i < previous_point.y.size(); i++) {
      const auto& cv = axis_center.at(i);
      if (cv.has_value() && std::abs(*cv - previous_point.y[i]) > 0.5 * anchor.average_unit_size)
        axis_center[i] = std::nullopt;
    }
    long prev_center = -1;
    long n = static_cast<long>(axis_center.size());
    std::vector<long> order;
    for (long i = 0; i < n; i++) order.push_back(i);
    for (long i = n - 1; i >= 0; i--) order.push_back(i);
    for (long i : order) {
      if (axis_center[i].has_value()) {
        prev_center = i;
      } else if (prev_center >= 0) {
        const auto& cv = axis_center[prev_center];
        if (cv.has_value())
          axis_center[i] = *cv + anchor.average_unit_size * static_cast<double>(i - prev_center);
      }
    }
    bool incomplete = false;
    for (const auto& c : axis_center)
      if (!c.has_value()) incomplete = true;
    if (incomplete) continue;
    std::vector<double> la;
    for (const auto* l : lines)
      if (l != nullptr) la.push_back(l->angle);
    double angle = np::mean(la);
    std::vector<double> ys;
    for (const auto& c : axis_center) ys.push_back(*c);
    previous_point = StaffPoint(x, ys, angle);
    out.push_back(previous_point);
  }
  return out;
}

StaffPtr resample_staff(const RawStaff& staff) {
  std::vector<StaffAnchorPtr> anchors = staff.anchors;
  std::stable_sort(anchors.begin(), anchors.end(), [](const StaffAnchorPtr& a, const StaffAnchorPtr& b) {
    return a->symbol.center.x < b->symbol.center.x;
  });
  const long staff_density = 10;
  auto round_to_density = [&](double x) -> long {
    return py_round_int(x / staff_density) * staff_density;
  };
  double start = py_floordiv(staff.min_x, staff_density) * staff_density;
  double stop = (py_floordiv(staff.max_x, staff_density) + 1) * staff_density;

  std::vector<StaffPoint> grid;
  double x = start;
  for (std::size_t i = 0; i < anchors.size(); i++) {
    const auto& anchor = *anchors[i];
    std::vector<long> to_left =
        py_range(round_to_density(x), round_to_density(anchor.symbol.center.x), staff_density);
    std::vector<long> to_right;
    long to_right_stop;
    if (i + 1 < anchors.size()) {
      long a = py_int(anchor.symbol.center.x);
      to_right_stop = py_int((anchor.symbol.center.x + anchors[i + 1]->symbol.center.x) / 2);
      to_right = py_range(a, to_right_stop, staff_density);
    } else {
      long a = round_to_density(anchor.symbol.center.x);
      to_right_stop = round_to_density(stop);
      to_right = py_range(a, to_right_stop, staff_density);
    }
    x = static_cast<double>(to_right_stop);
    std::vector<long> rev_left(to_left.rbegin(), to_left.rend());
    auto left_pts = resample_staff_segment(anchor, staff, rev_left);
    grid.insert(grid.end(), left_pts.rbegin(), left_pts.rend());
    auto right_pts = resample_staff_segment(anchor, staff, to_right);
    grid.insert(grid.end(), right_pts.begin(), right_pts.end());
  }
  return std::make_shared<Staff>(grid);
}
}  // namespace

std::vector<StaffPtr> resample_staffs(const std::vector<RawStaff>& staffs) {
  std::vector<StaffPtr> r;
  for (const auto& s : staffs) r.push_back(resample_staff(s));
  return r;
}

// ---------------- filters ----------------

namespace {
std::vector<StaffPtr> filter_edge_of_vision(const std::vector<StaffPtr>& staffs, cv::Size shape) {
  std::vector<double> widths;
  for (const auto& s : staffs) widths.push_back(s->max_x - s->min_x);
  double usual_width = np::mean(widths);
  std::vector<StaffPtr> result;
  for (const auto& s : staffs) {
    bool beyond_bottom = s->max_y >= shape.height;
    bool beyond_top = s->min_y < 0;
    if (beyond_bottom || beyond_top) continue;
    double staff_width = s->max_x - s->min_x;
    bool shorter_than_usual = staff_width < usual_width / 2;
    bool beyond_left = s->min_x < 0.01 * shape.width;
    bool beyond_right = s->max_x > 0.99 * shape.width;
    if ((beyond_left || beyond_right) && shorter_than_usual) continue;
    result.push_back(s);
  }
  return result;
}

std::pair<double, double> main_column(const std::vector<std::pair<double, double>>& extents) {
  double longest = -std::numeric_limits<double>::infinity();
  bool first = true;
  for (const auto& [l, r] : extents) {
    if (first || r - l > longest) longest = r - l;
    first = false;
  }
  std::vector<double> lefts, rights;
  for (const auto& [l, r] : extents) {
    if (r - l >= 0.75 * longest) {
      lefts.push_back(l);
      rights.push_back(r);
    }
  }
  return {np::median(lefts), np::median(rights)};
}

double share_in_column(double left, double right, std::pair<double, double> column) {
  double inside = std::min(right, column.second) - std::max(left, column.first);
  return right > left ? inside / (right - left) : 0.0;
}

// staff_detection._left_page（1.0.0 新增）：兩頁並排時只保留左頁
std::vector<StaffPtr> _left_page(const std::vector<StaffPtr>& staffs) {
  const std::size_t min_staffs_per_page = 2;
  std::vector<double> units;
  for (const auto& s : staffs) units.push_back(s->average_unit_size);
  double unit = np::median(units);
  std::set<double> splits;  // sorted({s.max_x for s in staffs})
  for (const auto& s : staffs) splits.insert(s->max_x);
  for (double split : splits) {
    std::vector<StaffPtr> left, right;
    for (const auto& s : staffs) (s->max_x <= split ? left : right).push_back(s);
    if (left.size() < min_staffs_per_page || right.size() < min_staffs_per_page) continue;
    double right_min_x = right[0]->min_x;
    for (const auto& s : right) right_min_x = std::min(right_min_x, s->min_x);
    if (right_min_x - split < 2 * unit) continue;
    std::vector<double> lw, rw;
    for (const auto& s : left) lw.push_back(s->max_x - s->min_x);
    for (const auto& s : right) rw.push_back(s->max_x - s->min_x);
    double left_width = np::median(lw);
    double right_width = np::median(rw);
    if (left_width >= right_width / 2) return left;
  }
  return staffs;
}

std::vector<StaffPtr> filter_neighbor_page(const std::vector<StaffPtr>& staffs_in) {
  if (staffs_in.empty()) return staffs_in;
  std::vector<StaffPtr> staffs = _left_page(staffs_in);
  std::vector<std::pair<double, double>> ext;
  for (const auto& s : staffs) ext.emplace_back(s->min_x, s->max_x);
  auto column = main_column(ext);
  double min_width = (column.second - column.first) / 2;
  std::vector<StaffPtr> r;
  for (const auto& s : staffs)
    if (s->max_x - s->min_x >= min_width || share_in_column(s->min_x, s->max_x, column) >= 0.5)
      r.push_back(s);
  return r;
}

std::vector<StaffPtr> sort_staffs_top_to_bottom(std::vector<StaffPtr> staffs) {
  std::stable_sort(staffs.begin(), staffs.end(),
                   [](const StaffPtr& a, const StaffPtr& b) { return a->min_y < b->min_y; });
  return staffs;
}

std::vector<StaffAnchor> filter_unusual_anchors(const std::vector<StaffAnchor>& anchors) {
  if (anchors.empty()) return anchors;
  std::vector<double> units;
  for (const auto& a : anchors) units.push_back(a.average_unit_size);
  double avg = np::mean(units);
  double dev = np::std_dev(units);
  std::vector<StaffAnchor> r;
  for (const auto& a : anchors) {
    if (std::abs(a.average_unit_size - avg) > 3 * dev) continue;
    r.push_back(a);
  }
  return r;
}

struct PyRange {
  long start, stop;
};

std::vector<PyRange> init_zone(const std::vector<StaffAnchor>& clef_anchors, cv::Size shape) {
  auto make_range = [&](double start, double stop) {
    return PyRange{std::max(py_int(start), 0L), std::min(py_int(stop), static_cast<long>(shape.width))};
  };
  const int margin_right = 10;
  std::vector<PyRange> ranges;
  for (const auto& c : clef_anchors)
    ranges.push_back(make_range(c.symbol.bottom_left.x, c.symbol.top_right.x + margin_right));
  std::stable_sort(ranges.begin(), ranges.end(),
                   [](const PyRange& a, const PyRange& b) { return a.start < b.start; });
  std::vector<PyRange> result;
  for (std::size_t i = 0; i < ranges.size(); i++) {
    const auto& r = ranges[i];
    if (i == 0) {
      result.push_back(r);
    } else {
      bool overlaps = r.start < result.back().stop;
      if (overlaps) {
        result.back() = PyRange{result.back().start, r.stop};
      } else {
        result.push_back(r);
      }
    }
  }
  return result;
}

// filter_line_peaks：只回傳 groups（valid_peaks 在 Python 中未被使用）
std::vector<int> filter_line_peaks_groups(const std::vector<long>& peaks, double max_gap_ratio = 1.5) {
  std::vector<double> gaps;
  for (std::size_t i = 1; i < peaks.size(); i++) gaps.push_back(static_cast<double>(peaks[i] - peaks[i - 1]));
  long count = std::max(5L, py_round_int(static_cast<double>(peaks.size()) * 0.2));
  std::vector<double> sg = gaps;
  std::sort(sg.begin(), sg.end());
  if (static_cast<long>(sg.size()) > count) sg.resize(count);
  double approx_unit = np::mean(sg);
  double max_gap = approx_unit * max_gap_ratio;
  std::vector<double> ext;
  ext.push_back(static_cast<double>(peaks[0]) - max_gap - 1);
  for (long p : peaks) ext.push_back(static_cast<double>(p));
  std::vector<int> groups;
  int group = -1;
  for (std::size_t i = 1; i < ext.size(); i++) {
    if (ext[i] - ext[i - 1] > max_gap) group += 1;
    groups.push_back(group);
  }
  return groups;
}

std::vector<std::vector<long>> find_horizontal_lines(const cv::Mat& image, double unit_size,
                                                     double line_threshold = 0.0) {
  std::vector<double> count(image.rows + 2, 0.0);
  for (int y = 0; y < image.rows; y++) {
    const uchar* row = image.ptr<uchar>(y);
    long c = 0;
    for (int x = 0; x < image.cols; x++)
      if (row[x] > 0) c++;
    count[y + 1] = static_cast<double>(static_cast<uint16_t>(c));
  }
  double sd = np::std_dev(count);
  if (sd == 0) return {};
  double m = np::mean(count);
  std::vector<double> norm(count.size());
  for (std::size_t i = 0; i < count.size(); i++) norm[i] = (count[i] - m) / sd;
  std::vector<long> centers = find_peaks(norm, line_threshold, 0.7 * unit_size, 1.0);
  for (auto& c : centers) c -= 1;
  if (centers.size() < static_cast<std::size_t>(constants::number_of_lines_on_a_staff)) return {};
  std::vector<int> groups = filter_line_peaks_groups(centers);
  std::vector<int> order;
  std::map<int, std::vector<long>> grouped;
  for (std::size_t i = 0; i < centers.size(); i++) {
    int g = groups[i];
    if (!grouped.count(g)) order.push_back(g);
    grouped[g].push_back(centers[i]);
  }
  std::vector<std::vector<long>> complete;
  for (int g : order) {
    auto v = grouped[g];
    if (v.size() == static_cast<std::size_t>(constants::number_of_lines_on_a_staff)) {
      std::sort(v.begin(), v.end());
      complete.push_back(v);
    }
  }
  return complete;
}

std::vector<RotatedBoundingBox> find_five_line_groups(const cv::Mat& image,
                                                      const std::vector<PyRange>& zones,
                                                      double unit_size) {
  std::vector<RotatedBoundingBox> result;
  for (const auto& zone : zones) {
    long zs, ze;
    // image[:, range] 等價於取 [start, stop) 的欄（start/stop 皆非負）
    np_slice(zone.start, zone.stop, image.cols, zs, ze);
    cv::Mat vertical_slice = image(cv::Rect(static_cast<int>(zs), 0, static_cast<int>(ze - zs), image.rows));
    auto groups = find_horizontal_lines(vertical_slice, unit_size);
    for (const auto& g : groups) {
      long mn = *std::min_element(g.begin(), g.end());
      long mx = *std::max_element(g.begin(), g.end());
      double center_y = static_cast<double>(mn + mx) / 2;
      double center_x = zone.start + static_cast<double>(zone.stop - zone.start) / 2;
      RotRect box{static_cast<double>(py_int(center_x)), static_cast<double>(py_int(center_y)),
                  static_cast<double>(zone.stop - zone.start), static_cast<double>(mx - mn), 0};
      result.push_back(make_rotated_bounding_box(box, empty_contour(), 0));
    }
  }
  return result;
}

std::vector<RotatedBoundingBox> predict_other_anchors_from_clefs(
    const std::vector<StaffAnchor>& clef_anchors, const cv::Mat& image) {
  if (clef_anchors.empty()) return {};
  std::vector<double> units;
  std::vector<RotatedBoundingBox> anchor_symbols;
  for (const auto& a : clef_anchors) {
    units.push_back(a.average_unit_size);
    anchor_symbols.push_back(a.symbol);
  }
  double average_unit_size = np::mean(units);
  auto zones = init_zone(clef_anchors, image.size());
  auto result = find_five_line_groups(image, zones, average_unit_size);
  std::vector<RotatedBoundingBox> r;
  for (const auto& b : result)
    if (!b.is_overlapping_with_any(anchor_symbols)) r.push_back(b);
  return r;
}

const double slices_across_page[] = {0.2, 0.35, 0.5, 0.65, 0.8};

std::vector<StaffAnchorPtr> to_ptrs(const std::vector<StaffAnchor>& anchors) {
  std::vector<StaffAnchorPtr> r;
  for (const auto& a : anchors) r.push_back(std::make_shared<const StaffAnchor>(a));
  return r;
}

std::vector<RawStaff> find_staffs_without_clef(const std::vector<RawStaff>& raw_staffs,
                                               const std::vector<StaffAnchor>& clef_anchors,
                                               const std::vector<RotatedBoundingBox>& staff_fragments,
                                               const cv::Mat& image) {
  if (raw_staffs.empty() || clef_anchors.empty()) return {};
  std::vector<double> units;
  for (const auto& a : clef_anchors) units.push_back(a.average_unit_size);
  double unit_size = np::mean(units);
  long width = image.cols;
  long slice_width = std::max(10L, py_int(2 * unit_size));
  std::vector<PyRange> zones;
  for (double f : slices_across_page) {
    long s = py_int(f * static_cast<double>(width));
    zones.push_back(PyRange{s, std::min(width, s + slice_width)});
  }
  // 1.0.0：先排除和既有 raw_staffs 重疊的五線組
  std::vector<RotatedBoundingBox> boxes;
  for (const auto& b : find_five_line_groups(image, zones, unit_size)) {
    bool overlaps = false;
    for (const auto& s : raw_staffs)
      if (b.is_overlapping(s.rb)) {
        overlaps = true;
        break;
      }
    if (!overlaps) boxes.push_back(b);
  }
  auto anchors = filter_unusual_anchors(find_staff_anchors(staff_fragments, boxes, true));
  auto candidates =
      remove_duplicate_staffs(find_raw_staffs_by_connecting_line_fragments(to_ptrs(anchors), staff_fragments));
  std::vector<std::pair<double, double>> ext;
  for (const auto& s : raw_staffs) ext.emplace_back(s.min_x, s.max_x);
  auto column = main_column(ext);
  double min_width = (column.second - column.first) / 2;
  std::vector<RawStaff> r;
  for (const auto& c : candidates) {
    if (!(c.max_x - c.min_x >= min_width)) continue;
    if (!(share_in_column(c.min_x, c.max_x, column) >= 0.9)) continue;
    bool any = false;
    for (const auto& s : raw_staffs)
      if (c.is_overlapping(s)) {
        any = true;
        break;
      }
    if (any) continue;
    r.push_back(c);
  }
  return r;
}
}  // namespace

std::vector<RotatedBoundingBox> break_wide_fragments(const std::vector<RotatedBoundingBox>& fragments,
                                                     int limit) {
  std::vector<RotatedBoundingBox> result;
  for (const auto& fragment : fragments) {
    RotatedBoundingBox remaining = fragment;
    while (remaining.size.x > limit) {
      const Contour& c = *remaining.contours;
      int min_x = c.at(0).x;
      for (const auto& p : c) min_x = std::min(min_x, p.x);
      Contour left, right;
      for (const auto& p : c)
        if (p.x < min_x + limit) left.push_back(p);
      for (const auto& p : c)
        if (p.x >= min_x + limit) right.push_back(p);
      auto by_x = [](const cv::Point& a, const cv::Point& b) { return a.x < b.x; };
      std::stable_sort(left.begin(), left.end(), by_x);
      std::stable_sort(right.begin(), right.end(), by_x);
      if (left.empty() || right.empty()) break;
      left.push_back(right[0]);
      right.push_back(left.back());
      result.push_back(create_rotated_bounding_box(left, remaining.debug_id));
      remaining = create_rotated_bounding_box(right, remaining.debug_id);
    }
    result.push_back(remaining);
  }
  return result;
}

std::optional<double> estimate_unit_size_from_clefs(
    const std::vector<RotatedBoundingBox>& staff_fragments,
    const std::vector<RotatedBoundingBox>& clefs_keys) {
  auto anchors = find_staff_anchors(staff_fragments, clefs_keys, true);
  if (anchors.empty()) return std::nullopt;
  std::vector<double> u;
  for (const auto& a : anchors) u.push_back(a.average_unit_size);
  return np::median(u);
}

std::vector<StaffPtr> detect_staff(const cv::Mat& image,
                                   const std::vector<RotatedBoundingBox>& staff_fragments,
                                   const std::vector<RotatedBoundingBox>& clefs_keys,
                                   const std::vector<RotatedBoundingBox>& likely_bar_or_rests_lines,
                                   const cv::Mat& symbols) {
  auto clef_anchors = find_staff_anchors(staff_fragments, clefs_keys, true);
  std::vector<StaffAnchor> staff_anchors = clef_anchors;
  auto possible_other_clefs = predict_other_anchors_from_clefs(clef_anchors, image);
  auto a2 = find_staff_anchors(staff_fragments, possible_other_clefs, true);
  staff_anchors.insert(staff_anchors.end(), a2.begin(), a2.end());
  auto a3 = find_staff_anchors(staff_fragments, likely_bar_or_rests_lines, false);
  staff_anchors.insert(staff_anchors.end(), a3.begin(), a3.end());
  staff_anchors = filter_unusual_anchors(staff_anchors);

  auto raw_with_dups = find_raw_staffs_by_connecting_line_fragments(to_ptrs(staff_anchors), staff_fragments);
  auto raw_staffs = remove_duplicate_staffs(raw_with_dups);
  cv::Mat ink;
  if (symbols.empty()) {
    ink = image;
  } else {
    ink = (image > 0) | (symbols > 0);
  }
  raw_staffs = merge_staffs_in_same_row(raw_staffs, &ink);
  auto without_clef = find_staffs_without_clef(raw_staffs, clef_anchors, staff_fragments, image);
  raw_staffs.insert(raw_staffs.end(), without_clef.begin(), without_clef.end());

  auto staffs = resample_staffs(raw_staffs);
  staffs = filter_edge_of_vision(staffs, image.size());
  staffs = filter_neighbor_page(staffs);
  staffs = sort_staffs_top_to_bottom(staffs);
  return staffs;
}

}  // namespace homr
