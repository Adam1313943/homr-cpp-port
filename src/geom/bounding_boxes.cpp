#include "geom/bounding_boxes.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>

#include "geom/constants.h"
#include "geom/image_utils.h"
#include "geom/np_utils.h"

namespace homr {

ContourPtr make_contour(Contour c) { return std::make_shared<const Contour>(std::move(c)); }

ContourPtr empty_contour() {
  static ContourPtr e = std::make_shared<const Contour>();
  return e;
}

cv::RotatedRect RotRect::to_cv() const {
  return cv::RotatedRect(cv::Point2f(static_cast<float>(cx), static_cast<float>(cy)),
                         cv::Size2f(static_cast<float>(w), static_cast<float>(h)),
                         static_cast<float>(angle));
}

RotRect RotRect::from_cv(const cv::RotatedRect& r) {
  return RotRect{r.center.x, r.center.y, r.size.width, r.size.height, r.angle};
}

namespace {
// cv2.boxPoints(box).astype(np.int64)
std::vector<cv::Point> box_points_int(const RotRect& r) {
  cv::Mat pts;
  cv::boxPoints(r.to_cv(), pts);
  std::vector<cv::Point> out;
  for (int i = 0; i < 4; i++) {
    out.emplace_back(static_cast<int>(pts.at<float>(i, 0)), static_cast<int>(pts.at<float>(i, 1)));
  }
  return out;
}

// Python int()：向 0 截斷
inline int py_int(double v) { return static_cast<int>(v); }

std::vector<cv::Point> ellipse_polygon(const RotRect& box) {
  std::vector<cv::Point> pts;
  cv::ellipse2Poly(cv::Point(py_int(box.cx), py_int(box.cy)),
                   cv::Size(py_int(box.w / 2), py_int(box.h / 2)), py_int(box.angle), 0, 360, 1,
                   pts);
  return pts;
}
}  // namespace

// ---------------- BoundingBox ----------------

BoundingBox::BoundingBox(std::array<double, 4> b, ContourPtr c, int id)
    : box(b), contours(std::move(c)), debug_id(id) {
  center = cv::Point2d((box[0] + box[2]) / 2, (box[1] + box[3]) / 2);
  size = cv::Point2d(box[2] - box[0], box[3] - box[1]);
  rotated_box = RotRect{center.x, center.y, size.x, size.y, 0};
  polygon = box_points_int(rotated_box);
}

cv::Mat BoundingBox::extract(const cv::Mat& img) const {
  return crop_image(img, box[0], box[1], box[2] + 1, box[3] + 1);
}

BoundingBox BoundingBox::increase_size_in_each_dimension(int increase, cv::Size image_size) const {
  return BoundingBox({std::max(box[0] - increase, 0.0), std::max(box[1] - increase, 0.0),
                      std::min(box[2] + increase, static_cast<double>(image_size.width)),
                      std::min(box[3] + increase, static_cast<double>(image_size.height))},
                     contours, debug_id);
}

// ---------------- AngledBoundingBox ----------------

AngledBoundingBox::AngledBoundingBox(BoxKind k, const RotRect& b, ContourPtr c,
                                     std::vector<cv::Point> poly, int id)
    : kind(k), contours(std::move(c)), polygon(std::move(poly)), debug_id(id) {
  double a = b.angle;
  if (a > 135) {
    box = RotRect{b.cx, b.cy, b.w, b.h, a - 180};
  } else if (a < -135) {
    box = RotRect{b.cx, b.cy, b.w, b.h, a + 180};
  } else if (a > 45) {
    box = RotRect{b.cx, b.cy, b.h, b.w, a - 90};
  } else if (a < -45) {
    box = RotRect{b.cx, b.cy, b.h, b.w, a + 90};
  } else {
    box = b;
  }
  center = cv::Point2d(box.cx, box.cy);
  size = cv::Point2d(box.w, box.h);
  angle = box.angle;
  // calculate_edges_of_rotated_rectangle
  double hw = box.w / 2, hh = box.h / 2;
  top_left = cv::Point2d(box.cx - hw, box.cy - hh);
  bottom_left = cv::Point2d(box.cx + (-hw), box.cy + hh);
  top_right = cv::Point2d(box.cx + hw, box.cy + (-hh));
  bottom_right = cv::Point2d(box.cx + hw, box.cy + hh);
}

RotatedBoundingBox make_rotated_bounding_box(const RotRect& box, ContourPtr contours,
                                             int debug_id) {
  return AngledBoundingBox(BoxKind::Rotated, box, std::move(contours), box_points_int(box),
                           debug_id);
}

BoundingEllipse make_bounding_ellipse(const RotRect& box, ContourPtr contours, int debug_id) {
  return AngledBoundingBox(BoxKind::Ellipse, box, std::move(contours), ellipse_polygon(box),
                           debug_id);
}

bool do_polygons_overlap(const std::vector<cv::Point>& poly1,
                         const std::vector<cv::Point>& poly2) {
  std::vector<cv::Point2f> p1f(poly1.begin(), poly1.end());
  std::vector<cv::Point2f> p2f(poly2.begin(), poly2.end());
  std::vector<cv::Point2f> inter;
  float area = cv::intersectConvexConvex(p1f, p2f, inter, true);
  if (area > 0) return true;
  for (const auto& p : poly1) {
    if (cv::pointPolygonTest(poly2, cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y)),
                             false) >= 0)
      return true;
  }
  for (const auto& p : poly2) {
    if (cv::pointPolygonTest(poly1, cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y)),
                             false) >= 0)
      return true;
  }
  return false;
}

bool AngledBoundingBox::can_shapes_possibly_touch(double cx2, double cy2, double w2,
                                                  double h2) const {
  double major_axis1 = std::max(box.w, box.h);
  double major_axis2 = std::max(w2, h2);
  double distance =
      std::pow(std::pow(box.cx - cx2, 2.0) + std::pow(box.cy - cy2, 2.0), 0.5);
  if (distance > major_axis1 + major_axis2) return false;
  return true;
}

bool AngledBoundingBox::is_overlapping(const AngledBoundingBox& other) const {
  if (!can_shapes_possibly_touch(other.box.cx, other.box.cy, other.box.w, other.box.h))
    return false;
  return do_polygons_overlap(polygon, other.polygon);
}

bool AngledBoundingBox::is_overlapping(const BoundingBox& other) const {
  const RotRect& r = other.rotated_box;
  if (!can_shapes_possibly_touch(r.cx, r.cy, r.w, r.h)) return false;
  return do_polygons_overlap(polygon, other.polygon);
}

bool AngledBoundingBox::is_overlapping_with_any(
    const std::vector<AngledBoundingBox>& others) const {
  for (const auto& o : others) {
    if (is_overlapping(o)) return true;
  }
  return false;
}

bool AngledBoundingBox::is_intersecting(const AngledBoundingBox& other) const {
  if (!can_shapes_possibly_touch(other.box.cx, other.box.cy, other.box.w, other.box.h))
    return false;
  std::vector<cv::Point2f> pts;
  int r = cv::rotatedRectangleIntersection(box.to_cv(), other.box.to_cv(), pts);
  return r != cv::INTERSECT_NONE;
}

AngledBoundingBox AngledBoundingBox::ensure_min_dimension(int min_width, int min_height) const {
  return make_rotated_bounding_box(
      RotRect{box.cx, box.cy, std::max(box.w, static_cast<double>(min_width)),
              std::max(box.h, static_cast<double>(min_height)), box.angle},
      contours, debug_id);
}

AngledBoundingBox AngledBoundingBox::make_box_thicker(int thickness) const {
  if (kind == BoxKind::Ellipse) {
    return make_bounding_ellipse(
        RotRect{box.cx, box.cy, box.w + thickness, box.h + thickness, box.angle}, contours,
        debug_id);
  }
  if (thickness <= 0) return *this;
  return make_rotated_bounding_box(
      RotRect{box.cx, box.cy, box.w + thickness, box.h + thickness, box.angle}, contours, debug_id);
}

AngledBoundingBox AngledBoundingBox::move_to_x_horizontal_by(double x_delta) const {
  double new_x = center.x + x_delta;
  return make_rotated_bounding_box(RotRect{new_x, center.y, box.w, box.h, box.angle}, contours,
                                   debug_id);
}

AngledBoundingBox AngledBoundingBox::make_box_taller(double thickness) const {
  return make_rotated_bounding_box(RotRect{box.cx, box.cy, box.w, box.h + thickness, box.angle},
                                   contours, debug_id);
}

AngledBoundingBox AngledBoundingBox::make_box_taller_keep_center(int thickness) const {
  return make_rotated_bounding_box(
      RotRect{box.cx, box.cy - py_floordiv_int(thickness, 2), box.w, box.h + thickness, box.angle},
      contours, debug_id);
}

double AngledBoundingBox::get_center_extrapolated(double x) const {
  // (x - box[0][0]) * np.tan(box[2] / 180 * np.pi) + box[0][1]
  return (x - box.cx) * std::tan(box.angle / 180 * M_PI) + box.cy;
}

bool AngledBoundingBox::is_overlapping_extrapolated(const AngledBoundingBox& other,
                                                    double unit_size) const {
  const AngledBoundingBox* left;
  const AngledBoundingBox* right;
  if (box.cx > other.box.cx) {
    left = &other;
    right = this;
  } else {
    left = this;
    right = &other;
  }
  double center_x = (left->center.x + right->center.x) * 0.5;
  double tolerance = constants::tolerance_for_staff_line_detection(unit_size);
  double max_gap = constants::max_line_gap_size(unit_size);
  if (center_x - left->center.x - py_floordiv(left->size.x, 2) > max_gap ||
      right->center.x - center_x - py_floordiv(right->size.x, 2) > max_gap) {
    return false;
  }
  double left_angle = std::tan(left->box.angle * M_PI / 180.0);
  double right_angle = std::tan(right->box.angle * M_PI / 180.0);
  double left_y = (center_x - left->box.cx) * left_angle + left->box.cy;
  double right_y = (center_x - right->box.cx) * right_angle + right->box.cy;
  return std::abs(left_y - right_y) <= tolerance;
}

// ---------------- 建立 / 合併 ----------------

namespace {
bool has_box_valid_size(const cv::RotatedRect& r) {
  return !std::isnan(r.size.width) && !std::isnan(r.size.height) && r.size.width > 0 &&
         r.size.height > 0;
}

bool do_groups_overlap(const std::vector<AngledBoundingBox>& g1,
                       const std::vector<AngledBoundingBox>& g2) {
  for (const auto& b1 : g1)
    for (const auto& b2 : g2)
      if (b1.is_overlapping(b2)) return true;
  return false;
}

struct UnionFind {
  std::vector<int> parent, rank;
  explicit UnionFind(int n) : parent(n), rank(n, 0) {
    for (int i = 0; i < n; i++) parent[i] = i;
  }
  int find(int x) {
    if (parent[x] != x) parent[x] = find(parent[x]);
    return parent[x];
  }
  void unite(int x, int y) {
    int rx = find(x), ry = find(y);
    if (rx != ry) {
      if (rank[rx] > rank[ry]) {
        parent[ry] = rx;
      } else if (rank[rx] < rank[ry]) {
        parent[rx] = ry;
      } else {
        parent[ry] = rx;
        rank[rx] += 1;
      }
    }
  }
};

Contour concat_contours(const std::vector<AngledBoundingBox>& group) {
  Contour all;
  for (const auto& b : group) all.insert(all.end(), b.contours->begin(), b.contours->end());
  return all;
}

std::vector<RotatedBoundingBox> get_box_for_whole_group(
    const std::vector<std::vector<AngledBoundingBox>>& groups) {
  std::vector<RotatedBoundingBox> result;
  for (const auto& g : groups) {
    Contour c = concat_contours(g);
    RotRect r = RotRect::from_cv(cv::minAreaRect(c));
    result.push_back(make_rotated_bounding_box(r, make_contour(std::move(c))));
  }
  return result;
}

std::vector<BoundingEllipse> get_ellipse_for_whole_group(
    const std::vector<std::vector<AngledBoundingBox>>& groups) {
  std::vector<BoundingEllipse> result;
  for (const auto& g : groups) {
    Contour c = concat_contours(g);
    RotRect r = RotRect::from_cv(cv::minAreaRect(c));
    result.push_back(make_bounding_ellipse(r, make_contour(std::move(c))));
  }
  return result;
}
}  // namespace

std::vector<std::vector<AngledBoundingBox>> merge_overlaying_bounding_boxes(
    const std::vector<AngledBoundingBox>& boxes) {
  int n = static_cast<int>(boxes.size());
  UnionFind uf(n);
  for (int i = 0; i < n; i++)
    for (int j = i + 1; j < n; j++)
      if (boxes[i].is_overlapping(boxes[j])) uf.unite(i, j);
  // dict 依 root 第一次出現的順序
  std::vector<int> order;
  std::map<int, std::vector<AngledBoundingBox>> merged;
  for (int i = 0; i < n; i++) {
    int root = uf.find(i);
    auto it = merged.find(root);
    if (it == merged.end()) {
      order.push_back(root);
      merged[root] = {};
    }
    merged[root].push_back(boxes[i]);
  }
  std::vector<std::vector<AngledBoundingBox>> result;
  for (int r : order) result.push_back(std::move(merged[r]));
  return result;
}

std::vector<RotatedBoundingBox> create_rotated_bounding_boxes(const cv::Mat& img,
                                                              bool skip_merging,
                                                              const SizeLimit* min_size,
                                                              const SizeLimit* max_size,
                                                              const int* thicken_boxes) {
  std::vector<Contour> contours;
  std::vector<cv::Vec4i> hierarchy;
  cv::findContours(img, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
  std::vector<RotatedBoundingBox> boxes;
  for (std::size_t i = 0; i < contours.size(); i++) {
    cv::RotatedRect fit = cv::minAreaRect(contours[i]);
    if (!has_box_valid_size(fit)) continue;
    RotatedBoundingBox box = make_rotated_bounding_box(RotRect::from_cv(fit),
                                                       make_contour(contours[i]),
                                                       static_cast<int>(i));
    if (min_size != nullptr && (box.size.x < min_size->w || box.size.y < min_size->h)) continue;
    if (max_size != nullptr) {
      if (max_size->w > 0 && box.size.x > max_size->w) continue;
      if (max_size->h > 0 && box.size.y > max_size->h) continue;
    }
    boxes.push_back(std::move(box));
  }
  if (skip_merging) return boxes;
  if (thicken_boxes != nullptr) {
    std::vector<RotatedBoundingBox> thick;
    for (const auto& b : boxes) thick.push_back(b.make_box_thicker(*thicken_boxes));
    boxes = std::move(thick);
  }
  return get_box_for_whole_group(merge_overlaying_bounding_boxes(boxes));
}

RotatedBoundingBox create_rotated_bounding_box(const Contour& contour, int debug_id) {
  RotRect r = RotRect::from_cv(cv::minAreaRect(contour));
  return make_rotated_bounding_box(r, make_contour(contour), debug_id);
}

std::vector<BoundingEllipse> create_bounding_ellipses(const cv::Mat& img, bool skip_merging,
                                                      const SizeLimit* min_size,
                                                      const SizeLimit* max_size) {
  std::vector<Contour> contours;
  std::vector<cv::Vec4i> hierarchy;
  cv::findContours(img, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
  std::vector<BoundingEllipse> boxes;
  for (std::size_t i = 0; i < contours.size(); i++) {
    const int min_length_to_fit_ellipse = 5;
    if (contours[i].size() < static_cast<std::size_t>(min_length_to_fit_ellipse)) continue;
    cv::RotatedRect fit = cv::fitEllipse(contours[i]);
    if (!has_box_valid_size(fit)) continue;
    BoundingEllipse box =
        make_bounding_ellipse(RotRect::from_cv(fit), make_contour(contours[i]), static_cast<int>(i));
    if (min_size != nullptr && (box.size.x < min_size->w || box.size.y < min_size->h)) continue;
    if (max_size != nullptr && (box.size.x > max_size->w || box.size.y > max_size->h)) continue;
    boxes.push_back(std::move(box));
  }
  if (skip_merging) return boxes;
  return get_ellipse_for_whole_group(merge_overlaying_bounding_boxes(boxes));
}

}  // namespace homr
