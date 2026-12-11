#include "geom/staff_dewarping.h"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "geom/np_utils.h"

namespace homr {

namespace {
// numpy float32 運算（需以 -ffp-contract=off 編譯）
bool is_degenerate_triangle(const cv::Point2f t[3]) {
  float v1x = t[1].x - t[0].x, v1y = t[1].y - t[0].y;
  float v2x = t[2].x - t[0].x, v2y = t[2].y - t[0].y;
  float a = v1x * v2y;
  float b = v1y * v2x;
  float area = std::fabs(a - b) / 2.0f;
  return area < 1e-6f;
}

bool point_in_triangle_f32(float x, float y, const cv::Point2f t[3]) {
  float x0 = t[0].x, y0 = t[0].y, x1 = t[1].x, y1 = t[1].y, x2 = t[2].x, y2 = t[2].y;
  float d1 = (y1 - y2) * (x0 - x2);
  float d2 = (x2 - x1) * (y0 - y2);
  float denom = d1 + d2;
  if (std::fabs(denom) < 1e-10f) return false;
  float a1 = (y1 - y2) * (x - x2);
  float a2 = (x2 - x1) * (y - y2);
  float a = (a1 + a2) / denom;
  float b1 = (y2 - y0) * (x - x2);
  float b2 = (x0 - x2) * (y - y2);
  float b = (b1 + b2) / denom;
  float c = 1.0f - a;
  c = c - b;
  return a >= -1e-10f && b >= -1e-10f && c >= -1e-10f;
}

// staff_dewarping._is_point_in_triangle（point 為 Python float、triangle 為 float32 → 以 float32 計算）
bool is_point_in_triangle(cv::Point2d point, const cv::Point2f t[3]) {
  float px = static_cast<float>(point.x), py = static_cast<float>(point.y);
  auto cross = [&](const cv::Point2f& a, const cv::Point2f& b) {
    float l = (b.x - a.x) * (py - a.y);
    float r = (b.y - a.y) * (px - a.x);
    return static_cast<double>(l - r);
  };
  double d1 = cross(t[0], t[1]);
  double d2 = cross(t[1], t[2]);
  double d3 = cross(t[2], t[0]);
  bool has_negative = d1 < 0 || d2 < 0 || d3 < 0;
  bool has_positive = d1 > 0 || d2 > 0 || d3 > 0;
  return !(has_negative && has_positive);
}
}  // namespace

DelaunayTriangulation::DelaunayTriangulation(const std::vector<cv::Point2f>& pts) : points(pts) {
  std::size_t n = points.size();
  if (n < 3) throw std::runtime_error("Need at least 3 points for triangulation");
  cv::Rect rect = cv::boundingRect(points);
  rect = cv::Rect(rect.x - 10, rect.y - 10, rect.width + 20, rect.height + 20);
  cv::Subdiv2D subdiv(rect);
  for (const auto& p : points) subdiv.insert(cv::Point2f(p.x, p.y));
  std::vector<cv::Vec6f> triangle_list;
  subdiv.getTriangleList(triangle_list);
  auto find_point_index = [&](float px, float py) -> int {
    int min_idx = 0;
    float best = 0;
    for (std::size_t i = 0; i < points.size(); i++) {
      float dx = points[i].x - px;
      float dy = points[i].y - py;
      float sx = dx * dx;
      float sy = dy * dy;
      float s = sx + sy;
      float d = std::sqrt(s);
      if (i == 0 || d < best) {
        best = d;
        min_idx = static_cast<int>(i);
      }
    }
    if (best < 1e-3f) return min_idx;
    return -1;
  };
  for (const auto& t : triangle_list) {
    int i1 = find_point_index(t[0], t[1]);
    int i2 = find_point_index(t[2], t[3]);
    int i3 = find_point_index(t[4], t[5]);
    if (i1 >= 0 && i2 >= 0 && i3 >= 0) simplices.push_back({i1, i2, i3});
  }
}

int DelaunayTriangulation::find_simplex(cv::Point2f point) const {
  for (std::size_t j = 0; j < simplices.size(); j++) {
    cv::Point2f tri[3] = {points[simplices[j][0]], points[simplices[j][1]], points[simplices[j][2]]};
    if (point_in_triangle_f32(point.x, point.y, tri)) return static_cast<int>(j);
  }
  return -1;
}

void PiecewiseAffineTransform::estimate(const std::vector<cv::Point2f>& src, const std::vector<cv::Point2f>& dst) {
  src_points = src;
  dst_points = dst;
  triangulation = std::make_unique<DelaunayTriangulation>(src_points);
  affine_matrices.clear();
  for (const auto& s : triangulation->simplices) {
    cv::Point2f st[3] = {src_points[s[0]], src_points[s[1]], src_points[s[2]]};
    cv::Point2f dt[3] = {dst_points[s[0]], dst_points[s[1]], dst_points[s[2]]};
    if (is_degenerate_triangle(st) || is_degenerate_triangle(dt)) {
      affine_matrices.push_back(std::nullopt);
      continue;
    }
    try {
      affine_matrices.push_back(cv::getAffineTransform(st, dt));
    } catch (const cv::Exception&) {
      affine_matrices.push_back(std::nullopt);
    }
  }
}

cv::Point2d PiecewiseAffineTransform::transform_point(cv::Point2d point) const {
  if (!triangulation) return point;
  float fx = static_cast<float>(point.x), fy = static_cast<float>(point.y);
  int idx = triangulation->find_simplex(cv::Point2f(fx, fy));
  if (idx == -1 || idx >= static_cast<int>(affine_matrices.size())) return point;
  const auto& mat = affine_matrices[idx];
  if (!mat.has_value()) return point;
  const cv::Mat& m = *mat;
  double x = static_cast<double>(fx), y = static_cast<double>(fy);
  double rx = m.at<double>(0, 0) * x + m.at<double>(0, 1) * y + m.at<double>(0, 2) * 1.0;
  double ry = m.at<double>(1, 0) * x + m.at<double>(1, 1) * y + m.at<double>(1, 2) * 1.0;
  return {rx, ry};
}

cv::Point2d PiecewiseAffineTransform::inverse_transform_point(cv::Point2d point) const {
  if (!triangulation) return point;
  for (std::size_t j = 0; j < triangulation->simplices.size(); j++) {
    const auto& s = triangulation->simplices[j];
    const auto& mat = affine_matrices[j];
    cv::Point2f dt[3] = {dst_points[s[0]], dst_points[s[1]], dst_points[s[2]]};
    if (!mat.has_value() || !is_point_in_triangle(point, dt)) continue;
    cv::Mat inv;
    cv::invertAffineTransform(*mat, inv);
    double x = static_cast<float>(point.x), y = static_cast<float>(point.y);
    double rx = inv.at<double>(0, 0) * x + inv.at<double>(0, 1) * y + inv.at<double>(0, 2) * 1.0;
    double ry = inv.at<double>(1, 0) * x + inv.at<double>(1, 1) * y + inv.at<double>(1, 2) * 1.0;
    return {rx, ry};
  }
  return point;
}

cv::Mat PiecewiseAffineTransform::warp_image(const cv::Mat& image, int fill_color, int order) const {
  if (!triangulation) return image;
  int height = image.rows, width = image.cols;
  cv::Mat output(image.size(), image.type(), cv::Scalar::all(fill_color));
  for (std::size_t si = 0; si < triangulation->simplices.size(); si++) {
    if (!affine_matrices[si].has_value()) continue;
    const auto& s = triangulation->simplices[si];
    cv::Point2f st[3] = {src_points[s[0]], src_points[s[1]], src_points[s[2]]};
    cv::Point2f dt[3] = {dst_points[s[0]], dst_points[s[1]], dst_points[s[2]]};
    if (is_degenerate_triangle(st) || is_degenerate_triangle(dt)) continue;
    cv::Rect src_rect = cv::boundingRect(std::vector<cv::Point2f>(st, st + 3));
    cv::Rect dst_rect = cv::boundingRect(std::vector<cv::Point2f>(dt, dt + 3));
    if (src_rect.width <= 0 || src_rect.height <= 0 || dst_rect.width <= 0 || dst_rect.height <= 0) continue;
    cv::Point2f stc[3], dtc[3];
    for (int i = 0; i < 3; i++) {
      stc[i] = cv::Point2f(st[i].x - static_cast<float>(src_rect.x), st[i].y - static_cast<float>(src_rect.y));
      dtc[i] = cv::Point2f(dt[i].x - static_cast<float>(dst_rect.x), dt[i].y - static_cast<float>(dst_rect.y));
    }
    if (is_degenerate_triangle(stc) || is_degenerate_triangle(dtc)) continue;
    cv::Mat warp_mat;
    try {
      warp_mat = cv::getAffineTransform(stc, dtc);
    } catch (const cv::Exception&) {
      continue;
    }
    long ys, ye, xs, xe;
    np_slice(src_rect.y, static_cast<long>(src_rect.y) + src_rect.height, image.rows, ys, ye);
    np_slice(src_rect.x, static_cast<long>(src_rect.x) + src_rect.width, image.cols, xs, xe);
    if (ye - ys <= 0 || xe - xs <= 0) continue;
    cv::Mat src_cropped =
        image(cv::Rect(static_cast<int>(xs), static_cast<int>(ys), static_cast<int>(xe - xs), static_cast<int>(ye - ys)))
            .clone();
    int interpolation = order == 0 ? cv::INTER_NEAREST : cv::INTER_LINEAR;
    cv::Mat dst_cropped;
    cv::warpAffine(src_cropped, dst_cropped, warp_mat, cv::Size(dst_rect.width, dst_rect.height), interpolation,
                   cv::BORDER_CONSTANT, cv::Scalar::all(fill_color));
    cv::Mat mask = cv::Mat::zeros(dst_rect.height, dst_rect.width, CV_8U);
    std::vector<cv::Point> tri_i;
    for (int i = 0; i < 3; i++) tri_i.emplace_back(static_cast<int>(dtc[i].x), static_cast<int>(dtc[i].y));
    cv::fillConvexPoly(mask, tri_i, cv::Scalar(255));
    int y1 = dst_rect.y, y2 = dst_rect.y + dst_rect.height;
    int x1 = dst_rect.x, x2 = dst_rect.x + dst_rect.width;
    int y1c = std::max(0, y1), y2c = std::min(height, y2);
    int x1c = std::max(0, x1), x2c = std::min(width, x2);
    if (y2c <= y1c || x2c <= x1c) continue;
    int dy1 = y1c - y1, dx1 = x1c - x1;
    int cn = image.channels();
    for (int yy = 0; yy < y2c - y1c; yy++) {
      const uchar* mrow = mask.ptr<uchar>(dy1 + yy);
      const uchar* srow = dst_cropped.ptr<uchar>(dy1 + yy);
      uchar* orow = output.ptr<uchar>(y1c + yy);
      for (int xx = 0; xx < x2c - x1c; xx++) {
        if (mrow[dx1 + xx] > 0) {
          for (int c = 0; c < cn; c++) orow[(x1c + xx) * cn + c] = srow[(dx1 + xx) * cn + c];
        }
      }
    }
  }
  return output;
}

cv::Mat StaffDewarping::dewarp(const cv::Mat& image, int fill_color, int order) const {
  if (!tform) return image;
  return tform->warp_image(image, fill_color, order);
}

cv::Point2d StaffDewarping::dewarp_point(cv::Point2d p) const {
  if (!tform) return p;
  return tform->transform_point(p);
}

cv::Point2d StaffDewarping::undewarp_point(cv::Point2d p) const {
  if (!tform) return p;
  return tform->inverse_transform_point(p);
}

namespace {
bool is_point_on_image(cv::Point pts, const cv::Mat& image) {
  int height = image.rows, width = image.cols;
  const int margin = 10;
  if (pts.x < margin || pts.x > width - margin || pts.y < margin || pts.y > height - margin) return false;
  return true;
}
}  // namespace

void calculate_span_and_optimal_points(const Staff& staff, const cv::Mat& image, PointLines& span_points,
                                       PointLines& optimal_points) {
  span_points.clear();
  optimal_points.clear();
  bool has_first = false;
  double first_y_offset = 0;
  const int number_of_y_intervals = 6;
  int step = static_cast<int>(static_cast<double>(image.rows) / number_of_y_intervals);
  if (step == 0) return;
  for (int y = 2; y < image.rows - 2; y += step) {
    std::vector<cv::Point> line_points;
    for (int x = 2; x < image.cols; x += 80) {
      const StaffPoint* yv = staff.get_at(x);
      if (yv != nullptr) {
        double y_offset = yv->y[2];
        long y_delta;
        // `if not first_y_offset`：None 或 0.0 都視為未設定
        if (!has_first || first_y_offset == 0.0) {
          first_y_offset = y_offset;
          has_first = true;
          y_delta = 0;
        } else {
          y_delta = static_cast<long>(y_offset - first_y_offset);
        }
        cv::Point point(x, static_cast<int>(y + y_delta));
        if (is_point_on_image(point, image)) line_points.push_back(point);
      }
    }
    const std::size_t minimum_number_of_points = 2;
    if (line_points.size() > minimum_number_of_points) {
      long sum = 0;
      for (const auto& p : line_points) sum += p.y;
      double average_y = static_cast<double>(sum) / static_cast<double>(line_points.size());
      span_points.push_back(line_points);
      std::vector<cv::Point> opt;
      for (const auto& p : line_points) opt.emplace_back(p.x, static_cast<int>(average_y));
      optimal_points.push_back(opt);
    }
  }
}

StaffDewarping calculate_dewarp_transformation(const cv::Mat& image, PointLines source, PointLines destination) {
  auto add_first_and_last = [&](PointLines& lines) {
    for (auto& line : lines) {
      line.insert(line.begin(), cv::Point(0, line.front().y));
      line.push_back(cv::Point(image.cols, line.back().y));
    }
  };
  auto add_edges = [&](PointLines& lines) {
    lines.insert(lines.begin(), std::vector<cv::Point>{cv::Point(0, 0), cv::Point(image.cols, 0)});
    lines.push_back(std::vector<cv::Point>{cv::Point(0, image.rows), cv::Point(image.cols, image.rows)});
  };
  add_first_and_last(source);
  add_first_and_last(destination);
  add_edges(source);
  add_edges(destination);
  std::vector<cv::Point2f> src, dst;
  for (const auto& l : source)
    for (const auto& p : l) src.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
  for (const auto& l : destination)
    for (const auto& p : l) dst.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
  auto tform = std::make_shared<PiecewiseAffineTransform>();
  tform->estimate(src, dst);
  return StaffDewarping(tform);
}

StaffDewarping dewarp_staff_image(const cv::Mat& image, const Staff& staff, int /*index*/) {
  try {
    PointLines span, optimal;
    calculate_span_and_optimal_points(staff, image, span, optimal);
    return calculate_dewarp_transformation(image, span, optimal);
  } catch (const std::exception&) {
    return StaffDewarping(nullptr);
  }
}

}  // namespace homr
