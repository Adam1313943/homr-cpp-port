// 【拍譜成聲擴充，homr 原版沒有】大譜表補救，說明見 grand_staff_rescue.h。
#include "geom/grand_staff_rescue.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "geom/np_utils.h"

namespace homr {

namespace {

namespace sr = staff_relations;

// 左側連接物（0.7.1 的大括號分數）至少要這麼高才算數
constexpr double min_brace_score = 0.3;

// ---- 大括號候選：沿用 homr 0.7.1 brace_dot_detection 的做法（1.0.0 已刪除）----

cv::Mat prepare_brace_dot_image(const cv::Mat& symbols, const cv::Mat& staff) {
  cv::Mat brace_dot;
  cv::subtract(symbols, staff, brace_dot);
  cv::Mat out;
  cv::erode(brace_dot, out, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(1, 5)));
  cv::Mat res;
  cv::dilate(out, res, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 35)));
  return res;
}

// 0.7.1 trim_symbol_to_core_span：只保留寬度 ≥ 最寬列 50% 的垂直範圍
RotatedBoundingBox trim_symbol_to_core_span(const RotatedBoundingBox& symbol) {
  cv::Rect r = cv::boundingRect(*symbol.contours);
  const int x = r.x, y = r.y, w = r.width, h = r.height;
  if (h <= 0 || w <= 0) return symbol;
  cv::Mat mask = cv::Mat::zeros(h, w, CV_8U);
  std::vector<std::vector<cv::Point>> cs(1);
  for (const auto& p : *symbol.contours) cs[0].emplace_back(p.x - x, p.y - y);
  cv::drawContours(mask, cs, -1, cv::Scalar(255), cv::FILLED);
  std::vector<long> row_widths(h, 0);
  long max_width = 0;
  for (int yy = 0; yy < h; yy++) {
    row_widths[yy] = cv::countNonZero(mask.row(yy));
    max_width = std::max(max_width, row_widths[yy]);
  }
  if (max_width == 0) return symbol;
  long core_min = -1, core_max = -1;
  for (int yy = 0; yy < h; yy++) {
    if (static_cast<double>(row_widths[yy]) >= static_cast<double>(max_width) * 0.5) {
      if (core_min < 0) core_min = yy;
      core_max = yy;
    }
  }
  if (core_min < 0) return symbol;
  const long core_min_y = y + core_min, core_max_y = y + core_max + 1;
  if (core_max_y - core_min_y <= 0) return symbol;
  RotRect nb{symbol.center.x, static_cast<double>(core_min_y + core_max_y) / 2, symbol.size.x,
             static_cast<double>(core_max_y - core_min_y), symbol.angle};
  return make_rotated_bounding_box(nb, symbol.contours, symbol.debug_id);
}

std::vector<RotatedBoundingBox> brace_candidates(const InputPredictions& predictions, double unit) {
  cv::Mat img = prepare_brace_dot_image(predictions.symbols, predictions.staff);
  SizeLimit max_size{100, -1};
  std::vector<RotatedBoundingBox> out;
  for (const auto& s : create_rotated_bounding_boxes(img, true, nullptr, &max_size)) {
    auto t = trim_symbol_to_core_span(s);
    // 0.7.1 filter_for_tall_elements（以全頁單位大小近似）
    if (t.size.y > 4 * unit && t.size.x < 3 * unit && t.size.x >= 5) out.push_back(t);
  }
  return out;
}

// 0.7.1 MultiStaff.score_brace_with_staff_pair
double score_brace(const RotatedBoundingBox& symbol, const Staff& upper, const Staff& lower, const Staff* above,
                   const Staff* below) {
  const double unit = (upper.average_unit_size + lower.average_unit_size) / 2;
  const double x_threshold = 5 * unit;
  const double y_overlap_threshold = 0.5 * symbol.size.y;
  const double min_y = symbol.center.y - symbol.size.y / 2, max_y = symbol.center.y + symbol.size.y / 2;
  if (above != nullptr && min_y < (above->max_y + upper.min_y) / 2) return 0;
  if (below != nullptr && max_y > (lower.max_y + below->min_y) / 2) return 0;
  const double x = symbol.center.x;
  const double x_distance = std::min(std::abs(upper.min_x - x), std::abs(lower.min_x - x));
  const double y_overlap = std::min(max_y, lower.max_y) - std::max(min_y, upper.min_y);
  if (!(x_distance < x_threshold && y_overlap > y_overlap_threshold && y_overlap > x_distance)) return 0;
  const double uni = std::max(max_y, lower.max_y) - std::min(min_y, upper.min_y);
  const double iou = uni > 0 ? y_overlap / uni : 0.0;
  return iou - x_distance / x_threshold;
}

// 譜號種類（只看幾何）：在譜表左端找 clefs_keys 遮罩裡最左邊的高物件。
// 高音譜號比五線高、上下都超出；低音譜號在上半部、不到底線。
enum class ClefKind { Unknown, Treble, Bass };
const char* clef_name(ClefKind k) { return k == ClefKind::Treble ? "G" : k == ClefKind::Bass ? "F" : "?"; }

struct ClefInfo {
  ClefKind kind = ClefKind::Unknown;
  double top = 0, bottom = 0, x = 0;  // 相對頂線／底線（unit，向下為正）、相對譜表左端
};

ClefInfo clef_of(const Staff& staff, const cv::Mat& clefs_keys) {
  ClefInfo info;
  const StaffPoint& first = staff.grid.front();
  const double unit = staff.average_unit_size;
  const int x0 = std::max(0, static_cast<int>(staff.min_x - 2 * unit));
  const int x1 = std::min(clefs_keys.cols, static_cast<int>(staff.min_x + 8 * unit));
  const int y0 = std::max(0, static_cast<int>(first.y.front() - 5 * unit));
  const int y1 = std::min(clefs_keys.rows, static_cast<int>(first.y.back() + 5 * unit));
  if (x1 <= x0 || y1 <= y0) return info;
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(clefs_keys(cv::Rect(x0, y0, x1 - x0, y1 - y0)), labels, stats,
                                                 centroids, 8);
  int best = -1;
  for (int c = 1; c < n; c++) {
    const int h = stats.at<int>(c, cv::CC_STAT_HEIGHT);
    if (h < 2.5 * unit) continue;  // 調號、雜點
    if (best < 0 || stats.at<int>(c, cv::CC_STAT_LEFT) < stats.at<int>(best, cv::CC_STAT_LEFT)) best = c;
  }
  if (best < 0) return info;
  const double cx = x0 + stats.at<int>(best, cv::CC_STAT_LEFT) + stats.at<int>(best, cv::CC_STAT_WIDTH) / 2.0;
  const StaffPoint* p = staff.get_at(cx);
  const double u = (p->y.back() - p->y.front()) / static_cast<double>(p->y.size() - 1);
  const double top = y0 + stats.at<int>(best, cv::CC_STAT_TOP);
  const double bottom = top + stats.at<int>(best, cv::CC_STAT_HEIGHT);
  info.top = (top - p->y.front()) / u;
  info.bottom = (bottom - p->y.back()) / u;
  info.x = (cx - staff.min_x) / u;
  if (info.top < -0.7 && info.bottom > 0.7) info.kind = ClefKind::Treble;
  else if (info.top > -0.7 && info.bottom < -0.7 && info.top < 0.7) info.kind = ClefKind::Bass;
  return info;
}

struct PairEvidence {
  double brace = 0;                  // 左側連接物（大括號或系統起始線）的最佳分數（0.7.1 算法）
  double brace_w = 0, brace_dx = 0;  // 該物件的寬度、在譜表左端左方多遠（unit，除錯用）
  ClefInfo cu, cl;                   // 上、下行的譜號
};

PairEvidence evidence(const Staff& upper, const Staff& lower, const Staff* above, const Staff* below,
                      const std::vector<RotatedBoundingBox>& braces, const cv::Mat& clefs_keys) {
  PairEvidence e;
  e.cu = clef_of(upper, clefs_keys);
  e.cl = clef_of(lower, clefs_keys);
  const double unit = (upper.average_unit_size + lower.average_unit_size) / 2;
  for (const auto& b : braces) {
    const double s = score_brace(b, upper, lower, above, below);
    if (s > e.brace) {
      e.brace = s;
      e.brace_w = b.size.x / unit;
      e.brace_dx = (std::min(upper.min_x, lower.min_x) - b.center.x) / unit;
    }
  }
  return e;
}

}  // namespace

std::vector<int> rescue_grand_staffs(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs,
                                     const std::vector<sr::Pair>& pairs, const sr::Probabilities& probabilities) {
  std::vector<int> rescued;
  const bool debug = std::getenv("HOMR_GRAND_DEBUG") != nullptr;
  // 模型已選的大譜表佔用的譜表
  std::vector<bool> used(staffs.size(), false);
  for (int k : sr::_select_grand_staffs(pairs, probabilities)) {
    used[pairs[k].first] = true;
    used[pairs[k].second] = true;
  }
  // 模型的系統分組（與 group_staffs 相同：separate < 0.5 就併在一起），算每個系統有幾行
  std::vector<int> system_of(staffs.size());
  for (std::size_t i = 0; i < system_of.size(); i++) system_of[i] = static_cast<int>(i);
  auto find = [&](int i) {
    while (system_of[i] != i) i = system_of[i];
    return i;
  };
  for (std::size_t k = 0; k < pairs.size(); k++)
    if (probabilities[k][sr::SEPARATE] < 0.5) system_of[find(pairs[k].second)] = find(pairs[k].first);
  std::vector<int> system_size(staffs.size(), 0);
  for (std::size_t i = 0; i < staffs.size(); i++) system_size[find(static_cast<int>(i))]++;
  // 候選：模型判成同一系統、沒選成大譜表，而且這個系統只有這兩行
  // （三行以上的系統，例如人聲＋鋼琴、合奏，一律不動）
  std::vector<int> candidates;
  for (std::size_t k = 0; k < pairs.size(); k++) {
    const auto& p = probabilities[k];
    if (p[sr::SEPARATE] < 0.5 && !used[pairs[k].first] && !used[pairs[k].second] &&
        system_size[find(pairs[k].first)] == 2)
      candidates.push_back(static_cast<int>(k));
  }
  if (candidates.empty() && !debug) return rescued;

  std::vector<double> units;
  for (const auto& s : staffs) units.push_back(s->average_unit_size);
  const auto braces = brace_candidates(predictions, np::median(units));
  if (const char* path = std::getenv("HOMR_GRAND_DEBUG_IMG")) {
    cv::Mat img;
    cv::cvtColor(predictions.preprocessed, img, cv::COLOR_GRAY2BGR);
    for (const auto& s : staffs)
      cv::rectangle(img, cv::Point(int(s->min_x), int(s->min_y)), cv::Point(int(s->max_x), int(s->max_y)),
                    cv::Scalar(255, 0, 0), 2);
    for (const auto& b : braces) {
      cv::Point2f pts[4];
      b.box.to_cv().points(pts);
      for (int q = 0; q < 4; q++) cv::line(img, pts[q], pts[(q + 1) % 4], cv::Scalar(0, 0, 255), 2);
    }
    cv::imwrite(path, img);
  }

  // 每個候選配對的證據；strong＝有左側連接物且上 G 下 F
  std::vector<PairEvidence> ev(pairs.size());
  std::vector<int> strong, weak;
  for (std::size_t k = 0; k < pairs.size(); k++) {
    const auto [i, j] = pairs[k];
    const Staff* above = nullptr;
    const Staff* below = nullptr;
    for (const auto& q : pairs) {
      if (q.second == i) above = staffs[q.first].get();
      if (q.first == j) below = staffs[q.second].get();
    }
    const bool candidate = std::find(candidates.begin(), candidates.end(), static_cast<int>(k)) != candidates.end();
    if (!candidate && !debug) continue;
    ev[k] = evidence(*staffs[i], *staffs[j], above, below, braces, predictions.clefs_keys);
    const auto& e = ev[k];
    if (candidate && e.brace > min_brace_score) {
      if (e.cu.kind == ClefKind::Treble && e.cl.kind == ClefKind::Bass)
        strong.push_back(static_cast<int>(k));
      else
        weak.push_back(static_cast<int>(k));
    }
    if (debug) {
      const auto& p = probabilities[k];
      std::cerr << "GRAND " << i << "-" << j << " p=" << p[0] << "/" << p[1] << "/" << p[2] << " cand=" << candidate
                << " brace=" << e.brace << " bw=" << e.brace_w << " bdx=" << e.brace_dx
                << " clef=" << clef_name(e.cu.kind) << "(" << e.cu.top << "," << e.cu.bottom << "," << e.cu.x << ")/"
                << clef_name(e.cl.kind) << "(" << e.cl.top << "," << e.cl.bottom << "," << e.cl.x << ")"
                << " y=" << staffs[i]->min_y << "\n";
    }
  }
  // 先選 strong；同一頁至少有一個 strong 時，其餘有左側連接物的候選（例如雙手都用高音譜號的那一行、
  // 譜號被裁掉的最後一行）也一併補成大譜表。每個譜表最多屬於一個大譜表，分數高的優先。
  auto by_brace = [&](int a, int b) { return ev[a].brace > ev[b].brace; };
  std::stable_sort(strong.begin(), strong.end(), by_brace);
  std::stable_sort(weak.begin(), weak.end(), by_brace);
  auto take = [&](const std::vector<int>& list) {
    for (int k : list) {
      if (used[pairs[k].first] || used[pairs[k].second]) continue;
      used[pairs[k].first] = used[pairs[k].second] = true;
      rescued.push_back(k);
    }
  };
  take(strong);
  if (!rescued.empty()) take(weak);
  if (debug) {
    std::cerr << "GRAND rescued";
    for (int k : rescued) std::cerr << " " << pairs[k].first << "-" << pairs[k].second;
    std::cerr << "\n";
  }
  return rescued;
}

}  // namespace homr
