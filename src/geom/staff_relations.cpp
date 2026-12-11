#include "geom/staff_relations.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>
#include <set>
#include <stdexcept>

#include "common/onnx.h"
#include "geom/np_utils.h"

namespace homr::staff_relations {

const char* const CLASSES[3] = {"separate", "same system", "grand staff"};

std::string model_path() { return models_dir() + "/staff_relations.onnx"; }
std::string horizontal_model_path() { return models_dir() + "/staff_pieces.onnx"; }

// ---------------- numpy 輔助 ----------------

// numpy compiled_base.c 的 binary_search_with_guess（xp 不一定遞增，所以要照原樣走訪）
static long binary_search_with_guess(double key, const double* arr, long len, long guess) {
  const long LIKELY_IN_CACHE_SIZE = 8;
  long imin = 0;
  long imax = len;
  if (key > arr[len - 1]) return len;
  if (key < arr[0]) return -1;
  if (len <= 4) {
    long i;
    for (i = 1; i < len && key >= arr[i]; ++i) {
    }
    return i - 1;
  }
  if (guess > len - 3) guess = len - 3;
  if (guess < 1) guess = 1;
  if (key < arr[guess]) {
    if (key < arr[guess - 1]) {
      imax = guess - 1;
      if (guess > LIKELY_IN_CACHE_SIZE && key >= arr[guess - LIKELY_IN_CACHE_SIZE]) imin = guess - LIKELY_IN_CACHE_SIZE;
    } else {
      return guess - 1;
    }
  } else {
    if (key < arr[guess + 1]) return guess;
    if (key < arr[guess + 2]) return guess + 1;
    imin = guess + 2;
    if (guess < len - LIKELY_IN_CACHE_SIZE - 1 && key < arr[guess + LIKELY_IN_CACHE_SIZE])
      imax = guess + LIKELY_IN_CACHE_SIZE;
  }
  while (imin < imax) {
    const long imid = imin + ((imax - imin) >> 1);
    if (key >= arr[imid]) {
      imin = imid + 1;
    } else {
      imax = imid;
    }
  }
  return imin - 1;
}

// numpy arr_interp（compiled_base.c）的逐行對照
std::vector<double> np_interp(const std::vector<double>& x, const std::vector<double>& xp,
                              const std::vector<double>& fp) {
  const long n = static_cast<long>(xp.size());
  if (n == 0) throw std::runtime_error("array of sample points is empty");
  std::vector<double> r(x.size());
  const double lval = fp.front(), rval = fp.back();
  if (n == 1) {
    for (std::size_t i = 0; i < x.size(); i++)
      r[i] = x[i] < xp[0] ? lval : (x[i] > xp[0] ? rval : fp[0]);
    return r;
  }
  long j = 0;
  for (std::size_t i = 0; i < x.size(); i++) {
    const double xv = x[i];
    if (std::isnan(xv)) {
      r[i] = xv;
      continue;
    }
    j = binary_search_with_guess(xv, xp.data(), n, j);
    if (j == -1) {
      r[i] = lval;
    } else if (j == n) {
      r[i] = rval;
    } else if (j == n - 1) {
      r[i] = fp[j];
    } else if (xp[j] == xv) {
      r[i] = fp[j];
    } else {
      const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
      // numpy（arm64 clang 編譯）在這裡會融合成 FMA，已用精確分數實驗確認
      double v = std::fma(slope, xv - xp[j], fp[j]);
      if (std::isnan(v)) {
        v = std::fma(slope, xv - xp[j + 1], fp[j + 1]);
        if (std::isnan(v) && fp[j] == fp[j + 1]) v = fp[j];
      }
      r[i] = v;
    }
  }
  return r;
}

std::vector<double> _line_at(const Staff& staff, int line, const std::vector<double>& x) {
  std::vector<double> xs, ys;
  for (const auto& p : staff.grid) {
    xs.push_back(p.x);
    const int n = static_cast<int>(p.y.size());
    ys.push_back(p.y.at(line < 0 ? n + line : line));
  }
  return np_interp(x, xs, ys);
}

// ---------------- 頁面通道 ----------------

Page page_channels(const InputPredictions& predictions, double unit_size) {
  Page page;
  page.scale = std::min(1.0, pixels_per_unit / unit_size);
  cv::Mat gray = predictions.preprocessed;
  if (gray.channels() == 3) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
  cv::Mat inv;
  cv::subtract(cv::Scalar(255), gray, inv);  // 255 - gray（uint8）
  // mask 是 0/1 的 uint8，numpy 的 *255 在 uint8 內不會溢位
  std::vector<cv::Mat> layers = {inv, predictions.staff * 255, predictions.symbols * 255,
                                 predictions.stems_rest * 255, predictions.clefs_keys * 255};
  const cv::Size size(std::max(1L, py_round_int(gray.cols * page.scale)),
                      std::max(1L, py_round_int(gray.rows * page.scale)));
  std::vector<cv::Mat> floats;
  for (const auto& layer : layers) {
    cv::Mat scaled;
    cv::resize(layer, scaled, size, 0, 0, cv::INTER_AREA);
    page.layers_u8.push_back(scaled);
    // .astype(np.float32) / 255：float32 除法
    cv::Mat f(scaled.size(), CV_32FC1);
    for (int r = 0; r < scaled.rows; r++) {
      const uchar* s = scaled.ptr<uchar>(r);
      float* d = f.ptr<float>(r);
      for (int c = 0; c < scaled.cols; c++) d[c] = static_cast<float>(s[c]) / 255.0f;
    }
    floats.push_back(f);
  }
  cv::merge(std::vector<cv::Mat>(floats.begin(), floats.begin() + 4), page.first4);
  page.last1 = floats[4];
  return page;
}

std::vector<float> _remap(const Page& page, const std::vector<double>& map_x,
                          const std::vector<double>& map_y, int rows, int cols) {
  cv::Mat mx(rows, cols, CV_32FC1), my(rows, cols, CV_32FC1);
  for (int r = 0; r < rows; r++) {
    float* px = mx.ptr<float>(r);
    float* py = my.ptr<float>(r);
    for (int c = 0; c < cols; c++) {
      px[c] = static_cast<float>(map_x[static_cast<std::size_t>(r) * cols + c]);
      py[c] = static_cast<float>(map_y[static_cast<std::size_t>(r) * cols + c]);
    }
  }
  cv::Mat a, b;
  cv::remap(page.first4, a, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0, 0));
  cv::remap(page.last1, b, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
  std::vector<float> out(static_cast<std::size_t>(channels) * rows * cols);
  const std::size_t plane = static_cast<std::size_t>(rows) * cols;
  for (int r = 0; r < rows; r++) {
    const cv::Vec4f* pa = a.ptr<cv::Vec4f>(r);
    const float* pb = b.ptr<float>(r);
    for (int c = 0; c < cols; c++) {
      const std::size_t k = static_cast<std::size_t>(r) * cols + c;
      for (int ch = 0; ch < 4; ch++) out[ch * plane + k] = pa[c][ch];
      out[4 * plane + k] = pb[c];
    }
  }
  return out;
}

// 依錨點列內插出每一列的 y：rows[start:end] = a + share * (b - a)
static void fill_rows(std::vector<double>& rows, std::size_t ncols, const std::vector<int>& anchor_rows,
                      const std::vector<std::vector<double>>& anchor_ys) {
  for (std::size_t i = 0; i + 1 < anchor_rows.size(); i++) {
    const int start = anchor_rows[i], end = anchor_rows[i + 1];
    for (int r = start; r < end; r++) {
      const double share = static_cast<double>(r - start) / static_cast<double>(end - start);
      for (std::size_t c = 0; c < ncols; c++) {
        const double a = anchor_ys[i][c], b = anchor_ys[i + 1][c];
        rows[static_cast<std::size_t>(r) * ncols + c] = a + share * (b - a);
      }
    }
  }
}

std::vector<double> _rows(const Staff& upper, const Staff& lower, const std::vector<double>& x) {
  const double unit = (upper.average_unit_size + lower.average_unit_size) / 2;
  auto upper_top = _line_at(upper, 0, x), upper_bottom = _line_at(upper, -1, x);
  auto lower_top = _line_at(lower, 0, x), lower_bottom = _line_at(lower, -1, x);
  const std::vector<int> anchor_rows = {0,
                                        outer_rows,
                                        outer_rows + staff_rows,
                                        outer_rows + staff_rows + gap_rows,
                                        outer_rows + 2 * staff_rows + gap_rows,
                                        2 * outer_rows + 2 * staff_rows + gap_rows};
  std::vector<double> first(x.size()), last(x.size());
  for (std::size_t c = 0; c < x.size(); c++) {
    first[c] = upper_top[c] - 3 * unit;
    last[c] = lower_bottom[c] + 3 * unit;
  }
  std::vector<std::vector<double>> anchor_ys = {first, upper_top, upper_bottom, lower_top, lower_bottom, last};
  std::vector<double> rows(static_cast<std::size_t>(crop_height) * x.size());
  fill_rows(rows, x.size(), anchor_rows, anchor_ys);
  return rows;
}

// map_x = broadcast(x) * scale、map_y = rows * scale，再 remap
static std::vector<float> remap_rows(const Page& page, const std::vector<double>& x,
                                     const std::vector<double>& rows, int height) {
  const int width = static_cast<int>(x.size());
  std::vector<double> map_x(rows.size()), map_y(rows.size());
  for (int r = 0; r < height; r++)
    for (int c = 0; c < width; c++) {
      const std::size_t k = static_cast<std::size_t>(r) * width + c;
      map_x[k] = x[c] * page.scale;
      map_y[k] = rows[k] * page.scale;
    }
  return _remap(page, map_x, map_y, height, width);
}

std::vector<float> pair_crop(const Page& page, const Staff& upper, const Staff& lower) {
  const double unit = (upper.average_unit_size + lower.average_unit_size) / 2;
  const double left = std::min(upper.min_x, lower.min_x);
  std::vector<double> x(crop_width);
  for (int k = 0; k < crop_width; k++)
    x[k] = left + (static_cast<double>(k) / pixels_per_unit - margin_units) * unit;
  auto rows = _rows(upper, lower, x);
  return remap_rows(page, x, rows, crop_height);
}

bool overlaps_horizontally(const Staff& upper, const Staff& lower) {
  const double overlap = std::min(upper.max_x, lower.max_x) - std::max(upper.min_x, lower.min_x);
  return overlap > 0.3 * std::min(upper.max_x - upper.min_x, lower.max_x - lower.min_x);
}

static std::vector<int> order_by_min_y(const std::vector<StaffPtr>& staffs) {
  std::vector<int> order(staffs.size());
  for (std::size_t i = 0; i < order.size(); i++) order[i] = static_cast<int>(i);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return staffs[a]->min_y < staffs[b]->min_y; });
  return order;
}

std::vector<Pair> vertical_pairs(const std::vector<StaffPtr>& staffs) {
  const auto order = order_by_min_y(staffs);
  std::vector<Pair> pairs;
  for (std::size_t position = 0; position < order.size(); position++) {
    const int i = order[position];
    int best = -1;
    for (std::size_t q = position + 1; q < order.size(); q++) {
      const int j = order[q];
      if (overlaps_horizontally(*staffs[i], *staffs[j]) && staffs[j]->min_y > staffs[i]->min_y) {
        // min(below, key=min_y)：第一個最小者
        if (best < 0 || staffs[j]->min_y < staffs[best]->min_y) best = j;
      }
    }
    if (best >= 0) pairs.emplace_back(i, best);
  }
  return pairs;
}

static double median_unit(const std::vector<StaffPtr>& staffs) {
  std::vector<double> u;
  for (const auto& s : staffs) u.push_back(s->average_unit_size);
  return np::median(u);
}

PageInputs page_inputs(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs) {
  PageInputs r;
  r.pairs = vertical_pairs(staffs);
  if (r.pairs.empty()) return r;
  r.unit_size = median_unit(staffs);
  r.page = std::make_shared<Page>(page_channels(predictions, r.unit_size));
  for (const auto& [i, j] : r.pairs) {
    auto c = pair_crop(*r.page, *staffs[i], *staffs[j]);
    r.crops.insert(r.crops.end(), c.begin(), c.end());
  }
  return r;
}

// ---------------- 模型 ----------------

StaffRelationModel::StaffRelationModel(const std::string& path) : session_(make_session(path)) {}

Probabilities StaffRelationModel::predict(const std::vector<float>& crops, int n, int height, int width,
                                          const std::vector<float>* feats) {
  Probabilities result;
  if (n == 0) return result;
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<Ort::Value> inputs;
  std::vector<const char*> names = {"crop"};
  const int64_t crop_shape[4] = {n, channels, height, width};
  inputs.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(crops.data()), crops.size(),
                                                   crop_shape, 4));
  const int64_t feat_shape[2] = {n, horizontal_features};
  if (feats != nullptr) {
    names.push_back("features");
    inputs.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(feats->data()), feats->size(),
                                                     feat_shape, 2));
  }
  Ort::AllocatorWithDefaultOptions alloc;
  auto out_name = session_->GetOutputNameAllocated(0, alloc);
  const char* out_names[1] = {out_name.get()};
  auto outputs = session_->Run(Ort::RunOptions{nullptr}, names.data(), inputs.data(), inputs.size(), out_names, 1);
  const auto shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
  const int classes = static_cast<int>(shape[1]);
  const float* logits = outputs[0].GetTensorData<float>();
  // softmax（float32）：exp(logits - max) / sum
  for (int b = 0; b < n; b++) {
    const float* l = logits + static_cast<std::size_t>(b) * classes;
    float mx = l[0];
    for (int k = 1; k < classes; k++) mx = std::max(mx, l[k]);
    std::vector<float> e(classes);
    float sum = 0.0f;
    for (int k = 0; k < classes; k++) {
      e[k] = std::exp(l[k] - mx);
      sum += e[k];
    }
    for (int k = 0; k < classes; k++) e[k] = e[k] / sum;
    result.push_back(e);
  }
  return result;
}

StaffRelationModel& get_model(const std::string& path) {
  static std::map<std::string, std::unique_ptr<StaffRelationModel>> models;
  auto it = models.find(path);
  if (it == models.end()) it = models.emplace(path, std::make_unique<StaffRelationModel>(path)).first;
  return *it->second;
}

// ---------------- 分組 ----------------

static float max_of(const std::vector<float>& p) { return *std::max_element(p.begin(), p.end()); }

std::vector<int> _select_grand_staffs(const std::vector<Pair>& pairs, const Probabilities& probabilities) {
  std::vector<int> candidates;
  for (std::size_t k = 0; k < probabilities.size(); k++) {
    const auto& p = probabilities[k];
    if (p[GRAND_STAFF] == max_of(p) && p[SEPARATE] < 0.5) candidates.push_back(static_cast<int>(k));
  }
  std::stable_sort(candidates.begin(), candidates.end(), [&](int a, int b) {
    return -probabilities[a][GRAND_STAFF] < -probabilities[b][GRAND_STAFF];
  });
  std::set<int> used;
  std::vector<int> selected;
  for (int k : candidates) {
    if (used.count(pairs[k].first) || used.count(pairs[k].second)) continue;
    used.insert(pairs[k].first);
    used.insert(pairs[k].second);
    selected.push_back(k);
  }
  return selected;
}

StaffPtr _merge_grand_staff(const StaffPtr& upper, const StaffPtr& lower) {
  std::set<long> a, b;
  for (const auto& p : upper->grid) a.insert(py_round_int(p.x));
  for (const auto& p : lower->grid) b.insert(py_round_int(p.x));
  std::size_t common = 0;
  for (long v : a)
    if (b.count(v)) common++;
  if (common >= 2) return upper->merge(*lower);
  std::vector<StaffPoint> points;
  for (const auto& p : upper->grid)
    if (lower->min_x <= p.x && p.x <= lower->max_x) points.push_back(p);
  if (points.empty()) return upper;
  std::vector<double> x;
  for (const auto& p : points) x.push_back(p.x);
  const int nlines = static_cast<int>(lower->grid[0].y.size());
  std::vector<std::vector<double>> lines;
  for (int line = 0; line < nlines; line++) lines.push_back(_line_at(*lower, line, x));
  std::vector<StaffPoint> rg;
  for (std::size_t k = 0; k < points.size(); k++) {
    std::vector<double> ys;
    for (int line = 0; line < nlines; line++) ys.push_back(lines[line][k]);
    rg.emplace_back(points[k].x, ys, points[k].angle);
  }
  Staff resampled(rg);
  resampled.symbols = lower->symbols;
  Staff cut(points);
  cut.symbols = upper->symbols;
  return cut.merge(resampled);
}

std::vector<MultiStaff> group_staffs(const std::vector<StaffPtr>& staffs, const std::vector<Pair>& pairs,
                                     const Probabilities& probabilities, const std::vector<int>& extra_grand) {
  if (pairs.size() != probabilities.size()) throw std::runtime_error("zip() arguments differ in length");
  std::vector<int> system_of(staffs.size());
  for (std::size_t i = 0; i < system_of.size(); i++) system_of[i] = static_cast<int>(i);
  auto find = [&](int i) {
    while (system_of[i] != i) i = system_of[i];
    return i;
  };
  for (std::size_t k = 0; k < pairs.size(); k++) {
    if (probabilities[k][SEPARATE] < 0.5) system_of[find(pairs[k].second)] = find(pairs[k].first);
  }
  // grand_staffs = {pairs[k][0]: pairs[k][1] for k in selected}（後者覆蓋前者）
  std::map<int, int> grand_staffs;
  for (int k : _select_grand_staffs(pairs, probabilities)) grand_staffs[pairs[k].first] = pairs[k].second;
  // 【拍譜成聲擴充，homr 原版沒有】補救的大譜表（呼叫端保證不與上面共用譜表）
  for (int k : extra_grand) grand_staffs[pairs[k].first] = pairs[k].second;
  std::set<int> lower_staffs;
  for (const auto& [u, l] : grand_staffs) lower_staffs.insert(l);
  // systems：dict，依插入順序
  std::vector<int> roots;
  std::map<int, std::vector<StaffPtr>> systems;
  for (int i = 0; i < static_cast<int>(staffs.size()); i++) {
    if (lower_staffs.count(i)) continue;
    StaffPtr staff = staffs[i];
    auto g = grand_staffs.find(i);
    if (g != grand_staffs.end()) staff = _merge_grand_staff(staff, staffs[g->second]);
    const int root = find(i);
    if (!systems.count(root)) roots.push_back(root);
    systems[root].push_back(staff);
  }
  std::set<int> uncertain;
  for (std::size_t k = 0; k < pairs.size(); k++) {
    const auto [i, j] = pairs[k];
    if (find(i) == find(j) && static_cast<double>(probabilities[k][SEPARATE]) > 1 - certain_probability)
      uncertain.insert(find(i));
  }
  std::vector<MultiStaff> result;
  for (int root : roots) {
    const auto& system = systems[root];
    result.emplace_back(system, std::vector<RotatedBoundingBox>{}, system.size() > 1 && !uncertain.count(root));
  }
  std::stable_sort(result.begin(), result.end(), [](const MultiStaff& a, const MultiStaff& b) {
    return a.staffs[0]->min_y < b.staffs[0]->min_y;
  });
  return result;
}

// ---------------- 水平方向 ----------------

// np.polyfit(x, y, 1)：回傳 (slope, intercept)。numpy 用縮放後的 lstsq（SVD）；
// 這裡用縮放後的正規方程式，差異在最後幾位。
static std::pair<double, double> polyfit1(const std::vector<double>& x, const std::vector<double>& y) {
  const std::size_t n = x.size();
  long double sx = 0, sy = 0;
  for (std::size_t i = 0; i < n; i++) {
    sx += x[i];
    sy += y[i];
  }
  const long double mx = sx / n, my = sy / n;
  long double sxx = 0, sxy = 0;
  for (std::size_t i = 0; i < n; i++) {
    sxx += (x[i] - mx) * (x[i] - mx);
    sxy += (x[i] - mx) * (y[i] - my);
  }
  const long double slope = sxy / sxx;
  const long double intercept = my - slope * mx;
  return {static_cast<double>(slope), static_cast<double>(intercept)};
}

double _center_at(const Staff& staff, double x) {
  std::vector<double> xs, ys;
  for (const auto& p : staff.grid) {
    xs.push_back(p.x);
    ys.push_back((p.y.front() + p.y.back()) / 2);
  }
  if ((xs.front() <= x && x <= xs.back()) || xs.size() < 2) return np_interp({x}, xs, ys)[0];
  const double reach = 20 * staff.average_unit_size;
  const bool after = x > xs.back();
  std::vector<double> nx, ny;
  for (std::size_t i = 0; i < xs.size(); i++) {
    const bool near = after ? xs[i] >= xs.back() - reach : xs[i] <= xs.front() + reach;
    if (near) {
      nx.push_back(xs[i]);
      ny.push_back(ys[i]);
    }
  }
  if (nx.size() < 2) {
    const std::size_t n = xs.size();
    if (after) {
      nx = {xs[n - 2], xs[n - 1]};
      ny = {ys[n - 2], ys[n - 1]};
    } else {
      nx = {xs[0], xs[1]};
      ny = {ys[0], ys[1]};
    }
  }
  const auto [slope, intercept] = polyfit1(nx, ny);
  return slope * x + intercept;
}

double _offset(const Staff& left, const Staff& right) {
  const double middle = (left.max_x + right.min_x) / 2;
  return _center_at(right, middle) - _center_at(left, middle);
}

bool is_same_row(const Staff& left, const Staff& right) {
  if (right.min_x <= left.min_x || right.max_x <= left.max_x) return false;
  const double unit = (left.average_unit_size + right.average_unit_size) / 2;
  return std::abs(_offset(left, right)) < 4 * unit;
}

std::vector<Pair> horizontal_pairs(const std::vector<StaffPtr>& staffs) {
  std::vector<Pair> pairs;
  for (int i = 0; i < static_cast<int>(staffs.size()); i++) {
    int best = -1;
    for (int j = 0; j < static_cast<int>(staffs.size()); j++) {
      if (j == i || !is_same_row(*staffs[i], *staffs[j])) continue;
      if (best < 0 || staffs[j]->min_x < staffs[best]->min_x) best = j;
    }
    if (best >= 0) pairs.emplace_back(i, best);
  }
  return pairs;
}

// np.linspace(start, stop, num)
static std::vector<double> linspace(double start, double stop, int num) {
  std::vector<double> r(num);
  const int div = num - 1;
  const double delta = stop - start;
  const double step = delta / div;
  for (int k = 0; k < num; k++) r[k] = step == 0 ? (static_cast<double>(k) / div) * delta + start
                                                 : static_cast<double>(k) * step + start;
  if (num > 1) r[num - 1] = stop;
  return r;
}

std::vector<float> horizontal_crop(const Page& page, const Staff& left, const Staff& right) {
  const double unit = (left.average_unit_size + right.average_unit_size) / 2;
  std::vector<double> x;
  for (int k = 0; k < horizontal_end_width; k++) {
    const double share = static_cast<double>(k) / horizontal_end_width;
    x.push_back(left.max_x + (share - 1) * end_units * unit);
  }
  for (double v : linspace(left.max_x, right.min_x, horizontal_gap_width)) x.push_back(v);
  for (int k = 0; k < horizontal_end_width; k++) {
    const double share = static_cast<double>(k) / horizontal_end_width;
    x.push_back(right.min_x + share * end_units * unit);
  }
  std::vector<double> blend(horizontal_end_width, 0.0);
  for (double v : linspace(0, 1, horizontal_gap_width)) blend.push_back(v);
  blend.insert(blend.end(), horizontal_end_width, 1.0);
  const auto lt = _line_at(left, 0, x), rt = _line_at(right, 0, x);
  const auto lb = _line_at(left, -1, x), rb = _line_at(right, -1, x);
  const std::size_t n = x.size();
  std::vector<double> tops(n), bottoms(n), first(n), last(n);
  for (std::size_t c = 0; c < n; c++) {
    tops[c] = (1 - blend[c]) * lt[c] + blend[c] * rt[c];
    bottoms[c] = (1 - blend[c]) * lb[c] + blend[c] * rb[c];
    first[c] = tops[c] - 3 * unit;
    last[c] = bottoms[c] + 3 * unit;
  }
  const std::vector<int> anchor_rows = {0, outer_rows, outer_rows + staff_rows, 2 * outer_rows + staff_rows};
  std::vector<double> rows(static_cast<std::size_t>(horizontal_crop_height) * n);
  fill_rows(rows, n, anchor_rows, {first, tops, bottoms, last});
  return remap_rows(page, x, rows, horizontal_crop_height);
}

std::vector<float> horizontal_pair_features(const Staff& left, const Staff& right) {
  const double unit = (left.average_unit_size + right.average_unit_size) / 2;
  const double offset = _offset(left, right);
  return {static_cast<float>(offset / unit), static_cast<float>((right.min_x - left.max_x) / unit / 10),
          static_cast<float>(std::log(left.average_unit_size / right.average_unit_size)),
          static_cast<float>((left.max_x - left.min_x) / unit / 100),
          static_cast<float>((right.max_x - right.min_x) / unit / 100)};
}

StaffPtr join_pieces(const Staff& left, const Staff& right) {
  std::vector<StaffPoint> grid = left.grid;
  for (const auto& p : right.grid)
    if (p.x > left.max_x) grid.push_back(p);
  auto joined = std::make_shared<Staff>(grid);
  joined->symbols = left.symbols;
  joined->symbols.insert(joined->symbols.end(), right.symbols.begin(), right.symbols.end());
  return joined;
}

std::vector<StaffPtr> join_staff_pieces(const std::vector<StaffPtr>& staffs, const std::vector<Pair>& pairs,
                                        const Probabilities& probabilities) {
  if (pairs.size() != probabilities.size()) throw std::runtime_error("zip() arguments differ in length");
  std::map<int, int> right_of;
  for (std::size_t k = 0; k < pairs.size(); k++)
    if (probabilities[k][SAME_STAFF] > 0.5) right_of[pairs[k].first] = pairs[k].second;
  std::set<int> used;
  std::vector<StaffPtr> result;
  std::vector<int> order(staffs.size());
  for (std::size_t i = 0; i < order.size(); i++) order[i] = static_cast<int>(i);
  std::stable_sort(order.begin(), order.end(),
                   [&](int a, int b) { return staffs[a]->min_x < staffs[b]->min_x; });
  for (int i : order) {
    if (used.count(i)) continue;
    used.insert(i);
    StaffPtr staff = staffs[i];
    int j = i;
    while (right_of.count(j) && !used.count(right_of[j])) {
      j = right_of[j];
      used.insert(j);
      staff = join_pieces(*staff, *staffs[j]);
    }
    result.push_back(staff);
  }
  std::stable_sort(result.begin(), result.end(),
                   [](const StaffPtr& a, const StaffPtr& b) { return a->min_y < b->min_y; });
  return result;
}

std::vector<StaffPtr> join_pieces_with_model(const InputPredictions& predictions,
                                             const std::vector<StaffPtr>& staffs, PiecesTrace* trace) {
  auto pairs = horizontal_pairs(staffs);
  if (trace) trace->pairs = pairs;
  if (pairs.empty()) return staffs;
  const double unit = median_unit(staffs);
  auto page = std::make_shared<Page>(page_channels(predictions, unit));
  std::vector<float> crops, feats;
  for (const auto& [i, j] : pairs) {
    auto c = horizontal_crop(*page, *staffs[i], *staffs[j]);
    crops.insert(crops.end(), c.begin(), c.end());
    auto f = horizontal_pair_features(*staffs[i], *staffs[j]);
    feats.insert(feats.end(), f.begin(), f.end());
  }
  auto probabilities = get_model(horizontal_model_path())
                           .predict(crops, static_cast<int>(pairs.size()), horizontal_crop_height,
                                    horizontal_crop_width, &feats);
  if (trace) {
    trace->crops = crops;
    trace->features = feats;
    trace->probabilities = probabilities;
    trace->page = page;
  }
  return join_staff_pieces(staffs, pairs, probabilities);
}

}  // namespace homr::staff_relations
