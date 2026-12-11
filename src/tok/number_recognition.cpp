// homr C++ 移植：對應 homr/number_recognition.py（1.0.0 新增）
#include "tok/number_recognition.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <mutex>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "common/onnx.h"

// 浮點運算要和 numpy／OpenCV 一致：禁止編譯器自動把 a*b+c 合併成 fma（需要 fma 的地方明寫 std::fma）。
// （tok/CMakeLists.txt 沒有 -ffp-contract=off，所以在檔案內設定。）
#pragma clang fp contract(off)

namespace homr {

const std::vector<int> NR_DENOMINATORS = {0, 1, 2, 4, 8, 16, 32};
const std::vector<int> NR_READ_DENOMINATORS = {2, 4, 8, 16};

namespace {

constexpr int NUMBER_OF_LINES_ON_A_STAFF = 5;  // constants.number_of_lines_on_a_staff

// np.median（一維，複製後排序；偶數個取中間兩數平均；空陣列為 NaN）
double median(std::vector<double> v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  if (n % 2 == 1) return v[n / 2];
  return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

// ndarray.mean()（float64；元素少於 8 個時 numpy 的 pairwise sum 就是依序相加）
double mean(const std::vector<double>& v) {
  double s = 0;
  for (double x : v) s += x;
  return s / static_cast<double>(v.size());
}

// Python round()（銀行家捨入）
long long py_round(double x) { return static_cast<long long>(std::nearbyint(x)); }

// np.exp 等在 float32 上的 softmax（沿最後一軸），對應 Python _softmax
void softmax_rows(const float* logits, float* out, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* l = logits + r * cols;
    float* o = out + r * cols;
    float m = *std::max_element(l, l + cols);
    float sum = 0.0f;
    for (int c = 0; c < cols; ++c) {
      o[c] = std::exp(l[c] - m);
      sum += o[c];
    }
    for (int c = 0; c < cols; ++c) o[c] = o[c] / sum;
  }
}

bool starts_with_any(const std::string& s, std::initializer_list<const char*> prefixes) {
  for (const char* p : prefixes)
    if (starts_with(s, p)) return true;
  return false;
}

// Python _BARLINE.match：完整比對這幾個 rhythm
bool is_barline(const EncodedSymbol& symbol) {
  static const char* names[] = {"barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd",
                                "repeatEndStart"};
  for (const char* n : names)
    if (symbol.rhythm == n) return true;
  return false;
}

// Python _is_timed
bool is_timed(const EncodedSymbol& symbol) {
  return starts_with_any(symbol.rhythm, {"note", "rest"}) && !contains(symbol.rhythm, "G");
}

// Python _symbol_x
std::optional<double> symbol_x(const EncodedSymbol& symbol) {
  if (!symbol.coordinates) return std::nullopt;
  double x = symbol.coordinates->first;
  if (std::isnan(x)) return std::nullopt;
  return x;
}

// Python _binarize：墨水為 1，背景為 0
cv::Mat binarize(const cv::Mat& gray) {
  cv::Mat binary;
  cv::threshold(gray, binary, 0, 1, cv::THRESH_BINARY_INV + cv::THRESH_OTSU);
  return binary;
}

// Python _intervals
std::vector<std::pair<double, double>> intervals_of(const std::vector<double>& barlines, const StaffLines& lines,
                                                    std::pair<double, double> extent) {
  auto [start, end] = extent;
  std::vector<double> bounds;
  for (double b : barlines)
    if (start + 4 * lines.unit < b && b < end - 2 * lines.unit) bounds.push_back(b);
  std::vector<double> lefts = {start}, rights;
  lefts.insert(lefts.end(), bounds.begin(), bounds.end());
  rights = bounds;
  rights.push_back(end);
  std::vector<std::pair<double, double>> result;
  for (size_t i = 0; i < lefts.size(); ++i)
    if (rights[i] - lefts[i] > 2 * lines.unit) result.emplace_back(lefts[i], rights[i]);
  return result;
}

// Python _measure_bounds
std::optional<std::pair<double, double>> measure_bounds(size_t measure_no, std::optional<double> x,
                                                        const std::vector<std::pair<double, double>>& intervals,
                                                        bool matches_measures) {
  if (matches_measures) return intervals.at(measure_no);
  if (!x) return std::nullopt;
  for (const auto& [a, b] : intervals)
    if (a <= *x && *x <= b) return std::make_pair(a, b);
  return std::nullopt;
}

// Python _measure_length
Fraction measure_length(const std::vector<EncodedSymbol>& symbols, const std::vector<size_t>& measure) {
  Fraction total(0);
  for (size_t i : measure)
    if (is_timed(symbols[i])) total = total + symbols[i].get_duration().fraction;
  return total;
}

// Python _is_multirest
bool is_multirest(const std::string& rhythm) { return starts_with(rhythm, "rest_") && ends_with(rhythm, "m"); }

// Python _full_measure_rest
std::optional<size_t> full_measure_rest(const std::vector<EncodedSymbol>& symbols, const std::vector<size_t>& measure,
                                        const std::optional<Fraction>& typical_length) {
  std::vector<size_t> timed;
  for (size_t i : measure)
    if (is_timed(symbols[i])) timed.push_back(i);
  if (timed.empty()) return std::nullopt;
  for (size_t i : timed)
    if (!starts_with(symbols[i].rhythm, "rest")) return std::nullopt;
  for (size_t i : timed)
    if (is_multirest(symbols[i].rhythm)) return i;
  // max(timed, key=duration)：相同時取第一個
  size_t longest = timed[0];
  Fraction longest_duration = symbols[longest].get_duration().fraction;
  for (size_t k = 1; k < timed.size(); ++k) {
    Fraction d = symbols[timed[k]].get_duration().fraction;
    if (d > longest_duration) {
      longest = timed[k];
      longest_duration = d;
    }
  }
  Fraction duration = symbols[longest].get_duration().fraction;
  if (duration >= Fraction(1, 2) || (typical_length && duration >= *typical_length)) return longest;
  return std::nullopt;
}

// Python _content_start
double content_start(const std::vector<EncodedSymbol>& symbols, const std::vector<size_t>& measure, double start,
                     const StaffLines& lines) {
  bool any = false;
  double best = 0;
  for (size_t i : measure) {
    if (!starts_with_any(symbols[i].rhythm, {"clef", "keySignature", "timeSignature"})) continue;
    auto x = symbol_x(symbols[i]);
    if (!x || !(*x > start)) continue;
    if (!any || *x > best) best = *x;
    any = true;
  }
  return any ? best + 1.5 * lines.unit : start;
}

// Python _starts_with_barline
bool starts_with_barline_(const std::vector<EncodedSymbol>& symbols) {
  for (const auto& symbol : symbols) {
    if (is_timed(symbol)) return false;
    if (is_barline(symbol)) return true;
  }
  return false;
}

}  // namespace

// ---------------------------------------------------------------- staff_lines
std::optional<StaffLines> staff_lines(const NumberStaff& staff, int height) {
  const int count = NUMBER_OF_LINES_ON_A_STAFF;
  if (staff.grid_y.empty()) return std::nullopt;  // Python 會在 max() 丟 ValueError
  std::vector<size_t> lengths;
  for (const auto& y : staff.grid_y) lengths.push_back(y.size());
  // max(set(lengths), key=lengths.count)：同票時取 set 迭代順序中的第一個。
  // 小整數 set 的迭代順序是 hash 槽位（值 & 7）順序；這裡以 (值 & 7, 首次出現) 近似。
  std::vector<size_t> uniques;
  for (size_t l : lengths)
    if (std::find(uniques.begin(), uniques.end(), l) == uniques.end()) uniques.push_back(l);
  std::stable_sort(uniques.begin(), uniques.end(), [](size_t a, size_t b) { return (a & 7) < (b & 7); });
  size_t length = uniques[0];
  long best_count = -1;
  for (size_t u : uniques) {
    long c = std::count(lengths.begin(), lengths.end(), u);
    if (c > best_count) {
      best_count = c;
      length = u;
    }
  }
  // np.median(..., axis=0)
  std::vector<double> ys(length);
  for (size_t col = 0; col < length; ++col) {
    std::vector<double> column;
    for (const auto& y : staff.grid_y)
      if (y.size() == length) column.push_back(y[col]);
    ys[col] = median(column);
  }
  // groups = [ys[i:i+count] for i in range(0, length, count)]；min(groups, key=|mean - height/2|)
  std::vector<double> group;
  double best = std::numeric_limits<double>::infinity();
  bool found = false;
  for (size_t i = 0; i < length; i += count) {
    std::vector<double> g(ys.begin() + static_cast<long>(i),
                          ys.begin() + static_cast<long>(std::min(length, i + count)));
    double d = std::abs(mean(g) - height / 2.0);
    if (!found || d < best) {
      best = d;
      group = g;
      found = true;
    }
  }
  if (!found) return std::nullopt;
  std::vector<double> diffs;
  for (size_t i = 1; i < group.size(); ++i) diffs.push_back(group[i] - group[i - 1]);
  return StaffLines{group[0], median(diffs)};
}

// ---------------------------------------------------------------- crop_at
// 預設直接呼叫 cv::warpAffine（C++ 連結的 OpenCV 4.14；參考 golden 為 golden_v1_cv414，用 OpenCV 4.14 產生，逐位元一致）。
// 另附 OpenCV 5.x 浮點 warpAffine 的重寫（WarpImpl::opencv5_float），給「要和 pip 版 homr（opencv-python 5.1）
// 一致」時用（4.14 是定點 INTER_BITS=5 實作，和 5.x 會差到 3～4 個灰階）。5.x 的算法：
//   1. M 轉 double，依 cv::warpAffine 的公式求反矩陣，再轉 float32
//   2. sx = fma(M0, x, fma(M1, y, M2))（float32），sy 同理
//   3. x0 = floor(sx)，alpha = sx - x0；影像外的鄰點用 border 值
//   4. f0 = fma(a, p01-p00, p00)、f1 = fma(a, p11-p10, p10)、v = fma(b, f1-f0, f0)，四捨六入五成雙後飽和到 uint8
// 已用 opencv-python 5.1 在真實 staff 影像上隨機 3000 組參數驗證逐位元一致（warpAffine 的 INTER_AREA 等同 INTER_LINEAR）。
namespace {
cv::Mat warp_affine_linear_cv5(const cv::Mat& src, const double m_in[6], cv::Size dsize, uint8_t border) {
  double M[6];
  for (int i = 0; i < 6; ++i) M[i] = m_in[i];
  // cv::warpAffine：非 WARP_INVERSE_MAP 時求反矩陣（double）
  double D = M[0] * M[4] - M[1] * M[3];
  D = D != 0 ? 1. / D : 0;
  double A11 = M[4] * D, A22 = M[0] * D;
  M[0] = A11;
  M[1] *= -D;
  M[3] *= -D;
  M[4] = A22;
  double b1 = -M[0] * M[2] - M[1] * M[5];
  double b2 = -M[3] * M[2] - M[4] * M[5];
  M[2] = b1;
  M[5] = b2;
  float Mf[6];
  for (int i = 0; i < 6; ++i) Mf[i] = static_cast<float>(M[i]);

  cv::Mat dst(dsize, CV_8UC1);
  auto pixel = [&](int yy, int xx) -> float {
    if (xx < 0 || yy < 0 || xx >= src.cols || yy >= src.rows) return static_cast<float>(border);
    return static_cast<float>(src.at<uint8_t>(yy, xx));
  };
  for (int y = 0; y < dsize.height; ++y) {
    const float fy = static_cast<float>(y);
    const float ry = std::fma(Mf[1], fy, Mf[2]);
    const float ry2 = std::fma(Mf[4], fy, Mf[5]);
    for (int x = 0; x < dsize.width; ++x) {
      const float fx = static_cast<float>(x);
      const float sx = std::fma(Mf[0], fx, ry);
      const float sy = std::fma(Mf[3], fx, ry2);
      const float fx0 = std::floor(sx), fy0 = std::floor(sy);
      const float a = sx - fx0, b = sy - fy0;
      const int x0 = static_cast<int>(fx0), y0 = static_cast<int>(fy0);
      const float p00 = pixel(y0, x0), p01 = pixel(y0, x0 + 1);
      const float p10 = pixel(y0 + 1, x0), p11 = pixel(y0 + 1, x0 + 1);
      const float f0 = std::fma(a, p01 - p00, p00);
      const float f1 = std::fma(a, p11 - p10, p10);
      const float v = std::fma(b, f1 - f0, f0);
      const float r = std::nearbyint(v);
      dst.at<uint8_t>(y, x) = static_cast<uint8_t>(std::clamp(r, 0.0f, 255.0f));
    }
  }
  return dst;
}
}  // namespace

cv::Mat crop_at(const cv::Mat& gray, double x, const StaffLines& lines, WarpImpl impl) {
  double scale = NR_CROP_PX / lines.unit;
  // Python 用 float32 的矩陣：先以 double 算，再轉 float（OpenCV 內部會再轉回 double）
  const double matrix[6] = {static_cast<float>(scale),
                            0.0,
                            static_cast<float>(NR_CROP_WIDTH / 2.0 - x * scale),
                            0.0,
                            static_cast<float>(scale),
                            static_cast<float>(NR_CROP_ABOVE * NR_CROP_PX - lines.top * scale)};
  if (impl == WarpImpl::opencv5_float)
    return warp_affine_linear_cv5(gray, matrix, cv::Size(NR_CROP_WIDTH, NR_CROP_HEIGHT), 255);
  cv::Mat m(2, 3, CV_64F, const_cast<double*>(matrix));
  cv::Mat out;
  cv::warpAffine(gray, out, m, cv::Size(NR_CROP_WIDTH, NR_CROP_HEIGHT),
                 scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(255));
  return out;
}

// ---------------------------------------------------------------- decode_digits
std::pair<std::optional<int>, double> decode_digits(const float* probabilities, int slots, int classes) {
  std::vector<int> cls(static_cast<size_t>(slots));
  float probability = 1.0f;  // np.prod 在 float32 上依序相乘
  for (int s = 0; s < slots; ++s) {
    const float* p = probabilities + s * classes;
    int best = 0;
    for (int c = 1; c < classes; ++c)
      if (p[c] > p[best]) best = c;
    cls[static_cast<size_t>(s)] = best;
    probability = s == 0 ? p[best] : probability * p[best];
  }
  std::vector<int> digits;
  for (int c : cls)
    if (c > 0) digits.push_back(c - 1);
  size_t leading_empty = static_cast<size_t>(slots);
  if (!digits.empty())
    for (size_t i = 0; i < cls.size(); ++i)
      if (cls[i] > 0) {
        leading_empty = i;
        break;
      }
  if (digits.empty() || digits.size() != cls.size() - leading_empty || digits[0] == 0)
    return {std::nullopt, static_cast<double>(probability)};
  int number = 0;
  for (int d : digits) number = number * 10 + d;
  return {number, static_cast<double>(probability)};
}

// ---------------------------------------------------------------- NumberReader
NumberReader::NumberReader(const std::string& path) {
  std::string p = path.empty() ? models_dir() + "/numbers.onnx" : path;
  session_ = make_session(p, false);
  Ort::AllocatorWithDefaultOptions alloc;
  for (size_t i = 0; i < session_->GetOutputCount(); ++i)
    output_names_.emplace_back(session_->GetOutputNameAllocated(i, alloc).get());
}

std::vector<Reading> NumberReader::read(const std::vector<cv::Mat>& crops) {
  if (crops.empty()) return {};
  const int64_t batch = static_cast<int64_t>(crops.size());
  const int h = NR_CROP_HEIGHT, w = NR_CROP_WIDTH;
  // np.stack(crops).astype(np.float32)[:, None] / 255
  std::vector<float> input(static_cast<size_t>(batch * h * w));
  for (size_t b = 0; b < crops.size(); ++b) {
    const cv::Mat& c = crops[b];
    if (c.rows != h || c.cols != w || c.type() != CV_8UC1) throw std::invalid_argument("bad number crop");
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        input[b * h * w + static_cast<size_t>(y * w + x)] = static_cast<float>(c.at<uint8_t>(y, x)) / 255.0f;
  }
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const int64_t shape[4] = {batch, 1, h, w};
  Ort::Value in = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), shape, 4);
  const char* in_names[] = {"crops"};
  // 依名稱取 numerator／denominator／count（Python 依輸出順序解包）
  std::vector<std::string> wanted = {"numerator", "denominator", "count"};
  bool by_name = true;
  for (auto& n : wanted)
    if (std::find(output_names_.begin(), output_names_.end(), n) == output_names_.end()) by_name = false;
  if (!by_name) wanted = {output_names_.at(0), output_names_.at(1), output_names_.at(2)};
  std::vector<const char*> out_names;
  for (auto& n : wanted) out_names.push_back(n.c_str());
  auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names.data(), out_names.size());
  const float* numerators = outputs[0].GetTensorData<float>();
  const float* denominators = outputs[1].GetTensorData<float>();
  const float* counts = outputs[2].GetTensorData<float>();
  const int n_den = static_cast<int>(outputs[1].GetTensorTypeAndShapeInfo().GetShape().back());

  std::vector<Reading> result;
  std::vector<float> p_num(NR_NUMERATOR_DIGITS * NR_DIGIT_CLASSES), p_den(static_cast<size_t>(n_den)),
      p_cnt(NR_COUNT_DIGITS * NR_DIGIT_CLASSES);
  for (int64_t b = 0; b < batch; ++b) {
    softmax_rows(numerators + b * NR_NUMERATOR_DIGITS * NR_DIGIT_CLASSES, p_num.data(), NR_NUMERATOR_DIGITS,
                 NR_DIGIT_CLASSES);
    auto [numerator, p_numerator] = decode_digits(p_num.data(), NR_NUMERATOR_DIGITS, NR_DIGIT_CLASSES);
    softmax_rows(denominators + b * n_den, p_den.data(), 1, n_den);
    int den_arg = static_cast<int>(std::max_element(p_den.begin(), p_den.end()) - p_den.begin());
    int den_value = NR_DENOMINATORS.at(static_cast<size_t>(den_arg));
    softmax_rows(counts + b * NR_COUNT_DIGITS * NR_DIGIT_CLASSES, p_cnt.data(), NR_COUNT_DIGITS, NR_DIGIT_CLASSES);
    auto [count, p_count] = decode_digits(p_cnt.data(), NR_COUNT_DIGITS, NR_DIGIT_CLASSES);
    Reading r;
    r.numerator = numerator;
    if (den_value != 0) r.denominator = den_value;  // DENOMINATORS[...] or None
    r.count = count;
    r.probability_time_signature = p_numerator * static_cast<double>(p_den[static_cast<size_t>(den_arg)]);
    r.probability_count = p_count;
    result.push_back(r);
  }
  return result;
}

NumberReader* get_number_reader() {
  static std::once_flag once;
  static std::unique_ptr<NumberReader> reader;
  std::call_once(once, [] {
    std::string path = models_dir() + "/numbers.onnx";
    if (std::filesystem::exists(path)) reader = std::make_unique<NumberReader>(path);
    // Python: eprint("Number model is missing, can't read numbers", model_path)
  });
  return reader.get();
}

// ---------------------------------------------------------------- 小節
std::vector<std::vector<size_t>> nr_measures(const std::vector<EncodedSymbol>& symbols) {
  std::vector<std::vector<size_t>> measures(1);
  auto has_timed = [&](const std::vector<size_t>& m) {
    return std::any_of(m.begin(), m.end(), [&](size_t j) { return is_timed(symbols[j]); });
  };
  for (size_t i = 0; i < symbols.size(); ++i) {
    if (is_barline(symbols[i])) {
      if (has_timed(measures.back())) measures.emplace_back();
    } else {
      measures.back().push_back(i);
    }
  }
  std::vector<std::vector<size_t>> result;
  for (auto& m : measures)
    if (has_timed(m)) result.push_back(m);
  return result;
}

std::pair<double, double> staff_extent(const cv::Mat& gray, const StaffLines& lines) {
  cv::Mat binary = binarize(gray);
  const int width = binary.cols;
  std::vector<int> sums(static_cast<size_t>(width), 0);
  for (int i = 0; i < 5; ++i) {
    long long row = py_round(lines.top + i * lines.unit);
    if (row < 0) row += binary.rows;  // numpy 負索引
    if (row < 0 || row >= binary.rows) throw std::out_of_range("staff line row outside of the staff image");
    const uint8_t* p = binary.ptr<uint8_t>(static_cast<int>(row));
    for (int x = 0; x < width; ++x) sums[static_cast<size_t>(x)] += p[x];
  }
  cv::Mat has_lines(1, width, CV_8U);
  for (int x = 0; x < width; ++x) has_lines.at<uint8_t>(0, x) = sums[static_cast<size_t>(x)] >= 3 ? 1 : 0;
  long long k = std::max<long long>(1, py_round(lines.unit));
  cv::Mat kernel = cv::Mat::ones(1, static_cast<int>(k), CV_8U);
  cv::Mat closed;
  cv::morphologyEx(has_lines, closed, cv::MORPH_CLOSE, kernel);
  int first = -1, last = -1;
  for (int x = 0; x < width; ++x)
    if (closed.at<uint8_t>(0, x)) {
      if (first < 0) first = x;
      last = x;
    }
  if (first < 0) return {0.0, static_cast<double>(gray.cols)};
  return {static_cast<double>(first), static_cast<double>(last)};
}

std::pair<std::vector<std::pair<double, double>>, bool> measure_intervals(
    const cv::Mat& gray, const StaffLines& lines, const std::vector<double>& barlines, size_t measure_count,
    bool starts_with_barline) {
  std::vector<double> sorted_barlines = barlines;
  std::stable_sort(sorted_barlines.begin(), sorted_barlines.end());
  auto intervals = intervals_of(sorted_barlines, lines, staff_extent(gray, lines));
  if (starts_with_barline && !intervals.empty()) intervals.erase(intervals.begin());
  bool matches = intervals.size() == measure_count;
  return {intervals, matches};
}

// ---------------------------------------------------------------- read_numbers
std::vector<EncodedSymbol> read_numbers(const cv::Mat& gray_in, std::vector<EncodedSymbol> symbols,
                                        const NumberStaff& staff, NumberReader* reader, NumberDebug* debug) {
  cv::Mat gray = gray_in;
  if (gray.channels() == 3) cv::cvtColor(gray_in, gray, cv::COLOR_BGR2GRAY);
  auto lines_opt = staff_lines(staff, gray.rows);
  if (debug) {
    debug->staff_lines = lines_opt;
    debug->calls.clear();
  }
  if (!lines_opt) return symbols;
  const StaffLines lines = *lines_opt;
  if (!reader) reader = get_number_reader();
  if (!reader) return symbols;

  auto read = [&](const char* kind, const std::vector<cv::Mat>& crops) {
    auto r = reader->read(crops);
    if (debug) debug->calls.push_back({kind, crops, r});
    return r;
  };

  // ---- 拍號
  std::vector<std::pair<size_t, double>> time_signatures;
  for (size_t i = 0; i < symbols.size(); ++i) {
    if (!starts_with(symbols[i].rhythm, "timeSignature/")) continue;
    auto x = symbol_x(symbols[i]);
    if (x) time_signatures.emplace_back(i, *x);
  }
  std::vector<cv::Mat> crops;
  for (const auto& [_, x] : time_signatures) crops.push_back(crop_at(gray, x, lines));
  auto readings = read("time_signatures", crops);
  for (size_t k = 0; k < time_signatures.size(); ++k) {
    EncodedSymbol& symbol = symbols[time_signatures[k].first];
    const Reading& reading = readings[k];
    // 兩個數字都要讀到，且優先於 transformer 的 beat type
    if (reading.numerator && *reading.numerator != 0 && reading.denominator &&
        std::find(NR_READ_DENOMINATORS.begin(), NR_READ_DENOMINATORS.end(), *reading.denominator) !=
            NR_READ_DENOMINATORS.end() &&
        reading.probability_time_signature >= NR_MIN_PROBABILITY) {
      symbol.rhythm =
          "timeSignature" + std::to_string(*reading.numerator) + "/" + std::to_string(*reading.denominator);
    }
  }

  if (staff.is_grandstaff) return symbols;

  // ---- 多小節休止
  auto measures = nr_measures(symbols);
  auto [intervals, matches_measures] =
      measure_intervals(gray, lines, staff.barline_x, measures.size(), starts_with_barline_(symbols));
  std::vector<Fraction> lengths;
  for (const auto& m : measures) {
    size_t n = 0;
    for (size_t i : m) n += is_timed(symbols[i]) ? 1 : 0;
    if (n > 1) lengths.push_back(measure_length(symbols, m));
  }
  std::optional<Fraction> typical_length;
  if (!lengths.empty()) {
    auto sorted = lengths;
    std::stable_sort(sorted.begin(), sorted.end());
    typical_length = sorted[sorted.size() / 2];
  }
  struct RestEntry {
    size_t measure_no;
    size_t rest_index;  // Python 以 id(rest) 為 key；同一個 symbol 只會出現一次，以 index 代替
    std::optional<std::pair<double, double>> bounds;
  };
  std::vector<RestEntry> rests;
  std::vector<std::vector<size_t>> others;  // 與 rests 同序
  for (size_t measure_no = 0; measure_no < measures.size(); ++measure_no) {
    const auto& measure = measures[measure_no];
    auto rest_index = full_measure_rest(symbols, measure, typical_length);
    if (!rest_index) continue;
    auto bounds = measure_bounds(measure_no, symbol_x(symbols[*rest_index]), intervals, matches_measures);
    if (bounds) bounds = std::make_pair(content_start(symbols, measure, bounds->first, lines), bounds->second);
    rests.push_back({measure_no, *rest_index, bounds});
    std::vector<size_t> o;
    for (size_t i : measure)
      if (i != *rest_index && starts_with_any(symbols[i].rhythm, {"rest", "chord"})) o.push_back(i);
    others.push_back(o);
  }
  // 連續休止符的 attention 不準：兩個指向同一小節時都不可靠
  std::vector<size_t> readable;  // rests 的 index
  for (size_t k = 0; k < rests.size(); ++k) {
    if (!rests[k].bounds) continue;
    size_t same = 0;
    for (const auto& r : rests)
      if (r.bounds == rests[k].bounds) ++same;
    if (matches_measures || same == 1) readable.push_back(k);
  }
  std::vector<cv::Mat> rest_crops;
  for (size_t k : readable) {
    const auto& b = *rests[k].bounds;
    rest_crops.push_back(crop_at(gray, (b.first + b.second) / 2, lines));
  }
  auto rest_readings = read("rests", rest_crops);
  // numbers[id(rest)] = reading.count（只收 probability_count >= min_probability 的）
  std::vector<std::optional<std::optional<int>>> numbers(rests.size());
  for (size_t j = 0; j < readable.size(); ++j)
    if (rest_readings[j].probability_count >= NR_MIN_PROBABILITY) numbers[readable[j]] = rest_readings[j].count;
  std::vector<bool> dropped(symbols.size(), false);
  for (size_t k = 0; k < rests.size(); ++k) {
    EncodedSymbol& rest = symbols[rests[k].rest_index];
    std::optional<int> number;
    if (numbers[k]) number = *numbers[k];
    if (!number || *number < 1) {
      // transformer 只知道是多小節休止，不知道幾小節
      if (is_multirest(rest.rhythm))
        number = 1;
      else
        continue;
    }
    // 同小節的其他休止符是多小節休止被讀錯的部分
    for (size_t i : others[k]) dropped[i] = true;
    if (*number == 1) {
      rest.rhythm = "measureRest";
      rest.pitch = rest.lift = rest.articulation = rest.slur = nonote;
    } else {
      rest.rhythm = "rest_" + std::to_string(*number) + "m";
    }
  }
  std::vector<EncodedSymbol> result;
  for (size_t i = 0; i < symbols.size(); ++i)
    if (!dropped[i]) result.push_back(symbols[i]);
  return result;
}

}  // namespace homr
