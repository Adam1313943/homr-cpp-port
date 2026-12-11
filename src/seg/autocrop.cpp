// 對應 homr/autocrop.py（逐函式移植）
#include "seg/autocrop.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace homr {

namespace {

// Python: max_chromaticity_difference = 0.07；與 float32 比較時依 NEP 50 轉成 float32
constexpr float kMaxChromaticityDifference = 0.07f;

// np.median（float32，一維）：偶數個取中間兩數 (a+b)/2，以 float32 計算
float median_f32(std::vector<float>& v) {
  const size_t n = v.size();
  const size_t h = n / 2;
  std::nth_element(v.begin(), v.begin() + h, v.end());
  float hi = v[h];
  if (n % 2 == 1) return hi;
  float lo = *std::max_element(v.begin(), v.begin() + h);
  float s = lo + hi;
  return s / 2.0f;
}

// np.median（uint8，一維）→ float64
double median_u8(std::vector<uint8_t>& v) {
  const size_t n = v.size();
  const size_t h = n / 2;
  std::nth_element(v.begin(), v.begin() + h, v.end());
  double hi = v[h];
  if (n % 2 == 1) return hi;
  double lo = *std::max_element(v.begin(), v.begin() + h);
  return (lo + hi) / 2.0;
}

// _chromaticity：單一像素
inline std::array<float, 3> chromaticity(const uint8_t* p) {
  float a = static_cast<float>(p[0]) + 1.0f;
  float b = static_cast<float>(p[1]) + 1.0f;
  float c = static_cast<float>(p[2]) + 1.0f;
  float s = (a + b) + c;
  return {a / s, b / s, c / s};
}

// np.median(_chromaticity(pixels), axis=0)；pixels 為 N 個 BGR 像素（連續 3 bytes）
std::array<float, 3> median_chromaticity(const std::vector<cv::Vec3b>& pixels) {
  std::array<std::vector<float>, 3> ch;
  for (auto& c : ch) c.reserve(pixels.size());
  for (const auto& px : pixels) {
    auto cr = chromaticity(px.val);
    for (int k = 0; k < 3; ++k) ch[k].push_back(cr[k]);
  }
  return {median_f32(ch[0]), median_f32(ch[1]), median_f32(ch[2])};
}

std::vector<cv::Vec3b> collect_pixels(const cv::Mat& img, int x0, int y0, int x1, int y1) {
  std::vector<cv::Vec3b> out;
  x0 = std::clamp(x0, 0, img.cols);
  x1 = std::clamp(x1, 0, img.cols);
  y0 = std::clamp(y0, 0, img.rows);
  y1 = std::clamp(y1, 0, img.rows);
  if (x1 <= x0 || y1 <= y0) return out;
  out.reserve(static_cast<size_t>(x1 - x0) * (y1 - y0));
  for (int y = y0; y < y1; ++y) {
    const cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
    for (int x = x0; x < x1; ++x) out.push_back(row[x]);
  }
  return out;
}

// _is_paper
bool is_paper(const std::vector<cv::Vec3b>& pixels, const std::array<float, 3>& paper_chromaticity) {
  if (pixels.empty()) return true;
  auto c = median_chromaticity(pixels);
  float sum = 0.0f;
  for (int k = 0; k < 3; ++k) sum += std::fabs(c[k] - paper_chromaticity[k]);
  return sum <= kMaxChromaticityDifference;
}

// _keep_sides_with_paper；box = (x, y, w, h)
cv::Rect keep_sides_with_paper(const cv::Mat& img, cv::Rect box,
                               const std::array<float, 3>& paper_chromaticity) {
  const int x = box.x, y = box.y, w = box.width, h = box.height;
  const int height = img.rows, width = img.cols;
  // numpy slice 語意：img[y:y+h, :x] 等（範圍自動夾在影像內）
  bool keep_left = is_paper(collect_pixels(img, 0, y, x, y + h), paper_chromaticity);
  bool keep_right = is_paper(collect_pixels(img, x + w, y, width, y + h), paper_chromaticity);
  bool keep_top = is_paper(collect_pixels(img, x, 0, x + w, y), paper_chromaticity);
  bool keep_bottom = is_paper(collect_pixels(img, x, y + h, x + w, height), paper_chromaticity);
  int left = keep_left ? 0 : x;
  int top = keep_top ? 0 : y;
  int right = keep_right ? width : x + w;
  int bottom = keep_bottom ? height : y + h;
  return cv::Rect(left, top, right - left, bottom - top);
}

// _remove_surroundings
cv::Mat remove_surroundings(const cv::Mat& crop, const std::vector<cv::Point>& sheet,
                            const std::vector<cv::Vec3b>& paper) {
  cv::Mat beside_sheet(crop.size(), CV_8UC1, cv::Scalar(1));
  std::vector<cv::Point> hull;
  cv::convexHull(sheet, hull);
  std::vector<std::vector<cv::Point>> polys{hull};
  cv::fillPoly(beside_sheet, polys, cv::Scalar(0));

  // paper_color = np.median(paper, axis=0)（uint8 → float64）
  std::array<double, 3> paper_color{};
  {
    std::vector<uint8_t> ch(paper.size());
    for (int k = 0; k < 3; ++k) {
      for (size_t i = 0; i < paper.size(); ++i) ch[i] = paper[i][k];
      paper_color[k] = median_u8(ch);
    }
  }
  auto paper_chromaticity = median_chromaticity(paper);

  // crop 在 Python 是 numpy view，cv2 視為獨立影像 → 這裡要 clone 以免邊界取到 ROI 外像素
  cv::Mat crop_c = crop.clone();
  cv::Mat smooth;
  cv::blur(crop_c, smooth, cv::Size(7, 7));

  const double paper_mean = ((paper_color[0] + paper_color[1]) + paper_color[2]) / 3.0;
  const double bright_thresh = 0.25 * paper_mean;
  cv::Mat background(crop.size(), CV_8UC1);
  for (int y = 0; y < smooth.rows; ++y) {
    const cv::Vec3b* sr = smooth.ptr<cv::Vec3b>(y);
    const uint8_t* bs = beside_sheet.ptr<uint8_t>(y);
    uint8_t* bg = background.ptr<uint8_t>(y);
    for (int x = 0; x < smooth.cols; ++x) {
      auto cr = chromaticity(sr[x].val);
      float diff = 0.0f;
      for (int k = 0; k < 3; ++k) diff += std::fabs(cr[k] - paper_chromaticity[k]);
      double mean = (static_cast<double>(sr[x][0]) + sr[x][1] + sr[x][2]) / 3.0;
      bool bright = mean > bright_thresh;
      bg[x] = (bs[x] & static_cast<uint8_t>(bright) & static_cast<uint8_t>(diff > kMaxChromaticityDifference));
    }
  }
  cv::Mat dilated;
  cv::dilate(background, dilated, cv::Mat::ones(5, 5, CV_8U));

  cv::Mat result = crop.clone();
  const cv::Vec3b color(static_cast<uint8_t>(paper_color[0]), static_cast<uint8_t>(paper_color[1]),
                        static_cast<uint8_t>(paper_color[2]));
  for (int y = 0; y < result.rows; ++y) {
    const uint8_t* bg = dilated.ptr<uint8_t>(y);
    const uint8_t* bs = beside_sheet.ptr<uint8_t>(y);
    cv::Vec3b* rr = result.ptr<cv::Vec3b>(y);
    for (int x = 0; x < result.cols; ++x) {
      if ((bg[x] & bs[x]) > 0) rr[x] = color;
    }
  }
  return result;
}

}  // namespace

cv::Mat autocrop_with_offset(const cv::Mat& img, cv::Point* top_left) {
  if (top_left) *top_left = cv::Point(0, 0);
  CV_Assert(img.type() == CV_8UC3);

  cv::Mat gray;
  cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  cv::Mat hist;
  {
    int channels[] = {0};
    int hist_size[] = {256};
    float range[] = {0, 256};
    const float* ranges[] = {range};
    cv::calcHist(&img, 1, channels, cv::Mat(), hist, 1, hist_size, ranges);
  }
  int dominant = 0;
  {
    float best = hist.at<float>(0);
    for (int i = 1; i < 256; ++i) {
      if (hist.at<float>(i) > best) {
        best = hist.at<float>(i);
        dominant = i;
      }
    }
  }

  cv::Mat thresh;
  cv::threshold(gray, thresh, dominant - 30, 255, cv::THRESH_BINARY);

  cv::Mat morph;
  cv::morphologyEx(thresh, morph, cv::MORPH_CLOSE, cv::Mat::ones(7, 7, CV_8U));
  cv::morphologyEx(morph, morph, cv::MORPH_ERODE, cv::Mat::ones(9, 9, CV_8U));

  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(morph, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  double area_thresh = 0.0;
  int big = -1;
  for (size_t i = 0; i < contours.size(); ++i) {
    double area = cv::contourArea(contours[i]);
    if (area > area_thresh) {
      area_thresh = area;
      big = static_cast<int>(i);
    }
  }
  if (big < 0) return img;

  cv::Rect bb = cv::boundingRect(contours[big]);
  int x = bb.x, y = bb.y, w = bb.width, h = bb.height;
  const int page_width = img.cols;
  const int page_height = img.rows;
  bool is_full_page_view = w < page_width * 0.25 || h < page_height * 0.25;
  if (is_full_page_view) return img;

  // paper = img[y:y+h, x:x+w][thresh[...] > 0][::10]
  std::vector<cv::Vec3b> paper;
  {
    size_t idx = 0;
    for (int yy = y; yy < y + h; ++yy) {
      const cv::Vec3b* ir = img.ptr<cv::Vec3b>(yy);
      const uint8_t* tr = thresh.ptr<uint8_t>(yy);
      for (int xx = x; xx < x + w; ++xx) {
        if (tr[xx] > 0) {
          if (idx % 10 == 0) paper.push_back(ir[xx]);
          ++idx;
        }
      }
    }
  }
  if (paper.empty()) return img;
  auto paper_chromaticity = median_chromaticity(paper);

  int margin = std::max(5, std::max(page_width, page_height) / 100);
  int x0 = std::max(0, x - margin), y0 = std::max(0, y - margin);
  int x1 = std::min(page_width, x + w + margin), y1 = std::min(page_height, y + h + margin);
  cv::Rect box = keep_sides_with_paper(img, cv::Rect(x0, y0, x1 - x0, y1 - y0), paper_chromaticity);
  if (box == cv::Rect(0, 0, page_width, page_height)) return img;

  cv::Mat crop = img(box);
  std::vector<cv::Point> sheet = contours[big];
  for (auto& p : sheet) p -= cv::Point(box.x, box.y);
  if (top_left) *top_left = cv::Point(box.x, box.y);
  return remove_surroundings(crop, sheet, paper);
}

cv::Mat autocrop(const cv::Mat& img) { return autocrop_with_offset(img, nullptr); }

}  // namespace homr
