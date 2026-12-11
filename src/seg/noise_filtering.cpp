// 對應 homr/noise_filtering.py
#include "seg/noise_filtering.h"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <vector>

namespace homr {

namespace {
constexpr int kImageNoiseLimit = 50;  // constants.image_noise_limit

// numpy 把 float64 指定進 uint8 陣列：向 0 截斷後取低 8 位元（arm64 實際行為）
inline uint8_t to_uint8(double v) { return static_cast<uint8_t>(static_cast<int64_t>(v)); }
}  // namespace

double estimate_noise(const cv::Mat& gray) {
  const int H = gray.rows, W = gray.cols;
  static const double kM[9] = {1, -2, 1, -2, 4, -2, 1, -2, 1};
  const cv::Mat M(3, 3, CV_64F, const_cast<double*>(kM));
  // tile 在 Python 是 numpy view，cv2 視為獨立影像：clone 以使邊界反射在 tile 內
  cv::Mat tile = gray.isContinuous() && !gray.isSubmatrix() ? gray : gray.clone();
  cv::Mat f;
  cv::filter2D(tile, f, CV_64F, M);
  double s = 0.0;
  for (int r = 0; r < f.rows; ++r) {
    const double* p = f.ptr<double>(r);
    for (int c = 0; c < f.cols; ++c) s += std::fabs(p[c]);  // 整數值，加總順序不影響
  }
  return s / (static_cast<double>(H) * W);
}

namespace {

cv::Mat create_grid(const cv::Mat& gray, int M, int N) {
  const int imgheight = gray.rows, imgwidth = gray.cols;
  const int gh = static_cast<int>(std::ceil(static_cast<double>(imgheight) / M));
  const int gw = static_cast<int>(std::ceil(static_cast<double>(imgwidth) / N));
  cv::Mat grid(gh, gw, CV_8UC1, cv::Scalar(0));
  int i = 0;
  for (int y1 = 0; y1 < imgheight; y1 += M, ++i) {
    int j = 0;
    for (int x1 = 0; x1 < imgwidth; x1 += N, ++j) {
      int y2 = std::min(y1 + M, imgheight), x2 = std::min(x1 + N, imgwidth);
      cv::Mat tile = gray(cv::Range(y1, y2), cv::Range(x1, x2)).clone();
      grid.at<uint8_t>(i, j) = to_uint8(estimate_noise(tile));
    }
  }
  return grid;
}

std::vector<int> get_neighbors(const cv::Mat& grid, int i, int j) {
  std::vector<int> n;
  if (i > 0) n.push_back(grid.at<uint8_t>(i - 1, j));
  if (j > 0) n.push_back(grid.at<uint8_t>(i, j - 1));
  if (i < grid.rows - 1) n.push_back(grid.at<uint8_t>(i + 1, j));
  if (j < grid.cols - 1) n.push_back(grid.at<uint8_t>(i, j + 1));
  return n;
}

void apply_noise_filter(const cv::Mat& grid, cv::Mat& mask, int M, int N, int& filtered_cells,
                        int& total_cells) {
  const int imgheight = mask.rows, imgwidth = mask.cols;
  filtered_cells = total_cells = 0;
  int i = 0;
  for (int y1 = 0; y1 < imgheight; y1 += M, ++i) {
    int j = 0;
    for (int x1 = 0; x1 < imgwidth; x1 += N, ++j) {
      int y2 = std::min(y1 + M, imgheight), x2 = std::min(x1 + N, imgwidth);
      int noise = grid.at<uint8_t>(i, j);
      bool any_neighbor_above_limit = false;
      for (int v : get_neighbors(grid, i, j)) any_neighbor_above_limit |= v > kImageNoiseLimit;
      if (noise > kImageNoiseLimit && any_neighbor_above_limit) {
        filtered_cells += 1;
      } else {
        mask(cv::Range(y1, y2), cv::Range(x1, x2)).setTo(255);
      }
      total_cells += 1;
    }
  }
}

}  // namespace

cv::Mat create_noise_grid(const cv::Mat& gray) {
  const int imgheight = gray.rows, imgwidth = gray.cols;
  const int M = imgheight / 20, N = imgwidth / 20;
  CV_Assert(M > 0 && N > 0);
  cv::Mat mask(gray.size(), CV_8UC1, cv::Scalar(0));
  cv::Mat grid = create_grid(gray, M, N);
  int filtered_cells = 0, total_cells = 0;
  apply_noise_filter(grid, mask, M, N, filtered_cells, total_cells);
  // handle_filter_results
  if (static_cast<double>(filtered_cells) / total_cells > 0.5) return cv::Mat();
  if (filtered_cells > 0) return mask;
  return cv::Mat();
}

InputPredictions filter_predictions(const InputPredictions& prediction) {
  cv::Mat gray = prediction.staff * 255;
  cv::Mat mask = create_noise_grid(gray);
  if (mask.empty()) return prediction;
  auto band = [&](const cv::Mat& m) {
    cv::Mat out;
    cv::bitwise_and(m, m, out, mask);
    return out;
  };
  InputPredictions r;
  r.original = band(prediction.original);
  r.preprocessed = band(prediction.preprocessed);
  r.notehead = band(prediction.notehead);
  r.symbols = band(prediction.symbols);
  r.staff = band(prediction.staff);
  r.clefs_keys = band(prediction.clefs_keys);
  r.stems_rest = band(prediction.stems_rest);
  return r;
}

}  // namespace homr
