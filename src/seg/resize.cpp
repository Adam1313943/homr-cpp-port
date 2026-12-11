// 對應 homr/resize.py；PIL 的重採樣移植自 Pillow 12.3.0 src/libImaging/Resample.c
// （precompute_coeffs / normalize_coeffs_8bpc / ImagingResampleHorizontal_8bpc /
//   ImagingResampleVertical_8bpc / ImagingResampleInner）。
#include "seg/resize.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

namespace homr {

namespace {

constexpr int PRECISION_BITS = 32 - 8 - 2;

// Resample.c: bicubic_filter（a = -0.5）
inline double bicubic_filter(double x) {
  const double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}
constexpr double BICUBIC_SUPPORT = 2.0;

inline uint8_t clip8(int in) {
  int v = in >> PRECISION_BITS;  // 算術右移（與 C 相同）
  if (v < 0) return 0;
  if (v > 255) return 255;
  return static_cast<uint8_t>(v);
}

// Resample.c: precompute_coeffs；回傳 ksize，bounds 為 (xmin, xmax) 配對
int precompute_coeffs(int inSize, float in0, float in1, int outSize, std::vector<int>& bounds,
                      std::vector<double>& kk) {
  double support, scale, filterscale;
  filterscale = scale = static_cast<double>(in1 - in0) / outSize;
  if (filterscale < 1.0) filterscale = 1.0;
  support = BICUBIC_SUPPORT * filterscale;
  int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  kk.assign(static_cast<size_t>(outSize) * ksize, 0.0);
  bounds.assign(static_cast<size_t>(outSize) * 2, 0);
  double inv_filterscale = 1.0 / filterscale;
  for (int xx = 0; xx < outSize; xx++) {
    double center = in0 + (xx + 0.5) * scale;
    double ww = 0.0;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    double* k = &kk[static_cast<size_t>(xx) * ksize];
    int x;
    for (x = 0; x < xmax; x++) {
      double w = bicubic_filter((x + xmin - center + 0.5) * inv_filterscale);
      k[x] = w;
      ww += w;
    }
    if (ww != 0.0) {
      for (x = 0; x < xmax; x++) k[x] /= ww;
    }
    for (; x < ksize; x++) k[x] = 0;
    bounds[xx * 2 + 0] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return ksize;
}

// Resample.c: normalize_coeffs_8bpc
std::vector<int32_t> normalize_coeffs_8bpc(const std::vector<double>& prekk) {
  std::vector<int32_t> kk(prekk.size());
  for (size_t x = 0; x < prekk.size(); x++) {
    if (prekk[x] < 0)
      kk[x] = static_cast<int>(-0.5 + prekk[x] * (1 << PRECISION_BITS));
    else
      kk[x] = static_cast<int>(0.5 + prekk[x] * (1 << PRECISION_BITS));
  }
  return kk;
}

// 水平方向：out 列 yy 取自 in 列 yy + offset
void resample_horizontal(cv::Mat& out, const cv::Mat& in, int offset, int ksize,
                         const std::vector<int>& bounds, const std::vector<double>& prekk) {
  auto kk = normalize_coeffs_8bpc(prekk);
  const int cn = in.channels();
  const int xsize = out.cols, ysize = out.rows;
  for (int yy = 0; yy < ysize; yy++) {
    const uint8_t* lineIn = in.ptr<uint8_t>(yy + offset);
    uint8_t* lineOut = out.ptr<uint8_t>(yy);
    for (int xx = 0; xx < xsize; xx++) {
      int xmin = bounds[xx * 2 + 0];
      int xmax = bounds[xx * 2 + 1];
      const int32_t* k = &kk[static_cast<size_t>(xx) * ksize];
      for (int c = 0; c < cn; ++c) {
        int ss = 1 << (PRECISION_BITS - 1);
        for (int x = 0; x < xmax; x++) ss += lineIn[(x + xmin) * cn + c] * k[x];
        lineOut[xx * cn + c] = clip8(ss);
      }
    }
  }
}

void resample_vertical(cv::Mat& out, const cv::Mat& in, int ksize, const std::vector<int>& bounds,
                       const std::vector<double>& prekk) {
  auto kk = normalize_coeffs_8bpc(prekk);
  const int cn = in.channels();
  const int rowlen = out.cols * cn;
  std::vector<int> ss(rowlen);
  for (int yy = 0; yy < out.rows; yy++) {
    const int32_t* k = &kk[static_cast<size_t>(yy) * ksize];
    int ymin = bounds[yy * 2 + 0];
    int ymax = bounds[yy * 2 + 1];
    std::fill(ss.begin(), ss.end(), 1 << (PRECISION_BITS - 1));
    for (int y = 0; y < ymax; y++) {
      const uint8_t* lineIn = in.ptr<uint8_t>(y + ymin);
      const int32_t kv = k[y];
      for (int i = 0; i < rowlen; ++i) ss[i] += lineIn[i] * kv;
    }
    uint8_t* lineOut = out.ptr<uint8_t>(yy);
    for (int i = 0; i < rowlen; ++i) lineOut[i] = clip8(ss[i]);
  }
}

}  // namespace

cv::Mat pil_resize_bicubic(const cv::Mat& image, cv::Size size) {
  CV_Assert(image.depth() == CV_8U);
  const int xsize = size.width, ysize = size.height;
  if (image.cols == xsize && image.rows == ysize) return image.clone();
  const int type = image.type();
  // ImagingResampleInner（box = (0, 0, w, h)）
  bool need_horizontal = xsize != image.cols;
  bool need_vertical = ysize != image.rows;

  std::vector<int> bounds_vert;
  std::vector<double> kk_vert;
  int ksize_vert = precompute_coeffs(image.rows, 0.0f, static_cast<float>(image.rows), ysize,
                                     bounds_vert, kk_vert);
  int ybox_first = bounds_vert[0];
  int ybox_last = bounds_vert[ysize * 2 - 2] + bounds_vert[ysize * 2 - 1];

  cv::Mat cur = image;
  if (need_horizontal) {
    std::vector<int> bounds_horiz;
    std::vector<double> kk_horiz;
    int ksize_horiz = precompute_coeffs(image.cols, 0.0f, static_cast<float>(image.cols), xsize,
                                        bounds_horiz, kk_horiz);
    for (int i = 0; i < ysize; i++) bounds_vert[i * 2] -= ybox_first;
    cv::Mat tmp(ybox_last - ybox_first, xsize, type);
    resample_horizontal(tmp, image, ybox_first, ksize_horiz, bounds_horiz, kk_horiz);
    cur = tmp;
  }
  if (need_vertical) {
    cv::Mat out(ysize, cur.cols, type);
    resample_vertical(out, cur, ksize_vert, bounds_vert, kk_vert);
    return out;
  }
  return cur.data == image.data ? image.clone() : cur;
}

cv::Size calc_target_image_size(int width, int height) {
  const int target_width = 1920;
  if (width == target_width) return {width, height};
  double ratio = static_cast<double>(target_width) / width;
  int tar_h = static_cast<int>(std::nearbyint(height * ratio));
  return {target_width, tar_h};
}

cv::Mat resize_image(const cv::Mat& image) {
  cv::Size t = calc_target_image_size(image.cols, image.rows);
  if (t.width == image.cols && t.height == image.rows) return image;
  return pil_resize_bicubic(image, t);
}

}  // namespace homr
