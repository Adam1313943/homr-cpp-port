#include "geom/image_utils.h"

#include <algorithm>
#include <cmath>

namespace homr {

namespace {
// _limit_x / _limit_y：max(0, min(size - 1, int(round(v))))
int limit(int size, double v) {
  long r = static_cast<long>(std::nearbyint(v));
  return static_cast<int>(std::max(0L, std::min(static_cast<long>(size - 1), r)));
}
}  // namespace

cv::Mat crop_image_and_return_new_top(const cv::Mat& image, double x1, double y1, double x2,
                                      double y2, cv::Point& new_top) {
  double x_min = std::min(x1, x2);
  double x_max = std::max(x1, x2);
  double y_min = std::min(y1, y2);
  double y_max = std::max(y1, y2);
  int x1l = limit(image.cols, x_min);
  int y1l = limit(image.rows, y_min);
  int x2l = limit(image.cols, x_max);
  int y2l = limit(image.rows, y_max);
  new_top = cv::Point(x1l, y1l);
  // 由於已裁切至 [0, size-1]，numpy slice 不會出現負索引
  int w = std::max(0, x2l - x1l);
  int h = std::max(0, y2l - y1l);
  return image(cv::Rect(x1l, y1l, w, h));
}

cv::Mat crop_image(const cv::Mat& image, double x1, double y1, double x2, double y2) {
  cv::Point ignored;
  return crop_image_and_return_new_top(image, x1, y1, x2, y2, ignored);
}

}  // namespace homr
