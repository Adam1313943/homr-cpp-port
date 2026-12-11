#include "seg/color_adjust.h"

#include <opencv2/imgproc.hpp>

namespace homr {

cv::Mat apply_clahe(const cv::Mat& bgr) {
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  auto clahe = cv::createCLAHE(1.0, cv::Size(8, 8));
  cv::Mat out;
  clahe->apply(gray, out);
  return out;
}

}  // namespace homr
