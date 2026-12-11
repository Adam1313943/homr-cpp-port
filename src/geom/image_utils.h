// 對應 homr/image_utils.py
#pragma once

#include <opencv2/core.hpp>

namespace homr {

// crop_image_and_return_new_top：回傳 ROI（與 numpy slice 一樣是 view，不複製）與新的左上角
cv::Mat crop_image_and_return_new_top(const cv::Mat& image, double x1, double y1, double x2,
                                      double y2, cv::Point& new_top);

cv::Mat crop_image(const cv::Mat& image, double x1, double y1, double x2, double y2);

}  // namespace homr
