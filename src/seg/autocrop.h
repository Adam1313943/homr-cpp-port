// 對應 homr/autocrop.py
#pragma once

#include <opencv2/core.hpp>

namespace homr {

// 對應 autocrop_with_offset：回傳裁切（並把紙張外背景塗成紙色）後的影像，
// top_left 為裁切左上角在原圖中的座標 (x, y)。
cv::Mat autocrop_with_offset(const cv::Mat& img, cv::Point* top_left = nullptr);

// 對應 autocrop
cv::Mat autocrop(const cv::Mat& img);

}  // namespace homr
