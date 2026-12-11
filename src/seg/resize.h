// 對應 homr/resize.py
#pragma once

#include <opencv2/core.hpp>

namespace homr {

// 對應 calc_target_image_size：固定寬 1920、保持比例（銀行家捨入）
cv::Size calc_target_image_size(int width, int height);

// 對應 resize_image：PIL Image.resize（預設 BICUBIC）的逐位元移植。
// 支援 CV_8UC1 / CV_8UC3 / CV_8UC4（各通道獨立）。
cv::Mat resize_image(const cv::Mat& image);

// PIL ImagingResample（BICUBIC、box 為整張圖）的移植，可供其他模組使用。
cv::Mat pil_resize_bicubic(const cv::Mat& image, cv::Size size);

}  // namespace homr
