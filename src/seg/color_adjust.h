// 對應 homr/color_adjust.py
#pragma once

#include <opencv2/core.hpp>

namespace homr {

// 對應 apply_clahe：BGR → 灰階 → CLAHE(clipLimit=1.0, tile 8x8)
cv::Mat apply_clahe(const cv::Mat& bgr);

}  // namespace homr
