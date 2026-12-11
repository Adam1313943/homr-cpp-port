// 對應 homr/noise_filtering.py（不含 debug 影像）
#pragma once

#include <opencv2/core.hpp>

#include "common/types.h"

namespace homr {

// 對應 estimate_noise
double estimate_noise(const cv::Mat& gray);

// 對應 create_noise_grid：回傳空 Mat 表示 Python 的 None（不過濾）
cv::Mat create_noise_grid(const cv::Mat& gray);

// 對應 filter_predictions
InputPredictions filter_predictions(const InputPredictions& prediction);

}  // namespace homr
