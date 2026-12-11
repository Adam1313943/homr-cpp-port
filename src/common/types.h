// homr C++ 移植：跨模組共用的資料型別。
// 對應 Python homr v0.7.1 的 homr/model.py::InputPredictions。
#pragma once

#include <opencv2/core.hpp>

namespace homr {

// 分割模型（segnet）輸出 + 前處理影像，全部同一尺寸。
// 對應 homr.model.InputPredictions。
// 各 mask 為 CV_8UC1，值 0/1（與 Python 的 .astype(np.uint8) 一致，不是 0/255）。
struct InputPredictions {
  cv::Mat original;      // CV_8UC3 BGR，resize 到 mask 尺寸
  cv::Mat preprocessed;  // CV_8UC1，CLAHE 後灰階，resize 到 mask 尺寸
  cv::Mat notehead;      // CV_8UC1 0/1
  cv::Mat symbols;       // CV_8UC1 0/1
  cv::Mat staff;         // CV_8UC1 0/1
  cv::Mat clefs_keys;    // CV_8UC1 0/1
  cv::Mat stems_rest;    // CV_8UC1 0/1
};

}  // namespace homr
