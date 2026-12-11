// seg 模組對外介面：對應 homr/main.py 的 get_predictions 與 load_and_preprocess_predictions
#pragma once

#include <opencv2/core.hpp>

#include "common/types.h"
#include "seg/point_mapping.h"

namespace homr {

struct SegOptions {
  bool use_coreml = false;
};

// 對應 load_and_preprocess_predictions：autocrop → resize → CLAHE → segnet →
// resize original/preprocessed → filter_predictions。
// 回傳值「不含」make_lines_stronger（那由 geom 模組做）。mask 為 0/1 的 CV_8UC1。
InputPredictions load_and_preprocess_predictions(const cv::Mat& bgr, const SegOptions& opt = {});

// 詳細版：額外提供 filter 前的結果、point mapping 與耗時（比對／除錯用）
struct SegDetail {
  InputPredictions raw;       // get_predictions 的結果（filter_predictions 之前）
  InputPredictions filtered;  // filter_predictions 之後（= load_and_preprocess_predictions 回傳）
  cv::Point crop_top_left;    // autocrop 左上角
  cv::Size cropped_size;      // autocrop 後尺寸
  PointMapping to_input_image;  // mask 座標 → 原圖座標
  double t_autocrop = 0, t_resize = 0, t_clahe = 0, t_segnet_total = 0, t_segnet_model = 0,
         t_filter = 0;  // 秒
};
SegDetail load_and_preprocess_predictions_detail(const cv::Mat& bgr, const SegOptions& opt = {});

// 對應 get_predictions（preprocessed 為 CLAHE 後灰階）
InputPredictions get_predictions(const cv::Mat& original, const cv::Mat& preprocessed,
                                 bool use_coreml, double* segnet_model_seconds = nullptr);

}  // namespace homr
