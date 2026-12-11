// 對應 homr/main.py：get_predictions、load_and_preprocess_predictions
#include "seg/preprocess.h"

#include <chrono>
#include <opencv2/imgproc.hpp>

#include "seg/autocrop.h"
#include "seg/color_adjust.h"
#include "seg/inference_segnet.h"
#include "seg/noise_filtering.h"
#include "seg/resize.h"

namespace homr {

namespace {
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}
cv::Mat resize_to(const cv::Mat& m, cv::Size s) {
  cv::Mat out;
  cv::resize(m, out, s);  // 預設 INTER_LINEAR，與 cv2.resize 相同
  return out;
}
}  // namespace

InputPredictions get_predictions(const cv::Mat& original, const cv::Mat& preprocessed,
                                 bool use_coreml, double* segnet_model_seconds) {
  // extract(preprocessed, step_size=320)：batch_size=8、win_size=320
  SegnetResult r = inference(preprocessed, use_coreml, 8, 320, 320);
  if (segnet_model_seconds) *segnet_model_seconds = r.segnet_seconds;
  const cv::Size s(r.staff.cols, r.staff.rows);
  // extract 內對 preprocessed 的 resize 結果在 get_predictions 未被使用，故省略；
  // 這裡對應 get_predictions 的兩次 cv2.resize（尺寸相同時等同複製）
  InputPredictions p;
  p.original = resize_to(original, s);
  p.preprocessed = resize_to(preprocessed, s);
  p.notehead = r.notehead;
  p.symbols = r.symbols;
  p.staff = r.staff;
  p.clefs_keys = r.clefs_keys;
  p.stems_rest = r.stems_rests;
  return p;
}

SegDetail load_and_preprocess_predictions_detail(const cv::Mat& bgr, const SegOptions& opt) {
  SegDetail d;
  auto t0 = Clock::now();
  cv::Point tl;
  cv::Mat image = autocrop_with_offset(bgr, &tl);
  d.crop_top_left = tl;
  d.cropped_size = image.size();
  auto t1 = Clock::now();
  image = resize_image(image);
  auto t2 = Clock::now();
  cv::Mat preprocessed = apply_clahe(image);
  auto t3 = Clock::now();
  d.raw = get_predictions(image, preprocessed, opt.use_coreml, &d.t_segnet_model);
  auto t4 = Clock::now();
  d.to_input_image =
      chain({undo_resize(d.cropped_size.height, d.cropped_size.width,
                         d.raw.preprocessed.rows, d.raw.preprocessed.cols),
             undo_crop(tl.x, tl.y)});
  d.filtered = filter_predictions(d.raw);
  auto t5 = Clock::now();
  d.t_autocrop = secs(t0, t1);
  d.t_resize = secs(t1, t2);
  d.t_clahe = secs(t2, t3);
  d.t_segnet_total = secs(t3, t4);
  d.t_filter = secs(t4, t5);
  return d;
}

InputPredictions load_and_preprocess_predictions(const cv::Mat& bgr, const SegOptions& opt) {
  return load_and_preprocess_predictions_detail(bgr, opt).filtered;
}

}  // namespace homr
