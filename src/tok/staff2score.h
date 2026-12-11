// homr C++ 移植：對應 homr/transformer/staff2score.py
#pragma once

#include <memory>
#include <opencv2/core.hpp>
#include <vector>

#include "tok/configs.h"
#include "tok/decoder_inference.h"
#include "tok/encoder_inference.h"
#include "tok/vocabulary.h"

namespace homr {

// Python ConvertToArray：灰階 uint8 影像 -> [1,1,H,W] float32，(x/255 - 0.7931)/0.1738（以 double 計算後轉 float）
std::vector<float> convert_to_array(const cv::Mat& gray);

struct Staff2ScoreTiming {
  double encoder_ms = 0;
  double decoder_ms = 0;
  int decoder_steps = 0;
};

class Staff2Score {
 public:
  explicit Staff2Score(bool encoder_use_coreml = false);
  explicit Staff2Score(const TransformerConfig& config);
  // staff_image：送進 transformer 的灰階影像（CV_8UC1，256x1280，即 prepare_staff_image 的輸出）
  std::vector<EncodedSymbol> predict(const cv::Mat& staff_image);
  const Staff2ScoreTiming& last_timing() const { return timing_; }

  // 除錯：最近一次 predict 的 encoder 輸出；以及每步 decoder 的回呼
  std::vector<float> last_context;
  std::function<void(const DecoderStepDebug&)> on_decoder_step;

 private:
  TransformerConfig config_;
  std::unique_ptr<Encoder> encoder_;
  std::unique_ptr<ScoreDecoder> decoder_;
  Staff2ScoreTiming timing_;
};

}  // namespace homr
