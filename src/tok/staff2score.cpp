// homr C++ 移植：對應 homr/transformer/staff2score.py
#include "tok/staff2score.h"

#include <chrono>
#include <stdexcept>

namespace homr {

std::vector<float> convert_to_array(const cv::Mat& gray) {
  if (gray.type() != CV_8UC1) throw std::invalid_argument("Staff2Score expects a CV_8UC1 image");
  const double mean = 0.7931, std = 0.1738;
  std::vector<float> out(static_cast<size_t>(gray.rows) * gray.cols);
  size_t k = 0;
  for (int y = 0; y < gray.rows; ++y) {
    const uint8_t* row = gray.ptr<uint8_t>(y);
    for (int x = 0; x < gray.cols; ++x) {
      double arr = static_cast<double>(row[x]) / 255.0;
      out[k++] = static_cast<float>((arr - mean) / std);
    }
  }
  return out;
}

Staff2Score::Staff2Score(bool encoder_use_coreml) {
  config_.use_coreml_encoder = encoder_use_coreml;
  encoder_ = std::make_unique<Encoder>(config_);
  decoder_ = get_decoder(config_);
}

Staff2Score::Staff2Score(const TransformerConfig& config) : config_(config) {
  encoder_ = std::make_unique<Encoder>(config_);
  decoder_ = get_decoder(config_);
}

std::vector<EncodedSymbol> Staff2Score::predict(const cv::Mat& staff_image) {
  if (staff_image.rows != config_.max_height || staff_image.cols != config_.max_width)
    throw std::invalid_argument("Staff2Score expects a 256x1280 staff image");
  auto x = convert_to_array(staff_image);
  using clock = std::chrono::steady_clock;
  auto t0 = clock::now();
  std::vector<int64_t> shape;
  last_context = encoder_->generate(x, &shape);
  auto t1 = clock::now();
  auto out = decoder_->generate(last_context, shape.size() >= 2 ? shape[1] : 1, on_decoder_step);
  auto t2 = clock::now();
  timing_.encoder_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  timing_.decoder_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  timing_.decoder_steps = decoder_->last_steps();
  return out;
}

}  // namespace homr
