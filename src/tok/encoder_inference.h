// homr C++ 移植：對應 homr/transformer/encoder_inference.py（fp32 CPU，或選用 CoreML EP）。
#pragma once

#include <memory>
#include <vector>

#include "common/onnx.h"
#include "tok/configs.h"

namespace homr {

class Encoder {
 public:
  explicit Encoder(const TransformerConfig& config);
  // x：[1,1,max_height,max_width] float32；回傳 [1,1280,512] float32（攤平）
  std::vector<float> generate(const std::vector<float>& x, std::vector<int64_t>* out_shape = nullptr);

 private:
  TransformerConfig config_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_, output_name_;
};

}  // namespace homr
