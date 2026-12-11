// homr C++ 移植：對應 homr/transformer/decoder_inference.py（ScoreDecoder，greedy 解碼 + KV cache）。
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common/onnx.h"
#include "tok/configs.h"
#include "tok/vocabulary.h"

namespace homr {

// 除錯用：每一步 decoder 的 logits（依序 rhythms, pitchs, lifts, positions, articulations, slurs）與 attention
struct DecoderStepDebug {
  int step;
  std::vector<std::vector<float>> logits;
  std::vector<float> attention;
};

class ScoreDecoder {
 public:
  ScoreDecoder(std::unique_ptr<Ort::Session> net, const TransformerConfig& config);
  // context：encoder 輸出 [1, context_len, 512]（攤平）
  std::vector<EncodedSymbol> generate(const std::vector<float>& context, int64_t context_len,
                                      const std::function<void(const DecoderStepDebug&)>& on_step = nullptr);
  int last_steps() const { return last_steps_; }

 private:
  std::unique_ptr<Ort::Session> net_;
  TransformerConfig config_;
  std::vector<std::string> output_names_;
  int last_steps_ = 0;
};

std::unique_ptr<ScoreDecoder> get_decoder(const TransformerConfig& config);

}  // namespace homr
