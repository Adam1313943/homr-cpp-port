// homr C++ 移植：對應 homr/transformer/encoder_inference.py
#include "tok/encoder_inference.h"

#include <stdexcept>

namespace homr {

Encoder::Encoder(const TransformerConfig& config) : config_(config) {
  std::string path = config.encoder_path.empty() ? models_dir() + "/encoder.onnx" : config.encoder_path;
  session_ = make_session(path, config.use_coreml_encoder);
  Ort::AllocatorWithDefaultOptions alloc;
  input_name_ = session_->GetInputNameAllocated(0, alloc).get();
  output_name_ = session_->GetOutputNameAllocated(0, alloc).get();
}

std::vector<float> Encoder::generate(const std::vector<float>& x, std::vector<int64_t>* out_shape) {
  const int64_t shape[4] = {1, config_.channels, config_.max_height, config_.max_width};
  if (x.size() != static_cast<size_t>(shape[1] * shape[2] * shape[3]))
    throw std::invalid_argument("Encoder input has wrong size");
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(x.data()), x.size(), shape, 4);
  const char* in_names[] = {input_name_.c_str()};
  const char* out_names[] = {output_name_.c_str()};
  auto outputs = session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
  auto info = outputs[0].GetTensorTypeAndShapeInfo();
  const float* data = outputs[0].GetTensorData<float>();
  if (out_shape) *out_shape = info.GetShape();
  return std::vector<float>(data, data + info.GetElementCount());
}

}  // namespace homr
