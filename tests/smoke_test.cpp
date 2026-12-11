// 確認 OpenCV + ONNX Runtime 可連結，並列出三個模型的輸入輸出。
#include <iostream>
#include <opencv2/imgcodecs.hpp>

#include "common/onnx.h"

int main() {
  std::cout << "OpenCV " << CV_VERSION << ", ORT " << Ort::GetVersionString() << "\n";
  for (const char* name : {"segnet_fp16.onnx", "encoder.onnx", "decoder.onnx"}) {
    auto s = homr::make_session(homr::models_dir() + "/" + name);
    Ort::AllocatorWithDefaultOptions alloc;
    std::cout << name << "\n";
    for (size_t i = 0; i < s->GetInputCount(); ++i) {
      auto ti = s->GetInputTypeInfo(i);
      auto info = ti.GetTensorTypeAndShapeInfo();
      std::cout << "  in  " << s->GetInputNameAllocated(i, alloc).get() << " type=" << info.GetElementType()
                << " shape=[";
      for (auto d : info.GetShape()) std::cout << d << ",";
      std::cout << "]\n";
    }
    for (size_t i = 0; i < s->GetOutputCount(); ++i) {
      auto ti = s->GetOutputTypeInfo(i);
      auto info = ti.GetTensorTypeAndShapeInfo();
      std::cout << "  out " << s->GetOutputNameAllocated(i, alloc).get() << " type=" << info.GetElementType()
                << " shape=[";
      for (auto d : info.GetShape()) std::cout << d << ",";
      std::cout << "]\n";
    }
  }
}
