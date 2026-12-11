// 對應 homr/segmentation/inference_segnet.py 與 segmentation/config.py
#pragma once

#include <onnxruntime_cxx_api.h>

#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace homr {

// 對應 segmentation/config.py（只保留 C++ 需要的資訊）
inline constexpr const char* kSegnetModelFile = "segnet_fp16.onnx";
inline constexpr const char* kSegmentationVersion = "308";

// 對應 class Segnet（只支援 fp16 模型；use_coreml 時嘗試 CoreML EP）
class Segnet {
 public:
  explicit Segnet(bool use_coreml);
  // input：N 個 (3, 320, 320) patch 的 fp16 資料（NCHW 連續），回傳 fp16 輸出 (N, 6, 320, 320)
  std::vector<Ort::Float16_t> run(const std::vector<Ort::Float16_t>& input, int64_t n,
                                  int64_t win_size);

 private:
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
};

// 取得單例 Segnet（第一次呼叫時建立；use_coreml 以第一次為準）
Segnet& segnet_instance(bool use_coreml);

// 對應 extract_patch：image 為 CV_8UC1 灰階（Python 是 GRAY2BGR 後三通道相同），
// 回傳 (win_size, win_size) patch，超出邊界以 255 補。
cv::Mat extract_patch(const cv::Mat& gray, int y, int x, int win_size);

// np.argmax(out, axis=0)：out 為單一 patch 的 (channels, win, win) fp16 輸出 → CV_32S
// 平手取第一個；NaN 視為最大（與 numpy 相同）
cv::Mat argmax_channels(const Ort::Float16_t* out, int channels, int win_size);

// 對應 merge_patches：patches 為 CV_32S 的 argmax 結果
cv::Mat merge_patches(const std::vector<cv::Mat>& patches, cv::Size image_shape, int win_size,
                      int step_size);

// 對應 inference 的回傳（staff, symbols, stems_rests, notehead, clefs_keys），皆為 0/1 CV_8UC1
struct SegnetResult {
  cv::Mat staff, symbols, stems_rests, notehead, clefs_keys;
  cv::Mat merged;          // CV_32S 類別圖（除錯用）
  double segnet_seconds = 0;  // 純模型推論耗時
};

// 對應 inference；image_org 為 CV_8UC1（CLAHE 後灰階）
SegnetResult inference(const cv::Mat& image_org, bool use_coreml, int batch_size, int step_size,
                       int win_size);

// 除錯用：若設定此回呼，每個 batch 的 fp16 輸出會傳出（用來與 Python logits 比對）
using SegnetOutputHook = void (*)(const std::vector<Ort::Float16_t>& out, int64_t n);
void set_segnet_output_hook(SegnetOutputHook hook);

}  // namespace homr
