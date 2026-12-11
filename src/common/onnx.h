// homr C++ 移植：ONNX Runtime 共用環境。
#pragma once

#include <onnxruntime_cxx_api.h>

#include <memory>
#include <string>

namespace homr {

// 全程式共用一個 Ort::Env。
Ort::Env& ort_env();

// 依設定建立 session。model_path 為 .onnx 檔絕對路徑。
// use_coreml：iOS 上可嘗試 CoreML EP（預設 false，CPU EP 才能跟 Python golden 逐位元比對）。
std::unique_ptr<Ort::Session> make_session(const std::string& model_path, bool use_coreml = false,
                                           int intra_threads = 0);

// 模型檔目錄：環境變數 HOMR_MODELS_DIR 優先，否則 <HOMR_WORKSPACE_DIR>/models（桌面測試用）。
// iOS 端由 set_models_dir() 指定 App bundle 內路徑。
std::string models_dir();
void set_models_dir(const std::string& dir);

}  // namespace homr
