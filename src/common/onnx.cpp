#include "common/onnx.h"

#include <cstdlib>

#include <unordered_map>

namespace homr {

namespace {
std::string g_models_dir;
}

Ort::Env& ort_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "homr");
  return env;
}

std::unique_ptr<Ort::Session> make_session(const std::string& model_path, bool use_coreml,
                                           int intra_threads) {
  Ort::SessionOptions opts;
  opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (intra_threads > 0) opts.SetIntraOpNumThreads(intra_threads);
  if (use_coreml) {
    // 以字串 API 加入 CoreML EP（執行期解析；Mac 靜態庫沒編進 CoreML 時會丟例外）
    std::unordered_map<std::string, std::string> po{{"ModelFormat", "MLProgram"},
                                                     {"MLComputeUnits", "ALL"}};
    opts.AppendExecutionProvider("CoreML", po);
  }
  return std::make_unique<Ort::Session>(ort_env(), model_path.c_str(), opts);
}

std::string models_dir() {
  if (!g_models_dir.empty()) return g_models_dir;
  if (const char* env = std::getenv("HOMR_MODELS_DIR")) return env;
#ifdef HOMR_ROOT
  return std::string(HOMR_ROOT) + "/models";
#else
  return "models";
#endif
}

void set_models_dir(const std::string& dir) { g_models_dir = dir; }

}  // namespace homr
