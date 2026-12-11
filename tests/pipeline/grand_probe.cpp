// 除錯工具（拍譜成聲擴充用）：只跑到分組與 repair_systems，印出大譜表補救的證據與最後的系統結構。
// 用法：HOMR_GRAND_DEBUG=1 grand_probe [--rescue] <影像>...
#include <cstring>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

#include "geom/detect_staffs.h"
#include "geom/system_repair.h"
#include "seg/preprocess.h"

int main(int argc, char** argv) {
  homr::DetectOptions opt;
  opt.drop_short_interleaved_staffs = true;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--rescue") == 0) { opt.rescue_grand_staffs = true; continue; }
    if (std::strcmp(argv[i], "--no-drop-short") == 0) { opt.drop_short_interleaved_staffs = false; continue; }
    cv::Mat img = cv::imread(argv[i], cv::IMREAD_COLOR);
    std::cerr << "== " << argv[i] << "\n";
    try {
      homr::SegDetail seg = homr::load_and_preprocess_predictions_detail(img, homr::SegOptions{});
      homr::InputPredictions pred = seg.filtered;
      auto single = homr::detect_single_staffs(pred, opt);
      auto ms = homr::repair_systems(homr::group_staffs(pred, single.staffs, nullptr, opt));
      std::cerr << "SYSTEMS";
      for (const auto& m : ms) {
        std::cerr << " [";
        for (const auto& s : m.staffs) std::cerr << (s->is_grandstaff ? "G" : "s");
        std::cerr << (m.certain ? "!" : "") << "]";
      }
      std::cerr << "\n";
    } catch (const std::exception& e) {
      std::cerr << "error " << e.what() << "\n";
    }
  }
}
