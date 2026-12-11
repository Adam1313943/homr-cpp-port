// 用法：homr_cli [--no-drop-short] [--no-grand-rescue] [--no-skip-failed-staffs] <輸入圖1> [輸入圖2 ...] <輸出.musicxml>
// 多張圖依序視為同一份樂譜的各頁，合併成一份 MusicXML。
// --no-drop-short：關閉拍譜成聲擴充的 drop_short_interleaved_staffs，與 Python homr 1.0.0 忠實比對用
//                  （也可設環境變數 HOMR_DROP_SHORT=0）。
// --no-grand-rescue：關閉拍譜成聲擴充的大譜表補救（rescue_grand_staffs），與 Python 忠實比對用
//                  （也可設環境變數 HOMR_GRAND_RESCUE=0）。
// --no-skip-failed-staffs：關閉拍譜成聲擴充的單行容錯（skip_failed_staffs），某一行出錯時整頁失敗，
//                  與 Python 忠實比對用（也可設環境變數 HOMR_SKIP_FAILED_STAFFS=0）。
// 三個擴充都關閉時，輸出與 Python homr 1.0.0 一致。
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

#include "pipeline/pipeline.h"

int main(int argc, char** argv) {
  homr::PipelineOptions options;
  if (const char* env = std::getenv("HOMR_DROP_SHORT"); env && std::strcmp(env, "0") == 0)
    options.drop_short_interleaved_staffs = false;
  if (const char* env = std::getenv("HOMR_GRAND_RESCUE"); env && std::strcmp(env, "0") == 0)
    options.rescue_grand_staffs = false;
  if (const char* env = std::getenv("HOMR_SKIP_FAILED_STAFFS"); env && std::strcmp(env, "0") == 0)
    options.skip_failed_staffs = false;
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-drop-short") == 0)
      options.drop_short_interleaved_staffs = false;
    else if (std::strcmp(argv[i], "--no-grand-rescue") == 0)
      options.rescue_grand_staffs = false;
    else if (std::strcmp(argv[i], "--no-skip-failed-staffs") == 0)
      options.skip_failed_staffs = false;
    else
      args.push_back(argv[i]);
  }
  if (args.size() < 2) {
    std::cerr << "usage: homr_cli [--no-drop-short] [--no-grand-rescue] [--no-skip-failed-staffs] <image>... <out.musicxml>\n";
    return 2;
  }
  std::vector<cv::Mat> pages;
  for (size_t i = 0; i + 1 < args.size(); ++i) {
    cv::Mat img = cv::imread(args[i], cv::IMREAD_COLOR);
    if (img.empty()) {
      std::cerr << "cannot read " << args[i] << "\n";
      return 2;
    }
    pages.push_back(img);
  }
  auto t0 = std::chrono::steady_clock::now();
  try {
    auto r = homr::process_images(pages, options, [&](const std::string& stage, float f) {
      double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::cerr << "[" << s << "s " << int(f * 100) << "%] " << stage << "\n";
    });
    for (size_t i = 0; i < r.skipped_pages.size(); ++i)
      std::cerr << "skipped page " << r.skipped_pages[i] + 1 << ": " << r.skipped_reasons[i] << "\n";
    for (const auto& s : r.skipped_staffs)
      std::cerr << "skipped staff: page " << s.page + 1 << " line " << s.line << " (system " << s.system
                << ", staff " << s.staff << (s.filled_with_rests ? ", filled with rests" : ", system dropped")
                << "): " << s.reason << "\n";
    std::ofstream(args.back(), std::ios::binary) << r.musicxml;
  } catch (const homr::NoStaffDetectedError& e) {
    std::cerr << "no staff: " << e.what() << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cerr << "total " << s << " s\n";
}
