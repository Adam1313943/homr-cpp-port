// seg 模組比對程式：與 golden/<樣本>/ 的 01/02/03 影像逐像素比對，並量測耗時。
// 用法：seg_compare [樣本...]（預設 tabi chorale melody）
// 環境變數：
//   SEG_REF_DIR=<dir>      若 <dir>/<樣本>/ 有 py_decoded.png、py_autocrop.png、py_resized.png，一併比對
//   SEG_DUMP_LOGITS=<dir>  把 segnet fp16 輸出存成 <dir>/<樣本>_cpp_logits.f16（原始 bytes）
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

#include "seg/autocrop.h"
#include "seg/color_adjust.h"
#include "seg/inference_segnet.h"
#include "seg/noise_filtering.h"
#include "seg/preprocess.h"
#include "seg/resize.h"

using namespace homr;

namespace {

std::ofstream* g_logits = nullptr;
void dump_hook(const std::vector<Ort::Float16_t>& out, int64_t) {
  if (g_logits) g_logits->write(reinterpret_cast<const char*>(out.data()), out.size() * 2);
}

// 回傳不同像素數（多通道時任一通道不同即算）；尺寸不同回傳 -1
long diff_pixels(const cv::Mat& a, const cv::Mat& b) {
  if (a.empty() || b.empty() || a.size() != b.size() || a.type() != b.type()) return -1;
  cv::Mat d;
  cv::absdiff(a, b, d);
  if (d.channels() > 1) {
    std::vector<cv::Mat> ch;
    cv::split(d, ch);
    cv::Mat m = ch[0].clone();
    for (size_t i = 1; i < ch.size(); ++i) m |= ch[i];
    d = m;
  }
  return cv::countNonZero(d);
}

bool report(const std::string& name, const cv::Mat& mine, const cv::Mat& ref) {
  long n = diff_pixels(mine, ref);
  double total = static_cast<double>(ref.total());
  std::printf("  %-26s diff=%-8ld (%.5f%%)  size %dx%d vs %dx%d\n", name.c_str(), n,
              n < 0 ? -1.0 : 100.0 * n / total, mine.cols, mine.rows, ref.cols, ref.rows);
  return n == 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string root = std::string(HOMR_ROOT) + "/golden/";
  std::vector<std::string> samples;
  for (int i = 1; i < argc; ++i) samples.push_back(argv[i]);
  if (samples.empty()) samples = {"tabi", "chorale", "melody"};
  const char* ref_dir = std::getenv("SEG_REF_DIR");
  const char* dump_dir = std::getenv("SEG_DUMP_LOGITS");
  if (dump_dir) set_segnet_output_hook(dump_hook);

  bool all_ok = true;

  // 合成樣本（autocrop 實際裁切路徑）：SEG_REF_DIR/synth_*/
  if (ref_dir) {
    std::vector<std::filesystem::path> dirs;
    for (auto& e : std::filesystem::directory_iterator(ref_dir))
      if (e.is_directory() && e.path().filename().string().rfind("synth_", 0) == 0) dirs.push_back(e.path());
    std::sort(dirs.begin(), dirs.end());
    for (const auto& p : dirs) {
      std::printf("== %s ==\n", p.filename().string().c_str());
      cv::Mat in = cv::imread((p / "input.png").string(), cv::IMREAD_COLOR);
      cv::Point tl;
      cv::Mat crop = autocrop_with_offset(in, &tl);
      int ox = -1, oy = -1;
      if (FILE* f = std::fopen((p / "offset.txt").string().c_str(), "r")) {
        if (std::fscanf(f, "%d %d", &ox, &oy) != 2) ox = oy = -1;
        std::fclose(f);
      }
      std::printf("  top_left C++=(%d,%d) Python=(%d,%d)\n", tl.x, tl.y, ox, oy);
      all_ok &= (tl.x == ox && tl.y == oy);
      all_ok &= report("autocrop", crop, cv::imread((p / "py_autocrop.png").string(), cv::IMREAD_COLOR));
      cv::Mat res = resize_image(crop);
      all_ok &= report("resize_image(PIL)", res, cv::imread((p / "py_resized.png").string(), cv::IMREAD_COLOR));
      all_ok &= report("apply_clahe", apply_clahe(res),
                       cv::imread((p / "py_clahe.png").string(), cv::IMREAD_GRAYSCALE));
    }
    // 雜訊過濾：SEG_REF_DIR/noise_*/（py_mask.png 為 1x1 代表 Python 回傳 None）
    std::vector<std::filesystem::path> ndirs;
    for (auto& e : std::filesystem::directory_iterator(ref_dir))
      if (e.is_directory() && e.path().filename().string().rfind("noise_", 0) == 0) ndirs.push_back(e.path());
    std::sort(ndirs.begin(), ndirs.end());
    for (const auto& p : ndirs) {
      cv::Mat staff = cv::imread((p / "staff.png").string(), cv::IMREAD_GRAYSCALE);
      cv::Mat ref = cv::imread((p / "py_mask.png").string(), cv::IMREAD_GRAYSCALE);
      cv::Mat mask = create_noise_grid(staff);
      std::printf("== %s ==\n", p.filename().string().c_str());
      if (ref.total() == 1) {
        std::printf("  Python=None, C++=%s\n", mask.empty() ? "None" : "mask");
        all_ok &= mask.empty();
      } else {
        all_ok &= report("create_noise_grid", mask, ref);
      }
    }
  }
  for (const auto& s : samples) {
    const std::string dir = root + s + "/";
    std::printf("== %s ==\n", s.c_str());
    cv::Mat input = cv::imread(dir + "00_input.jpg", cv::IMREAD_COLOR);
    if (input.empty()) {
      std::printf("  無法讀取 %s\n", (dir + "00_input.jpg").c_str());
      all_ok = false;
      continue;
    }
    if (ref_dir) {
      std::string rd = std::string(ref_dir) + "/" + s + "/";
      cv::Mat py_dec = cv::imread(rd + "py_decoded.png", cv::IMREAD_UNCHANGED);
      if (!py_dec.empty()) report("00 jpeg decode", input, py_dec);
      cv::Point tl;
      cv::Mat cropped = autocrop_with_offset(input, &tl);
      cv::Mat py_crop = cv::imread(rd + "py_autocrop.png", cv::IMREAD_UNCHANGED);
      if (!py_crop.empty()) report("autocrop", cropped, py_crop);
      std::printf("  crop top_left=(%d,%d)\n", tl.x, tl.y);
      cv::Mat py_res = cv::imread(rd + "py_resized.png", cv::IMREAD_UNCHANGED);
      if (!py_res.empty()) report("resize_image(PIL)", resize_image(cropped), py_res);
    }

    std::ofstream logits;
    if (dump_dir) {
      logits.open(std::string(dump_dir) + "/" + s + "_cpp_logits.f16", std::ios::binary);
      g_logits = &logits;
    }
    // 第一次呼叫包含建立 session；再跑一次量測穩態耗時
    SegDetail d = load_and_preprocess_predictions_detail(input);
    g_logits = nullptr;
    SegDetail d2 = load_and_preprocess_predictions_detail(input);

    all_ok &= report("01_original_resized", d.raw.original,
                     cv::imread(dir + "01_original_resized.png", cv::IMREAD_COLOR));
    all_ok &= report("01_preprocessed", d.raw.preprocessed,
                     cv::imread(dir + "01_preprocessed.png", cv::IMREAD_GRAYSCALE));
    struct Item {
      const char* name;
      cv::Mat InputPredictions::*m;
    };
    const Item items[] = {{"notehead", &InputPredictions::notehead},
                          {"symbols", &InputPredictions::symbols},
                          {"staff", &InputPredictions::staff},
                          {"clefs_keys", &InputPredictions::clefs_keys},
                          {"stems_rest", &InputPredictions::stems_rest}};
    for (const auto& it : items) {
      cv::Mat ref = cv::imread(dir + "02_raw_" + it.name + ".png", cv::IMREAD_GRAYSCALE);
      all_ok &= report(std::string("02_raw_") + it.name, d.raw.*(it.m) * 255, ref);
    }
    for (const auto& it : items) {
      cv::Mat ref = cv::imread(dir + "03_filtered_" + it.name + ".png", cv::IMREAD_GRAYSCALE);
      all_ok &= report(std::string("03_filtered_") + it.name, d.filtered.*(it.m) * 255, ref);
    }
    if (ref_dir) {
      std::ifstream lf(std::string(ref_dir) + "/" + s + "/py_logits.f16", std::ios::binary | std::ios::ate);
      if (lf) {
        const size_t bytes = lf.tellg();
        lf.seekg(0);
        std::vector<Ort::Float16_t> lg(bytes / 2);
        lf.read(reinterpret_cast<char*>(lg.data()), bytes);
        const size_t per = 6ull * 320 * 320;
        std::vector<cv::Mat> data;
        for (size_t i = 0; i * per < lg.size(); ++i) data.push_back(argmax_channels(lg.data() + i * per, 6, 320));
        cv::Mat merged = merge_patches(data, d.raw.staff.size(), 320, 320);
        long total = 0;
        const std::pair<int, const char*> cls[] = {{1, "stems_rest"}, {2, "notehead"}, {3, "clefs_keys"}, {4, "staff"}, {5, "symbols"}};
        for (auto [k, n] : cls) {
          cv::Mat m = (merged == k);
          total += diff_pixels(m, cv::imread(dir + "02_raw_" + n + ".png", cv::IMREAD_GRAYSCALE));
        }
        std::printf("  [Python logits → C++ argmax/merge] 與 golden 02_raw 不同像素總和=%ld\n", total);
        all_ok &= total == 0;
      }
    }
    // point mapping 檢查
    auto tl = d.to_input_image({0, 0});
    auto br = d.to_input_image({static_cast<double>(d.raw.staff.cols), static_cast<double>(d.raw.staff.rows)});
    std::printf("  mapping: (0,0)->(%.2f,%.2f)  (W,H)->(%.2f,%.2f)\n", tl.x, tl.y, br.x,
                br.y);
    for (const SegDetail* x : {&d, &d2}) {
      std::printf("  %s: autocrop %.3fs resize %.3fs clahe %.3fs segnet(含切塊/argmax/合併) %.3fs "
                  "[模型 %.3fs] filter %.3fs\n",
                  x == &d ? "首次(含建 session)" : "第二次",
                  x->t_autocrop, x->t_resize, x->t_clahe, x->t_segnet_total, x->t_segnet_model,
                  x->t_filter);
    }
  }
  std::printf(all_ok ? "ALL MATCH\n" : "SOME DIFFERENCES\n");
  return all_ok ? 0 : 1;
}
