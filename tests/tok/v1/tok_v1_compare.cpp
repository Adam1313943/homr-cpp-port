// T1–T3（homr 1.0.0）比對程式：
//   T1 vocabulary_v1.json；617 權重的 09_tokens（transformer）與 09a_tromr（過濾）
//   T2 09b_numbers（read_numbers 的 staff_lines、crop、讀值與輸出 tokens）
//   T3 10_voices（以 09b 的 tokens 加上 07 的版面組裝）
// 用法：HOMR_MODELS_DIR=<workspace>/models_v1 tok_v1_compare [--skip-transformer] [--extra <dir>]... [樣本資料夾...]
//   預設樣本：golden_v1/{tabi,chorale,melody}
//   --variants <json>：number_variants.py 產生的合成測資（多小節休止路徑、crop）
//   --nokai-root <dir>：py_tokens_nokai.py 的輸出根目錄（<dir>/<樣本名>/09_tokens_NN.json）。
//     有的話 transformer 以它為準（Python 關閉 KleidiAI，與 C++ ORT 一致）；golden_v1 的 09 只列出參考差異。
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

#include "common/onnx.h"
#include "tok/number_recognition.h"
#include "tok/staff2score.h"
#include "tok/staff_parsing_tokens.h"
#include "tok/staff_parsing_tromr.h"
#include "tok/vocabulary.h"

using json = nlohmann::json;
using namespace homr;
namespace fs = std::filesystem;

namespace {

const std::string ROOT = HOMR_ROOT;
int g_failures = 0;

void fail() { g_failures++; }

json load_json(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  return json::parse(f);
}

std::string nn(const char* fmt, size_t i) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), fmt, i);
  return buf;
}

EncodedSymbol symbol_from_json(const json& j) {
  EncodedSymbol s(j["rhythm"], j["pitch"], j["lift"], j["articulation"], j["slur"], j["position"]);
  if (!j["coordinates"].is_null() && j["coordinates"].size() >= 2)
    s.coordinates = std::make_pair(j["coordinates"][0].get<double>(), j["coordinates"][1].get<double>());
  return s;
}

std::vector<EncodedSymbol> tokens_from_json(const json& j) {
  std::vector<EncodedSymbol> r;
  for (const auto& e : j) r.push_back(symbol_from_json(e));
  return r;
}

bool report_tokens(const std::string& label, const std::vector<EncodedSymbol>& mine,
                   const std::vector<EncodedSymbol>& gold, double coord_tol) {
  size_t mismatched = 0, presence = 0;
  long first = -1;
  double max_coord = 0;
  size_t n = std::min(mine.size(), gold.size());
  for (size_t i = 0; i < n; ++i) {
    if (mine[i] != gold[i]) {
      mismatched++;
      if (first < 0) first = static_cast<long>(i);
    }
    if (mine[i].coordinates.has_value() != gold[i].coordinates.has_value()) {
      presence++;
    } else if (mine[i].coordinates) {
      max_coord = std::max({max_coord, std::abs(mine[i].coordinates->first - gold[i].coordinates->first),
                            std::abs(mine[i].coordinates->second - gold[i].coordinates->second)});
    }
  }
  if (mine.size() != gold.size() && first < 0) first = static_cast<long>(n);
  bool ok = mine.size() == gold.size() && mismatched == 0 && presence == 0 && max_coord <= coord_tol;
  std::printf("  %-34s %s  len=%zu/%zu mismatched=%zu max_coord_diff=%.3g\n", label.c_str(), ok ? "OK  " : "FAIL",
              mine.size(), gold.size(), mismatched, max_coord);
  if (!ok && first >= 0) {
    size_t i = static_cast<size_t>(first);
    std::printf("    first diff at %zu: C++ '%s' vs Python '%s'\n", i, i < mine.size() ? mine[i].str().c_str() : "<end>",
                i < gold.size() ? gold[i].str().c_str() : "<end>");
  }
  if (!ok) fail();
  return ok;
}

// ---------------------------------------------------------------- T1：詞彙表
void check_vocabulary() {
  std::printf("=== vocabulary_v1.json ===\n");
  auto j = load_json(ROOT + "/models_v1/vocabulary_v1.json");
  const auto& v = vocabulary();
  std::map<std::string, const TokenDict*> branches = {{"rhythm", &v.rhythm}, {"pitch", &v.pitch},
                                                      {"lift", &v.lift},     {"position", &v.position},
                                                      {"articulation", &v.articulation}, {"slur", &v.slur}};
  for (auto& [name, dict] : branches) {
    const auto& expected = j.at(name);
    bool ok = expected.size() == dict->size();
    size_t bad = 0;
    for (auto it = expected.begin(); it != expected.end(); ++it) {
      auto f = dict->index.find(it.key());
      if (f == dict->index.end() || f->second != it.value().get<int>()) {
        if (bad < 3) std::printf("    %s: '%s' expected %d\n", name.c_str(), it.key().c_str(), it.value().get<int>());
        bad++;
      }
    }
    ok = ok && bad == 0;
    std::printf("  %-14s %s  size=%zu/%zu wrong=%zu\n", name.c_str(), ok ? "OK  " : "FAIL", dict->size(),
                expected.size(), bad);
    if (!ok) fail();
  }
  // 新函式的小測試（期望值由 Python 1.0.0 實際執行取得）
  struct Case {
    std::string got, want;
  };
  auto sb = [](const std::string& s) {
    auto [a, b] = split_slur_and_beam(s);
    return a + "|" + b;
  };
  std::vector<Case> cases = {
      {sb("."), ".|_"},
      {sb("_"), "_|_"},
      {sb("slurStart"), "slurStart|_"},
      {sb("beamStart"), "_|beamStart"},
      {sb("beamStop_slurStart_slurStop"), "slurStart_slurStop|beamStop"},
      {transpose_octaves("C4", 1), "C5"},
      {transpose_octaves("C4", -1), "C3"},
      {transpose_octaves("C10", 1), "C10"},
      {transpose_octaves("_", 1), "_"},
      {std::to_string(octaves_of_clef("clef_G2_8vb")), "-1"},
      {std::to_string(octaves_of_clef("clef_F4_8va")), "1"},
      {std::to_string(octaves_of_clef("clef_G2")), "0"},
      {std::to_string(octaves_of_shift("octaveShift_8va")), "1"},
      {std::to_string(octaves_of_shift("octaveShift_8vb")), "-1"},
      {std::to_string(octaves_of_shift("octaveShiftStop")), "0"},
      {std::to_string(has_rhythm_symbol_a_position("octaveShiftStop")), "1"},
      {EncodedSymbol("rest_3m").remove_tuplet().rhythm, "rest_3m"},
      {EncodedSymbol("rest_3").remove_tuplet().rhythm, "rest_2"},
      {std::to_string(EncodedSymbol("rest_6m").is_tuplet()), "0"},
  };
  size_t bad = 0;
  for (auto& c : cases)
    if (c.got != c.want) {
      std::printf("    helper mismatch: got '%s' want '%s'\n", c.got.c_str(), c.want.c_str());
      bad++;
    }
  std::printf("  %-14s %s  %zu cases\n", "helpers", bad ? "FAIL" : "OK  ", cases.size());
  if (bad) fail();
}

// ---------------------------------------------------------------- 共用：staff 與版面
NumberStaff number_staff_from_json(const json& j) {
  NumberStaff s;
  for (const auto& p : j["grid"]) s.grid_y.push_back(p["y"].get<std::vector<double>>());
  for (const auto& sym : j["symbols"])
    if (sym["type"] == "BarLine") s.barline_x.push_back(sym["center"][0].get<double>());
  s.is_grandstaff = j["is_grandstaff"].get<bool>();
  return s;
}

std::vector<SystemLayout> load_layouts(const std::string& dir) {
  std::vector<SystemLayout> layouts;
  for (const auto& m : load_json(dir + "/07_repaired.json")) {
    SystemLayout row;
    for (const auto& s : m["staffs"]) row.push_back(s["is_grandstaff"].get<bool>());
    layouts.push_back(row);
  }
  return layouts;
}

bool near(double a, double b, double tol) { return std::abs(a - b) <= tol * std::max(1.0, std::abs(b)); }

std::string opt_str(const std::optional<int>& v) { return v ? std::to_string(*v) : "None"; }
std::string opt_str(const json& v) { return v.is_null() ? "None" : std::to_string(v.get<int>()); }

// read_numbers 的 debug 與 golden 09b 比對；png_prefix 為 crop png 的路徑前綴（無則不比 crop 影像）
bool compare_numbers(const std::string& label, const NumberDebug& dbg, const std::vector<EncodedSymbol>& out,
                     const json& gold, const std::string& png_prefix) {
  bool ok = true;
  std::string why;
  // staff_lines
  if (gold["staff_lines"].is_null() != !dbg.staff_lines.has_value()) {
    ok = false;
    why += " staff_lines presence;";
  } else if (dbg.staff_lines) {
    double dt = std::abs(dbg.staff_lines->top - gold["staff_lines"]["top"].get<double>());
    double du = std::abs(dbg.staff_lines->unit - gold["staff_lines"]["unit"].get<double>());
    if (dt > 1e-6 || du > 1e-6) {
      ok = false;
      why += " staff_lines diff top=" + std::to_string(dt) + " unit=" + std::to_string(du) + ";";
    }
  }
  // calls
  const auto& gcalls = gold["calls"];
  if (gcalls.size() != dbg.calls.size()) {
    ok = false;
    why += " calls " + std::to_string(dbg.calls.size()) + "/" + std::to_string(gcalls.size()) + ";";
  }
  double max_p = 0;
  size_t crops_checked = 0;
  int max_pix = 0;
  for (size_t c = 0; c < std::min(gcalls.size(), dbg.calls.size()); ++c) {
    const auto& g = gcalls[c];
    const auto& m = dbg.calls[c];
    if (g["kind"] != m.kind || g["count"].get<size_t>() != m.crops.size()) {
      ok = false;
      why += " call " + std::to_string(c) + " kind/count;";
      continue;
    }
    for (size_t k = 0; k < m.readings.size(); ++k) {
      const auto& gr = g["readings"][k];
      const auto& r = m.readings[k];
      if (opt_str(r.numerator) != opt_str(gr["numerator"]) || opt_str(r.denominator) != opt_str(gr["denominator"]) ||
          opt_str(r.count) != opt_str(gr["count"])) {
        ok = false;
        why += " reading " + std::to_string(c) + "/" + std::to_string(k) + " (" + opt_str(r.numerator) + "," +
               opt_str(r.denominator) + "," + opt_str(r.count) + ") vs (" + opt_str(gr["numerator"]) + "," +
               opt_str(gr["denominator"]) + "," + opt_str(gr["count"]) + ");";
      }
      max_p = std::max({max_p, std::abs(r.probability_time_signature - gr["probability_time_signature"].get<double>()),
                        std::abs(r.probability_count - gr["probability_count"].get<double>())});
      if (!png_prefix.empty()) {
        std::string png = png_prefix + "_" + m.kind + nn("_%02zu.png", k);
        if (fs::exists(png)) {
          cv::Mat gimg = cv::imread(png, cv::IMREAD_UNCHANGED);
          cv::Mat diff;
          cv::absdiff(gimg, m.crops[k], diff);
          double mx;
          cv::minMaxLoc(diff, nullptr, &mx);
          max_pix = std::max(max_pix, static_cast<int>(mx));
          crops_checked++;
        } else {
          ok = false;
          why += " missing " + png + ";";
        }
      }
    }
  }
  if (max_p > 1e-4) {
    ok = false;
    why += " probability diff " + std::to_string(max_p) + ";";
  }
  if (max_pix != 0) {
    ok = false;
    why += " crop pixel diff " + std::to_string(max_pix) + ";";
  }
  std::printf("  %-34s %s  calls=%zu crops=%zu max_pix=%d max_p_diff=%.2g%s\n", label.c_str(), ok ? "OK  " : "FAIL",
              dbg.calls.size(), crops_checked, max_pix, max_p, why.c_str());
  if (!ok) fail();
  report_tokens(label + " tokens", out, tokens_from_json(gold["tokens"]), 0.0);
  return ok;
}

// ---------------------------------------------------------------- 一個樣本
std::string g_nokai_root;

void run_sample(const std::string& dir, Staff2Score* model) {
  std::printf("=== %s ===\n", dir.c_str());
  auto layouts = load_layouts(dir);
  auto plan = plan_voices(layouts);
  std::map<std::pair<int, int>, std::vector<EncodedSymbol>> results;
  for (size_t i = 0;; ++i) {
    std::string png = dir + nn("/08_staff_%02zu.png", i);
    if (!fs::exists(png)) break;
    cv::Mat img = cv::imread(png, cv::IMREAD_UNCHANGED);
    auto staff_json = load_json(dir + nn("/08_staff_%02zu_transformed.json", i));
    bool is_grandstaff = staff_json["is_grandstaff"].get<bool>();

    // T1：transformer（09）與過濾（09a）
    if (model) {
      auto tokens = model->predict(img);
      std::string nokai = g_nokai_root.empty()
                              ? ""
                              : g_nokai_root + "/" + fs::path(dir).filename().string() + nn("/09_tokens_%02zu.json", i);
      if (!nokai.empty() && fs::exists(nokai)) {
        report_tokens(nn("09_tokens_%02zu (nokai)", i), tokens, tokens_from_json(load_json(nokai)), 1e-3);
        int saved = g_failures;  // golden_v1（KleidiAI 開啟）只當參考
        report_tokens(nn("  ref: golden_v1 09_tokens_%02zu", i), tokens,
                      tokens_from_json(load_json(dir + nn("/09_tokens_%02zu.json", i))), 1e-3);
        g_failures = saved;
      } else {
        report_tokens(nn("09_tokens_%02zu", i), tokens,
                      tokens_from_json(load_json(dir + nn("/09_tokens_%02zu.json", i))), 1e-3);
        report_tokens(nn("09a_tromr_%02zu", i), filter_tromr_result(tokens, is_grandstaff),
                      tokens_from_json(load_json(dir + nn("/09a_tromr_%02zu.json", i))), 1e-3);
      }
    } else {
      // 以 golden 09 檢查過濾
      report_tokens(nn("09a_tromr_%02zu (from 09)", i),
                    filter_tromr_result(tokens_from_json(load_json(dir + nn("/09_tokens_%02zu.json", i))), is_grandstaff),
                    tokens_from_json(load_json(dir + nn("/09a_tromr_%02zu.json", i))), 0.0);
    }

    // T2：read_numbers，輸入 golden 08 + 09a
    NumberDebug dbg;
    auto symbols = tokens_from_json(load_json(dir + nn("/09a_tromr_%02zu.json", i)));
    auto out = read_numbers(img, symbols, number_staff_from_json(staff_json), nullptr, &dbg);
    auto gold09b = load_json(dir + nn("/09b_numbers_%02zu.json", i));
    compare_numbers(nn("09b_numbers_%02zu", i), dbg, out, gold09b, dir + nn("/09b_numbers_%02zu", i));

    // T3 的輸入：golden 09b 的 tokens（Python: 空的 staff 跳過）
    auto gold_tokens = tokens_from_json(gold09b["tokens"]);
    if (i < plan.calls.size() && !gold_tokens.empty())
      results[{plan.calls[i].staff_index, plan.calls[i].voice}] = gold_tokens;
  }

  // T3：10_voices
  auto voices = assemble_voices(plan, results);
  auto gold = load_json(dir + "/10_voices.json");
  if (voices.size() != gold.size()) {
    std::printf("  10_voices count FAIL %zu vs %zu\n", voices.size(), gold.size());
    fail();
  }
  for (size_t v = 0; v < std::min(voices.size(), gold.size()); ++v)
    report_tokens(nn("10_voices[%zu]", v), voices[v], tokens_from_json(gold[v]), 0.0);
}

// ---------------------------------------------------------------- 合成測資（多小節休止）
void run_variants(const std::string& path) {
  std::printf("=== variants %s ===\n", path.c_str());
  auto j = load_json(path);
  int crop_bad = 0, crop_n = 0, max_pix = 0;
  for (const auto& v : j) {
    std::string label = v["name"].get<std::string>();
    std::string kind = v.value("kind", std::string("number"));
    if (kind == "crop") {
      // crop_at 單獨測試；Python 端是 OpenCV 5 時用 C++ 重寫的浮點 warpAffine
      cv::Mat img = cv::imread(v["image"].get<std::string>(), cv::IMREAD_UNCHANGED);
      WarpImpl impl = starts_with(v["opencv"].get<std::string>(), "5.") ? WarpImpl::opencv5_float : WarpImpl::linked;
      cv::Mat mine = crop_at(img, v["x"].get<double>(), StaffLines{v["top"].get<double>(), v["unit"].get<double>()}, impl);
      cv::Mat gold = cv::imread(v["png"].get<std::string>(), cv::IMREAD_UNCHANGED), diff;
      cv::absdiff(mine, gold, diff);
      double mx;
      cv::minMaxLoc(diff, nullptr, &mx);
      crop_n++;
      if (mx > 0) crop_bad++;
      max_pix = std::max(max_pix, static_cast<int>(mx));
      continue;
    }
    if (kind == "voices") {
      std::vector<SystemLayout> layouts;
      for (const auto& row : v["layouts"]) layouts.push_back(row.get<std::vector<bool>>());
      auto plan = plan_voices(layouts);
      bool ok = plan.calls.size() == v["calls"].size();
      std::map<std::pair<int, int>, std::vector<EncodedSymbol>> results;
      for (size_t i = 0; ok && i < plan.calls.size(); ++i) {
        auto t = tokens_from_json(v["calls"][i]["tokens"]);
        if (!t.empty()) results[{plan.calls[i].staff_index, plan.calls[i].voice}] = t;
      }
      if (!ok) {
        std::printf("  %-34s FAIL  calls=%zu/%zu\n", label.c_str(), plan.calls.size(), v["calls"].size());
        fail();
        continue;
      }
      auto voices = assemble_voices(plan, results);
      if (voices.size() != v["voices"].size()) {
        std::printf("  %-34s FAIL  voices=%zu/%zu\n", label.c_str(), voices.size(), v["voices"].size());
        fail();
        continue;
      }
      for (size_t k = 0; k < voices.size(); ++k)
        report_tokens(label + nn("[%zu]", k), voices[k], tokens_from_json(v["voices"][k]), 0.0);
      continue;
    }
    cv::Mat img = cv::imread(v["image"].get<std::string>(), cv::IMREAD_UNCHANGED);
    auto staff = number_staff_from_json(load_json(v["staff"].get<std::string>()));
    NumberDebug dbg;
    auto out = read_numbers(img, tokens_from_json(v["input"]), staff, nullptr, &dbg);
    compare_numbers(label, dbg, out, v, v.value("png_prefix", std::string()));
    // 內部：intervals
    if (dbg.staff_lines && v.contains("intervals")) {
      auto measures = nr_measures(tokens_from_json(v["input"]));
      bool swb = v["starts_with_barline"].get<bool>();
      auto [intervals, matches] = measure_intervals(img, *dbg.staff_lines,
                                                    staff.barline_x, measures.size(), swb);
      const auto& gi = v["intervals"];
      bool ok = gi.size() == intervals.size() && matches == v["matches_measures"].get<bool>();
      for (size_t k = 0; ok && k < intervals.size(); ++k)
        ok = near(intervals[k].first, gi[k][0].get<double>(), 1e-9) && near(intervals[k].second, gi[k][1].get<double>(), 1e-9);
      std::printf("  %-34s %s  intervals=%zu/%zu matches=%d\n", (label + " intervals").c_str(), ok ? "OK  " : "FAIL",
                  intervals.size(), gi.size(), matches);
      if (!ok) fail();
    }
  }
  if (crop_n) {
    std::printf("  %-34s %s  %d crops, %d differ, max_pix=%d\n", "crop_at random", crop_bad ? "FAIL" : "OK  ", crop_n,
                crop_bad, max_pix);
    if (crop_bad) fail();
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool skip_transformer = false;
  std::vector<std::string> dirs;
  std::string variants;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--skip-transformer")
      skip_transformer = true;
    else if (a == "--nokai-root" && i + 1 < argc)
      g_nokai_root = argv[++i];
    else if (a == "--variants" && i + 1 < argc)
      variants = argv[++i];
    else
      dirs.push_back(a);
  }
  if (dirs.empty())
    for (const char* s : {"tabi", "chorale", "melody"}) dirs.push_back(ROOT + "/golden_v1/" + s);
  std::printf("models_dir = %s\n", models_dir().c_str());

  check_vocabulary();
  std::unique_ptr<Staff2Score> model;
  if (!skip_transformer) model = std::make_unique<Staff2Score>(false);
  for (const auto& d : dirs) run_sample(d, model.get());
  if (!variants.empty()) run_variants(variants);
  std::printf("\n%s (%d failures)\n", g_failures == 0 ? "ALL OK" : "SOME FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
