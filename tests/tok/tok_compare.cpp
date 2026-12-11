// tok 模組比對程式：transformer token、voice 組合、MusicXML 與 Python golden 比對。
//
// 用法：tok_compare [--samples tabi,chorale,melody] [--skip-transformer] [--dump <dir>]
//   transformer 比對以 golden_nokai/（Python 關閉 KleidiAI，與 C++ ORT 一致）為準；
//   voices／XML 比對 golden/ 與 golden_nokai/ 兩組都跑。
//   --dump：把 C++ 的 encoder 輸出與每步 decoder logits 存成 .npy（與 Python 對照除錯用）。
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "tok/music_xml_generator.h"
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

json load_json(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  return json::parse(f);
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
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

struct TokenDiff {
  size_t mismatched_fields = 0;  // 字串欄位不同的 symbol 數
  bool length_differs = false;
  long first_mismatch = -1;
  double max_coord_diff = 0;
  size_t coord_presence_diff = 0;
};

TokenDiff compare_tokens(const std::vector<EncodedSymbol>& a, const std::vector<EncodedSymbol>& b) {
  TokenDiff d;
  d.length_differs = a.size() != b.size();
  size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) {
      d.mismatched_fields++;
      if (d.first_mismatch < 0) d.first_mismatch = static_cast<long>(i);
    }
    if (a[i].coordinates.has_value() != b[i].coordinates.has_value()) {
      d.coord_presence_diff++;
    } else if (a[i].coordinates) {
      d.max_coord_diff = std::max({d.max_coord_diff, std::abs(a[i].coordinates->first - b[i].coordinates->first),
                                   std::abs(a[i].coordinates->second - b[i].coordinates->second)});
    }
  }
  if (d.length_differs && d.first_mismatch < 0) d.first_mismatch = static_cast<long>(n);
  return d;
}

bool report_tokens(const std::string& label, const std::vector<EncodedSymbol>& mine,
                   const std::vector<EncodedSymbol>& gold, double coord_tol) {
  auto d = compare_tokens(mine, gold);
  bool ok = !d.length_differs && d.mismatched_fields == 0 && d.coord_presence_diff == 0 && d.max_coord_diff <= coord_tol;
  std::printf("  %-28s %s  len=%zu/%zu  mismatched=%zu  max_coord_diff=%.3g\n", label.c_str(), ok ? "OK  " : "FAIL",
              mine.size(), gold.size(), d.mismatched_fields, d.max_coord_diff);
  if (!ok && d.first_mismatch >= 0) {
    size_t i = static_cast<size_t>(d.first_mismatch);
    std::printf("    first diff at %zu: C++ '%s' vs Python '%s'\n", i, i < mine.size() ? mine[i].str().c_str() : "<end>",
                i < gold.size() ? gold[i].str().c_str() : "<end>");
  }
  if (!ok) g_failures++;
  return ok;
}

void write_npy(const std::string& path, const std::vector<float>& data, const std::vector<size_t>& shape) {
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < shape.size(); ++i) header += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
  header += "), }";
  size_t total = 10 + header.size() + 1;
  header.append((64 - total % 64) % 64, ' ');
  header += '\n';
  std::ofstream f(path, std::ios::binary);
  f.write("\x93NUMPY\x01\x00", 8);
  uint16_t len = static_cast<uint16_t>(header.size());
  f.write(reinterpret_cast<const char*>(&len), 2);
  f.write(header.data(), static_cast<std::streamsize>(header.size()));
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
}

// 07_repaired.json -> 每個系統的版面（is_grandstaff）。注意：送進 transformer 的 staff 以 08_*_transformed 的
// is_grandstaff 為準（與 07 相同，這裡另外核對）。
std::vector<SystemLayout> load_layouts(const std::string& dir) {
  std::vector<SystemLayout> layouts;
  for (const auto& m : load_json(dir + "/07_repaired.json")) {
    SystemLayout row;
    for (const auto& s : m["staffs"]) row.push_back(s["is_grandstaff"].get<bool>());
    layouts.push_back(row);
  }
  return layouts;
}

std::string fmt_parts(const VoicePlan& plan) {
  std::string s = "[";
  for (const auto& p : plan.parts) {
    s += "(";
    for (size_t i = 0; i < p.size(); ++i) s += (i ? "," : "") + std::to_string(p[i]);
    s += ")";
  }
  return s + "]";
}

// parse_staffs 的 token 部分：tokens[i] 為第 i 次 transformer 呼叫的原始輸出
std::vector<std::vector<EncodedSymbol>> build_voices(const std::string& dir, const VoicePlan& plan,
                                                     const std::vector<std::vector<EncodedSymbol>>& tokens) {
  std::map<std::pair<int, int>, std::vector<EncodedSymbol>> results;
  for (size_t i = 0; i < plan.calls.size(); ++i) {
    char name[64];
    std::snprintf(name, sizeof(name), "/08_staff_%02zu_transformed.json", i);
    bool is_grandstaff = load_json(dir + name)["is_grandstaff"].get<bool>();
    auto filtered = filter_tromr_result(tokens.at(i), is_grandstaff);
    if (filtered.empty()) continue;  // Python: "Skipping empty staff"
    results[{plan.calls[i].staff_index, plan.calls[i].voice}] = filtered;
  }
  return assemble_voices(plan, results);
}

std::vector<std::vector<EncodedSymbol>> load_voices(const std::string& dir) {
  std::vector<std::vector<EncodedSymbol>> voices;
  for (const auto& v : load_json(dir + "/10_voices.json")) voices.push_back(tokens_from_json(v));
  return voices;
}

// image_coordinates（10_voices.json 沒有；由 dump_image_coords.py 另存）
bool attach_image_coords(std::vector<std::vector<EncodedSymbol>>& voices, const std::string& path) {
  if (!fs::exists(path)) return false;
  auto j = load_json(path);
  if (j.size() != voices.size()) throw std::runtime_error("image coords voice count mismatch " + path);
  for (size_t v = 0; v < voices.size(); ++v) {
    if (j[v].size() != voices[v].size()) throw std::runtime_error("image coords length mismatch " + path);
    for (size_t i = 0; i < voices[v].size(); ++i)
      if (!j[v][i].is_null()) voices[v][i].image_coordinates = std::make_pair(j[v][i][0].get<double>(), j[v][i][1].get<double>());
  }
  return true;
}

std::string strip_imgpos(const std::string& xml) {
  std::string out;
  size_t pos = 0;
  while (true) {
    size_t p = xml.find("<!-- imgpos:", pos);
    if (p == std::string::npos) {
      out += xml.substr(pos);
      break;
    }
    out += xml.substr(pos, p - pos);
    pos = xml.find("-->", p) + 3;
  }
  return out;
}

bool compare_xml(const std::string& label, const std::string& mine, const std::string& gold) {
  bool ok = mine == gold;
  std::printf("  %-28s %s  bytes=%zu/%zu\n", label.c_str(), ok ? "OK  " : "FAIL", mine.size(), gold.size());
  if (!ok) {
    size_t i = 0;
    while (i < mine.size() && i < gold.size() && mine[i] == gold[i]) ++i;
    size_t from = i > 120 ? i - 120 : 0;
    std::printf("    first diff at byte %zu\n    C++   : ...%s\n    Python: ...%s\n", i,
                mine.substr(from, 240).c_str(), gold.substr(from, 240).c_str());
    g_failures++;
  }
  return ok;
}

std::string image_coords_path(const std::string& golden, const std::string& sample) {
  std::string suffix = golden == "golden" ? "" : "_" + golden.substr(std::string("golden_").size());
  return std::string(HOMR_SOURCE_DIR) + "/tests/tok/data/" + sample + suffix + "_image_coords.json";
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> samples = {"tabi", "chorale", "melody"};
  bool skip_transformer = false;
  std::string dump_dir;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--samples" && i + 1 < argc) {
      samples = split(argv[++i], ',');
    } else if (a == "--skip-transformer") {
      skip_transformer = true;
    } else if (a == "--dump" && i + 1 < argc) {
      dump_dir = argv[++i];
    }
  }
  const std::string transformer_golden = "golden_nokai";
  const std::vector<std::string> goldens = {"golden", "golden_nokai"};

  std::unique_ptr<Staff2Score> model;
  if (!skip_transformer) {
    auto t0 = std::chrono::steady_clock::now();
    model = std::make_unique<Staff2Score>(false);
    std::printf("Staff2Score sessions created in %.0f ms\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }

  for (const auto& sample : samples) {
    std::printf("=== %s ===\n", sample.c_str());

    // ---- 1. transformer ----
    std::vector<std::vector<EncodedSymbol>> cpp_tokens;
    if (model) {
      std::string dir = ROOT + "/" + transformer_golden + "/" + sample;
      double enc_total = 0, dec_total = 0;
      int steps_total = 0;
      for (size_t i = 0;; ++i) {
        char name[64];
        std::snprintf(name, sizeof(name), "/08_staff_%02zu.png", i);
        if (!fs::exists(dir + name)) break;
        cv::Mat img = cv::imread(dir + name, cv::IMREAD_UNCHANGED);
        std::vector<std::vector<float>> step_logits[6];
        std::string step_dir;
        if (!dump_dir.empty()) {
          char sub[64];
          std::snprintf(sub, sizeof(sub), "/%s_%02zu", sample.c_str(), i);
          step_dir = dump_dir + sub;
          fs::create_directories(step_dir);
          model->on_decoder_step = [&](const DecoderStepDebug& d) {
            for (int k = 0; k < 6; ++k) step_logits[k].push_back(d.logits[k]);
          };
        }
        auto tokens = model->predict(img);
        const auto& t = model->last_timing();
        enc_total += t.encoder_ms;
        dec_total += t.decoder_ms;
        steps_total += t.decoder_steps;
        if (!step_dir.empty()) {
          write_npy(step_dir + "/encoder_output.npy", model->last_context, {1, model->last_context.size() / 512, 512});
          const char* names[6] = {"rhythms", "pitchs", "lifts", "positions", "articulations", "slurs"};
          for (int k = 0; k < 6; ++k) {
            std::vector<float> flat;
            for (auto& v : step_logits[k]) flat.insert(flat.end(), v.begin(), v.end());
            write_npy(step_dir + "/logits_" + names[k] + ".npy", flat,
                      {step_logits[k].size(), step_logits[k].empty() ? 0 : step_logits[k][0].size()});
          }
        }
        char nm[64];
        std::snprintf(nm, sizeof(nm), "/09_tokens_%02zu.json", i);
        auto gold = tokens_from_json(load_json(dir + nm));
        char label[64];
        std::snprintf(label, sizeof(label), "transformer staff %02zu", i);
        report_tokens(label, tokens, gold, 1e-2);
        std::printf("    encoder %.1f ms, decoder %.1f ms (%d steps, %.2f ms/step)\n", t.encoder_ms, t.decoder_ms,
                    t.decoder_steps, t.decoder_ms / std::max(1, t.decoder_steps));
        cpp_tokens.push_back(std::move(tokens));
      }
      std::printf("  timing total: encoder %.1f ms, decoder %.1f ms, %d steps\n", enc_total, dec_total, steps_total);
    }

    // ---- 2. voices（09 tokens -> 10_voices），3. XML（10_voices -> 11_result）----
    for (const auto& golden : goldens) {
      std::string dir = ROOT + "/" + golden + "/" + sample;
      if (!fs::exists(dir)) continue;
      auto layouts = load_layouts(dir);
      auto plan = plan_voices(layouts);
      std::printf("  [%s] systems=%zu voices=%d parts=%s calls=%zu%s\n", golden.c_str(), layouts.size(),
                  plan.number_of_voices, fmt_parts(plan).c_str(), plan.calls.size(),
                  plan.broken_apart ? " (broken apart)" : "");
      std::vector<std::vector<EncodedSymbol>> gold_tokens;
      for (size_t i = 0; i < plan.calls.size(); ++i) {
        char nm[64];
        std::snprintf(nm, sizeof(nm), "/09_tokens_%02zu.json", i);
        gold_tokens.push_back(tokens_from_json(load_json(dir + nm)));
      }
      auto voices = build_voices(dir, plan, gold_tokens);
      auto gold_voices = load_voices(dir);
      if (voices.size() != gold_voices.size()) {
        std::printf("  voices count FAIL %zu vs %zu\n", voices.size(), gold_voices.size());
        g_failures++;
      }
      for (size_t v = 0; v < std::min(voices.size(), gold_voices.size()); ++v)
        report_tokens("[" + golden + "] voice " + std::to_string(v), voices[v], gold_voices[v], 0.0);

      std::string gold_xml = read_file(dir + "/11_result.musicxml");
      // 不含 imgpos：與去掉註解的 golden 比
      std::string xml_noimg = generate_xml(XmlGeneratorArguments{}, gold_voices, "");
      compare_xml("[" + golden + "] xml (no imgpos)", xml_noimg, strip_imgpos(gold_xml));
      // 含 imgpos：補上 Python 的 image_coordinates 後逐位元比對完整檔案
      auto voices_img = gold_voices;
      if (attach_image_coords(voices_img, image_coords_path(golden, sample))) {
        compare_xml("[" + golden + "] xml (full)", generate_xml(XmlGeneratorArguments{}, voices_img, ""), gold_xml);
      } else {
        std::printf("  [%s] xml (full) SKIP: no image coords file\n", golden.c_str());
      }

      // ---- 端到端：C++ transformer tokens -> voices -> XML ----
      if (golden == transformer_golden && !cpp_tokens.empty() && cpp_tokens.size() == plan.calls.size()) {
        auto e2e_voices = build_voices(dir, plan, cpp_tokens);
        for (size_t v = 0; v < std::min(e2e_voices.size(), gold_voices.size()); ++v)
          report_tokens("[e2e] voice " + std::to_string(v), e2e_voices[v], gold_voices[v], 1e-2);
        if (attach_image_coords(e2e_voices, image_coords_path(golden, sample)))
          compare_xml("[e2e] xml (full)", generate_xml(XmlGeneratorArguments{}, e2e_voices, ""), gold_xml);
      }
    }
  }
  std::printf("\n%s (%d failures)\n", g_failures == 0 ? "ALL OK" : "SOME FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
