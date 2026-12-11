// MusicXML 產生器（homr 1.0.0 的 music_xml/）與 golden_v1 比對。
//
// 用法：xml_compare [-q] [樣本資料夾 ...]   （-q：只印失敗的樣本）
//   預設：golden_v1/{tabi,chorale,melody}，以及（有設定時）環境變數 HOMR_EXTRA_GOLDEN 指定的資料夾
//   每個資料夾需要 10_voices.json、11_result.musicxml；10a／10b 存在時一併比對。
//   可選 inherited_times.json（generate_xml 的 inherited_times）；有 python_error.txt 時改為檢查 C++ 也丟例外。
//
// 比對項目：
//   [chain]  從 10_voices 一路跑：chords、layout、0_build、每個 pass、10b、最終 MusicXML（逐字元）
//   [rt]     X1：10a／10b JSON 讀入再寫出相同
//   [pass]   每個 pass 單獨：以前一階段的 golden 為輸入，比對下一階段；shorten 以各 part 的 6_mark_tuplets 為輸入比 10b
//   [writer] 以 10b 為輸入，各 part 的 <part> 序列化需原樣出現在 11_result.musicxml
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "music_xml_json.h"
#include "tok/music_xml/passes.h"
#include "tok/music_xml/writer.h"
#include "tok/music_xml_generator.h"

using namespace homr;
using namespace homr::music_xml;
using json = nlohmann::json;
namespace fs = std::filesystem;

namespace {

const std::string ROOT = HOMR_ROOT;
int g_failures = 0;
int g_checks = 0;
bool g_quiet = false;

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

void check_json(const std::string& label, const json& mine, const json& gold) {
  g_checks++;
  bool ok = mine == gold;
  if (!ok) {
    g_failures++;
    std::printf("  FAIL %s\n", label.c_str());
    auto patch = json::diff(gold, mine);
    int shown = 0;
    for (const auto& op : patch) {
      std::string path = op.value("path", "");
      std::string value = op.contains("value") ? op["value"].dump() : "";
      json gold_value;
      try {
        gold_value = gold.at(json::json_pointer(path));
      } catch (...) {
      }
      std::printf("    %s %s: C++=%s Python=%s\n", op.value("op", "").c_str(), path.c_str(),
                  value.substr(0, 200).c_str(), gold_value.dump().substr(0, 200).c_str());
      if (++shown >= 8) break;
    }
  }
}

void check_text(const std::string& label, const std::string& mine, const std::string& gold) {
  g_checks++;
  if (mine == gold) return;
  g_failures++;
  size_t i = 0;
  while (i < mine.size() && i < gold.size() && mine[i] == gold[i]) ++i;
  size_t from = i > 150 ? i - 150 : 0;
  std::printf("  FAIL %s  bytes=%zu/%zu first diff at %zu\n    C++   : ...%s\n    Python: ...%s\n", label.c_str(),
              mine.size(), gold.size(), i, mine.substr(from, 300).c_str(), gold.substr(from, 300).c_str());
}

std::vector<std::string> part_ids(const std::string& dir) {
  std::vector<std::string> ids;
  for (int p = 1; fs::exists(dir + "/10a_xml_P" + std::to_string(p) + "_0_build.json"); ++p)
    ids.push_back("P" + std::to_string(p));
  return ids;
}

void run_sample(const std::string& dir) {
  int failures_before = g_failures, checks_before = g_checks;
  std::string name = fs::path(dir).filename().string();
  if (!g_quiet) std::printf("== %s\n", name.c_str());
  auto voices = json_io::voices_from_json(load_json(dir + "/10_voices.json"));
  std::vector<std::optional<TimeSignature>> inherited;
  if (fs::exists(dir + "/inherited_times.json"))
    for (const auto& t : load_json(dir + "/inherited_times.json"))
      inherited.push_back(t.is_null() ? std::nullopt
                                      : std::optional<TimeSignature>(TimeSignature{t[0].get<std::string>(), t[1].get<std::string>()}));
  if (fs::exists(dir + "/python_error.txt")) {
    // Python 丟例外的輸入：C++ 也要丟
    g_checks++;
    try {
      generate_xml(XmlGeneratorArguments{}, voices, "", inherited);
      g_failures++;
      std::printf("  FAIL [error] Python raised but C++ did not: %s", read_file(dir + "/python_error.txt").substr(0, 200).c_str());
    } catch (const std::exception&) {
    }
    if (!g_quiet) std::printf("  %s: Python error reproduced\n", name.c_str());
    return;
  }
  bool has_10a = fs::exists(dir + "/10b_xml_parts_final.json");

  // [chain]
  GenerateXmlHooks hooks;
  if (has_10a) {
    hooks.on_builder = [&](const PartBuilder& b, const Part& part) {
      std::string prefix = dir + "/10a_xml_" + part.id + "_";
      check_json("[chain] " + part.id + " chords", json_io::chords_json(b.groups), load_json(prefix + "chords.json"));
      json nominators = json::array();
      for (const auto& f : b.nominators) nominators.push_back(json_io::fraction_json(f));
      json inherited = b.inherited_time ? json::array({b.inherited_time->first, b.inherited_time->second}) : json(nullptr);
      json layout = {{"division", b.division},
                     {"nominators", nominators},
                     {"leading_length", json_io::fraction_json(b.leading_length)},
                     {"part_divisions", part.divisions},
                     {"inherited_time", inherited}};
      check_json("[chain] " + part.id + " layout", layout, load_json(prefix + "layout.json"));
    };
    hooks.on_stage = [&](const Part& part, const std::string& stage) {
      check_json("[chain] " + part.id + " " + stage, json_io::to_json(part),
                 load_json(dir + "/10a_xml_" + part.id + "_" + stage + ".json"));
    };
    hooks.on_final = [&](const std::vector<Part>& parts) {
      json all = json::array();
      for (const auto& p : parts) all.push_back(json_io::to_json(p));
      check_json("[chain] 10b parts_final", all, load_json(dir + "/10b_xml_parts_final.json"));
    };
  }
  std::string gold_xml = read_file(dir + "/11_result.musicxml");
  std::string mine = xml_document_string(generate_xml_element(XmlGeneratorArguments{}, voices, "", inherited, &hooks));
  check_text("[chain] 11_result.musicxml", mine, gold_xml);
  check_text("[api] generate_xml()", generate_xml(XmlGeneratorArguments{}, voices, "", inherited), gold_xml);

  if (has_10a) {
    const auto& passes = music_xml::passes();
    std::vector<std::string> stages = {"0_build"};
    for (size_t i = 0; i < passes.size(); ++i) stages.push_back(std::to_string(i + 1) + "_" + passes[i].first);
    std::vector<Part> last_parts;
    for (const auto& pid : part_ids(dir)) {
      std::string prefix = dir + "/10a_xml_" + pid + "_";
      // [rt]
      for (const auto& stage : stages) {
        json gold = load_json(prefix + stage + ".json");
        check_json("[rt] " + pid + " " + stage, json_io::to_json(json_io::part_from_json(gold)), gold);
      }
      // [pass]
      for (size_t i = 0; i < passes.size(); ++i) {
        Part part = json_io::part_from_json(load_json(prefix + stages[i] + ".json"));
        passes[i].second(part);
        check_json("[pass] " + pid + " " + stages[i + 1], json_io::to_json(part), load_json(prefix + stages[i + 1] + ".json"));
      }
      last_parts.push_back(json_io::part_from_json(load_json(prefix + stages.back() + ".json")));
    }
    json gold_final = load_json(dir + "/10b_xml_parts_final.json");
    check_json("[rt] 10b", [&] {
      json a = json::array();
      for (const auto& p : gold_final) a.push_back(json_io::to_json(json_io::part_from_json(p)));
      return a;
    }(), gold_final);
    shorten_measure_rests_in_pickup(last_parts);
    json mine_final = json::array();
    for (const auto& p : last_parts) mine_final.push_back(json_io::to_json(p));
    check_json("[pass] shorten_measure_rests_in_pickup -> 10b", mine_final, gold_final);
    // [writer]
    for (const auto& pj : gold_final) {
      Part part = json_io::part_from_json(pj);
      std::string xml = xml_to_string(write_part(part));
      g_checks++;
      if (gold_xml.find(xml) == std::string::npos) {
        g_failures++;
        std::printf("  FAIL [writer] %s: <part> not found verbatim in 11_result.musicxml\n", part.id.c_str());
      }
    }
  }
  if (!g_quiet || g_failures != failures_before) std::printf("  %s: %d/%d checks OK\n", name.c_str(), (g_checks - checks_before) - (g_failures - failures_before),
              g_checks - checks_before);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> dirs;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-q")
      g_quiet = true;
    else
      dirs.push_back(a);
  }
  if (dirs.empty()) {
    for (const char* s : {"tabi", "chorale", "melody"}) dirs.push_back(ROOT + "/golden_v1/" + s);
    if (const char* extra = std::getenv("HOMR_EXTRA_GOLDEN"); extra && fs::exists(std::string(extra) + "/10_voices.json"))
      dirs.push_back(extra);
  }
  for (const auto& dir : dirs) {
    try {
      run_sample(dir);
    } catch (const std::exception& e) {
      g_failures++;
      std::printf("  ERROR %s: %s\n", dir.c_str(), e.what());
    }
  }
  std::printf("\n%s: %d checks, %d failures\n", g_failures ? "FAIL" : "ALL OK", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
