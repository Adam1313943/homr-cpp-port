// geom 模組與 golden_v1（homr 1.0.0）的比對程式。
// 用法：geom_compare [樣本...] [--dump <dir>]（預設 tabi chorale melody）
//   樣本可以是 golden_v1 底下的名稱，或含 '/' 的 golden 資料夾路徑（例如另外產生、不在 repo 內的 golden）。
// 需要 HOMR_MODELS_DIR=<workspace>/models_v1（staff_relations.onnx、staff_pieces.onnx）。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "common/types.h"
#include "geom/detect_staffs.h"
#include "geom/geom_json.h"
#include "geom/staff_detection.h"
#include "geom/staff_parsing.h"
#include "geom/staff_regions.h"
#include "geom/staff_relations.h"
#include "geom/system_repair.h"

using nlohmann::json;
using namespace homr;

namespace {

std::string golden_dir(const std::string& sample) {
  if (sample.find('/') != std::string::npos) return sample.back() == '/' ? sample : sample + "/";
  return std::string(HOMR_ROOT) + "/golden_v1/" + sample + "/";
}

std::string sample_name(const std::string& sample) {
  std::string s = sample;
  while (!s.empty() && s.back() == '/') s.pop_back();
  auto pos = s.find_last_of('/');
  return pos == std::string::npos ? s : s.substr(pos + 1);
}

// 讀 .npy（只支援 '<f4'、C order）
std::vector<float> read_npy_f32(const std::string& path, std::vector<long>& shape) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  char magic[6];
  f.read(magic, 6);
  unsigned char ver[2];
  f.read(reinterpret_cast<char*>(ver), 2);
  uint32_t hlen = 0;
  if (ver[0] == 1) {
    uint16_t h16;
    f.read(reinterpret_cast<char*>(&h16), 2);
    hlen = h16;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string header(hlen, ' ');
  f.read(header.data(), hlen);
  if (header.find("'<f4'") == std::string::npos || header.find("'fortran_order': False") == std::string::npos)
    throw std::runtime_error("unsupported npy " + header);
  auto a = header.find('(', header.find("'shape'"));
  auto b = header.find(')', a);
  std::string dims = header.substr(a + 1, b - a - 1);
  shape.clear();
  long total = 1;
  std::stringstream ss(dims);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.find_first_not_of(' ') == std::string::npos) continue;
    shape.push_back(std::stol(tok));
    total *= shape.back();
  }
  std::vector<float> data(static_cast<std::size_t>(total));
  f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(total * 4));
  return data;
}

bool compare_floats(const std::string& sample, const std::string& name, const std::vector<float>& ours,
                    const std::vector<long>& our_shape, const std::string& path, double tol) {
  std::vector<long> shape;
  std::vector<float> gold = read_npy_f32(path, shape);
  if (shape != our_shape || gold.size() != ours.size()) {
    std::printf("[%s] %-28s DIFF  形狀不同\n", sample.c_str(), name.c_str());
    return false;
  }
  double mx = 0;
  long inexact = 0;
  for (std::size_t i = 0; i < gold.size(); i++) {
    double d = std::abs(static_cast<double>(ours[i]) - gold[i]);
    if (d != 0) inexact++;
    mx = std::max(mx, d);
  }
  bool ok = mx <= tol;
  std::printf("[%s] %-28s %s  (元素 %zu，非完全相等 %ld，max_abs=%.3g)\n", sample.c_str(), name.c_str(),
              ok ? "OK  " : "DIFF", gold.size(), inexact, mx);
  return ok;
}

cv::Mat read_mask(const std::string& path) {
  cv::Mat m = cv::imread(path, cv::IMREAD_GRAYSCALE);
  if (m.empty()) throw std::runtime_error("cannot read " + path);
  cv::Mat r;
  cv::threshold(m, r, 0, 1, cv::THRESH_BINARY);  // 0/255 → 0/1
  return r;
}

json read_json(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  return json::parse(f);
}

struct CompareStats {
  std::string first_mismatch;
  double max_abs = 0;
  double max_rel = 0;
  long float_fields = 0;
  long inexact_fields = 0;
};

void compare_json(const json& ours, const json& gold, const std::string& path, CompareStats& st, double tol = 1e-3) {
  if (!st.first_mismatch.empty()) return;
  auto fail = [&](const std::string& why) {
    std::ostringstream os;
    os << path << ": " << why << " ours=" << ours.dump().substr(0, 200) << " golden=" << gold.dump().substr(0, 200);
    st.first_mismatch = os.str();
  };
  if (gold.is_number_float()) {
    if (!ours.is_number()) return fail("type");
    if (ours.is_number_integer()) return fail("int vs float");
    double a = ours.get<double>(), b = gold.get<double>();
    st.float_fields++;
    double ad = std::abs(a - b);
    double rel = ad / std::max(1.0, std::abs(b));
    if (ad != 0) st.inexact_fields++;
    st.max_abs = std::max(st.max_abs, ad);
    st.max_rel = std::max(st.max_rel, rel);
    if (rel > tol) return fail("float");
    return;
  }
  if (gold.is_number_integer()) {
    if (!ours.is_number_integer() || ours.get<long>() != gold.get<long>()) return fail("int");
    return;
  }
  if (gold.is_array()) {
    if (!ours.is_array()) return fail("type");
    if (ours.size() != gold.size()) {
      std::ostringstream os;
      os << "array size " << ours.size() << " vs " << gold.size();
      return fail(os.str());
    }
    for (std::size_t i = 0; i < gold.size(); i++) compare_json(ours[i], gold[i], path + "[" + std::to_string(i) + "]", st, tol);
    return;
  }
  if (gold.is_object()) {
    if (!ours.is_object()) return fail("type");
    for (auto it = gold.begin(); it != gold.end(); ++it) {
      if (!ours.contains(it.key())) return fail("missing key " + it.key());
      compare_json(ours[it.key()], it.value(), path + "." + it.key(), st, tol);
    }
    if (ours.size() != gold.size()) return fail("extra keys");
    return;
  }
  if (ours != gold) return fail("value");
}

bool report(const std::string& sample, const std::string& name, const json& ours, const json& gold,
            double tol = 1e-3) {
  CompareStats st;
  compare_json(ours, gold, "$", st, tol);
  bool ok = st.first_mismatch.empty();
  std::printf("[%s] %-28s %s  (float 欄位 %ld，非完全相等 %ld，max_abs=%.3g，max_rel=%.3g)\n", sample.c_str(), name.c_str(),
              ok ? "OK  " : "DIFF", st.float_fields, st.inexact_fields, st.max_abs, st.max_rel);
  if (!ok) std::printf("    第一個不一致：%s\n", st.first_mismatch.c_str());
  return ok;
}

bool compare_image(const std::string& sample, const std::string& name, const cv::Mat& ours, const cv::Mat& gold) {
  if (ours.size() != gold.size() || ours.type() != gold.type()) {
    std::printf("[%s] %-28s DIFF  尺寸/型別不同 ours=%dx%d(t%d) golden=%dx%d(t%d)\n", sample.c_str(), name.c_str(), ours.cols,
                ours.rows, ours.type(), gold.cols, gold.rows, gold.type());
    return false;
  }
  cv::Mat d;
  cv::absdiff(ours, gold, d);
  int n = cv::countNonZero(d.reshape(1));
  double mx;
  cv::minMaxLoc(d.reshape(1), nullptr, &mx);
  std::printf("[%s] %-28s %s  (不同像素 %d，最大差 %.0f)\n", sample.c_str(), name.c_str(), n == 0 ? "OK  " : "DIFF", n, mx);
  return n == 0;
}

void dump(const std::string& dir, const std::string& name, const json& j) {
  if (dir.empty()) return;
  std::ofstream f(dir + "/" + name + ".json");
  f << j.dump(1);
}

json pairs_json(const std::vector<staff_relations::Pair>& pairs) {
  json r = json::array();
  for (const auto& [i, j] : pairs) r.push_back(json::array({i, j}));
  return r;
}

json probs_json(const staff_relations::Probabilities& probs) {
  json r = json::array();
  for (const auto& p : probs) {
    json row = json::array();
    for (float v : p) row.push_back(static_cast<double>(v));
    r.push_back(row);
  }
  return r;
}

json staffs_json(const std::vector<StaffPtr>& staffs) {
  json r = json::array();
  for (const auto& s : staffs) r.push_back(staff_json(*s));
  return r;
}

bool run_sample(const std::string& sample_arg, const std::string& dump_dir) {
  namespace sr = staff_relations;
  std::string g = golden_dir(sample_arg);
  std::string sample = sample_name(sample_arg);
  bool all_ok = true;
  InputPredictions p;
  p.preprocessed = cv::imread(g + "01_preprocessed.png", cv::IMREAD_GRAYSCALE);
  p.original = cv::imread(g + "01_original_resized.png", cv::IMREAD_COLOR);
  p.notehead = read_mask(g + "03_filtered_notehead.png");
  p.symbols = read_mask(g + "03_filtered_symbols.png");
  p.staff = read_mask(g + "03_filtered_staff.png");
  p.clefs_keys = read_mask(g + "03_filtered_clefs_keys.png");
  p.stems_rest = read_mask(g + "03_filtered_stems_rest.png");

  // 1) make_lines_stronger
  cv::Mat stronger = make_lines_stronger(p.staff, cv::Size(1, 2));
  cv::Mat stronger255 = stronger * 255;
  all_ok &= compare_image(sample, "04_staff_stronger", stronger255, cv::imread(g + "04_staff_stronger.png", cv::IMREAD_GRAYSCALE));

  // 2) 偵測（detect_single_staffs → group_staffs）
  StaffDetectionResult det = detect_staffs_in_image_detailed(p);
  json single = staffs_json(det.staffs);
  dump(dump_dir, sample + "_05_single_staffs", single);
  all_ok &= report(sample, "05_single_staffs", single, read_json(g + "05_single_staffs.json"));

  // 05a：水平配對
  const auto& pc = det.group.pieces;
  json fe = json::array();
  for (std::size_t k = 0; k < pc.features.size(); k += sr::horizontal_features) {
    json row = json::array();
    for (int c = 0; c < sr::horizontal_features; c++) row.push_back(static_cast<double>(pc.features[k + c]));
    fe.push_back(row);
  }
  json pieces{{"pairs", pairs_json(pc.pairs)}, {"features", fe}, {"probabilities", probs_json(pc.probabilities)}};
  dump(dump_dir, sample + "_05a_pieces", pieces);
  all_ok &= report(sample, "05a_pieces", pieces, read_json(g + "05a_pieces.json"), 1e-4);
  if (std::filesystem::exists(g + "05a_pieces_crops.npy")) {
    all_ok &= compare_floats(sample, "05a_pieces_crops", pc.crops,
                             {static_cast<long>(pc.pairs.size()), sr::channels, sr::horizontal_crop_height,
                              sr::horizontal_crop_width},
                             g + "05a_pieces_crops.npy", 1e-5);
  } else if (!pc.pairs.empty()) {
    std::printf("[%s] 05a_pieces_crops golden 不存在但 C++ 有水平配對\n", sample.c_str());
    all_ok = false;
  }
  json joined = staffs_json(det.group.joined);
  dump(dump_dir, sample + "_05b_joined_staffs", joined);
  all_ok &= report(sample, "05b_joined_staffs", joined, read_json(g + "05b_joined_staffs.json"));

  // 06a：頁面通道（第一次呼叫 page_channels 的結果）
  std::shared_ptr<sr::Page> page = pc.page ? pc.page : det.group.inputs.page;
  if (page) {
    for (int c = 0; c < sr::channels; c++) {
      all_ok &= compare_image(sample, "06a_page_ch" + std::to_string(c), page->layers_u8[c],
                              cv::imread(g + "06a_page_ch" + std::to_string(c) + ".png", cv::IMREAD_GRAYSCALE));
    }
    const double unit = pc.page ? 0 : det.group.inputs.unit_size;
    json pj{{"scale", page->scale},
            {"shape", json::array({page->layers_u8[0].rows, page->layers_u8[0].cols, sr::channels})}};
    json gp = read_json(g + "06a_page.json");
    if (!pc.page) pj["unit_size"] = unit;
    else gp.erase("unit_size");
    all_ok &= report(sample, "06a_page", pj, gp);
  } else if (std::filesystem::exists(g + "06a_page.json")) {
    std::printf("[%s] golden 有 06a_page，但 C++ 沒有建立頁面通道\n", sample.c_str());
    all_ok = false;
  }

  // 06b：垂直配對的 crop 與機率
  const auto& in = det.group.inputs;
  if (!dump_dir.empty()) {
    std::ofstream f(dump_dir + "/" + sample + "_06b_relation_crops.f32", std::ios::binary);
    f.write(reinterpret_cast<const char*>(in.crops.data()), static_cast<std::streamsize>(in.crops.size() * 4));
  }
  all_ok &= compare_floats(sample, "06b_relation_crops", in.crops,
                           {static_cast<long>(in.pairs.size()), sr::channels, sr::crop_height, sr::crop_width},
                           g + "06b_relation_crops.npy", 1e-5);
  json best = json::array();
  for (const auto& pr : det.group.probabilities) {
    best.push_back(sr::CLASSES[std::max_element(pr.begin(), pr.end()) - pr.begin()]);
  }
  json gsp = json::array();
  for (int k : sr::_select_grand_staffs(in.pairs, det.group.probabilities)) {
    gsp.push_back(json::array({in.pairs[k].first, in.pairs[k].second}));
  }
  json rel{{"pairs", pairs_json(in.pairs)},
           {"probabilities", probs_json(det.group.probabilities)},
           {"best", best},
           {"grand_staff_pairs", gsp}};
  dump(dump_dir, sample + "_06b_relations", rel);
  all_ok &= report(sample, "06b_relations", rel, read_json(g + "06b_relations.json"), 1e-4);

  json ms = multistaff_json(det.multi_staffs);
  dump(dump_dir, sample + "_06_multi_staffs", ms);
  all_ok &= report(sample, "06_multi_staffs", ms, read_json(g + "06_multi_staffs.json"));
  {
    std::string groups;
    for (const auto& m : det.multi_staffs)
      groups += std::to_string(m.staffs.size()) + (m.certain ? "c " : " ");
    std::printf("[%s] 分組（c = certain）：%s\n", sample.c_str(), groups.c_str());
  }

  // 3) repair_systems
  std::vector<MultiStaff> repaired = repair_systems(det.multi_staffs);
  json rj = multistaff_json(repaired);
  dump(dump_dir, sample + "_07_repaired", rj);
  all_ok &= report(sample, "07_repaired", rj, read_json(g + "07_repaired.json"));

  // 4) prepare_staff_image，依 parse_staffs 的順序
  std::vector<MultiStaff> staffs = repaired;
  std::vector<std::vector<int>> parts;
  for (const auto& row : staffs) {
    std::vector<int> pr;
    for (int i = 0; i < static_cast<int>(row.staffs.size()); i++) pr.push_back(i);
    parts.push_back(pr);
  }
  bool sizes_differ = false;
  for (const auto& row : staffs)
    if (row.staffs.size() != staffs[0].staffs.size()) sizes_differ = true;
  if (sizes_differ) {
    auto assigned = _assign_parts(staffs);
    if (!assigned.has_value()) {
      std::vector<MultiStaff> broken;
      for (const auto& row : staffs)
        for (const auto& s : row.break_apart()) broken.push_back(s);
      staffs = broken;
      parts.assign(staffs.size(), std::vector<int>{0});
    } else {
      parts = *assigned;
    }
  }
  std::size_t number_of_voices = 0;
  for (const auto& row : staffs) number_of_voices = std::max(number_of_voices, row.staffs.size());
  StaffRegions regions(staffs);
  int i = 0;
  for (int voice = 0; voice < static_cast<int>(number_of_voices); voice++) {
    for (std::size_t si = 0; si < staffs.size(); si++) {
      const auto& pr = parts[si];
      auto it = std::find(pr.begin(), pr.end(), voice);
      if (it == pr.end()) continue;
      const auto& staff = staffs[si].staffs[it - pr.begin()];
      PreparedStaff prep = prepare_staff_image(i, *staff, p.preprocessed, regions);
      char nm[64];
      std::snprintf(nm, sizeof(nm), "08_staff_%02d", i);
      cv::Mat gimg = cv::imread(g + nm + ".png", cv::IMREAD_UNCHANGED);
      if (gimg.empty()) {
        std::printf("[%s] %s golden 不存在（C++ 多產生了一個 staff）\n", sample.c_str(), nm);
        all_ok = false;
      } else {
        all_ok &= compare_image(sample, nm, prep.image, gimg);
        json tj = staff_json(*prep.transformed_staff);
        dump(dump_dir, sample + "_" + nm + "_transformed", tj);
        if (!dump_dir.empty()) cv::imwrite(dump_dir + "/" + sample + "_" + nm + ".png", prep.image);
        all_ok &= report(sample, std::string(nm) + "_transformed", tj, read_json(g + nm + "_transformed.json"));
      }
      i++;
    }
  }
  char nm[64];
  std::snprintf(nm, sizeof(nm), "08_staff_%02d.png", i);
  if (std::filesystem::exists(g + nm)) {
    std::printf("[%s] golden 有 %s，但 C++ 只產生 %d 個 staff\n", sample.c_str(), nm, i);
    all_ok = false;
  }
  return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> samples;
  std::string dump_dir;
  for (int a = 1; a < argc; a++) {
    std::string s = argv[a];
    if (s == "--dump" && a + 1 < argc) {
      dump_dir = argv[++a];
    } else {
      samples.push_back(s);
    }
  }
  if (samples.empty()) samples = {"tabi", "chorale", "melody"};
  bool ok = true;
  for (const auto& s : samples) {
    try {
      ok &= run_sample(s, dump_dir);
    } catch (const std::exception& e) {
      std::printf("[%s] 例外：%s\n", s.c_str(), e.what());
      ok = false;
    }
  }
  std::printf("%s\n", ok ? "ALL OK" : "有差異");
  return ok ? 0 : 1;
}
