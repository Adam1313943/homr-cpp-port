// staff_relations 水平拼接（join_pieces_with_model）與 Python 的比對（合成測資，見 make_pieces_case.py）。
// 用法：pieces_compare <golden 資料夾> <make_pieces_case 輸出資料夾>
// 需要 HOMR_MODELS_DIR=<workspace>/models_v1
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "geom/staff_relations.h"

using nlohmann::json;
using namespace homr;
namespace sr = homr::staff_relations;

static cv::Mat read_mask(const std::string& path) {
  cv::Mat m = cv::imread(path, cv::IMREAD_GRAYSCALE);
  if (m.empty()) throw std::runtime_error("cannot read " + path);
  cv::Mat r;
  cv::threshold(m, r, 0, 1, cv::THRESH_BINARY);
  return r;
}

static json read_json(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  return json::parse(f);
}

static std::vector<float> read_npy_f32(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  char pre[10];
  f.read(pre, 10);
  uint16_t hlen = static_cast<uint8_t>(pre[8]) | (static_cast<uint8_t>(pre[9]) << 8);
  f.seekg(10 + hlen);
  std::vector<float> d;
  float v;
  while (f.read(reinterpret_cast<char*>(&v), 4)) d.push_back(v);
  return d;
}

static json staff_json(const Staff& s) {
  json grid = json::array();
  for (const auto& p : s.grid) grid.push_back(json{{"x", p.x}, {"y", p.y}, {"angle", p.angle}});
  return json{{"min_x", s.min_x}, {"max_x", s.max_x}, {"min_y", s.min_y}, {"max_y", s.max_y},
              {"average_unit_size", s.average_unit_size}, {"grid", grid}};
}

// 數值最大相對誤差；結構不同時回傳 inf
static double max_diff(const json& a, const json& b) {
  if (b.is_number()) return a.is_number() ? std::abs(a.get<double>() - b.get<double>()) / std::max(1.0, std::abs(b.get<double>())) : INFINITY;
  if (b.is_array()) {
    if (!a.is_array() || a.size() != b.size()) return INFINITY;
    double m = 0;
    for (std::size_t i = 0; i < b.size(); i++) m = std::max(m, max_diff(a[i], b[i]));
    return m;
  }
  if (b.is_object()) {
    double m = 0;
    for (auto it = b.begin(); it != b.end(); ++it) {
      if (!a.contains(it.key())) return INFINITY;
      m = std::max(m, max_diff(a[it.key()], it.value()));
    }
    return m;
  }
  return a == b ? 0 : INFINITY;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "用法：pieces_compare <golden 資料夾> <測資資料夾>\n";
    return 2;
  }
  std::string g = std::string(argv[1]) + "/", c = std::string(argv[2]) + "/";
  InputPredictions p;
  p.preprocessed = cv::imread(g + "01_preprocessed.png", cv::IMREAD_GRAYSCALE);
  p.notehead = read_mask(g + "03_filtered_notehead.png");
  p.symbols = read_mask(g + "03_filtered_symbols.png");
  p.staff = read_mask(g + "04_staff_stronger.png");
  p.clefs_keys = read_mask(g + "03_filtered_clefs_keys.png");
  p.stems_rest = read_mask(g + "03_filtered_stems_rest.png");
  std::vector<StaffPtr> staffs;
  for (const auto& d : read_json(c + "input_staffs.json")) {
    std::vector<StaffPoint> grid;
    for (const auto& q : d["grid"]) grid.emplace_back(q["x"].get<double>(), q["y"].get<std::vector<double>>(), q["angle"].get<double>());
    staffs.push_back(std::make_shared<Staff>(grid));
  }
  sr::PiecesTrace trace;
  auto joined = sr::join_pieces_with_model(p, staffs, &trace);
  bool ok = true;
  json gp = read_json(c + "pieces.json");
  json pairs = json::array();
  for (const auto& [i, j] : trace.pairs) pairs.push_back(json::array({i, j}));
  bool pairs_ok = pairs == gp["pairs"];
  ok &= pairs_ok;
  json feats = json::array();
  for (std::size_t k = 0; k < trace.features.size(); k += 5) {
    json row = json::array();
    for (int q = 0; q < 5; q++) row.push_back(static_cast<double>(trace.features[k + q]));
    feats.push_back(row);
  }
  json probs = json::array();
  for (const auto& pr : trace.probabilities) {
    json row = json::array();
    for (float v : pr) row.push_back(static_cast<double>(v));
    probs.push_back(row);
  }
  double fd = max_diff(feats, gp["features"]), pd = max_diff(probs, gp["probabilities"]);
  auto gc = read_npy_f32(c + "crops.npy");
  double cd = gc.size() == trace.crops.size() ? 0 : INFINITY;
  long inexact = 0;
  if (std::isfinite(cd))
    for (std::size_t k = 0; k < gc.size(); k++) {
      double d = std::abs(static_cast<double>(gc[k]) - trace.crops[k]);
      if (d != 0) inexact++;
      cd = std::max(cd, d);
    }
  json jj = json::array();
  for (const auto& s : joined) jj.push_back(staff_json(*s));
  double jd = max_diff(jj, read_json(c + "joined.json"));
  ok &= fd <= 1e-5 && pd <= 1e-4 && cd <= 1e-5 && jd == 0;
  std::printf("pairs %s（%zu）、features max=%.3g、probabilities max=%.3g、crops max=%.3g（非完全相等 %ld）、joined max=%.3g（%zu 個）→ %s\n",
              pairs_ok ? "一致" : "不同", trace.pairs.size(), fd, pd, cd, inexact, jd, joined.size(), ok ? "OK" : "DIFF");
  return ok ? 0 : 1;
}
