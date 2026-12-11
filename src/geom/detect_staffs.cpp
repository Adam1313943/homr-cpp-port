#include "geom/detect_staffs.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "geom/bar_line_detection.h"
#include "geom/grand_staff_rescue.h"
#include "geom/np_utils.h"
#include "geom/staff_detection.h"

namespace homr {

// 【拍譜成聲擴充，homr 原版沒有】丟掉夾在正常譜表之間的短「假譜表」。
// 薄紙背面透過來的五線、和弦標記列等，偶爾會被偵測成一段很短的譜表，
// 之後變成多出來的聲部（播放時多一串怪聲）。實測假譜表寬度只有正常譜表的 24～40%，
// 而且上下都有正常寬度的譜表；音符數不可靠（會分到鄰近真譜表的符頭）。
// 條件：寬度 < 中位數寬度 × 0.5，且上方、下方都存在寬度正常的譜表
// （所以最後一行較短的正常譜表、第一行的縮排都不受影響）。
static std::vector<StaffPtr> drop_short_interleaved_staffs(std::vector<StaffPtr> staffs) {
  if (staffs.size() < 3) return staffs;
  std::vector<double> widths;
  for (const auto& st : staffs) widths.push_back(st->max_x - st->min_x);
  const double limit = np::median(widths) * 0.5;
  auto is_wide = [&](const StaffPtr& st) { return st->max_x - st->min_x >= limit; };
  std::vector<StaffPtr> kept;
  for (const auto& st : staffs) {
    if (!is_wide(st)) {
      bool above = false, below = false;
      for (const auto& other : staffs) {
        if (!is_wide(other)) continue;
        if (other->max_y < st->min_y) above = true;
        if (other->min_y > st->max_y) below = true;
      }
      if (above && below) {
        if (std::getenv("HOMR_STAFF_STATS"))
          std::cerr << "略過短譜表 x=" << st->min_x << ".." << st->max_x << " y=" << st->min_y << "\n";
        continue;
      }
    }
    kept.push_back(st);
  }
  return kept;
}

PredictedSymbols predict_symbols(const InputPredictions& predictions) {
  PredictedSymbols r;
  SizeLimit nh_min{4, 4};
  r.noteheads = create_bounding_ellipses(predictions.notehead, false, &nh_min);
  SizeLimit sf_min{5, 1}, sf_max{10000, 100};
  r.staff_fragments = create_rotated_bounding_boxes(predictions.staff, true, &sf_min, &sf_max);
  SizeLimit ck_min{20, 40}, ck_max{1000, 1000};
  r.clefs_keys = create_rotated_bounding_boxes(predictions.clefs_keys, false, &ck_min, &ck_max);
  r.stems_rest = create_rotated_bounding_boxes(predictions.stems_rest);
  cv::Mat bar_line_img = prepare_bar_line_image(predictions.stems_rest);
  SizeLimit bl_min{1, 5};
  r.bar_lines = create_rotated_bounding_boxes(bar_line_img, true, &bl_min);
  return r;
}

SingleStaffs detect_single_staffs(InputPredictions& predictions, const DetectOptions& options) {
  predictions.staff = make_lines_stronger(predictions.staff, cv::Size(1, 2));
  PredictedSymbols symbols = predict_symbols(predictions);
  symbols.staff_fragments = break_wide_fragments(symbols.staff_fragments);

  SingleStaffs out;
  out.noteheads_with_stems = combine_noteheads_with_stems(symbols.noteheads, symbols.stems_rest);
  const auto& nws = out.noteheads_with_stems;
  double average_note_head_height;
  if (!nws.empty()) {
    std::vector<double> h;
    for (const auto& n : nws) h.push_back(n.notehead.size.y);
    average_note_head_height = np::median(h);
  } else {
    auto u = estimate_unit_size_from_clefs(symbols.staff_fragments, symbols.clefs_keys);
    if (!u.has_value()) throw std::runtime_error("No noteheads or clefs found");
    average_note_head_height = *u;
  }
  out.average_note_head_height = average_note_head_height;

  std::vector<BoundingEllipse> all_noteheads;
  std::vector<RotatedBoundingBox> all_stems;
  for (const auto& n : nws) {
    all_noteheads.push_back(n.notehead);
    if (n.stem.has_value()) all_stems.push_back(*n.stem);
  }
  std::vector<RotatedBoundingBox> bar_lines_or_rests;
  for (const auto& line : symbols.bar_lines) {
    if (!line.is_overlapping_with_any(all_noteheads) && !line.is_overlapping_with_any(all_stems))
      bar_lines_or_rests.push_back(line);
  }
  out.bar_line_boxes = detect_bar_lines(bar_lines_or_rests, average_note_head_height);

  out.staffs = detect_staff(predictions.staff, symbols.staff_fragments, symbols.clefs_keys, out.bar_line_boxes,
                            predictions.symbols);
  if (out.staffs.empty()) throw std::runtime_error("No staffs found");

  add_bar_lines_to_staffs(out.staffs, out.bar_line_boxes);
  out.notes = add_notes_to_staffs(out.staffs, out.noteheads_with_stems, predictions.symbols, predictions.notehead);
  if (options.drop_short_interleaved_staffs) {
    out.staffs = drop_short_interleaved_staffs(std::move(out.staffs));
    if (out.staffs.empty()) throw std::runtime_error("No staffs found");
  }
  return out;
}

std::vector<MultiStaff> group_staffs(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs_in,
                                     GroupTrace* trace, const DetectOptions& options) {
  namespace sr = staff_relations;
  auto staffs = sr::join_pieces_with_model(predictions, staffs_in, trace ? &trace->pieces : nullptr);
  auto inputs = sr::page_inputs(predictions, staffs);
  auto probabilities = sr::get_model(sr::model_path())
                           .predict(inputs.crops, static_cast<int>(inputs.pairs.size()), sr::crop_height,
                                    sr::crop_width);
  if (std::getenv("HOMR_STAFF_STATS")) {
    for (std::size_t k = 0; k < inputs.pairs.size(); k++) {
      const auto& p = probabilities[k];
      const int best = static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
      std::cerr << "Staffs " << inputs.pairs[k].first << " and " << inputs.pairs[k].second << ": " << sr::CLASSES[best]
                << " (separate " << p[0] << ", same system " << p[1] << ", grand staff " << p[2] << ")\n";
    }
  }
  // 【拍譜成聲擴充】大譜表補救（關閉時 extra 為空，與 homr 1.0.0 相同）
  std::vector<int> extra;
  if (options.rescue_grand_staffs || std::getenv("HOMR_GRAND_DEBUG"))
    extra = rescue_grand_staffs(predictions, staffs, inputs.pairs, probabilities);
  if (!options.rescue_grand_staffs) extra.clear();
  auto result = sr::group_staffs(staffs, inputs.pairs, probabilities, extra);
  if (trace) {
    trace->joined = staffs;
    trace->inputs = std::move(inputs);
    trace->probabilities = std::move(probabilities);
  }
  return result;
}

StaffDetectionResult detect_staffs_in_image_detailed(InputPredictions& predictions, const DetectOptions& options) {
  SingleStaffs single = detect_single_staffs(predictions, options);
  StaffDetectionResult out;
  out.staffs = single.staffs;
  out.noteheads_with_stems = std::move(single.noteheads_with_stems);
  out.bar_line_boxes = std::move(single.bar_line_boxes);
  out.average_note_head_height = single.average_note_head_height;
  out.multi_staffs = group_staffs(predictions, single.staffs, &out.group, options);
  return out;
}

std::vector<MultiStaff> detect_staffs_in_image(InputPredictions& predictions, const DetectOptions& options) {
  SingleStaffs single = detect_single_staffs(predictions, options);
  return group_staffs(predictions, single.staffs, nullptr, options);
}

}  // namespace homr
