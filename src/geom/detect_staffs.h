// 對應 homr/main.py 的 predict_symbols、detect_single_staffs、group_staffs、detect_staffs_in_image
// （不含 Debug、title 偵測）
#pragma once

#include <vector>

#include "common/types.h"
#include "geom/bounding_boxes.h"
#include "geom/model.h"
#include "geom/note_detection.h"
#include "geom/staff_relations.h"

namespace homr {

struct PredictedSymbols {
  std::vector<BoundingEllipse> noteheads;
  std::vector<RotatedBoundingBox> staff_fragments;
  std::vector<RotatedBoundingBox> clefs_keys;
  std::vector<RotatedBoundingBox> stems_rest;
  std::vector<RotatedBoundingBox> bar_lines;
};

PredictedSymbols predict_symbols(const InputPredictions& predictions);

struct DetectOptions {
  // 【拍譜成聲擴充，homr 原版沒有】丟掉夾在正常譜表之間的短「假譜表」。
  // 預設關閉＝忠實對齊 homr 1.0.0（beauty_raw2 的 y≈1598 短譜表要保留才能重現 Python 的分組）。
  bool drop_short_interleaved_staffs = false;
  // 【拍譜成聲擴充，homr 原版沒有】大譜表補救（geom/grand_staff_rescue.h）：模型判成「同一系統」
  // 但沒選成大譜表的相鄰譜表，若影像上有大括號等證據就補判成大譜表。
  // 預設關閉＝忠實對齊 homr 1.0.0。
  bool rescue_grand_staffs = false;
};

// 對應 main.py 的 SingleStaffs（不含 predictions／debug／to_input_image）
struct SingleStaffs {
  std::vector<StaffPtr> staffs;  // 05_single_staffs：detect_staff → add_bar_lines_to_staffs → add_notes_to_staffs
  std::vector<std::shared_ptr<Note>> notes;
  std::vector<NoteheadWithStem> noteheads_with_stems;
  std::vector<RotatedBoundingBox> bar_line_boxes;
  double average_note_head_height = 0;
};

// 對應 detect_single_staffs：predictions 為 filter_predictions 之後、尚未 make_lines_stronger 的結果。
// 本函式開頭會做 predictions.staff = make_lines_stronger(predictions.staff, (1, 2))（原地修改）。
// 找不到音符／譜號、找不到譜表時丟 std::runtime_error（Python 為 NoStaffDetectedError）。
SingleStaffs detect_single_staffs(InputPredictions& predictions, const DetectOptions& options = {});

// group_staffs 的中間結果（給比對／除錯用）
struct GroupTrace {
  staff_relations::PiecesTrace pieces;      // 05a
  std::vector<StaffPtr> joined;             // 05b
  staff_relations::PageInputs inputs;       // 06a（page）、06b（pairs、crops）
  staff_relations::Probabilities probabilities;  // 06b
};

// 對應 main.group_staffs：join_pieces_with_model → page_inputs → 模型 → staff_relations.group_staffs。
// predictions 需為 make_lines_stronger 之後（即 detect_single_staffs 之後）的結果。
// options 只用到 rescue_grand_staffs。
std::vector<MultiStaff> group_staffs(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs,
                                     GroupTrace* trace = nullptr, const DetectOptions& options = {});

// 偵測過程的中間結果（給比對／除錯用）
struct StaffDetectionResult {
  std::vector<StaffPtr> staffs;                   // 05_single_staffs（已加入小節線與音符，尚未分組）
  std::vector<MultiStaff> multi_staffs;           // 06_multi_staffs
  std::vector<NoteheadWithStem> noteheads_with_stems;
  std::vector<RotatedBoundingBox> bar_line_boxes;
  double average_note_head_height = 0;
  GroupTrace group;
};

// 對應 detect_staffs_in_image（不含 title 偵測）
StaffDetectionResult detect_staffs_in_image_detailed(InputPredictions& predictions,
                                                     const DetectOptions& options = {});

std::vector<MultiStaff> detect_staffs_in_image(InputPredictions& predictions, const DetectOptions& options = {});

}  // namespace homr
