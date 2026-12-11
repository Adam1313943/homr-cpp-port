// 對應 homr/note_detection.py 與 homr/bar_line_detection.py
#pragma once

#include <array>
#include <optional>
#include <vector>

#include "geom/bounding_boxes.h"
#include "geom/model.h"

namespace homr {

struct NoteheadWithStem {
  BoundingEllipse notehead;
  std::optional<RotatedBoundingBox> stem;
  std::optional<StemDirection> stem_direction;
};

using IntRect = std::array<long, 4>;  // (x1, y1, x2, y2)

IntRect adjust_bbox(const IntRect& bbox, const cv::Mat& noteheads);
std::vector<IntRect> check_bbox_size(const IntRect& bbox, const cv::Mat& noteheads, double unit_size);
std::vector<NoteheadWithStem> split_clumps_of_noteheads(const NoteheadWithStem& notehead,
                                                        const cv::Mat& noteheads, const Staff& staff);
std::vector<NoteheadWithStem> combine_noteheads_with_stems(std::vector<BoundingEllipse> noteheads,
                                                           const std::vector<RotatedBoundingBox>& stems);
// 會把 Note 加進 staffs 的 symbols
std::vector<std::shared_ptr<Note>> add_notes_to_staffs(const std::vector<StaffPtr>& staffs,
                                                       const std::vector<NoteheadWithStem>& noteheads,
                                                       const cv::Mat& symbols,
                                                       const cv::Mat& notehead_pred);

// bar_line_detection.py
cv::Mat prepare_bar_line_image(const cv::Mat& image);
std::vector<RotatedBoundingBox> detect_bar_lines(const std::vector<RotatedBoundingBox>& bar_lines,
                                                 double unit_size);

}  // namespace homr
