#include "geom/note_detection.h"

#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

#include "geom/constants.h"
#include "geom/np_utils.h"

namespace homr {

IntRect adjust_bbox(const IntRect& bbox, const cv::Mat& noteheads) {
  long ys, ye, xs, xe;
  np_slice(bbox[1], bbox[3], noteheads.rows, ys, ye);
  np_slice(bbox[0], bbox[2], noteheads.cols, xs, xe);
  long mn = -1, mx = -1;
  for (long y = ys; y < ye; y++) {
    const uchar* row = noteheads.ptr<uchar>(static_cast<int>(y));
    for (long x = xs; x < xe; x++) {
      if (row[x] > 0) {
        long r = y - ys;
        if (mn < 0) mn = r;
        mx = r;
        break;
      }
    }
  }
  if (mn < 0) return bbox;
  long top = mn + bbox[1] - 1;
  long bottom = mx + bbox[1] + 1;
  return IntRect{bbox[0], top, bbox[2], bottom};
}

namespace {
std::pair<long, long> get_center(const IntRect& b) {
  long cen_y = py_round_int(static_cast<double>(b[1] + b[3]) / 2);
  long cen_x = py_round_int(static_cast<double>(b[0] + b[2]) / 2);
  return {cen_x, cen_y};
}
}  // namespace

std::vector<IntRect> check_bbox_size(const IntRect& bbox, const cv::Mat& noteheads, double unit_size) {
  long w = bbox[2] - bbox[0];
  long h = bbox[3] - bbox[1];
  long cen_x = get_center(bbox).first;
  double note_w = constants::NOTEHEAD_SIZE_RATIO * unit_size;
  double note_h = unit_size;

  std::vector<IntRect> new_bbox;
  if (std::abs(w - note_w) > std::abs(w - note_w * 2)) {
    IntRect left_box{bbox[0], bbox[1], cen_x, bbox[3]};
    IntRect right_box{cen_x, bbox[1], bbox[2], bbox[3]};
    left_box = adjust_bbox(left_box, noteheads);
    right_box = adjust_bbox(right_box, noteheads);
    auto l = check_bbox_size(left_box, noteheads, unit_size);
    new_bbox.insert(new_bbox.end(), l.begin(), l.end());
    auto r = check_bbox_size(right_box, noteheads, unit_size);
    new_bbox.insert(new_bbox.end(), r.begin(), r.end());
  }
  if (!new_bbox.empty()) {
    std::vector<IntRect> tmp;
    for (const auto& b : new_bbox) {
      auto c = check_bbox_size(b, noteheads, unit_size);
      tmp.insert(tmp.end(), c.begin(), c.end());
    }
    new_bbox = tmp;
  } else {
    long num_notes = py_round_int(static_cast<double>(h) / note_h);
    if (num_notes > 0) {
      long sub_h = py_floordiv_int(h, num_notes);
      for (long i = 0; i < num_notes; i++) {
        new_bbox.push_back(IntRect{bbox[0], bbox[1] + i * sub_h, bbox[2], bbox[1] + (i + 1) * sub_h});
      }
    }
  }
  return new_bbox;
}

std::vector<NoteheadWithStem> split_clumps_of_noteheads(const NoteheadWithStem& notehead,
                                                        const cv::Mat& noteheads, const Staff& staff) {
  IntRect bbox{static_cast<long>(notehead.notehead.top_left.x),
               static_cast<long>(notehead.notehead.top_left.y),
               static_cast<long>(notehead.notehead.bottom_right.x),
               static_cast<long>(notehead.notehead.bottom_right.y)};
  auto split_boxes = check_bbox_size(bbox, noteheads, staff.average_unit_size);
  if (split_boxes.size() <= 1) return {notehead};
  std::vector<NoteheadWithStem> result;
  NoteheadWithStem current = notehead;
  for (const auto& box : split_boxes) {
    auto center = get_center(box);
    RotRect r{static_cast<double>(center.first), static_cast<double>(center.second),
              static_cast<double>(box[2] - box[0]), static_cast<double>(box[3] - box[1]), 0};
    current = NoteheadWithStem{make_bounding_ellipse(r, current.notehead.contours, current.notehead.debug_id),
                               current.stem, current.stem_direction};
    result.push_back(current);
  }
  return result;
}

std::vector<NoteheadWithStem> combine_noteheads_with_stems(std::vector<BoundingEllipse> noteheads,
                                                           const std::vector<RotatedBoundingBox>& stems) {
  std::vector<NoteheadWithStem> result;
  std::stable_sort(noteheads.begin(), noteheads.end(),
                   [](const BoundingEllipse& a, const BoundingEllipse& b) { return a.box.cy < b.box.cy; });
  for (const auto& notehead : noteheads) {
    BoundingEllipse thickened = notehead.make_box_thicker(15);
    bool found = false;
    for (const auto& stem : stems) {
      if (stem.is_overlapping(thickened)) {
        bool is_stem_above = stem.center.y < notehead.center.y;
        StemDirection dir = is_stem_above ? StemDirection::UP : StemDirection::DOWN;
        result.push_back(NoteheadWithStem{notehead, stem, dir});
        found = true;
        break;
      }
    }
    if (!found) result.push_back(NoteheadWithStem{notehead, std::nullopt, std::nullopt});
  }
  return result;
}

std::vector<std::shared_ptr<Note>> add_notes_to_staffs(const std::vector<StaffPtr>& staffs,
                                                       const std::vector<NoteheadWithStem>& noteheads,
                                                       const cv::Mat& /*symbols*/,
                                                       const cv::Mat& notehead_pred) {
  std::vector<std::shared_ptr<Note>> result;
  for (const auto& staff : staffs) {
    for (const auto& chunk : noteheads) {
      if (!staff->is_on_staff_zone(chunk.notehead)) continue;
      cv::Point2d center = chunk.notehead.center;
      const StaffPoint* point = staff->get_at(center.x);
      if (point == nullptr) continue;
      if (chunk.notehead.size.x < 0.5 * point->average_unit_size ||
          chunk.notehead.size.y < 0.5 * point->average_unit_size)
        continue;
      for (const auto& nh : split_clumps_of_noteheads(chunk, notehead_pred, *staff)) {
        point = staff->get_at(center.x);
        if (point == nullptr) continue;
        double u = point->average_unit_size;
        if (nh.notehead.size.x < 0.5 * u || nh.notehead.size.x > 3 * u || nh.notehead.size.y < 0.5 * u ||
            nh.notehead.size.y > 2 * u)
          continue;
        int position = point->find_position_in_unit_sizes(nh.notehead);
        auto note = std::make_shared<Note>(nh.notehead, position, nh.stem, nh.stem_direction);
        result.push_back(note);
        staff->add_symbol(note);
      }
    }
  }
  return result;
}

cv::Mat prepare_bar_line_image(const cv::Mat& image) {
  cv::Mat kernel = cv::Mat::ones(5, 3, CV_8U);
  cv::Mat out;
  cv::dilate(image, out, kernel, cv::Point(-1, -1), 1);
  return out;
}

std::vector<RotatedBoundingBox> detect_bar_lines(const std::vector<RotatedBoundingBox>& bar_lines,
                                                 double unit_size) {
  std::vector<RotatedBoundingBox> result;
  for (const auto& b : bar_lines) {
    if (b.size.y < constants::bar_line_min_height(unit_size)) continue;
    if (b.size.x > constants::bar_line_max_width(unit_size)) continue;
    result.push_back(b);
  }
  return result;
}

}  // namespace homr
