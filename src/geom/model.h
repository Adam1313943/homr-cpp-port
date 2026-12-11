// 對應 homr/model.py（不含 InputPredictions，那個在 common/types.h）
//
// 身分語意：Staff 與 SymbolOnStaff 一律以 std::shared_ptr 持有，指標相等 = Python `is`。
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "geom/bounding_boxes.h"

namespace homr {

using PointTransform = std::function<cv::Point2d(cv::Point2d)>;

enum class StemDirection { UP = 1, DOWN = 2 };
inline const char* stem_direction_name(StemDirection d) {
  return d == StemDirection::UP ? "UP" : "DOWN";
}

enum class SymbolKind { Accidental, Rest, Note, BarLine, Clef };

class SymbolOnStaff {
 public:
  explicit SymbolOnStaff(cv::Point2d c) : center(c) {}
  virtual ~SymbolOnStaff() = default;
  virtual SymbolKind kind() const = 0;
  virtual const char* type_name() const = 0;
  virtual std::shared_ptr<SymbolOnStaff> copy() const = 0;
  // copy() 後把 center 換成 transformation(center)
  std::shared_ptr<SymbolOnStaff> transform_coordinates(const PointTransform& t) const;

  cv::Point2d center;
};
using SymbolPtr = std::shared_ptr<SymbolOnStaff>;

class Accidental : public SymbolOnStaff {
 public:
  Accidental(const BoundingBox& b, int pos) : SymbolOnStaff(b.center), box(b), position(pos) {}
  SymbolKind kind() const override { return SymbolKind::Accidental; }
  const char* type_name() const override { return "Accidental"; }
  SymbolPtr copy() const override { return std::make_shared<Accidental>(box, position); }
  BoundingBox box;
  int position;
};

class Rest : public SymbolOnStaff {
 public:
  explicit Rest(const BoundingBox& b) : SymbolOnStaff(b.center), box(b) {}
  SymbolKind kind() const override { return SymbolKind::Rest; }
  const char* type_name() const override { return "Rest"; }
  SymbolPtr copy() const override { return std::make_shared<Rest>(box); }
  BoundingBox box;
  bool has_dot = false;
};

class Note : public SymbolOnStaff {
 public:
  Note(const BoundingEllipse& b, int pos, std::optional<RotatedBoundingBox> s,
       std::optional<StemDirection> dir)
      : SymbolOnStaff(b.center), box(b), position(pos), stem(std::move(s)), stem_direction(dir) {}
  SymbolKind kind() const override { return SymbolKind::Note; }
  const char* type_name() const override { return "Note"; }
  SymbolPtr copy() const override {
    return std::make_shared<Note>(box, position, stem, stem_direction);
  }
  BoundingEllipse box;
  int position;
  bool has_dot = false;
  std::optional<RotatedBoundingBox> stem;
  std::optional<StemDirection> stem_direction;
  std::vector<RotatedBoundingBox> beams;
  std::vector<RotatedBoundingBox> flags;
};

class BarLine : public SymbolOnStaff {
 public:
  // BarLine(box, center=None)：center 為 None 時用 box.center
  explicit BarLine(const RotatedBoundingBox& b) : SymbolOnStaff(b.center), box(b) {}
  BarLine(const RotatedBoundingBox& b, cv::Point2d c) : SymbolOnStaff(c), box(b) {}
  SymbolKind kind() const override { return SymbolKind::BarLine; }
  const char* type_name() const override { return "BarLine"; }
  // 1.0.0：copy 保留 center
  SymbolPtr copy() const override { return std::make_shared<BarLine>(box, center); }
  RotatedBoundingBox box;
};

class Clef : public SymbolOnStaff {
 public:
  explicit Clef(const BoundingBox& b) : SymbolOnStaff(b.center), box(b) {}
  SymbolKind kind() const override { return SymbolKind::Clef; }
  const char* type_name() const override { return "Clef"; }
  SymbolPtr copy() const override { return std::make_shared<Clef>(box); }
  BoundingBox box;
};

class StaffPoint {
 public:
  // y 的數量必須是 5 的倍數，否則丟 std::runtime_error
  StaffPoint(double x, std::vector<double> y, double angle);

  double x;
  std::vector<double> y;
  double angle;
  double average_unit_size;

  StaffPoint merge(const StaffPoint& other) const;
  int find_position_in_unit_sizes(const AngledBoundingBox& box) const;
  StaffPoint transform_coordinates(const PointTransform& t) const;
};

class Staff;
using StaffPtr = std::shared_ptr<Staff>;

class Staff {
 public:
  // grid 為空時丟 std::runtime_error（Python 為 IndexError）
  explicit Staff(std::vector<StaffPoint> grid);

  std::vector<StaffPoint> grid;
  double min_x, max_x, min_y, max_y;
  double average_unit_size;
  std::vector<SymbolPtr> symbols;
  bool is_grandstaff = false;
  double y_tolerance;

  bool is_on_staff_zone(const AngledBoundingBox& item) const;
  StaffPtr merge(const Staff& other) const;
  // 回傳 false 代表 Python 回傳 None
  bool split(StaffPtr& upper, StaffPtr& lower) const;
  void add_symbol(const SymbolPtr& s) { symbols.push_back(s); }
  // nullptr 代表 None
  const StaffPoint* get_at(double x) const;
  std::vector<std::shared_ptr<Note>> get_notes() const;
  StaffPtr extend_to_x_range(double min_x, double max_x) const;
  StaffPtr copy() const;
  StaffPtr transform_coordinates(const PointTransform& t) const;
};

class MultiStaff {
 public:
  // staffs 依 min_y 穩定排序
  MultiStaff(std::vector<StaffPtr> staffs, std::vector<RotatedBoundingBox> connections,
             bool certain = false);

  std::vector<StaffPtr> staffs;
  std::vector<RotatedBoundingBox> connections;
  // 1.0.0：staff_relations 模型確定這些 staff 屬於同一系統
  bool certain = false;

  // merge／break_apart 不帶 certain（結果的 certain = false），與 Python 相同
  MultiStaff merge(const MultiStaff& other) const;
  std::vector<MultiStaff> break_apart() const;
};

}  // namespace homr
