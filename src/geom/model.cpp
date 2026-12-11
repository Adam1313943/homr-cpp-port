#include "geom/model.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

#include "geom/constants.h"
#include "geom/np_utils.h"

namespace homr {

SymbolPtr SymbolOnStaff::transform_coordinates(const PointTransform& t) const {
  SymbolPtr c = copy();
  c->center = t(center);
  return c;
}

// ---------------- StaffPoint ----------------

StaffPoint::StaffPoint(double x_, std::vector<double> y_, double angle_)
    : x(x_), y(std::move(y_)), angle(angle_) {
  if (y.size() % constants::number_of_lines_on_a_staff != 0) {
    throw std::runtime_error("A staff must consist of 5, 10, ... lines");
  }
  average_unit_size = np::mean(np::diff(y));
}

StaffPoint StaffPoint::merge(const StaffPoint& other) const {
  if (std::abs(x - other.x) > 1e-3) throw std::runtime_error("Can't merge points at different positions");
  std::vector<double> ys = y;
  ys.insert(ys.end(), other.y.begin(), other.y.end());
  std::stable_sort(ys.begin(), ys.end());
  double a = (angle + other.angle) / 2;
  return StaffPoint(x, ys, a);
}

int StaffPoint::find_position_in_unit_sizes(const AngledBoundingBox& box) const {
  double cy = box.center.y;
  std::size_t idx = 0;
  double best = std::abs(y[0] - cy);
  for (std::size_t i = 1; i < y.size(); i++) {
    double d = std::abs(y[i] - cy);
    if (d < best) {
      best = d;
      idx = i;
    }
  }
  double distance = y[idx] - cy;
  long distance_in_unit_sizes = py_round_int(2 * distance / average_unit_size);
  return static_cast<int>(2 * (static_cast<long>(y.size()) - static_cast<long>(idx)) +
                          distance_in_unit_sizes - 1);
}

StaffPoint StaffPoint::transform_coordinates(const PointTransform& t) const {
  std::vector<double> xs, ys;
  for (double v : y) {
    cv::Point2d p = t(cv::Point2d(x, v));
    xs.push_back(p.x);
    ys.push_back(p.y);
  }
  return StaffPoint(np::mean(xs), ys, angle);
}

// ---------------- Staff ----------------

Staff::Staff(std::vector<StaffPoint> g) : grid(std::move(g)) {
  if (grid.empty()) throw std::runtime_error("Staff: empty grid");
  min_x = grid.front().x;
  max_x = grid.back().x;
  min_y = *std::min_element(grid[0].y.begin(), grid[0].y.end());
  max_y = *std::max_element(grid[0].y.begin(), grid[0].y.end());
  std::vector<double> units;
  for (const auto& p : grid) {
    double mn = *std::min_element(p.y.begin(), p.y.end());
    double mx = *std::max_element(p.y.begin(), p.y.end());
    if (mn < min_y) min_y = mn;
    if (mx > max_y) max_y = mx;
    units.push_back(p.average_unit_size);
  }
  average_unit_size = np::median(units);
  y_tolerance = constants::max_number_of_ledger_lines * average_unit_size;
}

bool Staff::is_on_staff_zone(const AngledBoundingBox& item) const {
  const StaffPoint* p = get_at(item.center.x);
  if (p == nullptr) return false;
  if (item.center.y > p->y.back() + y_tolerance || item.center.y < p->y.front() - y_tolerance)
    return false;
  return true;
}

StaffPtr Staff::merge(const Staff& other) const {
  std::map<long, const StaffPoint*> a, b;
  for (const auto& p : grid) a[py_round_int(p.x)] = &p;
  for (const auto& p : other.grid) b[py_round_int(p.x)] = &p;
  std::vector<StaffPoint> g;
  for (const auto& [k, p] : a) {
    auto it = b.find(k);
    if (it != b.end()) g.push_back(p->merge(*it->second));
  }
  auto result = std::make_shared<Staff>(g);
  result->symbols = symbols;
  result->symbols.insert(result->symbols.end(), other.symbols.begin(), other.symbols.end());
  result->is_grandstaff = true;
  return result;
}

bool Staff::split(StaffPtr& upper, StaffPtr& lower) const {
  const std::size_t lines = constants::number_of_lines_on_a_staff;
  std::vector<const StaffPoint*> g;
  for (const auto& p : grid)
    if (p.y.size() == 2 * lines) g.push_back(&p);
  if (g.empty()) return false;
  std::vector<StaffPoint> ug, lg;
  std::vector<double> bounds;
  for (const auto* p : g) {
    ug.emplace_back(p->x, std::vector<double>(p->y.begin(), p->y.begin() + lines), p->angle);
    lg.emplace_back(p->x, std::vector<double>(p->y.begin() + lines, p->y.end()), p->angle);
    bounds.push_back((p->y[lines - 1] + p->y[lines]) / 2);
  }
  upper = std::make_shared<Staff>(ug);
  lower = std::make_shared<Staff>(lg);
  double boundary = np::median(bounds);
  for (const auto& s : symbols) {
    (s->center.y < boundary ? upper : lower)->add_symbol(s);
  }
  return true;
}

const StaffPoint* Staff::get_at(double x) const {
  const StaffPoint* closest = &grid[0];
  double best = std::abs(grid[0].x - x);
  for (std::size_t i = 1; i < grid.size(); i++) {
    double d = std::abs(grid[i].x - x);
    if (d < best) {
      best = d;
      closest = &grid[i];
    }
  }
  if (std::abs(closest->x - x) > constants::staff_position_tolerance) return nullptr;
  return closest;
}

std::vector<std::shared_ptr<Note>> Staff::get_notes() const {
  std::vector<std::shared_ptr<Note>> r;
  for (const auto& s : symbols)
    if (s->kind() == SymbolKind::Note) r.push_back(std::static_pointer_cast<Note>(s));
  return r;
}

StaffPtr Staff::extend_to_x_range(double mn, double mx) const {
  std::vector<StaffPoint> g = grid;
  if (mn >= 0 && mn < g.front().x) g.insert(g.begin(), StaffPoint(mn, g.front().y, g.front().angle));
  if (mx >= 0 && mx > g.back().x) g.push_back(StaffPoint(mx, g.back().y, g.back().angle));
  return std::make_shared<Staff>(g);
}

StaffPtr Staff::copy() const { return std::make_shared<Staff>(grid); }

StaffPtr Staff::transform_coordinates(const PointTransform& t) const {
  std::vector<StaffPoint> g;
  for (const auto& p : grid) g.push_back(p.transform_coordinates(t));
  auto c = std::make_shared<Staff>(g);
  for (const auto& s : symbols) c->symbols.push_back(s->transform_coordinates(t));
  c->is_grandstaff = is_grandstaff;
  return c;
}

// ---------------- MultiStaff ----------------

MultiStaff::MultiStaff(std::vector<StaffPtr> s, std::vector<RotatedBoundingBox> c, bool cert)
    : staffs(std::move(s)), connections(std::move(c)), certain(cert) {
  std::stable_sort(staffs.begin(), staffs.end(),
                   [](const StaffPtr& a, const StaffPtr& b) { return a->min_y < b->min_y; });
}

MultiStaff MultiStaff::merge(const MultiStaff& other) const {
  std::vector<StaffPtr> us;
  std::vector<RotatedBoundingBox> uc;
  auto add_staff = [&](const StaffPtr& s) {
    if (std::find(us.begin(), us.end(), s) == us.end()) us.push_back(s);
  };
  auto add_conn = [&](const RotatedBoundingBox& c) {
    if (std::find(uc.begin(), uc.end(), c) == uc.end()) uc.push_back(c);
  };
  for (const auto& s : staffs) add_staff(s);
  for (const auto& s : other.staffs) add_staff(s);
  for (const auto& c : connections) add_conn(c);
  for (const auto& c : other.connections) add_conn(c);
  return MultiStaff(us, uc);
}

std::vector<MultiStaff> MultiStaff::break_apart() const {
  std::vector<MultiStaff> r;
  for (const auto& s : staffs) r.emplace_back(std::vector<StaffPtr>{s}, std::vector<RotatedBoundingBox>{});
  return r;
}

}  // namespace homr
