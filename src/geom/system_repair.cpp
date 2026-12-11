#include "geom/system_repair.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

#include "geom/constants.h"
#include "geom/np_utils.h"

namespace homr {

namespace {

// collections.Counter（保留插入順序）
struct Counter {
  std::vector<std::pair<Layout, int>> items;
  void add(const Layout& l, int n = 1) {
    for (auto& it : items) {
      if (it.first == l) {
        it.second += n;
        return;
      }
    }
    items.emplace_back(l, n);
  }
  int get(const Layout& l) const {
    for (const auto& it : items)
      if (it.first == l) return it.second;
    return 0;
  }
  bool contains(const Layout& l) const {
    for (const auto& it : items)
      if (it.first == l) return true;
    return false;
  }
  std::size_t size() const { return items.size(); }
  // most_common(n)：依 count 由大到小，同數量保持插入順序
  std::vector<std::pair<Layout, int>> most_common(std::size_t n) const {
    auto v = items;
    std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    if (v.size() > n) v.resize(n);
    return v;
  }
};

std::vector<StaffPtr> flatten_staffs(const std::vector<MultiStaff>& staffs) {
  std::vector<StaffPtr> r;
  for (const auto& m : staffs)
    for (const auto& s : m.staffs) r.push_back(s);
  return r;
}

bool is_uniform(const std::vector<MultiStaff>& staffs) {
  std::vector<Layout> ls;
  for (const auto& r : staffs) {
    Layout l = _layout(r);
    if (std::find(ls.begin(), ls.end(), l) == ls.end()) ls.push_back(l);
  }
  return ls.size() == 1;
}

std::optional<Layout> most_common(const Counter& layouts) {
  if (layouts.size() == 0) return std::nullopt;
  auto mc = layouts.most_common(2);
  if (mc.size() > 1 && mc[1].second == mc[0].second) return std::nullopt;
  return mc[0].first;
}

std::optional<double> vertical_gap(const Staff& upper, const Staff& lower) {
  std::map<long, const StaffPoint*> upper_points;
  for (const auto& p : upper.grid) upper_points[py_round_int(p.x)] = &p;
  std::vector<double> gaps;
  for (const auto& p : lower.grid) {
    auto it = upper_points.find(py_round_int(p.x));
    if (it != upper_points.end()) gaps.push_back(p.y[0] - it->second->y.back());
  }
  if (gaps.empty()) return std::nullopt;
  return np::median(gaps);
}

using PairSet = std::set<std::pair<const Staff*, const Staff*>>;

PairSet possible_grandstaffs(const std::vector<MultiStaff>& staffs, bool strict, bool guess_lone_staffs = true) {
  auto flat = flatten_staffs(staffs);
  std::map<const Staff*, std::size_t> system_of;
  for (std::size_t i = 0; i < staffs.size(); i++)
    for (const auto& s : staffs[i].staffs) system_of[s.get()] = i;
  const std::size_t lines = constants::number_of_lines_on_a_staff;
  std::vector<double> grandstaff_gaps;
  for (const auto& staff : flat) {
    if (!staff->is_grandstaff) continue;
    for (const auto& p : staff->grid) {
      if (p.y.size() != 2 * lines) continue;
      grandstaff_gaps.push_back((p.y[lines] - p.y[lines - 1]) * static_cast<double>(lines - 1) /
                                (p.y[lines - 1] - p.y[0]));
    }
  }
  double max_gap = grandstaff_gaps.empty() ? std::numeric_limits<double>::infinity()
                                           : 1.5 * np::median(grandstaff_gaps);
  std::vector<std::optional<double>> measured;
  std::vector<double> gaps;
  for (std::size_t i = 0; i + 1 < flat.size(); i++) {
    auto g = vertical_gap(*flat[i], *flat[i + 1]);
    measured.push_back(g);
    gaps.push_back(g.has_value() ? *g : flat[i + 1]->min_y - flat[i]->max_y);
  }
  PairSet result;
  for (std::size_t i = 0; i + 1 < flat.size(); i++) {
    const auto& upper = flat[i];
    const auto& lower = flat[i + 1];
    auto gap = measured[i];
    double unit_size = std::min(upper->average_unit_size, lower->average_unit_size);
    if (upper->is_grandstaff || lower->is_grandstaff || !gap.has_value() || *gap > max_gap * unit_size)
      continue;
    std::vector<double> neighbors;
    for (long j : {static_cast<long>(i) - 1, static_cast<long>(i) + 1}) {
      if (0 <= j && j < static_cast<long>(gaps.size()) && !flat[j]->is_grandstaff && !flat[j + 1]->is_grandstaff)
        neighbors.push_back(gaps[j]);
    }
    bool connected = system_of[upper.get()] == system_of[lower.get()];
    bool lone = staffs[system_of[upper.get()]].staffs.size() == 1 && staffs[system_of[lower.get()]].staffs.size() == 1;
    bool guess = !strict && (guess_lone_staffs || !lone);
    bool all_closer = true;
    for (double n : neighbors)
      if (!(*gap < 0.8 * n)) all_closer = false;
    if (guess || connected || all_closer) result.insert({upper.get(), lower.get()});
  }
  return result;
}

std::optional<std::vector<StaffPtr>> fit_to_layout(const std::vector<StaffPtr>& staffs, const Layout& layout,
                                                   const PairSet& grandstaffs) {
  std::vector<StaffPtr> result;
  std::size_t i = 0;
  for (bool is_grandstaff : layout) {
    if (i < staffs.size() && staffs[i]->is_grandstaff == is_grandstaff) {
      result.push_back(staffs[i]);
      i += 1;
    } else if (is_grandstaff && i + 1 < staffs.size() && !staffs[i]->is_grandstaff &&
               !staffs[i + 1]->is_grandstaff && grandstaffs.count({staffs[i].get(), staffs[i + 1].get()})) {
      result.push_back(staffs[i]->merge(*staffs[i + 1]));
      i += 2;
    } else {
      return std::nullopt;
    }
  }
  if (i == staffs.size()) return result;
  return std::nullopt;
}

bool any_true(const Layout& l) {
  for (bool b : l)
    if (b) return true;
  return false;
}

std::optional<std::pair<std::vector<StaffPtr>, std::size_t>> fit_neighbors(const std::vector<MultiStaff>& staffs,
                                                                           std::size_t start, const Layout& layout,
                                                                           const PairSet& grandstaffs) {
  for (std::size_t end = start + 1; end <= staffs.size(); end++) {
    std::vector<MultiStaff> sub(staffs.begin() + static_cast<long>(start), staffs.begin() + static_cast<long>(end));
    auto group = flatten_staffs(sub);
    if (group.size() > 2 * layout.size()) return std::nullopt;
    if (!any_true(layout) && group.size() == end - start && end - start > 1) continue;
    auto fitted = fit_to_layout(group, layout, grandstaffs);
    if (fitted.has_value()) return std::make_pair(*fitted, end);
  }
  return std::nullopt;
}

Layout repeat_layout(const Layout& l, std::size_t n) {
  Layout r;
  for (std::size_t i = 0; i < n; i++) r.insert(r.end(), l.begin(), l.end());
  return r;
}

std::vector<MultiStaff> repair_systems_impl(const std::vector<MultiStaff>& staffs, const Layout& layout,
                                            bool strict = false, bool guess_lone_staffs = true) {
  auto grandstaffs = possible_grandstaffs(staffs, strict, guess_lone_staffs);
  std::vector<MultiStaff> result;
  std::size_t i = 0;
  while (i < staffs.size()) {
    if (_layout(staffs[i]) == layout) {
      result.push_back(staffs[i]);
      i += 1;
      continue;
    }
    const auto& row = staffs[i].staffs;
    std::size_t repeats = row.size() / layout.size();
    if (repeats > 1 && _layout(staffs[i]) == repeat_layout(layout, repeats) && !staffs[i].certain) {
      for (std::size_t k = 0; k < row.size(); k += layout.size()) {
        std::vector<StaffPtr> part(row.begin() + static_cast<long>(k),
                                   row.begin() + static_cast<long>(std::min(row.size(), k + layout.size())));
        result.emplace_back(part, std::vector<RotatedBoundingBox>{});
      }
      i += 1;
      continue;
    }
    auto fit = fit_neighbors(staffs, i, layout, grandstaffs);
    if (!fit.has_value()) {
      result.push_back(staffs[i]);
      i += 1;
    } else {
      result.emplace_back(fit->first, std::vector<RotatedBoundingBox>{});
      i = fit->second;
    }
  }
  return result;
}

double repair_score(const std::vector<MultiStaff>& staffs, const Layout& layout) {
  std::map<const Staff*, const MultiStaff*> system_of;
  for (const auto& row : staffs)
    for (const auto& s : row.staffs) system_of[s.get()] = &row;
  double score = 0.0;
  int sum_layout = 0;
  for (bool b : layout) sum_layout += b ? 1 : 0;
  for (const auto& row : repair_systems_impl(staffs, layout, true)) {
    if (_layout(row) != layout) continue;
    std::set<const Staff*> row_ids;
    for (const auto& s : row.staffs) row_ids.insert(s.get());
    bool contradicts = false;
    for (const auto& s : row.staffs) {
      auto it = system_of.find(s.get());
      if (it == system_of.end()) {
        contradicts = true;
        break;
      }
      for (const auto& ss : it->second->staffs) {
        if (!row_ids.count(ss.get())) {
          contradicts = true;
          break;
        }
      }
      if (contradicts) break;
    }
    score += static_cast<double>(static_cast<long>(row.staffs.size()) + sum_layout) * (contradicts ? 0.5 : 1);
  }
  return score;
}

Counter mixed_layouts(const std::vector<MultiStaff>& staffs) {
  Counter mixed;
  for (const auto& row : staffs) {
    Layout l = _layout(row);
    bool has_t = false, has_f = false;
    for (bool b : l) (b ? has_t : has_f) = true;
    if (has_t && has_f) mixed.add(l);
  }
  for (std::size_t i = 0; i + 1 < staffs.size(); i++) {
    Layout pair = _layout(staffs[i]);
    Layout lower = _layout(staffs[i + 1]);
    pair.insert(pair.end(), lower.begin(), lower.end());
    if (pair == Layout{false, true} || pair == Layout{true, false}) mixed.add(pair);
  }
  return mixed;
}

bool is_shown_by_mixed_systems(const std::vector<MultiStaff>& staffs, const Layout& layout) {
  auto mixed = mixed_layouts(staffs);
  auto mc = most_common(mixed);
  return mc.has_value() && *mc == layout && mixed.get(layout) > 1;
}

std::optional<Layout> common_layout(const std::vector<MultiStaff>& staffs) {
  auto mixed = mixed_layouts(staffs);
  auto layout = most_common(mixed);
  if (layout.has_value() && mixed.get(*layout) > 1) return layout;
  Counter counts;
  for (const auto& row : staffs) counts.add(_layout(row));
  std::vector<Layout> all;
  for (const auto& it : counts.items)
    if (std::find(all.begin(), all.end(), it.first) == all.end()) all.push_back(it.first);
  for (const auto& it : mixed.items)
    if (std::find(all.begin(), all.end(), it.first) == all.end()) all.push_back(it.first);
  std::sort(all.begin(), all.end());  // tuple 字典序（False < True，前綴較短者較小）
  std::vector<Layout> candidates;
  for (const auto& l : all) {
    bool all_t = !l.empty();
    for (bool b : l)
      if (!b) all_t = false;
    if (l.size() > 1 && all_t && counts.get(l) < 2) continue;
    candidates.push_back(l);
  }
  if (candidates.empty()) return std::nullopt;
  std::optional<Layout> best;
  double best_score = 0;
  int best_count = 0;
  for (const auto& l : candidates) {
    double s = repair_score(staffs, l);
    int c = counts.get(l);
    if (!best.has_value() || s > best_score || (s == best_score && c > best_count)) {
      best = l;
      best_score = s;
      best_count = c;
    }
  }
  return best;
}

std::vector<MultiStaff> drop_single_staff_at_end(const std::vector<MultiStaff>& staffs, const Layout& layout) {
  std::vector<std::size_t> single;
  for (std::size_t i = 0; i < staffs.size(); i++)
    if (_layout(staffs[i]) == Layout{false}) single.push_back(i);
  bool only_grandstaffs = std::find(layout.begin(), layout.end(), false) == layout.end();
  bool single_is_last = single.size() == 1 && single[0] == staffs.size() - 1;
  if (!only_grandstaffs || !single_is_last || staffs.size() < 3) return staffs;
  return std::vector<MultiStaff>(staffs.begin(), staffs.end() - 1);
}

struct PeriodicCore {
  std::size_t period, front_trim, back_trim;
};

std::optional<PeriodicCore> find_periodic_core(const std::vector<StaffPtr>& flat) {
  Layout layout;
  for (const auto& s : flat) layout.push_back(s->is_grandstaff);
  std::size_t n = layout.size();
  bool has_best = false;
  std::size_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
  for (std::size_t period = 1; period <= n / 2; period++) {
    for (std::size_t front = 0; front <= period; front++) {
      for (std::size_t back = 0; back <= period; back++) {
        if (front + back > n) continue;  // Python 的 slice 會得到空 core，下方長度檢查同樣會略過
        Layout core(layout.begin() + static_cast<long>(front), layout.begin() + static_cast<long>(n - back));
        if (core.size() < 2 * period || core.size() % period != 0) continue;
        bool same = true;
        for (std::size_t i = period; i < core.size(); i++)
          if (core[i] != core[i % period]) same = false;
        if (!same) continue;
        std::size_t c0 = front + back, c1 = period;
        if (!has_best || c0 < b0 || (c0 == b0 && c1 < b1)) {
          has_best = true;
          b0 = c0;
          b1 = c1;
          b2 = front;
          b3 = back;
        }
      }
    }
  }
  if (!has_best) return std::nullopt;
  return PeriodicCore{b1, b2, b3};
}

std::optional<std::vector<MultiStaff>> regroup_by_pattern(const std::vector<MultiStaff>& staffs) {
  auto flat = flatten_staffs(staffs);
  auto core = find_periodic_core(flat);
  if (!core.has_value()) return std::nullopt;
  std::size_t period = core->period, front = core->front_trim, back = core->back_trim;
  std::size_t end = flat.size() - back;
  bool has_t = false, has_f = false;
  for (std::size_t i = front; i < front + period && i < flat.size(); i++) (flat[i]->is_grandstaff ? has_t : has_f) = true;
  bool mixes = has_t && has_f;
  bool trimmed = front > 0 || back > 0;
  bool nothing_grouped = true;
  for (const auto& row : staffs)
    if (row.staffs.size() != 1) nothing_grouped = false;
  if (!mixes || (trimmed && !nothing_grouped)) return std::nullopt;
  std::vector<MultiStaff> r;
  for (std::size_t i = 0; i < front; i++) r.emplace_back(std::vector<StaffPtr>{flat[i]}, std::vector<RotatedBoundingBox>{});
  for (std::size_t i = front; i < end; i += period) {
    std::vector<StaffPtr> part(flat.begin() + static_cast<long>(i),
                               flat.begin() + static_cast<long>(std::min(i + period, flat.size())));
    r.emplace_back(part, std::vector<RotatedBoundingBox>{});
  }
  for (std::size_t i = end; i < flat.size(); i++)
    r.emplace_back(std::vector<StaffPtr>{flat[i]}, std::vector<RotatedBoundingBox>{});
  return r;
}

std::optional<MultiStaff> convert_to_layout(const MultiStaff& row, const Layout& layout) {
  if (_layout(row) == layout) return row;
  std::vector<StaffPtr> singles;
  for (const auto& staff : row.staffs) {
    if (staff->is_grandstaff) {
      StaffPtr u, l;
      if (!staff->split(u, l)) return std::nullopt;
      singles.push_back(u);
      singles.push_back(l);
    } else {
      singles.push_back(staff);
    }
  }
  std::size_t next = 0;
  auto take = [&]() {
    if (next >= singles.size()) throw std::runtime_error("StopIteration in _convert_to_layout");
    return singles[next++];
  };
  std::vector<StaffPtr> out;
  for (bool is_grandstaff : layout) {
    StaffPtr staff = take();
    if (is_grandstaff) {
      StaffPtr lower = take();
      if (!vertical_gap(*staff, *lower).has_value()) return std::nullopt;
      staff = staff->merge(*lower);
    }
    out.push_back(staff);
  }
  return MultiStaff(out, row.connections, row.certain);
}

std::vector<MultiStaff> unify_grand_staffs(const std::vector<MultiStaff>& staffs) {
  std::set<long> per_system;
  for (const auto& row : staffs) {
    long n = 0;
    for (const auto& s : row.staffs) n += s->is_grandstaff ? 2 : 1;
    per_system.insert(n);
  }
  if (per_system.size() != 1) return staffs;
  Counter c;
  for (const auto& row : staffs) c.add(_layout(row));
  auto layout = most_common(c);
  if (!layout.has_value()) return staffs;
  std::vector<MultiStaff> result;
  for (const auto& row : staffs) {
    auto conv = convert_to_layout(row, *layout);
    if (!conv.has_value()) return staffs;
    result.push_back(*conv);
  }
  return result;
}

std::vector<MultiStaff> ensure_same_number_of_staffs(std::vector<MultiStaff> staffs) {
  staffs = unify_grand_staffs(staffs);
  if (is_uniform(staffs) && staffs[0].staffs.size() > 1) return staffs;
  auto layout = common_layout(staffs);
  std::vector<MultiStaff> repaired;
  if (!layout.has_value()) {
    repaired = staffs;
  } else {
    bool guess_lone = is_shown_by_mixed_systems(staffs, *layout);
    repaired = repair_systems_impl(staffs, *layout, false, guess_lone);
  }
  bool any_certain = false;
  for (const auto& row : staffs) any_certain = any_certain || row.certain;
  if (!is_uniform(repaired) && !any_certain) {
    auto regrouped = regroup_by_pattern(staffs);
    if (regrouped.has_value()) return *regrouped;
  }
  if (!layout.has_value()) return repaired;
  return drop_single_staff_at_end(repaired, *layout);
}

}  // namespace

Layout _layout(const MultiStaff& row) {
  Layout l;
  for (const auto& s : row.staffs) l.push_back(s->is_grandstaff);
  return l;
}

std::vector<MultiStaff> repair_systems(std::vector<MultiStaff> staffs) {
  return ensure_same_number_of_staffs(std::move(staffs));
}

}  // namespace homr
