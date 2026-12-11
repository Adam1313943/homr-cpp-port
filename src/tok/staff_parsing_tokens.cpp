// homr C++ 移植：對應 homr/staff_parsing.py::_measure_rests_like、_clean_up_voice
#include "tok/staff_parsing_tokens.h"

#include "tok/triplet_restoration.h"

#include <algorithm>
#include <functional>
#include <set>

namespace homr {

namespace {
bool starts_with_any(const std::string& s, const std::vector<std::string>& prefixes) {
  for (const auto& p : prefixes)
    if (starts_with(s, p)) return true;
  return false;
}
}  // namespace

std::vector<EncodedSymbol> leading_signs(const std::vector<EncodedSymbol>& symbols,
                                         const std::vector<std::string>& prefixes) {
  std::vector<EncodedSymbol> result;
  for (const auto& symbol : symbols) {
    if (starts_with(symbol.rhythm, "note") || starts_with(symbol.rhythm, "rest") ||
        starts_with(symbol.rhythm, "measureRest") || contains(symbol.rhythm, "barline"))
      break;
    if (starts_with_any(symbol.rhythm, prefixes)) {
      if (!result.empty() && starts_with_any(result.back().rhythm, prefixes)) {
        if (starts_with(result.back().rhythm, "clef") || starts_with(symbol.rhythm, "clef"))
          result.emplace_back("chord");
      }
      result.push_back(symbol);
    }
  }
  return result;
}

std::vector<EncodedSymbol> measure_rests_like(const std::vector<EncodedSymbol>& symbols, bool is_grandstaff,
                                              const std::vector<EncodedSymbol>& clefs) {
  std::vector<std::string> positions =
      is_grandstaff ? std::vector<std::string>{"upper", "lower"} : std::vector<std::string>{"upper"};
  std::vector<EncodedSymbol> result = clefs;
  for (auto& s : leading_signs(symbols, {"keySignature", "timeSignature"}))
    if (s.rhythm != "chord") result.push_back(std::move(s));
  bool in_measure = false;
  for (const auto& symbol : symbols) {
    if ((starts_with(symbol.rhythm, "note") || starts_with(symbol.rhythm, "rest")) && !in_measure) {
      for (size_t i = 0; i < positions.size(); ++i) {
        if (i > 0) result.emplace_back("chord");
        result.emplace_back("measureRest", nonote, nonote, nonote, nonote, positions[i]);
      }
      in_measure = true;
    } else if (contains(symbol.rhythm, "barline") || contains(symbol.rhythm, "repeat")) {
      result.emplace_back(symbol.rhythm);
      in_measure = false;
    }
  }
  return result;
}

std::vector<EncodedSymbol> clean_up_voice(const std::vector<EncodedSymbol>& symbols) {
  return restore_unmarked_triplets(remove_duplicated_symbols(symbols));
}

std::optional<std::vector<int>> slots_in_layout(const SystemLayout& row, const SystemLayout& layout) {
  // itertools.combinations(range(len(layout)), len(row))，字典序
  std::vector<std::vector<int>> matches;
  const int n = static_cast<int>(layout.size()), k = static_cast<int>(row.size());
  if (k > n) return std::nullopt;
  std::vector<int> comb(k);
  for (int i = 0; i < k; ++i) comb[i] = i;
  while (true) {
    bool ok = true;
    for (int i = 0; i < k; ++i)
      if (layout[comb[i]] != row[i]) ok = false;
    if (ok) matches.push_back(comb);
    int i = k - 1;
    while (i >= 0 && comb[i] == n - k + i) --i;
    if (i < 0) break;
    ++comb[i];
    for (int j = i + 1; j < k; ++j) comb[j] = comb[j - 1] + 1;
  }
  if (matches.size() == 1) return matches[0];
  return std::nullopt;
}

std::optional<std::vector<std::vector<int>>> assign_parts(const std::vector<SystemLayout>& staffs) {
  std::set<SystemLayout> layouts(staffs.begin(), staffs.end());
  size_t largest_len = 0;
  for (const auto& l : layouts) largest_len = std::max(largest_len, l.size());
  // max(layouts, key=len)：若有多個不同版面同為最長，Python 下一行就回傳 None，取哪個都一樣
  const SystemLayout* largest = nullptr;
  for (const auto& l : layouts)
    if (l.size() == largest_len) {
      if (largest && *largest != l) return std::nullopt;
      largest = &l;
    }
  std::vector<std::vector<int>> result;
  for (const auto& row : staffs) {
    auto slots = slots_in_layout(row, *largest);
    if (!slots) return std::nullopt;
    result.push_back(*slots);
  }
  return result;
}

VoicePlan plan_voices(const std::vector<SystemLayout>& staffs_in) {
  VoicePlan plan;
  std::vector<SystemLayout> staffs = staffs_in;
  // (原始系統, 原始 staff) 對應，break_apart 後會改變
  std::vector<std::vector<std::pair<int, int>>> origin;
  for (size_t s = 0; s < staffs.size(); ++s) {
    origin.emplace_back();
    for (size_t k = 0; k < staffs[s].size(); ++k) origin.back().emplace_back(static_cast<int>(s), static_cast<int>(k));
  }
  for (const auto& row : staffs) {
    std::vector<int> p(row.size());
    for (size_t i = 0; i < row.size(); ++i) p[i] = static_cast<int>(i);
    plan.parts.push_back(p);
  }
  std::set<size_t> counts;
  for (const auto& row : staffs) counts.insert(row.size());
  if (counts.size() > 1) {
    auto assigned = assign_parts(staffs);
    if (!assigned) {
      // Python: "The layout changes on the page, reading every staff on its own"
      std::vector<SystemLayout> singles;
      std::vector<std::vector<std::pair<int, int>>> single_origin;
      for (size_t s = 0; s < staffs.size(); ++s)
        for (size_t k = 0; k < staffs[s].size(); ++k) {
          singles.push_back({staffs[s][k]});
          single_origin.push_back({origin[s][k]});
        }
      staffs = singles;
      origin = single_origin;
      plan.parts.assign(staffs.size(), std::vector<int>{0});
      plan.broken_apart = true;
    } else {
      plan.parts = *assigned;
    }
  }
  size_t nv = 0;
  for (const auto& row : staffs) nv = std::max(nv, row.size());
  plan.number_of_voices = static_cast<int>(nv);
  for (const auto& row : staffs)
    if (row.size() == nv) {
      plan.layout = row;
      break;
    }
  for (int voice = 0; voice < plan.number_of_voices; ++voice) {
    for (size_t staff_index = 0; staff_index < staffs.size(); ++staff_index) {
      const auto& p = plan.parts[staff_index];
      auto it = std::find(p.begin(), p.end(), voice);
      if (it == p.end()) continue;
      size_t k = static_cast<size_t>(it - p.begin());
      plan.calls.push_back({static_cast<int>(staff_index), voice, origin[staff_index][k].first,
                            origin[staff_index][k].second});
    }
  }
  return plan;
}

std::vector<std::vector<EncodedSymbol>> assemble_voices(
    const VoicePlan& plan, const std::map<std::pair<int, int>, std::vector<EncodedSymbol>>& results,
    bool clean_up) {
  std::vector<std::vector<EncodedSymbol>> voices;
  for (int voice = 0; voice < plan.number_of_voices; ++voice) {
    std::vector<EncodedSymbol> result_for_voice;
    for (size_t staff_index = 0; staff_index < plan.parts.size(); ++staff_index) {
      const auto& slots = plan.parts[staff_index];
      const int si = static_cast<int>(staff_index);
      const std::vector<EncodedSymbol>* symbols = nullptr;
      auto own = results.find({si, voice});
      if (own != results.end()) symbols = &own->second;
      const std::vector<EncodedSymbol>* first_shown = nullptr;
      for (int v : slots) {
        auto it = results.find({si, v});
        if (it != results.end()) {
          first_shown = &it->second;
          break;
        }
      }
      std::vector<EncodedSymbol> rests;
      bool in_slots = std::find(slots.begin(), slots.end(), voice) != slots.end();
      if (!in_slots && first_shown) {
        // Python: next(_leading_signs(results[key], ("clef",)) for key in sorted(results) if key[1] == voice)
        // std::map 的 key 依 (staff_index, voice) 字典序，與 sorted(results) 相同。
        std::vector<EncodedSymbol> clefs;
        for (const auto& [key, value] : results)
          if (key.second == voice) {
            clefs = leading_signs(value, {"clef"});
            break;
          }
        rests = measure_rests_like(*first_shown, plan.layout.at(static_cast<size_t>(voice)), clefs);
        symbols = &rests;
      }
      if (!symbols) continue;
      result_for_voice.insert(result_for_voice.end(), symbols->begin(), symbols->end());
      result_for_voice.emplace_back("newline");
    }
    voices.push_back(clean_up ? clean_up_voice(result_for_voice) : std::move(result_for_voice));
  }
  return voices;
}

}  // namespace homr
