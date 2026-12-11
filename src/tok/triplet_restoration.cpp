// homr C++ 移植：對應 homr/triplet_restoration.py
//
// Python 以 frozenset[int] 表示 symbol index 集合；這裡用「已排序、不重複的 vector<size_t>」表示。
// Python 以 id(symbol) 對應 symbols 中的 index；輸入 list 中每個物件都不同，故直接用 index。
#include "tok/triplet_restoration.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>

namespace homr {

namespace {

constexpr int _MAX_THREES_IN_A_ROW = 4;
constexpr int _MIN_TRIPLETS_ON_A_PAGE = 3;
const Fraction _MAX_MEASURE_LENGTH(2);

struct NoteT {  // Python: Note = tuple[str, Fraction, int]
  std::string voice;
  Fraction duration;
  size_t index;
};
using Measure = std::vector<std::vector<NoteT>>;
using IndexSet = std::vector<size_t>;  // 已排序
struct Three {
  IndexSet indices;
  bool off_beat;
};
struct PlaceKey {
  std::vector<int> places;
  std::string value;
  bool operator==(const PlaceKey& o) const { return places == o.places && value == o.value; }
};
// Python dict（保留插入順序）
using ThreesByPlace = std::vector<std::pair<PlaceKey, Three>>;

// _PLAIN = re.compile(r"(note|rest)_(4|8|16|32|64)$")，回傳 (kind, value)
std::optional<std::pair<std::string, std::string>> plain_match(const std::string& rhythm) {
  std::string kind;
  if (starts_with(rhythm, "note_"))
    kind = "note";
  else if (starts_with(rhythm, "rest_"))
    kind = "rest";
  else
    return std::nullopt;
  std::string value = rhythm.substr(5);
  if (!value.empty() && value.back() == '\n') value.pop_back();  // '$' 也可匹配結尾換行前
  for (const char* v : {"4", "8", "16", "32", "64"})
    if (value == v) return std::make_pair(kind, value);
  return std::nullopt;
}

IndexSet set_union(const IndexSet& a, const IndexSet& b) {
  IndexSet r;
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(r));
  return r;
}

bool intersects(const IndexSet& a, const IndexSet& b) {
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] == b[j]) return true;
    if (a[i] < b[j])
      ++i;
    else
      ++j;
  }
  return false;
}

bool in_set(const IndexSet& s, size_t v) { return std::binary_search(s.begin(), s.end(), v); }

EncodedSymbol _as_triplet(const EncodedSymbol& symbol) {
  auto m = plain_match(symbol.rhythm);
  if (!m) return symbol;
  EncodedSymbol result = symbol;
  result.rhythm = m->first + "_" + std::to_string(std::stoi(m->second) * 3 / 2);
  return result;
}

std::vector<Measure> _split_into_measures(const std::vector<EncodedSymbol>& symbols) {
  std::vector<Measure> measures(1);
  for (const auto& chord : sort_token_chord_indices(symbols)) {
    const std::string& rhythm = symbols[chord[0]].rhythm;
    if (contains(rhythm, "barline") || contains(rhythm, "repeat")) {
      measures.emplace_back();
    } else if ((starts_with(rhythm, "note") || starts_with(rhythm, "rest")) && !ends_with(rhythm, "m")) {
      std::vector<NoteT> notes;
      for (size_t idx : chord) {
        const auto& s = symbols[idx];
        if (starts_with(s.rhythm, "note") || starts_with(s.rhythm, "rest"))
          notes.push_back({s.position, s.get_duration().fraction, idx});
      }
      measures.back().push_back(std::move(notes));
    }
  }
  return measures;
}

using Played = std::vector<std::pair<Fraction, std::vector<std::pair<std::string, Fraction>>>>;

Played _play(const Measure& measure, const IndexSet& triplets = {}) {
  Played out;
  Fraction clock(0);
  std::vector<Fraction> sounding;
  for (const auto& chord : measure) {
    std::vector<std::pair<std::string, Fraction>> notes;
    for (const auto& n : chord) {
      Fraction played = in_set(triplets, n.index) ? n.duration * Fraction(2) / Fraction(3) : n.duration;
      if (played > Fraction(0)) notes.emplace_back(n.voice, clock + played);
    }
    out.emplace_back(clock, notes);
    if (!notes.empty()) {
      for (const auto& [_, end] : notes) sounding.push_back(end);
      std::optional<Fraction> next;
      for (const auto& end : sounding)
        if (end > clock && (!next || end < *next)) next = end;
      clock = *next;
      std::vector<Fraction> kept;
      for (const auto& end : sounding)
        if (end > clock) kept.push_back(end);
      sounding = std::move(kept);
    }
  }
  return out;
}

std::pair<int, Fraction> _count_breaks(const Measure& measure, const IndexSet& triplets = {}) {
  std::map<std::string, Fraction> end_of_voice;
  int breaks = 0;
  Fraction size(0);
  for (const auto& [start, notes] : _play(measure, triplets)) {
    std::map<std::string, Fraction> ends;
    for (const auto& [voice, end] : notes) {
      auto it = ends.find(voice);
      Fraction prev = it == ends.end() ? end : it->second;
      ends[voice] = std::max(prev, end);
    }
    for (const auto& [voice, _] : ends) {
      auto it = end_of_voice.find(voice);
      if (it != end_of_voice.end() && it->second != start) {
        breaks += 1;
        size += abs(start - it->second);
      }
    }
    for (const auto& [voice, end] : ends) end_of_voice[voice] = end;
  }
  if (!end_of_voice.empty()) {
    Fraction end_of_measure = end_of_voice.begin()->second;
    for (const auto& [_, end] : end_of_voice) end_of_measure = std::max(end_of_measure, end);
    for (const auto& [_, end] : end_of_voice) {
      if (end != end_of_measure) {
        breaks += 1;
        size += end_of_measure - end;
      }
    }
  }
  return {breaks, size};
}

Fraction _get_length(const Measure& measure) {
  Fraction best(0);
  bool any = false;
  for (const auto& [_, notes] : _play(measure))
    for (const auto& [__, end] : notes)
      if (!any || end > best) {
        best = end;
        any = true;
      }
  return any ? best : Fraction(0);
}

ThreesByPlace _find_single_threes(const Measure& measure, const std::vector<EncodedSymbol>& symbols) {
  ThreesByPlace found;
  auto find_key = [&](const PlaceKey& k) -> Three* {
    for (auto& [key, v] : found)
      if (key == k) return &v;
    return nullptr;
  };
  std::set<std::string> voices;
  for (const auto& chord : measure)
    for (const auto& n : chord) voices.insert(n.voice);
  for (const auto& voice : voices) {
    std::vector<std::pair<int, std::vector<size_t>>> chords;
    for (size_t place = 0; place < measure.size(); ++place) {
      std::vector<size_t> notes;
      for (const auto& n : measure[place])
        if (n.voice == voice) notes.push_back(n.index);
      if (!notes.empty()) chords.emplace_back(static_cast<int>(place), notes);
    }
    std::vector<std::optional<std::string>> values;
    for (const auto& [_, notes] : chords) {
      bool all = true;
      std::set<std::string> plain;
      for (size_t index : notes) {
        auto m = plain_match(symbols[index].rhythm);
        if (m)
          plain.insert(m->second);
        else
          all = false;
      }
      values.push_back(all && plain.size() == 1 ? std::optional<std::string>(*plain.begin()) : std::nullopt);
    }
    size_t start_of_run = 0;
    for (size_t i = 0; i < values.size(); ++i) {
      const auto& value = values[i];
      if (i > 0 && (!value || value != values[i - 1])) start_of_run = i;
      if (!value) continue;
      // values[i:i+3] != [value]*3
      if (i + 3 > values.size()) continue;
      if (values[i + 1] != value || values[i + 2] != value) continue;
      std::vector<size_t> in_voice;
      for (size_t k = i; k < i + 3; ++k)
        for (size_t index : chords[k].second) in_voice.push_back(index);
      if (!std::any_of(in_voice.begin(), in_voice.end(),
                       [&](size_t index) { return starts_with(symbols[index].rhythm, "note"); }))
        continue;
      PlaceKey key{{chords[i].first, chords[i + 1].first, chords[i + 2].first}, *value};
      bool off = (i - start_of_run) % 3 != 0;
      Three* existing = find_key(key);
      if (existing) {
        std::vector<size_t> sorted_in(in_voice);
        std::sort(sorted_in.begin(), sorted_in.end());
        sorted_in.erase(std::unique(sorted_in.begin(), sorted_in.end()), sorted_in.end());
        existing->indices = set_union(existing->indices, sorted_in);
        existing->off_beat = existing->off_beat || off;
      } else {
        std::sort(in_voice.begin(), in_voice.end());
        in_voice.erase(std::unique(in_voice.begin(), in_voice.end()), in_voice.end());
        found.push_back({key, Three{in_voice, off}});
      }
    }
  }
  return found;
}

std::set<std::string> positions_of(const IndexSet& indices, const std::vector<EncodedSymbol>& symbols) {
  std::set<std::string> r;
  for (size_t i : indices) r.insert(symbols[i].position);
  return r;
}

ThreesByPlace _add_following_three(const ThreesByPlace& in_a_row, const ThreesByPlace& single,
                                   const Measure& measure, const std::vector<EncodedSymbol>& symbols) {
  ThreesByPlace longer;
  for (const auto& [key, three] : in_a_row) {
    auto voices = positions_of(three.indices, symbols);
    std::optional<int> next_place;
    for (size_t place = static_cast<size_t>(key.places.back()) + 1; place < measure.size(); ++place) {
      bool any = false;
      for (const auto& n : measure[place])
        if (voices.count(n.voice)) any = true;
      if (any) {
        next_place = static_cast<int>(place);
        break;
      }
    }
    for (const auto& [next_key, next_three] : single) {
      if (next_key.value == key.value && next_place && next_key.places[0] == *next_place &&
          !intersects(three.indices, next_three.indices) &&
          positions_of(next_three.indices, symbols) == voices) {
        PlaceKey new_key{key.places, key.value};
        new_key.places.insert(new_key.places.end(), next_key.places.begin(), next_key.places.end());
        Three value{set_union(three.indices, next_three.indices), three.off_beat};
        bool replaced = false;
        for (auto& [k, v] : longer)
          if (k == new_key) {
            v = value;
            replaced = true;
          }
        if (!replaced) longer.push_back({new_key, value});
      }
    }
  }
  return longer;
}

std::vector<Three> _find_threes(const Measure& measure, const std::vector<EncodedSymbol>& symbols) {
  ThreesByPlace single = _find_single_threes(measure, symbols);
  // threes = dict(single.values())：重複的 key 以後者的值為準，順序依第一次出現
  std::vector<Three> threes;
  auto find = [&](const IndexSet& s) -> Three* {
    for (auto& t : threes)
      if (t.indices == s) return &t;
    return nullptr;
  };
  for (const auto& [_, t] : single) {
    if (Three* e = find(t.indices))
      e->off_beat = t.off_beat;
    else
      threes.push_back(t);
  }
  ThreesByPlace in_a_row = single;
  for (int k = 0; k < _MAX_THREES_IN_A_ROW - 1; ++k) {
    in_a_row = _add_following_three(in_a_row, single, measure, symbols);
    for (const auto& [_, t] : in_a_row)
      if (!find(t.indices)) threes.push_back(t);  // setdefault
  }
  std::stable_sort(threes.begin(), threes.end(),
                   [](const Three& a, const Three& b) { return a.indices < b.indices; });
  return threes;
}

std::vector<IndexSet> _choose_triplets(const Measure& measure, const std::vector<EncodedSymbol>& symbols) {
  std::vector<IndexSet> chosen;
  IndexSet triplets;
  auto breaks = _count_breaks(measure);
  if (breaks.first == 0 || _get_length(measure) > _MAX_MEASURE_LENGTH) return {};
  auto threes = _find_threes(measure, symbols);
  while (true) {
    struct Trial {
      std::pair<int, Fraction> breaks;
      bool off_beat;
      const IndexSet* indices;
    };
    std::optional<Trial> best;
    for (const auto& t : threes) {
      if (intersects(t.indices, triplets)) continue;
      Trial trial{_count_breaks(measure, set_union(triplets, t.indices)), t.off_beat, &t.indices};
      auto key = [](const Trial& x) { return std::tie(x.breaks.first, x.breaks.second, x.off_beat, *x.indices); };
      if (!best || key(trial) < key(*best)) best = trial;
    }
    if (!best) break;
    if (best->breaks.first >= breaks.first) break;
    chosen.push_back(*best->indices);
    triplets = set_union(triplets, *best->indices);
    breaks = best->breaks;
  }
  return chosen;
}

std::string _note_value(const std::vector<EncodedSymbol>& symbols, const IndexSet& indices) {
  return split(symbols[indices.front()].rhythm, '_')[1];
}

}  // namespace

std::vector<EncodedSymbol> restore_unmarked_triplets(const std::vector<EncodedSymbol>& symbols) {
  auto measures = _split_into_measures(symbols);
  std::vector<std::vector<IndexSet>> chosen;
  for (const auto& m : measures) chosen.push_back(_choose_triplets(m, symbols));
  std::map<std::string, int> shown;
  for (const auto& in_measure : chosen)
    for (const auto& indices : in_measure) shown[_note_value(symbols, indices)] += 1;
  std::set<size_t> triplets;
  for (const auto& in_measure : chosen)
    for (const auto& indices : in_measure)
      if (shown[_note_value(symbols, indices)] >= _MIN_TRIPLETS_ON_A_PAGE)
        for (size_t i : indices) triplets.insert(i);
  std::vector<EncodedSymbol> result;
  result.reserve(symbols.size());
  for (size_t i = 0; i < symbols.size(); ++i)
    result.push_back(triplets.count(i) ? _as_triplet(symbols[i]) : symbols[i]);
  return result;
}

}  // namespace homr
