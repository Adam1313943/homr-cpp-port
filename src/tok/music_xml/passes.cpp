// homr C++ 移植：對應 homr/music_xml/passes.py（v1.0.0）
#include "tok/music_xml/passes.h"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>

#include "tok/fraction.h"
#include "tok/music_xml/accidentals.h"
#include "tok/music_xml/beams.h"
#include "tok/music_xml/builder.h"
#include "tok/music_xml/tuplets.h"

namespace homr::music_xml {

namespace {

bool _same_event(const Note& a, const Note& b) {
  return a.staff == b.staff && a.start == b.start && a.end() == b.end();
}

void _rebalance_measure(Measure& measure) {
  std::vector<std::vector<NotePtr>> events;
  for (const auto& note : measure.notes()) {
    if (note->is_chord && !events.empty() && _same_event(*events.back()[0], *note))
      events.back().push_back(note);
    else
      events.push_back({note});
  }
  // defaultdict(list)：依插入順序
  std::vector<std::pair<int, std::vector<std::vector<NotePtr>>>> by_staff;
  for (const auto& event : events) {
    int staff = event[0]->staff;
    auto it = std::find_if(by_staff.begin(), by_staff.end(), [&](const auto& p) { return p.first == staff; });
    if (it == by_staff.end())
      by_staff.emplace_back(staff, std::vector<std::vector<NotePtr>>{event});
    else
      it->second.push_back(event);
  }
  for (auto& [staff, staff_events] : by_staff) {
    std::vector<std::pair<int64_t, int>> active;  // end 與 voice
    auto sorted_events = staff_events;
    std::stable_sort(sorted_events.begin(), sorted_events.end(), [](const auto& a, const auto& b) {
      return std::make_pair(a[0]->start, a[0]->end()) < std::make_pair(b[0]->start, b[0]->end());
    });
    for (const auto& event : sorted_events) {
      const Note& first = *event[0];
      std::vector<std::pair<int64_t, int>> kept;
      for (const auto& a : active)
        if (a.first > first.start) kept.push_back(a);
      active = std::move(kept);
      std::set<int> used;
      for (const auto& a : active) used.insert(a.second);
      // 模型的第二聲部（例如 upper2）優先用第二個 voice
      int voice = first.is_second_voice() ? 2 : 1;
      if (used.count(voice)) {
        for (int v = 1; v < static_cast<int>(used.size()) + 2; ++v)
          if (!used.count(v)) {
            voice = v;
            break;
          }
      }
      active.emplace_back(first.end(), voice);
      for (const auto& note : event) note->voice = get_xml_voice(staff, voice - 1);
    }
  }
}

Slur* _slur(Note& note, const std::string& slur_type) {
  for (auto& s : note.slurs)
    if (s.type == slur_type) return &s;
  return nullptr;
}

void remove_first_equal(std::vector<Slur>& slurs, const Slur& value) {
  auto it = std::find(slurs.begin(), slurs.end(), value);
  if (it != slurs.end()) slurs.erase(it);
}

// 每個有連線的音在下一個和弦找相同音高：模型標的是曲線碰到的符頭，不是整個和弦
void _tie_event(const std::vector<NotePtr>& before, const std::vector<NotePtr>& after) {
  bool is_tied = false;
  for (const auto& start_note : before) {
    Slur* begin = _slur(*start_note, "start");
    if (!begin || !start_note->pitch) continue;
    for (const auto& stop_note : after) {
      if (!stop_note->pitch || stop_note->pitch->key() != start_note->pitch->key()) continue;
      Slur* end = _slur(*stop_note, "stop");
      if (!end) continue;
      Slur begin_value = *begin, end_value = *end;
      remove_first_equal(start_note->slurs, begin_value);
      remove_first_equal(stop_note->slurs, end_value);
      start_note->ties.insert(start_note->ties.begin(), "start");
      stop_note->ties.insert(stop_note->ties.begin(), "stop");
      is_tied = true;
      break;
    }
  }
  if (is_tied && before.size() > 1 && after.size() > 1) {
    // 和弦延音：每個持續的符頭都畫延音線（dict：同 key 後者覆蓋）
    std::vector<std::pair<std::string, NotePtr>> after_by_pitch;
    for (const auto& n : after) {
      if (!n->pitch) continue;
      std::string k = n->pitch->key();
      auto it = std::find_if(after_by_pitch.begin(), after_by_pitch.end(), [&](const auto& p) { return p.first == k; });
      if (it == after_by_pitch.end())
        after_by_pitch.emplace_back(k, n);
      else
        it->second = n;
    }
    for (const auto& start_note : before) {
      if (!start_note->pitch) continue;
      std::string k = start_note->pitch->key();
      auto it = std::find_if(after_by_pitch.begin(), after_by_pitch.end(), [&](const auto& p) { return p.first == k; });
      if (it == after_by_pitch.end()) continue;
      NotePtr held = it->second;
      auto has = [](const std::vector<std::string>& v, const char* s) { return std::find(v.begin(), v.end(), s) != v.end(); };
      if (has(start_note->ties, "start") || has(held->ties, "stop")) continue;
      start_note->ties.insert(start_note->ties.begin(), "start");
      held->ties.insert(held->ties.begin(), "stop");
    }
  }
}

}  // namespace

void rebalance_voices(Part& part) {
  for (auto& measure : part.measures)
    if (!measure->is_rest_filler) _rebalance_measure(*measure);
}

void convert_ties(Part& part) {
  std::map<std::pair<int, int>, std::vector<NotePtr>> previous;  // 只查詢
  for (auto& measure : part.measures) {
    for (const auto& event : measure->chords()) {
      auto key = std::make_pair(event[0]->staff, event[0]->voice);
      auto it = previous.find(key);
      std::vector<NotePtr> before;
      bool has_before = it != previous.end();
      if (has_before) before = it->second;
      previous[key] = event;
      if (has_before) _tie_event(before, event);
    }
  }
}

void add_stems(Part& part) {
  for (auto& measure : part.measures) {
    std::vector<NotePtr> notes;
    for (const auto& n : measure->notes())
      if (!n->is_rest()) notes.push_back(n);
    std::set<int> staves;
    for (const auto& n : notes) staves.insert(n->staff);
    for (int staff : staves) {
      std::vector<NotePtr> on_staff;
      for (const auto& n : notes)
        if (n->staff == staff) on_staff.push_back(n);
      std::set<bool> kinds;
      for (const auto& n : on_staff)
        if (n->position && !n->position->empty()) kinds.insert(n->is_second_voice());
      if (kinds.size() < 2) continue;
      for (const auto& note : on_staff) note->stem = note->is_second_voice() ? "down" : "up";
    }
  }
}

void shorten_measure_rests_in_pickup(std::vector<Part>& parts) {
  for (const auto& p : parts)
    if (p.measures.empty() || p.divisions <= 0) return;
  std::vector<Fraction> played;
  for (const auto& p : parts) {
    auto notes = p.measures[0]->notes();
    if (std::any_of(notes.begin(), notes.end(), [](const NotePtr& n) { return !n->is_rest(); }))
      played.emplace_back(p.measures[0]->end(), p.divisions);
  }
  if (played.empty()) return;
  Fraction pickup = *std::max_element(played.begin(), played.end());
  for (auto& part : parts) {
    auto& measure = *part.measures[0];
    int64_t duration = std::max<int64_t>(1, (pickup * Fraction(part.divisions)).to_int());
    auto notes = measure.notes();
    if (notes.empty()) {
      for (int staff = 1; staff <= (part.has_two_staves ? 2 : 1); ++staff) {
        auto n = std::make_shared<Note>();
        n->staff = staff;
        n->voice = staff == 1 ? 1 : 5;
        n->is_measure_rest = true;
        n->duration = duration;
        measure.items.emplace_back(n);
      }
      continue;
    }
    bool only_measure_rests = std::all_of(notes.begin(), notes.end(), [](const NotePtr& n) { return n->is_measure_rest; });
    if (only_measure_rests && Fraction(measure.end(), part.divisions) > pickup)
      for (auto& note : notes) note->duration = duration;
  }
}

const std::vector<std::pair<std::string, PassFn>>& passes() {
  static const std::vector<std::pair<std::string, PassFn>> PASSES = {
      {"rebalance_voices", rebalance_voices}, {"convert_ties", convert_ties}, {"add_accidentals", add_accidentals},
      {"add_stems", add_stems},               {"convert_beams", convert_beams}, {"mark_tuplets", mark_tuplets},
  };
  return PASSES;
}

}  // namespace homr::music_xml
