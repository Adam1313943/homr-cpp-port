// homr C++ 移植：對應 homr/music_xml/passes.py 的 convert_beams、_join_voice、_beam_events、
// _cross_staff_group、_beam_count、_write_beams（v1.0.0）
#include "tok/music_xml/beams.h"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tok/music_xml/mapping.h"

namespace homr::music_xml {

namespace {

struct _BeamEvent {
  std::vector<NotePtr> notes;
  bool is_grace;
  std::optional<std::string> state;
  std::pair<int64_t, int64_t> start;  // 小節與小節內時間
  std::pair<int64_t, int64_t> end;

  std::string position() const { return notes[0]->position.value_or(""); }
  int staff() const { return notes[0]->staff; }
};

using GroupKey = std::pair<std::string, bool>;
// dict：依插入順序
using OpenGroups = std::vector<std::pair<GroupKey, std::vector<_BeamEvent>>>;

int _beam_count(const Note& note) { return mapping::beams_per_type(note.type.value_or("")); }

std::vector<_BeamEvent> _beam_events(const Part& part) {
  std::vector<_BeamEvent> events;
  for (size_t measure_no = 0; measure_no < part.measures.size(); ++measure_no) {
    for (const auto& chord : part.measures[measure_no]->chords()) {
      const Note& first = *chord[0];
      std::optional<std::string> state;
      for (const auto& n : chord)
        if (n->beam_state && !n->beam_state->empty()) {
          state = n->beam_state;
          break;
        }
      if (!first.position || first.is_rest()) continue;
      auto m = static_cast<int64_t>(measure_no);
      events.push_back(_BeamEvent{chord, first.is_grace, state, {m, first.start}, {m, first.end()}});
    }
  }
  std::stable_sort(events.begin(), events.end(), [](const _BeamEvent& a, const _BeamEvent& b) { return a.start < b.start; });
  return events;
}

// 事件可以延續的另一譜表上的開放群組（唯一時才回傳）
std::optional<GroupKey> _cross_staff_group(const OpenGroups& open_groups, const _BeamEvent& event) {
  std::vector<GroupKey> candidates;
  for (const auto& [key, group] : open_groups)
    if (key.second == event.is_grace && group.front().staff() != event.staff() && group.back().end <= event.start)
      candidates.push_back(key);
  if (candidates.size() == 1) return candidates[0];
  return std::nullopt;
}

// 跨譜表 beam 歸屬音符較多的譜表的 voice；平手時取下譜表
void _join_voice(const std::vector<_BeamEvent>& group) {
  std::vector<std::pair<int, int>> staves;  // Counter：依插入順序
  for (const auto& event : group) {
    auto it = std::find_if(staves.begin(), staves.end(), [&](const auto& p) { return p.first == event.staff(); });
    if (it == staves.end())
      staves.emplace_back(event.staff(), 1);
    else
      it->second += 1;
  }
  // max(staves, key=(count, staff))：第一個最大者
  auto best = staves.begin();
  for (auto it = staves.begin(); it != staves.end(); ++it)
    if (std::make_pair(it->second, it->first) > std::make_pair(best->second, best->first)) best = it;
  int main = best->first;
  int voice = 0;
  for (const auto& event : group)
    if (event.staff() == main) {
      voice = event.notes[0]->voice;
      break;
    }
  for (const auto& event : group)
    for (const auto& note : event.notes) note->voice = voice;
}

void _write_beams(const std::vector<NotePtr>& notes) {
  std::vector<int> counts;
  for (const auto& n : notes) counts.push_back(_beam_count(*n));
  for (size_t index = 0; index < notes.size(); ++index) {
    for (int level = 1; level <= counts[index]; ++level) {
      bool has_previous = index > 0 && counts[index - 1] >= level;
      bool has_next = index + 1 < notes.size() && counts[index + 1] >= level;
      std::string beam;
      if (has_previous && has_next)
        beam = "continue";
      else if (has_previous)
        beam = "end";
      else if (has_next)
        beam = "begin";
      else
        beam = index == 0 ? "forward hook" : "backward hook";
      notes[index]->beams.emplace_back(level, beam);
    }
  }
}

}  // namespace

void convert_beams(Part& part) {
  OpenGroups open_groups;
  std::vector<std::vector<_BeamEvent>> groups;

  auto find = [&](const GroupKey& key) {
    return std::find_if(open_groups.begin(), open_groups.end(), [&](const auto& p) { return p.first == key; });
  };
  auto close = [&](const GroupKey& key) {
    auto it = find(key);
    if (it == open_groups.end()) return;
    std::vector<_BeamEvent> group = std::move(it->second);
    open_groups.erase(it);
    if (group.size() >= 2) groups.push_back(std::move(group));
  };

  for (const auto& event : _beam_events(part)) {
    GroupKey key{event.position(), event.is_grace};
    if (!event.state || _beam_count(*event.notes[0]) == 0) {
      close(key);
      continue;
    }
    if (*event.state == "begin") {
      close(key);
    } else if (find(key) == open_groups.end()) {
      auto other = _cross_staff_group(open_groups, event);
      if (other) {
        find(*other)->second.push_back(event);
        if (*event.state == "end") close(*other);
        continue;
      }
    }
    auto it = find(key);
    if (it == open_groups.end())
      open_groups.emplace_back(key, std::vector<_BeamEvent>{event});
    else
      it->second.push_back(event);
    if (*event.state == "end") close(key);
  }
  std::vector<GroupKey> remaining;
  for (const auto& [key, _] : open_groups) remaining.push_back(key);
  for (const auto& key : remaining) close(key);
  for (const auto& group : groups) {
    _join_voice(group);
    std::vector<NotePtr> firsts;
    for (const auto& event : group) firsts.push_back(event.notes[0]);
    _write_beams(firsts);
  }
}

}  // namespace homr::music_xml
