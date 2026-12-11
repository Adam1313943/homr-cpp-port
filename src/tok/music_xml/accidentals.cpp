// homr C++ 移植：對應 homr/music_xml/accidentals.py（v1.0.0）
#include "tok/music_xml/accidentals.h"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <tuple>

#include "tok/music_xml/mapping.h"

namespace homr::music_xml {

namespace {

using KeyAlters = std::map<char, int>;  // 只查詢

KeyAlters _key_signature_alters(int fifths) {
  KeyAlters r;
  const std::string sharps = "FCGDAEB", flats = "BEADGCF";
  if (fifths > 0)
    for (int i = 0; i < std::min<int>(fifths, 7); ++i) r[sharps[i]] = 1;
  if (fifths < 0)
    for (int i = 0; i < std::min<int>(-fifths, 7); ++i) r[flats[i]] = -1;
  return r;
}

// 記號在同譜表、同音名、同八度上持續到小節結束
void _add_measure_accidentals(Measure& measure, const KeyAlters& key_alters) {
  // 換行後第一小節的延音音符要重新標記號
  bool new_line = std::any_of(measure.items.begin(), measure.items.end(),
                              [](const Item& i) { return item_as<NewSystem>(i) != nullptr; });
  using PitchKey = std::tuple<int, std::string, std::string>;
  std::map<PitchKey, int> active;
  std::set<std::tuple<int64_t, PitchKey, int>> printed;
  // 倚音和它前面的音符同起點，但先發聲
  auto notes = measure.notes();
  std::stable_sort(notes.begin(), notes.end(), [](const NotePtr& a, const NotePtr& b) {
    return std::make_pair(a->start, !a->is_grace) < std::make_pair(b->start, !b->is_grace);
  });
  for (const auto& note : notes) {
    bool tied_stop = std::find(note->ties.begin(), note->ties.end(), "stop") != note->ties.end();
    if (!note->pitch || (tied_stop && !(new_line && note->start == 0))) continue;
    const std::string& step = note->pitch->step;
    PitchKey pitch_key{note->staff, step, note->pitch->octave};
    int alter = note->pitch->alter.value_or(0);
    int expected = 0;
    if (auto it = active.find(pitch_key); it != active.end())
      expected = it->second;
    else if (auto k = key_alters.find(step.empty() ? '\0' : step[0]); step.size() == 1 && k != key_alters.end())
      expected = k->second;
    if (alter != expected) {
      // 兩個聲部同時同音共用一個記號
      std::tuple<int64_t, PitchKey, int> unison{note->start, pitch_key, alter};
      if (note->is_grace || !printed.count(unison)) {
        note->accidental = mapping::alter_to_accidental(alter);
        if (!note->is_grace) printed.insert(unison);
      }
    }
    active[pitch_key] = alter;
  }
}

}  // namespace

void add_accidentals(Part& part) {
  KeyAlters key_alters;
  for (auto& measure : part.measures) {
    for (const auto& item : measure->items)
      if (auto key = item_as<Key>(item)) key_alters = _key_signature_alters(key->fifths);
    _add_measure_accidentals(*measure, key_alters);
  }
}

}  // namespace homr::music_xml
