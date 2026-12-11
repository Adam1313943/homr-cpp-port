// homr C++ 移植：對應 homr/music_xml/tuplets.py（v1.0.0）
#include "tok/music_xml/tuplets.h"

#include <algorithm>
#include <functional>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "tok/fraction.h"

namespace homr::music_xml {

namespace {

// 一串連續 tuplet 和弦中每個和弦的 tuplet 音符、起點與時值（全音符為單位）
struct RunEntry {
  std::vector<NotePtr> notes;
  Fraction start;
  Fraction duration;
};
using Run = std::vector<RunEntry>;
using Measurer = std::function<Fraction(const Fraction& start, const Fraction& total, const Fraction& end)>;

// 完整的 tuplet（run 中的 first、last index）與剩下的 index
std::pair<std::vector<std::pair<size_t, size_t>>, std::vector<size_t>> _split(const Run& run, const Measurer& measure) {
  std::vector<std::pair<size_t, size_t>> tuplets;
  std::vector<size_t> pending;
  Fraction total(0);
  for (size_t index = 0; index < run.size(); ++index) {
    const auto& entry = run[index];
    pending.push_back(index);
    total += entry.duration;
    int64_t denominator = measure(entry.start, total, entry.start + entry.duration).denominator();
    if ((denominator & (denominator - 1)) == 0) {  // 2 的冪：在拍點格線上
      tuplets.emplace_back(pending[0], index);
      pending.clear();
      total = Fraction(0);
    }
  }
  return {tuplets, pending};
}

void _mark_run(const Run& run) {
  auto by_length = _split(run, [](const Fraction&, const Fraction& total, const Fraction&) { return total; });
  auto by_grid = _split(run, [](const Fraction&, const Fraction&, const Fraction& end) { return end; });
  auto [tuplets, left_over] = by_length.second.size() <= by_grid.second.size() ? by_length : by_grid;
  if (!left_over.empty()) tuplets.emplace_back(left_over.front(), left_over.back());
  for (const auto& [first, last] : tuplets) {
    for (const auto& note : run[first].notes) note->tuplets.push_back("start");
    for (const auto& note : run[last].notes) note->tuplets.push_back("stop");
  }
}

}  // namespace

void mark_tuplets(Part& part) {
  int64_t whole = 4 * part.divisions;
  if (whole <= 0) return;
  for (auto& measure : part.measures) {
    // defaultdict(list)：依插入順序
    std::vector<std::pair<int, std::vector<std::vector<NotePtr>>>> by_voice;
    for (const auto& chord : measure->chords()) {
      if (chord[0]->is_grace) continue;
      int voice = chord[0]->voice;
      auto it = std::find_if(by_voice.begin(), by_voice.end(), [&](const auto& p) { return p.first == voice; });
      if (it == by_voice.end())
        by_voice.emplace_back(voice, std::vector<std::vector<NotePtr>>{chord});
      else
        it->second.push_back(chord);
    }
    for (auto& [_, chords] : by_voice) {
      Run run;
      std::optional<std::pair<int, int>> run_format;
      auto sorted_chords = chords;
      std::stable_sort(sorted_chords.begin(), sorted_chords.end(),
                       [](const auto& a, const auto& b) { return a[0]->start < b[0]->start; });
      for (const auto& chord : sorted_chords) {
        std::vector<NotePtr> tuplet;
        for (const auto& n : chord)
          if (n->time_modification) tuplet.push_back(n);
        std::optional<std::pair<int, int>> chord_format;
        if (!tuplet.empty()) chord_format = tuplet[0]->time_modification;
        if (chord_format != run_format && !run.empty()) {
          _mark_run(run);
          run.clear();
        }
        run_format = chord_format;
        if (!tuplet.empty()) {
          Fraction start(chord[0]->start, whole);
          Fraction duration(tuplet[0]->duration.value_or(0), whole);
          run.push_back(RunEntry{tuplet, start, duration});
        }
      }
      if (!run.empty()) _mark_run(run);
    }
  }
}

}  // namespace homr::music_xml
