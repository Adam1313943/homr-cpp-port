// homr C++ 移植：對應 homr/music_xml/mapping.py（v1.0.0）
#include "tok/music_xml/mapping.h"

#include <stdexcept>
#include <unordered_map>

namespace homr::music_xml::mapping {

namespace {

const std::unordered_map<std::string, Notation> ARTICULATIONS = {
    {"fermata", {"", "fermata"}},
    {"arpeggiate", {"", "arpeggiate"}},
    {"accent", {"articulations", "accent"}},
    {"accentStrong", {"articulations", "strong-accent"}},
    {"mordent", {"articulations", "mordent"}},
    {"staccato", {"articulations", "staccato"}},
    {"staccatissimo", {"articulations", "staccatissimo"}},
    {"tenuto", {"articulations", "tenuto"}},
    {"breathMark", {"articulations", "breath-mark"}},
    {"caesura", {"articulations", "caesura"}},
    {"doit", {"articulations", "doit"}},
    {"trill", {"ornaments", "trill-mark"}},
    {"turn", {"ornaments", "inverted-turn"}},
    {"tremolo", {"ornaments", "tremolo"}},
};

const std::unordered_map<std::string, std::string> BEAMS = {
    {"beamStart", "begin"}, {"beamContinue", "continue"}, {"beamStop", "end"}};

const std::unordered_map<std::string, int> BEAMS_PER_TYPE = {
    {"eighth", 1}, {"16th", 2}, {"32nd", 3}, {"64th", 4}, {"128th", 5}};

const std::unordered_map<int, std::string> DURATION_NAMES = {
    {0, "breve"}, {1, "whole"}, {2, "half"},  {4, "quarter"},  {8, "eighth"},
    {16, "16th"}, {32, "32nd"}, {64, "64th"}, {128, "128th"},
};

const std::unordered_map<std::string, int> LIFT_TO_ALTER = {{"N", 0}, {"#", 1}, {"##", 2}, {"b", -1}, {"bb", -2}};

// Python：{LIFT_TO_ALTER[lift]: name for name, lift in reversed(ACCIDENTAL_TO_LIFT.items())}
// 反向走訪、後寫覆蓋先寫，所以每個 alter 取 ACCIDENTAL_TO_LIFT 中第一個拼法。
const std::unordered_map<int, std::string> ALTER_TO_ACCIDENTAL = {
    {1, "sharp"}, {-1, "flat"}, {0, "natural"}, {2, "double-sharp"}, {-2, "flat-flat"}};

const std::unordered_map<std::string, std::string> BAR_STYLES = {{"bolddoublebarline", "heavy-heavy"},
                                                                  {"doublebarline", "light-light"}};

}  // namespace

std::optional<Notation> articulation(const std::string& token) {
  auto it = ARTICULATIONS.find(token);
  if (it == ARTICULATIONS.end()) return std::nullopt;
  return it->second;
}

std::optional<std::string> beam(const std::string& token) {
  auto it = BEAMS.find(token);
  if (it == BEAMS.end()) return std::nullopt;
  return it->second;
}

int beams_per_type(const std::string& type) {
  auto it = BEAMS_PER_TYPE.find(type);
  return it == BEAMS_PER_TYPE.end() ? 0 : it->second;
}

const std::string& duration_name(int kern) {
  auto it = DURATION_NAMES.find(kern);
  if (it == DURATION_NAMES.end()) throw std::out_of_range("DURATION_NAMES: " + std::to_string(kern));
  return it->second;
}

int lift_to_alter(const std::string& lift) {
  auto it = LIFT_TO_ALTER.find(lift);
  if (it == LIFT_TO_ALTER.end()) throw std::out_of_range("LIFT_TO_ALTER: " + lift);
  return it->second;
}

const std::string& alter_to_accidental(int alter) {
  auto it = ALTER_TO_ACCIDENTAL.find(alter);
  if (it == ALTER_TO_ACCIDENTAL.end()) throw std::out_of_range("ALTER_TO_ACCIDENTAL: " + std::to_string(alter));
  return it->second;
}

std::optional<std::string> bar_style(const std::string& rhythm) {
  auto it = BAR_STYLES.find(rhythm);
  if (it == BAR_STYLES.end()) return std::nullopt;
  return it->second;
}

}  // namespace homr::music_xml::mapping
