// homr C++ 移植：對應 homr/music_xml/mapping.py（v1.0.0）
// token -> MusicXML 對照表。parser 專用的 read_* 與反向表不移植。
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace homr::music_xml::mapping {

struct Notation {
  std::string container;  // "" 表示 <notations> 的直接子元素
  std::string tag;
};

// ARTICULATIONS：找不到回傳 nullopt
std::optional<Notation> articulation(const std::string& token);

// BEAMS：beamStart -> begin ...；找不到回傳 nullopt
std::optional<std::string> beam(const std::string& token);

// BEAMS_PER_TYPE.get(type, 0)
int beams_per_type(const std::string& type);

// DURATION_NAMES[kern]；找不到丟 std::out_of_range（Python KeyError）
const std::string& duration_name(int kern);

// LIFT_TO_ALTER[lift]；找不到丟 std::out_of_range
int lift_to_alter(const std::string& lift);

// ALTER_TO_ACCIDENTAL[alter]；找不到丟 std::out_of_range
const std::string& alter_to_accidental(int alter);

// BAR_STYLES.get(rhythm)
std::optional<std::string> bar_style(const std::string& rhythm);

}  // namespace homr::music_xml::mapping
