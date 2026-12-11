// homr C++ 移植：對應 homr/music_xml/passes.py（v1.0.0）
// 所有 token 排好之後補完模型的 pass，依 PASSES 的順序執行。
// convert_beams 在 beams.h、add_accidentals 在 accidentals.h、mark_tuplets 在 tuplets.h。
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "tok/music_xml/model.h"

namespace homr::music_xml {

void rebalance_voices(Part& part);
void convert_ties(Part& part);
void add_stems(Part& part);
void shorten_measure_rests_in_pickup(std::vector<Part>& parts);

using PassFn = void (*)(Part&);
// PASSES = [rebalance_voices, convert_ties, add_accidentals, add_stems, convert_beams, mark_tuplets]
const std::vector<std::pair<std::string, PassFn>>& passes();

}  // namespace homr::music_xml
