// homr C++ 移植：對應 homr/music_xml/accidentals.py（v1.0.0）
// 由模型的實際音高推出要印出的臨時記號。
#pragma once

#include "tok/music_xml/model.h"

namespace homr::music_xml {

// 在音符加上印出的記號，不改變實際音高
void add_accidentals(Part& part);

}  // namespace homr::music_xml
