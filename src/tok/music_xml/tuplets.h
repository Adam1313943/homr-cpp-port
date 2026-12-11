// homr C++ 移植：對應 homr/music_xml/tuplets.py（v1.0.0）
// 聲部定案後，每個 voice 標出 tuplet 的 start／stop。
#pragma once

#include "tok/music_xml/model.h"

namespace homr::music_xml {

void mark_tuplets(Part& part);

}  // namespace homr::music_xml
