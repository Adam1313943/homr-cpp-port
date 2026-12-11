// homr C++ 移植：對應 homr/music_xml/passes.py 的 convert_beams 系列（v1.0.0）
#pragma once

#include "tok/music_xml/model.h"

namespace homr::music_xml {

// 把主 beam 狀態轉成完整的 beam；次要 beam 與 hook 由時值推得
void convert_beams(Part& part);

}  // namespace homr::music_xml
