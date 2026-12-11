// homr C++ 移植：對應 homr/music_xml/writer.py（v1.0.0）
// 模型 -> MusicXML，依 MusicXML 4.0 schema 的順序。序列化沿用 tok/xml_tree。
#pragma once

#include "tok/music_xml/model.h"
#include "tok/xml_tree.h"

namespace homr::music_xml {

XmlPtr write_part(const Part& part);

}  // namespace homr::music_xml
