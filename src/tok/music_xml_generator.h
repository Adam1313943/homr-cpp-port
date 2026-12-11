// homr C++ 移植：對應 homr/music_xml_generator.py（v1.0.0）
// token -> MusicXML。tok/music_xml/builder 把每個 part 的 token 排進 tok/music_xml/model 的模型，
// passes 補完（聲部、延音線、臨時記號、符桿、beam、tuplet），tok/music_xml/writer 寫出 XML。
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "tok/music_xml/builder.h"
#include "tok/music_xml/model.h"
#include "tok/music_xml/tokens.h"
#include "tok/vocabulary.h"
#include "tok/xml_tree.h"

namespace homr {

using music_xml::TimeSignature;

struct XmlGeneratorArguments {
  bool large_page = false;
  std::optional<int> metronome;
  std::optional<int> tempo;
};

// 測試用：觀察中間階段（對應 golden 的 10a／10b）。正式流程不需要設定。
struct GenerateXmlHooks {
  // PartBuilder 建構後（groups、division 等已算好）
  std::function<void(const music_xml::PartBuilder&, const music_xml::Part&)> on_builder;
  // build 之後（stage = "0_build"）與每個 pass 之後（stage = "1_rebalance_voices" …）
  std::function<void(const music_xml::Part&, const std::string& stage)> on_stage;
  // shorten_measure_rests_in_pickup 之後（= writer 的輸入）
  std::function<void(const std::vector<music_xml::Part>&)> on_final;
};

// inherited_times：上一頁結尾各 part 的拍號（多頁接續用）；沒有拍號開頭的 part 沿用它
XmlPtr generate_xml_element(const XmlGeneratorArguments& args, const std::vector<std::vector<EncodedSymbol>>& staffs,
                            const std::string& title,
                            const std::vector<std::optional<TimeSignature>>& inherited_times = {},
                            const GenerateXmlHooks* hooks = nullptr);
// 回傳完整檔案內容，等同 ET.ElementTree(xml).write(f, encoding="unicode", xml_declaration=True)
std::string generate_xml(const XmlGeneratorArguments& args, const std::vector<std::vector<EncodedSymbol>>& staffs,
                         const std::string& title,
                         const std::vector<std::optional<TimeSignature>>& inherited_times = {});

// 每個 part 最後一個拍號（下一頁接續用）
std::vector<std::optional<TimeSignature>> last_time_signatures(const XmlPtr& root);

}  // namespace homr
