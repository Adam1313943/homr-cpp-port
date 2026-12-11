// homr C++ 移植：對應 homr/music_xml_generator.py（v1.0.0）
#include "tok/music_xml_generator.h"

#include <algorithm>

#include "tok/music_xml/passes.h"
#include "tok/music_xml/writer.h"

namespace homr {

namespace {

void set_text(const XmlPtr& e, const std::string& text) { e->text = text; }

XmlPtr build_identification() {
  auto ident = make_element("identification");
  auto enc = sub_element(ident, "encoding");
  set_text(sub_element(enc, "software"), "homr");
  return ident;
}

XmlPtr build_work(const std::string& title_text) {
  auto work = make_element("work");
  set_text(sub_element(work, "work-title"), title_text);
  return work;
}

XmlPtr build_defaults(const XmlGeneratorArguments& args) {
  auto defaults = make_element("defaults");
  if (args.large_page) {
    auto page_layout = sub_element(defaults, "page-layout");
    set_text(sub_element(page_layout, "page-height"), "300");
    set_text(sub_element(page_layout, "page-width"), "110");
  }
  return defaults;
}

std::string get_part_id(size_t index) { return "P" + std::to_string(index + 1); }

struct PartMetadata {
  std::string part_name, instrument_name, instrument_sound;
  int midi_program;
};

// 只依譜表數分類：單行 -> Voice，兩行 -> Piano。midi_program 從 1 起算。
PartMetadata _part_metadata(bool has_two_staves) {
  if (has_two_staves) return {"Piano", "Piano", "keyboard.piano", 1};
  return {"Voice", "Voice", "voice", 54};
}

XmlPtr build_part_list(const std::vector<bool>& has_two_staves_by_part) {
  auto part_list = make_element("part-list");
  for (size_t part = 0; part < has_two_staves_by_part.size(); ++part) {
    std::string part_id = get_part_id(part);
    auto md = _part_metadata(has_two_staves_by_part[part]);
    auto score_part = sub_element(part_list, "score-part", {{"id", part_id}});
    set_text(sub_element(score_part, "part-name"), md.part_name);
    auto score_instrument = sub_element(score_part, "score-instrument", {{"id", part_id + "-I1"}});
    set_text(sub_element(score_instrument, "instrument-name"), md.instrument_name);
    set_text(sub_element(score_instrument, "instrument-sound"), md.instrument_sound);
    auto midi_instrument = sub_element(score_part, "midi-instrument", {{"id", part_id + "-I1"}});
    set_text(sub_element(midi_instrument, "midi-channel"), std::to_string(part + 1));
    set_text(sub_element(midi_instrument, "midi-program"), std::to_string(md.midi_program));
    set_text(sub_element(midi_instrument, "volume"), "100");
    set_text(sub_element(midi_instrument, "pan"), "0");
  }
  return part_list;
}

}  // namespace

XmlPtr generate_xml_element(const XmlGeneratorArguments& args, const std::vector<std::vector<EncodedSymbol>>& staffs,
                            const std::string& title, const std::vector<std::optional<TimeSignature>>& inherited_times,
                            const GenerateXmlHooks* hooks) {
  namespace m = music_xml;
  auto root = make_element("score-partwise", {{"version", "4.0"}});
  root->append(build_work(title));
  root->append(build_identification());
  root->append(build_defaults(args));
  std::vector<m::Part> parts;
  std::vector<bool> has_two_staves_by_part;
  for (size_t index = 0; index < staffs.size(); ++index) {
    bool two = std::any_of(staffs[index].begin(), staffs[index].end(),
                           [](const EncodedSymbol& s) { return is_lower_position(s.position); });
    m::Part part;
    part.id = get_part_id(index);
    part.has_two_staves = two;
    parts.push_back(std::move(part));
    has_two_staves_by_part.push_back(two);
  }
  root->append(build_part_list(has_two_staves_by_part));
  std::shared_ptr<m::Metronome> metronome;
  if (args.metronome && *args.metronome != 0) {
    metronome = std::make_shared<m::Metronome>();
    metronome->per_minute = *args.metronome;
    metronome->tempo = (args.tempo && *args.tempo != 0) ? *args.tempo : *args.metronome;
  }
  for (size_t index = 0; index < parts.size(); ++index) {
    auto& part = parts[index];
    std::optional<TimeSignature> inherited;
    if (!inherited_times.empty() && index < inherited_times.size()) inherited = inherited_times[index];
    m::PartBuilder builder(staffs[index], part, index == 0 ? metronome : nullptr, inherited);
    if (hooks && hooks->on_builder) hooks->on_builder(builder, part);
    builder.build();
    if (hooks && hooks->on_stage) hooks->on_stage(part, "0_build");
    const auto& passes = m::passes();
    for (size_t i = 0; i < passes.size(); ++i) {
      passes[i].second(part);
      if (hooks && hooks->on_stage) hooks->on_stage(part, std::to_string(i + 1) + "_" + passes[i].first);
    }
  }
  m::shorten_measure_rests_in_pickup(parts);
  if (hooks && hooks->on_final) hooks->on_final(parts);
  for (const auto& part : parts) root->append(m::write_part(part));
  return root;
}

std::string generate_xml(const XmlGeneratorArguments& args, const std::vector<std::vector<EncodedSymbol>>& staffs,
                         const std::string& title, const std::vector<std::optional<TimeSignature>>& inherited_times) {
  return xml_document_string(generate_xml_element(args, staffs, title, inherited_times));
}

std::vector<std::optional<TimeSignature>> last_time_signatures(const XmlPtr& root) {
  std::vector<std::optional<TimeSignature>> result;
  for (const auto& part : xml_iter(root, "part")) {
    auto times = xml_iter(part, "time");
    if (times.empty()) {
      result.emplace_back(std::nullopt);
      continue;
    }
    const auto& last = times.back();
    result.emplace_back(TimeSignature{last->findtext("beats", ""), last->findtext("beat-type", "")});
  }
  return result;
}

}  // namespace homr
