// 測試用：music_xml 模型 <-> golden_v1 的 10a／10b JSON（tools/golden_dump_v1.py 的 plain()：
// 每個 dataclass 帶 _type，Fraction 寫成 "num/den"，tuple 寫成 list）。
#pragma once

#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "tok/music_xml/model.h"
#include "tok/music_xml/tokens.h"
#include "tok/vocabulary.h"

namespace homr::music_xml::json_io {

using json = nlohmann::json;

template <class T>
json opt(const std::optional<T>& v) {
  return v ? json(*v) : json(nullptr);
}

template <class T>
std::optional<T> get_opt(const json& j) {
  if (j.is_null()) return std::nullopt;
  return j.get<T>();
}

inline json fraction_json(const Fraction& f) {
  return std::to_string(f.numerator()) + "/" + std::to_string(f.denominator());
}

// ---------------------------------------------------------------- 寫出
inline json to_json(const Pitch& p) {
  return {{"_type", "Pitch"}, {"step", p.step}, {"octave", p.octave}, {"alter", opt(p.alter)}};
}

inline json to_json(const Note& n) {
  json beams = json::array();
  for (const auto& [num, b] : n.beams) beams.push_back({num, b});
  json ornaments = json::array();
  for (const auto& o : n.ornaments) {
    json attrib = json::object();
    for (const auto& [k, v] : o.attrib) attrib[k] = v;
    ornaments.push_back({o.tag, attrib, opt(o.text)});
  }
  json slurs = json::array();
  for (const auto& s : n.slurs) slurs.push_back({{"_type", "Slur"}, {"type", s.type}, {"number", opt(s.number)}});
  return {
      {"_type", "Note"},
      {"staff", n.staff},
      {"voice", n.voice},
      {"pitch", n.pitch ? to_json(*n.pitch) : json(nullptr)},
      {"is_unpitched", n.is_unpitched},
      {"is_hidden", n.is_hidden},
      {"has_notations", n.has_notations},
      {"is_chord", n.is_chord},
      {"is_grace", n.is_grace},
      {"is_measure_rest", n.is_measure_rest},
      {"duration", opt(n.duration)},
      {"type", opt(n.type)},
      {"dots", n.dots},
      {"accidental", opt(n.accidental)},
      {"time_modification",
       n.time_modification ? json::array({n.time_modification->first, n.time_modification->second}) : json(nullptr)},
      {"position", opt(n.position)},
      {"beam_state", opt(n.beam_state)},
      {"beams", beams},
      {"stem", opt(n.stem)},
      {"has_tremolo", n.has_tremolo},
      {"ties", n.ties},
      {"tied", n.tied},
      {"direct", n.direct},
      {"tuplets", n.tuplets},
      {"articulations", n.articulations},
      {"ornaments", ornaments},
      {"slurs", slurs},
      {"image_position",
       n.image_position ? json::array({n.image_position->first, n.image_position->second}) : json(nullptr)},
      {"start", n.start},
  };
}

inline json to_json(const BarlineChild& c) {
  if (auto s = std::get_if<BarStyle>(&c)) return {{"_type", "BarStyle"}, {"style", s->style}};
  if (auto e = std::get_if<Ending>(&c)) return {{"_type", "Ending"}, {"type", e->type}, {"number", e->number}};
  const auto& r = std::get<Repeat>(c);
  return {{"_type", "Repeat"}, {"direction", r.direction}};
}

inline json to_json(const Item& item) {
  if (auto n = item_as<Note>(item)) return to_json(*n);
  if (auto c = item_as<Clef>(item))
    return {{"_type", "Clef"},         {"staff", c->staff}, {"sign", c->sign},
            {"line", c->line},         {"octave_change", c->octave_change},
            {"time", c->time},         {"after_barline", c->after_barline}};
  if (auto k = item_as<Key>(item))
    return {{"_type", "Key"}, {"fifths", k->fifths}, {"staff", opt(k->staff)}, {"time", k->time}};
  if (auto t = item_as<Time>(item))
    return {{"_type", "Time"}, {"beats", t->beats}, {"beat_type", t->beat_type}, {"time", t->time}};
  if (auto r = item_as<MultipleRest>(item))
    return {{"_type", "MultipleRest"}, {"measures", r->measures}, {"time", r->time}};
  if (auto d = item_as<Dynamics>(item)) {
    json marks = json::array();
    for (const auto& [tag, text] : d->marks) marks.push_back({tag, opt(text)});
    return {{"_type", "Dynamics"}, {"staff", d->staff}, {"marks", marks}, {"time", d->time}};
  }
  if (auto o = item_as<OctaveShift>(item))
    return {{"_type", "OctaveShift"}, {"staff", o->staff}, {"type", o->type},
            {"placement", o->placement}, {"time", o->time}, {"size", o->size}};
  if (auto mt = item_as<Metronome>(item))
    return {{"_type", "Metronome"}, {"per_minute", mt->per_minute}, {"tempo", mt->tempo}, {"time", mt->time}};
  if (auto ns = item_as<NewSystem>(item)) return {{"_type", "NewSystem"}, {"time", ns->time}};
  if (auto np = item_as<NewPage>(item)) return {{"_type", "NewPage"}, {"time", np->time}};
  auto b = item_as<Barline>(item);
  json children = json::array();
  for (const auto& c : b->children) children.push_back(to_json(c));
  return {{"_type", "Barline"}, {"location", b->location}, {"children", children}, {"time", b->time}};
}

inline json to_json(const Measure& m) {
  json items = json::array();
  for (const auto& i : m.items) items.push_back(to_json(i));
  return {{"_type", "Measure"},
          {"number", m.number},
          {"items", items},
          {"is_rest_filler", m.is_rest_filler},
          {"divisions", opt(m.divisions)}};
}

inline json to_json(const Part& p) {
  json measures = json::array();
  for (const auto& m : p.measures) measures.push_back(to_json(*m));
  return {{"_type", "Part"},
          {"id", p.id},
          {"has_two_staves", p.has_two_staves},
          {"measures", measures},
          {"divisions", p.divisions}};
}

inline json tokens_json(const std::vector<EncodedSymbol>& symbols) {
  json r = json::array();
  for (const auto& s : symbols) {
    json c = s.coordinates ? json::array({s.coordinates->first, s.coordinates->second}) : json(nullptr);
    json ic = s.image_coordinates ? json::array({s.image_coordinates->first, s.image_coordinates->second})
                                  : json(nullptr);
    r.push_back({{"rhythm", s.rhythm},
                 {"pitch", s.pitch},
                 {"lift", s.lift},
                 {"articulation", s.articulation},
                 {"slur", s.slur},
                 {"position", s.position},
                 {"coordinates", c},
                 {"image_coordinates", ic}});
  }
  return r;
}

inline json chords_json(const std::vector<SymbolChord>& groups) {
  json r = json::array();
  for (const auto& g : groups) r.push_back({{"start", fraction_json(g.start)}, {"symbols", tokens_json(g.symbols)}});
  return r;
}

// ---------------------------------------------------------------- 讀入
inline EncodedSymbol symbol_from_json(const json& j) {
  EncodedSymbol s(j["rhythm"], j["pitch"], j["lift"], j["articulation"], j["slur"], j["position"]);
  if (j.contains("coordinates") && !j["coordinates"].is_null() && j["coordinates"].size() >= 2)
    s.coordinates = std::make_pair(j["coordinates"][0].get<double>(), j["coordinates"][1].get<double>());
  if (j.contains("image_coordinates") && !j["image_coordinates"].is_null())
    s.image_coordinates =
        std::make_pair(j["image_coordinates"][0].get<double>(), j["image_coordinates"][1].get<double>());
  return s;
}

inline std::vector<std::vector<EncodedSymbol>> voices_from_json(const json& j) {
  std::vector<std::vector<EncodedSymbol>> voices;
  for (const auto& v : j) {
    std::vector<EncodedSymbol> voice;
    for (const auto& e : v) voice.push_back(symbol_from_json(e));
    voices.push_back(std::move(voice));
  }
  return voices;
}

inline Pitch pitch_from_json(const json& j) {
  return Pitch{j["step"].get<std::string>(), j["octave"].get<std::string>(), get_opt<int>(j["alter"])};
}

inline Note note_from_json(const json& j) {
  Note n;
  n.staff = j["staff"];
  n.voice = j["voice"];
  if (!j["pitch"].is_null()) n.pitch = pitch_from_json(j["pitch"]);
  n.is_unpitched = j["is_unpitched"];
  n.is_hidden = j["is_hidden"];
  n.has_notations = j["has_notations"];
  n.is_chord = j["is_chord"];
  n.is_grace = j["is_grace"];
  n.is_measure_rest = j["is_measure_rest"];
  n.duration = get_opt<int64_t>(j["duration"]);
  n.type = get_opt<std::string>(j["type"]);
  n.dots = j["dots"];
  n.accidental = get_opt<std::string>(j["accidental"]);
  if (!j["time_modification"].is_null())
    n.time_modification = std::make_pair(j["time_modification"][0].get<int>(), j["time_modification"][1].get<int>());
  n.position = get_opt<std::string>(j["position"]);
  n.beam_state = get_opt<std::string>(j["beam_state"]);
  for (const auto& b : j["beams"]) n.beams.emplace_back(b[0].get<int>(), b[1].get<std::string>());
  n.stem = get_opt<std::string>(j["stem"]);
  n.has_tremolo = j["has_tremolo"];
  n.ties = j["ties"].get<std::vector<std::string>>();
  n.tied = j["tied"].get<std::vector<std::string>>();
  n.direct = j["direct"].get<std::vector<std::string>>();
  n.tuplets = j["tuplets"].get<std::vector<std::string>>();
  n.articulations = j["articulations"].get<std::vector<std::string>>();
  for (const auto& o : j["ornaments"]) {
    Ornament orn;
    orn.tag = o[0];
    for (auto it = o[1].begin(); it != o[1].end(); ++it) orn.attrib.emplace_back(it.key(), it.value().get<std::string>());
    orn.text = get_opt<std::string>(o[2]);
    n.ornaments.push_back(orn);
  }
  for (const auto& s : j["slurs"]) n.slurs.push_back(Slur{s["type"].get<std::string>(), get_opt<int>(s["number"])});
  if (!j["image_position"].is_null())
    n.image_position = std::make_pair(j["image_position"][0].get<int64_t>(), j["image_position"][1].get<int64_t>());
  n.start = j["start"];
  return n;
}

inline Item item_from_json(const json& j) {
  const std::string type = j["_type"];
  if (type == "Note") return std::make_shared<Note>(note_from_json(j));
  if (type == "Clef")
    return make_item<Clef>(j["staff"].get<int>(), j["sign"].get<std::string>(), j["line"].get<std::string>(),
                           j["octave_change"].get<int>(), j["time"].get<int64_t>(), j["after_barline"].get<bool>());
  if (type == "Key") return make_item<Key>(j["fifths"].get<int>(), get_opt<int>(j["staff"]), j["time"].get<int64_t>());
  if (type == "Time")
    return make_item<Time>(j["beats"].get<std::string>(), j["beat_type"].get<std::string>(), j["time"].get<int64_t>());
  if (type == "MultipleRest") return make_item<MultipleRest>(j["measures"].get<int>(), j["time"].get<int64_t>());
  if (type == "Dynamics") {
    auto d = std::make_shared<Dynamics>();
    d->staff = j["staff"];
    for (const auto& mk : j["marks"]) d->marks.emplace_back(mk[0].get<std::string>(), get_opt<std::string>(mk[1]));
    d->time = j["time"];
    return d;
  }
  if (type == "OctaveShift")
    return make_item<OctaveShift>(j["staff"].get<int>(), j["type"].get<std::string>(),
                                  j["placement"].get<std::string>(), j["time"].get<int64_t>(), j["size"].get<int>());
  if (type == "Metronome")
    return make_item<Metronome>(j["per_minute"].get<int>(), j["tempo"].get<int>(), j["time"].get<int64_t>());
  if (type == "NewSystem") return make_item<NewSystem>(j["time"].get<int64_t>());
  if (type == "NewPage") return make_item<NewPage>(j["time"].get<int64_t>());
  if (type == "Barline") {
    auto b = std::make_shared<Barline>();
    b->location = j["location"];
    for (const auto& c : j["children"]) {
      const std::string ct = c["_type"];
      if (ct == "BarStyle")
        b->children.emplace_back(BarStyle{c["style"].get<std::string>()});
      else if (ct == "Ending")
        b->children.emplace_back(Ending{c["type"].get<std::string>(), c["number"].get<int>()});
      else if (ct == "Repeat")
        b->children.emplace_back(Repeat{c["direction"].get<std::string>()});
      else
        throw std::runtime_error("unknown barline child " + ct);
    }
    b->time = j["time"];
    return b;
  }
  throw std::runtime_error("unknown item type " + type);
}

inline Part part_from_json(const json& j) {
  Part p;
  p.id = j["id"];
  p.has_two_staves = j["has_two_staves"];
  p.divisions = j["divisions"];
  for (const auto& mj : j["measures"]) {
    auto m = std::make_shared<Measure>();
    m->number = mj["number"];
    m->is_rest_filler = mj["is_rest_filler"];
    m->divisions = get_opt<int64_t>(mj["divisions"]);
    for (const auto& ij : mj["items"]) m->items.push_back(item_from_json(ij));
    p.measures.push_back(m);
  }
  return p;
}

}  // namespace homr::music_xml::json_io
