// homr C++ 移植：對應 homr/music_xml/writer.py（v1.0.0）
#include "tok/music_xml/writer.h"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace homr::music_xml {

namespace {

// Python _sub(parent, tag, text=None, **attrib)
XmlPtr _sub(const XmlPtr& parent, const std::string& tag, const std::optional<std::string>& text = std::nullopt,
            const XmlAttrib& attrib = {}) {
  auto element = sub_element(parent, tag, attrib);
  if (text) element->text = *text;
  return element;
}

std::string str(int64_t v) { return std::to_string(v); }

using Header = std::optional<std::pair<int64_t, bool>>;  // divisions 與是否兩行譜表

void _note(const XmlPtr& parent, const Note& note);
void _notations(const XmlPtr& note_xml, const Note& note);
void _attributes(const XmlPtr& parent, const std::vector<Item>& items, const Header& header);
void _dynamics(const XmlPtr& parent, const Dynamics& dynamics);
void _octave_shift(const XmlPtr& parent, const OctaveShift& shift);
void _metronome(const XmlPtr& parent, const Metronome& metronome);
void _barline(const XmlPtr& parent, const Barline& barline);

// Python _order：音符 (start, 1)，其他 (time, 0)
std::pair<int64_t, int> _order(const Item& item) {
  if (auto n = item_as<Note>(item)) return {n->start, 1};
  return {item_time(item), 0};
}

// 每個 voice 的音符與其他 item，依寫出順序：依時間，同時間非音符先於音符。
// voice 編號屬於 part，跨譜表 beam 的 voice 在兩個譜表都有音符。
std::vector<std::vector<Item>> _voices(const Measure& measure) {
  auto notes = measure.notes();
  std::stable_sort(notes.begin(), notes.end(), [](const NotePtr& a, const NotePtr& b) { return a->voice < b->voice; });
  std::vector<std::pair<int, std::vector<Item>>> by_voice;  // 依插入順序
  for (const auto& note : notes) {
    if (by_voice.empty() || by_voice.back().first != note->voice)
      by_voice.emplace_back(note->voice, std::vector<Item>{});
    by_voice.back().second.emplace_back(note);
  }
  std::vector<std::vector<Item>> voices;
  for (auto& [_, v] : by_voice) voices.push_back(std::move(v));
  if (voices.empty()) voices.emplace_back();
  std::vector<std::pair<int, size_t>> first_on_staff;  // setdefault：只記第一次
  auto first_get = [&](int staff) -> size_t {
    for (const auto& [s, i] : first_on_staff)
      if (s == staff) return i;
    return 0;
  };
  for (size_t index = 0; index < voices.size(); ++index)
    for (const auto& item : voices[index])
      if (auto n = item_as<Note>(item)) {
        bool seen = std::any_of(first_on_staff.begin(), first_on_staff.end(),
                                [&](const auto& p) { return p.first == n->staff; });
        if (!seen) first_on_staff.emplace_back(n->staff, index);
      }
  for (const auto& item : measure.items) {
    if (auto d = item_as<Dynamics>(item))
      voices[first_get(d->staff)].push_back(item);
    else if (auto o = item_as<OctaveShift>(item))
      voices[first_get(o->staff)].push_back(item);
    else if (is_attribute(item) || item_as<Metronome>(item))
      voices[0].push_back(item);
  }
  for (auto& voice : voices)
    // 穩定排序：倚音留在主音之前，和弦音留在第一個音之後
    std::stable_sort(voice.begin(), voice.end(), [](const Item& a, const Item& b) { return _order(a) < _order(b); });
  return voices;
}

class _MeasureWriter {
 public:
  explicit _MeasureWriter(XmlPtr xml) : xml_(std::move(xml)) {}
  Header header;

  void write(const Measure& measure) {
    for (const auto& item : measure.items) {
      if (item_as<NewSystem>(item))
        _sub(xml_, "print", std::nullopt, {{"new-system", "yes"}});
      else if (item_as<NewPage>(item))
        _sub(xml_, "print", std::nullopt, {{"new-page", "yes"}});
    }
    std::vector<std::shared_ptr<Barline>> barlines;
    for (const auto& item : measure.items)
      if (auto b = item_as<Barline>(item)) barlines.push_back(b);
    for (const auto& barline : barlines)
      if (barline->location == "left") _barline(xml_, *barline);
    for (const auto& voice : _voices(measure)) {
      move_to(0);
      // 同時間的 attributes 合成一個 <attributes>（itertools.groupby）
      size_t i = 0;
      while (i < voice.size()) {
        size_t j = i + 1;
        if (is_attribute(voice[i]))
          while (j < voice.size() && is_attribute(voice[j]) && item_time(voice[j]) == item_time(voice[i])) ++j;
        write_items(std::vector<Item>(voice.begin() + static_cast<long>(i), voice.begin() + static_cast<long>(j)));
        i = j;
      }
    }
    std::vector<std::shared_ptr<Barline>> right;
    for (const auto& b : barlines)
      if (b->location != "left") right.push_back(b);
    if (!right.empty()) move_to(std::max(cursor_, measure.end()));  // 小節線結束小節
    for (const auto& barline : right) _barline(xml_, *barline);
  }

 private:
  void write_items(const std::vector<Item>& items) {
    const Item& item = items[0];
    if (auto note = item_as<Note>(item)) {
      if (!note->is_chord) {
        move_to(note->start);
        cursor_ = note->end();
      }
      _note(xml_, *note);
      return;
    }
    move_to(item_time(item));
    if (auto d = item_as<Dynamics>(item)) {
      _dynamics(xml_, *d);
    } else if (auto o = item_as<OctaveShift>(item)) {
      _octave_shift(xml_, *o);
    } else if (auto mt = item_as<Metronome>(item)) {
      _metronome(xml_, *mt);
    } else {
      _attributes(xml_, items, header);
      header.reset();
    }
  }

  void move_to(int64_t time) {
    if (time < cursor_)
      _sub(_sub(xml_, "backup"), "duration", str(cursor_ - time));
    else if (time > cursor_)
      _sub(_sub(xml_, "forward"), "duration", str(time - cursor_));
    cursor_ = time;
  }

  XmlPtr xml_;
  int64_t cursor_ = 0;
};

void _note(const XmlPtr& parent, const Note& note) {
  auto xml = _sub(parent, "note");
  if (note.is_grace) _sub(xml, "grace");
  if (note.is_chord) _sub(xml, "chord");
  if (!note.pitch) {
    _sub(xml, "rest", std::nullopt, note.is_measure_rest ? XmlAttrib{{"measure", "yes"}} : XmlAttrib{});
  } else {
    auto pitch = _sub(xml, "pitch");
    _sub(pitch, "step", note.pitch->step);
    if (note.pitch->alter) _sub(pitch, "alter", str(*note.pitch->alter));
    _sub(pitch, "octave", note.pitch->octave);
  }
  if (note.duration) _sub(xml, "duration", str(*note.duration));
  for (const auto& tie : note.ties) _sub(xml, "tie", std::nullopt, {{"type", tie}});
  _sub(xml, "voice", str(note.voice));
  if (note.type) _sub(xml, "type", *note.type);
  for (int i = 0; i < note.dots; ++i) _sub(xml, "dot");
  if (note.accidental) _sub(xml, "accidental", *note.accidental);
  if (note.time_modification) {
    auto time_modification = _sub(xml, "time-modification");
    _sub(time_modification, "actual-notes", str(note.time_modification->first));
    _sub(time_modification, "normal-notes", str(note.time_modification->second));
  }
  if (note.stem) _sub(xml, "stem", *note.stem);
  _sub(xml, "staff", str(note.staff));
  for (const auto& [number, beam] : note.beams) _sub(xml, "beam", beam, {{"number", str(number)}});
  _notations(xml, note);
  if (note.image_position) {
    auto [x, y] = *note.image_position;
    xml->append(make_comment(" imgpos: " + str(x) + ", " + str(y) + " "));
  }
}

void _notations(const XmlPtr& note_xml, const Note& note) {
  bool any = !note.ties.empty() || !note.slurs.empty() || !note.tuplets.empty() || !note.ornaments.empty() ||
             !note.articulations.empty() || !note.direct.empty();
  if (!any && !note.has_tremolo) return;
  auto xml = _sub(note_xml, "notations");
  for (const auto& tie : note.ties) _sub(xml, "tied", std::nullopt, {{"type", tie}});
  for (const auto& slur : note.slurs) {
    XmlAttrib attrib = {{"type", slur.type}};
    if (slur.number && *slur.number != 0) attrib.emplace_back("number", str(*slur.number));
    _sub(xml, "slur", std::nullopt, attrib);
  }
  for (const auto& tuplet : note.tuplets) _sub(xml, "tuplet", std::nullopt, {{"type", tuplet}});
  if (!note.ornaments.empty() || note.has_tremolo) {
    auto ornaments = _sub(xml, "ornaments");
    for (const auto& o : note.ornaments) _sub(ornaments, o.tag, o.text, o.attrib);
    if (note.has_tremolo) _sub(ornaments, "tremolo", std::string("3"), {{"type", "single"}});
  }
  if (!note.articulations.empty()) {
    auto articulations = _sub(xml, "articulations");
    for (const auto& tag : note.articulations) _sub(articulations, tag);
  }
  for (const auto& tag : note.direct) _sub(xml, tag);
}

void _attributes(const XmlPtr& parent, const std::vector<Item>& items, const Header& header) {
  auto xml = _sub(parent, "attributes");
  if (header) _sub(xml, "divisions", str(header->first));
  for (const auto& i : items)
    if (auto key = item_as<Key>(i)) {
      XmlAttrib number;
      if (key->staff && *key->staff != 0) number.emplace_back("number", str(*key->staff));
      _sub(_sub(xml, "key", std::nullopt, number), "fifths", str(key->fifths));
    }
  for (const auto& i : items)
    if (auto time = item_as<Time>(i)) {
      auto time_xml = _sub(xml, "time");
      _sub(time_xml, "beats", time->beats);
      _sub(time_xml, "beat-type", time->beat_type);
    }
  if (header && header->second) {
    _sub(xml, "staves", std::string("2"));
    _sub(xml, "part-symbol", std::string("brace"));
  }
  for (const auto& i : items)
    if (auto clef = item_as<Clef>(i)) {
      auto clef_xml = _sub(xml, "clef", std::nullopt, {{"number", str(clef->staff)}});
      _sub(clef_xml, "sign", clef->sign);
      _sub(clef_xml, "line", clef->line);
      if (clef->octave_change != 0) _sub(clef_xml, "clef-octave-change", str(clef->octave_change));
    }
  for (const auto& i : items)
    if (auto rest = item_as<MultipleRest>(i)) _sub(_sub(xml, "measure-style"), "multiple-rest", str(rest->measures));
}

void _dynamics(const XmlPtr& parent, const Dynamics& dynamics) {
  auto direction = _sub(parent, "direction", std::nullopt, {{"placement", "below"}});
  auto xml = _sub(_sub(direction, "direction-type"), "dynamics");
  for (const auto& [tag, text] : dynamics.marks) _sub(xml, tag, text);
  _sub(direction, "staff", str(dynamics.staff));
}

void _octave_shift(const XmlPtr& parent, const OctaveShift& shift) {
  auto direction = _sub(parent, "direction", std::nullopt, {{"placement", shift.placement}});
  auto direction_type = _sub(direction, "direction-type");
  _sub(direction_type, "octave-shift", std::nullopt,
       {{"type", shift.type}, {"size", "8"}, {"number", str(shift.staff)}});
  _sub(direction, "staff", str(shift.staff));
}

void _metronome(const XmlPtr& parent, const Metronome& metronome) {
  auto direction = _sub(parent, "direction");
  auto xml = _sub(_sub(direction, "direction-type"), "metronome");
  _sub(xml, "beat-unit", std::string("quarter"));
  _sub(xml, "per-minute", str(metronome.per_minute));
  _sub(direction, "sound", std::nullopt, {{"tempo", str(metronome.tempo)}});
}

// 樣式、ending、repeat 各最多一個，取最後設定的
void _barline(const XmlPtr& parent, const Barline& barline) {
  auto xml = _sub(parent, "barline", std::nullopt, {{"location", barline.location}});
  const BarStyle* style = nullptr;
  const Ending* ending = nullptr;
  const Repeat* repeat = nullptr;
  for (const auto& child : barline.children) {
    if (auto s = std::get_if<BarStyle>(&child)) style = s;
    if (auto e = std::get_if<Ending>(&child)) ending = e;
    if (auto r = std::get_if<Repeat>(&child)) repeat = r;
  }
  if (style) _sub(xml, "bar-style", style->style);
  if (ending) _sub(xml, "ending", std::nullopt, {{"type", ending->type}, {"number", str(ending->number)}});
  if (repeat) _sub(xml, "repeat", std::nullopt, {{"direction", repeat->direction}});
}

}  // namespace

XmlPtr write_part(const Part& part) {
  auto xml = make_element("part", {{"id", part.id}});
  for (size_t number = 0; number < part.measures.size(); ++number) {
    const auto& measure = part.measures[number];
    _MeasureWriter writer(_sub(xml, "measure", std::nullopt, {{"number", str(measure->number)}}));
    if (number == 0) writer.header = std::make_pair(part.divisions, part.has_two_staves);
    writer.write(*measure);
  }
  return xml;
}

}  // namespace homr::music_xml
