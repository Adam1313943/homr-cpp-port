// homr C++ 移植：對應 homr/music_xml/builder.py（v1.0.0）
#include "tok/music_xml/builder.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <set>
#include <stdexcept>

#include "tok/music_xml/mapping.h"

namespace homr::music_xml {

namespace {

constexpr int64_t duration_of_quarter = 16;  // homr.constants.duration_of_quarter

bool has_repeat(const Barline& barline) {
  return std::any_of(barline.children.begin(), barline.children.end(),
                     [](const BarlineChild& c) { return std::holds_alternative<Repeat>(c); });
}

// Python _add_signs
void _add_signs(Barline& barline, const std::vector<BarlineChild>& signs) {
  for (const auto& sign : signs) {
    if (std::holds_alternative<Repeat>(sign) && has_repeat(barline)) {
      // Python: eprint("barline already has a repeat")
      continue;
    }
    barline.children.push_back(sign);
  }
}

// Python _bar_style：普通小節線沒有樣式
std::vector<BarlineChild> _bar_style(const std::string& rhythm) {
  std::string style = mapping::bar_style(rhythm).value_or("light-light");
  if (rhythm == "barline") return {};
  return {BarStyle{style}};
}

// Python _REPEATS.get(rhythm, (_bar_style(rhythm), []))：右小節線（nullopt＝不結束小節）與下一小節的左小節線
std::pair<std::optional<std::vector<BarlineChild>>, std::vector<BarlineChild>> repeats_or_style(
    const std::string& rhythm) {
  if (rhythm == "repeatStart") return {std::nullopt, {Repeat{"forward"}}};
  if (rhythm == "repeatEnd") return {std::vector<BarlineChild>{Repeat{"backward"}}, {}};
  if (rhythm == "repeatEndStart") return {std::vector<BarlineChild>{Repeat{"backward"}}, {Repeat{"forward"}}};
  return {_bar_style(rhythm), {}};
}

// Python _group_notes：依時值分組，dict(sorted(...)) 依時值遞增
std::vector<std::pair<Fraction, std::vector<EncodedSymbol>>> _group_notes(const std::vector<EncodedSymbol>& notes) {
  std::vector<std::pair<Fraction, std::vector<EncodedSymbol>>> groups;
  Fraction max_duration = notes.at(0).get_duration().fraction;
  for (const auto& n : notes) max_duration = std::max(max_duration, n.get_duration().fraction);
  for (const auto& note : notes) {
    Fraction duration = note.get_duration().fraction;
    if (contains(note.rhythm, "G"))
      duration = Fraction(0);
    else if (duration.numerator() == 0)
      duration = max_duration;
    auto it = std::find_if(groups.begin(), groups.end(), [&](const auto& g) { return g.first == duration; });
    if (it == groups.end())
      groups.emplace_back(duration, std::vector<EncodedSymbol>{note});
    else
      it->second.push_back(note);
  }
  std::stable_sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  return groups;
}

// Python str.split(sep, 1)[1]
std::string after_first(const std::string& s, char sep) {
  auto p = s.find(sep);
  if (p == std::string::npos) throw std::out_of_range("list index out of range: " + s);
  return s.substr(p + 1);
}

int parse_int(const std::string& s) {
  size_t idx = 0;
  int v = std::stoi(s, &idx);
  if (idx != s.size()) throw std::invalid_argument("invalid literal for int(): '" + s + "'");
  return v;
}

}  // namespace

// ---------------------------------------------------------------- 模組函式
int get_staff(const EncodedSymbol& symbol) { return is_lower_position(symbol.position) ? 2 : 1; }

int get_xml_voice(int staff_num, int rhythmic_layer) { return (staff_num - 1) * 4 + rhythmic_layer + 1; }

std::string kind_of(const SymbolChord& group) {
  const EncodedSymbol& symbol = group.symbols.at(0);
  const std::string& rhythm = symbol.rhythm;
  if (starts_with(rhythm, "note") || starts_with(rhythm, "rest"))
    return group.symbols.size() == 1 && ends_with(rhythm, "m") ? "multi_rest" : "notes";
  if (rhythm == "measureRest" || rhythm == "newline") return rhythm;
  for (const char* prefix : {"clef", "keySignature", "timeSignature"})
    if (starts_with(rhythm, prefix)) return prefix;
  if (group.is_barline()) return "barline";
  if (starts_with(rhythm, "voltaStart") || starts_with(rhythm, "voltaStop") || starts_with(rhythm, "voltaDiscontinue"))
    return "volta";
  if (starts_with(rhythm, "dynamic") || starts_with(rhythm, "octaveShift") ||
      starts_with(symbol.articulation, "dynamic"))
    return "marking";
  return "unsupported";
}

// ---------------------------------------------------------------- PartBuilder
PartBuilder::PartBuilder(const std::vector<EncodedSymbol>& voice, Part& part, std::shared_ptr<Metronome> metronome,
                         std::optional<TimeSignature> inherited)
    : part_(part) {
  groups = group_into_chords(voice);
  auto layout = division_and_measure_lengths(groups);
  division = layout.division;
  nominators = layout.lengths;
  leading_length = layout.leading_length;
  nominator_ = leading_length;
  // 頁首沒有印拍號時沿用上一頁的拍號
  auto inherited_length = time_signature_length(inherited);
  if (inherited_length && !starts_with_time_signature(groups))
    nominator_ = *inherited_length;
  else
    inherited = std::nullopt;
  inherited_time = inherited;
  beats_ = 4 * duration_of_quarter;
  measure_ = std::make_shared<Measure>();
  measure_->number = 1;
  part_.divisions = division / 4;  // Python //（division 為正）
  if (metronome) measure_->items.emplace_back(metronome);
}

std::vector<MeasurePtr> PartBuilder::build() {
  for (size_t index = 0; index < groups.size(); ++index) {
    const SymbolChord& group = groups[index];
    time_ = divisions(group.start, 0);
    std::string kind = kind_of(group);
    if (kind == "notes")
      on_notes(group);
    else if (kind == "multi_rest")
      on_multi_rest(group);
    else if (kind == "measureRest")
      on_measure_rest(group);
    else if (kind == "newline")
      on_newline(index);
    else if (kind == "clef")
      on_clef(group);
    else if (kind == "keySignature")
      on_key(group);
    else if (kind == "timeSignature")
      on_time(group);
    else if (kind == "barline")
      on_barline(group);
    else if (kind == "volta")
      on_volta(group);
    else if (kind == "marking")
      on_marking(group);
    // unsupported：Python eprint("Symbol isn't supported yet ", ...)
  }
  auto& measures = part_.measures;
  if (measure_->has_notes() || measures.empty()) {
    stop_octave_shifts(*measure_);
    close_measure();
  } else {
    stop_octave_shifts(*measures.back());
  }
  bool has_time = std::any_of(measures[0]->items.begin(), measures[0]->items.end(),
                              [](const Item& i) { return item_as<Time>(i) != nullptr; });
  if (!has_time) {
    if (inherited_time) {
      measures[0]->items.push_back(make_item<Time>(inherited_time->first, inherited_time->second));
    } else {
      auto [beats, beat_type] = time_signature_of("timeSignature/4", leading_length);
      measures[0]->items.push_back(make_item<Time>(std::to_string(beats), std::to_string(beat_type)));
    }
  }
  return measures;
}

void PartBuilder::close_measure() {
  mark_whole_measure_rests();
  part_.measures.push_back(measure_);
  // MusicXML 把多小節休止寫成那麼多個小節
  int number = measure_->number;
  for (int i = 0; i < rest_measures_; ++i) {
    number += 1;
    auto filler = std::make_shared<Measure>();
    filler->number = number;
    filler->is_rest_filler = true;
    add_measure_rests(*filler);
    part_.measures.push_back(filler);
  }
  rest_measures_ = 0;
  measure_ = std::make_shared<Measure>();
  measure_->number = number + 1;
}

MeasurePtr PartBuilder::close_or_reuse_measure() {
  if (measure_->has_notes()) return measure_;
  return part_.measures.empty() ? nullptr : part_.measures.back();
}

void PartBuilder::on_notes(const SymbolChord& group) {
  for (const auto& chord : group.into_positions())
    for (auto& n : note_chord(chord)) measure_->items.emplace_back(n);
}

void PartBuilder::on_multi_rest(const SymbolChord& group) {
  if (std::any_of(measure_->items.begin(), measure_->items.end(),
                  [](const Item& i) { return item_as<MultipleRest>(i) != nullptr; })) {
    // Python: eprint("Measure already has a multi rest")
    return;
  }
  int duration = parse_int(replace_all(split(group.symbols[0].rhythm, '_').at(1), "m", ""));
  measure_->items.push_back(make_item<MultipleRest>(duration, time_));
  if (duration > 0) {
    add_measure_rests(*measure_);
    rest_measures_ = duration - 1;
  }
}

void PartBuilder::on_measure_rest(const SymbolChord& group) {
  std::vector<EncodedSymbol> rests = group.symbols;
  std::stable_sort(rests.begin(), rests.end(),
                   [](const EncodedSymbol& a, const EncodedSymbol& b) { return get_staff(a) < get_staff(b); });
  for (const auto& rest : rests) measure_->items.emplace_back(measure_rest(get_staff(rest)));
}

void PartBuilder::on_newline(size_t index) {
  // 八度記號隨該行結束，下一行若延續會重複出現
  stop_octave_shifts(*measure_);
  if (index != groups.size() - 1) measure_->items.push_back(make_item<NewSystem>(time_));
}

void PartBuilder::on_clef(const SymbolChord& group) {
  for (const auto& clef : group.symbols) {
    if (!starts_with(clef.rhythm, "clef")) continue;
    std::string sign_and_line = split(clef.rhythm, '_').at(1);
    int octaves = octaves_of_clef(clef.rhythm);
    int staff = get_staff(clef);
    auto item = std::make_shared<Clef>();
    item->staff = staff;
    item->sign = sign_and_line.substr(0, 1);
    item->line = sign_and_line.substr(1, 1);
    item->octave_change = octaves;
    item->time = time_;
    measure_->items.emplace_back(item);
    clef_octaves_[staff] = octaves;
  }
}

void PartBuilder::on_key(const SymbolChord& group) {
  int fifths = parse_int(split(group.symbols[0].rhythm, '_').at(1));
  auto key = std::make_shared<Key>();
  key->fifths = fifths;
  key->time = time_;
  measure_->items.emplace_back(key);
}

void PartBuilder::on_time(const SymbolChord& group) {
  nominator_ = nominators[std::min(time_signature_no_, nominators.size() - 1)];
  time_signature_no_ += 1;
  auto [beats, denominator] = time_signature_of(group.symbols[0].rhythm, nominator_);
  beats_ = beats;
  nominator_ = Fraction(beats, denominator);
  measure_->items.push_back(make_item<Time>(std::to_string(beats), std::to_string(denominator), time_));
}

void PartBuilder::on_barline(const SymbolChord& group) {
  // 結束小節的記號放在該小節的右小節線並關閉它；若目前小節還沒有音符（行首或緊接另一個記號），
  // 它屬於前一個小節。第一小節即使沒有音符也保留：那是這個 part 沒有東西的弱起小節。
  std::string rhythm = group.rhythm();
  auto [right, left] = repeats_or_style(rhythm);
  if (right) {
    bool is_empty_pickup = contains(rhythm, "barline") && part_.measures.empty();
    MeasurePtr ending = is_empty_pickup ? measure_ : close_or_reuse_measure();
    if (ending && !right->empty()) _add_signs(*ending->barline("right"), *right);
    if (ending == measure_) close_measure();
  } else if (measure_->has_notes()) {
    close_measure();  // 反覆段從下一小節開始
  }
  if (!left.empty()) _add_signs(*measure_->barline("left"), left);
}

void PartBuilder::on_volta(const SymbolChord& group) {
  std::string rhythm = group.rhythm();
  if (starts_with(rhythm, "voltaStart")) {
    if (measure_->number == last_volta_measure_ + 1)
      volta_number_ += 1;
    else
      volta_number_ = 1;
    measure_->barline("left")->children.push_back(Ending{"start", volta_number_});
    return;
  }
  // stop 出現在結束 volta 最後一小節的小節線之後
  MeasurePtr stopped = close_or_reuse_measure();
  if (stopped) {
    last_volta_measure_ = stopped->number;
    std::string kind = starts_with(rhythm, "voltaStop") ? "stop" : "discontinue";
    stopped->barline("right")->children.push_back(Ending{kind, volta_number_});
  }
}

void PartBuilder::on_marking(const SymbolChord& group) {
  for (const auto& marking : group.symbols) {
    if (starts_with(marking.rhythm, "octaveShift"))
      octave_shift(marking);
    else
      dynamic(marking);
  }
}

int64_t PartBuilder::divisions(const Fraction& duration, int64_t minimum) const {
  return std::max(minimum, (duration * Fraction(division)).to_int());
}

NotePtr PartBuilder::measure_rest(int staff) const {
  auto n = std::make_shared<Note>();
  n->staff = staff;
  n->voice = 1;
  n->is_measure_rest = true;
  n->duration = divisions(nominator_);
  return n;
}

void PartBuilder::mark_whole_measure_rests() {
  // 單獨一個全休止符填滿整個小節（任何拍號，例如 9/8）
  auto all = measure_->notes();
  std::set<int> staves;
  for (const auto& n : all) staves.insert(n->staff);
  for (int staff : staves) {
    std::vector<NotePtr> notes;
    for (const auto& n : all)
      if (n->staff == staff && !n->is_grace) notes.push_back(n);
    if (notes.size() != 1) continue;
    auto& rest = notes[0];
    bool is_whole_rest = rest->is_rest() && rest->type == std::optional<std::string>("whole") && rest->dots == 0;
    if (is_whole_rest && !rest->time_modification) {
      rest->is_measure_rest = true;
      rest->start = 0;
      rest->duration = divisions(nominator_);
    }
  }
}

void PartBuilder::add_measure_rests(Measure& measure) const {
  measure.items.emplace_back(measure_rest(1));
  if (part_.has_two_staves) measure.items.emplace_back(measure_rest(2));
}

void PartBuilder::dynamic(const EncodedSymbol& symbol) {
  std::vector<std::pair<std::string, std::optional<std::string>>> marks;
  if (starts_with(symbol.rhythm, "dynamic")) {
    std::string name = after_first(symbol.rhythm, '_');
    // dynamic_empty 是只有修飾語的記號（例如 più），不是 MusicXML 元素
    if (name != "empty") marks.emplace_back(name, std::nullopt);
  }
  if (starts_with(symbol.articulation, "dynamic"))
    marks.emplace_back("other-dynamics", replace_all(after_first(symbol.articulation, '_'), "piu", "più"));
  if (!marks.empty()) {
    auto d = std::make_shared<Dynamics>();
    d->staff = get_staff(symbol);
    d->marks = marks;
    d->time = time_;
    measure_->items.emplace_back(d);
  }
}

int PartBuilder::shift_octaves_get(int staff) const {
  for (const auto& [s, o] : shift_octaves_)
    if (s == staff) return o;
  return 0;
}

void PartBuilder::shift_octaves_set(int staff, int octaves) {
  for (auto& [s, o] : shift_octaves_)
    if (s == staff) {
      o = octaves;
      return;
    }
  shift_octaves_.emplace_back(staff, octaves);
}

void PartBuilder::octave_shift(const EncodedSymbol& symbol) {
  int staff = get_staff(symbol);
  if (shift_octaves_get(staff) != 0) {
    measure_->items.push_back(make_item<OctaveShift>(staff, "stop", "above", time_));
    shift_octaves_set(staff, 0);
  }
  if (symbol.rhythm == OCTAVE_SHIFT_STOP) return;
  int octaves = octaves_of_shift(symbol.rhythm);
  if (octaves == 0) {
    // Python: eprint("Unknown octave shift", symbol)
    return;
  }
  // MusicXML 寫的是音符印出的方向：8va 是 down
  std::string shift_type = octaves > 0 ? "down" : "up";
  std::string placement = octaves > 0 ? "above" : "below";
  measure_->items.push_back(make_item<OctaveShift>(staff, shift_type, placement, time_));
  shift_octaves_set(staff, octaves);
}

void PartBuilder::stop_octave_shifts(Measure& measure) {
  // 八度記號在該小節最後一個音符之後結束
  for (const auto& [staff, octaves] : shift_octaves_)
    if (octaves != 0) measure.items.push_back(make_item<OctaveShift>(staff, "stop", "above", measure.end()));
  shift_octaves_.clear();
}

std::vector<NotePtr> PartBuilder::note_chord(const SymbolChord& chord) {
  // 一個 position 的音符：每種時值一個和弦，休止符在音符之後
  int64_t start = divisions(chord.start, 0);
  std::vector<NotePtr> result;
  auto grouped = _group_notes(chord.symbols);
  for (size_t layer = 0; layer < grouped.size(); ++layer) {
    const auto& [layer_duration, symbols] = grouped[layer];
    std::vector<EncodedSymbol> notes, rests;
    for (const auto& n : symbols) {
      if (n.pitch != empty_token && n.pitch != nonote)
        notes.push_back(n);
      else
        rests.push_back(n);
    }
    for (size_t i = 0; i < notes.size(); ++i) result.push_back(note(notes[i], static_cast<int>(layer), i > 0, start));
    // 沒有音高的倚音會是不佔時間的休止符；資料集裡有少數群組含多個休止符，取第一個
    if (!rests.empty() && layer_duration > Fraction(0))
      result.push_back(note(rests[0], static_cast<int>(layer), false, start));
  }
  return result;
}

NotePtr PartBuilder::note(const EncodedSymbol& symbol, int layer, bool is_chord, int64_t start) {
  int staff = get_staff(symbol);
  SymbolDuration duration = symbol.get_duration();
  int voice = get_xml_voice(staff, layer);
  auto note = std::make_shared<Note>();
  note->staff = staff;
  note->voice = voice;
  note->is_chord = is_chord;
  note->start = start;
  note->is_grace = contains(symbol.rhythm, "G");
  note->position = symbol.position;
  if (symbol.pitch == empty_token) {
    note->is_measure_rest = duration.fraction.numerator() == 0;
  } else if (symbol.pitch == nonote) {
    // Python: eprint("WARNING note without pitch", symbol)
  } else {
    int octaves = (clef_octaves_.count(staff) ? clef_octaves_.at(staff) : 0) + shift_octaves_get(staff);
    std::string sounding = transpose_octaves(symbol.pitch, octaves);
    note->pitch = Pitch{sounding.substr(0, 1), sounding.substr(std::min<size_t>(1, sounding.size())), std::nullopt};
    if (symbol.lift == nonote) {
      // Python: eprint("WARNING note with invalid lift", symbol)
    } else if (symbol.lift != empty_token) {
      note->pitch->alter = mapping::lift_to_alter(symbol.lift);
    }
  }
  if (note->is_grace) {
    note->type = mapping::duration_name(duration.kern);
  } else if (duration.fraction.numerator() > 0) {
    note->duration = std::max<int64_t>(1, (duration.fraction * Fraction(division)).to_int());
    note->type = mapping::duration_name(duration.kern == 0 ? 1 : duration.kern);
  } else {
    note->duration = beats_;
    note->type = mapping::duration_name(0);
  }
  note->dots = duration.dots;
  if (duration.actual_notes != duration.normal_notes)
    note->time_modification = std::make_pair(duration.actual_notes, duration.normal_notes);
  auto [slurs, beam] = split_slur_and_beam(symbol.slur);
  if (auto b = mapping::beam(beam); b && note->pitch) note->beam_state = *b;  // 由 convert_beams 補完
  add_articulations(*note, symbol.articulation);
  add_slurs(*note, slurs, staff);
  if (symbol.image_coordinates) {
    auto [x, y] = *symbol.image_coordinates;
    note->image_position = std::make_pair(static_cast<int64_t>(std::nearbyint(x)), static_cast<int64_t>(std::nearbyint(y)));
  }
  return note;
}

void PartBuilder::add_articulations(Note& note, const std::string& articulations) {
  if (starts_with(articulations, "dynamic")) return;
  for (const auto& articulation : split(articulations, '_')) {
    if (articulation.empty()) continue;
    if (articulation == nonote) {
      // Python: eprint("WARNING note without valid articulation", articulations)
      continue;
    }
    auto notation = mapping::articulation(articulation);
    if (!notation) throw std::invalid_argument("Unsupported articulation " + articulation);
    if (notation->container.empty())
      note.direct.push_back(notation->tag);
    else if (notation->container == "articulations")
      note.articulations.push_back(notation->tag);
    else if (articulation == "tremolo")
      note.has_tremolo = true;
    else
      note.ornaments.push_back(Ornament{notation->tag, {}, std::nullopt});
  }
}

void PartBuilder::add_slurs(Note& note, const std::string& slurs, int number) {
  if (slurs == nonote) {
    // Python: eprint("WARNING note without valid articulation", slurs)
    return;
  }
  if (slurs == "_" || slurs.empty()) return;
  std::vector<std::string> types;
  if (slurs == "slurStart")
    types = {"start"};
  else if (slurs == "slurStop")
    types = {"stop"};
  else if (slurs == "slurStart_slurStop")
    types = {"stop", "start"};
  else
    throw std::invalid_argument("Unsupported slur " + slurs);
  for (const auto& t : types) note.slurs.push_back(Slur{t, number});
}

}  // namespace homr::music_xml
