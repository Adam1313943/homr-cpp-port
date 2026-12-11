// homr C++ 移植：對應 homr/transformer/vocabulary.py
#include "tok/vocabulary.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace homr {

const std::vector<int> VALID_TIME_SIGNATURE_DENOMINATORS = {1, 2, 3, 4, 6, 8, 12, 16, 32, 48};
const std::vector<std::string> DYNAMICS = {"pppp", "ppp", "pp",  "p",   "mp",  "mf",
                                           "f",    "ff",  "fff", "sfz", "sffz", "fp",
                                           "sf",   "fz",  "rf",  "rfz", "sfp", "empty"};
const std::vector<std::string> DYNAMICS_MODIFIER = {"piu",     "dolce",    "poco",
                                                    "espress", "subito",   "atempo",
                                                    "leggiero", "pocopiu", "sempre"};

const std::string MULTIREST = "rest_2m";
const std::vector<std::string> OCTAVE_CLEFS = {"clef_G2_8vb", "clef_G2_8va", "clef_F4_8vb", "clef_F4_8va"};
const std::vector<std::string> OCTAVE_SHIFTS = {"octaveShift_8va", "octaveShift_8vb"};
const std::string OCTAVE_SHIFT_STOP = "octaveShiftStop";
const std::vector<std::string> SLURS = {"slurStart_slurStop", "slurStart", "slurStop"};
const std::vector<std::string> BEAMS = {"beamStart", "beamContinue", "beamStop"};

// Python octaves_of_clef
int octaves_of_clef(const std::string& clef) {
  if (ends_with(clef, "_8vb")) return -1;
  if (ends_with(clef, "_8va")) return 1;
  return 0;
}

// Python octaves_of_shift
int octaves_of_shift(const std::string& shift) {
  if (shift == "octaveShift_8va") return 1;
  if (shift == "octaveShift_8vb") return -1;
  return 0;
}

// Python transpose_octaves
std::string transpose_octaves(const std::string& pitch, int octaves) {
  if (octaves == 0 || pitch.size() != 2 || !std::isdigit(static_cast<unsigned char>(pitch[1]))) return pitch;
  return std::string(1, pitch[0]) + std::to_string((pitch[1] - '0') + octaves);
}

// ---------------------------------------------------------------- 字串小工具
bool starts_with(const std::string& s, const std::string& prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}
bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}
bool contains(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t p = s.find(sep, start);
    if (p == std::string::npos) {
      out.push_back(s.substr(start));
      break;
    }
    out.push_back(s.substr(start, p - start));
    start = p + 1;
  }
  return out;
}

std::string join(const std::string& sep, const std::vector<std::string>& parts) {
  std::string r;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i) r += sep;
    r += parts[i];
  }
  return r;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
  if (from.empty()) return s;
  size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

namespace {
bool is_blank(const std::string& s) {
  return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
}
}  // namespace

// ---------------------------------------------------------------- 詞彙表
TokenDict build_dict(const std::vector<std::string>& tokens) {
  TokenDict d;
  for (size_t i = 0; i < tokens.size(); ++i) {
    const auto& t = tokens[i];
    if (d.index.count(t)) throw std::invalid_argument("Duplicated entry for " + t);
    if (is_blank(t)) throw std::invalid_argument("Tokens must not be a whitespace, this makes parsing easier");
    if (std::any_of(t.begin(), t.end(), [](unsigned char c) { return std::isspace(c); }) &&
        (std::isspace(static_cast<unsigned char>(t.front())) ||
         std::isspace(static_cast<unsigned char>(t.back()))))
      throw std::invalid_argument("Tokens must not contain a whitespace, this makes parsing easier");
    if (contains(t, "&")) throw std::invalid_argument("& is reserved as alternatives for chords");
    d.index[t] = static_cast<int>(i);
    d.tokens.push_back(t);
  }
  return d;
}

TokenDict build_rhythm() {
  std::vector<std::string> rhythm = {"PAD", "BOS", "EOS", "chord"};
  for (const char* s : {"barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd",
                        "repeatEndStart", "voltaStart", "voltaStop", "voltaDiscontinue"})
    rhythm.push_back(s);
  for (int c = 3; c < 6; ++c) rhythm.push_back("clef_F" + std::to_string(c));
  for (int c = 1; c < 6; ++c) rhythm.push_back("clef_C" + std::to_string(c));
  for (int c = 1; c < 3; ++c) rhythm.push_back("clef_G" + std::to_string(c));
  rhythm.push_back("clef_TAB5");
  for (int c = -7; c < 8; ++c) rhythm.push_back("keySignature_" + std::to_string(c));
  for (int c : VALID_TIME_SIGNATURE_DENOMINATORS) rhythm.push_back("timeSignature/" + std::to_string(c));
  for (int c = 2; c < 11; ++c) rhythm.push_back("rest_" + std::to_string(c) + "m");
  const int kern_base_durations[] = {0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 128};
  const char* dots[] = {"", ".", ".."};
  const char* grace[] = {"", "G"};
  std::vector<std::string> kern_values;
  for (int d : kern_base_durations)
    for (const char* g : grace)
      for (const char* dot : dots) kern_values.push_back(std::to_string(d) + g + dot);
  const int irregular_durations[] = {7, 11, 13, 18, 20, 21, 22, 24, 26, 28, 30, 34, 36, 40, 48, 56, 96};
  for (const auto& d : kern_values) rhythm.push_back("note_" + d);
  for (int d : irregular_durations) rhythm.push_back("note_" + std::to_string(d));
  for (const auto& d : kern_values) rhythm.push_back("rest_" + d);
  for (int d : irregular_durations) rhythm.push_back("rest_" + std::to_string(d));
  for (const auto& d : DYNAMICS) rhythm.push_back("dynamic_" + d);
  // 1.0.0：八度譜號與八度記號加在尾端（舊 token 的 index 不變）
  for (const auto& c : OCTAVE_CLEFS) rhythm.push_back(c);
  for (const auto& c : OCTAVE_SHIFTS) rhythm.push_back(c);
  rhythm.push_back(OCTAVE_SHIFT_STOP);
  return build_dict(rhythm);
}

TokenDict build_lift() { return build_dict({nonote, empty_token, "#", "##", "N", "b", "bb"}); }

TokenDict build_position() { return build_dict({nonote, "upper", "upper2", "lower", "lower2"}); }

bool is_lower_position(const std::string& position) { return starts_with(position, "lower"); }

bool is_upper_or_has_no_position(const std::string& position) { return !is_lower_position(position); }

std::vector<std::string> _split_articulations(const std::string& articulation) {
  std::vector<std::string> parts;
  for (auto& p : split(articulation, '_'))
    if (!p.empty()) parts.push_back(p);
  std::vector<std::string> result;
  size_t index = 0;
  while (index < parts.size()) {
    if (parts[index] == "dynamic" && index + 1 < parts.size() &&
        std::find(DYNAMICS_MODIFIER.begin(), DYNAMICS_MODIFIER.end(), parts[index + 1]) !=
            DYNAMICS_MODIFIER.end()) {
      result.push_back("dynamic_" + parts[index + 1]);
      index += 2;
    } else {
      result.push_back(parts[index]);
      index += 1;
    }
  }
  return result;
}

TokenDict build_articulation() {
  std::vector<std::string> articulation = {nonote, empty_token};
  const char* lieder[] = {
      "accent",
      "accent_accentStrong",
      "accent_arpeggiate",
      "accent_arpeggiate_fermata",
      "accent_arpeggiate_staccato",
      "accent_arpeggiate_tenuto",
      "accent_breathMark",
      "accent_breathMark_fermata",
      "accent_fermata",
      "accent_fermata_tremolo",
      "accent_staccatissimo",
      "accent_staccato",
      "accent_staccato_tenuto",
      "accent_staccato_tremolo",
      "accent_staccato_trill",
      "accent_tenuto",
      "accent_tremolo",
      "accent_trill",
      "accentStrong",
      "accentStrong_arpeggiate",
      "accentStrong_arpeggiate_fermata",
      "accentStrong_arpeggiate_staccato",
      "accentStrong_arpeggiate_tenuto",
      "accentStrong_breathMark",
      "accentStrong_breathMark_fermata",
      "accentStrong_fermata",
      "accentStrong_fermata_tremolo",
      "accentStrong_staccatissimo",
      "accentStrong_staccato",
      "accentStrong_staccato_tenuto",
      "accentStrong_staccato_tremolo",
      "accentStrong_staccato_trill",
      "accentStrong_tenuto",
      "accentStrong_tremolo",
      "accentStrong_trill",
      "arpeggiate",
      "arpeggiate_breathMark",
      "arpeggiate_fermata",
      "arpeggiate_fermata_staccato",
      "arpeggiate_fermata_tenuto",
      "arpeggiate_staccatissimo",
      "arpeggiate_staccatissimo_staccato",
      "arpeggiate_staccato",
      "arpeggiate_staccato_tenuto",
      "arpeggiate_tenuto",
      "arpeggiate_tremolo",
      "arpeggiate_trill",
      "breathMark",
      "breathMark_fermata",
      "breathMark_fermata_tenuto",
      "breathMark_staccato",
      "breathMark_tenuto",
      "breathMark_tremolo",
      "breathMark_trill",
      "fermata",
      "fermata_staccato",
      "fermata_tenuto",
      "fermata_tremolo",
      "fermata_trill",
      "fermata_turn",
      "mordent",
      "staccatissimo",
      "staccatissimo_staccato",
      "staccatissimo_staccato_tenuto",
      "staccatissimo_staccato_tenuto_trill",
      "staccatissimo_tenuto",
      "staccato",
      "staccato_tenuto",
      "staccato_tremolo",
      "staccato_trill",
      "staccato_turn",
      "tenuto",
      "tenuto_tremolo",
      "tenuto_trill",
      "tremolo",
      "trill",
      "trill_turn",
      "turn",
  };
  for (const char* a : lieder) articulation.push_back(a);
  for (const auto& d : DYNAMICS_MODIFIER) articulation.push_back("dynamic_" + d);
  // 1.0.0：PDMX 與 Lieder 的組合，加在尾端
  for (const char* a : {"accent_accentStrong_tremolo", "accent_arpeggiate_staccatissimo",
                        "accent_fermata_trill", "fermata_mordent_staccato_trill", "fermata_staccatissimo",
                        "mordent_staccato", "mordent_trill"})
    articulation.push_back(a);
  return build_dict(articulation);
}

// Python build_slur：slur 與 beam 共用一個分支，beam 加在尾端
TokenDict build_slur() {
  std::vector<std::string> slur = {nonote, empty_token};
  slur.insert(slur.end(), SLURS.begin(), SLURS.end());
  for (const auto& beam : BEAMS) {
    slur.push_back(beam);
    for (const auto& s : SLURS) slur.push_back(beam + "_" + s);
  }
  return build_dict(slur);
}

// Python split_slur_and_beam
std::pair<std::string, std::string> split_slur_and_beam(const std::string& value) {
  if (value == nonote || value == empty_token) return {value, empty_token};
  std::vector<std::string> beams, slurs;
  for (auto& p : split(value, '_')) {
    if (std::find(BEAMS.begin(), BEAMS.end(), p) != BEAMS.end())
      beams.push_back(p);
    else
      slurs.push_back(p);
  }
  std::string s = join("_", slurs);
  return {s.empty() ? empty_token : s, beams.empty() ? empty_token : beams[0]};
}

TokenDict build_pitch() {
  std::vector<std::string> pitch = {nonote, empty_token};
  const char* note_names[] = {"C", "D", "E", "F", "G", "A", "B"};
  std::vector<std::string> all;
  for (int octave = 0; octave < 10; ++octave)
    for (const char* n : note_names) all.push_back(std::string(n) + std::to_string(octave));
  pitch.insert(pitch.end(), all.rbegin(), all.rend());
  return build_dict(pitch);
}

bool has_rhythm_symbol_a_position(const std::string& rhythm) {
  return starts_with(rhythm, "note") || starts_with(rhythm, "rest") || starts_with(rhythm, "clef") ||
         starts_with(rhythm, "dynamic") || starts_with(rhythm, "octaveShift");
}

Vocabulary::Vocabulary()
    : rhythm(build_rhythm()),
      lift(build_lift()),
      articulation(build_articulation()),
      pitch(build_pitch()),
      slur(build_slur()),
      position(build_position()) {}

const Vocabulary& vocabulary() {
  static const Vocabulary v;
  return v;
}

// ---------------------------------------------------------------- SymbolDuration
SymbolDuration::SymbolDuration(Fraction base, int dots_, int actual, int normal, int kern_)
    : base_duration(base), dots(dots_), kern(kern_) {
  Fraction action_normal(actual, normal);
  actual_notes = static_cast<int>(action_normal.numerator());
  normal_notes = static_cast<int>(action_normal.denominator());
  fraction = _to_fraction();
}

Fraction SymbolDuration::_to_fraction() const {
  Fraction dur = base_duration;
  Fraction add = dur / Fraction(2);
  for (int i = 0; i < dots; ++i) {
    dur += add;
    add /= Fraction(2);
  }
  if (actual_notes != normal_notes) dur *= Fraction(normal_notes, actual_notes);
  return dur;
}

int prior_power_of_two(int n) {
  if (n < 1) return 1;
  int bits = 0;
  while ((n >> bits) > 1) ++bits;
  return 1 << bits;
}

SymbolDuration kern_to_symbol_duration(const std::string& kern) {
  if (ends_with(kern, "m")) return SymbolDuration(Fraction(1), 0, 1, 1, 4);
  size_t i = 0;
  while (i < kern.size() && std::isdigit(static_cast<unsigned char>(kern[i]))) ++i;
  std::string base_str = kern.substr(0, i);
  std::string rest = kern.substr(i);
  int base = base_str.empty() ? 4 : std::stoi(base_str);
  int dots = static_cast<int>(std::count(rest.begin(), rest.end(), '.'));
  if (contains(kern, "G")) return SymbolDuration(Fraction(0), dots, 1, 1, base);
  if (base == 0) return SymbolDuration(Fraction(1), dots, 1, 1, base);
  if ((base & (base - 1)) == 0) return SymbolDuration(Fraction(1, base), dots, 1, 1, base);
  int normal_notes = prior_power_of_two(base);
  return SymbolDuration(Fraction(1, normal_notes), dots, base, normal_notes, normal_notes);
}

// ---------------------------------------------------------------- EncodedSymbol
EncodedSymbol::EncodedSymbol(std::string r, std::string p, std::string l, std::string a, std::string s,
                             std::string pos, std::optional<std::pair<double, double>> c)
    : rhythm(std::move(r)),
      pitch(std::move(p)),
      lift(std::move(l)),
      articulation(std::move(a)),
      slur(std::move(s)),
      position(std::move(pos)),
      coordinates(c) {}

bool EncodedSymbol::is_control_symbol() const {
  return rhythm == "BOS" || rhythm == "EOS" || rhythm == "PAD";
}

bool EncodedSymbol::is_tuplet() const { return remove_tuplet().rhythm != rhythm; }

EncodedSymbol EncodedSymbol::remove_tuplet() const {
  // re.match(r"(note|rest)_(\d+)(.*)", rhythm)
  std::string kind;
  if (starts_with(rhythm, "note_"))
    kind = "note";
  else if (starts_with(rhythm, "rest_"))
    kind = "rest";
  else
    return *this;
  size_t i = 5;
  while (i < rhythm.size() && std::isdigit(static_cast<unsigned char>(rhythm[i]))) ++i;
  if (i == 5) return *this;
  long long duration = std::stoll(rhythm.substr(5, i - 5));
  std::string tail = rhythm.substr(i);
  // 1.0.0：多小節休止（例如 rest_5m）的數字是小節數，不是三連音
  if (tail == "m") return *this;
  if (duration % 3 == 0)
    duration = duration / 3 * 2;
  else if (duration % 5 == 0)
    duration = duration / 5 * 4;
  else if (duration % 7 == 0)
    duration = duration / 7 * 4;
  else
    return *this;
  EncodedSymbol result = *this;
  result.rhythm = kind + "_" + std::to_string(duration) + tail;
  return result;
}

EncodedSymbol EncodedSymbol::change_lift(const std::string& l) const {
  EncodedSymbol result = *this;
  result.lift = l;
  return result;
}

EncodedSymbol EncodedSymbol::to_upper_position() const {
  if (is_upper_or_has_no_position(position)) return *this;
  EncodedSymbol result = *this;
  result.position = replace_all(position, "lower", "upper");
  return result;
}

bool EncodedSymbol::is_valid() const {
  bool has_position = has_rhythm_symbol_a_position(rhythm);
  for (const auto* s : {&lift, &articulation, &pitch, &slur, &position})
    if ((*s != nonote) != has_position) return false;
  return true;
}

EncodedSymbol EncodedSymbol::add_articulations(const std::vector<std::string>& articulations) const {
  std::vector<std::string> all = articulations;
  for (auto& a : _split_articulations(articulation)) all.push_back(a);
  std::sort(all.begin(), all.end());
  EncodedSymbol result = *this;
  result.articulation = join("_", all);
  return result;
}

EncodedSymbol EncodedSymbol::add_slurs(const std::vector<std::string>& slurs) const {
  std::vector<std::string> all = slurs;
  for (auto& a : split(slur, '_'))
    if (!a.empty()) all.push_back(a);
  std::sort(all.begin(), all.end());
  EncodedSymbol result = *this;
  result.slur = join("_", all);
  return result;
}

std::pair<std::vector<std::string>, EncodedSymbol> EncodedSymbol::strip_articulations(
    const std::vector<std::string>& to_be_removed, bool remove_all) const {
  if (articulation == nonote && !has_rhythm_symbol_a_position(rhythm)) return {{}, *this};
  std::vector<std::string> stripped, remaining;
  for (auto& a : _split_articulations(articulation)) {
    if (remove_all || std::find(to_be_removed.begin(), to_be_removed.end(), a) != to_be_removed.end())
      stripped.push_back(a);
    else
      remaining.push_back(a);
  }
  EncodedSymbol result = *this;
  result.articulation = remaining.empty() ? empty_token : join("_", remaining);
  return {stripped, result};
}

std::pair<std::vector<std::string>, EncodedSymbol> EncodedSymbol::strip_slurs(
    const std::vector<std::string>& to_be_removed, bool remove_all) const {
  if (slur == nonote && !has_rhythm_symbol_a_position(rhythm)) return {{}, *this};
  std::vector<std::string> stripped, remaining;
  for (auto& s : split(slur, '_')) {
    if (s.empty()) continue;
    if (remove_all || std::find(to_be_removed.begin(), to_be_removed.end(), s) != to_be_removed.end())
      stripped.push_back(s);
    else
      remaining.push_back(s);
  }
  EncodedSymbol result = *this;
  result.slur = remaining.empty() ? empty_token : join("_", remaining);
  return {stripped, result};
}

SymbolDuration EncodedSymbol::get_duration() const {
  if (!(starts_with(rhythm, "note") || starts_with(rhythm, "rest"))) {
    // Python: eprint("Warning, invalid symbol in group: ...")
    return SymbolDuration(Fraction(0), 0, 1, 1, 1);
  }
  auto parts = split(rhythm, '_');
  if (parts.size() < 2) throw std::out_of_range("get_duration: no kern in " + rhythm);
  return kern_to_symbol_duration(parts[1]);
}

std::string EncodedSymbol::str() const {
  return rhythm + " " + pitch + " " + lift + " " + articulation + " " + slur + " " + position;
}

bool encoded_symbol_less(const EncodedSymbol& a, const EncodedSymbol& b) { return a.str() > b.str(); }

// ---------------------------------------------------------------- token 後處理
std::vector<Chord> _remove_redudant_clefs_keys_and_time_signatures(const std::vector<Chord>& chords) {
  std::string clef_upper, clef_lower, key, time;
  std::vector<Chord> result_chords;
  for (const auto& chord : chords) {
    Chord result;
    for (const auto& symbol : chord) {
      if (starts_with(symbol.rhythm, "clef")) {
        if (is_upper_or_has_no_position(symbol.position)) {
          if (symbol.rhythm != clef_upper) {
            clef_upper = symbol.rhythm;
            result.push_back(symbol);
          }
        } else if (symbol.rhythm != clef_lower) {
          clef_lower = symbol.rhythm;
          result.push_back(symbol);
        }
      } else if (starts_with(symbol.rhythm, "keySignature")) {
        if (symbol.rhythm != key) {
          key = symbol.rhythm;
          result.push_back(symbol);
        }
      } else if (starts_with(symbol.rhythm, "timeSignature")) {
        if (symbol.rhythm != time) {
          time = symbol.rhythm;
          result.push_back(symbol);
        }
      } else {
        result.push_back(symbol);
      }
    }
    result_chords.push_back(std::move(result));
  }
  return result_chords;
}

Chord _remove_duplicated_piches(const Chord& chord) {
  if (chord.size() <= 1 || !(starts_with(chord[0].rhythm, "note") || starts_with(chord[0].rhythm, "rest")))
    return chord;
  // Python 版在重複時寫入 by_pitch[symbol.pitch]（而非 key），該項永遠不會被輸出，
  // 因此實際效果是「每個 pitch+position 保留第一次出現的 symbol」。
  std::unordered_map<std::string, size_t> by_pitch;
  std::vector<size_t> order_of_appearance;
  for (size_t i = 0; i < chord.size(); ++i) {
    const auto& symbol = chord[i];
    std::string key = symbol.pitch + " " + symbol.position;
    if (!by_pitch.count(key)) {
      by_pitch[key] = i;
      order_of_appearance.push_back(i);
    }
  }
  Chord result;
  for (size_t i : order_of_appearance) result.push_back(chord[i]);
  return result;
}

std::vector<Chord> _group_into_chords(const std::vector<EncodedSymbol>& symbols) {
  std::vector<Chord> chords;
  bool is_in_chord = false;
  for (const auto& symbol : symbols) {
    if (symbol.rhythm == "chord") {
      is_in_chord = true;
    } else if (is_in_chord && !chords.empty()) {
      chords.back().push_back(symbol);
      is_in_chord = false;
    } else {
      chords.push_back({symbol});
    }
  }
  return chords;
}

std::vector<EncodedSymbol> _flatten_chords(const std::vector<Chord>& chords) {
  std::vector<EncodedSymbol> result;
  for (const auto& chord : chords) {
    bool is_in_chord = false;
    for (const auto& symbol : chord) {
      if (is_in_chord) result.emplace_back("chord");
      result.push_back(symbol);
      is_in_chord = true;
    }
  }
  return result;
}

std::vector<std::vector<Chord>> _group_into_measures(const std::vector<Chord>& chords) {
  std::vector<std::vector<Chord>> measures;
  std::vector<Chord> current_measure;
  for (const auto& chord : chords) {
    current_measure.push_back(chord);
    if (!chord.empty() && (contains(chord[0].rhythm, "barline") || contains(chord[0].rhythm, "repeat"))) {
      measures.push_back(std::move(current_measure));
      current_measure.clear();
    }
  }
  if (!current_measure.empty()) measures.push_back(std::move(current_measure));
  return measures;
}

std::vector<Chord> _flatten_measures(const std::vector<std::vector<Chord>>& measures) {
  std::vector<Chord> r;
  for (const auto& m : measures)
    for (const auto& c : m) r.push_back(c);
  return r;
}

Fraction _get_duration_of_measure(const std::vector<Chord>& measure) {
  Fraction total(0);
  for (const auto& chord : measure) {
    Fraction duration(0);
    for (const auto& symbol : chord) {
      if (starts_with(symbol.rhythm, "note") || starts_with(symbol.rhythm, "rest")) {
        Fraction f = symbol.get_duration().fraction;
        if (f > Fraction(0) && (f < duration || duration == Fraction(0))) duration = f;
      }
    }
    total += duration;
  }
  return total;
}

Fraction _get_typical_duration_of_measures(const std::vector<std::vector<Chord>>& measures) {
  std::vector<Fraction> durations;
  for (const auto& m : measures) durations.push_back(_get_duration_of_measure(m));
  if (durations.empty()) return Fraction(0);
  std::stable_sort(durations.begin(), durations.end());
  return durations[durations.size() / 2];
}

std::vector<Chord> _remove_tuplets(const std::vector<Chord>& measure) {
  std::vector<Chord> r;
  for (const auto& chord : measure) {
    Chord c;
    for (const auto& s : chord) c.push_back(s.remove_tuplet());
    r.push_back(std::move(c));
  }
  return r;
}

std::vector<Chord> _fix_over_eager_tuplets(const std::vector<Chord>& chords) {
  auto measures = _group_into_measures(chords);
  Fraction mean = _get_typical_duration_of_measures(measures);
  std::vector<std::vector<Chord>> result;
  for (const auto& measure : measures) {
    if (_get_duration_of_measure(measure) < mean)
      result.push_back(_remove_tuplets(measure));  // Python: eprint("Removing tuplets from measure #", i+1)
    else
      result.push_back(measure);
  }
  return _flatten_measures(result);
}

std::vector<Chord> _only_keep_lower_staff_if_there_is_a_clef(const std::vector<Chord>& chords) {
  bool has_lower_clef = false;
  long line_start = 0;
  std::vector<Chord> all_results;
  for (size_t i = 0; i < chords.size(); ++i) {
    const auto& chord = chords[i];
    if (std::any_of(chord.begin(), chord.end(), [](const EncodedSymbol& s) { return s.rhythm == "newline"; })) {
      has_lower_clef = false;
      line_start = static_cast<long>(i) + 1;
    }
    Chord result;
    for (const auto& symbol : chord) {
      if (has_lower_clef) {
        result.push_back(symbol);
      } else if (static_cast<long>(i) - line_start < 5 && starts_with(symbol.rhythm, "clef") &&
                 is_lower_position(symbol.position)) {
        has_lower_clef = true;
        result.push_back(symbol);
      } else {
        result.push_back(symbol.to_upper_position());
      }
    }
    all_results.push_back(std::move(result));
  }
  return all_results;
}

std::vector<EncodedSymbol> remove_duplicated_symbols(const std::vector<EncodedSymbol>& symbols,
                                                     bool cleanup_tuplets) {
  auto chords = _group_into_chords(symbols);
  if (cleanup_tuplets) {
    chords = _fix_over_eager_tuplets(chords);
    chords = _only_keep_lower_staff_if_there_is_a_clef(chords);
  }
  for (auto& c : chords) c = _remove_duplicated_piches(c);
  chords = _remove_redudant_clefs_keys_and_time_signatures(chords);
  return _flatten_chords(chords);
}

std::vector<std::vector<size_t>> sort_token_chord_indices(const std::vector<EncodedSymbol>& symbols) {
  std::vector<std::vector<size_t>> chords;
  bool is_in_chord = false;
  for (size_t i = 0; i < symbols.size(); ++i) {
    if (symbols[i].rhythm == "chord") {
      is_in_chord = true;
    } else if (is_in_chord && !chords.empty()) {
      chords.back().push_back(i);
      is_in_chord = false;
    } else {
      chords.push_back({i});
    }
  }
  for (auto& c : chords)
    std::stable_sort(c.begin(), c.end(),
                     [&](size_t a, size_t b) { return encoded_symbol_less(symbols[a], symbols[b]); });
  return chords;
}

std::vector<Chord> sort_token_chords(const std::vector<EncodedSymbol>& symbols, bool keep_chord_symbol) {
  std::vector<Chord> chords;
  bool is_in_chord = false;
  for (const auto& symbol : symbols) {
    if (symbol.rhythm == "chord") {
      is_in_chord = true;
    } else if (is_in_chord && !chords.empty()) {
      if (keep_chord_symbol) chords.back().emplace_back("chord");
      chords.back().push_back(symbol);
      is_in_chord = false;
    } else {
      chords.push_back({symbol});
    }
  }
  for (auto& c : chords) std::stable_sort(c.begin(), c.end(), encoded_symbol_less);
  return chords;
}

}  // namespace homr
