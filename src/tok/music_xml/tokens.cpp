// homr C++ 移植：對應 homr/music_xml/tokens.py（v1.0.0）
#include "tok/music_xml/tokens.h"

#include <algorithm>
#include <cctype>
#include <numeric>
#include <stdexcept>

namespace homr::music_xml {

namespace {

// Python int(str)：允許前後空白與正負號；失敗回傳 nullopt（ValueError）
std::optional<int64_t> parse_python_int(const std::string& text) {
  size_t b = 0, e = text.size();
  while (b < e && std::isspace(static_cast<unsigned char>(text[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(text[e - 1]))) --e;
  std::string s = text.substr(b, e - b);
  size_t i = 0;
  if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
  if (i == s.size()) return std::nullopt;
  for (size_t k = i; k < s.size(); ++k)
    if (!std::isdigit(static_cast<unsigned char>(s[k]))) return std::nullopt;
  try {
    return std::stoll(s);
  } catch (...) {
    return std::nullopt;
  }
}

int parse_int_or_throw(const std::string& text) {
  auto v = parse_python_int(text);
  if (!v) throw std::invalid_argument("invalid literal for int(): '" + text + "'");
  return static_cast<int>(*v);
}

}  // namespace

bool is_timed(const EncodedSymbol& symbol) {
  return starts_with(symbol.rhythm, "note") || starts_with(symbol.rhythm, "rest");
}

bool is_grace(const EncodedSymbol& symbol) { return contains(symbol.rhythm, "G"); }

Fraction length(const EncodedSymbol& symbol) { return symbol.get_duration().fraction; }

bool SymbolChord::is_barline() const {
  const std::string r = rhythm();
  return contains(r, "barline") || contains(r, "repeat");
}

bool SymbolChord::is_notes() const { return !symbols.empty() && is_timed(symbols[0]) && !is_multi_rest(); }

bool SymbolChord::is_multi_rest() const {
  const std::string r = rhythm();
  return symbols.size() == 1 && starts_with(r, "rest") && ends_with(r, "m");
}

std::vector<EncodedSymbol> SymbolChord::timed() const {
  std::vector<EncodedSymbol> r;
  for (const auto& s : symbols)
    if (is_timed(s) && length(s) > Fraction(0)) r.push_back(s);
  return r;
}

std::vector<SymbolChord> SymbolChord::into_positions() const {
  // defaultdict(list)：依插入順序
  std::vector<std::pair<std::string, std::vector<EncodedSymbol>>> buckets;
  for (const auto& symbol : symbols) {
    auto it = std::find_if(buckets.begin(), buckets.end(), [&](const auto& b) { return b.first == symbol.position; });
    if (it == buckets.end())
      buckets.emplace_back(symbol.position, std::vector<EncodedSymbol>{symbol});
    else
      it->second.push_back(symbol);
  }
  std::vector<SymbolChord> chords;
  for (auto& [_, s] : buckets) chords.emplace_back(s, start);
  // 只有休止符的聲部放前面（key = not all rests，False 在前；穩定排序）
  auto key = [](const SymbolChord& chord) {
    return !std::all_of(chord.symbols.begin(), chord.symbols.end(),
                        [](const EncodedSymbol& s) { return starts_with(s.rhythm, "rest"); });
  };
  std::stable_sort(chords.begin(), chords.end(),
                   [&](const SymbolChord& a, const SymbolChord& b) { return key(a) < key(b); });
  return chords;
}

std::vector<SymbolChord> group_into_chords(const std::vector<EncodedSymbol>& voice) {
  std::vector<SymbolChord> initial;
  for (auto& s : sort_token_chords(voice)) initial.emplace_back(std::move(s));
  auto groups = split_mixed_chords(initial);
  _set_start_times(groups);
  return groups;
}

void _set_start_times(std::vector<SymbolChord>& groups) {
  Fraction time(0);
  std::vector<Fraction> sounding;
  std::vector<std::pair<std::string, Fraction>> voice_free;  // 只做查詢與覆寫
  auto voice_free_get = [&](const std::string& position) {
    for (const auto& [p, f] : voice_free)
      if (p == position) return f;
    return Fraction(0);
  };
  auto voice_free_set = [&](const std::string& position, const Fraction& value) {
    for (auto& [p, f] : voice_free)
      if (p == position) {
        f = value;
        return;
      }
    voice_free.emplace_back(position, value);
  };
  auto drop_ended = [&]() {
    std::vector<Fraction> kept;
    for (const auto& end : sounding)
      if (end > time) kept.push_back(end);
    sounding = std::move(kept);
  };
  for (auto& group : groups) {
    if (group.is_barline()) {
      group.start = time;
      time = Fraction(0);
      sounding.clear();
      voice_free.clear();
      continue;
    }
    std::vector<EncodedSymbol> timed = group.is_notes() ? group.timed() : std::vector<EncodedSymbol>{};
    Fraction free(0);
    bool any = false;
    for (const auto& s : timed) {
      Fraction f = voice_free_get(s.position);
      if (!any || f > free) free = f;
      any = true;
    }
    time = std::max(time, free);
    drop_ended();
    group.start = time;
    if (timed.empty()) continue;
    // 同一 position 可有不同長度的音符，最短的決定何時空出來
    std::vector<EncodedSymbol> by_length = timed;
    std::stable_sort(by_length.begin(), by_length.end(),
                     [](const EncodedSymbol& a, const EncodedSymbol& b) { return length(a) > length(b); });
    for (const auto& symbol : by_length) voice_free_set(symbol.position, time + length(symbol));
    for (const auto& s : timed) sounding.push_back(time + length(s));
    time = *std::min_element(sounding.begin(), sounding.end());
    drop_ended();
  }
}

std::vector<std::vector<EncodedSymbol>> _split_mixed_chord(const std::vector<EncodedSymbol>& symbols) {
  static const std::vector<std::string> BEFORE_NOTES_ORDER = {"clef", "keySignature", "timeSignature"};
  std::vector<EncodedSymbol> notes;
  for (const auto& s : symbols)
    if (is_timed(s)) notes.push_back(s);
  if (notes.empty() || notes.size() == symbols.size()) return {symbols};
  std::vector<EncodedSymbol> others;
  for (const auto& s : symbols)
    if (!is_timed(s)) others.push_back(s);
  std::vector<EncodedSymbol> after;
  for (const auto& s : others)
    if (contains(s.rhythm, "barline") || contains(s.rhythm, "repeat")) after.push_back(s);
  // defaultdict(list)：依插入順序
  std::vector<std::pair<std::string, std::vector<EncodedSymbol>>> before;
  for (const auto& s : others) {
    if (std::find(after.begin(), after.end(), s) != after.end()) continue;  // EncodedSymbol.__eq__
    std::string kind = split(split(s.rhythm, '_')[0], '/')[0];
    auto it = std::find_if(before.begin(), before.end(), [&](const auto& b) { return b.first == kind; });
    if (it == before.end())
      before.emplace_back(kind, std::vector<EncodedSymbol>{s});
    else
      it->second.push_back(s);
  }
  auto rank = [&](const std::string& kind) {
    auto it = std::find(BEFORE_NOTES_ORDER.begin(), BEFORE_NOTES_ORDER.end(), kind);
    return static_cast<int>(it - BEFORE_NOTES_ORDER.begin());  // 找不到 = len(rank)
  };
  std::stable_sort(before.begin(), before.end(),
                   [&](const auto& a, const auto& b) { return rank(a.first) < rank(b.first); });
  std::vector<std::vector<EncodedSymbol>> result;
  for (auto& [_, s] : before) result.push_back(s);
  result.push_back(notes);
  for (const auto& s : after) result.push_back({s});
  return result;
}

std::vector<SymbolChord> split_mixed_chords(const std::vector<SymbolChord>& groups) {
  std::vector<SymbolChord> result;
  bool split_barline = false;
  for (const auto& group : groups) {
    auto parts = _split_mixed_chord(group.symbols);
    if (split_barline && group.is_barline() && parts.size() == 1) {
      // 前一個和弦拆出的小節線與這個是同一條：留一條，反覆記號或雙小節線優先於普通小節線
      if (group.rhythm() == "barline" && result.back().rhythm() != "barline") {
        split_barline = false;
        continue;
      }
      result.pop_back();
    }
    for (auto& part : parts) result.emplace_back(part);
    split_barline = parts.size() > 1 && result.back().is_barline();
  }
  return result;
}

Fraction fraction_median(std::vector<Fraction> values) {
  if (values.empty()) throw std::invalid_argument("median of empty list");
  std::sort(values.begin(), values.end());
  size_t n = values.size();
  if (n % 2 == 1) return values[n / 2];
  return (values[n / 2 - 1] + values[n / 2]) / Fraction(2);
}

int64_t fraction_round(const Fraction& f) {
  // Python Fraction.__round__()：floor、餘數比較，平手取偶數
  int64_t num = f.numerator(), den = f.denominator();
  int64_t floor = num / den;
  int64_t rem = num % den;
  if (rem < 0) {
    floor -= 1;
    rem += den;
  }
  // 比較 rem/den 與 1/2
  if (2 * rem < den) return floor;
  if (2 * rem > den) return floor + 1;
  return (floor % 2 == 0) ? floor : floor + 1;
}

DivisionAndMeasureLengths division_and_measure_lengths(const std::vector<SymbolChord>& groups) {
  std::vector<Fraction> lengths = {Fraction(1, 4)};
  for (const auto& g : groups)
    if (g.is_notes())
      for (const auto& s : g.timed()) lengths.push_back(length(s));
  int64_t division = 1;
  for (const auto& d : lengths) division = std::lcm(division, d.denominator());

  std::vector<std::vector<Fraction>> segments(1);
  std::vector<Fraction> leading;
  bool has_time_signature = false;
  Fraction end(0);
  for (const auto& group : groups) {
    if (starts_with(group.rhythm(), "timeSignature")) {
      if (end > Fraction(0)) {
        segments.back().push_back(end);
        end = Fraction(0);
      }
      if (has_time_signature)
        segments.emplace_back();
      else
        leading = segments[0];
      has_time_signature = true;
    } else if (group.is_barline()) {
      if (end > Fraction(0)) segments.back().push_back(end);
      end = Fraction(0);
    } else if (group.is_notes()) {
      for (const auto& s : group.timed()) end = std::max(end, group.start + length(s));
    }
  }
  if (end > Fraction(0)) segments.back().push_back(end);
  std::vector<Fraction> all_measures;
  for (const auto& segment : segments) all_measures.insert(all_measures.end(), segment.begin(), segment.end());
  if (all_measures.empty())
    return {division, std::vector<Fraction>(segments.size(), Fraction(1)), Fraction(1)};
  // 拍號之後沒有小節（例如行末的預告拍號）時，用下一個拍號的小節長度
  std::vector<Fraction> result;
  Fraction following = fraction_median(all_measures);
  for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
    if (!it->empty()) following = fraction_median(*it);
    result.push_back(following);
  }
  std::reverse(result.begin(), result.end());
  Fraction leading_length = !leading.empty() ? fraction_median(leading) : result[0];
  return {division, result, leading_length};
}

std::pair<int, int> time_signature_of(const std::string& rhythm, const Fraction& measure_length) {
  std::string rest = starts_with(rhythm, "timeSignature") ? rhythm.substr(std::string("timeSignature").size()) : rhythm;
  auto parts = split(rest, '/');
  if (parts.size() != 2) throw std::invalid_argument("time signature without one '/': " + rhythm);
  const std::string& numerator = parts[0];
  int denominator = parse_int_or_throw(parts[1]);
  if (!numerator.empty()) return {parse_int_or_throw(numerator), denominator};
  for (int candidate : {denominator, 2 * denominator, 4 * denominator}) {
    Fraction beats = measure_length * Fraction(candidate);
    if (beats.denominator() == 1 && candidate <= 16)
      return {static_cast<int>(std::max<int64_t>(beats.to_int(), 1)), candidate};
  }
  // 不尋常的長度，大概是估錯了
  return {static_cast<int>(std::max<int64_t>(fraction_round(measure_length * Fraction(denominator)), 1)),
          denominator};
}

bool starts_with_time_signature(const std::vector<SymbolChord>& groups) {
  for (const auto& group : groups) {
    const std::string r = group.rhythm();
    if (starts_with(r, "timeSignature")) return true;
    if (starts_with(r, "note") || starts_with(r, "rest") || starts_with(r, "measureRest") || group.is_barline())
      return false;
  }
  return false;
}

std::optional<Fraction> time_signature_length(const std::optional<TimeSignature>& time) {
  if (!time) return std::nullopt;
  auto a = parse_python_int(time->first);
  auto b = parse_python_int(time->second);
  if (!a || !b || *b == 0) return std::nullopt;
  Fraction result(*a, *b);
  if (result > Fraction(0)) return result;
  return std::nullopt;
}

}  // namespace homr::music_xml
