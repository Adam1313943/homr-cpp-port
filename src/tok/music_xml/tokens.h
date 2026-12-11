// homr C++ 移植：對應 homr/music_xml/tokens.py（v1.0.0）
// 一個 part 的 token 分成「同時開始」的 symbol 群組（含在小節內的起點），以及由此推得的 division 與小節長度。
#pragma once

#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "tok/fraction.h"
#include "tok/vocabulary.h"

namespace homr::music_xml {

// Python: TimeSignature = tuple[str, str]
using TimeSignature = std::pair<std::string, std::string>;

bool is_timed(const EncodedSymbol& symbol);
bool is_grace(const EncodedSymbol& symbol);
Fraction length(const EncodedSymbol& symbol);  // 以全音符為單位，倚音為 0

class SymbolChord {
 public:
  explicit SymbolChord(std::vector<EncodedSymbol> symbols, Fraction start = Fraction(0))
      : symbols(std::move(symbols)), start(start) {}

  std::string rhythm() const { return symbols.empty() ? std::string() : symbols[0].rhythm; }
  bool is_barline() const;
  bool is_notes() const;
  bool is_multi_rest() const;
  std::vector<EncodedSymbol> timed() const;
  std::vector<SymbolChord> into_positions() const;

  std::vector<EncodedSymbol> symbols;
  Fraction start;  // 從小節開頭算起，以全音符為單位
};

std::vector<SymbolChord> group_into_chords(const std::vector<EncodedSymbol>& voice);
void _set_start_times(std::vector<SymbolChord>& groups);
std::vector<std::vector<EncodedSymbol>> _split_mixed_chord(const std::vector<EncodedSymbol>& symbols);
std::vector<SymbolChord> split_mixed_chords(const std::vector<SymbolChord>& groups);

struct DivisionAndMeasureLengths {
  int64_t division;
  std::vector<Fraction> lengths;  // 每個拍號一個
  Fraction leading_length;
};
DivisionAndMeasureLengths division_and_measure_lengths(const std::vector<SymbolChord>& groups);

std::pair<int, int> time_signature_of(const std::string& rhythm, const Fraction& measure_length);
bool starts_with_time_signature(const std::vector<SymbolChord>& groups);
std::optional<Fraction> time_signature_length(const std::optional<TimeSignature>& time);

// 小工具
Fraction fraction_median(std::vector<Fraction> values);  // np.median（Fraction 精確）
int64_t fraction_round(const Fraction& f);               // round(Fraction)：銀行家捨入

}  // namespace homr::music_xml
