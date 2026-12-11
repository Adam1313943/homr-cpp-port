// homr C++ 移植：對應 homr/transformer/vocabulary.py（EncodedSymbol、SymbolDuration、詞彙表、
// remove_duplicated_symbols、sort_token_chords 與其輔助函式）。訓練用的隨機函式不移植。
#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tok/fraction.h"

namespace homr {

inline const std::string nonote = ".";
inline const std::string empty_token = "_";  // Python: vocabulary.empty

extern const std::vector<int> VALID_TIME_SIGNATURE_DENOMINATORS;
extern const std::vector<std::string> DYNAMICS;
extern const std::vector<std::string> DYNAMICS_MODIFIER;
// 1.0.0 新增
extern const std::string MULTIREST;                    // "rest_2m"
extern const std::vector<std::string> OCTAVE_CLEFS;    // clef_G2_8vb ...
extern const std::vector<std::string> OCTAVE_SHIFTS;   // octaveShift_8va, octaveShift_8vb
extern const std::string OCTAVE_SHIFT_STOP;            // "octaveShiftStop"
extern const std::vector<std::string> SLURS;
extern const std::vector<std::string> BEAMS;

int octaves_of_clef(const std::string& clef);
int octaves_of_shift(const std::string& shift);
std::string transpose_octaves(const std::string& pitch, int octaves);

// 小工具（Python str 方法）
bool starts_with(const std::string& s, const std::string& prefix);
bool ends_with(const std::string& s, const std::string& suffix);
bool contains(const std::string& s, const std::string& sub);
std::vector<std::string> split(const std::string& s, char sep);           // str.split(sep)
std::string join(const std::string& sep, const std::vector<std::string>& parts);  // sep.join
std::string replace_all(std::string s, const std::string& from, const std::string& to);

// 一個分支的詞彙：token 字串 <-> index
struct TokenDict {
  std::vector<std::string> tokens;                  // index -> token
  std::unordered_map<std::string, int> index;       // token -> index
  size_t size() const { return tokens.size(); }
};

TokenDict build_dict(const std::vector<std::string>& tokens);
TokenDict build_rhythm();
TokenDict build_lift();
TokenDict build_position();
TokenDict build_articulation();
TokenDict build_slur();
TokenDict build_pitch();
// Python split_slur_and_beam：回傳 (slur, beam)
std::pair<std::string, std::string> split_slur_and_beam(const std::string& value);

bool is_lower_position(const std::string& position);
bool is_upper_or_has_no_position(const std::string& position);
bool has_rhythm_symbol_a_position(const std::string& rhythm);
std::vector<std::string> _split_articulations(const std::string& articulation);

struct Vocabulary {
  TokenDict rhythm, lift, articulation, pitch, slur, position;
  Vocabulary();
};
const Vocabulary& vocabulary();  // 共用單例

// Python SymbolDuration
struct SymbolDuration {
  Fraction base_duration;
  int dots = 0;
  int actual_notes = 1;
  int normal_notes = 1;
  Fraction fraction;
  int kern = 0;
  SymbolDuration(Fraction base, int dots, int actual_notes, int normal_notes, int kern);

 private:
  Fraction _to_fraction() const;
};

int prior_power_of_two(int n);
SymbolDuration kern_to_symbol_duration(const std::string& kern);

// Python EncodedSymbol。__eq__／__hash__ 只看六個字串欄位；coordinates／image_coordinates 不參與比較。
struct EncodedSymbol {
  std::string rhythm;
  std::string pitch = nonote;
  std::string lift = nonote;
  std::string articulation = nonote;
  std::string slur = nonote;
  std::string position = nonote;
  // transformer attention 推得的座標（staff 影像座標系）
  std::optional<std::pair<double, double>> coordinates;
  // 映射回使用者輸入影像的座標（由 parse_staff_image 填入；MusicXML 的 imgpos 註解用）
  std::optional<std::pair<double, double>> image_coordinates;

  EncodedSymbol() = default;
  explicit EncodedSymbol(std::string rhythm, std::string pitch = nonote, std::string lift = nonote,
                         std::string articulation = nonote, std::string slur = nonote,
                         std::string position = nonote,
                         std::optional<std::pair<double, double>> coordinates = std::nullopt);

  bool is_control_symbol() const;
  bool is_tuplet() const;
  EncodedSymbol remove_tuplet() const;
  EncodedSymbol change_lift(const std::string& lift) const;
  EncodedSymbol to_upper_position() const;
  bool is_valid() const;
  EncodedSymbol add_articulations(const std::vector<std::string>& articulations) const;
  EncodedSymbol add_slurs(const std::vector<std::string>& slurs) const;
  std::pair<std::vector<std::string>, EncodedSymbol> strip_articulations(
      const std::vector<std::string>& to_be_removed, bool remove_all = false) const;
  std::pair<std::vector<std::string>, EncodedSymbol> strip_slurs(
      const std::vector<std::string>& to_be_removed, bool remove_all = false) const;
  SymbolDuration get_duration() const;
  std::string str() const;  // __str__

  bool operator==(const EncodedSymbol& o) const {
    return rhythm == o.rhythm && pitch == o.pitch && lift == o.lift &&
           articulation == o.articulation && slur == o.slur && position == o.position;
  }
  bool operator!=(const EncodedSymbol& o) const { return !(*this == o); }
};

// Python EncodedSymbol.__lt__：str(self) > str(other)（sorted 之後是字串遞減）
bool encoded_symbol_less(const EncodedSymbol& a, const EncodedSymbol& b);

using Chord = std::vector<EncodedSymbol>;

std::vector<Chord> _remove_redudant_clefs_keys_and_time_signatures(const std::vector<Chord>& chords);
Chord _remove_duplicated_piches(const Chord& chord);
std::vector<Chord> _group_into_chords(const std::vector<EncodedSymbol>& symbols);
std::vector<EncodedSymbol> _flatten_chords(const std::vector<Chord>& chords);
std::vector<std::vector<Chord>> _group_into_measures(const std::vector<Chord>& chords);
std::vector<Chord> _flatten_measures(const std::vector<std::vector<Chord>>& measures);
Fraction _get_duration_of_measure(const std::vector<Chord>& measure);
Fraction _get_typical_duration_of_measures(const std::vector<std::vector<Chord>>& measures);
std::vector<Chord> _remove_tuplets(const std::vector<Chord>& measure);
std::vector<Chord> _fix_over_eager_tuplets(const std::vector<Chord>& chords);
std::vector<Chord> _only_keep_lower_staff_if_there_is_a_clef(const std::vector<Chord>& chords);

std::vector<EncodedSymbol> remove_duplicated_symbols(const std::vector<EncodedSymbol>& symbols,
                                                     bool cleanup_tuplets = true);

std::vector<Chord> sort_token_chords(const std::vector<EncodedSymbol>& symbols,
                                     bool keep_chord_symbol = false);
// 同 sort_token_chords（keep_chord_symbol=false），但回傳每個元素在 symbols 中的 index
// （triplet_restoration 用 id(symbol) 對應 index 的替代）。
std::vector<std::vector<size_t>> sort_token_chord_indices(const std::vector<EncodedSymbol>& symbols);

}  // namespace homr
