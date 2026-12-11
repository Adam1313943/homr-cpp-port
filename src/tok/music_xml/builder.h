// homr C++ 移植：對應 homr/music_xml/builder.py（v1.0.0）
// token -> 模型，每種 token 群組一個 handler。
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "tok/fraction.h"
#include "tok/music_xml/model.h"
#include "tok/music_xml/tokens.h"
#include "tok/vocabulary.h"

namespace homr::music_xml {

int get_staff(const EncodedSymbol& symbol);
// voice 編號屬於整個 part：譜表 1 用 1–4、譜表 2 用 5–8
int get_xml_voice(int staff_num, int rhythmic_layer);
// 依群組第一個 symbol 決定 handler
std::string kind_of(const SymbolChord& group);

class PartBuilder {
 public:
  PartBuilder(const std::vector<EncodedSymbol>& voice, Part& part, std::shared_ptr<Metronome> metronome,
              std::optional<TimeSignature> inherited_time);

  std::vector<MeasurePtr> build();

  // 公開以便測試（golden 10a_*_chords／_layout）
  std::vector<SymbolChord> groups;
  int64_t division = 0;
  std::vector<Fraction> nominators;
  Fraction leading_length;
  std::optional<TimeSignature> inherited_time;

 private:
  void close_measure();
  MeasurePtr close_or_reuse_measure();
  void on_notes(const SymbolChord& group);
  void on_multi_rest(const SymbolChord& group);
  void on_measure_rest(const SymbolChord& group);
  void on_newline(size_t index);
  void on_clef(const SymbolChord& group);
  void on_key(const SymbolChord& group);
  void on_time(const SymbolChord& group);
  void on_barline(const SymbolChord& group);
  void on_volta(const SymbolChord& group);
  void on_marking(const SymbolChord& group);
  int64_t divisions(const Fraction& duration, int64_t minimum = 1) const;
  NotePtr measure_rest(int staff) const;
  void mark_whole_measure_rests();
  void add_measure_rests(Measure& measure) const;
  void dynamic(const EncodedSymbol& symbol);
  void octave_shift(const EncodedSymbol& symbol);
  void stop_octave_shifts(Measure& measure);
  std::vector<NotePtr> note_chord(const SymbolChord& chord);
  NotePtr note(const EncodedSymbol& symbol, int layer, bool is_chord, int64_t start);
  static void add_articulations(Note& note, const std::string& articulations);
  static void add_slurs(Note& note, const std::string& slurs, int number);

  int shift_octaves_get(int staff) const;
  void shift_octaves_set(int staff, int octaves);

  Part& part_;
  Fraction nominator_;
  int64_t beats_;
  size_t time_signature_no_ = 0;
  int volta_number_ = 1;
  int last_volta_measure_ = -10;
  std::map<int, int> clef_octaves_;                    // 只查詢
  std::vector<std::pair<int, int>> shift_octaves_;     // dict：依插入順序走訪
  int64_t time_ = 0;
  int rest_measures_ = 0;
  MeasurePtr measure_;
};

}  // namespace homr::music_xml
