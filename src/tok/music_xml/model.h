// homr C++ 移植：對應 homr/music_xml/model.py（v1.0.0）
// 型別化的 MusicXML 模型。builder 由 token 建立，passes 補完，writer 寫出。
// Item 用 std::variant 包 shared_ptr：passes 會共用並修改同一物件，writer 依物件身分分組（Python id()）。
// 「read」欄位只有 Python 的 reader 會設定，這裡保留只為了 JSON 比對。
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace homr::music_xml {

struct Pitch {
  std::string step;
  std::string octave;
  std::optional<int> alter;  // None 與 0 不同（key() 會區分）

  // Python Pitch.key()
  std::string key() const {
    return step + "|" + (alter ? std::to_string(*alter) : std::string()) + "|" + octave;
  }
  bool operator==(const Pitch& o) const { return step == o.step && octave == o.octave && alter == o.alter; }
};

struct Slur {
  std::string type;
  std::optional<int> number;
  bool operator==(const Slur& o) const { return type == o.type && number == o.number; }
};

// Python: tuple[str, dict[str, str], str | None]
struct Ornament {
  std::string tag;
  std::vector<std::pair<std::string, std::string>> attrib;
  std::optional<std::string> text;
};

struct Note {
  int staff = 1;
  int voice = 1;
  std::optional<Pitch> pitch;  // None：休止符
  bool is_unpitched = false;   // read
  bool is_hidden = false;      // read
  bool has_notations = false;  // read
  bool is_chord = false;
  bool is_grace = false;
  bool is_measure_rest = false;
  std::optional<int64_t> duration;
  std::optional<std::string> type;
  int dots = 0;
  std::optional<std::string> accidental;
  std::optional<std::pair<int, int>> time_modification;
  std::optional<std::string> position;    // 例如 upper2；填滿小節的休止符為 None
  std::optional<std::string> beam_state;  // 模型預測的主 beam 狀態
  std::vector<std::pair<int, std::string>> beams;
  std::optional<std::string> stem;
  bool has_tremolo = false;
  std::vector<std::string> ties;
  std::vector<std::string> tied;  // read
  std::vector<std::string> direct;
  std::vector<std::string> tuplets;
  std::vector<std::string> articulations;
  std::vector<Ornament> ornaments;
  std::vector<Slur> slurs;
  std::optional<std::pair<int64_t, int64_t>> image_position;
  int64_t start = 0;  // 從小節開頭算起的 divisions

  int64_t end() const { return start + duration.value_or(0); }
  bool is_rest() const { return !pitch.has_value(); }
  bool is_second_voice() const {
    const std::string p = position.value_or("");
    return !p.empty() && p.back() == '2';
  }
};

struct Clef {
  int staff = 1;
  std::string sign;
  std::string line;
  int octave_change = 0;
  int64_t time = 0;
  bool after_barline = false;
};

struct Key {
  int fifths = 0;
  std::optional<int> staff;  // None：所有譜表
  int64_t time = 0;
};

struct Time {
  std::string beats;
  std::string beat_type;
  int64_t time = 0;
};

struct MultipleRest {
  int measures = 0;
  int64_t time = 0;
};

struct Dynamics {
  int staff = 1;
  std::vector<std::pair<std::string, std::optional<std::string>>> marks;  // tag 與文字
  int64_t time = 0;
};

struct OctaveShift {
  int staff = 1;
  std::string type;
  std::string placement;
  int64_t time = 0;
  int size = 8;
};

struct Metronome {
  int per_minute = 0;
  int tempo = 0;
  int64_t time = 0;
};

struct NewSystem {
  int64_t time = 0;
};

struct NewPage {
  int64_t time = 0;
};

struct BarStyle {
  std::string style;
};

struct Ending {
  std::string type;
  int number = 0;
};

struct Repeat {
  std::string direction;
};

using BarlineChild = std::variant<BarStyle, Ending, Repeat>;

struct Barline {
  std::string location;
  std::vector<BarlineChild> children;
  int64_t time = 0;
};

using NotePtr = std::shared_ptr<Note>;

using Item = std::variant<NotePtr, std::shared_ptr<Clef>, std::shared_ptr<Key>, std::shared_ptr<Time>,
                          std::shared_ptr<MultipleRest>, std::shared_ptr<Dynamics>, std::shared_ptr<OctaveShift>,
                          std::shared_ptr<Metronome>, std::shared_ptr<NewSystem>, std::shared_ptr<NewPage>,
                          std::shared_ptr<Barline>>;

// isinstance(item, T)：是 T 就回傳指標，否則 nullptr
template <class T>
std::shared_ptr<T> item_as(const Item& item) {
  if (auto p = std::get_if<std::shared_ptr<T>>(&item)) return *p;
  return nullptr;
}

template <class T, class... Args>
Item make_item(Args&&... args) {
  return Item(std::make_shared<T>(T{std::forward<Args>(args)...}));
}

// isinstance(item, m.Attribute)
inline bool is_attribute(const Item& item) {
  return item_as<Clef>(item) || item_as<Key>(item) || item_as<Time>(item) || item_as<MultipleRest>(item);
}

// Note 以外的 item 的 time 欄位
inline int64_t item_time(const Item& item) {
  return std::visit(
      [](const auto& p) -> int64_t {
        using T = typename std::decay_t<decltype(p)>::element_type;
        if constexpr (std::is_same_v<T, Note>)
          return p->start;
        else
          return p->time;
      },
      item);
}

// 物件身分（Python id()）
inline const void* item_identity(const Item& item) {
  return std::visit([](const auto& p) -> const void* { return p.get(); }, item);
}

struct Measure {
  int number = 0;
  std::vector<Item> items;
  bool is_rest_filler = false;      // 多小節休止補出的小節，不做 rebalance
  std::optional<int64_t> divisions;  // read

  std::vector<NotePtr> notes() const {
    std::vector<NotePtr> r;
    for (const auto& item : items)
      if (auto n = item_as<Note>(item)) r.push_back(n);
    return r;
  }
  bool has_notes() const {
    return std::any_of(items.begin(), items.end(), [](const Item& i) { return item_as<Note>(i) != nullptr; });
  }
  // 音符，和弦為一個 list
  std::vector<std::vector<NotePtr>> chords() const {
    std::vector<std::vector<NotePtr>> result;
    for (const auto& note : notes()) {
      if (note->is_chord && !result.empty())
        result.back().push_back(note);
      else
        result.push_back({note});
    }
    return result;
  }
  // 最後一個音符結束的位置
  int64_t end() const {
    int64_t r = 0;
    bool any = false;
    for (const auto& note : notes()) {
      r = any ? std::max(r, note->end()) : note->end();
      any = true;
    }
    return any ? r : 0;
  }
  std::shared_ptr<Barline> barline(const std::string& location) {
    for (const auto& item : items)
      if (auto b = item_as<Barline>(item); b && b->location == location) return b;
    auto b = std::make_shared<Barline>();
    b->location = location;
    items.emplace_back(b);
    return b;
  }
};

using MeasurePtr = std::shared_ptr<Measure>;

struct Part {
  std::string id;
  bool has_two_staves = false;
  std::vector<MeasurePtr> measures;
  int64_t divisions = 0;  // 每個四分音符
};

}  // namespace homr::music_xml
