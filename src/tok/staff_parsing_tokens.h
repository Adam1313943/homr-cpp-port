// homr C++ 移植：homr/staff_parsing.py 中只處理 token 的部分（_measure_rests_like、_clean_up_voice）。
// 影像相關（prepare_staff_image、parse_staffs 的版面邏輯）不在 tok 模組。
#pragma once

#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "tok/vocabulary.h"

namespace homr {

// Python _leading_signs：第一個音符／休止符／小節線之前，rhythm 以 prefixes 之一開頭的符號
// （譜號、調號或拍號），以及連接它們的 chord token。
std::vector<EncodedSymbol> leading_signs(const std::vector<EncodedSymbol>& symbols,
                                         const std::vector<std::string>& prefixes);

// Python _measure_rests_like：系統中被隱藏的 staff，用另一個 staff 的小節線產生每小節一個全休止。
// 1.0.0：開頭先放隱藏 staff 的譜號（clefs，若已知），再放顯示 staff 的調號與拍號。
std::vector<EncodedSymbol> measure_rests_like(const std::vector<EncodedSymbol>& symbols, bool is_grandstaff,
                                              const std::vector<EncodedSymbol>& clefs = {});

// Python _clean_up_voice：restore_unmarked_triplets(remove_duplicated_symbols(symbols))
std::vector<EncodedSymbol> clean_up_voice(const std::vector<EncodedSymbol>& symbols);

// ---- parse_staffs 中與影像無關的版面／voice 組合邏輯（給 pipeline 使用）----
// 一個系統（MultiStaff）的版面：每個 staff 的 is_grandstaff（Python system_repair._layout）
using SystemLayout = std::vector<bool>;

// Python _slots_in_layout
std::optional<std::vector<int>> slots_in_layout(const SystemLayout& row, const SystemLayout& layout);
// Python _assign_parts
std::optional<std::vector<std::vector<int>>> assign_parts(const std::vector<SystemLayout>& staffs);

// parse_staffs 的呼叫計畫
struct VoicePlan {
  struct Call {
    int staff_index;   // 在（可能已 break_apart 的）staffs 中的系統 index
    int voice;         // voice 編號
    int orig_system;   // 原始 MultiStaff index
    int orig_staff;    // 原始 MultiStaff 內的 staff index
  };
  bool broken_apart = false;                 // 版面無法對應時，每個 staff 各自成為一個系統
  std::vector<std::vector<int>> parts;       // 每個系統的 staff 對應到哪些 voice
  int number_of_voices = 0;
  SystemLayout layout;                       // staff 數最多的系統的版面
  std::vector<Call> calls;                   // 依 transformer 呼叫順序（golden 的 NN 編號）
};
VoicePlan plan_voices(const std::vector<SystemLayout>& staffs);

// parse_staffs 的後半：results[(staff_index, voice)] 為 transformer（已過濾）結果，空的不要放入。
// clean_up=false 時不做 clean_up_voice（多頁合併：先把各頁接起來，最後再統一清理）。
std::vector<std::vector<EncodedSymbol>> assemble_voices(
    const VoicePlan& plan, const std::map<std::pair<int, int>, std::vector<EncodedSymbol>>& results,
    bool clean_up = true);

}  // namespace homr
