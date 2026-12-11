// homr C++ 移植：對應 homr/triplet_restoration.py（還原未標記 "3" 的三連音）。
#pragma once

#include <vector>

#include "tok/vocabulary.h"

namespace homr {

// 一個 voice（整頁）的 symbols，回傳把被讀成普通音符的三連音還原後的結果。
std::vector<EncodedSymbol> restore_unmarked_triplets(const std::vector<EncodedSymbol>& symbols);

}  // namespace homr
