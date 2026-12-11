// 【拍譜成聲擴充，homr 原版沒有】大譜表補救。
//
// homr 1.0.0 用 staff_relations 模型判斷相鄰譜表是「分開／同一系統／大譜表」。
// 在部分手機實拍的鋼琴譜（例如 beauty_raw2）上，模型把每一對高音／低音譜表都判成
// 「同一系統但不是大譜表」（大譜表機率 0.00～0.04，而且 certain），結果每行變成兩個獨立聲部。
// 這裡在模型判斷之後，對「同一系統但沒有被選成大譜表」的相鄰譜表，用影像上的幾何證據
// （左側大括號＋小節線貫穿兩行）補判成大譜表。規則與驗證見 PORTING_V1.md §7。
#pragma once

#include <vector>

#include "common/types.h"
#include "geom/model.h"
#include "geom/staff_relations.h"

namespace homr {

// 回傳要額外當成大譜表的 pairs 索引（不含模型已選的、也不會和它們共用譜表）。
// staffs／pairs／probabilities 與 staff_relations::group_staffs 的參數相同；
// predictions 為 make_lines_stronger 之後的結果（大括號偵測要用 symbols 與 staff）。
std::vector<int> rescue_grand_staffs(const InputPredictions& predictions, const std::vector<StaffPtr>& staffs,
                                     const std::vector<staff_relations::Pair>& pairs,
                                     const staff_relations::Probabilities& probabilities);

}  // namespace homr
