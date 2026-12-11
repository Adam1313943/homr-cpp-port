// homr C++ 移植：對應 homr/staff_parsing_tromr.py
#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "tok/staff2score.h"
#include "tok/vocabulary.h"

namespace homr {

// predict_best 的過濾部分：非 grandstaff 時只留 is_upper_or_has_no_position 的 symbol。
std::vector<EncodedSymbol> filter_tromr_result(const std::vector<EncodedSymbol>& result, bool is_grandstaff);

// Python predict_best / parse_staff_tromr（staff 只用到 is_grandstaff）
std::vector<EncodedSymbol> predict_best(Staff2Score& inference, const cv::Mat& staff_image, bool is_grandstaff);

}  // namespace homr
