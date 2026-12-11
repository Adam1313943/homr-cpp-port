// homr C++ 移植：對應 homr/staff_parsing_tromr.py
#include "tok/staff_parsing_tromr.h"

namespace homr {

std::vector<EncodedSymbol> filter_tromr_result(const std::vector<EncodedSymbol>& result, bool is_grandstaff) {
  if (is_grandstaff) return result;
  std::vector<EncodedSymbol> out;
  for (const auto& r : result)
    if (is_upper_or_has_no_position(r.position)) out.push_back(r);
  return out;
}

std::vector<EncodedSymbol> predict_best(Staff2Score& inference, const cv::Mat& staff_image, bool is_grandstaff) {
  return filter_tromr_result(inference.predict(staff_image), is_grandstaff);
}

}  // namespace homr
