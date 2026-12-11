// homr C++ 移植：對齊 numpy / Python 數值行為的小工具。
// - pairwise_sum：numpy add.reduce 對連續 float64 陣列的 pairwise summation（逐位元一致）
// - mean / median / std：np.mean / np.median / np.std
// - argsort_quick：np.argsort 預設 kind='quicksort'（introsort，不穩定），重現相同的同值順序
// - py_round：Python round()（銀行家捨入）；py_floordiv：Python float `//`
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace homr::np {

double pairwise_sum(const double* a, std::size_t n);

inline double sum(const std::vector<double>& v) { return pairwise_sum(v.data(), v.size()); }

// np.mean：sum / n（空陣列回傳 NaN）
double mean(const std::vector<double>& v);

// np.median：偶數個取中間兩數平均（空陣列回傳 NaN）
double median(std::vector<double> v);

// np.std（ddof=0）
double std_dev(const std::vector<double>& v);

// np.diff
std::vector<double> diff(const std::vector<double>& v);

// np.argsort(v)（kind='quicksort'），numpy 的 aquicksort_ 逐行移植
std::vector<long> argsort_quick(const std::vector<double>& v);

}  // namespace homr::np

namespace homr {

// Python round(x)（ndigits=None）：round half to even
inline double py_round(double x) { return std::nearbyint(x); }
inline long py_round_int(double x) { return static_cast<long>(std::nearbyint(x)); }

// Python float 的 a // b
double py_floordiv(double a, double b);

// Python int // int（向下取整）
inline long py_floordiv_int(long a, long b) {
  long q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) q -= 1;
  return q;
}

// numpy 1-D slice 語意：a[start:stop]（含負索引、超界裁切），回傳 [s, e)
inline void np_slice(long start, long stop, long n, long& s, long& e) {
  if (start < 0) start += n;
  if (start < 0) start = 0;
  if (start > n) start = n;
  if (stop < 0) stop += n;
  if (stop < 0) stop = 0;
  if (stop > n) stop = n;
  s = start;
  e = stop < start ? start : stop;
}

}  // namespace homr
