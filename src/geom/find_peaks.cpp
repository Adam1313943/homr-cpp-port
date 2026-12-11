#include "geom/find_peaks.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "geom/np_utils.h"

namespace homr {

std::vector<long> find_peaks(const std::vector<double>& x, std::optional<double> height,
                             std::optional<double> distance, std::optional<double> prominence) {
  const long n = static_cast<long>(x.size());
  if (n < 3) return {};

  std::vector<long> peaks;
  long i = 1;
  while (i < n - 1) {
    if (x[i] > x[i - 1]) {
      long j = i;
      while (j < n - 1 && x[j] == x[j + 1]) j += 1;
      if (j < n - 1 && x[j] > x[j + 1]) {
        peaks.push_back((i + j) / 2);
        i = j + 1;
      } else {
        i = j + 1;
      }
    } else if (x[i] == x[i - 1]) {
      long j = i;
      while (j < n - 1 && x[j] == x[j + 1]) j += 1;
      if (j < n - 1 && x[j] > x[j + 1]) {
        peaks.push_back((i + j) / 2);
      }
      i = j + 1;
    } else {
      i += 1;
    }
  }
  if (peaks.empty()) return {};

  if (height) {
    std::vector<long> f;
    for (long p : peaks)
      if (x[p] >= *height) f.push_back(p);
    peaks = f;
  }
  if (peaks.empty()) return {};

  if (prominence) {
    std::vector<long> valid;
    for (long peak : peaks) {
      double left_min = x[peak];
      for (long k = peak - 1; k >= 0; k--) {
        if (x[k] > x[peak]) break;
        left_min = std::min(left_min, x[k]);
      }
      double right_min = x[peak];
      for (long k = peak + 1; k < n; k++) {
        if (x[k] > x[peak]) break;
        right_min = std::min(right_min, x[k]);
      }
      double peak_prominence = x[peak] - std::max(left_min, right_min);
      if (peak_prominence >= *prominence) valid.push_back(peak);
    }
    peaks = valid;
  }
  if (peaks.empty()) return {};

  if (distance && peaks.size() > 1) {
    std::vector<double> heights;
    for (long p : peaks) heights.push_back(x[p]);
    std::vector<long> sorted_indices = np::argsort_quick(heights);
    std::reverse(sorted_indices.begin(), sorted_indices.end());
    std::vector<long> keep;
    for (long si : sorted_indices) {
      long peak = peaks[si];
      bool ok = true;
      for (long k : keep) {
        if (!(static_cast<double>(std::labs(k - peak)) >= *distance)) {
          ok = false;
          break;
        }
      }
      if (keep.empty() || ok) keep.push_back(peak);
    }
    std::sort(keep.begin(), keep.end());
    peaks = keep;
  }
  return peaks;
}

}  // namespace homr
