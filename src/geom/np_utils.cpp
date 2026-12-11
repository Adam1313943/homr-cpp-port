#include "geom/np_utils.h"

#include <algorithm>
#include <limits>

namespace homr::np {

// numpy/_core/src/umath/loops_utils.h.src: DOUBLE_pairwise_sum
double pairwise_sum(const double* a, std::size_t n) {
  if (n < 8) {
    double res = -0.0;
    for (std::size_t i = 0; i < n; i++) res += a[i];
    return res;
  } else if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; j++) r[j] = a[j];
    std::size_t i;
    for (i = 8; i < n - (n % 8); i += 8) {
      for (int j = 0; j < 8; j++) r[j] += a[i + j];
    }
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[i];
    return res;
  } else {
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
  }
}

double mean(const std::vector<double>& v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  return sum(v) / static_cast<double>(v.size());
}

double median(std::vector<double> v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::sort(v.begin(), v.end());
  std::size_t n = v.size();
  if (n % 2 == 1) return v[n / 2];
  double s = -0.0;
  s += v[n / 2 - 1];
  s += v[n / 2];
  return s / 2.0;
}

double std_dev(const std::vector<double>& v) {
  if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
  double m = mean(v);
  std::vector<double> x(v.size());
  for (std::size_t i = 0; i < v.size(); i++) {
    double d = v[i] - m;
    x[i] = d * d;
  }
  return std::sqrt(sum(x) / static_cast<double>(v.size()));
}

std::vector<double> diff(const std::vector<double>& v) {
  std::vector<double> r;
  for (std::size_t i = 1; i < v.size(); i++) r.push_back(v[i] - v[i - 1]);
  return r;
}

namespace {
inline bool dless(double a, double b) { return a < b || (b != b && a == a); }

int get_msb(std::size_t unum) {
  int depth_limit = 0;
  while (unum >>= 1) depth_limit++;
  return depth_limit;
}

// numpy/_core/src/npysort/heapsort.cpp: aheapsort_
void aheapsort(const double* v, long* tosort, long n) {
  long* a = tosort - 1;
  long i, j, l, tmp;
  for (l = n >> 1; l > 0; --l) {
    tmp = a[l];
    for (i = l, j = l << 1; j <= n;) {
      if (j < n && dless(v[a[j]], v[a[j + 1]])) j += 1;
      if (dless(v[tmp], v[a[j]])) {
        a[i] = a[j];
        i = j;
        j += j;
      } else {
        break;
      }
    }
    a[i] = tmp;
  }
  for (; n > 1;) {
    tmp = a[n];
    a[n] = a[1];
    n -= 1;
    for (i = 1, j = 2; j <= n;) {
      if (j < n && dless(v[a[j]], v[a[j + 1]])) j++;
      if (dless(v[tmp], v[a[j]])) {
        a[i] = a[j];
        i = j;
        j += j;
      } else {
        break;
      }
    }
    a[i] = tmp;
  }
}
}  // namespace

// numpy/_core/src/npysort/quicksort.cpp: aquicksort_
std::vector<long> argsort_quick(const std::vector<double>& vv) {
  long num = static_cast<long>(vv.size());
  std::vector<long> idx(vv.size());
  for (long i = 0; i < num; i++) idx[i] = i;
  if (num <= 1) return idx;
  const double* v = vv.data();
  constexpr int SMALL_QUICKSORT = 15;
  constexpr int PYA_QS_STACK = 128;
  long* tosort = idx.data();
  long* pl = tosort;
  long* pr = tosort + num - 1;
  long* stack[PYA_QS_STACK];
  long** sptr = stack;
  long *pm, *pi, *pj, *pk, vi;
  double vp;
  int depth[PYA_QS_STACK];
  int* psdepth = depth;
  int cdepth = get_msb(static_cast<std::size_t>(num)) * 2;

  for (;;) {
    if (cdepth < 0) {
      aheapsort(v, pl, pr - pl + 1);
      goto stack_pop;
    }
    while ((pr - pl) > SMALL_QUICKSORT) {
      pm = pl + ((pr - pl) >> 1);
      if (dless(v[*pm], v[*pl])) std::swap(*pm, *pl);
      if (dless(v[*pr], v[*pm])) std::swap(*pr, *pm);
      if (dless(v[*pm], v[*pl])) std::swap(*pm, *pl);
      vp = v[*pm];
      pi = pl;
      pj = pr - 1;
      std::swap(*pm, *pj);
      for (;;) {
        do {
          ++pi;
        } while (dless(v[*pi], vp));
        do {
          --pj;
        } while (dless(vp, v[*pj]));
        if (pi >= pj) break;
        std::swap(*pi, *pj);
      }
      pk = pr - 1;
      std::swap(*pi, *pk);
      if (pi - pl < pr - pi) {
        *sptr++ = pi + 1;
        *sptr++ = pr;
        pr = pi - 1;
      } else {
        *sptr++ = pl;
        *sptr++ = pi - 1;
        pl = pi + 1;
      }
      *psdepth++ = --cdepth;
    }
    for (pi = pl + 1; pi <= pr; ++pi) {
      vi = *pi;
      vp = v[vi];
      pj = pi;
      pk = pi - 1;
      while (pj > pl && dless(vp, v[*pk])) {
        *pj-- = *pk--;
      }
      *pj = vi;
    }
  stack_pop:
    if (sptr == stack) break;
    pr = *(--sptr);
    pl = *(--sptr);
    cdepth = *(--psdepth);
  }
  return idx;
}

}  // namespace homr::np

namespace homr {

// CPython Objects/floatobject.c: float_floor_div（透過 _float_div_mod）
double py_floordiv(double vx, double wx) {
  double mod = std::fmod(vx, wx);
  double div = (vx - mod) / wx;
  if (mod != 0.0) {
    if ((wx < 0) != (mod < 0)) {
      mod += wx;
      div -= 1.0;
    }
  }
  double floordiv;
  if (div != 0.0) {
    floordiv = std::floor(div);
    if (div - floordiv > 0.5) floordiv += 1.0;
  } else {
    floordiv = std::copysign(0.0, vx / wx);
  }
  return floordiv;
}

}  // namespace homr
