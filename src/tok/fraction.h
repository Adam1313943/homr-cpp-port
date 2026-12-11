// homr C++ 移植：Python fractions.Fraction 的最小替代（int64 有理數，永遠約分、分母為正）。
// 樂譜時值的分子分母都很小，int64 足夠。
#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>

namespace homr {

class Fraction {
 public:
  constexpr Fraction() = default;
  Fraction(int64_t num, int64_t den = 1) : num_(num), den_(den) { normalize(); }  // NOLINT

  int64_t numerator() const { return num_; }
  int64_t denominator() const { return den_; }

  friend Fraction operator+(const Fraction& a, const Fraction& b) {
    return Fraction(a.num_ * b.den_ + b.num_ * a.den_, a.den_ * b.den_);
  }
  friend Fraction operator-(const Fraction& a, const Fraction& b) {
    return Fraction(a.num_ * b.den_ - b.num_ * a.den_, a.den_ * b.den_);
  }
  friend Fraction operator*(const Fraction& a, const Fraction& b) {
    return Fraction(a.num_ * b.num_, a.den_ * b.den_);
  }
  friend Fraction operator/(const Fraction& a, const Fraction& b) {
    if (b.num_ == 0) throw std::domain_error("Fraction division by zero");
    return Fraction(a.num_ * b.den_, a.den_ * b.num_);
  }
  Fraction& operator+=(const Fraction& o) { return *this = *this + o; }
  Fraction& operator-=(const Fraction& o) { return *this = *this - o; }
  Fraction& operator*=(const Fraction& o) { return *this = *this * o; }
  Fraction& operator/=(const Fraction& o) { return *this = *this / o; }
  Fraction operator-() const { return Fraction(-num_, den_); }

  friend bool operator==(const Fraction& a, const Fraction& b) {
    return a.num_ == b.num_ && a.den_ == b.den_;
  }
  friend bool operator!=(const Fraction& a, const Fraction& b) { return !(a == b); }
  friend bool operator<(const Fraction& a, const Fraction& b) {
    return a.num_ * b.den_ < b.num_ * a.den_;
  }
  friend bool operator>(const Fraction& a, const Fraction& b) { return b < a; }
  friend bool operator<=(const Fraction& a, const Fraction& b) { return !(b < a); }
  friend bool operator>=(const Fraction& a, const Fraction& b) { return !(a < b); }

  // Python int(Fraction)：向 0 截斷
  int64_t to_int() const { return num_ / den_; }
  double to_double() const { return static_cast<double>(num_) / static_cast<double>(den_); }
  std::string str() const {
    return den_ == 1 ? std::to_string(num_) : std::to_string(num_) + "/" + std::to_string(den_);
  }

 private:
  void normalize() {
    if (den_ == 0) throw std::domain_error("Fraction with zero denominator");
    if (den_ < 0) {
      num_ = -num_;
      den_ = -den_;
    }
    int64_t g = std::gcd(num_ < 0 ? -num_ : num_, den_);
    if (g > 1) {
      num_ /= g;
      den_ /= g;
    }
  }
  int64_t num_ = 0;
  int64_t den_ = 1;
};

inline Fraction abs(const Fraction& f) { return f.numerator() < 0 ? -f : f; }

}  // namespace homr
