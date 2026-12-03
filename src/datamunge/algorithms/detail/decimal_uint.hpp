#pragma once
/// @file decimal_uint.hpp
/// @brief Private nonnegative arbitrary-precision arithmetic for exact decimal reports.
/// C++ wrapper over the private C kernels in decimal_uint.h.
#include "decimal_uint.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <algorithm>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

/// @brief Invocation-local implementation-only decimal arithmetic; not an installed public API.
namespace datamunge::algorithms::detail {
/// @brief Owned nonnegative base-billion integer with exact schoolbook products/division.
/// Zero has no words. Storage is linear in decimal digits. Addition/subtraction and
/// small products are linear in word count, full products quadratic. Long division
/// scans dividend words and binary-searches each base-billion quotient digit; it
/// has quadratic word work times log(base). No shared state or external dependency.
class DecimalUInt {
  /// @brief Little-endian base-billion digits, normalized after every operation.
  datamunge_decimal_uint value_{};

 public:
  /// @brief Construct an owned exact unsigned64-bit integer, default zero.
  /// @param value Complete nonnegative input.
  DecimalUInt(std::uint64_t value = 0) { base::check(datamunge_decimal_uint_set_u64(&value_, value)); }
  /// @brief Parse complete nonempty decimal digits, without octal interpretation.
  /// @param text Borrowed nonempty ASCII decimal string.
  /// @throws std::invalid_argument Empty or nondecimal input.
  explicit DecimalUInt(const std::string& text) {
    const auto s = datamunge_decimal_uint_set_text(&value_, text.data(), text.size());
    if (s != DATAMUNGE_OK) {
      datamunge_decimal_uint_free(&value_);
      base::check(s);
    }
  }
  /// @brief Deep copy.
  /// @param other Source.
  DecimalUInt(const DecimalUInt& other) { base::check(datamunge_decimal_uint_copy(&value_, &other.value_)); }
  /// @brief Move.
  /// @param other Source, left zero.
  DecimalUInt(DecimalUInt&& other) noexcept : value_(std::exchange(other.value_, datamunge_decimal_uint{})) {}
  /// @brief Deep copy assignment.
  /// @param other Source.
  /// @return This value.
  DecimalUInt& operator=(const DecimalUInt& other) {
    base::check(datamunge_decimal_uint_copy(&value_, &other.value_));
    return *this;
  }
  /// @brief Move assignment.
  /// @param other Source, left zero.
  /// @return This value.
  DecimalUInt& operator=(DecimalUInt&& other) noexcept {
    std::swap(value_, other.value_);
    return *this;
  }
  /// @brief Releases the words.
  ~DecimalUInt() { datamunge_decimal_uint_free(&value_); }
  /// @brief Compare exact owned values.
  /// @param other Borrowed second value.
  /// @return Numeric ordering.
  std::strong_ordering operator<=>(const DecimalUInt& other) const {
    return datamunge_decimal_uint_compare(&value_, &other.value_) <=> 0;
  }
  /// @brief Compare normalized exact values for equality.
  /// @param other Borrowed second value.
  /// @return Same integer value.
  bool operator==(const DecimalUInt& other) const { return datamunge_decimal_uint_compare(&value_, &other.value_) == 0; }
  /// @brief Add an exact nonnegative value in place.
  /// @param other Borrowed addend, aliasing this is permitted.
  /// @return Mutable receiver.
  DecimalUInt& operator+=(const DecimalUInt& other) {
    base::check(datamunge_decimal_uint_add(&value_, &other.value_));
    return *this;
  }
  /// @brief Subtract a no-larger exact value in place.
  /// @param other Borrowed subtrahend, aliasing this is permitted.
  /// @return Mutable receiver.
  /// @throws std::invalid_argument Subtrahend exceeds receiver.
  DecimalUInt& operator-=(const DecimalUInt& other) {
    base::check(datamunge_decimal_uint_sub(&value_, &other.value_));
    return *this;
  }
  /// @brief Multiply in place by an exact uint32 factor.
  /// @param factor Nonnegative factor, all uint32 values are supported.
  /// @return Mutable receiver.
  DecimalUInt& operator*=(std::uint32_t factor) {
    base::check(datamunge_decimal_uint_mul_small(&value_, factor));
    return *this;
  }
  /// @brief Add two owned exact values.
  /// @param a Owned first operand.
  /// @param b Borrowed second operand.
  /// @return Owned exact sum.
  friend DecimalUInt operator+(DecimalUInt a, const DecimalUInt& b) { return a += b; }
  /// @brief Subtract a no-larger value from an owned operand.
  /// @param a Owned minuend.
  /// @param b Borrowed subtrahend.
  /// @return Owned nonnegative difference.
  /// @throws std::invalid_argument Negative result.
  friend DecimalUInt operator-(DecimalUInt a, const DecimalUInt& b) { return a -= b; }
  /// @brief Multiply an owned integer by an exact small factor.
  /// @param a Owned integer.
  /// @param factor Complete uint32 factor.
  /// @return Owned exact product.
  friend DecimalUInt operator*(DecimalUInt a, std::uint32_t factor) { return a *= factor; }
  /// @brief Multiply a small factor by an owned integer.
  /// @param factor Complete uint32 factor.
  /// @param a Owned integer.
  /// @return Owned exact product.
  friend DecimalUInt operator*(std::uint32_t factor, DecimalUInt a) { return a *= factor; }
  /// @brief Multiply two complete arbitrary-precision integers.
  /// @param a Borrowed first factor.
  /// @param b Borrowed second factor.
  /// @return Owned exact schoolbook product.
  friend DecimalUInt operator*(const DecimalUInt& a, const DecimalUInt& b) {
    DecimalUInt result;
    base::check(datamunge_decimal_uint_mul(&result.value_, &a.value_, &b.value_));
    return result;
  }
  /// @brief Divide exact nonnegative integers and return the floor quotient.
  /// @param numerator Borrowed complete dividend.
  /// @param denominator Borrowed nonzero divisor.
  /// @return Owned exact floor quotient.
  /// @throws std::invalid_argument Zero divisor.
  friend DecimalUInt operator/(const DecimalUInt& numerator, const DecimalUInt& denominator) {
    DecimalUInt quotient;
    base::check(datamunge_decimal_uint_div(&quotient.value_, &numerator.value_, &denominator.value_));
    return quotient;
  }
  /// @brief Format the exact integer as canonical decimal digits.
  /// @return Owned decimal string with no leading zeros except zero itself.
  std::string str() const {
    char* text = nullptr;
    std::size_t size = 0;
    base::check(datamunge_decimal_uint_to_text(&value_, &text, &size));
    base::CBuffer<char> owned(text);
    return std::string(text, size);
  }
  /// @brief Return canonical decimal text through the internal conversion spelling.
  /// @tparam T Only std::string is supported.
  /// @return Owned canonical decimal string.
  template<class T>
  T convert_to() const {
    static_assert(std::is_same_v<T, std::string>);
    return str();
  }
};
} // namespace datamunge::algorithms::detail
