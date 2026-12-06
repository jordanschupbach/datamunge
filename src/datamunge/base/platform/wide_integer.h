/** @file wide_integer.h
 *  @brief Internal native or two-word arithmetic for exact signed and unsigned 128-bit values. */
#ifndef DATAMUNGE_BASE_PLATFORM_WIDE_INTEGER_H
#define DATAMUNGE_BASE_PLATFORM_WIDE_INTEGER_H

#include <datamunge/algorithms/integer_arithmetic.h>
#include <stdbool.h>

#include "int128.h"

/** @brief Internal unsigned wide representation. */
typedef datamunge_algorithms_uint128 dm_u128;
/** @brief Internal signed wide representation. */
typedef datamunge_algorithms_int128 dm_i128;

/** @brief Widen a single unsigned word. */
static inline dm_u128 dm_u128_word(uint64_t value) {
  return datamunge_algorithms_uint128_from_words(0, value);
}

/** @brief Return the ordering of two unsigned values. */
static inline int dm_u128_cmp(dm_u128 a, dm_u128 b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (a > b) - (a < b);
#else
  if (a.high != b.high)
    return (a.high > b.high) - (a.high < b.high);
  return (a.low > b.low) - (a.low < b.low);
#endif
}

/** @brief Add modulo 2^128. */
static inline dm_u128 dm_u128_add(dm_u128 a, dm_u128 b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return a + b;
#else
  const uint64_t low = a.low + b.low;
  return datamunge_algorithms_uint128_from_words(a.high + b.high + (low < a.low), low);
#endif
}

/** @brief Subtract modulo 2^128. */
static inline dm_u128 dm_u128_sub(dm_u128 a, dm_u128 b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return a - b;
#else
  return datamunge_algorithms_uint128_from_words(a.high - b.high - (a.low < b.low), a.low - b.low);
#endif
}

/** @brief Multiply modulo 2^128. */
static inline dm_u128 dm_u128_mul(dm_u128 a, dm_u128 b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return a * b;
#else
  uint64_t low;
  const uint64_t high = datamunge_mul64(a.low, b.low, &low);
  return datamunge_algorithms_uint128_from_words(high + a.high * b.low + a.low * b.high, low);
#endif
}

/** @brief Exact product of two unsigned 64-bit words. */
static inline dm_u128 dm_u128_product(uint64_t a, uint64_t b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (dm_u128)a * b;
#else
  uint64_t low;
  const uint64_t high = datamunge_mul64(a, b, &low);
  return datamunge_algorithms_uint128_from_words(high, low);
#endif
}

/** @brief Unsigned quotient and optional remainder of a nonzero divisor. */
static inline dm_u128 dm_u128_divrem(dm_u128 a, dm_u128 b, dm_u128* remainder) {
#ifdef DATAMUNGE_NATIVE_INT128
  if (remainder) *remainder = a % b;
  return a / b;
#else
  if (dm_u128_cmp(a, b) < 0) {
    if (remainder) *remainder = a;
    return dm_u128_word(0);
  }
  dm_u128 q = {0, 0}, r = {0, 0};
  int top = 127;
  if (!b.high) {
    q.high = a.high / b.low;
    r.low = a.high % b.low;
    if (!r.low) {
      q.low = a.low / b.low;
      if (remainder) *remainder = dm_u128_word(a.low % b.low);
      return q;
    }
    top = 63;
  }
  // Restore the remainder after consuming each bit. The carry retains bit 128
  // until the divisor is subtracted, since the shifted remainder may need 129 bits.
  for (int bit = top; bit >= 0; --bit) {
    const unsigned shift = (unsigned)bit & 63u;
    const uint64_t word = bit >= 64 ? a.high : a.low;
    const uint64_t carry = r.high >> 63;
    r.high = (r.high << 1) | (r.low >> 63);
    r.low = (r.low << 1) | ((word >> shift) & 1u);
    if (carry || dm_u128_cmp(r, b) >= 0) {
      r = dm_u128_sub(r, b);
      if (bit >= 64) q.high |= UINT64_C(1) << shift;
      else q.low |= UINT64_C(1) << shift;
    }
  }
  if (remainder) *remainder = r;
  return q;
#endif
}

/** @brief Unsigned division by a nonzero divisor. */
static inline dm_u128 dm_u128_div(dm_u128 a, dm_u128 b) {
  return dm_u128_divrem(a, b, NULL);
}

/** @brief Unsigned remainder for a nonzero divisor. */
static inline dm_u128 dm_u128_mod(dm_u128 a, dm_u128 b) {
  dm_u128 r;
  dm_u128_divrem(a, b, &r);
  return r;
}

/** @brief Check the sign bit of a signed value. */
static inline bool dm_i128_negative(dm_i128 value) {
#ifdef DATAMUNGE_NATIVE_INT128
  return value < 0;
#else
  return (value.high >> 63) != 0;
#endif
}

/** @brief Return the ordering of two signed values. */
static inline int dm_i128_cmp(dm_i128 a, dm_i128 b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (a > b) - (a < b);
#else
  if (dm_i128_negative(a) != dm_i128_negative(b)) return dm_i128_negative(a) ? -1 : 1;
  return dm_u128_cmp(a, b);
#endif
}

/** @brief Widen a single signed word. */
static inline dm_i128 dm_i128_word(int64_t value) {
  return datamunge_algorithms_int128_from_i64(value);
}

/** @brief Narrow a signed value known to fit in int64_t. */
static inline int64_t dm_i128_narrow(dm_i128 value) {
  const uint64_t low = datamunge_algorithms_uint128_low(datamunge_algorithms_int128_bits(value));
  return low <= INT64_MAX ? (int64_t)low : -1 - (int64_t)(UINT64_MAX - low);
}

/** @brief Get an unsigned magnitude, including 2^127 for the signed minimum. */
static inline dm_u128 dm_i128_abs(dm_i128 value) {
  const dm_u128 bits = datamunge_algorithms_int128_bits(value);
  return dm_i128_negative(value) ? dm_u128_sub(dm_u128_word(0), bits) : bits;
}

/** @brief Negate a signed value modulo 2^128. */
static inline dm_i128 dm_i128_neg(dm_i128 a) {
  return datamunge_algorithms_int128_from_bits(
      dm_u128_sub(dm_u128_word(0), datamunge_algorithms_int128_bits(a)));
}

/** @brief Add signed values modulo 2^128. */
static inline dm_i128 dm_i128_add(dm_i128 a, dm_i128 b) {
  return datamunge_algorithms_int128_from_bits(
      dm_u128_add(datamunge_algorithms_int128_bits(a), datamunge_algorithms_int128_bits(b)));
}

/** @brief Subtract signed values modulo 2^128. */
static inline dm_i128 dm_i128_sub(dm_i128 a, dm_i128 b) {
  return datamunge_algorithms_int128_from_bits(
      dm_u128_sub(datamunge_algorithms_int128_bits(a), datamunge_algorithms_int128_bits(b)));
}

/** @brief Multiply signed values modulo 2^128. */
static inline dm_i128 dm_i128_mul(dm_i128 a, dm_i128 b) {
  return datamunge_algorithms_int128_from_bits(
      dm_u128_mul(datamunge_algorithms_int128_bits(a), datamunge_algorithms_int128_bits(b)));
}

/** @brief Truncating signed division, with a representable quotient and nonzero divisor. */
static inline dm_i128 dm_i128_div(dm_i128 a, dm_i128 b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return a / b;
#else
  const dm_i128 q = dm_u128_div(dm_i128_abs(a), dm_i128_abs(b));
  return dm_i128_negative(a) != dm_i128_negative(b) ? dm_i128_neg(q) : q;
#endif
}

/** @brief Truncating signed remainder for a nonzero divisor and representable quotient. */
static inline dm_i128 dm_i128_mod(dm_i128 a, dm_i128 b) {
#ifdef DATAMUNGE_NATIVE_INT128
  return a % b;
#else
  const dm_i128 r = dm_u128_mod(dm_i128_abs(a), dm_i128_abs(b));
  return dm_i128_negative(a) ? dm_i128_neg(r) : r;
#endif
}

#endif
