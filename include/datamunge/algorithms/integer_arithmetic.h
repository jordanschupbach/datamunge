/** @file integer_arithmetic.h
 *  @brief Exact unsigned integer square roots and decimal text for 128-bit integers.
 *
 *  Uses the compiler wide integer type when available, with a two-word fallback.
 *
 *  C++: datamunge/algorithms/integer_arithmetic.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_INTEGER_ARITHMETIC_H
#define DATAMUNGE_ALGORITHMS_INTEGER_ARITHMETIC_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

#if defined(__SIZEOF_INT128__) && !defined(DATAMUNGE_SOFTWARE_INT128)
/** @brief Use native wide integers for the public C representation and arithmetic. */
#define DATAMUNGE_NATIVE_INT128 1
/** @brief Unsigned 128-bit integer. */
__extension__ typedef unsigned __int128 datamunge_algorithms_uint128;
/** @brief Signed 128-bit integer. */
__extension__ typedef __int128 datamunge_algorithms_int128;
#else
/** @brief Exact 128-bit integer bit pattern stored in two 64-bit words. */
typedef struct datamunge_algorithms_uint128 {
  uint64_t high; /**< Most significant word. */
  uint64_t low;  /**< Least significant word. */
} datamunge_algorithms_uint128;
/** @brief Signed 128-bit integer in two's-complement representation. */
typedef datamunge_algorithms_uint128 datamunge_algorithms_int128;
#endif

/** @brief Construct the exact unsigned value high * 2^64 + low.
 *  @param high Most significant 64 bits.
 *  @param low Least significant 64 bits.
 *  @return The assembled unsigned value.
 *  @par Example
 *  `datamunge_algorithms_uint128_from_words(1, 0)` represents 2^64.
 */
static inline datamunge_algorithms_uint128
datamunge_algorithms_uint128_from_words(uint64_t high, uint64_t low) {
#ifdef DATAMUNGE_NATIVE_INT128
  return ((datamunge_algorithms_uint128)high << 64) | low;
#else
  const datamunge_algorithms_uint128 value = {high, low};
  return value;
#endif
}

/** @brief Read the most significant unsigned word.
 *  @param value Unsigned wide value.
 *  @return Bits 64 through 127.
 *  @par Example
 *  For 2^64, this returns one.
 */
static inline uint64_t datamunge_algorithms_uint128_high(datamunge_algorithms_uint128 value) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (uint64_t)(value >> 64);
#else
  return value.high;
#endif
}

/** @brief Read the least significant unsigned word.
 *  @param value Unsigned wide value.
 *  @return Bits zero through 63.
 *  @par Example
 *  For 2^64, this returns zero.
 */
static inline uint64_t datamunge_algorithms_uint128_low(datamunge_algorithms_uint128 value) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (uint64_t)value;
#else
  return value.low;
#endif
}

/** @brief Read the two's-complement bits of a signed wide integer.
 *  @param value Signed wide value.
 *  @return The same bits in the unsigned representation.
 *  @par Example
 *  A signed value of -1 becomes two words of all ones.
 */
static inline datamunge_algorithms_uint128
datamunge_algorithms_int128_bits(datamunge_algorithms_int128 value) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (datamunge_algorithms_uint128)value;
#else
  return value;
#endif
}

/** @brief Interpret unsigned bits as a signed two's-complement wide value.
 *  @param bits The bit pattern to interpret.
 *  @return The signed value with exactly those bits.
 *  @par Example
 *  A pattern of all ones produces the signed value -1.
 */
static inline datamunge_algorithms_int128
datamunge_algorithms_int128_from_bits(datamunge_algorithms_uint128 bits) {
#ifdef DATAMUNGE_NATIVE_INT128
  return (datamunge_algorithms_int128)bits;
#else
  return bits;
#endif
}

/** @brief Sign-extend a signed 64-bit integer.
 *  @param value Signed 64-bit value.
 *  @return The same numerical value in the signed wide representation.
 *  @par Example
 *  `datamunge_algorithms_int128_from_i64(-1)` produces a wide value of -1.
 */
static inline datamunge_algorithms_int128 datamunge_algorithms_int128_from_i64(int64_t value) {
#ifdef DATAMUNGE_NATIVE_INT128
  return value;
#else
  return datamunge_algorithms_uint128_from_words(value < 0 ? UINT64_MAX : 0, (uint64_t)value);
#endif
}

/** @brief Buffer size for datamunge_algorithms_int128_text(): sign, 39 digits and terminator. */
#define DATAMUNGE_ALGORITHMS_INT128_TEXT_SIZE 41

/** @brief floor(sqrt(n)) by division-comparison binary search (no floating point).
 *  @param n Any value.
 *  @return The largest r with r * r <= n (at most 4294967295). */
DATAMUNGE_C_API uint64_t datamunge_algorithms_integer_sqrt_u64(uint64_t n);

/** @brief floor(sqrt(n)) for any unsigned 128-bit value.
 *  @param n Any value.
 *  @return The largest r with r * r <= n (UINT64_MAX for 2^128 - 1). */
DATAMUNGE_C_API uint64_t datamunge_algorithms_integer_sqrt_u128(datamunge_algorithms_uint128 n);

/** @brief Decimal digits of @p value (no sign, no padding; zero is "0").
 *  @param value The value.
 *  @param out Buffer of DATAMUNGE_ALGORITHMS_INT128_TEXT_SIZE characters; receives a
 *         NUL-terminated string.
 *  @return The number of characters written, excluding the terminator. */
DATAMUNGE_C_API size_t datamunge_algorithms_uint128_text(datamunge_algorithms_uint128 value,
                                                         char* out);

/** @brief Decimal text of @p value with a leading '-' for negatives (handles -2^127).
 *  @param value The value.
 *  @param out Buffer of DATAMUNGE_ALGORITHMS_INT128_TEXT_SIZE characters; receives a
 *         NUL-terminated string.
 *  @return The number of characters written, excluding the terminator. */
DATAMUNGE_C_API size_t datamunge_algorithms_int128_text(datamunge_algorithms_int128 value,
                                                        char* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_INTEGER_ARITHMETIC_H */
