/** @file integer_arithmetic.h
 *  @brief Exact unsigned integer square roots and decimal text for 128-bit integers.
 *
 *  Requires a compiler with the __int128 extension (GCC, Clang), like the C++ API.
 *
 *  C++: datamunge/algorithms/integer_arithmetic.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_INTEGER_ARITHMETIC_H
#define DATAMUNGE_ALGORITHMS_INTEGER_ARITHMETIC_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Unsigned 128-bit integer (compiler extension). */
__extension__ typedef unsigned __int128 datamunge_algorithms_uint128;
/** @brief Signed 128-bit integer (compiler extension). */
__extension__ typedef __int128 datamunge_algorithms_int128;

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
