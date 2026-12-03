/** @file decimal_uint.h
 *  @brief Private nonnegative arbitrary-precision base-10^9 integers for exact decimal reports
 *         (sqrt_digits, spigot). Library-internal (not installed); exported for in-tree tests that include the private C++ header.
 *
 *  Zero has no words; values are always normalized (no zero top word). C++:
 *  detail/decimal_uint.hpp (datamunge::algorithms::detail::DecimalUInt) wraps these functions.
 */
#ifndef DATAMUNGE_ALGORITHMS_DETAIL_DECIMAL_UINT_H
#define DATAMUNGE_ALGORITHMS_DETAIL_DECIMAL_UINT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Base-10^9 integer, least significant word first. Zero-initialize, release with
 *  datamunge_decimal_uint_free(). */
typedef struct datamunge_decimal_uint {
  uint32_t* words; /**< Words. */
  size_t size;     /**< Number of words. */
  size_t capacity; /**< Allocated words. */
} datamunge_decimal_uint;

/** @brief Releases the words and zeroes the value (NULL is ignored).
 *  @param x The value. */
DATAMUNGE_C_API void datamunge_decimal_uint_free(datamunge_decimal_uint* x);

/** @brief x = value.
 *  @param x The value.
 *  @param value New value.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_set_u64(datamunge_decimal_uint* x, uint64_t value);

/** @brief x = decimal digits of @p text.
 *  @param x The value.
 *  @param text Digits.
 *  @param size Number of characters.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("decimal uint: empty", "decimal uint: digit");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_set_text(datamunge_decimal_uint* x, const char* text, size_t size);

/** @brief x = y.
 *  @param x Destination.
 *  @param y Source.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_copy(datamunge_decimal_uint* x, const datamunge_decimal_uint* y);

/** @brief Three-way comparison.
 *  @param a First value.
 *  @param b Second value.
 *  @return Negative, zero or positive as a <, ==, > b. */
DATAMUNGE_C_API int datamunge_decimal_uint_compare(const datamunge_decimal_uint* a, const datamunge_decimal_uint* b);

/** @brief x += y (y may alias x).
 *  @param x Accumulator.
 *  @param y Addend.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_add(datamunge_decimal_uint* x, const datamunge_decimal_uint* y);

/** @brief x -= y.
 *  @param x Minuend.
 *  @param y Subtrahend.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("decimal uint: negative subtraction"). */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_sub(datamunge_decimal_uint* x, const datamunge_decimal_uint* y);

/** @brief x *= factor.
 *  @param x The value.
 *  @param factor Factor.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_mul_small(datamunge_decimal_uint* x, uint32_t factor);

/** @brief out = a * b (out must not alias a or b).
 *  @param out Product.
 *  @param a First factor.
 *  @param b Second factor.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("decimal uint: product capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_mul(datamunge_decimal_uint* out, const datamunge_decimal_uint* a,
                                            const datamunge_decimal_uint* b);

/** @brief out = floor(n / d) (out must not alias n or d).
 *  @param out Quotient.
 *  @param n Numerator.
 *  @param d Denominator.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("decimal uint: zero division"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_div(datamunge_decimal_uint* out, const datamunge_decimal_uint* n,
                                            const datamunge_decimal_uint* d);

/** @brief Decimal text, library-allocated and NUL-terminated (release with datamunge_free()).
 *  @param x The value.
 *  @param out Receives the text.
 *  @param size Receives its length.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_decimal_uint_to_text(const datamunge_decimal_uint* x, char** out, size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DETAIL_DECIMAL_UINT_H */
