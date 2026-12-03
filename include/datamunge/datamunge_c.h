/** @file datamunge_c.h
 *  @brief The template's demonstration C API: small functions that show each kind of value
 *         (scalars, arrays, structs, callbacks) crossing the C boundary.
 *
 *  Implemented in C (datamunge_c.c, part of libdatamunge_c); the C++ functions of the same
 *  names in datamunge/datamunge.hpp call these. The library's real C API lives in the
 *  per-module headers (see plans/c-port.md).
 */
#ifndef DATAMUNGE_DATAMUNGE_C_H
#define DATAMUNGE_DATAMUNGE_C_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A pair of doubles, passed and returned by value. */
typedef struct datamunge_dpair {
  double first;  /**< First value. */
  double second; /**< Second value. */
} datamunge_dpair;

/** @brief A callback from double to double.
 *  @param x The input.
 *  @param userdata The pointer given alongside the callback.
 *  @return The mapped value. */
typedef double (*datamunge_double_cb)(double x, void* userdata);

/** @brief Prints "Hello datamunge" and a newline to stdout, then flushes it. */
DATAMUNGE_C_API void datamunge_hello(void);

/** @brief Writes a, b and c to @p out3.
 *  @param a First value.
 *  @param b Second value.
 *  @param c Third value.
 *  @param out3 At least 3 elements. */
DATAMUNGE_C_API void datamunge_make_dvector(double a, double b, double c, double* out3);

/** @brief Sums @p len values, left to right.
 *  @param values The values (may be NULL when @p len is 0).
 *  @param len Their number.
 *  @return The sum; 0 when empty. */
DATAMUNGE_C_API double datamunge_sum_dvector(const double* values, size_t len);

/** @brief Builds a pair.
 *  @param a First value.
 *  @param b Second value.
 *  @return {a, b}. */
DATAMUNGE_C_API datamunge_dpair datamunge_make_dpair(double a, double b);

/** @brief Sums a pair.
 *  @param values The pair.
 *  @return first + second. */
DATAMUNGE_C_API double datamunge_sum_dpair(datamunge_dpair values);

/** @brief Calls @p cb on @p x.
 *  @param x The input.
 *  @param cb The callback; NULL means identity.
 *  @param userdata Passed to @p cb.
 *  @return cb(x, userdata), or x when @p cb is NULL. */
DATAMUNGE_C_API double datamunge_call_double_cb(double x, datamunge_double_cb cb, void* userdata);

/** @brief Maps @p values through @p cb into @p out.
 *  @param values @p len inputs; nothing happens when NULL.
 *  @param len Number of values.
 *  @param out At least @p len elements; nothing happens when NULL.
 *  @param cb The callback; NULL copies the values.
 *  @param userdata Passed to @p cb. */
DATAMUNGE_C_API void datamunge_map_dvector_cb(const double* values, size_t len, double* out, datamunge_double_cb cb,
                                              void* userdata);

DATAMUNGE_C_END

#endif /* DATAMUNGE_DATAMUNGE_C_H */
