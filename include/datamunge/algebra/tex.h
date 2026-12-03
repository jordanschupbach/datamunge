/** @file tex.h
 *  @brief Locale-independent TeX serialization of numbers and dense univariate polynomials,
 *         shared by the symbolic algebra serializers.
 *
 *  C++: datamunge/algebra/tex.hpp (detail::validate_tex_precision, detail::tex_number,
 *  detail::polynomial_tex) wraps this API. Expression-tree rendering (detail::expression_tex,
 *  a template over the caller's node type) and tex_symbol (built on the C++ Tex class) stay C++.
 */
#ifndef DATAMUNGE_ALGEBRA_TEX_H
#define DATAMUNGE_ALGEBRA_TEX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Largest supported significant-digit count (double's max_digits10). */
#define DATAMUNGE_ALGEBRA_TEX_MAX_PRECISION 17

/** @brief Validates a significant-digit count.
 *  @param precision Significant decimal digits, in [1, DATAMUNGE_ALGEBRA_TEX_MAX_PRECISION].
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("to_tex: precision must be between 1 and
 *          double's max_digits10"). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_validate_tex_precision(int precision);

/** @brief Serializes one double as raw TeX math (no delimiters).
 *
 *  Zero (either sign) prints as 0, NaN as \\mathrm{NaN}, infinities as \\infty / -\\infty; other
 *  values use printf "%.*g" in the C locale, with an exponent rewritten as " \\times 10^{k}".
 *  @param value Number.  @param precision Significant digits (validated as above).
 *  @param out Receives a NUL-terminated string; release it with datamunge_free().
 *  @param size Receives its length in bytes (may be NULL).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (precision) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_tex_number(double value, int precision, char** out, size_t* size);

/** @brief Serializes a dense univariate polynomial with descending powers and normalized signs.
 *
 *  Zero terms and unit coefficients of nonconstant terms are omitted; an all-zero or empty
 *  polynomial prints 0.
 *  @param coefficients Coefficients in ascending degree order.  @param size Their count.
 *  @param variable Raw TeX symbol of the variable (@p variable_size bytes, non-empty).
 *  @param variable_size Its length.  @param precision Significant digits.
 *  @param out Receives a NUL-terminated string; release it with datamunge_free().
 *  @param out_size Receives its length in bytes (may be NULL; the text holds embedded NUL bytes
 *                  when @p variable does).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (precision, or "to_tex: variable must not
 *          be empty"); or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_polynomial_tex(const double* coefficients, size_t size,
                                                                  const char* variable, size_t variable_size,
                                                                  int precision, char** out, size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_TEX_H */
