/** @file polynomial.h
 *  @brief Dense univariate real polynomials as ascending coefficient arrays: trimming,
 *         Horner evaluation, calculus, ring arithmetic, long division and plain-text output.
 *
 *  A polynomial is c[0] + c[1] x + ... + c[n-1] x^(n-1). Results are written to caller
 *  buffers of the documented capacity and trimmed (no trailing zero coefficients except the
 *  single coefficient of the zero polynomial); each function returns the trimmed length.
 *  An empty input (n == 0) is read as the zero polynomial {0.0}.
 *
 *  C++: datamunge/algebra/polynomial.hpp (datamunge::algebra::Polynomial) wraps this API.
 */
#ifndef DATAMUNGE_ALGEBRA_POLYNOMIAL_H
#define DATAMUNGE_ALGEBRA_POLYNOMIAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Trimmed length of @p c (at least 1).
 *  @param c Coefficients.  @param n Their number.
 *  @return n without trailing zeros, or 1. */
DATAMUNGE_C_API size_t datamunge_algebra_polynomial_trim(const double* c, size_t n);

/** @brief Whether @p c is the stored zero polynomial (a single zero coefficient).
 *  @param c Coefficients.  @param n Their number.  @return The test. */
DATAMUNGE_C_API bool datamunge_algebra_polynomial_is_zero(const double* c, size_t n);

/** @brief Horner evaluation.
 *  @param c Coefficients.  @param n Their number.  @param x The point.  @return p(x). */
DATAMUNGE_C_API double datamunge_algebra_polynomial_evaluate(const double* c, size_t n, double x);

/** @brief Derivative.
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives the result (capacity max(n - 1, 1)).
 *  @return The result length. */
DATAMUNGE_C_API size_t datamunge_algebra_polynomial_derivative(const double* c, size_t n, double* out);

/** @brief Antiderivative with zero constant term.
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives the result (capacity max(n, 1) + 1).
 *  @return The result length. */
DATAMUNGE_C_API size_t datamunge_algebra_polynomial_antiderivative(const double* c, size_t n, double* out);

/** @brief Sum (@p sign = 1) or difference (@p sign = -1, computed as a - b).
 *  @param a First coefficients.  @param na Their number.
 *  @param b Second coefficients.  @param nb Their number.
 *  @param subtract Whether to subtract @p b.
 *  @param out Receives the result (capacity max(na, nb, 1)).
 *  @return The result length. */
DATAMUNGE_C_API size_t datamunge_algebra_polynomial_add(const double* a, size_t na, const double* b, size_t nb,
                                                        bool subtract, double* out);

/** @brief Product (the zero polynomial when either factor is the stored zero).
 *  @param a First coefficients.  @param na Their number.
 *  @param b Second coefficients.  @param nb Their number.
 *  @param out Receives the result (capacity max(na, 1) + max(nb, 1) - 1).
 *  @return The result length. */
DATAMUNGE_C_API size_t datamunge_algebra_polynomial_multiply(const double* a, size_t na, const double* b, size_t nb,
                                                             double* out);

/** @brief Multiplies every coefficient by @p factor.
 *  @param c Coefficients.  @param n Their number.  @param factor The factor.
 *  @param out Receives the result (capacity max(n, 1); may alias @p c).
 *  @return The result length. */
DATAMUNGE_C_API size_t datamunge_algebra_polynomial_scale(const double* c, size_t n, double factor, double* out);

/** @brief Negation (sign flip of every coefficient, NaN payload signs included).
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives the result (capacity max(n, 1); may alias @p c).
 *  @return The result length. */
DATAMUNGE_C_API size_t datamunge_algebra_polynomial_negate(const double* c, size_t n, double* out);

/** @brief Long division a = q b + r.
 *  @param a Dividend.  @param na Its length.  @param b Divisor.  @param nb Its length.
 *  @param quotient Receives q (capacity max(na, 1)).  @param quotient_size Receives its length.
 *  @param remainder Receives r (capacity max(na, 1)).  @param remainder_size Receives its length.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("division by the zero polynomial"). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_polynomial_divmod(const double* a, size_t na, const double* b,
                                                                     size_t nb, double* quotient,
                                                                     size_t* quotient_size, double* remainder,
                                                                     size_t* remainder_size);

/** @brief Plain text such as "3x^2 - x + 0.5" (magnitudes printed as with "%g").
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives a library-allocated NUL-terminated string (release with datamunge_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_polynomial_to_string(const double* c, size_t n, char** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_POLYNOMIAL_H */
