/** @file rational_function.h
 *  @brief Rational functions p(x) / q(x) over double coefficients, kept reduced (common factor
 *         removed by poly_gcd) with a monic denominator.
 *
 *  Polynomials are ascending coefficient arrays (see polynomial.h); inputs are trimmed before
 *  use and an empty array is the zero polynomial.
 *
 *  C++: datamunge/algebra/rational_function.hpp wraps this API (RationalFunction).
 */
#ifndef DATAMUNGE_ALGEBRA_RATIONAL_FUNCTION_H
#define DATAMUNGE_ALGEBRA_RATIONAL_FUNCTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A reduced rational function (C++ RationalFunction); release with
 *  datamunge_algebra_RationalFunction_clear(). */
typedef struct datamunge_algebra_RationalFunction {
  double* numerator;       /**< Trimmed numerator coefficients (library-allocated). */
  size_t numerator_size;   /**< Their number (at least 1). */
  double* denominator;     /**< Trimmed monic denominator coefficients (library-allocated). */
  size_t denominator_size; /**< Their number (at least 1). */
} datamunge_algebra_RationalFunction;

/** @brief Releases the arrays of @p f and zeroes it (NULL is allowed).
 *  @param f The rational function. */
DATAMUNGE_C_API void datamunge_algebra_RationalFunction_clear(datamunge_algebra_RationalFunction* f);

/** @brief Builds num / den: divides out poly_gcd(num, den) when it has positive degree, then
 *         scales both by 1 / (leading denominator coefficient) unless that is 1.
 *  @param num Numerator.  @param nn Its length.
 *  @param den Denominator.  @param nd Its length.
 *  @param out Receives the result (overwritten without freeing; release with
 *         datamunge_algebra_RationalFunction_clear()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("denominator must be nonzero"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_RationalFunction_create(const double* num, size_t nn,
                                                                          const double* den, size_t nd,
                                                                          datamunge_algebra_RationalFunction* out);

/** @brief Evaluates num(x) / den(x).
 *  @param f The rational function.  @param x The point.  @param out Receives the value.
 *  @return DATAMUNGE_OK, or DATAMUNGE_DOMAIN_ERROR ("rational function has a pole at x") when den(x) == 0. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_RationalFunction_evaluate(
    const datamunge_algebra_RationalFunction* f, double x, double* out);

/** @brief Sum a + b = (a.num b.den + b.num a.den) / (a.den b.den), reduced.
 *  @param a First operand.  @param b Second operand.  @param out Receives the result (as for _create).
 *  @return DATAMUNGE_OK, or the errors of datamunge_algebra_RationalFunction_create(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_RationalFunction_add(const datamunge_algebra_RationalFunction* a,
                                                                       const datamunge_algebra_RationalFunction* b,
                                                                       datamunge_algebra_RationalFunction* out);

/** @brief Difference a - b = (a.num b.den - b.num a.den) / (a.den b.den), reduced.
 *  @param a First operand.  @param b Second operand.  @param out Receives the result (as for _create).
 *  @return DATAMUNGE_OK, or the errors of datamunge_algebra_RationalFunction_create(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_RationalFunction_subtract(
    const datamunge_algebra_RationalFunction* a, const datamunge_algebra_RationalFunction* b,
    datamunge_algebra_RationalFunction* out);

/** @brief Product (a.num b.num) / (a.den b.den), reduced.
 *  @param a First operand.  @param b Second operand.  @param out Receives the result (as for _create).
 *  @return DATAMUNGE_OK, or the errors of datamunge_algebra_RationalFunction_create(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_RationalFunction_multiply(
    const datamunge_algebra_RationalFunction* a, const datamunge_algebra_RationalFunction* b,
    datamunge_algebra_RationalFunction* out);

/** @brief Quotient (a.num b.den) / (a.den b.num), reduced.
 *  @param a First operand.  @param b Second operand.  @param out Receives the result (as for _create).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("division by a zero rational function"), or the
 *          errors of datamunge_algebra_RationalFunction_create(). */
DATAMUNGE_C_API datamunge_status datamunge_algebra_RationalFunction_divide(
    const datamunge_algebra_RationalFunction* a, const datamunge_algebra_RationalFunction* b,
    datamunge_algebra_RationalFunction* out);

/** @brief Plain text "(num) / (den)" with each polynomial as datamunge_algebra_polynomial_to_string().
 *  @param f The rational function.
 *  @param out Receives a library-allocated NUL-terminated string (release with datamunge_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_RationalFunction_to_string(
    const datamunge_algebra_RationalFunction* f, char** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_RATIONAL_FUNCTION_H */
