/** @file factorization.h
 *  @brief Numeric factorization of a real polynomial into irreducible linear and quadratic
 *         real factors with multiplicities.
 *
 *  Polynomials are ascending coefficient arrays (see polynomial.h); the input is trimmed before
 *  use and an empty array is the zero polynomial.
 *
 *  C++: datamunge/algebra/factorization.hpp wraps this API (factor_over_reals).
 */
#ifndef DATAMUNGE_ALGEBRA_FACTORIZATION_H
#define DATAMUNGE_ALGEBRA_FACTORIZATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One real factor (C++ RealFactor): x - r (size 2) or x^2 + b x + c (size 3). */
typedef struct datamunge_algebra_RealFactor {
  double factor[3];  /**< Ascending coefficients (the first @c factor_size are used). */
  size_t factor_size; /**< 2 (linear) or 3 (quadratic). */
  int multiplicity;   /**< Multiplicity in the original polynomial. */
} datamunge_algebra_RealFactor;

/** @brief Factors p over the reals: Yun square-free pieces, Durand-Kerner roots of each (200
 *         iterations, tolerance 1e-12), complex-conjugate pairs joined into quadratics.
 *
 *  p == leading_coefficient * prod factor_i ^ multiplicity_i (numerically).
 *  @param c Coefficients.  @param n Their number.
 *  @param conjugate_tolerance Tolerance for a real root (|im|) and for matching conjugates.
 *  @param out Receives library-allocated factors (release with datamunge_free(); NULL when none).
 *  @param count Receives their number (0 for degree <= 0).
 *  @param leading_coefficient Receives the scale (0 for the zero polynomial, the constant for
 *         degree 0).
 *  @return DATAMUNGE_OK, the errors of datamunge_algebra_square_free_factorization() and
 *          datamunge_algebra_complex_roots(), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_factor_over_reals(const double* c, size_t n,
                                                                     double conjugate_tolerance,
                                                                     datamunge_algebra_RealFactor** out,
                                                                     size_t* count, double* leading_coefficient);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_FACTORIZATION_H */
