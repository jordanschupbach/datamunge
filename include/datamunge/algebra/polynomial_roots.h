/** @file polynomial_roots.h
 *  @brief All complex roots by Durand-Kerner iteration and all rational roots by the Rational
 *         Root Theorem.
 *
 *  Polynomials are ascending coefficient arrays (see polynomial.h); inputs are trimmed before
 *  use and an empty array is the zero polynomial.
 *
 *  C++: datamunge/algebra/polynomial_roots.hpp wraps this API (complex_roots, rational_roots).
 */
#ifndef DATAMUNGE_ALGEBRA_POLYNOMIAL_ROOTS_H
#define DATAMUNGE_ALGEBRA_POLYNOMIAL_ROOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A complex number re + i im (C++ algebra::Complex). */
typedef struct datamunge_algebra_Complex {
  double re; /**< Real part. */
  double im; /**< Imaginary part. */
} datamunge_algebra_Complex;

/** @brief All degree-many complex roots by the Durand-Kerner (Weierstrass) iteration started on a
 *         Cauchy-bound circle with a fixed angular offset.
 *  @param c Coefficients.  @param n Their number.
 *  @param max_iterations Iteration limit (C++ default 200).
 *  @param tolerance Stop when every update is smaller than this (C++ default 1e-12).
 *  @param out Receives library-allocated roots (release with datamunge_free()).
 *  @param count Receives their number (the degree).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("complex_roots: p must have degree >= 1"),
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_complex_roots(const double* c, size_t n, size_t max_iterations,
                                                                 double tolerance, datamunge_algebra_Complex** out,
                                                                 size_t* count);

/** @brief All rational roots of a (near-)integer polynomial, increasing.
 *  @param c Coefficients.  @param n Their number.
 *  @param tolerance Integer-coefficient and residual tolerance (C++ default 1e-9).
 *  @param out Receives library-allocated roots (release with datamunge_free(); NULL when none).
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT
 *          ("rational_roots: p must have (near-)integer coefficients"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_rational_roots(const double* c, size_t n, double tolerance,
                                                                  double** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_POLYNOMIAL_ROOTS_H */
