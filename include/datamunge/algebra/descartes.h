/** @file descartes.h
 *  @brief Descartes' rule of signs on ascending coefficient arrays.
 *
 *  A polynomial is c[0] + c[1] x + ... + c[n-1] x^(n-1); an empty array is the zero polynomial.
 *
 *  C++: datamunge/algebra/descartes.hpp wraps this API (descartes_sign_changes,
 *  descartes_negative_root_bound).
 */
#ifndef DATAMUNGE_ALGEBRA_DESCARTES_H
#define DATAMUNGE_ALGEBRA_DESCARTES_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Sign changes in the coefficient sequence (highest to lowest degree, zeros skipped):
 *         an upper bound on the positive real roots, exceeding the count by an even number.
 *  @param c Coefficients.  @param n Their number.  @return The number of sign changes. */
DATAMUNGE_C_API int datamunge_algebra_descartes_sign_changes(const double* c, size_t n);

/** @brief Upper bound on the negative real roots: the sign changes of p(-x).
 *  @param c Coefficients.  @param n Their number.  @return The number of sign changes of p(-x). */
DATAMUNGE_C_API int datamunge_algebra_descartes_negative_root_bound(const double* c, size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_DESCARTES_H */
