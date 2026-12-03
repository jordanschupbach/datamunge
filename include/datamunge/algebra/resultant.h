/** @file resultant.h
 *  @brief Sylvester matrices, resultants and discriminants of univariate real polynomials.
 *
 *  Polynomials are ascending coefficient arrays (see polynomial.h); they are trimmed before
 *  use and an empty array is the zero polynomial. Matrices are dense row-major.
 *
 *  C++: datamunge/algebra/resultant.hpp wraps this API (resultant, discriminant,
 *  detail::sylvester_matrix, detail::determinant).
 */
#ifndef DATAMUNGE_ALGEBRA_RESULTANT_H
#define DATAMUNGE_ALGEBRA_RESULTANT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Sylvester matrix of a (degree m) and b (degree n), of size (m + n) x (m + n).
 *  @param a First coefficients.  @param na Their number.
 *  @param b Second coefficients.  @param nb Their number.
 *  @param out Receives a library-allocated row-major matrix (release with datamunge_free();
 *             NULL when the size is zero).
 *  @param size Receives m + n.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_sylvester_matrix(const double* a, size_t na, const double* b,
                                                                    size_t nb, double** out, size_t* size);

/** @brief Determinant by Gaussian elimination with partial pivoting (0 when a pivot is below 1e-14).
 *  @param mat Row-major n x n matrix (not modified).  @param n Its order (0 gives 1).
 *  @param out Receives the determinant.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_determinant(const double* mat, size_t n, double* out);

/** @brief Resultant of a and b: the determinant of their Sylvester matrix (0 for a zero input).
 *  @param a First coefficients.  @param na Their number.
 *  @param b Second coefficients.  @param nb Their number.
 *  @param out Receives the resultant.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_resultant(const double* a, size_t na, const double* b, size_t nb,
                                                             double* out);

/** @brief Discriminant (-1)^(n(n-1)/2) resultant(p, p') / lc(p) (0 for degree <= 0).
 *  @param c Coefficients.  @param n Their number.  @param out Receives the discriminant.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_discriminant(const double* c, size_t n, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_RESULTANT_H */
