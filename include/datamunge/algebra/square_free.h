/** @file square_free.h
 *  @brief Yun's square-free factorization of univariate real polynomials.
 *
 *  Polynomials are ascending coefficient arrays (see polynomial.h); inputs are trimmed before
 *  use and an empty array is the zero polynomial.
 *
 *  C++: datamunge/algebra/square_free.hpp wraps this API (square_free_factorization).
 */
#ifndef DATAMUNGE_ALGEBRA_SQUARE_FREE_H
#define DATAMUNGE_ALGEBRA_SQUARE_FREE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One square-free factor and its multiplicity (C++ SquareFreeFactor). */
typedef struct datamunge_algebra_SquareFreeFactor {
  double* factor;      /**< Monic, square-free factor coefficients (library-allocated). */
  size_t factor_size;  /**< Their number. */
  int multiplicity;    /**< Multiplicity in the original polynomial. */
} datamunge_algebra_SquareFreeFactor;

/** @brief Releases @p count factors and the array itself (NULL is allowed).
 *  @param factors The factors.  @param count Their number. */
DATAMUNGE_C_API void datamunge_algebra_SquareFreeFactor_free_array(datamunge_algebra_SquareFreeFactor* factors,
                                                                   size_t count);

/** @brief Yun's algorithm: square-free factors with multiplicities, p = const * prod f_i^m_i.
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives the library-allocated factors (NULL when none; release with
 *         datamunge_algebra_SquareFreeFactor_free_array()).
 *  @param count Receives their number (0 for degree <= 0).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (a zero gcd in a division), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_square_free_factorization(const double* c, size_t n,
                                                                             datamunge_algebra_SquareFreeFactor** out,
                                                                             size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_SQUARE_FREE_H */
