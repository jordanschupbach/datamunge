/** @file poly_gcd.h
 *  @brief Monic normalization and Euclidean / pseudo-remainder GCDs of univariate real polynomials.
 *
 *  Polynomials are ascending coefficient arrays (see polynomial.h); inputs are trimmed before
 *  use and an empty array is the zero polynomial. Results are trimmed.
 *
 *  C++: datamunge/algebra/poly_gcd.hpp wraps this API (monic, poly_gcd, poly_extended_gcd,
 *  poly_gcd_pseudo_remainder_sequence, detail::is_negligible_remainder).
 */
#ifndef DATAMUNGE_ALGEBRA_POLY_GCD_H
#define DATAMUNGE_ALGEBRA_POLY_GCD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Extended Euclidean result s a + t b = gcd (gcd monic). Release with
 *  datamunge_algebra_PolyExtendedGcdResult_free(). */
typedef struct datamunge_algebra_PolyExtendedGcdResult {
  double* gcd;     /**< Monic gcd coefficients (library-allocated). */
  size_t gcd_size; /**< Their number. */
  double* s;       /**< Bezout coefficient of a (library-allocated). */
  size_t s_size;   /**< Its length. */
  double* t;       /**< Bezout coefficient of b (library-allocated). */
  size_t t_size;   /**< Its length. */
} datamunge_algebra_PolyExtendedGcdResult;

/** @brief Releases the arrays of @p result and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algebra_PolyExtendedGcdResult_free(datamunge_algebra_PolyExtendedGcdResult* result);

/** @brief Divides p by its leading coefficient (the zero polynomial is returned unchanged).
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives the result (capacity max(n, 1); may alias @p c).
 *  @return The result length. */
DATAMUNGE_C_API size_t datamunge_algebra_monic(const double* c, size_t n, double* out);

/** @brief Whether every coefficient of r is at most relative_tolerance times the largest
 *         coefficient magnitude of the reference (true for a zero r or a zero reference).
 *  @param r Remainder coefficients.  @param nr Their number.
 *  @param ref Reference coefficients.  @param nref Their number.
 *  @param relative_tolerance Relative threshold (C++ default 1e-9).
 *  @return The test. */
DATAMUNGE_C_API bool datamunge_algebra_poly_is_negligible_remainder(const double* r, size_t nr, const double* ref,
                                                                    size_t nref, double relative_tolerance);

/** @brief Monic GCD by the classical Euclidean algorithm (negligible remainders count as zero).
 *  @param a First coefficients.  @param na Their number.
 *  @param b Second coefficients.  @param nb Their number.
 *  @param out Receives the gcd (capacity max(na, nb, 1)).  @param out_size Receives its length.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_poly_gcd(const double* a, size_t na, const double* b, size_t nb,
                                                            double* out, size_t* out_size);

/** @brief Extended Euclidean algorithm: monic gcd and Bezout coefficients scaled to match.
 *  @param a First coefficients.  @param na Their number.
 *  @param b Second coefficients.  @param nb Their number.
 *  @param out Receives the result (release with datamunge_algebra_PolyExtendedGcdResult_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_poly_extended_gcd(const double* a, size_t na, const double* b,
                                                                     size_t nb,
                                                                     datamunge_algebra_PolyExtendedGcdResult* out);

/** @brief Monic GCD via an (unscaled) pseudo-remainder sequence.
 *  @param a First coefficients.  @param na Their number.
 *  @param b Second coefficients.  @param nb Their number.
 *  @param out Receives the gcd (capacity max(na, nb, 1)).  @param out_size Receives its length.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_poly_gcd_pseudo_remainder_sequence(const double* a, size_t na,
                                                                                      const double* b, size_t nb,
                                                                                      double* out, size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_POLY_GCD_H */
