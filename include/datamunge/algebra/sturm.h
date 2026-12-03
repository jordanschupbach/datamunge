/** @file sturm.h
 *  @brief Sturm sequences, real-root counting, root isolation and bisection refinement.
 *
 *  Polynomials are ascending coefficient arrays (see polynomial.h); inputs are trimmed before
 *  use and an empty array is the zero polynomial.
 *
 *  C++: datamunge/algebra/sturm.hpp wraps this API (sturm_sequence, sturm_root_count,
 *  isolate_real_roots, refine_root, real_roots, detail::sturm_sign_changes,
 *  detail::cauchy_root_bound).
 */
#ifndef DATAMUNGE_ALGEBRA_STURM_H
#define DATAMUNGE_ALGEBRA_STURM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A sequence of polynomials stored back to back: polynomial i has coefficients
 *  coefficients[offsets[i] .. offsets[i + 1]). Release with datamunge_algebra_SturmSequence_free(). */
typedef struct datamunge_algebra_SturmSequence {
  double* coefficients; /**< Concatenated trimmed coefficients (library-allocated). */
  size_t* offsets;      /**< count + 1 offsets into coefficients (library-allocated). */
  size_t count;         /**< Number of polynomials. */
} datamunge_algebra_SturmSequence;

/** @brief Isolating intervals (lower[i], upper[i]], each holding exactly one distinct real root.
 *  Release with datamunge_algebra_RealRootIntervals_free(). */
typedef struct datamunge_algebra_RealRootIntervals {
  double* lower; /**< Lower bounds (library-allocated). */
  double* upper; /**< Upper bounds (library-allocated). */
  size_t count;  /**< Number of intervals. */
} datamunge_algebra_RealRootIntervals;

/** @brief Releases the arrays of @p seq and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algebra_SturmSequence_free(datamunge_algebra_SturmSequence* seq);

/** @brief Releases the arrays of @p intervals and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algebra_RealRootIntervals_free(datamunge_algebra_RealRootIntervals* intervals);

/** @brief Sturm sequence p, p', -rem(p_(i-1), p_i), ... until a constant or zero polynomial.
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives the sequence (release with datamunge_algebra_SturmSequence_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_sturm_sequence(const double* c, size_t n,
                                                                  datamunge_algebra_SturmSequence* out);

/** @brief Sign changes of the sequence evaluated at @p x (zero values skipped).
 *  @param seq The sequence.  @param x The point.  @return The number of sign changes. */
DATAMUNGE_C_API int datamunge_algebra_sturm_sign_changes(const datamunge_algebra_SturmSequence* seq, double x);

/** @brief Cauchy bound 1 + max |c_i / c_n| on root magnitudes (0 for degree <= 0).
 *  @param c Coefficients.  @param n Their number.  @return The bound. */
DATAMUNGE_C_API double datamunge_algebra_cauchy_root_bound(const double* c, size_t n);

/** @brief Number of distinct real roots in (a, b] by Sturm's theorem.
 *  @param c Coefficients.  @param n Their number.  @param a Lower end.  @param b Upper end.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_sturm_root_count(const double* c, size_t n, double a, double b,
                                                                    int* out);

/** @brief Isolating intervals for every distinct real root, by bisecting a Cauchy-bound interval.
 *  @param c Coefficients.  @param n Their number.
 *  @param out Receives the intervals (release with datamunge_algebra_RealRootIntervals_free()).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_isolate_real_roots(const double* c, size_t n,
                                                                      datamunge_algebra_RealRootIntervals* out);

/** @brief Refines an isolating interval [lo, hi] to width @p tolerance by sign bisection.
 *  @param c Coefficients.  @param n Their number.  @param lo Lower end.  @param hi Upper end.
 *  @param tolerance Target width (C++ default 1e-10).  @return The root estimate. */
DATAMUNGE_C_API double datamunge_algebra_refine_root(const double* c, size_t n, double lo, double hi,
                                                     double tolerance);

/** @brief All distinct real roots, isolated by Sturm's theorem and refined by bisection.
 *  @param c Coefficients.  @param n Their number.  @param tolerance Refinement width.
 *  @param out Receives library-allocated roots (release with datamunge_free(); NULL when none).
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_real_roots(const double* c, size_t n, double tolerance,
                                                              double** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_STURM_H */
