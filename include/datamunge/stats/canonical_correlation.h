/** @file canonical_correlation.h
 *  @brief Canonical correlation analysis through orthogonal within-view scores (long double SVDs)
 *         with Bartlett's sequential Wilks tests.
 *
 *  C++: datamunge/stats/canonical_correlation.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_CANONICAL_CORRELATION_H
#define DATAMUNGE_STATS_CANONICAL_CORRELATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One sequential Wilks test of the remaining canonical pairs. */
typedef struct datamunge_stats_CanonicalCorrelationTest {
  size_t first_component; /**< First remaining canonical pair, numbered from one. */
  double wilks_lambda;    /**< Product of one minus squared correlations in the remaining pairs. */
  double chi_squared;     /**< Bartlett's asymptotic chi-square statistic. */
  size_t df;              /**< Product of the remaining dimensions of the two views. */
  double p_value;         /**< Upper chi-square tail probability. */
} datamunge_stats_CanonicalCorrelationTest;

/** @brief Fitted canonical correlation analysis. Arrays are library-allocated (release with
 *  datamunge_stats_CanonicalCorrelationFit_clear()); matrices are row-major with @p pairs columns. */
typedef struct datamunge_stats_CanonicalCorrelationFit {
  size_t pairs;          /**< Number of canonical pairs, min(x_rank, y_rank). */
  size_t rows;           /**< Input rows n. */
  size_t x_cols;         /**< First-view variables p. */
  size_t y_cols;         /**< Second-view variables q. */
  double* correlations;  /**< pairs nonnegative correlations in decreasing order. */
  double* x_means;       /**< p first-view means. */
  double* y_means;       /**< q second-view means. */
  double* x_weights;     /**< p x pairs original-scale coefficients. */
  double* y_weights;     /**< q x pairs original-scale coefficients. */
  double* x_scores;      /**< n x pairs first-view scores. */
  double* y_scores;      /**< n x pairs second-view scores. */
  double* x_loadings;    /**< p x pairs structure correlations (zero for constant variables). */
  double* y_loadings;    /**< q x pairs structure correlations. */
  size_t x_rank;         /**< Numerical rank of the centered first view. */
  size_t y_rank;         /**< Numerical rank of the centered second view. */
  datamunge_stats_CanonicalCorrelationTest* sequential_tests; /**< test_count Wilks tests in pair order. */
  size_t test_count;     /**< pairs, or 0 when the joint sample covariance is singular. */
} datamunge_stats_CanonicalCorrelationFit;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_CanonicalCorrelationFit_clear(datamunge_stats_CanonicalCorrelationFit* fit);

/** @brief Canonical correlation of the views @p x (n x p) and @p y (n x q).
 *  @param relative_tolerance  Relative within-view singular value cutoff in [0, 1) (raised to
 *                             max(n, p, q) * DBL_EPSILON).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("canonical correlation: incompatible views,
 *          tolerance or nonfinite observations"); DATAMUNGE_DOMAIN_ERROR ("...: a view has no centered
 *          variation"); DATAMUNGE_LENGTH_ERROR ("...: dense workspace exceeds storage capacity");
 *          DATAMUNGE_RUNTIME_ERROR ("...: within-view factorization failed", "...: cross-view
 *          factorization failed", "...: failed to complete zero-correlation directions");
 *          DATAMUNGE_OVERFLOW ("...: result exceeds the finite reporting range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_canonical_correlation(datamunge_cmat_f64 x, datamunge_cmat_f64 y,
                                                                      double relative_tolerance,
                                                                      datamunge_stats_CanonicalCorrelationFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CANONICAL_CORRELATION_H */
