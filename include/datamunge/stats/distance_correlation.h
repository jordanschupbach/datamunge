/** @file distance_correlation.h
 *  @brief Distance covariance and correlation (V- and U-statistics), the bias-corrected t-test,
 *         a permutation test and partial distance correlation.
 *
 *  C++: datamunge/stats/distance_correlation.hpp wraps this API.
 *
 *  References: Székely, Rizzo and Bakirov (2007), Ann. Statist. 35; Székely and Rizzo (2013),
 *  J. Multivariate Anal. 117; Székely and Rizzo (2014), Ann. Statist. 42.
 */
#ifndef DATAMUNGE_STATS_DISTANCE_CORRELATION_H
#define DATAMUNGE_STATS_DISTANCE_CORRELATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Options (C++ defaults: index 1, no permutations, seed 1). */
typedef struct datamunge_stats_DistanceCorrelationOptions {
  double index;        /**< Exponent on Euclidean distances, in (0, 2). */
  size_t permutations; /**< Permutation replicates for the nV^2 test (0: no test). */
  uint64_t seed;       /**< SplitMix64 seed of the permutations. */
} datamunge_stats_DistanceCorrelationOptions;

/** @brief Distance covariance/correlation estimates and tests. */
typedef struct datamunge_stats_DistanceCorrelation {
  size_t n;                     /**< Sample size. */
  double dcov;                  /**< V-statistic distance covariance. */
  double dvar_x;                /**< V_n(X, X). */
  double dvar_y;                /**< V_n(Y, Y). */
  double dcor;                  /**< V-statistic distance correlation in [0, 1]. */
  double dcov_squared_unbiased; /**< U-statistic Omega_n. */
  double dcor_bias_corrected;   /**< Bias-corrected R*_n (may be negative). */
  double t_statistic;           /**< sqrt(M - 1) R* / sqrt(1 - R*^2), M = n(n - 3)/2. */
  double t_df;                  /**< M - 1. */
  double t_p_value;             /**< One-sided t-test p-value. */
  double permutation_statistic; /**< n V_n^2. */
  double permutation_p_value;   /**< (1 + #{replicates >= observed}) / (R + 1); NaN without a test. */
  size_t permutations;          /**< Replicates used. */
} datamunge_stats_DistanceCorrelation;

/** @brief Distance correlation of the rows of @p x and @p y (observations in rows).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("distance_correlation: samples need the same
 *          number of rows", "...: need at least 4 observations", "...: index must be in (0, 2)",
 *          "...: values must be finite") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_distance_correlation(
    datamunge_cmat_f64 x, datamunge_cmat_f64 y, const datamunge_stats_DistanceCorrelationOptions* options,
    datamunge_stats_DistanceCorrelation* out);

/** @brief Partial distance correlation R*(x, y; z) from U-centred distance matrices (0 when the
 *         denominator is at most 1e-14).
 *  @return As datamunge_stats_distance_correlation() with prefix "partial_distance_correlation". */
DATAMUNGE_C_API datamunge_status datamunge_stats_partial_distance_correlation(datamunge_cmat_f64 x,
                                                                             datamunge_cmat_f64 y,
                                                                             datamunge_cmat_f64 z, double index,
                                                                             double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DISTANCE_CORRELATION_H */
