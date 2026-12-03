/** @file diebold_mariano.h
 *  @brief Diebold–Mariano test of equal predictive accuracy with the Harvey–Leybourne–Newbold
 *         small-sample correction.
 *
 *  C++: datamunge/stats/diebold_mariano.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_DIEBOLD_MARIANO_H
#define DATAMUNGE_STATS_DIEBOLD_MARIANO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Long-run variance estimator for the mean loss differential. */
typedef enum datamunge_stats_DmVariance {
  DATAMUNGE_STATS_DM_VARIANCE_ACF = 0,     /**< Truncated autocovariance sum (can be negative). */
  DATAMUNGE_STATS_DM_VARIANCE_BARTLETT = 1 /**< Bartlett-weighted sum (nonnegative). */
} datamunge_stats_DmVariance;

/** @brief Options of the Diebold–Mariano test (C++ defaults: horizon 1, power 2, two-sided, acf). */
typedef struct datamunge_stats_DieboldMarianoOptions {
  size_t horizon;                          /**< Forecast horizon h. */
  double power;                            /**< Loss |e|^power (unused for differentials). */
  datamunge_stats_Alternative alternative; /**< Less: method 1 more accurate. */
  datamunge_stats_DmVariance variance;     /**< Long-run variance estimator. */
} datamunge_stats_DieboldMarianoOptions;

/** @brief Result of the Diebold–Mariano test. */
typedef struct datamunge_stats_DieboldMarianoTest {
  double statistic;         /**< Corrected statistic k * mean / sqrt(V). */
  double p_value;           /**< From Student's t with n - 1 degrees of freedom. */
  double mean_differential; /**< Mean of loss 1 minus loss 2. */
  double variance;          /**< Estimated variance V of the mean differential. */
  double correction;        /**< Harvey–Leybourne–Newbold factor k. */
  size_t horizon_used;      /**< Horizon after any fallback to 1. */
  size_t observations;      /**< n. */
} datamunge_stats_DieboldMarianoTest;

/** @brief Diebold–Mariano test on precomputed loss differentials @p d.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("diebold_mariano_test: need at least three
 *          forecast errors", "...: values must be finite", "...: horizon must be between 1 and the
 *          number of errors", "...: variance of the loss differential is zero"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_diebold_mariano_test_differentials(
    const double* d, size_t n, const datamunge_stats_DieboldMarianoOptions* options,
    datamunge_stats_DieboldMarianoTest* out);

/** @brief Diebold–Mariano test from two forecast-error series of length @p n each, with loss
 *         |e|^power.
 *  @return As datamunge_stats_diebold_mariano_test_differentials(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("diebold_mariano_test: error series must have equal length", "...: loss power must be
 *          positive") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_diebold_mariano_test(
    const double* e1, size_t n1, const double* e2, size_t n2,
    const datamunge_stats_DieboldMarianoOptions* options, datamunge_stats_DieboldMarianoTest* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DIEBOLD_MARIANO_H */
