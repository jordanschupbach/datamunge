/** @file hodges_lehmann.h
 *  @brief Hodges–Lehmann location and shift estimates with distribution-free confidence intervals
 *         from the Wilcoxon signed-rank and Mann–Whitney null distributions (as R's wilcox.test).
 *
 *  C++: datamunge/stats/hodges_lehmann.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_HODGES_LEHMANN_H
#define DATAMUNGE_STATS_HODGES_LEHMANN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Reference distribution of the interval. */
typedef enum datamunge_stats_HodgesLehmannInterval {
  DATAMUNGE_STATS_HODGES_LEHMANN_AUTOMATIC = 0, /**< Exact below 50 values per sample without ties, else normal. */
  DATAMUNGE_STATS_HODGES_LEHMANN_EXACT = 1,     /**< Exact null distribution (continuous data). */
  DATAMUNGE_STATS_HODGES_LEHMANN_NORMAL = 2     /**< Continuity-corrected normal approximation. */
} datamunge_stats_HodgesLehmannInterval;

/** @brief Options (C++ defaults: 0.95, two-sided, automatic). */
typedef struct datamunge_stats_HodgesLehmannOptions {
  double conf_level;                            /**< Nominal coverage in (0, 1). */
  datamunge_stats_Alternative alternative;      /**< Two-sided, or a one-sided bound. */
  datamunge_stats_HodgesLehmannInterval method; /**< Reference distribution. */
} datamunge_stats_HodgesLehmannOptions;

/** @brief Estimate and order-statistic interval. */
typedef struct datamunge_stats_HodgesLehmannResult {
  double estimate;            /**< Median of the Walsh averages or of the pairwise differences. */
  double conf_int_lower;      /**< Lower bound; -Inf for ALTERNATIVE_LESS. */
  double conf_int_upper;      /**< Upper bound; +Inf for ALTERNATIVE_GREATER. */
  double achieved_conf_level; /**< Coverage of the chosen order statistics under the reference null. */
  size_t pair_count;          /**< Number of Walsh averages or differences. */
  size_t lower_rank;          /**< One-based order statistic of the lower bound (0 when unbounded). */
  size_t upper_rank;          /**< One-based order statistic of the upper bound (0 when unbounded). */
  int exact;                  /**< Nonzero when the exact null was used. */
} datamunge_stats_HodgesLehmannResult;

/** @brief One-sample Hodges–Lehmann estimate (median of Walsh averages) of @p n values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("hodges_lehmann: conf_level must be in (0, 1)",
 *          "hodges_lehmann: invalid alternative", "hodges_lehmann_location: need at least two values",
 *          "hodges_lehmann: x must be finite", "hodges_lehmann_location: exact interval supports at
 *          most 1000 values") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hodges_lehmann_location(
    const double* x, size_t n, const datamunge_stats_HodgesLehmannOptions* options,
    datamunge_stats_HodgesLehmannResult* out);

/** @brief Two-sample Hodges–Lehmann shift (median of x_i - y_j).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (option errors, "hodges_lehmann_shift: both
 *          samples must be nonempty", "hodges_lehmann: x must be finite", "hodges_lehmann: y must be
 *          finite", "hodges_lehmann_shift: exact interval supports at most 40000 differences") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hodges_lehmann_shift(
    const double* x, size_t m, const double* y, size_t n, const datamunge_stats_HodgesLehmannOptions* options,
    datamunge_stats_HodgesLehmannResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HODGES_LEHMANN_H */
