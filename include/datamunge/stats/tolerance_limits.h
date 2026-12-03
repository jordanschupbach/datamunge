/** @file tolerance_limits.h
 *  @brief Statistical tolerance limits: normal-theory factors (exact two-sided integration, Howe's
 *         approximation, noncentral-t one-sided) and distribution-free order-statistic limits.
 *
 *  C++: datamunge/stats/tolerance_limits.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_TOLERANCE_LIMITS_H
#define DATAMUNGE_STATS_TOLERANCE_LIMITS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Which limits are wanted. */
typedef enum datamunge_stats_ToleranceSide {
  DATAMUNGE_STATS_TOLERANCE_TWO_SIDED = 0, /**< Central interval. */
  DATAMUNGE_STATS_TOLERANCE_LOWER = 1,     /**< Lower bound (upper limit +inf). */
  DATAMUNGE_STATS_TOLERANCE_UPPER = 2      /**< Upper bound (lower limit -inf). */
} datamunge_stats_ToleranceSide;

/** @brief Two-sided normal factor method. */
typedef enum datamunge_stats_NormalToleranceMethod {
  DATAMUNGE_STATS_NORMAL_TOLERANCE_EXACT = 0, /**< Numerical integration of the exact coverage. */
  DATAMUNGE_STATS_NORMAL_TOLERANCE_HOWE = 1   /**< Howe's (1969) approximation. */
} datamunge_stats_NormalToleranceMethod;

/** @brief Tolerance limits (C++ ToleranceInterval). */
typedef struct datamunge_stats_ToleranceInterval {
  double lower;               /**< Lower limit (-inf for an upper bound or infeasible request). */
  double upper;               /**< Upper limit (+inf for a lower bound or infeasible request). */
  double factor;              /**< Normal factor k (zero for distribution-free limits). */
  size_t lower_rank;          /**< 1-based order statistic of the lower limit (0 if none). */
  size_t upper_rank;          /**< 1-based order statistic of the upper limit (0 if none). */
  double achieved_confidence; /**< Confidence actually attained. */
  int feasible;               /**< Zero when the sample is too small for distribution-free limits. */
} datamunge_stats_ToleranceInterval;

/** @brief Normal tolerance factor k for n observations.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or a distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_normal_tolerance_factor(size_t n, double coverage, double confidence,
                                                                         datamunge_stats_ToleranceSide side,
                                                                         datamunge_stats_NormalToleranceMethod method,
                                                                         double* out);
/** @brief Normal tolerance limits mean -/+ k sd.  @return As above, or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_normal_tolerance_interval(
    const double* x, size_t n, double coverage, double confidence, datamunge_stats_ToleranceSide side,
    datamunge_stats_NormalToleranceMethod method, datamunge_stats_ToleranceInterval* out);
/** @brief Distribution-free (order statistic) tolerance limits.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_nonparametric_tolerance_interval(
    const double* x, size_t n, double coverage, double confidence, datamunge_stats_ToleranceSide side,
    datamunge_stats_ToleranceInterval* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TOLERANCE_LIMITS_H */
