/** @file rmst.h
 *  @brief Restricted mean survival time (area under the Kaplan-Meier curve to a horizon) with a
 *         Greenwood-type standard error, and two-group comparisons.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages ("rmst: no
 *  observations", "rmst: times must be finite and nonnegative", "rmst: tau must be positive and at
 *  most the largest observed time", "rmst: confidence must be in (0, 1)", "rmst_compare: need one
 *  group per observation", "rmst_compare: need exactly two groups", or a normal quantile/cdf error);
 *  DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/rmst.hpp (RmstContrast, RmstEstimate, RmstComparison, rmst(),
 *  rmst_compare()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_RMST_H
#define DATAMUNGE_STATS_RMST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/survival.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A contrast between two restricted means (C++ RmstContrast). */
typedef struct datamunge_stats_RmstContrast {
  double estimate;       /**< Estimate on the natural scale. */
  double standard_error; /**< Standard error (on the log scale for ratios). */
  double lower;          /**< Lower interval end. */
  double upper;          /**< Upper interval end. */
  double p_value;        /**< Two-sided normal p-value for no difference. */
} datamunge_stats_RmstContrast;

/** @brief Restricted mean survival time to a horizon (C++ RmstEstimate). */
typedef struct datamunge_stats_RmstEstimate {
  double tau;            /**< Horizon. */
  double rmst;           /**< Area under the Kaplan-Meier curve from 0 to tau. */
  double standard_error; /**< Greenwood-type standard error (shared by RMST and RMTL). */
  double lower;          /**< Lower interval end for RMST. */
  double upper;          /**< Upper interval end for RMST. */
  double rmtl;           /**< Restricted mean time lost, tau - RMST. */
} datamunge_stats_RmstEstimate;

/** @brief Two-group comparison of restricted means (C++ RmstComparison). */
typedef struct datamunge_stats_RmstComparison {
  int groups[2];                                /**< Group labels in increasing order. */
  datamunge_stats_RmstEstimate arms[2];         /**< Per-group estimates. */
  datamunge_stats_RmstContrast difference;      /**< RMST(second) - RMST(first). */
  datamunge_stats_RmstContrast ratio;           /**< RMST(second) / RMST(first), log-scale interval. */
  datamunge_stats_RmstContrast time_lost_ratio; /**< RMTL(second) / RMTL(first), log-scale interval. */
} datamunge_stats_RmstComparison;

/** @brief Restricted mean survival time to @p tau (C++ rmst()).
 *  @param observations Right-censored records.  @param n Their number.
 *  @param tau Horizon in (0, largest observed time].  @param confidence Interval coverage in (0, 1).
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_rmst(const datamunge_stats_SurvivalObservation* observations, size_t n,
                                                     double tau, double confidence, datamunge_stats_RmstEstimate* out);

/** @brief Compares restricted mean survival between two groups (C++ rmst_compare()).
 *  @param observations Right-censored records.  @param n Their number.
 *  @param groups One label per observation, exactly two distinct.  @param n_groups Number of labels.
 *  @param tau Horizon.  @param confidence Interval coverage.  @param out Receives the comparison.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_rmst_compare(const datamunge_stats_SurvivalObservation* observations,
                                                             size_t n, const int* groups, size_t n_groups, double tau,
                                                             double confidence, datamunge_stats_RmstComparison* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RMST_H */
