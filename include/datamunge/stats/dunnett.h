/** @file dunnett.h
 *  @brief Dunnett's many-to-one comparisons with a control (multivariate t single-step).
 *
 *  C++: datamunge/stats/dunnett.hpp (DunnettOptions, DunnettComparison, DunnettResult) wraps this API.
 */
#ifndef DATAMUNGE_STATS_DUNNETT_H
#define DATAMUNGE_STATS_DUNNETT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <datamunge/stats/mvn_probability.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of datamunge_stats_dunnett_test() (C++ DunnettOptions). */
typedef struct datamunge_stats_DunnettOptions {
  size_t control;                                    /**< Index of the control group. */
  datamunge_stats_Alternative alternative;           /**< Direction of each treatment-minus-control comparison. */
  double conf_level;                                 /**< Simultaneous coverage in (0, 1). */
  datamunge_stats_MvnProbabilityOptions integration; /**< Multivariate t integration controls. */
} datamunge_stats_DunnettOptions;

/** @brief One treatment-versus-control comparison (C++ DunnettComparison). */
typedef struct datamunge_stats_DunnettComparison {
  size_t treatment; /**< Index of the treatment group. */
  double estimate;  /**< Treatment mean minus control mean. */
  double std_error; /**< s * sqrt(1/n_j + 1/n_0). */
  double statistic; /**< estimate / std_error. */
  double p_value;   /**< Single-step adjusted p-value. */
  double conf_low;  /**< Lower simultaneous limit (-inf for Less). */
  double conf_high; /**< Upper simultaneous limit (+inf for Greater). */
} datamunge_stats_DunnettComparison;

/** @brief Scalar part of a Dunnett result (C++ DunnettResult without the comparisons). */
typedef struct datamunge_stats_DunnettResult {
  double critical_value;    /**< Quantile of the maximum (absolute) statistic. */
  double df;                /**< Error degrees of freedom N - k. */
  double pooled_sd;         /**< Pooled within-group standard deviation. */
  double integration_error; /**< Largest integration error estimate over all probability evaluations. */
} datamunge_stats_DunnettResult;

/** @brief The C++ defaults: control 0, two-sided, 0.95, integration abs_tol 1e-5, 2000000 points,
 *         12 shifts, seed 1. */
DATAMUNGE_C_API datamunge_stats_DunnettOptions datamunge_stats_DunnettOptions_default(void);

/** @brief Dunnett's test of every group against the control group.
 *  @param groups @p k pointers to the group samples.  @param sizes Size of each group.  @param k Group count.
 *  @param options Options (NULL for the defaults).
 *  @param comparisons Caller buffer of k - 1 comparisons, written in group order (contents unspecified
 *         on failure).  @param out Receives the scalar results.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("dunnett_test: need at least two groups and a valid
 *          control index", "dunnett_test: conf_level must be in (0, 1)", "dunnett_test: invalid alternative",
 *          "dunnett_test: every group must be nonempty and finite", "dunnett_test: need at least one error
 *          degree of freedom", "dunnett_test: pooled variance is zero"), a multivariate t error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dunnett_test(const double* const* groups, const size_t* sizes,
                                                              size_t k, const datamunge_stats_DunnettOptions* options,
                                                              datamunge_stats_DunnettComparison* comparisons,
                                                              datamunge_stats_DunnettResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DUNNETT_H */
