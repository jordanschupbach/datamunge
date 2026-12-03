/** @file t_test.h
 *  @brief One-sample, two-sample (pooled or Welch) and paired Student t tests.
 *
 *  C++: datamunge/stats/t_test.hpp wraps this API. Results fill a caller-initialized
 *  datamunge_stats_HypothesisTestResult (release with datamunge_stats_HypothesisTestResult_clear()).
 */
#ifndef DATAMUNGE_STATS_T_TEST_H
#define DATAMUNGE_STATS_T_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One-sample t test of mean @p mu with a Student confidence interval.
 *  @param x Sample (at least two finite observations).  @param n Its length.
 *  @param mu Finite null mean.  @param alternative Tail.  @param conf_level Confidence in (0, 1).
 *  @param out Result (its method label is replaced; numeric fields are overwritten).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("t_test: mu must be finite",
 *          "t_test: need at least 2 observations", "t_test: standard error must be positive and finite",
 *          the shared alternative/confidence/sample checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_t_test_one_sample(const double* x, size_t n, double mu,
                                                                   datamunge_stats_Alternative alternative,
                                                                   double conf_level,
                                                                   datamunge_stats_HypothesisTestResult* out);

/** @brief Two-sample t test (pooled when @p equal_variance, else Welch) of mean(x) - mean(y).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("t_test: need at least 2 observations",
 *          "t_test: standard error must be positive and finite", "t_test: mean difference overflow",
 *          the shared checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_t_test_two_sample(const double* x, size_t nx, const double* y,
                                                                   size_t ny, int equal_variance,
                                                                   datamunge_stats_Alternative alternative,
                                                                   double conf_level,
                                                                   datamunge_stats_HypothesisTestResult* out);

/** @brief Paired t test: one-sample test of x - y against zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("t_test_paired: x and y must have the same length",
 *          the one-sample errors) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_t_test_paired(const double* x, const double* y, size_t nx, size_t ny,
                                                               datamunge_stats_Alternative alternative,
                                                               double conf_level,
                                                               datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_T_TEST_H */
