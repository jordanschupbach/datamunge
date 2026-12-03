/** @file robust_tests.h
 *  @brief Robust two-sample tests: Yuen's trimmed-mean t test, the Brunner-Munzel test and
 *         Cliff's delta.
 *
 *  C++: datamunge/stats/robust_tests.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_ROBUST_TESTS_H
#define DATAMUNGE_STATS_ROBUST_TESTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Yuen's unequal-variance trimmed-mean t test.
 *  @param x First sample.  @param nx Its length.
 *  @param y Second sample.  @param ny Its length.
 *  @param trim Fraction trimmed from each tail, in [0, 0.5).
 *  @param alternative Tail of the test.
 *  @param conf_level Confidence level of the interval for the difference, in (0, 1).
 *  @param result Receives the result (initialize with datamunge_stats_HypothesisTestResult_init();
 *         release with datamunge_stats_HypothesisTestResult_clear()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (bad alternative or level, trimming errors,
 *          "yuen_test: need at least two retained observations per group",
 *          "yuen_test: standard error must be positive and finite"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_yuen_test(const double* x, size_t nx, const double* y, size_t ny,
                                                           double trim, datamunge_stats_Alternative alternative,
                                                           double conf_level,
                                                           datamunge_stats_HypothesisTestResult* result);

/** @brief Brunner-Munzel test of P(X > Y) + P(X = Y) / 2 = 1/2 with a Student t reference.
 *  @param x First sample (at least two finite values).  @param nx Its length.
 *  @param y Second sample (at least two finite values).  @param ny Its length.
 *  @param alternative Tail of the test.
 *  @param result Receives the result (estimate1 is the superiority probability).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (sample checks,
 *          "brunner_munzel_test: rank-placement variance is zero"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_brunner_munzel_test(const double* x, size_t nx, const double* y,
                                                                     size_t ny, datamunge_stats_Alternative alternative,
                                                                     datamunge_stats_HypothesisTestResult* result);

/** @brief Cliff's delta with its rank-placement standard error (C++ CliffsDeltaResult). */
typedef struct datamunge_stats_CliffsDeltaResult {
  double estimate;             /**< P(X > Y) - P(X < Y), between -1 and 1. */
  double standard_error;       /**< Standard error from the two rank-placement variances. */
  int has_confidence_interval; /**< Whether the bounds were computed (positive variance). */
  double lower;                /**< Lower confidence bound (if has_confidence_interval). */
  double upper;                /**< Upper confidence bound (if has_confidence_interval). */
} datamunge_stats_CliffsDeltaResult;

/** @brief Cliff's delta with a Student t interval clipped to [-1, 1].
 *  @param x First sample (at least two finite values).  @param nx Its length.
 *  @param y Second sample (at least two finite values).  @param ny Its length.
 *  @param conf_level Confidence level in (0, 1).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cliffs_delta(const double* x, size_t nx, const double* y, size_t ny,
                                                              double conf_level, datamunge_stats_CliffsDeltaResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ROBUST_TESTS_H */
