/** @file variance_test.h
 *  @brief F test and interval for a ratio of two variances (R var.test()).
 *
 *  C++: datamunge/stats/variance_test.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_VARIANCE_TEST_H
#define DATAMUNGE_STATS_VARIANCE_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief F test of var(x)/var(y) with a ratio confidence interval.
 *  @param x First sample.  @param nx Its length.  @param y Second sample.  @param ny Its length.
 *  @param alternative Tail.  @param conf_level Confidence in (0, 1).
 *  @param out Initialized result, replaced on success (left untouched on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("f_test_variance: each sample needs at least 2
 *          observations", "f_test_variance: positive finite variances required", the shared
 *          alternative/confidence/sample checks), a distribution error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_f_test_variance(const double* x, size_t nx, const double* y,
                                                                 size_t ny, datamunge_stats_Alternative alternative,
                                                                 double conf_level,
                                                                 datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_VARIANCE_TEST_H */
