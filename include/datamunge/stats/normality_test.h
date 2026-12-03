/** @file normality_test.h
 *  @brief Shapiro-Francia normality test with Royston's normal approximation.
 *
 *  C++: datamunge/stats/normality_test.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_NORMALITY_TEST_H
#define DATAMUNGE_STATS_NORMALITY_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Shapiro-Francia W' (squared correlation with Blom normal scores) and its upper-tail p-value.
 *  @param x Between 5 and 5000 finite observations.  @param n Their count.
 *  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("shapiro_francia_test: at most 5000 observations",
 *          "shapiro_francia_test: sample is constant", the shared sample check) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_shapiro_francia_test(const double* x, size_t n,
                                                                      datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NORMALITY_TEST_H */
