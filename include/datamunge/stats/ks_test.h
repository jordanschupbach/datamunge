/** @file ks_test.h
 *  @brief One- and two-sample Kolmogorov-Smirnov tests (asymptotic p-values).
 *
 *  C++: datamunge/stats/ks_test.hpp wraps this API (std::function CDFs through a trampoline).
 */
#ifndef DATAMUNGE_STATS_KS_TEST_H
#define DATAMUNGE_STATS_KS_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One-sample KS test of @p x against a continuous reference CDF.
 *
 *  The CDF is evaluated once per observation in ascending order; each value must be in [0, 1]
 *  and no smaller than the previous one. An error status from @p cdf is returned unchanged.
 *  @param x At least two finite observations.  @param n Their count.
 *  @param cdf Reference CDF (context, x, out).  @param context Passed to @p cdf.
 *  @param alternative Tail.  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("KS: missing reference CDF",
 *          "KS: reference CDF must be nondecreasing and in [0, 1]", the shared checks), the CDF's
 *          error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ks_test_one_sample(const double* x, size_t n,
                                                                    datamunge_random_CdfFn cdf, void* context,
                                                                    datamunge_stats_Alternative alternative,
                                                                    datamunge_stats_HypothesisTestResult* out);

/** @brief One-sample KS test against Normal(mean, sd).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("KS: finite mean and positive finite sd required",
 *          the shared checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ks_test_one_sample_normal(const double* x, size_t n, double mean,
                                                                           double sd,
                                                                           datamunge_stats_Alternative alternative,
                                                                           datamunge_stats_HypothesisTestResult* out);

/** @brief One-sample KS test against Uniform(lower, upper).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ks_test_one_sample_uniform: upper must exceed lower",
 *          the shared checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ks_test_one_sample_uniform(
    const double* x, size_t n, double lower, double upper, datamunge_stats_Alternative alternative,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Two-sample KS test of the empirical CDFs of @p x and @p y.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the shared sample/alternative checks) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ks_test_two_sample(const double* x, size_t nx, const double* y,
                                                                    size_t ny, datamunge_stats_Alternative alternative,
                                                                    datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_KS_TEST_H */
