/** @file wilcoxon_test.h
 *  @brief Wilcoxon signed-rank and rank-sum tests (normal approximation, tie and continuity corrections).
 *
 *  C++: datamunge/stats/wilcoxon_test.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_WILCOXON_TEST_H
#define DATAMUNGE_STATS_WILCOXON_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Signed-rank test of location @p mu (statistic V = W+, estimate1 = mu).
 *  @param x Finite sample.  @param n Its length.  @param mu Finite null location.  @param alternative Tail.
 *  @param out Initialized result, replaced on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("wilcoxon: mu must be finite",
 *          "wilcoxon: rank variance is zero", the shared sample/alternative checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_wilcoxon_signed_rank_test(const double* x, size_t n, double mu,
                                                                           datamunge_stats_Alternative alternative,
                                                                           datamunge_stats_HypothesisTestResult* out);

/** @brief Rank-sum (Mann-Whitney) test; statistic W = rank sum of x minus nx(nx+1)/2.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("wilcoxon: rank variance is zero", the shared
 *          sample/alternative checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_wilcoxon_rank_sum_test(const double* x, size_t nx, const double* y,
                                                                        size_t ny,
                                                                        datamunge_stats_Alternative alternative,
                                                                        datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_WILCOXON_TEST_H */
