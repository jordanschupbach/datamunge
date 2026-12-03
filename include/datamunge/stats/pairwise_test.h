/** @file pairwise_test.h
 *  @brief Pairwise t tests over every pair of groups, with p-value adjustment (R's
 *         pairwise.t.test).
 *
 *  C++: datamunge/stats/pairwise_test.hpp wraps this API; grouping by label and the result
 *  DataFrame stay in C++.
 */
#ifndef DATAMUNGE_STATS_PAIRWISE_TEST_H
#define DATAMUNGE_STATS_PAIRWISE_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <datamunge/stats/p_adjust.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caller-owned output columns of datamunge_stats_pairwise_t_test_groups(), each with
 *         k (k - 1) / 2 entries. */
typedef struct datamunge_stats_PairwiseTTestColumns {
  double* estimate;   /**< mean(group1) - mean(group2). */
  double* statistic;  /**< t statistic. */
  double* df;         /**< Degrees of freedom. */
  double* p_value;    /**< Unadjusted p-value. */
  double* p_adjusted; /**< Adjusted p-value. */
} datamunge_stats_PairwiseTTestColumns;

/** @brief Pairwise t tests of @p k groups. Row order follows R: for groups i < j the row compares
 *         group1 = j against group2 = i, ordered by i then j.
 *  @param samples   Group samples (@p k pointers).
 *  @param sizes     Group sizes.
 *  @param k         Number of groups.
 *  @param method    p-value adjustment.
 *  @param pool_sd   Nonzero to pool the standard deviation over all groups (else Welch tests).
 *  @param alternative Tail for group1 - group2.
 *  @param out       Output columns.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hypothesis test: invalid alternative",
 *          "pairwise_t_test: need at least two groups", the sample checks,
 *          "pairwise_t_test: no residual degrees of freedom", "pairwise_t_test: pooled variance must
 *          be positive and finite", the t-test errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pairwise_t_test_groups(const double* const* samples,
                                                                       const size_t* sizes, size_t k,
                                                                       datamunge_stats_PAdjustMethod method,
                                                                       int pool_sd,
                                                                       datamunge_stats_Alternative alternative,
                                                                       const datamunge_stats_PairwiseTTestColumns* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PAIRWISE_TEST_H */
