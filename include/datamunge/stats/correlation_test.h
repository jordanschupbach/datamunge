/** @file correlation_test.h
 *  @brief Pearson and Spearman correlation tests (R cor.test()) and Kendall's tau counts by
 *         Knight's O(n log n) algorithm.
 *
 *  Test results are written into an initialized datamunge_stats_HypothesisTestResult, replaced
 *  on success and left untouched on failure.
 *
 *  C++: datamunge/stats/correlation_test.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_CORRELATION_TEST_H
#define DATAMUNGE_STATS_CORRELATION_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Kendall pair counts and tau-a / tau-b (C++ KendallTau). */
typedef struct datamunge_stats_KendallTau {
  long long concordant; /**< Pairs ordered the same way by x and y. */
  long long discordant; /**< Pairs ordered oppositely. */
  long long ties_x;     /**< Pairs tied in x only. */
  long long ties_y;     /**< Pairs tied in y only. */
  long long ties_xy;    /**< Pairs tied in both. */
  double    tau_a;      /**< (C - D) / (n choose 2). */
  double    tau_b;      /**< (C - D) / sqrt((n0 - n_x)(n0 - n_y)), 0 when undefined. */
} datamunge_stats_KendallTau;

/** @brief Pearson correlation t test with a Fisher-z confidence interval (n > 3).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pearson_correlation_test: x and y must have
 *          equal length >= 3", the shared confidence/sample/alternative checks,
 *          "correlation_test: constant sample"); a distribution error; or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pearson_correlation_test(
    const double* x, size_t nx, const double* y, size_t ny, datamunge_stats_Alternative alternative,
    double conf_level, datamunge_stats_HypothesisTestResult* out);

/** @brief Spearman rank correlation t test (average ranks for ties; no interval).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("spearman_correlation_test: x and y must have
 *          equal length >= 3", the shared sample/alternative checks, "correlation_test: constant
 *          sample"); a distribution error; or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_spearman_correlation_test(
    const double* x, size_t nx, const double* y, size_t ny, datamunge_stats_Alternative alternative,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Kendall's tau pair counts.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("kendall_tau: need two equal-length vectors of
 *          length >= 2", the check_sample() errors); or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kendall_tau(const double* x, size_t nx, const double* y, size_t ny,
                                                             datamunge_stats_KendallTau* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CORRELATION_TEST_H */
