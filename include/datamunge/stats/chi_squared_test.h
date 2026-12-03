/** @file chi_squared_test.h
 *  @brief Pearson chi-square goodness-of-fit and independence tests (R chisq.test()) and the
 *         Cressie-Read power-divergence test.
 *
 *  Results are written into an initialized datamunge_stats_HypothesisTestResult, replaced on
 *  success and left untouched on failure.
 *
 *  C++: datamunge/stats/chi_squared_test.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_CHI_SQUARED_TEST_H
#define DATAMUNGE_STATS_CHI_SQUARED_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Chi-square test of fixed category probabilities.
 *  @param observed Counts (at least 2, finite, nonnegative, positive finite total).
 *  @param n Category count.  @param probabilities n positive probabilities summing to one within
 *         1e-10, or NULL / @p probability_count 0 for uniform.  @param probability_count Their count.
 *  @param out Result (statistic X-squared, parameter1 = n - 1, upper-tail p_value).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("chi_squared_goodness_of_fit: need at least 2
 *          categories", the check_sample() errors, "chi_squared: counts must be nonnegative",
 *          "chi_squared_goodness_of_fit: expected_probabilities size mismatch", "chi_squared:
 *          expected probabilities must be positive and finite", "chi_squared: probabilities must sum
 *          to one", "chi_squared: positive finite total required"); or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_chi_squared_goodness_of_fit(
    const double* observed, size_t n, const double* probabilities, size_t probability_count,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Cressie-Read power-divergence test (power 1 Pearson, 0 G, -1 reverse G).
 *  @param power Finite divergence power.  @param estimated_parameters Degrees of freedom removed
 *         from n - 1 (must leave at least one).
 *  @return As datamunge_stats_chi_squared_goodness_of_fit(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("power_divergence_test: invalid power or degrees of freedom"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_power_divergence_test(
    const double* observed, size_t n, const double* probabilities, size_t probability_count, double power,
    size_t estimated_parameters, datamunge_stats_HypothesisTestResult* out);

/** @brief Pearson chi-square test of independence for a row-major nrows x ncols table.
 *  @param correct Nonzero applies Yates' continuity correction to 2 x 2 tables.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("chi_squared_test_independence: need at least
 *          a 2x2 table", "chi_squared_test_independence: table size must equal nrows * ncols", the
 *          check_sample() errors, "chi_squared: counts must be nonnegative", "chi_squared: total
 *          overflow", "chi_squared: positive margins required"); or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_chi_squared_test_independence(
    const double* table, size_t size, size_t nrows, size_t ncols, int correct,
    datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CHI_SQUARED_TEST_H */
