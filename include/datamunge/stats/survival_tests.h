/** @file survival_tests.h
 *  @brief Weighted (Fleming-Harrington G-rho,gamma) log-rank tests of equal survival across
 *         groups, optionally stratified.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("survival_group_test: need one group (and stratum) per observation", "survival_group_test:
 *  weight exponents must be finite and nonnegative", "survival_group_test: times must be finite and
 *  nonnegative", "survival_group_test: need at least two groups", "survival_group_test: covariance
 *  of observed minus expected is singular"); DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/survival_tests.hpp (SurvivalGroupTestOptions, SurvivalGroupTest,
 *  survival_group_test()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_SURVIVAL_TESTS_H
#define DATAMUNGE_STATS_SURVIVAL_TESTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/survival.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options of datamunge_stats_survival_group_test() (C++ SurvivalGroupTestOptions). */
typedef struct datamunge_stats_SurvivalGroupTestOptions {
  double rho;        /**< Weight exponent on S(t-) (0: log-rank, 1: Peto-Peto/Prentice). */
  double gamma;      /**< Weight exponent on 1 - S(t-). */
  const int* strata; /**< Stratum label per observation, or NULL when n_strata is 0. */
  size_t n_strata;   /**< Number of stratum labels (0: one stratum). */
} datamunge_stats_SurvivalGroupTestOptions;

/** @brief Result of a weighted log-rank test (C++ SurvivalGroupTest); arrays are
 *         library-allocated and released by datamunge_stats_SurvivalGroupTest_clear(). */
typedef struct datamunge_stats_SurvivalGroupTest {
  size_t n_groups;           /**< Number of distinct groups g. */
  int* groups;               /**< g group labels in increasing order. */
  double* observed;          /**< g weighted observed events, summed over strata. */
  double* expected;          /**< g weighted expected events under the null. */
  double* variance;          /**< g x g row-major covariance of observed minus expected. */
  double chi_square;         /**< Quadratic form over groups with positive expectation. */
  size_t degrees_of_freedom; /**< Number of such groups minus one. */
  double p_value;            /**< Upper chi-square tail. */
} datamunge_stats_SurvivalGroupTest;

/** @brief Releases the arrays of a result and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_SurvivalGroupTest_clear(datamunge_stats_SurvivalGroupTest* result);

/** @brief Weighted log-rank test of equal survival across groups, as R's `survdiff`
 *         (C++ survival_group_test()).
 *  @param observations Right-censored records.  @param n Their number.
 *  @param groups Group label per observation.  @param n_labels Number of labels (must be n).
 *  @param options Weight exponents and optional strata (NULL: log-rank, one stratum).
 *  @param out Receives the result (empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_survival_group_test(
    const datamunge_stats_SurvivalObservation* observations, size_t n, const int* groups, size_t n_labels,
    const datamunge_stats_SurvivalGroupTestOptions* options, datamunge_stats_SurvivalGroupTest* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVIVAL_TESTS_H */
