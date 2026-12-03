/** @file normality_tests.h
 *  @brief Omnibus moment tests for normally distributed observations (D'Agostino-Pearson K^2
 *         and Jarque-Bera).
 *
 *  C++: datamunge/stats/normality_tests.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_NORMALITY_TESTS_H
#define DATAMUNGE_STATS_NORMALITY_TESTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Normality statistic with separate skewness and kurtosis contributions (C++ MomentNormalityResult). */
typedef struct datamunge_stats_MomentNormalityResult {
  double statistic;             /**< Sum of the two nonnegative components. */
  double p_value;               /**< Upper tail under chi-square with two degrees of freedom. */
  double skewness_contribution; /**< Contribution associated with skewness. */
  double kurtosis_contribution; /**< Contribution associated with kurtosis. */
} datamunge_stats_MomentNormalityResult;

/** @brief D'Agostino-Pearson K^2 test (D'Agostino skewness and Anscombe-Glynn kurtosis transforms).
 *  @param values Observations.
 *  @param n Number of observations, at least eight.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for fewer than eight observations or the
 *          errors of datamunge_stats_sample_shape(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_dagostino_pearson_test(const double* values, size_t n,
                                                                        datamunge_stats_MomentNormalityResult* out);

/** @brief Jarque-Bera test n b1 / 6 + n (b2 - 3)^2 / 24.
 *  @param values Observations.
 *  @param n Number of observations.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, or the errors of datamunge_stats_sample_shape(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_jarque_bera_test(const double* values, size_t n,
                                                                  datamunge_stats_MomentNormalityResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NORMALITY_TESTS_H */
