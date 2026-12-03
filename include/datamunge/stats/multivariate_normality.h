/** @file multivariate_normality.h
 *  @brief Affine-invariant tests of multivariate Gaussianity (Mardia, Henze-Zirkler).
 *
 *  C++: datamunge/stats/multivariate_normality.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_MULTIVARIATE_NORMALITY_H
#define DATAMUNGE_STATS_MULTIVARIATE_NORMALITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Mardia skewness and kurtosis statistics with their approximate reference tests. */
typedef struct datamunge_stats_MardiaTestResult {
  double skewness;             /**< Mean cubed whitened inner product. */
  double kurtosis;             /**< Mean fourth power of whitened lengths. */
  double skewness_chi_squared; /**< Chi-square reference statistic for skewness. */
  double skewness_df;          /**< Dimension-dependent chi-square degrees of freedom. */
  double skewness_p_value;     /**< Upper chi-square tail. */
  double kurtosis_z;           /**< Signed standard normal reference statistic for kurtosis. */
  double kurtosis_p_value;     /**< Two-sided normal tail. */
} datamunge_stats_MardiaTestResult;

/** @brief Henze-Zirkler statistic with a dimension-dependent lognormal reference law. */
typedef struct datamunge_stats_HenzeZirklerTestResult {
  double statistic;              /**< Henze-Zirkler statistic. */
  double bandwidth;              /**< Smoothing parameter determined by sample size and dimension. */
  double mean_log;               /**< Mean of the log reference statistic. */
  double standard_deviation_log; /**< Standard deviation on the log scale. */
  double p_value;                /**< Upper lognormal tail. */
} datamunge_stats_HenzeZirklerTestResult;

/** @brief Mardia's multivariate skewness and kurtosis tests.
 *  @param observations Finite rows (at least two more rows than columns).
 *  @param out Result.
 *  @return DATAMUNGE_OK; INVALID_ARGUMENT (bad dimensions or nonfinite data), DOMAIN_ERROR
 *          (constant feature or singular covariance), LENGTH_ERROR (workspace too large),
 *          RUNTIME_ERROR (factorization did not converge) or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mardia_test(datamunge_cmat_f64 observations,
                                                             datamunge_stats_MardiaTestResult* out);

/** @brief Henze-Zirkler test with lognormal calibration.
 *  @param observations Finite rows (at least two more rows than columns).
 *  @param out Result.
 *  @return As datamunge_stats_mardia_test(), plus RUNTIME_ERROR when the reference moments are
 *          not positive. */
DATAMUNGE_C_API datamunge_status datamunge_stats_henze_zirkler_test(datamunge_cmat_f64 observations,
                                                                    datamunge_stats_HenzeZirklerTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MULTIVARIATE_NORMALITY_H */
