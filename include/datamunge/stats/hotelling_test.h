/** @file hotelling_test.h
 *  @brief Hotelling T-squared tests for multivariate means (one-sample, paired, two-sample),
 *         computed from the singular values of the centered sample in long double.
 *
 *  C++: datamunge/stats/hotelling_test.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_HOTELLING_TEST_H
#define DATAMUNGE_STATS_HOTELLING_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Hotelling statistic and the equivalent central F reference test. */
typedef struct datamunge_stats_HotellingTestResult {
  double t_squared;      /**< Hotelling T-squared statistic. */
  double f_statistic;    /**< Equivalent F statistic. */
  size_t df_numerator;   /**< Number of mean coordinates tested. */
  size_t df_denominator; /**< Denominator degrees of freedom of the reference F law. */
  double p_value;        /**< Upper-tail F probability. */
} datamunge_stats_HotellingTestResult;

/** @brief One-sample test of the mean of @p observations (rows = cases) against @p null_mean
 *         (@p null_size values, 0 for the zero vector).
 *  @param mean_difference  Output, observations.cols values: the sample mean.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Hotelling T-squared: invalid sample or null
 *          vector", "...: insufficient covariance degrees of freedom"); DATAMUNGE_LENGTH_ERROR
 *          ("...: centered matrix exceeds storage capacity"); DATAMUNGE_OVERFLOW ("...: mean
 *          difference exceeds the finite reporting range"); DATAMUNGE_DOMAIN_ERROR ("...: covariance
 *          has a constant coordinate", "...: singular sample covariance"); DATAMUNGE_RUNTIME_ERROR
 *          ("...: centered sample factorization failed"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64 observations,
                                                                        const double* null_mean, size_t null_size,
                                                                        datamunge_stats_HotellingTestResult* out,
                                                                        double* mean_difference);

/** @brief Paired test of the mean of first - second against @p null_difference.
 *  @return As datamunge_stats_hotelling_t2_one_sample(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("Hotelling T-squared: incompatible paired samples"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_hotelling_t2_paired(datamunge_cmat_f64 first, datamunge_cmat_f64 second,
                                                                    const double* null_difference, size_t null_size,
                                                                    datamunge_stats_HotellingTestResult* out,
                                                                    double* mean_difference);

/** @brief Two independent samples with a pooled covariance.
 *  @return As datamunge_stats_hotelling_t2_one_sample(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("Hotelling T-squared: incompatible independent samples") and DATAMUNGE_LENGTH_ERROR
 *          ("Hotelling T-squared: total sample size exceeds the index range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_hotelling_t2_two_sample(datamunge_cmat_f64 first,
                                                                        datamunge_cmat_f64 second,
                                                                        const double* null_difference, size_t null_size,
                                                                        datamunge_stats_HotellingTestResult* out,
                                                                        double* mean_difference);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HOTELLING_TEST_H */
