/** @file test_common.h
 *  @brief Finite-domain checks and cancellation-free tails shared by the classical tests.
 *
 *  C++: datamunge/stats/detail/test_common.hpp (datamunge::stats::detail) wraps this API inline.
 */
#ifndef DATAMUNGE_STATS_DETAIL_TEST_COMMON_H
#define DATAMUNGE_STATS_DETAIL_TEST_COMMON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Extended-precision sample moments (C++ detail::TestMoments). */
typedef struct datamunge_stats_TestMoments {
  long double mean;     /**< Arithmetic mean. */
  long double variance; /**< Sample variance with n - 1 denominator. */
} datamunge_stats_TestMoments;

/** @brief Rejects unknown alternatives.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("hypothesis test: invalid alternative"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_check_alternative(datamunge_stats_Alternative a);

/** @brief Requires a finite confidence level strictly between 0 and 1.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("hypothesis test: require 0 < conf_level < 1"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_check_confidence(double level);

/** @brief Requires at least @p minimum finite observations.
 *  @param x Sample.  @param n Its length.  @param minimum Minimum count.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("hypothesis test: too few observations",
 *          "hypothesis test: observations must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_check_sample(const double* x, size_t n, size_t minimum);

/** @brief Long double mean and n - 1 variance of at least two finite observations.
 *  @return DATAMUNGE_OK or the check_sample(x, n, 2) error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_test_moments(const double* x, size_t n,
                                                                     datamunge_stats_TestMoments* out);

/** @brief Standard-normal p-value from erfc in the selected tail.
 *  @return DATAMUNGE_OK or the check_alternative() error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_normal_test_p(double z, datamunge_stats_Alternative a,
                                                                      double* out);

/** @brief Student-t p-value through the small lower tail.
 *  @return DATAMUNGE_OK, the check_alternative() error or the student_t_cdf() error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_student_test_p(double t, double df,
                                                                       datamunge_stats_Alternative a, double* out);

/** @brief Upper F tail P(F >= x) via the complementary incomplete-beta identity (0 at infinity).
 *  @return DATAMUNGE_OK or the regularized_incomplete_beta() error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_f_test_survival(double x, double df1, double df2,
                                                                        double* out);

/** @brief Upper chi-square tail P(X >= x) clamped to [0, 1] (0 at infinity, 1 at 0). */
DATAMUNGE_C_API double datamunge_stats_detail_chi_squared_test_survival(double x, double df);

/** @brief log(n choose k) in long double through lgammal. */
DATAMUNGE_C_API long double datamunge_stats_detail_test_log_choose(size_t n, size_t k);

/** @brief Exact binomial tail, or the probability-ordered two-sided sum (relative 1e-7 tolerance).
 *  @return DATAMUNGE_OK or the regularized_incomplete_beta() error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_binomial_test_p(size_t x, size_t n, double p,
                                                                        datamunge_stats_Alternative a, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DETAIL_TEST_COMMON_H */
