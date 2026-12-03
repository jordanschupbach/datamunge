/** @file hotelling_test_test.c
 *  @brief C tests for the Hotelling T-squared tests (hotelling_test.h). */
#include <datamunge/stats/hotelling_test.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_HotellingTestResult r;
  double mean[2];
  /* One sample (1, 2, 3): mean 2, variance 1, t = 2 sqrt(3), T^2 = 12, F(1, 2) = 12. */
  const double x[3] = {1, 2, 3};
  CHECK_OK(datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64_of(x, 3, 1), NULL, 0, &r, mean));
  CHECK_NEAR(r.t_squared, 12, 1e-12);
  CHECK_NEAR(r.f_statistic, 12, 1e-12);
  CHECK(r.df_numerator == 1 && r.df_denominator == 2);
  CHECK_NEAR(mean[0], 2, 1e-15);
  /* P(F(1,2) > 12) = P(|t_2| > sqrt 12) = 1 - sqrt(12 / 14). */
  CHECK_NEAR(r.p_value, 1 - sqrt(12.0 / 14.0), 1e-12);
  const double null_mean[1] = {2};
  CHECK_OK(datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64_of(x, 3, 1), null_mean, 1, &r, mean));
  CHECK_NEAR(r.t_squared, 0, 1e-15);
  CHECK_NEAR(r.p_value, 1, 1e-12);

  /* Paired: differences (1, 2, 3) again. */
  const double a[3] = {2, 4, 6}, b[3] = {1, 2, 3};
  CHECK_OK(datamunge_stats_hotelling_t2_paired(datamunge_cmat_f64_of(a, 3, 1), datamunge_cmat_f64_of(b, 3, 1), NULL, 0,
                                               &r, mean));
  CHECK_NEAR(r.t_squared, 12, 1e-12);

  /* Two-sample, p = 1: equals the pooled t statistic squared. */
  const double s1[3] = {1, 2, 3}, s2[3] = {4, 5, 6};
  CHECK_OK(datamunge_stats_hotelling_t2_two_sample(datamunge_cmat_f64_of(s1, 3, 1), datamunge_cmat_f64_of(s2, 3, 1),
                                                   NULL, 0, &r, mean));
  /* t = -3 / sqrt(1 * (1/3 + 1/3)) */
  CHECK_NEAR(r.t_squared, 9 / (2.0 / 3.0), 1e-12);
  CHECK(r.df_denominator == 4);
  CHECK_NEAR(mean[0], -3, 1e-15);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64_of(x, 1, 1), NULL, 0, &r, mean),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hotelling T-squared: invalid sample or null vector");
  const double x2[4] = {1, 2, 3, 4};
  CHECK_STATUS(datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64_of(x2, 2, 2), NULL, 0, &r, mean),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hotelling T-squared: insufficient covariance degrees of freedom");
  const double flat[3] = {5, 5, 5};
  CHECK_STATUS(datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64_of(flat, 3, 1), NULL, 0, &r, mean),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Hotelling T-squared: covariance has a constant coordinate");
  const double collinear[8] = {1, 2, 2, 4, 3, 6, 5, 10};
  CHECK_STATUS(datamunge_stats_hotelling_t2_one_sample(datamunge_cmat_f64_of(collinear, 4, 2), NULL, 0, &r, mean),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Hotelling T-squared: singular sample covariance");
  CHECK_STATUS(datamunge_stats_hotelling_t2_paired(datamunge_cmat_f64_of(a, 3, 1), datamunge_cmat_f64_of(b, 2, 1), NULL,
                                                   0, &r, mean),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hotelling T-squared: incompatible paired samples");
  return check_finish();
}
