/** @file negative_binomial_regression_test.c
 *  @brief C tests of NB2 regression (datamunge/stats/negative_binomial_regression.h).
 */
#include <datamunge/stats/negative_binomial_regression.h>

#include "../check.h"

int main(void) {
  /* Overdispersed intercept-only counts: an interior dispersion with a (p + 1)^2 covariance. */
  const size_t over[12] = {0, 0, 1, 0, 9, 2, 0, 14, 1, 0, 7, 3};
  double ones[12];
  for (int i = 0; i < 12; ++i) ones[i] = 1;
  datamunge_stats_NegativeBinomialRegressionResult r;
  CHECK_OK(datamunge_stats_negative_binomial_regression(datamunge_cmat_f64_of(ones, 12, 1), over, 12, NULL, &r));
  CHECK(r.status == DATAMUNGE_STATS_NEGATIVE_BINOMIAL_CONVERGED && r.dispersion > 0);
  CHECK_NEAR(r.coefficients[0], log(37.0 / 12.0), 1e-6);
  CHECK(r.covariance_size == 2 && r.covariance[1] == r.covariance[2] && r.covariance[3] > 0);
  CHECK_NEAR(r.fitted[5], 37.0 / 12.0, 1e-5);
  datamunge_stats_NegativeBinomialRegressionResult_clear(&r);

  /* Underdispersed counts: the Poisson boundary with only the coefficient block. */
  const size_t flat[8] = {3, 3, 4, 3, 2, 3, 3, 4};
  CHECK_OK(datamunge_stats_negative_binomial_regression(datamunge_cmat_f64_of(ones, 8, 1), flat, 8, NULL, &r));
  CHECK(r.status == DATAMUNGE_STATS_NEGATIVE_BINOMIAL_POISSON_BOUNDARY && r.dispersion == 0);
  CHECK(r.covariance_size == 1);
  CHECK_NEAR(r.covariance[0], 1 / 25.0, 1e-9);
  CHECK_NEAR(r.coefficients[0], log(25.0 / 8.0), 1e-9);

  const double q[2] = {1, 1}, offset[2] = {0, log(2.0)};
  double mean[2];
  CHECK_OK(datamunge_stats_negative_binomial_regression_predict(r.coefficients, 1, datamunge_cmat_f64_of(q, 2, 1), offset,
                                                                2, mean));
  CHECK_NEAR(mean[1], 2 * mean[0], 1e-12);
  CHECK_STATUS(datamunge_stats_negative_binomial_regression_predict(r.coefficients, 1, datamunge_cmat_f64_of(q, 1, 2),
                                                                    NULL, 0, mean),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative_binomial_regression: invalid prediction design or offset");
  datamunge_stats_NegativeBinomialRegressionResult_clear(&r);

  const size_t zeros[4] = {0, 0, 0, 0};
  CHECK_STATUS(datamunge_stats_negative_binomial_regression(datamunge_cmat_f64_of(ones, 4, 1), zeros, 4, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative_binomial_regression: invalid input, or all counts are zero");
  const double zero_column[4] = {0, 0, 0, 0};
  CHECK_STATUS(datamunge_stats_negative_binomial_regression(datamunge_cmat_f64_of(zero_column, 4, 1), flat, 4, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative_binomial_regression: design has a zero column");
  return check_finish();
}
