/** @file tweedie_regression_test.c
 *  @brief C tests of Tweedie regression (datamunge/stats/tweedie_regression.h).
 */
#include <datamunge/stats/tweedie_regression.h>

#include "../check.h"

int main(void) {
  /* Fixed power, intercept only: the weighted mean is the fitted mean. */
  const double ones[5] = {1, 1, 1, 1, 1}, y[5] = {0, .5, 1, 2, 4}, w[5] = {1, 2, 1, 1, 1};
  datamunge_stats_TweedieRegressionOptions o = datamunge_stats_TweedieRegressionOptions_default();
  o.minimum_power = o.maximum_power = 1.5;
  o.weights = w;
  o.weights_size = 5;
  datamunge_stats_TweedieRegressionResult r;
  CHECK_OK(datamunge_stats_tweedie_regression(datamunge_cmat_f64_of(ones, 5, 1), y, 5, &o, &r));
  CHECK(r.status == DATAMUNGE_STATS_TWEEDIE_CONVERGED && r.power == 1.5);
  CHECK_NEAR(r.fitted_mean[0], 8.0 / 6, 1e-10);
  CHECK(r.covariance_size == 2 && r.covariance[1] == r.covariance[2]);
  CHECK(r.profile_size == 1 && r.profile[0].power == 1.5 && r.profile[0].log_likelihood == r.log_likelihood);
  CHECK(r.dispersion > 0);

  const double q[2] = {1, 1}, offset[2] = {0, log(3.0)};
  double mean[2];
  CHECK_OK(datamunge_stats_tweedie_regression_predict(r.coefficients, 1, datamunge_cmat_f64_of(q, 2, 1), offset, 2, mean));
  CHECK_NEAR(mean[1], 3 * mean[0], 1e-13);
  const double huge = -1e6;
  CHECK_STATUS(datamunge_stats_tweedie_regression_predict(&huge, 1, datamunge_cmat_f64_of(q, 1, 1), NULL, 0, mean),
               DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Tweedie regression: predicted mean rounds to zero");
  datamunge_stats_TweedieRegressionResult_clear(&r);

  /* Free power: a sorted profile of 33 grid points plus the optimum. */
  double x[24], yy[24];
  for (int i = 0; i < 12; ++i) {
    x[2 * i] = 1;
    x[2 * i + 1] = i / 11.0;
    yy[i] = (i % 3 == 0) ? 0 : 0.4 * (i % 5) + i / 6.0;
  }
  yy[12] = 0;
  CHECK_OK(datamunge_stats_tweedie_regression(datamunge_cmat_f64_of(x, 12, 2), yy, 12, NULL, &r));
  CHECK(r.profile_size >= 33 && r.power >= 1.01 && r.power <= 1.99);
  int sorted = 1, has_best = 0;
  for (size_t i = 0; i < r.profile_size; ++i) {
    if (i > 0 && r.profile[i - 1].power > r.profile[i].power) sorted = 0;
    if (r.profile[i].power == r.power) has_best = 1;
  }
  CHECK(sorted && has_best);
  datamunge_stats_TweedieRegressionResult_clear(&r);

  const double zeros[5] = {0, 0, 0, 0, 0};
  CHECK_STATUS(datamunge_stats_tweedie_regression(datamunge_cmat_f64_of(ones, 5, 1), zeros, 5, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tweedie regression: invalid response, design, or options");
  CHECK_STATUS(datamunge_stats_tweedie_regression(datamunge_cmat_f64_of(zeros, 5, 1), y, 5, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tweedie regression: zero design column");
  return check_finish();
}
