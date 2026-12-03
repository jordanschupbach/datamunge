/** @file gee_test.c
 *  @brief C tests for generalized estimating equations (gee.h). */
#include <datamunge/stats/gee.h>

#include "../check.h"

#include <math.h>

static datamunge_stats_GEEOptions defaults(void) {
  datamunge_stats_GEEOptions o = {0, 0, 0, 0.0, NULL, 0, NULL, 0, NULL, 0, 100, 1e-9};
  return o;
}

int main(void) {
  /* Gaussian independence GEE equals OLS (Sxy = 33.5, Sxx = 17.5, means 2.5 and 6). */
  const double x[12] = {1, 0, 1, 1, 1, 2, 1, 3, 1, 4, 1, 5};
  const double y[6] = {1.5, 2.5, 5.5, 6.5, 9.5, 10.5};
  const size_t cl[6] = {0, 0, 1, 1, 2, 2};
  datamunge_stats_GEEOptions o = defaults();
  datamunge_stats_GEEFit fit;
  CHECK_OK(datamunge_stats_fit_gee(datamunge_cmat_f64_of(x, 6, 2), y, 6, cl, 6, &o, &fit));
  CHECK(fit.status == DATAMUNGE_STATS_GEE_CONVERGED);
  CHECK_NEAR(fit.coefficients[0], 6 - 2.5 * 33.5 / 17.5, 1e-12);
  CHECK_NEAR(fit.coefficients[1], 33.5 / 17.5, 1e-12);
  CHECK(fit.correlation_parameter == 0);
  CHECK(fit.covariance_size == 2);
  CHECK(fit.model_covariance[1] == fit.model_covariance[2]);
  double prediction[1];
  const double z[2] = {1, 10};
  CHECK_OK(datamunge_stats_gee_predict(fit.family, fit.coefficients, fit.p, datamunge_cmat_f64_of(z, 1, 2), NULL, 0, prediction));
  CHECK_NEAR(prediction[0], fit.coefficients[0] + 10 * fit.coefficients[1], 1e-12);
  datamunge_stats_GEEFit_clear(&fit);

  /* Poisson exchangeable fit runs and keeps a valid working correlation. */
  const double counts[6] = {1, 2, 2, 4, 5, 9};
  o.family = DATAMUNGE_STATS_GEE_POISSON;
  o.correlation = DATAMUNGE_STATS_GEE_EXCHANGEABLE;
  CHECK_OK(datamunge_stats_fit_gee(datamunge_cmat_f64_of(x, 6, 2), counts, 6, cl, 6, &o, &fit));
  CHECK(fit.dispersion == 1);
  CHECK(fit.correlation_parameter >= -0.99 && fit.correlation_parameter <= 0.99);
  datamunge_stats_GEEFit_clear(&fit);

  /* Errors. */
  const size_t one[6] = {0, 0, 0, 0, 0, 0};
  o = defaults();
  CHECK_STATUS(datamunge_stats_fit_gee(datamunge_cmat_f64_of(x, 6, 2), y, 6, one, 6, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GEE: need two or more clusters");
  o.family = DATAMUNGE_STATS_GEE_POISSON;
  CHECK_STATUS(datamunge_stats_fit_gee(datamunge_cmat_f64_of(x, 6, 2), y, 6, cl, 6, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GEE: counts outside their admissible domain");
  o.family = 7;
  CHECK_STATUS(datamunge_stats_fit_gee(datamunge_cmat_f64_of(x, 6, 2), y, 6, cl, 6, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GEE: invalid family, correlation, dimensions, or controls");
  CHECK_STATUS(datamunge_stats_gee_predict(0, y, 1, datamunge_cmat_f64_of(z, 1, 2), NULL, 0, prediction), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GEE: invalid prediction shape or values");
  return check_finish();
}
