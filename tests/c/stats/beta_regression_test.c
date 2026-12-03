/* C tests for stats/beta_regression.h. */
#include <datamunge/stats/beta_regression.h>

#include "../check.h"

int main(void) {
  /* Intercept-only mean and precision: the fitted mean is the ML beta mean. */
  double x[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  const double y[8] = {0.2, 0.35, 0.4, 0.5, 0.55, 0.6, 0.3, 0.45};
  const double bad[8] = {0.2, 0.35, 0.4, 0.5, 0.55, 0.6, 0.3, 1.0};
  double zero[8] = {0};
  const double w[8] = {1, 2, 1, 2, 1, 2, 1, 2};
  datamunge_stats_BetaRegressionResult r = {0};
  double mean[2], prec[2];
  double newx[2] = {1, 1};
  size_t i;
  const datamunge_cmat_f64 X = datamunge_cmat_f64_of(x, 8, 1);

  CHECK_OK(datamunge_stats_beta_regression(X, X, y, 8, NULL, 0, 200, 1e-9, &r));
  CHECK(r.status == DATAMUNGE_STATS_BETA_REGRESSION_CONVERGED);
  CHECK(r.mean_size == 1 && r.precision_size == 1 && r.n == 8 && r.covariance_size == 2);
  CHECK(r.fitted_mean[0] > 0.3 && r.fitted_mean[0] < 0.5 && r.fitted_precision[0] > 1);
  for (i = 1; i < 8; ++i) CHECK(r.fitted_mean[i] == r.fitted_mean[0]);
  CHECK(r.covariance[0] > 0 && r.covariance[3] > 0 && r.covariance[1] == r.covariance[2]);
  CHECK(isfinite(r.log_likelihood));
  CHECK_OK(datamunge_stats_beta_regression_predict(datamunge_cmat_f64_of(newx, 2, 1), datamunge_cmat_f64_of(newx, 2, 1),
                                                   r.mean_coefficients, 1, r.precision_coefficients, 1, mean, prec));
  CHECK_NEAR(mean[0], r.fitted_mean[0], 0.0);
  CHECK_NEAR(prec[1], r.fitted_precision[0], 0.0);
  CHECK_STATUS(datamunge_stats_beta_regression_predict(datamunge_cmat_f64_of(newx, 1, 2), X, r.mean_coefficients, 1,
                                                       r.precision_coefficients, 1, mean, prec),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "beta regression: incompatible prediction inputs");
  datamunge_stats_BetaRegressionResult_clear(&r);
  CHECK(r.mean_coefficients == NULL);

  CHECK_OK(datamunge_stats_beta_regression(X, X, y, 8, w, 8, 200, 1e-9, &r));
  CHECK(r.status == DATAMUNGE_STATS_BETA_REGRESSION_CONVERGED);
  datamunge_stats_BetaRegressionResult_clear(&r);

  CHECK_STATUS(datamunge_stats_beta_regression(X, X, bad, 8, NULL, 0, 200, 1e-9, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "beta regression: invalid design, response, weight or control");
  CHECK_STATUS(datamunge_stats_beta_regression(X, X, y, 8, NULL, 0, 0, 1e-9, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_beta_regression(datamunge_cmat_f64_of(zero, 8, 1), X, y, 8, NULL, 0, 200, 1e-9, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "beta regression: design contains a zero column");
  datamunge_stats_BetaRegressionResult_clear(NULL);
  return check_finish();
}
