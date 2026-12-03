/** @file dirichlet_regression_test.c
 *  @brief C tests for Dirichlet regression (dirichlet_regression.h). */
#include <datamunge/stats/dirichlet_regression.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Intercept-only fit on symmetric three-part compositions: equal fitted means of 1/3. */
  enum { N = 6, D = 3 };
  const double y[N * D] = {0.2, 0.3, 0.5, 0.3, 0.5, 0.2, 0.5, 0.2, 0.3, 0.25, 0.35, 0.4, 0.35, 0.4, 0.25, 0.4, 0.25, 0.35};
  double ones[N];
  for (int i = 0; i < N; ++i) ones[i] = 1;
  const datamunge_stats_DirichletRegressionOptions o = {0, 1, 200, 1e-10};
  datamunge_stats_DirichletRegression fit;
  CHECK_OK(datamunge_stats_dirichlet_regression(datamunge_cmat_f64_of(ones, N, 1), datamunge_cmat_f64_of(ones, N, 1),
                                                datamunge_cmat_f64_of(y, N, D), &o, &fit));
  CHECK(fit.converged && fit.parameters == 3 && !fit.compressed && fit.covariance_size == 3);
  for (int j = 0; j < D; ++j) CHECK_NEAR(fit.fitted_mean[j], 1.0 / 3, 1e-8);
  CHECK(fit.mean_coefficients[0] == 0 && isnan(fit.mean_standard_errors[0]));
  CHECK_NEAR(fit.aic, -2 * fit.log_likelihood + 6, 1e-12);
  CHECK(fit.fitted_precision[0] > 1 && isfinite(fit.precision_standard_errors[0]));
  double mean[D], precision[1], alpha[D];
  const double one[1] = {1};
  CHECK_OK(datamunge_stats_dirichlet_predict(datamunge_cmat_f64_of(fit.mean_coefficients, 1, D), fit.precision_coefficients, 1,
                                             0, datamunge_cmat_f64_of(one, 1, 1), datamunge_cmat_f64_of(one, 1, 1), mean,
                                             precision, alpha));
  CHECK_NEAR(mean[1], fit.fitted_mean[1], 1e-15);
  CHECK_NEAR(alpha[2], mean[2] * precision[0], 1e-15);
  datamunge_stats_DirichletRegression_clear(&fit);

  /* A zero part triggers the boundary compression. */
  double z[N * D];
  for (int i = 0; i < N * D; ++i) z[i] = y[i];
  z[0] = 0;
  CHECK_OK(datamunge_stats_dirichlet_regression(datamunge_cmat_f64_of(ones, N, 1), datamunge_cmat_f64_of(ones, N, 1),
                                                datamunge_cmat_f64_of(z, N, D), &o, &fit));
  CHECK(fit.compressed);
  datamunge_stats_DirichletRegression_clear(&fit);

  /* Errors. */
  const datamunge_stats_DirichletRegressionOptions bad = {3, 1, 200, 1e-10};
  CHECK_STATUS(datamunge_stats_dirichlet_regression(datamunge_cmat_f64_of(ones, N, 1), datamunge_cmat_f64_of(ones, N, 1),
                                                    datamunge_cmat_f64_of(y, N, D), &bad, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dirichlet_regression: base part out of range");
  CHECK_STATUS(datamunge_stats_dirichlet_predict(datamunge_cmat_f64_of(y, 1, D), one, 1, 0, datamunge_cmat_f64_of(ones, 1, 2),
                                                 datamunge_cmat_f64_of(one, 1, 1), mean, precision, alpha),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
