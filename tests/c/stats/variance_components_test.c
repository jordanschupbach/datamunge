/** @file variance_components_test.c
 *  @brief C tests for variance-components fitting. */
#include <datamunge/stats/variance_components.h>

#include "../check.h"

int main(void) {
  /* Balanced one-way layout: 6 groups of 4, intercept-only fixed part. */
  enum { G = 6, R = 4, N = G * R };
  static const double effects[G] = {-2.1, 1.4, 0.3, -0.8, 2.6, -1.2};
  static const double noise[R] = {0.5, -0.3, 0.1, -0.4};
  double x[N], z[N * G], y[N];
  for (int i = 0; i < N; ++i) {
    x[i] = 1;
    for (int g = 0; g < G; ++g) z[i * G + g] = (i / R == g);
    y[i] = 10 + effects[i / R] + noise[i % R] * (1 + 0.1 * (i / R));
  }
  datamunge_cmat_f64 X = datamunge_cmat_f64_of(x, N, 1), Z = datamunge_cmat_f64_of(z, N, G);
  datamunge_stats_VarianceComponentsOptions o = datamunge_stats_VarianceComponentsOptions_default();
  CHECK(o.reml == 1 && o.max_iterations == 200 && o.tolerance == 1e-9);
  datamunge_stats_VarianceComponentsFit fit;
  CHECK_OK(datamunge_stats_fit_variance_components(X, y, N, &Z, 1, NULL, &fit));
  CHECK(fit.status == DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED && fit.reml == 1);
  CHECK(fit.p == 1 && fit.blocks == 1 && fit.effect_counts[0] == G && fit.n == N);
  /* Balanced design: the REML intercept is the grand mean. */
  double mean = 0;
  for (int i = 0; i < N; ++i) mean += y[i] / N;
  CHECK_NEAR(fit.coefficients[0], mean, 1e-9);
  CHECK(fit.variances[0] > 1 && fit.residual_variance > 0 && fit.residual_variance < 1);
  CHECK(fit.covariance[0] > 0);
  /* Modes sum to zero and shrink toward zero. */
  double sum = 0;
  for (int g = 0; g < G; ++g) sum += fit.effects[0][g];
  CHECK_NEAR(sum, 0, 1e-9);
  CHECK(fabs(fit.effects[0][4]) < 2.6 + 0.5);
  double pred[N];
  CHECK_OK(datamunge_stats_variance_components_predict(fit.coefficients, 1, (const double* const*)fit.effects,
                                                       fit.effect_counts, 1, X, &Z, 1, pred));
  for (int i = 0; i < N; ++i) CHECK(pred[i] == fit.fitted[i]);
  CHECK_OK(datamunge_stats_variance_components_predict(fit.coefficients, 1, (const double* const*)fit.effects,
                                                       fit.effect_counts, 1, X, NULL, 0, pred));
  CHECK(pred[0] == fit.coefficients[0]);
  CHECK_STATUS(datamunge_stats_variance_components_predict(fit.coefficients, 1, (const double* const*)fit.effects,
                                                           fit.effect_counts, 1, Z, NULL, 0, pred),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variance components: incompatible prediction design");
  const double reml_ll = fit.log_likelihood;
  datamunge_stats_VarianceComponentsFit_clear(&fit);
  CHECK(fit.coefficients == NULL);

  o.reml = 0;
  CHECK_OK(datamunge_stats_fit_variance_components(X, y, N, &Z, 1, &o, &fit));
  CHECK(fit.reml == 0 && fit.log_likelihood != reml_ll);
  CHECK_NEAR(fit.coefficients[0], mean, 1e-9);
  datamunge_stats_VarianceComponentsFit_clear(&fit);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_fit_variance_components(X, y, N - 1, &Z, 1, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variance components: invalid fixed design, response or controls");
  datamunge_cmat_f64 Zbad = datamunge_cmat_f64_of(z, N - G, G);
  CHECK_STATUS(datamunge_stats_fit_variance_components(X, y, N, &Zbad, 1, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variance components: invalid random design");
  /* A random block equal to the intercept is not identifiable under REML. */
  datamunge_cmat_f64 Zone = datamunge_cmat_f64_of(x, N, 1);
  CHECK_STATUS(datamunge_stats_fit_variance_components(X, y, N, &Zone, 1, NULL, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variance components: a block has no identifiable variance");
  return check_finish();
}
