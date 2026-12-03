/** @file normal_models_test.c
 *  @brief C tests for datamunge/bayes/normal_models.h. */
#include <datamunge/bayes/normal_models.h>

#include "../check.h"

int main(void) {
  /* Two unit-variance observations with a flat prior: mean of y, sd 1/sqrt(2). */
  const double y[2] = {1.0, 3.0}, s[2] = {1.0, 1.0};
  datamunge_bayes_NormalPosterior p;
  CHECK_OK(datamunge_bayes_normal_mean_posterior(y, 2, s, 2, 0.0, INFINITY, &p));
  CHECK(p.mean == 2.0);
  CHECK_NEAR(p.sd, sqrt(0.5), 1e-15);
  /* A unit prior at 0 adds one unit of precision. */
  CHECK_OK(datamunge_bayes_normal_mean_posterior(y, 2, s, 2, 0.0, 1.0, &p));
  CHECK_NEAR(p.mean, 4.0 / 3.0, 1e-15);
  CHECK_NEAR(p.sd, sqrt(1.0 / 3.0), 1e-15);
  CHECK_STATUS(datamunge_bayes_normal_mean_posterior(y, 2, s, 1, 0.0, 1.0, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "normal_mean_posterior: y and sigma must be non-empty and the same length");
  const double bad[2] = {1.0, 0.0};
  CHECK_STATUS(datamunge_bayes_normal_mean_posterior(y, 2, bad, 2, 0.0, 1.0, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "normal_mean_posterior: sigma must be positive");
  CHECK_STATUS(datamunge_bayes_normal_mean_posterior(y, 2, s, 2, 0.0, 0.0, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "normal_mean_posterior: tau0 must be positive");

  /* One group: y ~ N(mu, sigma^2 + tau^2) with mu ~ N(0, s0^2) gives y ~ N(0, sigma^2 + tau^2 + s0^2). */
  double lm = 0;
  const double y1[1] = {2.0}, s1[1] = {1.0};
  CHECK_OK(datamunge_bayes_hierarchical_normal_log_marginal(y1, 1, s1, 1, 0.0, 1.0, 1.0, &lm));
  CHECK_NEAR(lm, -0.5 * log(2.0 * 3.141592653589793 * 3.0) - 4.0 / 6.0, 1e-12);
  CHECK_STATUS(datamunge_bayes_hierarchical_normal_log_marginal(y1, 1, s1, 1, 0.0, INFINITY, 1.0, &lm),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hierarchical_normal_log_marginal: need finite mu_sd > 0 and tau >= 0");

  /* Eight schools. */
  const double ys[8] = {28, 8, -3, 7, -1, 1, 18, 12}, ss[8] = {15, 10, 16, 11, 9, 11, 10, 18};
  datamunge_bayes_HierarchicalNormalPosterior h;
  CHECK_OK(datamunge_bayes_hierarchical_normal_posterior(ys, 8, ss, 8, 0.0, 100.0, 5.0, 2000, &h));
  CHECK(h.grid_points == 2000 && h.groups == 8);
  CHECK(h.mu_mean > 7.0 && h.mu_mean < 9.0); /* near the pooled estimate 7.7 */
  CHECK(h.tau_mean > 0.0 && h.tau_sd > 0.0);
  CHECK(h.tau_q05 < h.tau_q50 && h.tau_q50 < h.tau_q95);
  for (size_t i = 0; i < h.grid_points; ++i) {
    CHECK(h.tau_density[i] >= 0.0);
    if (i > 0) CHECK(h.tau[i] > h.tau[i - 1]);
  }
  for (size_t j = 0; j < 8; ++j) CHECK(h.shrinkage[j] > 0.0 && h.shrinkage[j] < 1.0);
  datamunge_bayes_HierarchicalNormalPosterior_free(&h);
  CHECK(h.tau == NULL);
  datamunge_bayes_HierarchicalNormalPosterior_free(NULL);
  CHECK_STATUS(datamunge_bayes_hierarchical_normal_posterior(ys, 8, ss, 8, 0.0, 100.0, 5.0, 9, &h),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "hierarchical_normal_posterior: need finite mu_sd > 0, tau_scale > 0, grid_points >= 10");
  CHECK_STATUS(datamunge_bayes_hierarchical_normal_posterior(ys, 0, ss, 0, 0.0, 100.0, 5.0, 100, &h),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hierarchical_normal_posterior: y and sigma must be non-empty and the same length");
  return check_finish();
}
