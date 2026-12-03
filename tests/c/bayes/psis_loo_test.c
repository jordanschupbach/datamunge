/** @file psis_loo_test.c
 *  @brief C tests for datamunge/bayes/psis_loo.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/psis_loo.h>

#include "../check.h"

int main(void) {
  /* Equal ratios: uniform weights, ESS = S, constant tail so no fit. */
  double flat[100];
  for (int i = 0; i < 100; ++i) flat[i] = 0.0;
  datamunge_bayes_ParetoSmoothedWeights w;
  CHECK_OK(datamunge_bayes_pareto_smoothed_importance_sampling(flat, 100, 1.0, &w));
  CHECK(w.size == 100 && w.tail_length == 0 && isinf(w.pareto_k) && isnan(w.pareto_sigma));
  CHECK_NEAR(w.effective_sample_size, 100.0, 1e-9);
  CHECK_NEAR(w.log_weights[0], -log(100.0), 1e-12);
  datamunge_bayes_ParetoSmoothedWeights_free(&w);
  CHECK(w.log_weights == NULL);

  /* A smooth bounded ratio sequence: 95-draw tail with a small k-hat; weights sum to one. */
  double lr[1000];
  for (int s = 0; s < 1000; ++s) lr[s] = 0.5 * sin(0.37 * s);
  CHECK_OK(datamunge_bayes_pareto_smoothed_importance_sampling(lr, 1000, 1.0, &w));
  CHECK(w.tail_length == 95 && w.pareto_k < 0.5 && w.pareto_sigma > 0.0);
  double total = 0;
  for (size_t i = 0; i < w.size; ++i) total += exp(w.log_weights[i]);
  CHECK_NEAR(total, 1.0, 1e-12);
  datamunge_bayes_ParetoSmoothedWeights_free(&w);

  CHECK_STATUS(datamunge_bayes_pareto_smoothed_importance_sampling(lr, 1, 1.0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pareto_smoothed_importance_sampling: need at least two draws");
  CHECK_STATUS(datamunge_bayes_pareto_smoothed_importance_sampling(lr, 10, 0.0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pareto_smoothed_importance_sampling: r_eff must be positive");
  const double nf[2] = {0.0, INFINITY};
  CHECK_STATUS(datamunge_bayes_pareto_smoothed_importance_sampling(nf, 2, 1.0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pareto_smoothed_importance_sampling: log ratios must be finite");

  double t = 0;
  CHECK_OK(datamunge_bayes_pareto_k_threshold(4000, &t));
  CHECK(t == 0.7);
  CHECK_OK(datamunge_bayes_pareto_k_threshold(100, &t));
  CHECK(t == 0.5);
  CHECK_STATUS(datamunge_bayes_pareto_k_threshold(1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pareto_k_threshold: need at least two draws");

  /* PSIS-LOO on 400 draws x 3 observations. */
  static double rows_data[400][3];
  const double* rows[400];
  size_t sizes[400];
  for (int s = 0; s < 400; ++s) {
    for (int i = 0; i < 3; ++i) rows_data[s][i] = -1 - 0.1 * cos(0.7 * s + i);
    rows[s] = rows_data[s];
    sizes[s] = 3;
  }
  datamunge_bayes_PsisLooResult r;
  CHECK_OK(datamunge_bayes_psis_loo(rows, sizes, 400, NULL, 0, &r));
  CHECK(r.pointwise_size == 3 && r.elpd_loo < r.lpd && r.high_k == 0);
  CHECK_NEAR(r.looic, -2 * r.elpd_loo, 0.0);
  CHECK_NEAR(r.p_loo, r.lpd - r.elpd_loo, 1e-12);
  datamunge_bayes_LooComparison c;
  CHECK_OK(datamunge_bayes_loo_compare(r.pointwise, 3, r.pointwise, 3, &c));
  CHECK(c.elpd_diff == 0.0 && c.se_diff == 0.0);
  CHECK_STATUS(datamunge_bayes_loo_compare(r.pointwise, 3, r.pointwise, 2, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "loo_compare: fits must score the same (at least two) observations");
  datamunge_bayes_PsisLooResult_free(&r);

  sizes[5] = 2;
  CHECK_STATUS(datamunge_bayes_psis_loo(rows, sizes, 400, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "psis_loo: ragged log-likelihood rows");
  sizes[5] = 3;
  const double reff[2] = {1, 1};
  CHECK_STATUS(datamunge_bayes_psis_loo(rows, sizes, 400, reff, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "psis_loo: one r_eff per observation is required");
  CHECK_STATUS(datamunge_bayes_psis_loo(rows, sizes, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "psis_loo: need at least two draws and one observation");

  /* LOO-PIT of a constant CDF is that constant. */
  static double cdf_data[400][3];
  const double* cdf[400];
  for (int s = 0; s < 400; ++s) {
    for (int i = 0; i < 3; ++i) cdf_data[s][i] = 0.25 * (i + 1);
    cdf[s] = cdf_data[s];
  }
  double* pit = NULL;
  size_t pit_size = 0;
  CHECK_OK(datamunge_bayes_loo_pit(rows, sizes, 400, cdf, sizes, 400, NULL, 0, &pit, &pit_size));
  CHECK(pit_size == 3);
  for (int i = 0; i < 3; ++i) CHECK_NEAR(pit[i], 0.25 * (i + 1), 1e-12);
  datamunge_free(pit);
  CHECK_STATUS(datamunge_bayes_loo_pit(rows, sizes, 400, cdf, sizes, 399, NULL, 0, &pit, &pit_size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "loo_pit: need matching draws (at least 2)");
  return check_finish();
}
