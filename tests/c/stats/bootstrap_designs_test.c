/** @file bootstrap_designs_test.c
 *  @brief C tests for stats/bootstrap_designs.h (structural invariants and error messages). */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/bootstrap_designs.h>

static datamunge_status mean_stat(const double* x, size_t n, double* out, void* user) {
  double s = 0;
  size_t i;
  (void)user;
  for (i = 0; i < n; ++i) s += x[i];
  *out = s / (double)n;
  return DATAMUNGE_OK;
}

static datamunge_status constant_sim(datamunge_random_Source* source, const double** sample, size_t* n, void* user) {
  static const double values[3] = {1, 2, 3};
  (void)source;
  (void)user;
  *sample = values;
  *n      = 3;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_random_SplitMix64          engine;
  datamunge_random_Source              rng;
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  const size_t strata[7] = {5, 9, 5, 5, 9, 2, 5};
  size_t       out[7], *idx = NULL, *off = NULL, count = 0, offc = 0, i, j;
  double*      post = NULL;
  const double fit[4] = {1, 2, 3, 4}, res[4] = {.5, -.5, .25, -.25};

  datamunge_random_SplitMix64_seed(&engine, 42);
  rng = datamunge_random_SplitMix64_source(&engine);

  CHECK_OK(datamunge_stats_stratified_bootstrap_indices(strata, 7, &rng, out));
  for (i = 0; i < 7; ++i) CHECK(strata[out[i]] == strata[i]);
  CHECK(out[5] == 5); /* singleton stratum */
  CHECK_STATUS(datamunge_stats_stratified_bootstrap_indices(strata, 0, &rng, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bootstrap: need at least one row label");

  CHECK_OK(datamunge_stats_cluster_bootstrap_indices(strata, 7, &rng, &idx, &count, &off, &offc));
  CHECK(offc == 4 && off[0] == 0 && off[3] == count);
  for (i = 0; i < 3; ++i)
    for (j = off[i]; j < off[i + 1]; ++j) CHECK(strata[idx[j]] == strata[idx[off[i]]]);
  datamunge_free(idx);
  datamunge_free(off);

  CHECK_OK(datamunge_stats_block_bootstrap_indices(10, 3, &rng, 0, &idx));
  for (i = 1; i < 10; ++i)
    if (i % 3) CHECK(idx[i] == idx[i - 1] + 1);
  datamunge_free(idx);
  CHECK_OK(datamunge_stats_block_bootstrap_indices(5, 5, &rng, 1, &idx));
  for (i = 1; i < 5; ++i) CHECK(idx[i] == (idx[i - 1] + 1) % 5);
  datamunge_free(idx);
  CHECK_STATUS(datamunge_stats_block_bootstrap_indices(5, 6, &rng, 0, &idx), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "block bootstrap: require 1 <= block size <= series size");

  CHECK_OK(datamunge_stats_stationary_bootstrap_indices(8, 1e300, &rng, &idx)); /* practically no restarts */
  for (i = 1; i < 8; ++i) CHECK(idx[i] == (idx[i - 1] + 1) % 8);
  datamunge_free(idx);
  CHECK_STATUS(datamunge_stats_stationary_bootstrap_indices(8, 0.5, &rng, &idx), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_stats_balanced_bootstrap_indices(4, 3, &rng, &idx));
  {
    size_t seen[4] = {0, 0, 0, 0};
    for (i = 0; i < 12; ++i) ++seen[idx[i]];
    for (i = 0; i < 4; ++i) CHECK(seen[i] == 3);
  }
  datamunge_free(idx);
  CHECK_STATUS(datamunge_stats_balanced_bootstrap_indices(2, (size_t)-1, &rng, &idx), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "balanced bootstrap: index pool size overflow");

  /* Every replicate equals the observed mean: all are "extreme". */
  CHECK_OK(datamunge_stats_parametric_bootstrap_test(2.0, 9, constant_sim, NULL, mean_stat, NULL, &rng,
                                                     DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK(r.parameter1 == 9 && r.parameter2 == 9 && r.p_value == 1.0);
  CHECK_STR(r.method, "Parametric bootstrap test");
  CHECK_OK(datamunge_stats_parametric_bootstrap_test(2.5, 9, constant_sim, NULL, mean_stat, NULL, &rng,
                                                     DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK(r.parameter2 == 0 && r.p_value == 0.1);
  CHECK_STATUS(datamunge_stats_parametric_bootstrap_test(2.5, 0, constant_sim, NULL, mean_stat, NULL, &rng,
                                                         DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parametric bootstrap: invalid statistic, draw count or callback");

  CHECK_OK(datamunge_stats_wild_bootstrap_test(0.0, fit, 4, res, 4, 20, mean_stat, NULL, &rng,
                                               DATAMUNGE_STATS_WILD_MAMMEN, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.parameter2 == 20 && r.p_value == 1.0);
  CHECK_STR(r.method, "Wild bootstrap test (Mammen weights)");
  CHECK_STATUS(datamunge_stats_wild_bootstrap_test(0.0, fit, 4, res, 3, 20, mean_stat, NULL, &rng,
                                                   DATAMUNGE_STATS_WILD_MAMMEN, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED,
                                                   &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "wild bootstrap: unequal lengths for fitted values and residuals");

  /* The mean of flat Dirichlet weights is 1/n. */
  CHECK_OK(datamunge_stats_bayesian_bootstrap(4, 5, mean_stat, NULL, &rng, &post));
  for (i = 0; i < 5; ++i) CHECK_NEAR(post[i], 0.25, 1e-15);
  datamunge_free(post);
  CHECK_STATUS(datamunge_stats_bayesian_bootstrap(0, 5, mean_stat, NULL, &rng, &post), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bayesian bootstrap: need observations, posterior draws, and a functional");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
