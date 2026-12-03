/** @file edf_tests_test.c
 *  @brief C tests of the Anderson-Darling and Cramer-von Mises tests. */
#include "../check.h"

#include <datamunge/stats/edf_tests.h>

#include <math.h>

static datamunge_status identity_cdf(void* context, double x, double* out) {
  (void)context;
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status bad_cdf(void* context, double x, double* out) {
  (void)context;
  *out = 2 * x + 1;
  return DATAMUNGE_OK;
}

int main(void) {
  const double half[] = {0.5};
  const double u[] = {0.1, 0.35, 0.5, 0.62, 0.9};
  const double a[] = {1, 2};
  const double b[] = {3, 4};
  const double n[] = {-1.2, 0.3, 0.8, -0.4, 1.9, 0.1, -0.7, 0.5};
  const double c[] = {2, 2, 2};
  const double* groups[] = {a, b};
  const size_t sizes[] = {2, 2};
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source rng;
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_random_SplitMix64_seed(&engine, 42);
  rng = datamunge_random_SplitMix64_source(&engine);

  CHECK_OK(datamunge_stats_cramer_von_mises_test(half, 1, identity_cdf, NULL, 50, &rng, &r));
  CHECK_NEAR(r.statistic, 1.0 / 12.0, 1e-15);
  CHECK_NEAR(r.parameter1, 50, 0);
  CHECK_NEAR(r.p_value, (1.0 + r.parameter2) / 51.0, 1e-15);
  CHECK(r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);
  CHECK_STR(r.method, "Cramér–von Mises test (specified continuous CDF)");

  CHECK_OK(datamunge_stats_anderson_darling_test(u, 5, identity_cdf, NULL, 200, &rng, &r));
  CHECK(r.statistic >= 0 && isfinite(r.statistic));
  CHECK(r.p_value > 0.05 && r.p_value <= 1);
  CHECK_STR(r.method, "Anderson–Darling test (specified continuous CDF)");

  CHECK_OK(datamunge_stats_anderson_darling_normal_test(n, 8, 100, &rng, &r));
  CHECK_NEAR(r.estimate1, 0.1625, 1e-15);
  CHECK(r.estimate2 > 0.9 && r.estimate2 < 1.1);
  CHECK(r.p_value > 0.05);

  CHECK_OK(datamunge_stats_cramer_von_mises_test_two_sample_exact(a, 2, b, 2, 100, &r));
  CHECK_NEAR(r.statistic, 0.375, 1e-15);
  CHECK_NEAR(r.parameter1, 6, 0);
  CHECK_NEAR(r.p_value, 2.0 / 6.0, 1e-15);
  CHECK_STR(r.method, "Cramér–von Mises test (exact pooled labels)");
  CHECK_OK(datamunge_stats_cramer_von_mises_test_two_sample(a, 2, b, 2, 60, &rng, &r));
  CHECK_NEAR(r.statistic, 0.375, 1e-15);
  CHECK(r.p_value > 0.1 && r.p_value < 0.6);

  CHECK_OK(datamunge_stats_anderson_darling_k_sample_test_exact(groups, sizes, 2, 100, &r));
  CHECK_NEAR(r.parameter1, 6, 0);
  CHECK_NEAR(r.p_value, 2.0 / 6.0, 1e-15);
  CHECK_OK(datamunge_stats_anderson_darling_k_sample_test(groups, sizes, 2, 60, &rng, &r));
  CHECK(r.p_value > 0.1 && r.p_value < 0.6);
  CHECK_STR(r.method, "Midrank Anderson–Darling k-sample test (simulated pooled labels)");

  CHECK_STATUS(datamunge_stats_anderson_darling_test(u, 5, identity_cdf, NULL, 0, &rng, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EDF test: draw count must be positive");
  CHECK_STATUS(datamunge_stats_anderson_darling_test(u, 5, NULL, NULL, 5, &rng, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EDF test: a CDF is required");
  CHECK_STATUS(datamunge_stats_cramer_von_mises_test(u, 5, bad_cdf, NULL, 5, &rng, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EDF test: CDF must be nondecreasing with probabilities in [0,1]");
  CHECK_STATUS(datamunge_stats_anderson_darling_normal_test(c, 3, 5, &rng, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Anderson–Darling normality test: sample must vary");
  CHECK_STATUS(datamunge_stats_anderson_darling_k_sample_test_exact(groups, sizes, 1, 100, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "k-sample Anderson–Darling: need at least two groups");
  CHECK_STATUS(datamunge_stats_cramer_von_mises_test_two_sample_exact(a, 2, b, 2, 5, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "pooled permutation: exact assignment cap exceeded");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
