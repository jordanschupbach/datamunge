/** @file ks_test_test.c
 *  @brief C tests of the Kolmogorov-Smirnov tests. */
#include "../check.h"

#include <datamunge/stats/ks_test.h>

#include <math.h>

static datamunge_status identity_cdf(void* context, double x, double* out) {
  (void)context;
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status decreasing_cdf(void* context, double x, double* out) {
  (void)context;
  *out = 1.0 - x;
  return DATAMUNGE_OK;
}

static datamunge_status failing_cdf(void* context, double x, double* out) {
  int* calls = (int*)context;
  (void)x;
  *out = 0;
  if (++*calls == 2) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cdf failed");
  return DATAMUNGE_OK;
}

int main(void) {
  const double x[] = {0.6, 0.2};
  const double a[] = {1, 2};
  const double b[] = {3, 4};
  int calls = 0;
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_ks_test_one_sample(x, 2, identity_cdf, NULL, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK_NEAR(r.statistic, 0.4, 1e-15);
  CHECK_NEAR(r.p_value, exp(-2.0 * 2.0 * r.statistic * r.statistic), 1e-15);
  CHECK_NEAR(r.parameter1, 2, 0);
  CHECK_STR(r.method, "One-sample Kolmogorov-Smirnov test");
  CHECK_OK(datamunge_stats_ks_test_one_sample(x, 2, identity_cdf, NULL, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r));
  CHECK_NEAR(r.statistic, 0.2, 1e-15);
  CHECK_OK(datamunge_stats_ks_test_one_sample_uniform(x, 2, 0.0, 1.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 0.4, 1e-15);
  CHECK(r.p_value > 0.5 && r.p_value <= 1.0);
  CHECK_OK(datamunge_stats_ks_test_one_sample_normal(x, 2, 0.4, 1.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.statistic > 0 && r.statistic < 1);

  CHECK_OK(datamunge_stats_ks_test_two_sample(a, 2, b, 2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 1.0, 0);
  CHECK_NEAR(r.parameter2, 2, 0);
  CHECK_STR(r.method, "Two-sample Kolmogorov-Smirnov test");
  CHECK_OK(datamunge_stats_ks_test_two_sample(a, 2, b, 2, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r));
  CHECK_NEAR(r.statistic, 0.0, 0);
  CHECK_NEAR(r.p_value, 1.0, 0);

  CHECK_STATUS(datamunge_stats_ks_test_one_sample(x, 2, NULL, NULL, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KS: missing reference CDF");
  CHECK_STATUS(datamunge_stats_ks_test_one_sample(x, 2, decreasing_cdf, NULL, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KS: reference CDF must be nondecreasing and in [0, 1]");
  CHECK_STATUS(datamunge_stats_ks_test_one_sample(x, 2, failing_cdf, &calls, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "cdf failed");
  CHECK_STATUS(datamunge_stats_ks_test_one_sample_normal(x, 2, 0.0, 0.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KS: finite mean and positive finite sd required");
  CHECK_STATUS(datamunge_stats_ks_test_one_sample_uniform(x, 2, 1.0, 1.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ks_test_one_sample_uniform: upper must exceed lower");
  CHECK_STATUS(datamunge_stats_ks_test_one_sample_uniform(x, 1, 0.0, 1.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: too few observations");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
