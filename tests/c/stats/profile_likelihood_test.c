/* C tests for datamunge/stats/profile_likelihood.h. */
#include <datamunge/stats/profile_likelihood.h>

#include "../check.h"

#include <math.h>

/* Normal-mean profile with unit information: l(x) = -x^2 / 2. */
static datamunge_status quadratic(void* user, double x, double* out) {
  (void)user;
  *out = -.5 * x * x;
  return DATAMUNGE_OK;
}

static datamunge_status flat_low(void* user, double x, double* out) {
  (void)user;
  *out = x < 0 ? 0.0 : -.5 * x * x;
  return DATAMUNGE_OK;
}

static datamunge_status above(void* user, double x, double* out) {
  (void)user;
  *out = x * x;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, double x, double* out) {
  int* calls = (int*)user;
  (void)x;
  *out = 0;
  if (++*calls > 1) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_stats_ProfileLikelihoodOptions o = {.95, -INFINITY, INFINITY, 1, 1e-10, 64, 128};
  datamunge_stats_ProfileLikelihoodInterval r;
  CHECK_OK(datamunge_stats_profile_likelihood_interval(0, quadratic, NULL, &o, &r));
  CHECK_NEAR(r.likelihood_ratio_cutoff, 3.841458820694124, 1e-9);
  CHECK_NEAR(r.upper.value, 1.959963984540054, 1e-8);
  CHECK_NEAR(r.lower.value, -1.959963984540054, 1e-8);
  CHECK(r.lower.status == DATAMUNGE_STATS_PROFILE_ENDPOINT_CROSSING && r.upper.status == DATAMUNGE_STATS_PROFILE_ENDPOINT_CROSSING);
  /* A flat lower side reaches the finite bound. */
  o.lower_bound = -5;
  CHECK_OK(datamunge_stats_profile_likelihood_interval(0, flat_low, NULL, &o, &r));
  CHECK(r.lower.value == -5 && r.lower.status == DATAMUNGE_STATS_PROFILE_ENDPOINT_PARAMETER_BOUND);
  /* A flat side without a bound gives up after the expansions. */
  o.lower_bound = -INFINITY, o.max_expansions = 4;
  CHECK_OK(datamunge_stats_profile_likelihood_interval(0, flat_low, NULL, &o, &r));
  CHECK(r.lower.value == -15 && r.lower.status == DATAMUNGE_STATS_PROFILE_ENDPOINT_SEARCH_LIMIT);
  /* Estimate on the bound. */
  o.lower_bound = 0;
  CHECK_OK(datamunge_stats_profile_likelihood_interval(0, quadratic, NULL, &o, &r));
  CHECK(r.lower.value == 0 && r.lower.status == DATAMUNGE_STATS_PROFILE_ENDPOINT_PARAMETER_BOUND);
  /* Errors. */
  CHECK_STATUS(datamunge_stats_profile_likelihood_interval(0, above, NULL, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "profile_likelihood_interval: profile exceeds likelihood at estimate");
  CHECK_STATUS(datamunge_stats_profile_likelihood_interval(0, NULL, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "profile_likelihood_interval: invalid estimate or search controls");
  o.confidence_level = 1;
  CHECK_STATUS(datamunge_stats_profile_likelihood_interval(0, quadratic, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.confidence_level = .9;
  int calls = 0;
  CHECK_STATUS(datamunge_stats_profile_likelihood_interval(0, failing, &calls, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  return check_finish();
}
