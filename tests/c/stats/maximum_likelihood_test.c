/* C tests for datamunge/stats/maximum_likelihood.h. */
#include <datamunge/stats/maximum_likelihood.h>

#include "../check.h"

#include <math.h>

static const double data[] = {1.2, 0.8, 2.5, 1.9, 0.4, 1.6, 2.2, 1.0};

/* Normal log likelihood with mean theta[0] and log sd theta[1] (up to a constant). */
static datamunge_status normal_ll(void* user, const double* theta, size_t p, size_t i, double* out) {
  (void)user;
  (void)p;
  const double z = (data[i] - theta[0]) / exp(theta[1]);
  *out = -theta[1] - .5 * z * z;
  return DATAMUNGE_OK;
}

static datamunge_status normal_score(void* user, const double* theta, size_t p, size_t i, double* out) {
  (void)user;
  (void)p;
  const double s = exp(theta[1]), z = (data[i] - theta[0]) / s;
  out[0] = z / s;
  out[1] = -1 + z * z;
  return DATAMUNGE_OK;
}

static datamunge_status failing_ll(void* user, const double* theta, size_t p, size_t i, double* out) {
  (void)user;
  (void)theta;
  (void)p;
  (void)i;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
}

int main(void) {
  double mean = 0, var = 0;
  for (int i = 0; i < 8; ++i) mean += data[i] / 8;
  for (int i = 0; i < 8; ++i) var += (data[i] - mean) * (data[i] - mean) / 8;
  datamunge_stats_MaximumLikelihoodOptions o = {NULL, 0, NULL, 0, 500, 1e-8, 1e-5};
  const double start[] = {0.0, 0.0};
  datamunge_stats_MaximumLikelihoodFit f;
  CHECK_OK(datamunge_stats_maximum_likelihood(8, start, 2, normal_ll, normal_score, NULL, &o, &f));
  CHECK(f.converged && f.parameters == 2 && f.observations == 8);
  CHECK_NEAR(f.estimate[0], mean, 1e-7);
  CHECK_NEAR(f.estimate[1], .5 * log(var), 1e-7);
  /* Var(mean) = sigma^2 / n. */
  CHECK_NEAR(f.covariance[0], var / 8, 1e-6);
  CHECK_NEAR(f.standard_errors[0], sqrt(f.covariance[0]), 1e-15);
  CHECK(f.at_bound[0] == 0);
  datamunge_stats_MaximumLikelihoodFit_clear(&f);
  /* Finite differences reach the same estimate. */
  CHECK_OK(datamunge_stats_maximum_likelihood(8, start, 2, normal_ll, NULL, NULL, &o, &f));
  CHECK_NEAR(f.estimate[0], mean, 1e-5);
  datamunge_stats_MaximumLikelihoodFit_clear(&f);
  /* Evaluation only, at a bound. */
  const double lower[] = {-1.0, -5.0}, upper[] = {mean, 5.0};
  o.lower = lower, o.lower_size = 2, o.upper = upper, o.upper_size = 2;
  const double at[] = {mean, 0.0};
  CHECK_OK(datamunge_stats_evaluate_likelihood(8, at, 2, normal_ll, normal_score, NULL, &o, &f));
  CHECK(f.iterations == 0 && f.at_bound[0] == 1 && f.at_bound[1] == 0);
  datamunge_stats_MaximumLikelihoodFit_clear(&f);
  /* Strictly inside for the optimizer. */
  CHECK_STATUS(datamunge_stats_maximum_likelihood(8, at, 2, normal_ll, NULL, NULL, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "maximum_likelihood: parameters must be finite and inside lower < upper");
  o.lower_size = 1;
  CHECK_STATUS(datamunge_stats_maximum_likelihood(8, start, 2, normal_ll, NULL, NULL, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "maximum_likelihood: bounds must be empty or have one entry per parameter");
  o.lower_size = 0, o.upper_size = 0;
  CHECK_STATUS(datamunge_stats_maximum_likelihood(0, start, 2, normal_ll, NULL, NULL, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "maximum_likelihood: need observations, parameters and a log likelihood");
  o.relative_step = .5;
  CHECK_STATUS(datamunge_stats_maximum_likelihood(8, start, 2, normal_ll, NULL, NULL, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "maximum_likelihood: tolerance and step must be positive (step at most 0.1)");
  o.relative_step = 1e-5;
  CHECK_STATUS(datamunge_stats_maximum_likelihood(8, start, 2, failing_ll, NULL, NULL, &o, &f), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  return check_finish();
}
