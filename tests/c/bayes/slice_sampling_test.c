/** @file slice_sampling_test.c
 *  @brief C tests of univariate and elliptical slice sampling. */
#include "../check.h"

#include <datamunge/bayes/slice_sampling.h>

#include <math.h>

static datamunge_status std_normal(void* context, double x, double* out) {
  (void)context;
  *out = -0.5 * x * x;
  return DATAMUNGE_OK;
}

static datamunge_status nan_density(void* context, double x, double* out) {
  (void)context;
  (void)x;
  *out = NAN;
  return DATAMUNGE_OK;
}

static datamunge_status flat(void* context, const double* x, size_t n, double* out) {
  (void)context;
  (void)x;
  (void)n;
  *out = 0;
  return DATAMUNGE_OK;
}

static datamunge_status positive_first(void* context, const double* x, size_t n, double* out) {
  (void)context;
  (void)n;
  *out = x[0] > 0 ? 0 : -INFINITY;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source rng;
  datamunge_bayes_SliceOptions o = datamunge_bayes_SliceOptions_default();
  datamunge_bayes_EllipticalSliceSampler s = {0};
  const double mean[] = {0, 0};
  const double cov[] = {1, 0.5, 0.5, 2};
  const double asym[] = {1, 0.5, 0.4, 2};
  double x = 0.3, sum = 0, sumsq = 0, state[2] = {0.5, 0.5}, next[2];
  int i, positive = 1;
  datamunge_random_SplitMix64_seed(&engine, 3);
  rng = datamunge_random_SplitMix64_source(&engine);
  CHECK(o.width == 1.0 && o.max_intervals == 100 && o.max_proposals == 1000);

  for (i = 0; i < 4000; ++i) {
    CHECK_OK(datamunge_bayes_univariate_slice_step(std_normal, NULL, x, &rng, &o, &x));
    sum += x;
    sumsq += x * x;
  }
  CHECK_NEAR(sum / 4000, 0, 0.1);
  CHECK_NEAR(sumsq / 4000, 1, 0.15);
  CHECK_STATUS(datamunge_bayes_univariate_slice_step(NULL, NULL, x, &rng, &o, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "univariate_slice_step: invalid callback, current state or options");
  CHECK_STATUS(datamunge_bayes_univariate_slice_step(nan_density, NULL, x, &rng, NULL, &x), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "slice sampling: log callback returned NaN or positive infinity");

  CHECK_OK(datamunge_bayes_EllipticalSliceSampler_init(mean, 2, datamunge_cmat_f64_of(cov, 2, 2), &s));
  CHECK(s.n == 2);
  CHECK_NEAR(s.prior_factor[0], 1, 0);
  CHECK_NEAR(s.prior_factor[2], 0.5, 0);
  CHECK_NEAR(s.prior_factor[1], 0, 0);
  CHECK_OK(datamunge_bayes_EllipticalSliceSampler_step(&s, flat, NULL, state, 2, &rng, 1000, next));
  CHECK(isfinite(next[0]) && isfinite(next[1]));
  for (i = 0; i < 200; ++i) {
    CHECK_OK(datamunge_bayes_EllipticalSliceSampler_step(&s, positive_first, NULL, state, 2, &rng, 1000, next));
    positive = positive && next[0] > 0;
    state[0] = next[0];
    state[1] = next[1];
  }
  CHECK(positive);
  CHECK_STATUS(datamunge_bayes_EllipticalSliceSampler_step(&s, flat, NULL, state, 1, &rng, 1000, next),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EllipticalSliceSampler::step: invalid callback, state or proposal limit");
  datamunge_bayes_EllipticalSliceSampler_clear(&s);
  CHECK(s.prior_mean == NULL);
  CHECK_STATUS(datamunge_bayes_EllipticalSliceSampler_init(mean, 2, datamunge_cmat_f64_of(asym, 2, 2), &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EllipticalSliceSampler: covariance must be finite and symmetric");
  CHECK_STATUS(datamunge_bayes_EllipticalSliceSampler_init(mean, 2, datamunge_cmat_f64_of(cov, 1, 2), &s),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_bayes_EllipticalSliceSampler_clear(NULL);
  return check_finish();
}
