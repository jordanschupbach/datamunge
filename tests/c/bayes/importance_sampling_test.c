/** @file importance_sampling_test.c
 *  @brief C tests of Gaussian-proposal importance sampling. */
#include "../check.h"

#include <datamunge/bayes/importance_sampling.h>

#include <math.h>

/** @brief Standard normal log density without its constant. */
static datamunge_status log_normal(void* self, const double* x, size_t n, double* value) {
  size_t i;
  double s = 0;
  (void)self;
  for (i = 0; i < n; ++i) s += -0.5 * x[i] * x[i];
  *value = s;
  return DATAMUNGE_OK;
}

/** @brief A failing target. */
static datamunge_status failing(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)x;
  (void)n;
  (void)value;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "target failed");
}

int main(void) {
  const double mean[] = {0.0, 0.0};
  const double r0[] = {1.0, 0.0}, r1[] = {0.0, 1.0}, bad[] = {-1.0, 0.0};
  const double* rows[] = {r0, r1};
  const double* bad_rows[] = {bad, r1};
  const size_t sizes[] = {2, 2}, short_sizes[] = {2, 1};
  datamunge_optim_ArbitraryFunction f = {NULL, log_normal}, g = {NULL, failing};
  datamunge_bayes_ImportanceSamplingOptions o = datamunge_bayes_ImportanceSamplingOptions_default();
  datamunge_bayes_ImportanceSamplingResult r = {0}, r2 = {0};
  double sum = 0, e = 0;
  size_t i;
  CHECK(o.num_samples == 1000 && o.seed == 42);

  /* Identical proposal and target: every weight is 1/n and the evidence is the normal constant. */
  o.num_samples = 200;
  CHECK_OK(datamunge_bayes_importance_sample(&o, f, mean, 2, rows, sizes, 2, &r));
  CHECK(r.sample_count == 200 && r.dim == 2);
  for (i = 0; i < r.sample_count; ++i) sum += r.normalized_weights[i];
  CHECK_NEAR(sum, 1.0, 1e-12);
  CHECK_NEAR(r.normalized_weights[0], 1.0 / 200, 1e-14);
  CHECK_NEAR(r.effective_sample_size, 200, 1e-9);
  CHECK_NEAR(r.log_evidence, log(2 * 3.141592653589793), 1e-12);
  CHECK_OK(datamunge_bayes_importance_sample(&o, f, mean, 2, rows, sizes, 2, &r2));
  CHECK_NEAR(r2.samples[7], r.samples[7], 0);
  datamunge_bayes_ImportanceSamplingResult_free(&r);
  datamunge_bayes_ImportanceSamplingResult_free(&r2);
  CHECK(r.samples == NULL);

  CHECK_STATUS(datamunge_bayes_importance_sample(&o, f, mean, 2, rows, short_sizes, 2, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "ImportanceSampling::sample: proposal_covariance must be d x d, matching proposal_mean");
  CHECK_STATUS(datamunge_bayes_importance_sample(&o, f, mean, 2, bad_rows, sizes, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ImportanceSampling::sample: proposal_covariance is not positive definite");
  CHECK_STATUS(datamunge_bayes_importance_sample(&o, g, mean, 2, rows, sizes, 2, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK(r.samples == NULL);

  CHECK_OK(datamunge_bayes_gaussian_importance_efficiency(1.0, 3, &e));
  CHECK_NEAR(e, 1.0, 0);
  CHECK_OK(datamunge_bayes_gaussian_importance_efficiency(0.5, 3, &e));
  CHECK_NEAR(e, 0.0, 0);
  CHECK_STATUS(datamunge_bayes_gaussian_importance_efficiency(1.0, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_bayes_ImportanceSamplingResult_free(NULL);
  return check_finish();
}
