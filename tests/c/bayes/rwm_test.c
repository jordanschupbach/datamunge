/* C tests for datamunge/bayes/rwm.h. */
#include <datamunge/bayes/rwm.h>

#include <math.h>

#include "../check.h"

/* Correlated Gaussian with variances 1 and 4. */
static datamunge_status gaussian(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = -0.5 * (x[0] * x[0] + x[1] * x[1] / 4);
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)x;
  (void)n;
  (void)value;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "density failed");
}

int main(void) {
  const datamunge_bayes_RWMOptions o = {6000, 2000, 1.0, 0.234, 42, false};
  const double x0[2] = {0, 0};
  const datamunge_optim_ArbitraryFunction f = {NULL, gaussian};
  datamunge_bayes_RWMResult r;
  CHECK_OK(datamunge_bayes_rwm_sample(&o, f, x0, 2, &r));
  CHECK(r.sample_count == 6000 && r.dim == 2 && r.proposal_covariance == NULL);
  double v1 = 0;
  for (size_t i = 0; i < r.sample_count; ++i) v1 += r.samples[2 * i + 1] * r.samples[2 * i + 1] / 6000;
  CHECK(fabs(v1 - 4) < 1.2 && r.accept_rate > 0.1 && r.accept_rate < 0.5 && r.final_step_size > 0);
  datamunge_bayes_RWMResult_free(&r);

  datamunge_bayes_RWMOptions a = o;
  a.adapt_covariance = true;
  CHECK_OK(datamunge_bayes_rwm_sample(&a, f, x0, 2, &r));
  CHECK(r.proposal_covariance != NULL && r.proposal_covariance[0] > 0 && r.proposal_covariance[3] > r.proposal_covariance[0]);
  CHECK(r.proposal_covariance[1] == r.proposal_covariance[2]);
  datamunge_bayes_RWMResult_free(&r);

  const datamunge_optim_ArbitraryFunction g = {NULL, failing};
  CHECK_STATUS(datamunge_bayes_rwm_sample(&o, g, x0, 2, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "density failed");
  CHECK(r.samples == NULL);
  return check_finish();
}
