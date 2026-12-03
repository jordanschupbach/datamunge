/* C tests for datamunge/bayes/gibbs.h. */
#include <datamunge/bayes/gibbs.h>

#include <math.h>

#include "../check.h"

static datamunge_status gaussian(void* self, const double* x, size_t n, double* value) {
  (void)self;
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += x[i] * x[i];
  *value = -0.5 * s;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* self, const double* x, size_t n, double* value) {
  size_t* calls = self;
  (void)x;
  (void)n;
  *value = 0;
  return ++*calls > 3 ? datamunge_error(DATAMUNGE_DOMAIN_ERROR, "density failed") : DATAMUNGE_OK;
}

int main(void) {
  const double step[1] = {1.0};
  const datamunge_bayes_GibbsOptions o = {4000, 1000, step, 1, 0.44, 42};
  const double x0[2] = {3, -3};
  const datamunge_optim_ArbitraryFunction f = {NULL, gaussian};
  datamunge_bayes_GibbsResult r;
  CHECK_OK(datamunge_bayes_gibbs_sample(&o, f, x0, 2, &r));
  CHECK(r.sample_count == 4000 && r.dim == 2);
  double mean0 = 0, var0 = 0;
  for (size_t i = 0; i < r.sample_count; ++i) mean0 += r.samples[2 * i] / 4000;
  for (size_t i = 0; i < r.sample_count; ++i) var0 += (r.samples[2 * i] - mean0) * (r.samples[2 * i] - mean0) / 4000;
  CHECK(fabs(mean0) < 0.2 && fabs(var0 - 1) < 0.25);
  CHECK(r.accept_rates[0] > 0.3 && r.accept_rates[0] < 0.6 && r.final_step_sizes[1] > 0);
  datamunge_bayes_GibbsResult r2;
  CHECK_OK(datamunge_bayes_gibbs_sample(&o, f, x0, 2, &r2));
  CHECK(r2.samples[7999] == r.samples[7999]);
  datamunge_bayes_GibbsResult_free(&r2);
  datamunge_bayes_GibbsResult_free(&r);

  const double two[2] = {1, 1};
  const datamunge_bayes_GibbsOptions bad = {10, 10, two, 2, 0.44, 42};
  CHECK_STATUS(datamunge_bayes_gibbs_sample(&bad, f, x0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  size_t calls = 0;
  const datamunge_optim_ArbitraryFunction g = {&calls, failing};
  CHECK_STATUS(datamunge_bayes_gibbs_sample(&o, g, x0, 2, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "density failed");
  CHECK(r.samples == NULL && calls == 4);
  const datamunge_bayes_GibbsOptions none = {3, 0, NULL, 0, 0.44, 1};
  CHECK_OK(datamunge_bayes_gibbs_sample(&none, f, NULL, 0, &r));
  CHECK(r.sample_count == 3 && r.dim == 0);
  datamunge_bayes_GibbsResult_free(&r);
  return check_finish();
}
