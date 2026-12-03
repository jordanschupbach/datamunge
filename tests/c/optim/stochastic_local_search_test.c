/* C tests for optim/stochastic_local_search.h. */
#include <datamunge/optim/stochastic_local_search.h>

#include "../check.h"

#include <math.h>

static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  size_t i;
  double s = 0;
  (void)self;
  for (i = 0; i < n; ++i) s += (x[i] - 0.5) * (x[i] - 0.5);
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status bad(void* self, const double* x, size_t n, double* value) {
  (void)self;
  (void)n;
  *value = x[0] < 0.2 ? NAN : x[0];
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* self, const double* x, size_t n, double* value) {
  int* calls = (int*)self;
  (void)x;
  (void)n;
  *value = 1;
  return ++*calls == 3 ? datamunge_error(DATAMUNGE_RUNTIME_ERROR, "user failure") : DATAMUNGE_OK;
}

int main(void) {
  const double lower[2] = {-2, -2}, upper[2] = {2, 2};
  datamunge_optim_ArbitraryFunction f = {NULL, sphere}, nanf = {NULL, bad};
  datamunge_optim_StochasticLocalOptions so = datamunge_optim_StochasticLocalOptions_default();
  datamunge_optim_HybridSearchOptions ho = datamunge_optim_HybridSearchOptions_default();
  double x[2], v = 0;
  int m, calls = 0;
  datamunge_optim_ArbitraryFunction ff = {&calls, failing};

  CHECK(so.evaluations == 1000 && so.seed == 42 && so.method == DATAMUNGE_OPTIM_LOCAL_HILL_CLIMBING);
  CHECK(so.initial_scale == 0.2 && so.update_interval == 10 && so.scale_factor == 0.85);
  CHECK(ho.evaluations == 1000 && ho.local_evaluations == 64 && ho.local_step == 0.15 && ho.sample_batch == 16);

  for (m = 0; m < 3; ++m) {
    double x0[2] = {1.5, -1.5};
    so.method = (datamunge_optim_StochasticLocalMethod)m;
    CHECK_OK(datamunge_optim_StochasticLocalSearch_optimize(&so, &f, x0, 2, lower, 2, upper, 2, &v));
    CHECK(v < 1e-2);
    CHECK_NEAR(x0[0], 0.5, 0.1);
    CHECK_NEAR(x0[1], 0.5, 0.1);
  }
  for (m = 0; m < 3; ++m) {
    double x0[2] = {9, -9}; /* clamped into the box */
    ho.method = (datamunge_optim_HybridSearchMethod)m;
    CHECK_OK(datamunge_optim_HybridRandomSearch_optimize(&ho, &f, x0, 2, lower, 2, upper, 2, &v));
    CHECK(v < 1e-3);
    CHECK_NEAR(x0[0], 0.5, 0.05);
  }
  /* Deterministic for a fixed seed. */
  {
    double a[2] = {0, 0}, b[2] = {0, 0}, va = 0, vb = 0;
    ho.method = DATAMUNGE_OPTIM_HYBRID_MLSL;
    CHECK_OK(datamunge_optim_HybridRandomSearch_optimize(&ho, &f, a, 2, lower, 2, upper, 2, &va));
    CHECK_OK(datamunge_optim_HybridRandomSearch_optimize(&ho, &f, b, 2, lower, 2, upper, 2, &vb));
    CHECK(va == vb && a[0] == b[0] && a[1] == b[1]);
  }

  x[0] = 0;
  x[1] = 0;
  so.initial_scale = 0;
  CHECK_STATUS(datamunge_optim_StochasticLocalSearch_optimize(&so, &f, x, 2, lower, 2, upper, 2, &v),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid stochastic local search controls");
  so.initial_scale = 0.2;
  so.evaluations = 0;
  CHECK_STATUS(datamunge_optim_StochasticLocalSearch_optimize(&so, &f, x, 2, lower, 2, upper, 2, &v),
               DATAMUNGE_INVALID_ARGUMENT);
  so.evaluations = 100;
  ho.local_evaluations = 0;
  CHECK_STATUS(datamunge_optim_HybridRandomSearch_optimize(&ho, &f, x, 2, lower, 2, upper, 2, &v),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid hybrid random search controls");
  ho.local_evaluations = 64;
  ho.method = DATAMUNGE_OPTIM_HYBRID_BASIN_HOPPING;
  ho.temperature = INFINITY;
  CHECK_STATUS(datamunge_optim_HybridRandomSearch_optimize(&ho, &f, x, 2, lower, 2, upper, 2, &v),
               DATAMUNGE_INVALID_ARGUMENT);
  ho.temperature = 1;

  /* Nonfinite objective values and callback failures leave the coordinates unchanged. */
  x[0] = 0.25;
  x[1] = 0;
  CHECK_STATUS(datamunge_optim_StochasticLocalSearch_optimize(&so, &nanf, x, 2, lower, 2, upper, 2, &v),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Boxed search requires finite objective values");
  CHECK(x[0] == 0.25);
  CHECK_STATUS(datamunge_optim_HybridRandomSearch_optimize(&ho, &ff, x, 2, lower, 2, upper, 2, &v),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "user failure");
  CHECK(x[0] == 0.25 && calls == 3);
  return check_finish();
}
