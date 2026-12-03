/** @file cma_es_test.c
 *  @brief C tests for optim/cma_es.h (unbounded CMA-ES and the boxed restart variants). */
#include "../check.h"

#include <datamunge/optim/cma_es.h>

static size_t calls;

static datamunge_status rosenbrock(void* self, const double* x, size_t n, double* value) {
  double s = 0;
  size_t i;
  (void)self;
  ++calls;
  for (i = 0; i + 1 < n; ++i) s += 100 * (x[i + 1] - x[i] * x[i]) * (x[i + 1] - x[i] * x[i]) + (1 - x[i]) * (1 - x[i]);
  *value = s;
  return DATAMUNGE_OK;
}

static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  double s = 0;
  size_t i;
  (void)self;
  ++calls;
  for (i = 0; i < n; ++i) s += (x[i] - 0.25) * (x[i] - 0.25);
  *value = s;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_CMAESOptions            c = datamunge_optim_CMAESOptions_default();
  datamunge_optim_CMASearchOptions        o = datamunge_optim_CMASearchOptions_default();
  const datamunge_optim_ArbitraryFunction r = {NULL, rosenbrock}, f = {NULL, sphere};
  const double lower[3] = {-1, -1, 0.5}, upper[3] = {1, 1, 0.5};
  double       x[3] = {-1.2, 1, 0}, value = 0;
  int          method;

  CHECK(c.population_size == 0 && c.initial_step_size == 0.5 && c.max_generations == 500 && c.tolerance == 1e-8);
  CHECK(c.seed == 42);
  CHECK(o.evaluations == 1000 && o.seed == 42 && o.method == DATAMUNGE_OPTIM_CMA_SEPARABLE && o.population == 0);
  CHECK(o.initial_scale == 0.25 && o.tolerance == 1e-10 && o.generations_per_restart == 30);

  CHECK_OK(datamunge_optim_CMAES_optimize(&c, &r, x, 2, &value));
  CHECK(value < 1e-10 && fabs(x[0] - 1) < 1e-5 && fabs(x[1] - 1) < 1e-5);
  calls = 0;
  CHECK_OK(datamunge_optim_CMAES_optimize(&c, &r, x, 0, &value)); /* empty point: one evaluation */
  CHECK(calls == 1 && value == 0);
  c.population_size = 1;
  CHECK_STATUS(datamunge_optim_CMAES_optimize(&c, &r, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CMAES: population_size must be at least 2");
  c.population_size   = 0;
  c.initial_step_size = 0;
  CHECK_STATUS(datamunge_optim_CMAES_optimize(&c, &r, x, 2, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CMAES: initial_step_size must be positive");

  for (method = 0; method < 3; ++method) {
    double y[3] = {0.9, -0.9, 0};
    o.method = (datamunge_optim_CMASearchMethod)method;
    calls    = 0;
    CHECK_OK(datamunge_optim_CMASearch_optimize(&o, &f, y, 3, lower, 3, upper, 3, &value));
    CHECK(calls == 1000 && y[2] == 0.5);
    CHECK(value - 0.0625 < 1e-5);
    CHECK_NEAR((y[0] - 0.25) * (y[0] - 0.25) + (y[1] - 0.25) * (y[1] - 0.25) + 0.0625, value, 1e-15);
  }
  o.population = 1;
  CHECK_STATUS(datamunge_optim_CMASearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid CMA search controls");
  return check_finish();
}
