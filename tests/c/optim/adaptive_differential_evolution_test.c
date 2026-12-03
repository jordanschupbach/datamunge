/** @file adaptive_differential_evolution_test.c
 *  @brief C tests for optim/adaptive_differential_evolution.h (every policy, budgets, errors). */
#include "../check.h"

#include <datamunge/optim/adaptive_differential_evolution.h>

static size_t calls;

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
  datamunge_optim_AdaptiveDEOptions       o = datamunge_optim_AdaptiveDEOptions_default();
  const datamunge_optim_ArbitraryFunction f = {NULL, sphere};
  const double lower[3] = {-1, -1, 0.5}, upper[3] = {1, 1, 0.5};
  int          method;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.method == DATAMUNGE_OPTIM_ADE_JDE && o.population == 24);
  CHECK(o.pbest_fraction == 0.2 && o.jade_learning == 0.1 && o.learning_period == 20 && o.history_size == 6);
  CHECK(o.minimum_population == 4 && o.archive == 1);
  for (method = 0; method < 5; ++method) {
    double x[3] = {0.9, -0.9, 0}, y[3] = {0.9, -0.9, 0}, value = 0, value2 = 0;
    o.method = (datamunge_optim_AdaptiveDEMethod)method;
    calls    = 0;
    CHECK_OK(datamunge_optim_AdaptiveDifferentialEvolution_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value));
    CHECK(calls == 1000 && x[2] == 0.5);
    CHECK(value - 0.0625 < 1e-4);
    CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25) + 0.0625, value, 1e-15);
    CHECK_OK(datamunge_optim_AdaptiveDifferentialEvolution_optimize(&o, &f, y, 3, lower, 3, upper, 3, &value2));
    CHECK(value2 == value && y[0] == x[0] && y[1] == x[1]);
  }
  {
    double x[3] = {0, 0, 0}, value = 0;
    o.method             = DATAMUNGE_OPTIM_ADE_LSHADE;
    o.minimum_population = 30;
    CHECK_STATUS(datamunge_optim_AdaptiveDifferentialEvolution_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Invalid adaptive differential evolution controls");
    o.minimum_population = 4;
    o.population         = 5;
    CHECK_STATUS(datamunge_optim_AdaptiveDifferentialEvolution_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
  }
  return check_finish();
}
