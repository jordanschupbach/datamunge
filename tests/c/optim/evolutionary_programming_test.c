/** @file evolutionary_programming_test.c
 *  @brief C tests for optim/evolutionary_programming.h. */
#include "../check.h"

#include <datamunge/optim/evolutionary_programming.h>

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

static datamunge_status failing(void* self, const double* x, size_t n, double* value) {
  (void)self, (void)x, (void)n, (void)value;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "objective failed");
}

int main(void) {
  datamunge_optim_EvolutionaryProgrammingOptions o = datamunge_optim_EvolutionaryProgrammingOptions_default();
  const datamunge_optim_ArbitraryFunction        f = {NULL, sphere}, g = {NULL, failing};
  const double lower[3] = {-1, -1, 2}, upper[3] = {1, 1, 2};
  double       x[3] = {0.9, -0.9, 5}, value = 0, again[3] = {0.9, -0.9, 5}, value2 = 0;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.population == 20 && o.opponents == 10 && o.initial_scale == 0.2);
  o.evaluations = 600;
  calls         = 0;
  CHECK_OK(datamunge_optim_EvolutionaryProgramming_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value));
  CHECK(calls == 600);
  CHECK(x[2] == 2); /* fixed axis */
  CHECK(value - 1.75 * 1.75 < 0.05); /* the fixed axis contributes 1.75^2 */
  CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25) + 1.75 * 1.75, value, 1e-12);
  /* Same seed, same result. */
  CHECK_OK(datamunge_optim_EvolutionaryProgramming_optimize(&o, &f, again, 3, lower, 3, upper, 3, &value2));
  CHECK(value2 == value && again[0] == x[0] && again[1] == x[1]);

  /* A budget below the population evaluates only the initial individuals. */
  o.evaluations = 3;
  calls         = 0;
  CHECK_OK(datamunge_optim_EvolutionaryProgramming_optimize(&o, &f, again, 3, lower, 3, upper, 3, &value2));
  CHECK(calls == 3);

  o.population = 1;
  CHECK_STATUS(datamunge_optim_EvolutionaryProgramming_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid evolutionary programming options");
  o.population = 4;
  x[0]         = 0.5;
  CHECK_STATUS(datamunge_optim_EvolutionaryProgramming_optimize(&o, &g, x, 3, lower, 3, upper, 3, &value),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "objective failed");
  CHECK(x[0] == 0.5);
  return check_finish();
}
