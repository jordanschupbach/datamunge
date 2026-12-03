/** @file natural_evolution_search_test.c
 *  @brief C tests for optim/natural_evolution_search.h (every method, budgets and errors). */
#include "../check.h"

#include <datamunge/optim/natural_evolution_search.h>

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
  datamunge_optim_NaturalSearchOptions    o = datamunge_optim_NaturalSearchOptions_default();
  const datamunge_optim_ArbitraryFunction f = {NULL, sphere};
  const double lower[3] = {-1, -1, -1}, upper[3] = {1, 1, 1};
  int          method;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.method == DATAMUNGE_OPTIM_NES_SNES && o.population == 24);
  CHECK(o.scale == 0.15 && o.learning_rate == 0.1 && o.covariance_rate == 0.2 && o.retained_directions == 0);
  for (method = 0; method < 4; ++method) {
    double x[3] = {0.9, -0.9, 0.5}, value = 0;
    o.method        = (datamunge_optim_NaturalSearchMethod)method;
    o.evaluations   = 801;
    o.learning_rate = method >= 2 ? 0.3 : 1.0;
    o.retained_directions = method == 3 ? 6 : 0;
    calls           = 0;
    CHECK_OK(datamunge_optim_NaturalEvolutionSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value));
    CHECK(calls == 801);
    CHECK(value < 0.65 * 0.65 + 1.15 * 1.15 + 0.25 * 0.25);
    CHECK(value < 0.1);
    CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25) + (x[2] - 0.25) * (x[2] - 0.25), value,
               1e-15);
  }
  {
    /* Antithetic methods need two calls per pair: an odd remainder evaluates the center. */
    double x[3] = {0, 0, 0}, value = 0;
    o.method      = DATAMUNGE_OPTIM_NES_OPENAI_ES;
    o.evaluations = 2;
    calls         = 0;
    CHECK_OK(datamunge_optim_NaturalEvolutionSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value));
    CHECK(calls == 2 && value == 3 * 0.25 * 0.25);
    o.method              = DATAMUNGE_OPTIM_NES_ARS;
    o.retained_directions = 25;
    CHECK_STATUS(datamunge_optim_NaturalEvolutionSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Invalid natural or antithetic evolution search controls");
    o.retained_directions = 0;
    o.population          = 1;
    CHECK_STATUS(datamunge_optim_NaturalEvolutionSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
  }
  return check_finish();
}
