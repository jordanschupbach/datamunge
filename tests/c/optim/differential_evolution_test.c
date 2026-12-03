/* C tests for optim/differential_evolution (DifferentialEvolution on a shifted sphere in a box). */
#include <datamunge/optim/differential_evolution.h>

#include "../check.h"

/** Sphere centred at (0.5, -1) that can fail after a number of calls. */
typedef struct Sphere {
  int calls;
  int fail_after;
} Sphere;

static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  Sphere* s     = (Sphere*)self;
  double  total = 0.0;
  size_t  i;
  if (s->fail_after >= 0 && s->calls >= s->fail_after)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sphere failed");
  ++s->calls;
  for (i = 0; i < n; ++i) {
    const double d = x[i] - (i == 0 ? 0.5 : -1.0);
    total += d * d;
  }
  *value = total;
  return DATAMUNGE_OK;
}

int main(void) {
  Sphere                            s        = {0, -1};
  datamunge_optim_ArbitraryFunction f        = {&s, sphere};
  datamunge_optim_DEOptions         o        = datamunge_optim_DEOptions_default();
  const double                      lower[2] = {-3.0, -3.0}, upper[2] = {3.0, 2.0};
  const char* const strategies[4] = {"rand1", "best1", "current_to_best1", "rand2"};
  double x[2] = {2.5, 1.5}, y[2] = {2.5, 1.5}, value = -1.0, again = -2.0;
  int    k;
  CHECK(o.population_size == 50 && o.max_generations == 500 && o.differential_weight == 0.8 &&
        o.crossover_rate == 0.9 && o.tolerance == 1e-10 && o.seed == 42);
  CHECK(o.mutation_strategy.size == 5 && o.crossover_strategy.size == 8);

  CHECK_OK(datamunge_optim_DifferentialEvolution_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value));
  CHECK(x[0] >= -3.0 && x[0] <= 3.0 && x[1] >= -3.0 && x[1] <= 2.0);
  CHECK_NEAR(value, (x[0] - 0.5) * (x[0] - 0.5) + (x[1] + 1.0) * (x[1] + 1.0), 1e-12);
  CHECK(value < 1e-6);

  /* Same seed, same result. */
  CHECK_OK(datamunge_optim_DifferentialEvolution_optimize(&o, &f, y, 2, lower, 2, upper, 2, &again));
  CHECK(again == value && y[0] == x[0] && y[1] == x[1]);

  /* Every mutation rule with exponential crossover converges too. */
  o.crossover_strategy = datamunge_text_of("exponential");
  for (k = 0; k < 4; ++k) {
    double z[2] = {-2.0, 1.0}, v = -1.0;
    o.mutation_strategy = datamunge_text_of(strategies[k]);
    CHECK_OK(datamunge_optim_DifferentialEvolution_optimize(&o, &f, z, 2, lower, 2, upper, 2, &v));
    CHECK(v < 1e-3);
  }
  o = datamunge_optim_DEOptions_default();

  CHECK_STATUS(datamunge_optim_DifferentialEvolution_optimize(&o, &f, x, 0, lower, 0, upper, 0, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DifferentialEvolution::optimize: coordinates must not be empty");
  CHECK_STATUS(datamunge_optim_DifferentialEvolution_optimize(&o, &f, x, 2, lower, 1, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DifferentialEvolution::optimize: bound size must match coordinates size");
  CHECK_STATUS(datamunge_optim_DifferentialEvolution_optimize(&o, &f, x, 2, upper, 2, lower, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "DifferentialEvolution::optimize: lower_bound must be < upper_bound in every dimension");
  o.mutation_strategy = datamunge_text_of("rand3");
  CHECK_STATUS(datamunge_optim_DifferentialEvolution_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DifferentialEvolution::optimize: unknown mutation_strategy 'rand3'");
  o.mutation_strategy  = datamunge_text_of("rand2");
  o.crossover_strategy = datamunge_text_of("uniform");
  CHECK_STATUS(datamunge_optim_DifferentialEvolution_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "DifferentialEvolution::optimize: crossover_strategy must be 'binomial' or 'exponential'");
  o.crossover_strategy = datamunge_text_of("binomial");
  o.population_size    = 5;
  CHECK_STATUS(datamunge_optim_DifferentialEvolution_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "DifferentialEvolution::optimize: population_size too small for the chosen mutation_strategy");

  /* A failing callback leaves the coordinates unchanged. */
  o            = datamunge_optim_DEOptions_default();
  s.fail_after = s.calls + 60;
  y[0] = 9.0;
  y[1] = 8.0;
  CHECK_STATUS(datamunge_optim_DifferentialEvolution_optimize(&o, &f, y, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK(y[0] == 9.0 && y[1] == 8.0);
  CHECK_STR(datamunge_last_error(), "sphere failed");
  return check_finish();
}
