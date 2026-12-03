/* C tests for optim/genetic_algorithm (GeneticAlgorithm on a shifted sphere in a box). */
#include <datamunge/optim/genetic_algorithm.h>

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
  datamunge_optim_GAOptions         o        = datamunge_optim_GAOptions_default();
  const double                      lower[2] = {-3.0, -3.0}, upper[2] = {3.0, 2.0};
  double x[2] = {2.5, 1.5}, y[2] = {2.5, 1.5}, value = -1.0, again = -2.0;
  CHECK(
      o.population_size == 100 && o.max_generations == 500 && o.crossover_rate == 0.8 &&
      o.mutation_rate == 0.1 && o.mutation_std_dev == 0.1 && o.selection_strategy.size == 10 &&
      o.tournament_size == 3 && o.crossover_strategy.size == 5 && o.blend_alpha == 0.5 &&
      o.elitism == 1 && o.elite_count == 2 && o.tolerance == 1e-10 && o.seed == 42);

  /* Finds the minimizer inside the box; the returned value is f(x). */
  CHECK_OK(datamunge_optim_GeneticAlgorithm_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value));
  CHECK(x[0] >= -3.0 && x[0] <= 3.0 && x[1] >= -3.0 && x[1] <= 2.0);
  CHECK_NEAR(value, (x[0] - 0.5) * (x[0] - 0.5) + (x[1] + 1.0) * (x[1] + 1.0), 1e-12);
  CHECK(value < 0.05);
  CHECK(s.calls > 1);

  /* Same seed, same result. */
  CHECK_OK(datamunge_optim_GeneticAlgorithm_optimize(&o, &f, y, 2, lower, 2, upper, 2, &again));
  CHECK(again == value && y[0] == x[0] && y[1] == x[1]);

  /* Shared argument checks. */
  CHECK_STATUS(
      datamunge_optim_GeneticAlgorithm_optimize(&o, &f, x, 0, lower, 0, upper, 0, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GeneticAlgorithm::optimize: coordinates must not be empty");
  CHECK_STATUS(
      datamunge_optim_GeneticAlgorithm_optimize(&o, &f, x, 2, lower, 1, upper, 2, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(), "GeneticAlgorithm::optimize: bound size must match coordinates size");
  CHECK_STATUS(
      datamunge_optim_GeneticAlgorithm_optimize(&o, &f, x, 2, upper, 2, lower, 2, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(),
      "GeneticAlgorithm::optimize: lower_bound must be < upper_bound in every dimension");
  {
    datamunge_optim_GAOptions bad = o;
    bad.population_size           = 1;
    CHECK_STATUS(
        datamunge_optim_GeneticAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(), "GeneticAlgorithm::optimize: population_size must be at least 2");
  }
  {
    datamunge_optim_GAOptions bad = o;
    bad.selection_strategy        = datamunge_text_of("best");
    CHECK_STATUS(
        datamunge_optim_GeneticAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(), "GeneticAlgorithm::optimize: unknown selection_strategy 'best'");
  }
  {
    datamunge_optim_GAOptions bad = o;
    bad.crossover_strategy        = datamunge_text_of("two_point");
    CHECK_STATUS(
        datamunge_optim_GeneticAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(),
        "GeneticAlgorithm::optimize: unknown crossover_strategy 'two_point'");
  }

  /* A failing objective stops the run and leaves the coordinates untouched. */
  s.calls      = 0;
  s.fail_after = 3;
  y[0]         = 9.0;
  y[1]         = -9.0;
  CHECK_STATUS(
      datamunge_optim_GeneticAlgorithm_optimize(&o, &f, y, 2, lower, 2, upper, 2, &value),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "sphere failed");
  CHECK(y[0] == 9.0 && y[1] == -9.0);
  return check_finish();
}
