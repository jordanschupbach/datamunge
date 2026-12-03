/** @file whale_optimization_test.c
 *  @brief C tests for the Whale Optimization Algorithm (whale_optimization.h). */
#include "../check.h"

#include <datamunge/optim/whale_optimization.h>

/** @brief Sphere objective; counts its calls. */
static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  size_t i;
  double s = 0.0;
  ++*(long*)self;
  for (i = 0; i < n; ++i) s += (x[i] - 1.0) * (x[i] - 1.0);
  *value = s;
  return DATAMUNGE_OK;
}

/** @brief Objective that fails on its third call. */
static datamunge_status failing(void* self, const double* x, size_t n, double* value) {
  (void)x;
  (void)n;
  if (++*(long*)self == 3) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "objective failed");
  *value = 0.0;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_WhaleOptimizationOptions o = datamunge_optim_WhaleOptimizationOptions_default();
  long calls = 0;
  datamunge_optim_ArbitraryFunction f = {&calls, sphere};
  double x[2] = {5.0, -5.0}, lo[2] = {-4.0, -4.0}, hi[2] = {4.0, 4.0}, value = -1.0, x2[2] = {5.0, -5.0};
  double value2 = -2.0;

  CHECK(o.population_size == 30 && o.spiral_constant == 1.0 && o.max_iterations == 500 && o.tolerance == 1e-10 &&
        o.seed == 42);

  CHECK_OK(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 2, lo, 2, hi, 2, &value));
  CHECK_NEAR(x[0], 1.0, 0.05);
  CHECK_NEAR(x[1], 1.0, 0.05);
  CHECK(value >= 0.0 && value < 1e-3);
  CHECK(calls > 30);
  /* Same seed, same result. */
  CHECK_OK(datamunge_optim_WhaleOptimization_optimize(&o, &f, x2, 2, lo, 2, hi, 2, &value2));
  CHECK(value2 == value && x2[0] == x[0] && x2[1] == x[1]);

  /* Zero iterations: best of the initial population, within bounds. */
  o.max_iterations = 0;
  x[0] = 10.0;
  x[1] = 10.0;
  calls = 0;
  CHECK_OK(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 2, lo, 2, hi, 2, &value));
  CHECK(calls == 30);
  CHECK(x[0] >= -4.0 && x[0] <= 4.0 && x[1] >= -4.0 && x[1] <= 4.0);

  /* Errors. */
  o = datamunge_optim_WhaleOptimizationOptions_default();
  CHECK_STATUS(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 0, lo, 0, hi, 0, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "WhaleOptimization::optimize: coordinates must not be empty");
  CHECK_STATUS(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 2, lo, 1, hi, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "WhaleOptimization::optimize: bound size must match coordinates size");
  CHECK_STATUS(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 2, hi, 2, lo, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "WhaleOptimization::optimize: lower_bound must be < upper_bound in every dimension");
  o.population_size = 1;
  CHECK_STATUS(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 2, lo, 2, hi, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "WhaleOptimization::optimize: population_size must be at least 2");
  o.population_size = 30;
  o.spiral_constant = 0.0;
  CHECK_STATUS(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 2, lo, 2, hi, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "WhaleOptimization::optimize: spiral_constant must be positive");

  /* A failing callback leaves the coordinates unchanged. */
  o = datamunge_optim_WhaleOptimizationOptions_default();
  calls = 0;
  f.evaluate = failing;
  x[0] = 0.25;
  x[1] = -0.5;
  CHECK_STATUS(datamunge_optim_WhaleOptimization_optimize(&o, &f, x, 2, lo, 2, hi, 2, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "objective failed");
  CHECK(x[0] == 0.25 && x[1] == -0.5);
  return check_finish();
}
