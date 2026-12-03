/* C tests for optim/firefly_algorithm (FireflyAlgorithm on a shifted sphere in a box). */
#include <datamunge/optim/firefly_algorithm.h>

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
  Sphere                                  s = {0, -1};
  datamunge_optim_ArbitraryFunction       f = {&s, sphere};
  datamunge_optim_FireflyAlgorithmOptions o = datamunge_optim_FireflyAlgorithmOptions_default();
  const double                            lower[2] = {-3.0, -3.0}, upper[2] = {3.0, 2.0};
  double x[2] = {2.5, 1.5}, y[2] = {2.5, 1.5}, value = -1.0, again = -2.0;
  CHECK(
      o.population_size == 30 && o.attractiveness_at_zero == 1.0 && o.light_absorption == 1.0 &&
      o.randomization_step == 0.2 && o.randomization_decay == 0.97 && o.max_iterations == 300 &&
      o.tolerance == 1e-10 && o.seed == 42);

  /* Finds the minimizer inside the box; the returned value is f(x). */
  CHECK_OK(datamunge_optim_FireflyAlgorithm_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value));
  CHECK(x[0] >= -3.0 && x[0] <= 3.0 && x[1] >= -3.0 && x[1] <= 2.0);
  CHECK_NEAR(value, (x[0] - 0.5) * (x[0] - 0.5) + (x[1] + 1.0) * (x[1] + 1.0), 1e-12);
  CHECK(value < 0.05);
  CHECK(s.calls > 1);

  /* Same seed, same result. */
  CHECK_OK(datamunge_optim_FireflyAlgorithm_optimize(&o, &f, y, 2, lower, 2, upper, 2, &again));
  CHECK(again == value && y[0] == x[0] && y[1] == x[1]);

  /* Shared argument checks. */
  CHECK_STATUS(
      datamunge_optim_FireflyAlgorithm_optimize(&o, &f, x, 0, lower, 0, upper, 0, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "FireflyAlgorithm::optimize: coordinates must not be empty");
  CHECK_STATUS(
      datamunge_optim_FireflyAlgorithm_optimize(&o, &f, x, 2, lower, 1, upper, 2, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(), "FireflyAlgorithm::optimize: bound size must match coordinates size");
  CHECK_STATUS(
      datamunge_optim_FireflyAlgorithm_optimize(&o, &f, x, 2, upper, 2, lower, 2, &value),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(),
      "FireflyAlgorithm::optimize: lower_bound must be < upper_bound in every dimension");
  {
    datamunge_optim_FireflyAlgorithmOptions bad = o;
    bad.population_size                         = 1;
    CHECK_STATUS(
        datamunge_optim_FireflyAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(), "FireflyAlgorithm::optimize: population_size must be at least 2");
  }
  {
    datamunge_optim_FireflyAlgorithmOptions bad = o;
    bad.attractiveness_at_zero                  = 0.0;
    CHECK_STATUS(
        datamunge_optim_FireflyAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(),
        "FireflyAlgorithm::optimize: attractiveness_at_zero must be positive");
  }
  {
    datamunge_optim_FireflyAlgorithmOptions bad = o;
    bad.light_absorption                        = -1.0;
    CHECK_STATUS(
        datamunge_optim_FireflyAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(),
        "FireflyAlgorithm::optimize: light_absorption must be non-negative");
  }
  {
    datamunge_optim_FireflyAlgorithmOptions bad = o;
    bad.randomization_step                      = -1.0;
    CHECK_STATUS(
        datamunge_optim_FireflyAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(),
        "FireflyAlgorithm::optimize: randomization_step must be non-negative");
  }
  {
    datamunge_optim_FireflyAlgorithmOptions bad = o;
    bad.randomization_decay                     = 0.0;
    CHECK_STATUS(
        datamunge_optim_FireflyAlgorithm_optimize(&bad, &f, x, 2, lower, 2, upper, 2, &value),
        DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(
        datamunge_last_error(),
        "FireflyAlgorithm::optimize: randomization_decay must be in (0, 1]");
  }

  /* A failing objective stops the run and leaves the coordinates untouched. */
  s.calls      = 0;
  s.fail_after = 3;
  y[0]         = 9.0;
  y[1]         = -9.0;
  CHECK_STATUS(
      datamunge_optim_FireflyAlgorithm_optimize(&o, &f, y, 2, lower, 2, upper, 2, &value),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "sphere failed");
  CHECK(y[0] == 9.0 && y[1] == -9.0);
  return check_finish();
}
