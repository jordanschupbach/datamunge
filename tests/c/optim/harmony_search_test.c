/* C tests for optim/harmony_search (harmony search in a box). */
#include <datamunge/optim/harmony_search.h>

#include "../check.h"

/** Shifted sphere sum (x_i - c_i)^2 with call counting and an optional failure. */
typedef struct Sphere {
  double c[3];
  int fail_after;
  int calls;
} Sphere;

static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  Sphere* s = (Sphere*)self;
  double v = 0.0;
  size_t i;
  if (s->fail_after >= 0 && s->calls >= s->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  ++s->calls;
  for (i = 0; i < n; ++i) v += (x[i] - s->c[i]) * (x[i] - s->c[i]);
  *value = v;
  return DATAMUNGE_OK;
}

int main(void) {
  Sphere s = {{1.0, -2.0, 0.5}, -1, 0};
  datamunge_optim_ArbitraryFunction f = {&s, sphere};
  datamunge_optim_HarmonySearchOptions o = datamunge_optim_HarmonySearchOptions_default();
  const double lo[3] = {-5.0, -5.0, -5.0}, hi[3] = {5.0, 5.0, 5.0};
  double x[3] = {0.0, 0.0, 0.0};
  double value = -1.0;
  o.population_size = 20;
  o.max_iterations = 20000;
  o.tolerance = 0.0;

  /* Convergence to the centre inside the box. */
  CHECK_OK(datamunge_optim_HarmonySearch_optimize(&o, &f, x, 3, lo, 3, hi, 3, &value));
  CHECK_NEAR(x[0], 1.0, 1e-2);
  CHECK_NEAR(x[1], -2.0, 1e-2);
  CHECK_NEAR(x[2], 0.5, 1e-2);
  CHECK(value >= 0.0 && value < 1e-3);
  {
    double check = 0.0;
    s.fail_after = -1;
    sphere(&s, x, 3, &check);
    CHECK(check == value);
  }

  /* A centre outside the box: the best point lies on the boundary and inside the bounds. */
  {
    const double lo2[2] = {2.0, -1.0}, hi2[2] = {3.0, 1.0};
    double y[2] = {100.0, -100.0}; /* the start is clamped into the box */
    CHECK_OK(datamunge_optim_HarmonySearch_optimize(&o, &f, y, 2, lo2, 2, hi2, 2, &value));
    CHECK(y[0] >= 2.0 && y[0] <= 3.0 && y[1] >= -1.0 && y[1] <= 1.0);
    CHECK_NEAR(y[0], 2.0, 1e-2);
    CHECK_NEAR(y[1], -1.0, 1e-2);
  }

  /* Seeded: equal seeds reproduce the run bit for bit. */
  {
    double y1[3] = {4.0, 4.0, 4.0}, y2[3] = {4.0, 4.0, 4.0}, v1 = 0.0, v2 = 0.0;
    datamunge_optim_HarmonySearchOptions r = o;
    r.max_iterations = 5;
    r.seed = 7;
    CHECK_OK(datamunge_optim_HarmonySearch_optimize(&r, &f, y1, 3, lo, 3, hi, 3, &v1));
    CHECK_OK(datamunge_optim_HarmonySearch_optimize(&r, &f, y2, 3, lo, 3, hi, 3, &v2));
    CHECK(memcmp(y1, y2, sizeof y1) == 0 && v1 == v2);
  }

  /* Validation, with the C++ messages. */
  CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&o, &f, x, 0, lo, 0, hi, 0, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HarmonySearch::optimize: coordinates must not be empty");
  CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&o, &f, x, 3, lo, 2, hi, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HarmonySearch::optimize: bound size must match coordinates size");
  CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&o, &f, x, 3, hi, 3, lo, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HarmonySearch::optimize: lower_bound must be < upper_bound in every dimension");
  {
    datamunge_optim_HarmonySearchOptions bad = o;
    bad.population_size = 1;
    CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&bad, &f, x, 3, lo, 3, hi, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "HarmonySearch::optimize: population_size must be at least 2");
  }
  {
    datamunge_optim_HarmonySearchOptions bad = o;
    bad.memory_consideration_rate = 1.0;
    CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&bad, &f, x, 3, lo, 3, hi, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "HarmonySearch::optimize: memory_consideration_rate must be in (0, 1)");
  }
  {
    datamunge_optim_HarmonySearchOptions bad = o;
    bad.pitch_adjustment_rate = 1.5;
    CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&bad, &f, x, 3, lo, 3, hi, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "HarmonySearch::optimize: pitch_adjustment_rate must be in [0, 1]");
  }
  {
    datamunge_optim_HarmonySearchOptions bad = o;
    bad.bandwidth_fraction = 0.0;
    CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&bad, &f, x, 3, lo, 3, hi, 3, &value), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "HarmonySearch::optimize: bandwidth_fraction must be positive");
  }

  /* Callback failures propagate unchanged. */
  s.fail_after = 3;
  s.calls = 0;
  CHECK_STATUS(datamunge_optim_HarmonySearch_optimize(&o, &f, x, 3, lo, 3, hi, 3, &value), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");
  CHECK(s.calls == 3);

  return check_finish();
}
