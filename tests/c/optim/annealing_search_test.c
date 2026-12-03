/** @file annealing_search_test.c
 *  @brief C tests for optim/annealing_search.h (every method, determinism and errors). */
#include "../check.h"

#include <datamunge/optim/annealing_search.h>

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
  datamunge_optim_AnnealingSearchOptions  o = datamunge_optim_AnnealingSearchOptions_default();
  const datamunge_optim_ArbitraryFunction f = {NULL, sphere};
  const double lower[3] = {-1, -1, 0.5}, upper[3] = {1, 1, 0.5};
  int          method;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.method == DATAMUNGE_OPTIM_ANNEALING_REHEATING);
  CHECK(o.temperature == 1 && o.proposal_scale == 0.2 && o.cooling == 0.98 && o.patience == 64);
  CHECK(o.restart_every == 3 && o.tunneling_strength == 1 && o.visiting_q == 2.3 && o.acceptance_q == -5);
  CHECK(o.vfsa_cooling == 0.4 && o.reanneal_every == 32 && o.probe_distance == 0.001);
  o.temperature = 0.05;
  for (method = 0; method < 4; ++method) {
    double x[3] = {0.9, -0.9, 0}, y[3] = {0.9, -0.9, 0}, value = 0, value2 = 0;
    o.method = (datamunge_optim_AnnealingMethod)method;
    calls    = 0;
    CHECK_OK(datamunge_optim_AnnealingSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value));
    CHECK(calls == 1000);
    CHECK(x[2] == 0.5);
    CHECK(value - 0.0625 < (method == 2 ? 0.3 : 0.01)); /* start: 1.745 above the floor */
    CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25) + 0.0625, value, 1e-15);
    CHECK_OK(datamunge_optim_AnnealingSearch_optimize(&o, &f, y, 3, lower, 3, upper, 3, &value2));
    CHECK(value2 == value && y[0] == x[0] && y[1] == x[1]);
  }
  {
    double x[3] = {0, 0, 0}, value = 0;
    o.method     = DATAMUNGE_OPTIM_ANNEALING_TSALLIS;
    o.visiting_q = 3;
    CHECK_STATUS(datamunge_optim_AnnealingSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Invalid annealing method or controls");
    o.temperature = 0;
    CHECK_STATUS(datamunge_optim_AnnealingSearch_optimize(&o, &f, x, 3, lower, 3, upper, 3, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Invalid annealing temperature or proposal scale");
    CHECK(x[0] == 0);
  }
  return check_finish();
}
