/** @file random_search_test.c
 *  @brief C tests for optim/random_search.h (designs, Solis-Wets and errors). */
#include "../check.h"

#include <datamunge/optim/random_search.h>

static size_t calls;
static double seen[64][2];

static datamunge_status sphere(void* self, const double* x, size_t n, double* value) {
  double s = 0;
  size_t i;
  (void)self;
  if (calls < 64 && n == 2) seen[calls][0] = x[0], seen[calls][1] = x[1];
  ++calls;
  for (i = 0; i < n; ++i) s += (x[i] - 0.25) * (x[i] - 0.25);
  *value = s;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_RandomSearchOptions     o = datamunge_optim_RandomSearchOptions_default();
  datamunge_optim_SolisWetsOptions        w = datamunge_optim_SolisWetsOptions_default();
  const datamunge_optim_ArbitraryFunction f = {NULL, sphere};
  const double lower[2] = {0, 0}, upper[2] = {1, 1};
  double       x[2] = {0, 0}, value = 0;
  int          design;
  size_t       i, j;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.design == DATAMUNGE_OPTIM_DESIGN_UNIFORM);
  CHECK(w.evaluations == 1000 && w.seed == 42 && w.initial_step == 0.2);
  for (design = 0; design < 4; ++design) {
    o.design      = (datamunge_optim_RandomDesign)design;
    o.evaluations = 64;
    calls         = 0;
    CHECK_OK(datamunge_optim_RandomSearch_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value));
    CHECK(calls == 64 && value < 0.02);
    CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25), value, 1e-15);
    if (design == DATAMUNGE_OPTIM_DESIGN_LATIN_HYPERCUBE) {
      /* One point per stratum on every axis. */
      int ok = 1;
      for (j = 0; j < 2; ++j) {
        int hit[64] = {0};
        for (i = 0; i < 64; ++i) hit[(int)(seen[i][j] * 64)]++;
        for (i = 0; i < 64; ++i) ok &= hit[i] == 1;
      }
      CHECK(ok);
    }
  }
  o.design = DATAMUNGE_OPTIM_DESIGN_SOBOL;
  {
    double big_lower[17] = {0}, big_upper[17], big_x[17] = {0};
    for (i = 0; i < 17; ++i) big_upper[i] = 1;
    CHECK_STATUS(datamunge_optim_RandomSearch_optimize(&o, &f, big_x, 17, big_lower, 17, big_upper, 17, &value),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Sobol search supports up to 16 dimensions and 2^53 points");
  }
  o.design = (datamunge_optim_RandomDesign)7;
  CHECK_STATUS(datamunge_optim_RandomSearch_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unknown random design");

  w.evaluations = 300;
  x[0] = 0.9, x[1] = 0.9;
  calls = 0;
  CHECK_OK(datamunge_optim_SolisWets_optimize(&w, &f, x, 2, lower, 2, upper, 2, &value));
  CHECK(calls == 300 && value < 1e-4);
  w.initial_step = 0;
  CHECK_STATUS(datamunge_optim_SolisWets_optimize(&w, &f, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SolisWets initial_step must be in (0, 1]");
  return check_finish();
}
