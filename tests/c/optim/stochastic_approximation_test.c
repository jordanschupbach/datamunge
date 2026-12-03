/** @file stochastic_approximation_test.c
 *  @brief C tests for optim/stochastic_approximation.h. */
#include "../check.h"

#include <datamunge/optim/stochastic_approximation.h>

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

static datamunge_status nan_value(void* self, const double* x, size_t n, double* value) {
  (void)self, (void)x, (void)n;
  *value = NAN;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_optim_StochasticApproximationOptions o = datamunge_optim_StochasticApproximationOptions_default();
  const datamunge_optim_ArbitraryFunction        f = {NULL, sphere}, g = {NULL, nan_value};
  const double lower[2] = {-1, -1}, upper[2] = {1, 1}, fixed_hi[2] = {1, -1};
  double       x[2] = {0.9, -0.9}, value = 0, start;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.method == DATAMUNGE_OPTIM_SA_SPSA && o.gain == 0.1);
  CHECK(o.perturbation == 0.1 && o.stability == 10 && o.gain_decay == 0.602 && o.perturbation_decay == 0.101);
  o.evaluations = 401;
  calls         = 0;
  CHECK_OK(datamunge_optim_StochasticApproximation_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value));
  CHECK(calls == 401);
  CHECK(value < 0.05); /* from 1.745 at the start */
  CHECK(fabs(x[0] - 0.25) < 0.2 && fabs(x[1] - 0.25) < 0.2);
  CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25), value, 1e-15);

  /* RDSA, a fixed axis and an even budget (the final unit point is evaluated). */
  o.method    = DATAMUNGE_OPTIM_SA_RDSA;
  o.evaluations = 100;
  x[0] = 3;
  x[1] = 0;
  calls = 0;
  CHECK_OK(datamunge_optim_StochasticApproximation_optimize(&o, &f, x, 2, lower, 2, fixed_hi, 2, &value));
  CHECK(calls == 100 && x[1] == -1 && x[0] >= -1 && x[0] <= 1);
  CHECK(value <= (1 - 0.25) * (1 - 0.25) + 1.25 * 1.25);

  /* Errors leave the start unchanged. */
  start = x[0] = 0.5;
  o.gain = 0;
  CHECK_STATUS(datamunge_optim_StochasticApproximation_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid stochastic approximation controls");
  o.gain = 0.1;
  CHECK_STATUS(datamunge_optim_StochasticApproximation_optimize(&o, &f, x, 2, lower, 1, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_optim_StochasticApproximation_optimize(&o, &g, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Boxed search requires finite objective values");
  CHECK(x[0] == start);
  o.evaluations = 0;
  CHECK_STATUS(datamunge_optim_StochasticApproximation_optimize(&o, &f, x, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Boxed search requires a nonempty box and positive budget");
  return check_finish();
}
