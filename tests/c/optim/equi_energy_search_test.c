/** @file equi_energy_search_test.c
 *  @brief C tests for optim/equi_energy_search.h. */
#include "../check.h"

#include <datamunge/optim/equi_energy_search.h>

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
  datamunge_optim_EquiEnergyOptions       o = datamunge_optim_EquiEnergyOptions_default();
  datamunge_optim_EquiEnergyResult        r;
  const datamunge_optim_ArbitraryFunction f = {NULL, sphere};
  const double lower[2] = {-1, -1}, upper[2] = {1, 1}, start[2] = {0.9, -0.9}, bad[2] = {1, 0.5};
  double       x[2] = {0, 0}, y[2] = {0.9, -0.9}, value = 0;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.temperature_count == 3 && o.temperatures[0] == 0.2);
  CHECK(o.temperatures[2] == 5 && o.ring_width == 1 && o.jump_probability == 0.25 && o.proposal_scale == 0.15);
  CHECK(o.history_capacity == 128);
  o.evaluations      = 600;
  o.ring_width       = 0.05;
  o.jump_probability = 0.5;
  calls              = 0;
  CHECK_OK(datamunge_optim_EquiEnergySearch_run(&o, &f, start, 2, lower, 2, upper, 2, x, &r));
  CHECK(calls == 600 && r.evaluations == 600);
  CHECK(r.accepted_jumps <= r.jumps && r.jumps > 0);
  CHECK(r.value < 0.01);
  CHECK_NEAR((x[0] - 0.25) * (x[0] - 0.25) + (x[1] - 0.25) * (x[1] - 0.25), r.value, 1e-15);
  CHECK_OK(datamunge_optim_EquiEnergySearch_optimize(&o, &f, y, 2, lower, 2, upper, 2, &value));
  CHECK(value == r.value && y[0] == x[0] && y[1] == x[1]);

  /* One evaluation: only the clamped start. */
  o.evaluations = 1;
  y[0] = 5, y[1] = 0.25;
  CHECK_OK(datamunge_optim_EquiEnergySearch_optimize(&o, &f, y, 2, lower, 2, upper, 2, &value));
  CHECK(y[0] == 1 && y[1] == 0.25 && value == 0.75 * 0.75);

  o.temperatures = bad;
  CHECK_STATUS(datamunge_optim_EquiEnergySearch_optimize(&o, &f, y, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Equi-energy temperatures must be positive and strictly increasing");
  o.temperature_count = 1;
  CHECK_STATUS(datamunge_optim_EquiEnergySearch_optimize(&o, &f, y, 2, lower, 2, upper, 2, &value),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid equi-energy options");
  return check_finish();
}
