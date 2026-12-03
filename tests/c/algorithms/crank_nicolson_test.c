/** @file crank_nicolson_test.c
 *  @brief The C Crank-Nicolson heat solver: grids, traces, sine modes, callbacks and errors. */
#include <datamunge/algorithms/crank_nicolson.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

static datamunge_status one(void* user, double x, double* out) {
  (void)x;
  if (user) ++*(int*)user;
  *out = 1.0;
  return DATAMUNGE_OK;
}

static datamunge_status sine(void* user, double x, double* out) {
  (void)user;
  *out = sin(acos(-1.0) * x);
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, double x, double* out) {
  (void)user;
  (void)x;
  (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
}

static datamunge_status not_finite(void* user, double x, double* out) {
  (void)user;
  (void)x;
  *out = NAN;
  return DATAMUNGE_OK;
}

int main(void) {
  /* Zero diffusivity keeps the profile. */
  double* u = NULL;
  size_t n = 0;
  int calls = 0;
  CHECK_OK(datamunge_algorithms_crank_nicolson_heat(one, &calls, 1, 0, 1, 0.1, 2, &u, &n));
  CHECK(n == 3 && u[0] == 0 && u[1] == 1 && u[2] == 0 && calls == 1);
  datamunge_free(u);

  /* One step with nx = 1, r = 0.5: rhs = 0, so the state becomes zero. */
  datamunge_algorithms_CrankNicolsonHeatTrace t;
  CHECK_OK(datamunge_algorithms_crank_nicolson_heat_trace(one, NULL, 1, 1, 1, .25, 1, 0, &t));
  CHECK(t.grid.dx == 0.5 && t.grid.r == 0.5);
  CHECK(t.state_count == 2 && t.states[0].rhs == NULL && t.states[1].rhs[0] == 0);
  CHECK(t.states[1].profile[1] == 0 && t.states[0].rms == 1 && t.states[0].max_abs == 1);
  CHECK(t.coordinates[0] == 0 && t.coordinates[1] == 0.5 && t.coordinates[2] == 1);
  CHECK(t.factorizations == 1 && t.solves == 1 && t.rhs_entries == 1);
  datamunge_algorithms_CrankNicolsonHeatTrace_free(&t);
  CHECK(t.states == NULL);

  /* The discrete sine mode matches the solver for a sine initial profile. */
  datamunge_algorithms_HeatSineMode m;
  CHECK_OK(datamunge_algorithms_heat_sine_mode(1, 1, 9, 1, 0.01, 10, &m));
  CHECK_OK(datamunge_algorithms_crank_nicolson_heat(sine, NULL, 1, 1, 9, 0.01, 10, &u, &n));
  double err = 1;
  CHECK_OK(datamunge_algorithms_heat_profile_error(u, n, m.discrete, m.size, &err));
  CHECK(err < 1e-12);
  CHECK(m.amplification > 0 && m.amplification < 1 && m.eigenvalue < 0);
  CHECK_OK(datamunge_algorithms_heat_profile_error(m.continuous, m.size, m.discrete, m.size, &err));
  CHECK(err > 0 && err < 5e-2);
  datamunge_free(u);
  datamunge_algorithms_HeatSineMode_free(&m);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_crank_nicolson_heat(NULL, NULL, 1, 1, 1, 1, 1, &u, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "heat: empty initial-profile callback");
  CHECK_STATUS(datamunge_algorithms_crank_nicolson_heat(one, NULL, -1, 1, 1, 1, 1, &u, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "heat: invalid grid or time parameters");
  CHECK_STATUS(datamunge_algorithms_crank_nicolson_heat(failing, NULL, 1, 1, 2, 1, 1, &u, &n), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  CHECK_STATUS(datamunge_algorithms_crank_nicolson_heat(not_finite, NULL, 1, 1, 2, 1, 1, &u, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "heat: nonfinite initial profile");
  CHECK(u == NULL && n == 0);
  CHECK_STATUS(datamunge_algorithms_crank_nicolson_heat_trace(one, NULL, 1, 1, 1, 1, 2, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "heat: complete history budget exceeded");
  CHECK_STATUS(datamunge_algorithms_crank_nicolson_heat(one, NULL, 1e-300, 1, 1, 1e300, 1, &u, &n), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(datamunge_algorithms_heat_sine_mode(1, 1, 2, 3, 1, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "heat: mode outside [1,nx]");
  const double a[] = {1, 2}, b[] = {1, 2.5};
  CHECK_OK(datamunge_algorithms_heat_profile_error(a, 2, b, 2, &err));
  CHECK(err == 0.5);
  CHECK_STATUS(datamunge_algorithms_heat_profile_error(a, 2, b, 1, &err), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "heat: profile size mismatch");
  return check_finish();
}
