/* C tests for datamunge/algorithms/runge_kutta4.h. */
#include <datamunge/algorithms/runge_kutta4.h>

#include <math.h>

#include "../check.h"

static datamunge_status growth(double t, const double* y, size_t dim, double* dydt, void* user) {
  (void)t;
  (void)user;
  for (size_t i = 0; i < dim; ++i) dydt[i] = y[i];
  return DATAMUNGE_OK;
}

static datamunge_status fails(double t, const double* y, size_t dim, double* dydt, void* user) {
  (void)t;
  (void)y;
  (void)dim;
  (void)dydt;
  (void)user;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rhs failed");
}

int main(void) {
  const datamunge_algorithms_RK4Options o = {1000000, 1024, 1000000, 1000000};
  const double y0[1] = {1};
  datamunge_algorithms_RK4Run r;
  CHECK_OK(datamunge_algorithms_runge_kutta4_run(growth, NULL, y0, 1, 0, 1, 1, o, &r));
  CHECK(r.solution.count == 2 && r.step_size == 1 && r.rhs_calls == 4 && r.scalar_updates == 1);
  CHECK(r.solution.y[1] == 1 + (1.0 / 6) * (1 + 2 * 1.5 + 2 * 1.75 + 2.75));
  CHECK(r.steps == NULL && r.step_count == 0);
  datamunge_algorithms_RK4Run_free(&r);
  CHECK_OK(datamunge_algorithms_runge_kutta4_run(growth, NULL, y0, 1, 0, 1, 100, o, &r));
  CHECK_NEAR(r.solution.y[100], exp(1.0), 1e-9);
  CHECK(r.solution.t[100] == 1);
  datamunge_algorithms_RK4Run_free(&r);

  CHECK_OK(datamunge_algorithms_runge_kutta4_trace(growth, NULL, y0, 1, 0, 1, 2, o, &r));
  CHECK(r.step_count == 2 && r.steps[1].index == 1 && r.steps[1].time == 0.5 && r.steps[1].midpoint_time == 0.75);
  CHECK(r.steps[0].endpoint_time == 0.5 && r.step_values[0] == 1 && r.step_values[4] == 1 && r.step_values[8] == r.solution.y[1]);
  datamunge_algorithms_RK4Run_free(&r);
  datamunge_algorithms_RK4Options tight = o;
  tight.max_trace_entries = 15;
  CHECK_STATUS(datamunge_algorithms_runge_kutta4_trace(growth, NULL, y0, 1, 0, 1, 2, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RK4: history policy");
  tight = o;
  tight.max_steps = 1;
  CHECK_STATUS(datamunge_algorithms_runge_kutta4_run(growth, NULL, y0, 1, 0, 1, 2, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RK4: intrinsic geometry policy");

  CHECK_STATUS(datamunge_algorithms_runge_kutta4_run(NULL, NULL, y0, 1, 0, 1, 2, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RK4: callback/state/time/steps");
  const double bad[1] = {NAN};
  CHECK_STATUS(datamunge_algorithms_runge_kutta4_run(growth, NULL, bad, 1, 0, 1, 2, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RK4: nonfinite initial state");
  CHECK_STATUS(datamunge_algorithms_runge_kutta4_run(fails, NULL, y0, 1, 0, 1, 2, o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "rhs failed");
  CHECK(r.solution.t == NULL);
  CHECK_STATUS(datamunge_algorithms_runge_kutta4_run(growth, NULL, y0, 1, 1, nextafter(1.0, 2.0), 5, o, &r),
               DATAMUNGE_UNDERFLOW_ERROR);
  CHECK_STR(datamunge_last_error(), "RK4: nonadvancing grid");
  const double huge[1] = {1e308};
  CHECK_STATUS(datamunge_algorithms_runge_kutta4_run(growth, NULL, huge, 1, 0, 4, 1, o, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "RK4: stage range");
  return check_finish();
}
