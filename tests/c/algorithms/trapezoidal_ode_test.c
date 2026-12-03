/** @file trapezoidal_ode_test.c
 *  @brief The C implicit trapezoidal integrator: exact linear steps, histories and errors. */
#include <datamunge/algorithms/trapezoidal_ode.h>
#include <math.h>

#include "../check.h"

static datamunge_status decay(void* user, double t, double y, double* out) {
  (void)user;
  (void)t;
  *out = -y;
  return DATAMUNGE_OK;
}
static datamunge_status cubic(void* user, double t, double y, double* out) {
  (void)user;
  (void)t;
  *out = -y * y * y;
  return DATAMUNGE_OK;
}
static datamunge_status nan_rhs(void* user, double t, double y, double* out) {
  (void)user;
  (void)t;
  (void)y;
  *out = NAN;
  return DATAMUNGE_OK;
}
static datamunge_status failing(void* user, double t, double y, double* out) {
  (void)t;
  (void)y;
  (void)out;
  ++*(int*)user;
  return datamunge_error(DATAMUNGE_IO_ERROR, "user failure");
}

int main(void) {
  datamunge_algorithms_TrapezoidOptions o = datamunge_algorithms_TrapezoidOptions_default();
  datamunge_algorithms_TrapezoidRun r;
  /* y' = -y, one step of h = 1: trapezoid gives y1 = (1 - h/2)/(1 + h/2) = 1/3. */
  CHECK_OK(datamunge_algorithms_trapezoidal_ode_run(decay, NULL, 1, 0, 1, 1, o, 1, &r));
  CHECK(r.converged && strcmp(r.stop, "complete") == 0);
  CHECK(r.trajectory_size == 2 && r.completed_steps == 1 && r.steps_size == 1);
  CHECK_NEAR(r.trajectory[1].y, 1.0 / 3.0, 1e-12);
  CHECK(r.trajectory[1].t == 1.0);
  CHECK(r.steps[0].predictor == 0.0 && r.steps[0].rhs_before == -1.0);
  CHECK(r.newton_size >= 1 && r.newton[0].corrected && r.newton[0].iteration == 1);
  datamunge_algorithms_TrapezoidRun_free(&r);
  CHECK(r.trajectory == NULL);

  /* Ten steps of a nonlinear decay stay monotone and positive. */
  CHECK_OK(datamunge_algorithms_trapezoidal_ode_run(cubic, NULL, 1, 0, 2, 10, o, 0, &r));
  CHECK(r.converged && r.trajectory_size == 11 && r.newton == NULL);
  int monotone = 1;
  for (size_t i = 1; i < r.trajectory_size; ++i) monotone &= r.trajectory[i].y < r.trajectory[i - 1].y && r.trajectory[i].y > 0;
  CHECK(monotone);
  datamunge_algorithms_TrapezoidRun_free(&r);

  /* Zero Newton iterations: the predictor is not accepted. */
  datamunge_algorithms_TrapezoidOptions none = o;
  none.max_newton_iterations = 0;
  CHECK_OK(datamunge_algorithms_trapezoidal_ode_run(decay, NULL, 1, 0, 1, 2, none, 0, &r));
  CHECK(!r.converged && strcmp(r.stop, "Newton iteration limit") == 0 && r.trajectory_size == 1 && r.steps_size == 1);
  datamunge_algorithms_TrapezoidRun_free(&r);

  /* Equal endpoints: zero-length steps are accepted without RHS calls. */
  CHECK_OK(datamunge_algorithms_trapezoidal_ode_run(decay, NULL, 2, 1, 1, 3, o, 0, &r));
  CHECK(r.converged && r.evaluations == 0 && r.trajectory_size == 4);
  datamunge_algorithms_TrapezoidRun_free(&r);
  datamunge_algorithms_TrapezoidRun_free(NULL);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_trapezoidal_ode_run(NULL, NULL, 1, 0, 1, 1, o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trapezoidal complete controls");
  CHECK_STATUS(datamunge_algorithms_trapezoidal_ode_run(decay, NULL, 1, 0, 1, 0, o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_TrapezoidOptions grid = o;
  grid.max_steps = 2;
  CHECK_STATUS(datamunge_algorithms_trapezoidal_ode_run(decay, NULL, 1, 0, 1, 3, grid, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "trapezoidal grid");
  CHECK_STATUS(datamunge_algorithms_trapezoidal_ode_run(nan_rhs, NULL, 1, 0, 1, 1, o, 0, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "trapezoidal finite RHS");
  datamunge_algorithms_TrapezoidOptions evals = o;
  evals.max_evaluations = 1;
  CHECK_STATUS(datamunge_algorithms_trapezoidal_ode_run(decay, NULL, 1, 0, 1, 1, evals, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "trapezoidal evaluations");
  int calls = 0;
  CHECK_STATUS(datamunge_algorithms_trapezoidal_ode_run(failing, &calls, 1, 0, 1, 1, o, 0, &r), DATAMUNGE_IO_ERROR);
  CHECK(calls == 1);
  CHECK(r.trajectory == NULL);
  return check_finish();
}
