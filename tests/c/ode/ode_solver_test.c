/** @file ode_solver_test.c
 *  @brief C tests for the checked forward ODE solver (ode/ode_solver.h). */
#include "../check.h"

#include <datamunge/ode/ode_solver.h>

/** @brief dy/dt = -y, with a configurable reported size and a call counter. */
typedef struct Decay {
  double out[2]; /**< Derivative storage. */
  size_t size;   /**< Reported size (0 means n). */
  long calls;    /**< Calls so far. */
  long fail_at;  /**< Call that fails (0 = never). */
} Decay;

static datamunge_status decay(void* self, double t, const double* y, size_t n, const double** out, size_t* size) {
  Decay* d = (Decay*)self;
  size_t i;
  (void)t;
  if (++d->calls == d->fail_at) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rhs failed");
  for (i = 0; i < n; ++i) d->out[i] = -y[i];
  *out = d->out;
  *size = d->size ? d->size : n;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_ode_ODEOptions o = datamunge_ode_ODEOptions_default();
  datamunge_ode_ODEExecutionLimits l = datamunge_ode_ODEExecutionLimits_default();
  Decay state = {{0, 0}, 0, 0, 0};
  datamunge_ode_RHS rhs = {&state, decay};
  datamunge_ode_ODESolution s;
  datamunge_ode_ODETrace t;
  const double y0[1] = {1.0}, osc0[2] = {1.0, 0.0}, p[1] = {2.0};
  int method;

  CHECK(o.method == DATAMUNGE_ODE_RK4 && o.multistep_order == 4 && o.step_size == .01 && o.max_step == 0);
  CHECK(l.max_attempts == 1000000 && l.max_evaluations == 7000000);

  for (method = DATAMUNGE_ODE_EULER; method <= DATAMUNGE_ODE_ADAMS_MOULTON; ++method) {
    const double tol = method == DATAMUNGE_ODE_EULER ? 2e-3 : (method == DATAMUNGE_ODE_MIDPOINT ? 1e-5 : 1e-6);
    o.method = method;
    state.calls = 0;
    CHECK_OK(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 1, 0.0, 1.0, &l, &s));
    CHECK(s.dimension == 1 && s.t[0] == 0.0 && s.t[s.size - 1] == 1.0 && s.y[0] == 1.0);
    CHECK_NEAR(s.y[s.size - 1], exp(-1.0), tol);
    CHECK(s.function_evaluations == (size_t)state.calls);
    if (method != DATAMUNGE_ODE_RK45) CHECK(s.steps_taken == 100 && s.size == 101);
    datamunge_ode_ODESolution_free(&s);
  }
  datamunge_ode_ODESolution_free(NULL);

  /* RK4 on one step: exact Taylor polynomial of exp(-h) to fourth order. */
  o.method = DATAMUNGE_ODE_RK4;
  o.step_size = 0.5;
  CHECK_OK(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 1, 0.0, 0.5, &l, &s));
  CHECK(s.size == 2 && s.function_evaluations == 4);
  CHECK_NEAR(s.y[1], 1 - 0.5 + 0.125 - 0.125 / 6 + 0.0625 / 24, 1e-15);
  datamunge_ode_ODESolution_free(&s);

  /* Trace: records every callback and attempt. */
  o.method = DATAMUNGE_ODE_EULER;
  o.step_size = 0.25;
  state.calls = 0;
  CHECK_OK(datamunge_ode_ODESolver_trace(&o, &rhs, y0, 1, 0.0, 1.0, &l, &t));
  CHECK(t.evaluation_count == 4 && t.attempt_count == 4 && t.solution.size == 5);
  CHECK(t.attempts[0].kind == DATAMUNGE_ODE_ATTEMPT_FIXED_STEP && t.attempts[0].accepted);
  CHECK(t.attempts[1].evaluation_begin == 1 && t.attempts[1].evaluation_end == 2);
  CHECK(t.attempt_before[1] == 0.75 && t.attempt_proposed[1] == 0.5625);
  CHECK(t.evaluation_derivative[0] == -1.0);
  CHECK(t.captured_entries == (8 + 1) + 5 * 2 + 4 * 4 + 4 * 3);
  datamunge_ode_ODETrace_free(&t);

  /* Builtins. */
  o.method = DATAMUNGE_ODE_RK45;
  CHECK_OK(datamunge_ode_ODESolver_solve_builtin(&o, "exponential_decay", 17, p, 1, y0, 1, 0.0, 1.0, &l, &s));
  CHECK_NEAR(s.y[s.size - 1], exp(-2.0), 1e-5);
  datamunge_ode_ODESolution_free(&s);
  CHECK_OK(datamunge_ode_ODESolver_trace_builtin(&o, "harmonic_oscillator", 19, NULL, 0, osc0, 2, 0.0, 1.0, &l, &t));
  CHECK_NEAR(t.solution.y[2 * (t.solution.size - 1)], cos(1.0), 1e-5);
  datamunge_ode_ODETrace_free(&t);
  CHECK_STATUS(datamunge_ode_ODESolver_solve_builtin(&o, "lorenz", 6, NULL, 0, y0, 1, 0.0, 1.0, &l, &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ODE builtin: exact initial-state dimension required");
  CHECK_STATUS(datamunge_ode_ODESolver_solve_builtin(&o, "nope", 4, NULL, 0, y0, 1, 0.0, 1.0, &l, &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ODE builtin: unknown system");

  /* Errors. */
  o = datamunge_ode_ODEOptions_default();
  o.method = 9;
  CHECK_STATUS(datamunge_ode_ODEOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ODE: unknown method");
  o.method = DATAMUNGE_ODE_RK4;
  o.step_size = 0;
  CHECK_STATUS(datamunge_ode_ODEOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ODE: complete finite numerical controls required");
  o.step_size = 0.1;
  CHECK_STATUS(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 1, 1.0, 1.0, &l, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ODE: finite forward span required");
  CHECK_STATUS(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 0, 0.0, 1.0, &l, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ODE: nonempty initial state required");
  state.size = 2;
  CHECK_STATUS(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 1, 0.0, 1.0, &l, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ODE: callback/state dimension mismatch");
  state.size = 0;
  l.max_evaluations = 3;
  CHECK_STATUS(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 1, 0.0, 1.0, &l, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ODE: actual callback quota");
  l = datamunge_ode_ODEExecutionLimits_default();
  l.max_trace_entries = 5;
  CHECK_STATUS(datamunge_ode_ODESolver_trace(&o, &rhs, y0, 1, 0.0, 1.0, &l, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ODE: complete root trace quota");
  l = datamunge_ode_ODEExecutionLimits_default();
  state.calls = 0;
  state.fail_at = 3;
  CHECK_STATUS(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 1, 0.0, 1.0, &l, &s), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "rhs failed");
  CHECK_STATUS(datamunge_ode_ODESolver_solve(&o, &rhs, y0, 1, -1e308, 1e308, &l, &s), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
