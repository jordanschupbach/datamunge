/** @file study.c
 *  @brief Canonical decay, convergence, harmonic and Lorenz report studies (study.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/ode/study.h>
#include <math.h>
#include <string.h>

/** @brief Options with the given method and step and the default tolerances. */
static datamunge_ode_ODEOptions study_options(int method, double step) {
  datamunge_ode_ODEOptions o = datamunge_ode_ODEOptions_default();
  o.method                   = method;
  o.multistep_order          = 4;
  o.step_size                = step;
  return o;
}

/** @brief Solves a builtin system with default limits. */
static datamunge_status study_solve(const datamunge_ode_ODEOptions* o, const char* system, const double* params,
                                    size_t param_count, const double* y0, size_t n, double end,
                                    datamunge_ode_ODESolution* out) {
  const datamunge_ode_ODEExecutionLimits limits = datamunge_ode_ODEExecutionLimits_default();
  return datamunge_ode_ODESolver_solve_builtin(o, system, strlen(system), params, param_count, y0, n, 0, end, &limits,
                                               out);
}

/** @brief Last state's first component. */
static double study_last(const datamunge_ode_ODESolution* s) { return s->y[(s->size - 1) * s->dimension]; }

datamunge_status datamunge_ode_decay_comparison(datamunge_ode_ODEAccuracyRow* rows) {
  static const char* const names[DATAMUNGE_ODE_DECAY_COMPARISON_ROWS] = {"Euler", "Midpoint", "RK4",
                                                                          "RK45",  "AB4",      "PECE4"};
  static const int methods[DATAMUNGE_ODE_DECAY_COMPARISON_ROWS] = {
      DATAMUNGE_ODE_EULER, DATAMUNGE_ODE_MIDPOINT,        DATAMUNGE_ODE_RK4,
      DATAMUNGE_ODE_RK45,  DATAMUNGE_ODE_ADAMS_BASHFORTH, DATAMUNGE_ODE_ADAMS_MOULTON};
  const double one = 1;
  size_t       i;
  memset(rows, 0, DATAMUNGE_ODE_DECAY_COMPARISON_ROWS * sizeof *rows);
  for (i = 0; i < DATAMUNGE_ODE_DECAY_COMPARISON_ROWS; ++i) {
    datamunge_ode_ODEAccuracyRow* row = &rows[i];
    datamunge_status              status;
    row->name    = names[i];
    row->options = study_options(methods[i], .01);
    if (methods[i] == DATAMUNGE_ODE_RK45) {
      row->options.step_size = .1;
      row->options.abs_tol   = 1e-8;
      row->options.rel_tol   = 1e-8;
      row->options.max_step  = 0;
    }
    status = study_solve(&row->options, "exponential_decay", &one, 1, &one, 1, 2, &row->solution);
    if (status != DATAMUNGE_OK) {
      datamunge_ode_ODEAccuracyRows_free(rows, i);
      return status;
    }
    row->exact          = exp(-2.);
    row->absolute_error = fabs(study_last(&row->solution) - row->exact);
  }
  return DATAMUNGE_OK;
}

void datamunge_ode_ODEAccuracyRows_free(datamunge_ode_ODEAccuracyRow* rows, size_t count) {
  size_t i;
  if (!rows) return;
  for (i = 0; i < count; ++i) datamunge_ode_ODESolution_free(&rows[i].solution);
}

datamunge_status datamunge_ode_decay_step_study(datamunge_ode_ODEOrderRow* rows) {
  static const double steps[DATAMUNGE_ODE_DECAY_STEP_ROWS] = {.1, .05, .02, .01, .005, .002};
  const double        one                                  = 1;
  size_t              i;
  for (i = 0; i < DATAMUNGE_ODE_DECAY_STEP_ROWS; ++i) {
    const datamunge_ode_ODEOptions euler_options = study_options(DATAMUNGE_ODE_EULER, steps[i]);
    const datamunge_ode_ODEOptions rk4_options   = study_options(DATAMUNGE_ODE_RK4, steps[i]);
    datamunge_ode_ODESolution      euler, rk4;
    datamunge_status               status;
    memset(&euler, 0, sizeof euler);
    memset(&rk4, 0, sizeof rk4);
    status = study_solve(&euler_options, "exponential_decay", &one, 1, &one, 1, 2, &euler);
    if (status == DATAMUNGE_OK) status = study_solve(&rk4_options, "exponential_decay", &one, 1, &one, 1, 2, &rk4);
    if (status == DATAMUNGE_OK) {
      rows[i].step              = steps[i];
      rows[i].euler_error       = fabs(study_last(&euler) - exp(-2.));
      rows[i].rk4_error         = fabs(study_last(&rk4) - exp(-2.));
      rows[i].euler_steps       = euler.steps_taken;
      rows[i].rk4_steps         = rk4.steps_taken;
      rows[i].euler_evaluations = euler.function_evaluations;
      rows[i].rk4_evaluations   = rk4.function_evaluations;
    }
    datamunge_ode_ODESolution_free(&euler);
    datamunge_ode_ODESolution_free(&rk4);
    if (status != DATAMUNGE_OK) return status;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_ode_harmonic_study(datamunge_ode_ODEOscillatorStudy* out) {
  const datamunge_ode_ODEOptions o      = study_options(DATAMUNGE_ODE_RK4, .01);
  const double                   one    = 1, y0[2] = {1, 0};
  datamunge_status               status;
  size_t                         i, n;
  memset(out, 0, sizeof *out);
  status = study_solve(&o, "harmonic_oscillator", &one, 1, y0, 2, 20, &out->solution);
  if (status != DATAMUNGE_OK) return status;
  n                   = out->solution.size;
  out->position       = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  out->velocity       = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  out->exact_position = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  out->exact_velocity = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  out->energy_drift   = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!out->position || !out->velocity || !out->exact_position || !out->exact_velocity || !out->energy_drift) {
    datamunge_ode_ODEOscillatorStudy_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ode_harmonic_study: out of memory");
  }
  for (i = 0; i < n; ++i) {
    const double t = out->solution.t[i], x = out->solution.y[i * out->solution.dimension],
                 v = out->solution.y[i * out->solution.dimension + 1], exact_x = cos(t), exact_v = -sin(t),
                 energy = x * x + v * v, drift = fabs(energy - 1), err = hypot(x - exact_x, v - exact_v);
    out->position[i]       = x;
    out->velocity[i]       = v;
    out->exact_position[i] = exact_x;
    out->exact_velocity[i] = exact_v;
    out->energy_drift[i]   = energy - 1;
    if (out->max_energy_drift < drift) out->max_energy_drift = drift;
    if (out->max_state_error < err) out->max_state_error = err;
    out->final_energy = energy;
  }
  return DATAMUNGE_OK;
}

void datamunge_ode_ODEOscillatorStudy_free(datamunge_ode_ODEOscillatorStudy* study) {
  if (!study) return;
  datamunge_ode_ODESolution_free(&study->solution);
  datamunge_free(study->position);
  datamunge_free(study->velocity);
  datamunge_free(study->exact_position);
  datamunge_free(study->exact_velocity);
  datamunge_free(study->energy_drift);
  memset(study, 0, sizeof *study);
}

datamunge_status datamunge_ode_lorenz_study(datamunge_ode_ODELorenzStudy* out) {
  const datamunge_ode_ODEOptions o         = study_options(DATAMUNGE_ODE_RK4, .005);
  const double                   params[3] = {10, 28, 8. / 3}, y0[3] = {1, 1, 1};
  datamunge_status               status;
  size_t                         i, n, d;
  memset(out, 0, sizeof *out);
  status = study_solve(&o, "lorenz", params, 3, y0, 3, 25, &out->solution);
  if (status != DATAMUNGE_OK) return status;
  n      = out->solution.size;
  d      = out->solution.dimension;
  out->x = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  out->z = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!out->x || !out->z) {
    datamunge_ode_ODELorenzStudy_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ode_lorenz_study: out of memory");
  }
  for (i = 0; i < n; ++i) {
    out->x[i] = out->solution.y[i * d];
    out->z[i] = out->solution.y[i * d + 2];
  }
  return DATAMUNGE_OK;
}

void datamunge_ode_ODELorenzStudy_free(datamunge_ode_ODELorenzStudy* study) {
  if (!study) return;
  datamunge_ode_ODESolution_free(&study->solution);
  datamunge_free(study->x);
  datamunge_free(study->z);
  memset(study, 0, sizeof *study);
}
