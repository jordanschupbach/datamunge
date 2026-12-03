/** @file ode_solver.c
 *  @brief Checked forward ODE kernels with callback/trial evidence (ode_solver.h). */
#include <datamunge/ode/ode_solver.h>

#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

datamunge_ode_ODEOptions datamunge_ode_ODEOptions_default(void) {
  datamunge_ode_ODEOptions o = {DATAMUNGE_ODE_RK4, 4, .01, 1e-6, 1e-6, 0};
  return o;
}

datamunge_ode_ODEExecutionLimits datamunge_ode_ODEExecutionLimits_default(void) {
  datamunge_ode_ODEExecutionLimits l = {1000000, 7000000, 1000000, 1000000};
  return l;
}

/** @brief Out-of-memory status. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "ODE: out of memory"); }

/** @brief a + b without wraparound. */
static datamunge_status checked_add(size_t a, size_t b, size_t* out) {
  if (b > (size_t)-1 - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ODE: count geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Requires @p size == @p dimension and every component finite. */
static datamunge_status finite_state(const double* state, size_t size, size_t dimension) {
  size_t i;
  if (size != dimension) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE: callback/state dimension mismatch");
  for (i = 0; i < size; ++i)
    if (!isfinite(state[i])) return datamunge_error(DATAMUNGE_OVERFLOW, "ODE: nonfinite stage or derivative");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_ode_ODEOptions_validate(const datamunge_ode_ODEOptions* options) {
  switch (options->method) {
    case DATAMUNGE_ODE_EULER:
    case DATAMUNGE_ODE_MIDPOINT:
    case DATAMUNGE_ODE_RK4:
    case DATAMUNGE_ODE_RK45:
    case DATAMUNGE_ODE_ADAMS_BASHFORTH:
    case DATAMUNGE_ODE_ADAMS_MOULTON: break;
    default: return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE: unknown method");
  }
  if (!isfinite(options->step_size) || options->step_size <= 0 || !isfinite(options->abs_tol) ||
      options->abs_tol <= 0 || !isfinite(options->rel_tol) || options->rel_tol < 0 || !isfinite(options->max_step) ||
      options->max_step < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE: complete finite numerical controls required");
  return DATAMUNGE_OK;
}

/** @brief min(nominal, end - time), requiring finite representable progress. */
static datamunge_status advancing_step(double nominal, double time, double end, double* out) {
  const double remaining = end - time;
  const double step = remaining < nominal ? remaining : nominal; /* std::min(nominal, end - time) */
  if (!isfinite(step) || step <= 0 || !isfinite(time + step) || !(time + step > time))
    return datamunge_error(DATAMUNGE_OVERFLOW, "ODE: step cannot advance representable time");
  *out = step;
  return DATAMUNGE_OK;
}

/** @brief Grows @p *data (elements of @p elem bytes) to hold at least @p need elements. */
static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t elem) {
  size_t next = 0;
  void* p;
  if (need <= *capacity) return DATAMUNGE_OK;
  next = *capacity ? *capacity : 16;
  while (next < need) {
    if (next > (size_t)-1 / 2) return no_memory();
    next *= 2;
  }
  if (next > (size_t)-1 / elem) return no_memory();
  p = datamunge_realloc(*data, next * elem);
  if (!p) return no_memory();
  *data = p;
  *capacity = next;
  return DATAMUNGE_OK;
}

/** @brief One checked solve: quotas, callback adapter and optional trace sink. */
typedef struct Ctx {
  const datamunge_ode_RHS* rhs;            /**< Borrowed derivative. */
  size_t d;                                /**< State dimension. */
  datamunge_ode_ODEExecutionLimits limits; /**< Quotas. */
  datamunge_ode_ODETrace* history;         /**< Trace sink, or NULL. */
  size_t evaluations;                      /**< Invoked callbacks. */
  size_t attempts;                         /**< Admitted trials. */
  size_t solution_entries;                 /**< Retained solution scalars. */
  datamunge_ode_ODEAttempt pending;        /**< Current attempt record. */
  double* pending_before;                  /**< Its old state (d values). */
  datamunge_ode_ODESolution* solution;     /**< Trajectory being built. */
  size_t t_cap, y_cap;                     /**< Trajectory capacities (samples). */
  size_t eval_time_cap, eval_state_cap, eval_deriv_cap; /**< Trace evaluation capacities. */
  size_t att_cap, att_before_cap, att_proposed_cap;     /**< Trace attempt capacities. */
} Ctx;

/** @brief Admits @p units more trace entries. */
static datamunge_status charge(Ctx* c, size_t units) {
  size_t next = 0;
  if (!c->history) return DATAMUNGE_OK;
  DATAMUNGE_TRY(checked_add(c->history->captured_entries, units, &next));
  if (c->limits.max_trace_entries && next > c->limits.max_trace_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ODE: actual trace quota");
  c->history->captured_entries = next;
  return DATAMUNGE_OK;
}

/** @brief Validates, admits and invokes one derivative into @p out (d values, not aliasing @p state). */
static datamunge_status evaluate(Ctx* c, double time, const double* state, double* out) {
  size_t next = 0, size = 0;
  const double* derivative = NULL;
  if (!isfinite(time)) return datamunge_error(DATAMUNGE_OVERFLOW, "ODE: nonfinite stage time");
  DATAMUNGE_TRY(finite_state(state, c->d, c->d));
  DATAMUNGE_TRY(checked_add(c->evaluations, 1, &next));
  if (c->limits.max_evaluations && next > c->limits.max_evaluations)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ODE: actual callback quota");
  if (c->history) {
    size_t twice = 0, units = 0;
    DATAMUNGE_TRY(checked_add(c->d, c->d, &twice));
    DATAMUNGE_TRY(checked_add(2, twice, &units));
    DATAMUNGE_TRY(charge(c, units));
  }
  c->evaluations = next;
  DATAMUNGE_TRY(c->rhs->evaluate(c->rhs->self, time, state, c->d, &derivative, &size));
  DATAMUNGE_TRY(finite_state(derivative, size, c->d));
  memmove(out, derivative, c->d * sizeof(double));
  if (c->history) {
    datamunge_ode_ODETrace* h = c->history;
    const size_t k = h->evaluation_count;
    DATAMUNGE_TRY(grow((void**)&h->evaluation_time, &c->eval_time_cap, k + 1, sizeof(double)));
    DATAMUNGE_TRY(grow((void**)&h->evaluation_state, &c->eval_state_cap, (k + 1) * c->d, sizeof(double)));
    DATAMUNGE_TRY(grow((void**)&h->evaluation_derivative, &c->eval_deriv_cap, (k + 1) * c->d, sizeof(double)));
    h->evaluation_time[k] = time;
    memcpy(h->evaluation_state + k * c->d, state, c->d * sizeof(double));
    memcpy(h->evaluation_derivative + k * c->d, out, c->d * sizeof(double));
    h->evaluation_count = k + 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Admits and appends one accepted sample. */
static datamunge_status sample(Ctx* c, double time, const double* state) {
  size_t units = 0, next = 0, k;
  datamunge_ode_ODESolution* s = c->solution;
  DATAMUNGE_TRY(finite_state(state, c->d, c->d));
  DATAMUNGE_TRY(checked_add(1, c->d, &units));
  DATAMUNGE_TRY(checked_add(c->solution_entries, units, &next));
  if (c->limits.max_solution_entries && next > c->limits.max_solution_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ODE: actual solution-entry quota");
  DATAMUNGE_TRY(charge(c, units));
  c->solution_entries = next;
  k = s->size;
  DATAMUNGE_TRY(grow((void**)&s->t, &c->t_cap, k + 1, sizeof(double)));
  DATAMUNGE_TRY(grow((void**)&s->y, &c->y_cap, (k + 1) * c->d, sizeof(double)));
  s->t[k] = time;
  memcpy(s->y + k * c->d, state, c->d * sizeof(double));
  s->size = k + 1;
  return DATAMUNGE_OK;
}

/** @brief Admits one trial before its callbacks. */
static datamunge_status begin(Ctx* c, datamunge_ode_ODEAttemptKind kind, double time, const double* state,
                              double step) {
  size_t next = 0;
  DATAMUNGE_TRY(checked_add(c->attempts, 1, &next));
  if (c->limits.max_attempts && next > c->limits.max_attempts)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ODE: actual attempt quota");
  c->attempts = next;
  if (c->history) {
    size_t twice = 0, units = 0;
    DATAMUNGE_TRY(checked_add(c->d, c->d, &twice));
    DATAMUNGE_TRY(checked_add(1, twice, &units));
    DATAMUNGE_TRY(charge(c, units));
    memset(&c->pending, 0, sizeof c->pending);
    c->pending.kind = kind;
    c->pending.time_before = time;
    memcpy(c->pending_before, state, c->d * sizeof(double));
    c->pending.step = step;
    c->pending.evaluation_begin = c->evaluations;
  }
  return DATAMUNGE_OK;
}

/** @brief Records one finished attempt after its callbacks. */
static datamunge_status finish(Ctx* c, const double* proposed, double time, int accepted, double error, int widened) {
  DATAMUNGE_TRY(finite_state(proposed, c->d, c->d));
  if (c->history) {
    datamunge_ode_ODETrace* h = c->history;
    const size_t k = h->attempt_count;
    c->pending.time_after = time;
    c->pending.accepted = accepted;
    c->pending.error_norm = error;
    c->pending.error_widened = widened;
    c->pending.evaluation_end = c->evaluations;
    DATAMUNGE_TRY(grow((void**)&h->attempts, &c->att_cap, k + 1, sizeof(datamunge_ode_ODEAttempt)));
    DATAMUNGE_TRY(grow((void**)&h->attempt_before, &c->att_before_cap, (k + 1) * c->d, sizeof(double)));
    DATAMUNGE_TRY(grow((void**)&h->attempt_proposed, &c->att_proposed_cap, (k + 1) * c->d, sizeof(double)));
    h->attempts[k] = c->pending;
    memcpy(h->attempt_before + k * c->d, c->pending_before, c->d * sizeof(double));
    memcpy(h->attempt_proposed + k * c->d, proposed, c->d * sizeof(double));
    h->attempt_count = k + 1;
  }
  return DATAMUNGE_OK;
}

/** @brief out = y + h f, then requires it finite (out may alias y). */
static datamunge_status axpy(const double* y, double h, const double* f, double* out, size_t d) {
  size_t i;
  for (i = 0; i < d; ++i) out[i] = y[i] + h * f[i];
  return finite_state(out, d, d);
}

/** @brief Scratch vectors shared by the kernels (each d values). */
typedef struct Work {
  double *k1, *k2, *k3, *k4, *k5, *k6, *k7, *tmp, *y, *next, *y4; /**< Stage and state buffers. */
} Work;

/** @brief Classical RK4 proposal into @p out (not aliasing y). */
static datamunge_status rk4_step(Ctx* c, Work* w, double t, const double* y, double h, double* out) {
  size_t i;
  const size_t d = c->d;
  DATAMUNGE_TRY(evaluate(c, t, y, w->k1));
  DATAMUNGE_TRY(axpy(y, h / 2.0, w->k1, w->tmp, d));
  DATAMUNGE_TRY(evaluate(c, t + h / 2.0, w->tmp, w->k2));
  DATAMUNGE_TRY(axpy(y, h / 2.0, w->k2, w->tmp, d));
  DATAMUNGE_TRY(evaluate(c, t + h / 2.0, w->tmp, w->k3));
  DATAMUNGE_TRY(axpy(y, h, w->k3, w->tmp, d));
  DATAMUNGE_TRY(evaluate(c, t + h, w->tmp, w->k4));
  for (i = 0; i < d; ++i) out[i] = y[i] + (h / 6.0) * (w->k1[i] + 2.0 * w->k2[i] + 2.0 * w->k3[i] + w->k4[i]);
  return finite_state(out, d, d);
}

/** @brief Forward Euler proposal into @p out. */
static datamunge_status euler_step(Ctx* c, Work* w, double t, const double* y, double h, double* out) {
  DATAMUNGE_TRY(evaluate(c, t, y, w->k1));
  return axpy(y, h, w->k1, out, c->d);
}

/** @brief Explicit midpoint proposal into @p out. */
static datamunge_status midpoint_step(Ctx* c, Work* w, double t, const double* y, double h, double* out) {
  DATAMUNGE_TRY(evaluate(c, t, y, w->k1));
  DATAMUNGE_TRY(axpy(y, h / 2.0, w->k1, w->tmp, c->d));
  DATAMUNGE_TRY(evaluate(c, t + h / 2.0, w->tmp, w->k2));
  return axpy(y, h, w->k2, out, c->d);
}

/** @brief A one-step kernel. */
typedef datamunge_status (*StepFn)(Ctx* c, Work* w, double t, const double* y, double h, double* out);

/** @brief Fixed-step integration with one of the one-step kernels. */
static datamunge_status solve_fixed_step(Ctx* c, Work* w, const double* y0, double t_start, double t_end,
                                         double h_nominal, StepFn step) {
  const size_t d = c->d;
  double t = t_start;
  DATAMUNGE_TRY(sample(c, t_start, y0));
  memcpy(w->y, y0, d * sizeof(double));
  while (t < t_end) {
    double h = 0;
    DATAMUNGE_TRY(advancing_step(h_nominal, t, t_end, &h));
    DATAMUNGE_TRY(begin(c, DATAMUNGE_ODE_ATTEMPT_FIXED_STEP, t, w->y, h));
    DATAMUNGE_TRY(step(c, w, t, w->y, h, w->next));
    memcpy(w->y, w->next, d * sizeof(double));
    t += h;
    if (t > t_end) t = t_end;
    DATAMUNGE_TRY(finish(c, w->y, t, 1, 0, 0));
    DATAMUNGE_TRY(sample(c, t, w->y));
    ++c->solution->steps_taken;
  }
  return DATAMUNGE_OK;
}

/** @brief RMS scaled embedded error, widening to long double when double arithmetic overflows. */
static double scaled_error(const double* old, const double* y5, const double* y4, size_t n,
                           const datamunge_ode_ODEOptions* options, int* widened_out) {
  double sum = 0;
  int widened = 0;
  long double norm = 0;
  size_t i;
  for (i = 0; i < n; ++i) {
    const double a = fabs(old[i]), b = fabs(y5[i]);
    const double scale = options->abs_tol + options->rel_tol * (a < b ? b : a); /* std::max */
    const double e = (y5[i] - y4[i]) / scale;
    sum += e * e;
    widened |= !isfinite(scale) || !isfinite(e) || !isfinite(sum);
  }
  *widened_out = widened;
  if (!widened) return sqrt(sum / (double)n);
  for (i = 0; i < n; ++i) {
    const long double a = fabsl((long double)old[i]), b = fabsl((long double)y5[i]);
    const long double scale = (long double)options->abs_tol + (long double)options->rel_tol * (a < b ? b : a);
    const long double error = ((long double)y5[i] - y4[i]) / scale;
    norm = hypotl(norm, error);
  }
  norm /= sqrtl((long double)n);
  return (double)norm;
}

/** @brief Adaptive Dormand-Prince 4(5) integration. */
static datamunge_status solve_rk45(Ctx* c, Work* w, const double* y0, double t_start, double t_end,
                                   const datamunge_ode_ODEOptions* options) {
  static const double c2 = 1.0 / 5, c3 = 3.0 / 10, c4 = 4.0 / 5, c5 = 8.0 / 9, c6 = 1.0;
  static const double a21 = 1.0 / 5;
  static const double a31 = 3.0 / 40, a32 = 9.0 / 40;
  static const double a41 = 44.0 / 45, a42 = -56.0 / 15, a43 = 32.0 / 9;
  static const double a51 = 19372.0 / 6561, a52 = -25360.0 / 2187, a53 = 64448.0 / 6561, a54 = -212.0 / 729;
  static const double a61 = 9017.0 / 3168, a62 = -355.0 / 33, a63 = 46732.0 / 5247, a64 = 49.0 / 176,
                      a65 = -5103.0 / 18656;
  static const double a71 = 35.0 / 384, a73 = 500.0 / 1113, a74 = 125.0 / 192, a75 = -2187.0 / 6784,
                      a76 = 11.0 / 84;
  static const double b1 = 35.0 / 384, b3 = 500.0 / 1113, b4 = 125.0 / 192, b5 = -2187.0 / 6784, b6 = 11.0 / 84;
  static const double bs1 = 5179.0 / 57600, bs3 = 7571.0 / 16695, bs4 = 393.0 / 640, bs5 = -92097.0 / 339200,
                      bs6 = 187.0 / 2100, bs7 = 1.0 / 40;
  const size_t n = c->d;
  double t = t_start, h = options->step_size;
  const double max_step = options->max_step > 0.0 ? options->max_step : (t_end - t_start);
  double* y = w->y;
  double* y5 = w->next;
  double* y4 = w->y4;
  size_t i;

  DATAMUNGE_TRY(sample(c, t_start, y0));
  memcpy(y, y0, n * sizeof(double));
  while (t < t_end) {
    int widened = 0, accepted;
    double error_norm, growth, clamped;
    DATAMUNGE_TRY(advancing_step(max_step < h ? max_step : h /* std::min(h, max_step) */, t, t_end, &h));
    DATAMUNGE_TRY(begin(c, DATAMUNGE_ODE_ATTEMPT_RK45_TRIAL, t, y, h));

    DATAMUNGE_TRY(evaluate(c, t, y, w->k1));
    DATAMUNGE_TRY(axpy(y, h * a21, w->k1, w->tmp, n));
    DATAMUNGE_TRY(evaluate(c, t + c2 * h, w->tmp, w->k2));
    DATAMUNGE_TRY(axpy(y, h * a31, w->k1, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a32, w->k2, w->tmp, n));
    DATAMUNGE_TRY(evaluate(c, t + c3 * h, w->tmp, w->k3));
    DATAMUNGE_TRY(axpy(y, h * a41, w->k1, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a42, w->k2, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a43, w->k3, w->tmp, n));
    DATAMUNGE_TRY(evaluate(c, t + c4 * h, w->tmp, w->k4));
    DATAMUNGE_TRY(axpy(y, h * a51, w->k1, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a52, w->k2, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a53, w->k3, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a54, w->k4, w->tmp, n));
    DATAMUNGE_TRY(evaluate(c, t + c5 * h, w->tmp, w->k5));
    DATAMUNGE_TRY(axpy(y, h * a61, w->k1, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a62, w->k2, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a63, w->k3, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a64, w->k4, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a65, w->k5, w->tmp, n));
    DATAMUNGE_TRY(evaluate(c, t + c6 * h, w->tmp, w->k6));
    DATAMUNGE_TRY(axpy(y, h * a71, w->k1, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a73, w->k3, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a74, w->k4, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a75, w->k5, w->tmp, n));
    DATAMUNGE_TRY(axpy(w->tmp, h * a76, w->k6, w->tmp, n));
    DATAMUNGE_TRY(evaluate(c, t + h, w->tmp, w->k7));

    for (i = 0; i < n; ++i) {
      y5[i] = y[i] + h * (b1 * w->k1[i] + b3 * w->k3[i] + b4 * w->k4[i] + b5 * w->k5[i] + b6 * w->k6[i]);
      y4[i] = y[i] + h * (bs1 * w->k1[i] + bs3 * w->k3[i] + bs4 * w->k4[i] + bs5 * w->k5[i] + bs6 * w->k6[i] +
                          bs7 * w->k7[i]);
    }
    DATAMUNGE_TRY(finite_state(y5, n, n));
    DATAMUNGE_TRY(finite_state(y4, n, n));
    error_norm = scaled_error(y, y5, y4, n, options, &widened);
    accepted = error_norm <= 1.;

    if (accepted) {
      t += h;
      if (t > t_end) t = t_end;
      memcpy(y, y5, n * sizeof(double));
      DATAMUNGE_TRY(sample(c, t, y));
      ++c->solution->steps_taken;
    }
    DATAMUNGE_TRY(finish(c, y5, t, accepted, error_norm, widened));
    growth = error_norm > 0.0 ? 0.9 * pow(error_norm, -0.2) : 5.0;
    clamped = growth < 0.2 ? 0.2 : (5.0 < growth ? 5.0 : growth); /* std::clamp(growth, 0.2, 5.0) */
    h *= clamped;
  }
  return DATAMUNGE_OK;
}

/** @brief Constant-step Adams-Bashforth / one-PECE Adams-Moulton with RK4 startup and tail. */
static datamunge_status solve_adams(Ctx* c, Work* w, const double* y0, double t_start, double t_end,
                                    const datamunge_ode_ODEOptions* options, int moulton, double* history) {
  /* Coefficients index 0 = f_n (most recent), increasing index = further into the past. */
  static const double ab_coeffs[5][4] = {{0, 0, 0, 0},
                                         {0, 0, 0, 0},
                                         {3.0 / 2, -1.0 / 2, 0, 0},
                                         {23.0 / 12, -16.0 / 12, 5.0 / 12, 0},
                                         {55.0 / 24, -59.0 / 24, 37.0 / 24, -9.0 / 24}};
  /* am_coeffs[0] applies to the predicted f_{n+1}; index k >= 1 applies to f_{n+1-k}. */
  static const double am_coeffs[5][4] = {{0, 0, 0, 0},
                                         {0, 0, 0, 0},
                                         {1.0 / 2, 1.0 / 2, 0, 0},
                                         {5.0 / 12, 8.0 / 12, -1.0 / 12, 0},
                                         {9.0 / 24, 19.0 / 24, -5.0 / 24, 1.0 / 24}};
  const size_t n = c->d;
  const size_t m = options->multistep_order;
  const size_t order = m < 2 ? 2 : (4 < m ? 4 : m); /* std::clamp(order, 2, 4) */
  const double h = options->step_size;
  const double* ab = ab_coeffs[order];
  const double* am = am_coeffs[order];
  double t = t_start;
  double* y = w->y;
  size_t count = 0, i, k;

  DATAMUNGE_TRY(sample(c, t_start, y0));
  memcpy(y, y0, n * sizeof(double));
  /* history holds up to order + 1 derivatives; entry count - 1 is the most recent. */
  DATAMUNGE_TRY(evaluate(c, t, y, history));
  count = 1;

  for (i = 1; i < order && t < t_end; ++i) {
    double step_h = 0;
    DATAMUNGE_TRY(advancing_step(h, t, t_end, &step_h));
    DATAMUNGE_TRY(begin(c, DATAMUNGE_ODE_ATTEMPT_RK4_STARTUP, t, y, step_h));
    DATAMUNGE_TRY(rk4_step(c, w, t, y, step_h, w->next));
    memcpy(y, w->next, n * sizeof(double));
    t += step_h;
    if (t > t_end) t = t_end;
    DATAMUNGE_TRY(sample(c, t, y));
    ++c->solution->steps_taken;
    DATAMUNGE_TRY(evaluate(c, t, y, history + count * n));
    ++count;
    DATAMUNGE_TRY(finish(c, y, t, 1, 0, 0));
  }

  while (t < t_end) {
    double step_h = 0;
    int tail;
    double* y_next = w->next;
    DATAMUNGE_TRY(advancing_step(h, t, t_end, &step_h));
    tail = step_h != h;
    DATAMUNGE_TRY(begin(c,
                        tail ? DATAMUNGE_ODE_ATTEMPT_RK4_TAIL
                             : (moulton ? DATAMUNGE_ODE_ATTEMPT_ADAMS_PECE : DATAMUNGE_ODE_ATTEMPT_ADAMS_BASHFORTH),
                        t, y, step_h));
    if (tail) {
      DATAMUNGE_TRY(rk4_step(c, w, t, y, step_h, y_next));
    } else {
      double* predictor = w->tmp;
      memcpy(predictor, y, n * sizeof(double));
      for (k = 0; k < order; ++k) {
        const double* f_k = history + (count - 1 - k) * n;
        for (i = 0; i < n; ++i) predictor[i] += step_h * ab[k] * f_k[i];
      }
      if (moulton) {
        DATAMUNGE_TRY(evaluate(c, t + step_h, predictor, w->k1));
        memcpy(y_next, y, n * sizeof(double));
        for (i = 0; i < n; ++i) y_next[i] += step_h * am[0] * w->k1[i];
        for (k = 0; k + 1 < order; ++k) {
          const double* f_k = history + (count - 1 - k) * n;
          for (i = 0; i < n; ++i) y_next[i] += step_h * am[k + 1] * f_k[i];
        }
      } else {
        memcpy(y_next, predictor, n * sizeof(double));
      }
    }
    t += step_h;
    if (t > t_end) t = t_end;
    memcpy(y, y_next, n * sizeof(double));
    DATAMUNGE_TRY(sample(c, t, y));
    ++c->solution->steps_taken;

    DATAMUNGE_TRY(evaluate(c, t, y, history + count * n));
    ++count;
    if (count > order) {
      memmove(history, history + n, (count - 1) * n * sizeof(double));
      --count;
    }
    DATAMUNGE_TRY(finish(c, y, t, 1, 0, 0));
  }
  return DATAMUNGE_OK;
}

void datamunge_ode_ODESolution_free(datamunge_ode_ODESolution* solution) {
  if (!solution) return;
  datamunge_free(solution->t);
  datamunge_free(solution->y);
  memset(solution, 0, sizeof *solution);
}

void datamunge_ode_ODETrace_free(datamunge_ode_ODETrace* trace) {
  if (!trace) return;
  datamunge_free(trace->initial_state);
  datamunge_ode_ODESolution_free(&trace->solution);
  datamunge_free(trace->evaluation_time);
  datamunge_free(trace->evaluation_state);
  datamunge_free(trace->evaluation_derivative);
  datamunge_free(trace->attempts);
  datamunge_free(trace->attempt_before);
  datamunge_free(trace->attempt_proposed);
  memset(trace, 0, sizeof *trace);
}

/** @brief Validates the problem and runs exactly one checked method. */
static datamunge_status execute(const datamunge_ode_RHS* rhs, const double* y0, size_t n, double start, double end,
                                const datamunge_ode_ODEOptions* options, const datamunge_ode_ODEExecutionLimits* limits,
                                datamunge_ode_ODESolution* solution, datamunge_ode_ODETrace* history) {
  Ctx c;
  Work w;
  double *buffer = NULL, *adams = NULL;
  datamunge_status status = DATAMUNGE_OK;
  size_t i;
  DATAMUNGE_TRY(datamunge_ode_ODEOptions_validate(options));
  if (!isfinite(start) || !isfinite(end) || !(end > start) || !isfinite(end - start))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE: finite forward span required");
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE: nonempty initial state required");
  for (i = 0; i < n; ++i)
    if (!isfinite(y0[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE: complete finite initial state required");
  if (history) {
    size_t base;
    DATAMUNGE_TRY(checked_add(8, n, &base));
    if (limits->max_trace_entries && base > limits->max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ODE: complete root trace quota");
    history->captured_entries = base;
    history->options = *options;
    history->limits = *limits;
    history->dimension = n;
    history->initial_state = (double*)datamunge_alloc(n * sizeof(double));
    if (!history->initial_state) return no_memory();
    memcpy(history->initial_state, y0, n * sizeof(double));
    history->start = start;
    history->end = end;
  }
  memset(&c, 0, sizeof c);
  c.rhs = rhs;
  c.d = n;
  c.limits = *limits;
  c.history = history;
  c.solution = solution;
  solution->dimension = n;
  if (n > (size_t)-1 / sizeof(double) / 17) return no_memory();
  buffer = (double*)datamunge_calloc(12 * n, sizeof(double));
  if (!buffer) return no_memory();
  w.k1 = buffer;
  w.k2 = buffer + n;
  w.k3 = buffer + 2 * n;
  w.k4 = buffer + 3 * n;
  w.k5 = buffer + 4 * n;
  w.k6 = buffer + 5 * n;
  w.k7 = buffer + 6 * n;
  w.tmp = buffer + 7 * n;
  w.y = buffer + 8 * n;
  w.next = buffer + 9 * n;
  w.y4 = buffer + 10 * n;
  c.pending_before = buffer + 11 * n;
  switch (options->method) {
    case DATAMUNGE_ODE_EULER: status = solve_fixed_step(&c, &w, y0, start, end, options->step_size, euler_step); break;
    case DATAMUNGE_ODE_MIDPOINT:
      status = solve_fixed_step(&c, &w, y0, start, end, options->step_size, midpoint_step);
      break;
    case DATAMUNGE_ODE_RK4: status = solve_fixed_step(&c, &w, y0, start, end, options->step_size, rk4_step); break;
    case DATAMUNGE_ODE_RK45: status = solve_rk45(&c, &w, y0, start, end, options); break;
    default:
      adams = (double*)datamunge_calloc(5 * n, sizeof(double));
      if (!adams) {
        status = no_memory();
        break;
      }
      status = solve_adams(&c, &w, y0, start, end, options, options->method == DATAMUNGE_ODE_ADAMS_MOULTON, adams);
      break;
  }
  solution->function_evaluations = c.evaluations;
  datamunge_free(buffer);
  datamunge_free(adams);
  return status;
}

datamunge_status datamunge_ode_ODESolver_solve(const datamunge_ode_ODEOptions* options, const datamunge_ode_RHS* rhs,
                                               const double* y0, size_t n, double start, double end,
                                               const datamunge_ode_ODEExecutionLimits* limits,
                                               datamunge_ode_ODESolution* out) {
  datamunge_ode_ODESolution s;
  datamunge_status status;
  memset(&s, 0, sizeof s);
  status = execute(rhs, y0, n, start, end, options, limits, &s, NULL);
  if (status != DATAMUNGE_OK) {
    datamunge_ode_ODESolution_free(&s);
    return status;
  }
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_ode_ODESolver_trace(const datamunge_ode_ODEOptions* options, const datamunge_ode_RHS* rhs,
                                               const double* y0, size_t n, double start, double end,
                                               const datamunge_ode_ODEExecutionLimits* limits,
                                               datamunge_ode_ODETrace* out) {
  datamunge_ode_ODETrace t;
  datamunge_status status;
  memset(&t, 0, sizeof t);
  status = execute(rhs, y0, n, start, end, options, limits, &t.solution, &t);
  if (status != DATAMUNGE_OK) {
    datamunge_ode_ODETrace_free(&t);
    return status;
  }
  *out = t;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ builtin systems */

/** @brief A validated named system. */
typedef struct Builtin {
  int system;    /**< 0 decay, 1 logistic, 2 harmonic, 3 van der Pol, 4 Lorenz. */
  double p[3];   /**< Coefficients (harmonic: omega squared). */
  double out[3]; /**< Derivative storage. */
} Builtin;

/** @brief Derivative of a builtin system. */
static datamunge_status builtin_rhs(void* self, double t, const double* y, size_t n, const double** out, size_t* size) {
  Builtin* b = (Builtin*)self;
  (void)t;
  switch (b->system) {
    case 0: b->out[0] = -b->p[0] * y[0]; break;
    case 1: b->out[0] = b->p[0] * y[0] * (1.0 - y[0] / b->p[1]); break;
    case 2:
      b->out[0] = y[1];
      b->out[1] = -b->p[0] * y[0];
      break;
    case 3:
      b->out[0] = y[1];
      b->out[1] = b->p[0] * (1.0 - y[0] * y[0]) * y[1] - y[0];
      break;
    default:
      b->out[0] = b->p[0] * (y[1] - y[0]);
      b->out[1] = y[0] * (b->p[1] - y[2]) - y[1];
      b->out[2] = y[0] * y[1] - b->p[2] * y[2];
      break;
  }
  *out = b->out;
  *size = n;
  return DATAMUNGE_OK;
}

/** @brief Whether the name equals @p literal. */
static int named(const char* system, size_t size, const char* literal) {
  return strlen(literal) == size && memcmp(system, literal, size) == 0;
}

/** @brief Parameter @p index or @p fallback. */
static double param_or(const double* params, size_t count, size_t index, double fallback) {
  return index < count ? params[index] : fallback;
}

/** @brief Validates a named system and its parameters for @p dimension. */
static datamunge_status make_builtin(const char* system, size_t system_size, const double* params, size_t count,
                                     size_t dimension, Builtin* b) {
  size_t i, expected;
  for (i = 0; i < count; ++i)
    if (!isfinite(params[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE builtin: complete finite parameters required");
  memset(b, 0, sizeof *b);
  if (named(system, system_size, "exponential_decay")) b->system = 0, expected = 1;
  else if (named(system, system_size, "logistic_growth")) b->system = 1, expected = 1;
  else if (named(system, system_size, "harmonic_oscillator")) b->system = 2, expected = 2;
  else if (named(system, system_size, "van_der_pol")) b->system = 3, expected = 2;
  else if (named(system, system_size, "lorenz")) b->system = 4, expected = 3;
  else return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE builtin: unknown system");
  if (dimension != expected)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE builtin: exact initial-state dimension required");
  switch (b->system) {
    case 0: b->p[0] = param_or(params, count, 0, 1); break;
    case 1:
      b->p[1] = param_or(params, count, 1, 1);
      if (b->p[1] <= 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE builtin: positive logistic capacity required");
      b->p[0] = param_or(params, count, 0, 1);
      break;
    case 2: {
      const double omega = param_or(params, count, 0, 1);
      if (!isfinite(omega * omega))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ODE builtin: finite squared frequency required");
      b->p[0] = omega * omega;
      break;
    }
    case 3: b->p[0] = param_or(params, count, 0, 1); break;
    default:
      b->p[0] = param_or(params, count, 0, 10);
      b->p[1] = param_or(params, count, 1, 28);
      b->p[2] = param_or(params, count, 2, 8. / 3);
      break;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_ode_ODESolver_solve_builtin(const datamunge_ode_ODEOptions* options, const char* system,
                                                       size_t system_size, const double* params, size_t param_count,
                                                       const double* y0, size_t n, double start, double end,
                                                       const datamunge_ode_ODEExecutionLimits* limits,
                                                       datamunge_ode_ODESolution* out) {
  Builtin b;
  datamunge_ode_RHS rhs;
  DATAMUNGE_TRY(make_builtin(system, system_size, params, param_count, n, &b));
  rhs.self = &b;
  rhs.evaluate = builtin_rhs;
  return datamunge_ode_ODESolver_solve(options, &rhs, y0, n, start, end, limits, out);
}

datamunge_status datamunge_ode_ODESolver_trace_builtin(const datamunge_ode_ODEOptions* options, const char* system,
                                                       size_t system_size, const double* params, size_t param_count,
                                                       const double* y0, size_t n, double start, double end,
                                                       const datamunge_ode_ODEExecutionLimits* limits,
                                                       datamunge_ode_ODETrace* out) {
  Builtin b;
  datamunge_ode_RHS rhs;
  DATAMUNGE_TRY(make_builtin(system, system_size, params, param_count, n, &b));
  rhs.self = &b;
  rhs.evaluate = builtin_rhs;
  return datamunge_ode_ODESolver_trace(options, &rhs, y0, n, start, end, limits, out);
}
