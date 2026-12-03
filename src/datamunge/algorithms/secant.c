/** @file secant.c
 *  @brief One finite secant stream with normalized proposals and explicit unresolved outcomes. */
#include <datamunge/algorithms/secant.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_SecantOptions datamunge_algorithms_SecantOptions_default(void) {
  datamunge_algorithms_SecantOptions o;
  o.max_iterations = 100;
  o.tolerance = 1e-10;
  o.max_evaluations = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_SecantRun_free(datamunge_algorithms_SecantRun* run) {
  if (!run) return;
  datamunge_free(run->evaluations);
  datamunge_free(run->steps);
  run->evaluations = NULL;
  run->evaluation_count = 0;
  run->steps = NULL;
  run->step_count = 0;
}

typedef struct sec_state {
  datamunge_algorithms_SecantFunction f;
  void* context;
  const datamunge_algorithms_SecantOptions* o;
  int capture;
  size_t retained;
  size_t evaluation_cap;
  size_t step_cap;
  datamunge_algorithms_SecantRun* out;
} sec_state;

static datamunge_status sec_admit(sec_state* s) {
  if (!s->capture) return DATAMUNGE_OK;
  if (s->retained == SIZE_MAX || (s->o->max_trace_entries && s->retained >= s->o->max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "secant: capture policy");
  ++s->retained;
  return DATAMUNGE_OK;
}

static datamunge_status sec_evaluate(sec_state* s, double x, double* value) {
  datamunge_algorithms_SecantRun* out = s->out;
  if (out->function_evaluations == SIZE_MAX ||
      (s->o->max_evaluations && out->function_evaluations >= s->o->max_evaluations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "secant: callback policy");
  DATAMUNGE_TRY(sec_admit(s));
  ++out->function_evaluations;
  double v = 0;
  DATAMUNGE_TRY(s->f(s->context, x, &v));
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "secant: nonfinite callback");
  if (s->capture) {
    if (out->evaluation_count == s->evaluation_cap) {
      const size_t cap = s->evaluation_cap ? s->evaluation_cap * 2 : 16;
      datamunge_algorithms_SecantEvaluation* grown =
          (datamunge_algorithms_SecantEvaluation*)datamunge_realloc(out->evaluations, cap * sizeof *grown);
      if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "secant: out of memory");
      out->evaluations = grown;
      s->evaluation_cap = cap;
    }
    out->evaluations[out->evaluation_count].x = x;
    out->evaluations[out->evaluation_count].value = v;
    ++out->evaluation_count;
  }
  *value = v;
  return DATAMUNGE_OK;
}

static datamunge_status sec_push_step(sec_state* s, const datamunge_algorithms_SecantStep* step) {
  datamunge_algorithms_SecantRun* out = s->out;
  if (!s->capture) return DATAMUNGE_OK;
  if (out->step_count == s->step_cap) {
    const size_t cap = s->step_cap ? s->step_cap * 2 : 16;
    datamunge_algorithms_SecantStep* grown =
        (datamunge_algorithms_SecantStep*)datamunge_realloc(out->steps, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "secant: out of memory");
    out->steps = grown;
    s->step_cap = cap;
  }
  out->steps[out->step_count++] = *step;
  return DATAMUNGE_OK;
}

static int sec_success(const sec_state* s, double value) {
  return value == 0 || (s->o->tolerance > 0 && fabs(value) <= s->o->tolerance);
}

static datamunge_status sec_solve(sec_state* s, double x0, double x1, datamunge_algorithms_SecantStop* stop) {
  const datamunge_algorithms_SecantOptions* o = s->o;
  datamunge_algorithms_SecantRun* out = s->out;
  double f0 = 0, f1 = 0;
  DATAMUNGE_TRY(sec_evaluate(s, x0, &f0));
  DATAMUNGE_TRY(sec_evaluate(s, x1, &f1));
  out->result.root = x1;
  out->result.residual = fabs(f1);
  if (sec_success(s, f0)) {
    out->result.root = x0;
    out->result.residual = fabs(f0);
    *stop = DATAMUNGE_ALGORITHMS_SECANT_RESIDUAL;
    return DATAMUNGE_OK;
  }
  if (sec_success(s, f1)) {
    *stop = DATAMUNGE_ALGORITHMS_SECANT_RESIDUAL;
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < o->max_iterations; ++i) {
    DATAMUNGE_TRY(sec_admit(s));
    ++out->proposals;
    datamunge_algorithms_SecantStep event;
    memset(&event, 0, sizeof event);
    event.previous = x0;
    event.current = x1;
    event.f_previous = f0;
    event.f_current = f1;
    if (f0 == f1) {
      event.proposal = x1;
      DATAMUNGE_TRY(sec_push_step(s, &event));
      *stop = DATAMUNGE_ALGORITHMS_SECANT_HORIZONTAL;
      return DATAMUNGE_OK;
    }
    const long double l0 = fabsl((long double)f0), l1 = fabsl((long double)f1);
    const long double scale = l0 < l1 ? l1 : l0, a = f0 / scale, b = f1 / scale, denominator = b - a,
                      ratio = b / denominator;
    event.normalized_denominator = denominator;
    const long double proposal = ratio >= 0 && ratio <= 1 ? (1 - ratio) * x1 + ratio * x0
                                                          : (long double)x1 - ratio * ((long double)x1 - x0);
    event.proposal = proposal;
    if (!isfinite(proposal) || fabsl(proposal) > DBL_MAX) {
      DATAMUNGE_TRY(sec_push_step(s, &event));
      *stop = DATAMUNGE_ALGORITHMS_SECANT_ARITHMETIC_RANGE;
      return DATAMUNGE_OK;
    }
    const double x2 = (double)proposal;
    if (x2 == x1) {
      DATAMUNGE_TRY(sec_push_step(s, &event));
      *stop = DATAMUNGE_ALGORITHMS_SECANT_STAGNATION;
      return DATAMUNGE_OK;
    }
    double f2 = 0;
    DATAMUNGE_TRY(sec_evaluate(s, x2, &f2));
    event.evaluated = true;
    event.value = f2;
    ++out->result.iterations;
    out->result.root = x2;
    out->result.residual = fabs(f2);
    DATAMUNGE_TRY(sec_push_step(s, &event));
    if (sec_success(s, f2)) {
      *stop = DATAMUNGE_ALGORITHMS_SECANT_RESIDUAL;
      return DATAMUNGE_OK;
    }
    x0 = x1;
    f0 = f1;
    x1 = x2;
    f1 = f2;
  }
  *stop = DATAMUNGE_ALGORITHMS_SECANT_BUDGET;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_secant_run(datamunge_algorithms_SecantFunction f, void* context, double x0,
                                                 double x1, const datamunge_algorithms_SecantOptions* options,
                                                 int capture, datamunge_algorithms_SecantRun* out) {
  memset(out, 0, sizeof *out);
  out->stop = DATAMUNGE_ALGORITHMS_SECANT_BUDGET;
  const datamunge_algorithms_SecantOptions o = options ? *options : datamunge_algorithms_SecantOptions_default();
  if (!f || !isfinite(x0) || !isfinite(x1) || !isfinite(o.tolerance) || o.tolerance < 0 ||
      o.max_iterations > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "secant: callback/points/controls");
  sec_state s = {f, context, &o, capture, 0, 0, 0, out};
  datamunge_algorithms_SecantStop stop = DATAMUNGE_ALGORITHMS_SECANT_BUDGET;
  const datamunge_status st = sec_solve(&s, x0, x1, &stop);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SecantRun_free(out);
    memset(out, 0, sizeof *out);
    return st;
  }
  out->stop = stop;
  out->result.converged = stop == DATAMUNGE_ALGORITHMS_SECANT_RESIDUAL;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_secant(datamunge_algorithms_SecantFunction f, void* context, double x0,
                                             double x1, double tol, int max_iter,
                                             datamunge_algorithms_RootResult* out) {
  memset(out, 0, sizeof *out);
  if (max_iter < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "secant: negative attempt budget");
  datamunge_algorithms_SecantOptions o = datamunge_algorithms_SecantOptions_default();
  o.max_iterations = (size_t)max_iter;
  o.tolerance = tol;
  datamunge_algorithms_SecantRun run;
  DATAMUNGE_TRY(datamunge_algorithms_secant_run(f, context, x0, x1, &o, 0, &run));
  *out = run.result;
  datamunge_algorithms_SecantRun_free(&run);
  return DATAMUNGE_OK;
}
