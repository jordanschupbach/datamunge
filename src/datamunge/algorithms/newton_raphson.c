/** @file newton_raphson.c
 *  @brief Canonical checked Newton producer preserving actual legacy callback scheduling.
 */
#include <datamunge/algorithms/newton_raphson.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_NewtonRaphsonTrace nr_trace;
typedef datamunge_algorithms_NewtonRaphsonStep nr_step;
typedef datamunge_algorithms_NewtonRaphsonEvaluation nr_eval;

typedef struct nr_sink {
  nr_trace* t;
  size_t cap, eval_cap, step_cap;
} nr_sink;

const char* datamunge_algorithms_newton_raphson_stop_name(datamunge_algorithms_NewtonRaphsonStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_RESIDUAL: return "residual";
    case DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ZERO_DERIVATIVE: return "zero-derivative";
    case DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ITERATION_LIMIT: return "iteration-limit";
  }
  return "unknown";
}

void datamunge_algorithms_NewtonRaphsonTrace_free(nr_trace* trace) {
  if (!trace) return;
  datamunge_free(trace->evaluations);
  datamunge_free(trace->steps);
  trace->evaluations = NULL;
  trace->evaluation_count = 0;
  trace->steps = NULL;
  trace->step_count = 0;
}

static datamunge_status nr_admit(nr_sink* out, size_t n) {
  if (!out) return DATAMUNGE_OK;
  if (n > SIZE_MAX - out->t->captured_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Newton: count overflow");
  const size_t next = out->t->captured_entries + n;
  if (out->cap && next > out->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Newton: online capture policy");
  out->t->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status nr_grow(void** data, size_t size, size_t* cap, size_t elem) {
  if (size < *cap) return DATAMUNGE_OK;
  const size_t next = *cap ? *cap * 2 : 16;
  void* p = datamunge_realloc(*data, next * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "newton_raphson_trace: out of memory");
  *data = p;
  *cap = next;
  return DATAMUNGE_OK;
}

static datamunge_status nr_push_step(nr_sink* out, const nr_step* s) {
  if (!out) return DATAMUNGE_OK;
  void* data = out->t->steps;
  DATAMUNGE_TRY(nr_grow(&data, out->t->step_count, &out->step_cap, sizeof(nr_step)));
  out->t->steps = (nr_step*)data;
  out->t->steps[out->t->step_count++] = *s;
  return DATAMUNGE_OK;
}

static datamunge_status nr_evaluate(datamunge_algorithms_NewtonRaphsonFunction f,
                                    datamunge_algorithms_NewtonRaphsonFunction df, void* ctx, nr_sink* out,
                                    datamunge_algorithms_NewtonRaphsonRun* r, double x, bool derivative,
                                    double* result) {
  DATAMUNGE_TRY(nr_admit(out, 1));
  double value = 0;
  DATAMUNGE_TRY(derivative ? df(ctx, x, &value) : f(ctx, x, &value));
  if (derivative) ++r->derivative_calls;
  else ++r->function_calls;
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Newton: nonfinite callback");
  if (out) {
    void* data = out->t->evaluations;
    DATAMUNGE_TRY(nr_grow(&data, out->t->evaluation_count, &out->eval_cap, sizeof(nr_eval)));
    out->t->evaluations = (nr_eval*)data;
    nr_eval e = {x, value, derivative};
    out->t->evaluations[out->t->evaluation_count++] = e;
  }
  *result = value;
  return DATAMUNGE_OK;
}

static datamunge_status nr_run(datamunge_algorithms_NewtonRaphsonFunction f,
                               datamunge_algorithms_NewtonRaphsonFunction df, void* ctx, double x0, double tol,
                               int budget, nr_sink* out, datamunge_algorithms_NewtonRaphsonRun* res) {
  if (!f || !df || !isfinite(x0) || !isfinite(tol) || tol < 0 || budget < 0 || budget == INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Newton: complete finite controls/callables required");
  if (out) {
    DATAMUNGE_TRY(nr_admit(out, 3));
    out->t->initial = x0;
    out->t->tolerance = tol;
    out->t->max_iterations = budget;
  }
  datamunge_algorithms_NewtonRaphsonRun r;
  memset(&r, 0, sizeof r);
  r.result = datamunge_algorithms_RootResult_default();
  r.stop = DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ITERATION_LIMIT;
  double x = x0;
  for (int index = 0;; ++index) {
    DATAMUNGE_TRY(nr_admit(out, 1));
    nr_step s;
    memset(&s, 0, sizeof s);
    s.x = x;
    s.next = x;
    s.at_limit = index == budget;
    DATAMUNGE_TRY(nr_evaluate(f, df, ctx, out, &r, x, false, &s.fx));
    ++r.inspections;
    r.result.root = x;
    r.result.residual = fabs(s.fx);
    r.result.iterations = s.at_limit ? budget : index + 1;
    if (r.result.residual < tol) {
      r.result.converged = true;
      r.stop = DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_RESIDUAL;
      DATAMUNGE_TRY(nr_push_step(out, &s));
      *res = r;
      return DATAMUNGE_OK;
    }
    if (s.at_limit) {
      r.stop = DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ITERATION_LIMIT;
      DATAMUNGE_TRY(nr_push_step(out, &s));
      *res = r;
      return DATAMUNGE_OK;
    }
    DATAMUNGE_TRY(nr_evaluate(f, df, ctx, out, &r, x, true, &s.derivative));
    s.derivative_evaluated = true;
    if (s.derivative == 0) {
      r.stop = DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ZERO_DERIVATIVE;
      DATAMUNGE_TRY(nr_push_step(out, &s));
      *res = r;
      return DATAMUNGE_OK;
    }
    s.correction = s.fx / s.derivative;
    s.next = x - s.correction;
    if (!isfinite(s.correction) || !isfinite(s.next))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Newton: nonfinite correction/point");
    s.updated = true;
    x = s.next;
    ++r.updates;
    DATAMUNGE_TRY(nr_push_step(out, &s));
  }
}

datamunge_status datamunge_algorithms_newton_raphson_run(datamunge_algorithms_NewtonRaphsonFunction f,
                                                         datamunge_algorithms_NewtonRaphsonFunction df,
                                                         void* context, double x0, double tol, int max_iter,
                                                         datamunge_algorithms_NewtonRaphsonRun* out) {
  return nr_run(f, df, context, x0, tol, max_iter, NULL, out);
}

datamunge_status datamunge_algorithms_newton_raphson_trace(datamunge_algorithms_NewtonRaphsonFunction f,
                                                           datamunge_algorithms_NewtonRaphsonFunction df,
                                                           void* context, double x0, double tol, int max_iter,
                                                           size_t max_entries, nr_trace* out) {
  nr_trace t;
  memset(&t, 0, sizeof t);
  t.run.result = datamunge_algorithms_RootResult_default();
  t.run.stop = DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ITERATION_LIMIT;
  nr_sink sink = {&t, max_entries, 0, 0};
  const datamunge_status st = nr_run(f, df, context, x0, tol, max_iter, &sink, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_NewtonRaphsonTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
