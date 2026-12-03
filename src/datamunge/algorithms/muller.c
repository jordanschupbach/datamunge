/** @file muller.c
 *  @brief Shared checked real quadratic root producer with actual callback/proposal capture.
 */
#include <datamunge/algorithms/muller.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_MullerTrace mu_trace;
typedef datamunge_algorithms_MullerStep mu_step;
typedef datamunge_algorithms_MullerEvaluation mu_eval;

typedef struct mu_sink {
  mu_trace* t;
  size_t cap, eval_cap, step_cap;
} mu_sink;

const char* datamunge_algorithms_muller_stop_name(datamunge_algorithms_MullerStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_MULLER_RESIDUAL: return "residual";
    case DATAMUNGE_ALGORITHMS_MULLER_COINCIDENT_NODES: return "coincident-nodes";
    case DATAMUNGE_ALGORITHMS_MULLER_ZERO_DENOMINATOR: return "zero-denominator";
    case DATAMUNGE_ALGORITHMS_MULLER_ITERATION_LIMIT: return "iteration-limit";
  }
  return "unknown";
}

void datamunge_algorithms_MullerTrace_free(mu_trace* trace) {
  if (!trace) return;
  datamunge_free(trace->evaluations);
  datamunge_free(trace->steps);
  trace->evaluations = NULL;
  trace->evaluation_count = 0;
  trace->steps = NULL;
  trace->step_count = 0;
}

/** @brief Assigns a produced value to dst, or returns DATAMUNGE_OVERFLOW when it is nonfinite. */
#define MU_FINITE(dst, expr)                                                                     \
  do {                                                                                           \
    const double mu_v_ = (expr);                                                                 \
    if (!isfinite(mu_v_)) return datamunge_error(DATAMUNGE_OVERFLOW, "muller: nonfinite produced arithmetic"); \
    (dst) = mu_v_;                                                                               \
  } while (0)

static datamunge_status mu_admit(mu_sink* out, size_t amount) {
  if (!out) return DATAMUNGE_OK;
  const size_t have = out->t->captured_entries;
  if (amount > SIZE_MAX - have || (out->cap && (have > out->cap || amount > out->cap - have)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "muller: capture quota exceeded");
  out->t->captured_entries += amount;
  return DATAMUNGE_OK;
}

static datamunge_status mu_grow(void** data, size_t size, size_t* cap, size_t elem) {
  if (size < *cap) return DATAMUNGE_OK;
  const size_t next = *cap ? *cap * 2 : 16;
  void* p = datamunge_realloc(*data, next * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "muller_trace: out of memory");
  *data = p;
  *cap = next;
  return DATAMUNGE_OK;
}

static datamunge_status mu_evaluate(datamunge_algorithms_MullerFunction f, void* ctx, mu_sink* out,
                                    datamunge_algorithms_MullerRun* result, double point, bool initial,
                                    double* value_out) {
  DATAMUNGE_TRY(mu_admit(out, 1));
  double value = 0;
  DATAMUNGE_TRY(f(ctx, point, &value));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "muller: nonfinite callback result");
  ++result->evaluations;
  if (out) {
    void* data = out->t->evaluations;
    DATAMUNGE_TRY(mu_grow(&data, out->t->evaluation_count, &out->eval_cap, sizeof(mu_eval)));
    out->t->evaluations = (mu_eval*)data;
    mu_eval e = {point, value, initial};
    out->t->evaluations[out->t->evaluation_count++] = e;
  }
  *value_out = value;
  return DATAMUNGE_OK;
}

static datamunge_status mu_capture(mu_sink* out, const mu_step* step) {
  if (!out) return DATAMUNGE_OK;
  DATAMUNGE_TRY(mu_admit(out, 1));
  void* data = out->t->steps;
  DATAMUNGE_TRY(mu_grow(&data, out->t->step_count, &out->step_cap, sizeof(mu_step)));
  out->t->steps = (mu_step*)data;
  out->t->steps[out->t->step_count++] = *step;
  return DATAMUNGE_OK;
}

static datamunge_algorithms_RootResult mu_root(bool converged, double root, int iterations, double residual) {
  datamunge_algorithms_RootResult r = {converged, root, iterations, residual};
  return r;
}

static datamunge_status mu_run(datamunge_algorithms_MullerFunction f, void* ctx, double x[3], double tol, int budget,
                               mu_sink* out, datamunge_algorithms_MullerRun* res) {
  if (!f || !isfinite(tol) || tol < 0 || budget < 0 || budget == INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "muller: invalid callable or controls");
  for (int i = 0; i < 3; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "muller: finite seeds required");
  if (out) {
    DATAMUNGE_TRY(mu_admit(out, 5));
    memcpy(out->t->initial, x, 3 * sizeof(double));
    out->t->tolerance = tol;
    out->t->max_iterations = budget;
  }
  datamunge_algorithms_MullerRun result;
  memset(&result, 0, sizeof result);
  result.result = datamunge_algorithms_RootResult_default();
  result.stop = DATAMUNGE_ALGORITHMS_MULLER_ITERATION_LIMIT;
  double values[3];
  for (int i = 0; i < 3; ++i) DATAMUNGE_TRY(mu_evaluate(f, ctx, out, &result, x[i], true, &values[i]));
  for (int i = 1; i <= budget; ++i) {
    ++result.inspections;
    result.result = mu_root(false, x[2], i, fabs(values[2]));
    mu_step step;
    memset(&step, 0, sizeof step);
    step.legacy_iteration = i;
    memcpy(step.x, x, sizeof step.x);
    memcpy(step.f, values, sizeof step.f);
    step.next = x[2];
    if (fabs(values[2]) < tol) {
      result.result.converged = true;
      result.stop = DATAMUNGE_ALGORITHMS_MULLER_RESIDUAL;
      DATAMUNGE_TRY(mu_capture(out, &step));
      *res = result;
      return DATAMUNGE_OK;
    }
    double sum, t1, t2, d0, d1, sq, prod;
    MU_FINITE(step.h0, x[1] - x[0]);
    MU_FINITE(step.h1, x[2] - x[1]);
    MU_FINITE(sum, step.h1 + step.h0);
    if (step.h0 == 0 || step.h1 == 0 || sum == 0) {
      result.stop = DATAMUNGE_ALGORITHMS_MULLER_COINCIDENT_NODES;
      DATAMUNGE_TRY(mu_capture(out, &step));
      *res = result;
      return DATAMUNGE_OK;
    }
    MU_FINITE(t1, values[1] - values[0]);
    MU_FINITE(d0, t1 / step.h0);
    MU_FINITE(t2, values[2] - values[1]);
    MU_FINITE(d1, t2 / step.h1);
    MU_FINITE(t1, d1 - d0);
    MU_FINITE(step.a, t1 / sum);
    MU_FINITE(t1, step.a * step.h1);
    MU_FINITE(step.b, t1 + d1);
    step.c = values[2];
    MU_FINITE(sq, step.b * step.b);
    MU_FINITE(t1, 4. * step.a);
    MU_FINITE(prod, t1 * step.c);
    MU_FINITE(step.discriminant_raw, sq - prod);
    step.discriminant_used = step.discriminant_raw;
    if (step.discriminant_raw < 0) {
      step.clamped = true;
      step.discriminant_used = 0;
      ++result.clamped_discriminants;
    }
    step.quadratic = true;
    const double square = sqrt(step.discriminant_used);
    double plus, minus;
    MU_FINITE(plus, step.b + square);
    MU_FINITE(minus, step.b - square);
    step.denominator = fabs(plus) > fabs(minus) ? plus : minus;
    if (step.denominator == 0) {
      result.stop = DATAMUNGE_ALGORITHMS_MULLER_ZERO_DENOMINATOR;
      DATAMUNGE_TRY(mu_capture(out, &step));
      *res = result;
      return DATAMUNGE_OK;
    }
    MU_FINITE(t1, 2. * step.c);
    MU_FINITE(t2, t1 / step.denominator);
    MU_FINITE(step.next, x[2] - t2);
    step.updated = true;
    DATAMUNGE_TRY(mu_capture(out, &step));
    x[0] = x[1];
    x[1] = x[2];
    x[2] = step.next;
    double fresh = 0;
    DATAMUNGE_TRY(mu_evaluate(f, ctx, out, &result, step.next, false, &fresh));
    values[0] = values[1];
    values[1] = values[2];
    values[2] = fresh;
    ++result.updates;
  }
  ++result.inspections;
  result.result = mu_root(fabs(values[2]) < tol, x[2], budget, fabs(values[2]));
  result.stop = result.result.converged ? DATAMUNGE_ALGORITHMS_MULLER_RESIDUAL : DATAMUNGE_ALGORITHMS_MULLER_ITERATION_LIMIT;
  mu_step final_step;
  memset(&final_step, 0, sizeof final_step);
  final_step.legacy_iteration = budget;
  final_step.at_limit = true;
  memcpy(final_step.x, x, sizeof final_step.x);
  memcpy(final_step.f, values, sizeof final_step.f);
  final_step.next = x[2];
  DATAMUNGE_TRY(mu_capture(out, &final_step));
  *res = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_muller_run(datamunge_algorithms_MullerFunction f, void* context, double x0,
                                                 double x1, double x2, double tol, int max_iter,
                                                 datamunge_algorithms_MullerRun* out) {
  double x[3] = {x0, x1, x2};
  return mu_run(f, context, x, tol, max_iter, NULL, out);
}

datamunge_status datamunge_algorithms_muller_trace(datamunge_algorithms_MullerFunction f, void* context, double x0,
                                                   double x1, double x2, double tol, int max_iter,
                                                   size_t max_entries, mu_trace* out) {
  mu_trace t;
  memset(&t, 0, sizeof t);
  t.run.result = datamunge_algorithms_RootResult_default();
  t.run.stop = DATAMUNGE_ALGORITHMS_MULLER_ITERATION_LIMIT;
  mu_sink sink = {&t, max_entries, 0, 0};
  double x[3] = {x0, x1, x2};
  const datamunge_status st = mu_run(f, context, x, tol, max_iter, &sink, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_MullerTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
