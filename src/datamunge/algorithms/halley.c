/** @file halley.c
 *  @brief Shared checked Halley arithmetic and online actual-inspection capture.
 */
#include <datamunge/algorithms/halley.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_HalleyStep hl_step;

/** @brief Size of the C++ HalleyStep (for vector::max_size()). */
#define HALLEY_CXX_STEP_SIZE 72

typedef struct hl_steps {
  hl_step* data;
  size_t size, cap, max_entries;
} hl_steps;

void datamunge_algorithms_HalleyTrace_free(datamunge_algorithms_HalleyTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  trace->steps = NULL;
  trace->step_count = 0;
}

static datamunge_status hl_evaluate(datamunge_algorithms_HalleyFunction f, void* ctx, double x, double* out) {
  double y = 0;
  DATAMUNGE_TRY(f(ctx, x, &y));
  if (!isfinite(y)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Halley callback is nonfinite");
  *out = y;
  return DATAMUNGE_OK;
}

static datamunge_status hl_execute(datamunge_algorithms_HalleyFunction f, datamunge_algorithms_HalleyFunction df,
                                   datamunge_algorithms_HalleyFunction d2f, void* ctx, double x0, double tol,
                                   int max_iter, hl_steps* steps, datamunge_algorithms_HalleyRun* out) {
  if (!f || !df || !d2f || !isfinite(x0) || !isfinite(tol) || tol < 0 || max_iter < 0 || max_iter == INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Halley controls/callbacks invalid");
  datamunge_algorithms_HalleyRun run;
  memset(&run, 0, sizeof run);
  run.result = datamunge_algorithms_RootResult_default();
  run.stop = DATAMUNGE_ALGORITHMS_HALLEY_ITERATION_LIMIT;
  double x = x0;
  for (int j = 0; j <= max_iter; ++j) {
    hl_step record;
    memset(&record, 0, sizeof record);
    hl_step* slot = NULL;
    if (steps) {
      if ((steps->max_entries && steps->size >= steps->max_entries) ||
          steps->size == (size_t)PTRDIFF_MAX / HALLEY_CXX_STEP_SIZE)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Halley online capture limit");
      /* Allocate/admit the whole record before this callback can have side effects. */
      if (steps->size == steps->cap) {
        const size_t next = steps->cap ? steps->cap * 2 : 16;
        hl_step* p = (hl_step*)datamunge_realloc(steps->data, next * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "halley_trace: out of memory");
        steps->data = p;
        steps->cap = next;
      }
      slot = &steps->data[steps->size++];
      *slot = record;
    }
    record.inspection = j + 1;
    record.x = record.next = x;
    DATAMUNGE_TRY(hl_evaluate(f, ctx, x, &record.fx));
    ++run.work.f_calls;
    run.result.root = x;
    run.result.residual = fabs(record.fx);
    if (j < max_iter) run.result.iterations = j + 1;
    if (run.result.residual < tol) {
      run.result.converged = true;
      run.stop = DATAMUNGE_ALGORITHMS_HALLEY_RESIDUAL;
      if (slot) *slot = record;
      *out = run;
      return DATAMUNGE_OK;
    }
    if (j == max_iter) {
      run.stop = DATAMUNGE_ALGORITHMS_HALLEY_ITERATION_LIMIT;
      if (slot) *slot = record;
      *out = run;
      return DATAMUNGE_OK;
    }
    DATAMUNGE_TRY(hl_evaluate(df, ctx, x, &record.derivative));
    ++run.work.df_calls;
    DATAMUNGE_TRY(hl_evaluate(d2f, ctx, x, &record.second_derivative));
    ++run.work.d2f_calls;
    record.derivatives_evaluated = true;
    record.denominator = 2.0 * record.derivative * record.derivative - record.fx * record.second_derivative;
    if (!isfinite(record.denominator)) return datamunge_error(DATAMUNGE_OVERFLOW, "Halley denominator nonfinite");
    if (record.denominator == 0) {
      run.stop = DATAMUNGE_ALGORITHMS_HALLEY_ZERO_DENOMINATOR;
      if (slot) *slot = record;
      *out = run;
      return DATAMUNGE_OK;
    }
    const double correction = 2.0 * record.fx * record.derivative / record.denominator;
    record.next = x - correction;
    if (!isfinite(correction) || !isfinite(record.next))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Halley update nonfinite");
    record.updated = true;
    x = record.next;
    ++run.work.updates;
    if (slot) *slot = record;
  }
  *out = run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_halley_run(datamunge_algorithms_HalleyFunction f,
                                                 datamunge_algorithms_HalleyFunction df,
                                                 datamunge_algorithms_HalleyFunction d2f, void* context, double x0,
                                                 double tol, int max_iter, datamunge_algorithms_HalleyRun* out) {
  return hl_execute(f, df, d2f, context, x0, tol, max_iter, NULL, out);
}

datamunge_status datamunge_algorithms_halley_trace(datamunge_algorithms_HalleyFunction f,
                                                   datamunge_algorithms_HalleyFunction df,
                                                   datamunge_algorithms_HalleyFunction d2f, void* context, double x0,
                                                   double tol, int max_iter, size_t max_entries,
                                                   datamunge_algorithms_HalleyTrace* out) {
  hl_steps s = {NULL, 0, 0, max_entries};
  datamunge_algorithms_HalleyRun run;
  const datamunge_status st = hl_execute(f, df, d2f, context, x0, tol, max_iter, &s, &run);
  if (st != DATAMUNGE_OK) {
    datamunge_free(s.data);
    return st;
  }
  out->run = run;
  out->steps = s.data;
  out->step_count = s.size;
  return DATAMUNGE_OK;
}
