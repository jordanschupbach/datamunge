/** @file goldschmidt_division.c
 *  @brief Shared Goldschmidt loop for the plain, counted and traced entry points.
 */
#include <datamunge/algorithms/goldschmidt_division.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_GoldschmidtStep gd_step;

/** @brief Size of the C++ GoldschmidtStep (for vector::max_size()). */
#define GD_CXX_STEP_SIZE 48

typedef struct gd_steps {
  datamunge_algorithms_GoldschmidtTrace* trace;
  size_t cap, max_records;
} gd_steps;

static datamunge_status gd_execute(double numerator, double denominator, int max_updates, gd_steps* steps,
                                   datamunge_algorithms_GoldschmidtRun* out) {
  if (!isfinite(numerator) || !isfinite(denominator) || denominator == 0 || max_updates < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "goldschmidt_division: finite operands, nonzero divisor and nonnegative budget required");
  const double s = denominator < 0.0 ? -1.0 : 1.0;
  const double d = fabs(denominator);
  int e = 0;
  const double m = frexp(d, &e);
  double N = ldexp(numerator, -e);
  double D = m;
  datamunge_algorithms_GoldschmidtRun run;
  memset(&run, 0, sizeof run);
  run.sign = s;
  run.exponent = e;
  run.initial.numerator = N;
  run.initial.denominator = D;
  for (int i = 0; i < max_updates; ++i) {
    if (steps) {
      datamunge_algorithms_GoldschmidtTrace* t = steps->trace;
      if ((steps->max_records && t->step_count >= steps->max_records) ||
          t->step_count >= (size_t)PTRDIFF_MAX / GD_CXX_STEP_SIZE)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "goldschmidt_trace: complete update-record quota");
      if (t->step_count == steps->cap) {
        const size_t next = steps->cap ? steps->cap * 2 : 16;
        gd_step* p = (gd_step*)datamunge_realloc(t->steps, next * sizeof(gd_step));
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "goldschmidt_trace: out of memory");
        t->steps = p;
        steps->cap = next;
      }
    }
    const datamunge_algorithms_GoldschmidtState before = {N, D};
    const double f = 2.0 - D;
    N *= f;
    D *= f;
    ++run.updates;
    run.loop_multiplications += 2;
    if (steps) {
      gd_step* st = &steps->trace->steps[steps->trace->step_count++];
      st->update = run.updates;
      st->before = before;
      st->factor = f;
      st->after.numerator = N;
      st->after.denominator = D;
    }
    if (fabs(D - 1.0) < 1e-16) break;
  }
  run.quotient = s * N;
  run.final_state.numerator = N;
  run.final_state.denominator = D;
  run.stop = fabs(D - 1.0) < 1e-16 ? DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_TOLERANCE
                                   : DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_ITERATION_LIMIT;
  *out = run;
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_goldschmidt_stop_name(datamunge_algorithms_GoldschmidtStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_TOLERANCE: return "tolerance";
    case DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_ITERATION_LIMIT: return "iteration_limit";
  }
  return "unknown";
}

void datamunge_algorithms_GoldschmidtTrace_free(datamunge_algorithms_GoldschmidtTrace* t) {
  if (!t) return;
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_goldschmidt_division(double numerator, double denominator, double* out) {
  datamunge_algorithms_GoldschmidtRun run = {0};
  DATAMUNGE_TRY(gd_execute(numerator, denominator, 60, NULL, &run));
  *out = run.quotient;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_goldschmidt_run(double numerator, double denominator, int max_updates,
                                                      datamunge_algorithms_GoldschmidtRun* out) {
  return gd_execute(numerator, denominator, max_updates, NULL, out);
}

datamunge_status datamunge_algorithms_goldschmidt_trace(double numerator, double denominator, int max_updates,
                                                        size_t max_records,
                                                        datamunge_algorithms_GoldschmidtTrace* out) {
  datamunge_algorithms_GoldschmidtTrace t;
  memset(&t, 0, sizeof t);
  gd_steps steps = {&t, 0, max_records};
  const datamunge_status st = gd_execute(numerator, denominator, max_updates, &steps, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GoldschmidtTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
