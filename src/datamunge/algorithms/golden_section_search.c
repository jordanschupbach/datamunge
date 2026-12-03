/** @file golden_section_search.c
 *  @brief Golden-section loop shared by the run and trace entry points.
 */
#include <datamunge/algorithms/golden_section_search.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_GoldenState gs_state;
typedef datamunge_algorithms_GoldenEvent gs_event;

/** @brief Size of the C++ GoldenEvent (for vector::max_size()). */
#define GOLDEN_CXX_EVENT_SIZE 136

typedef struct golden_events {
  datamunge_algorithms_GoldenTrace* trace;
  size_t cap, max_records;
} golden_events;

static datamunge_status golden_coordinate(double x, double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "golden_section_search: nonfinite coordinate arithmetic");
  if (out) *out = x;
  return DATAMUNGE_OK;
}

/** @brief Admits (and reserves room for) one more record. */
static datamunge_status golden_admit(golden_events* ev) {
  if (!ev) return DATAMUNGE_OK;
  datamunge_algorithms_GoldenTrace* t = ev->trace;
  if ((ev->max_records && t->event_count >= ev->max_records) ||
      t->event_count == (size_t)PTRDIFF_MAX / GOLDEN_CXX_EVENT_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "golden_section_trace: complete record limit");
  if (t->event_count == ev->cap) {
    const size_t next = ev->cap ? ev->cap * 2 : 16;
    gs_event* p = (gs_event*)datamunge_realloc(t->events, next * sizeof(gs_event));
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "golden_section_trace: out of memory");
    t->events = p;
    ev->cap = next;
  }
  return DATAMUNGE_OK;
}

static datamunge_status golden_evaluate(datamunge_algorithms_GoldenObjective f, void* ctx, double x, double* out) {
  double value = 0;
  DATAMUNGE_TRY(f(ctx, x, &value));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "golden_section_search: nonfinite objective");
  *out = value;
  return DATAMUNGE_OK;
}

static gs_state golden_state(double a, double b, double c, double d, double fc, double fd) {
  gs_state s = {a, b, c, d, fc, fd};
  return s;
}

static void golden_push(golden_events* ev, datamunge_algorithms_GoldenEventKind kind, int iteration, bool kept_right,
                        gs_state before, gs_state after, double x, double value, size_t evaluations) {
  if (!ev) return;
  gs_event* e = &ev->trace->events[ev->trace->event_count++];
  memset(e, 0, sizeof *e);
  e->kind = kind;
  e->iteration = iteration;
  e->kept_right = kept_right;
  e->before = before;
  e->after = after;
  e->evaluated_x = x;
  e->evaluated_value = value;
  e->evaluations = evaluations;
}

static datamunge_status golden_execute(datamunge_algorithms_GoldenObjective f, void* ctx, double a, double b,
                                       double tol, int max_iter, golden_events* ev,
                                       datamunge_algorithms_GoldenRun* out) {
  if (!isfinite(a) || !isfinite(b) || a > b || !isfinite(tol) || tol < 0 || max_iter < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "golden_section_search: ordered finite endpoints, nonnegative finite tolerance and update "
                           "limit required");
  DATAMUNGE_TRY(golden_coordinate(b - a, NULL));
  const double invphi = (sqrt(5.0) - 1.0) / 2.0;
  double c = 0, d = 0, fc = 0, fd = 0;
  DATAMUNGE_TRY(golden_coordinate(b - invphi * (b - a), &c));
  DATAMUNGE_TRY(golden_coordinate(a + invphi * (b - a), &d));
  DATAMUNGE_TRY(golden_admit(ev));
  DATAMUNGE_TRY(golden_evaluate(f, ctx, c, &fc));
  DATAMUNGE_TRY(golden_evaluate(f, ctx, d, &fd));
  int it = 0;
  golden_push(ev, DATAMUNGE_ALGORITHMS_GOLDEN_INITIAL, 0, false, golden_state(a, b, c, d, fc, fd),
              golden_state(a, b, c, d, fc, fd), 0, 0, 2);
  while (b - a > tol && it < max_iter) {
    DATAMUNGE_TRY(golden_admit(ev));
    const gs_state before = golden_state(a, b, c, d, fc, fd);
    const bool kept_right = fc < fd;
    double new_x, new_value;
    if (fc < fd) {
      a = c;
      c = d;
      fc = fd;
      DATAMUNGE_TRY(golden_coordinate(a + invphi * (b - a), &d));
      DATAMUNGE_TRY(golden_evaluate(f, ctx, d, &fd));
      new_x = d;
      new_value = fd;
    } else {
      b = d;
      d = c;
      fd = fc;
      DATAMUNGE_TRY(golden_coordinate(b - invphi * (b - a), &c));
      DATAMUNGE_TRY(golden_evaluate(f, ctx, c, &fc));
      new_x = c;
      new_value = fc;
    }
    ++it;
    golden_push(ev, DATAMUNGE_ALGORITHMS_GOLDEN_STEP, it, kept_right, before, golden_state(a, b, c, d, fc, fd), new_x,
                new_value, (size_t)it + 2);
  }
  DATAMUNGE_TRY(golden_admit(ev));
  double x = 0, value = 0;
  DATAMUNGE_TRY(golden_coordinate(0.5 * (a + b), &x));
  DATAMUNGE_TRY(golden_evaluate(f, ctx, x, &value));
  const gs_state final_state = golden_state(a, b, c, d, fc, fd);
  const size_t calls = (size_t)it + 3;
  golden_push(ev, DATAMUNGE_ALGORITHMS_GOLDEN_STOP, it, false, final_state, final_state, x, value, calls);
  out->result.argmax = x;
  out->result.value = value;
  out->result.iterations = it;
  out->final_state = final_state;
  out->evaluations = calls;
  out->stop = b - a <= tol ? DATAMUNGE_ALGORITHMS_GOLDEN_WIDTH : DATAMUNGE_ALGORITHMS_GOLDEN_ITERATION_LIMIT;
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_golden_stop_name(datamunge_algorithms_GoldenStop stop) {
  switch (stop) {
    case DATAMUNGE_ALGORITHMS_GOLDEN_WIDTH: return "width";
    case DATAMUNGE_ALGORITHMS_GOLDEN_ITERATION_LIMIT: return "iteration_limit";
  }
  return "unknown";
}

void datamunge_algorithms_GoldenTrace_free(datamunge_algorithms_GoldenTrace* t) {
  if (!t) return;
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_golden_section_run(datamunge_algorithms_GoldenObjective f, void* context,
                                                         double a, double b, double tol, int max_iter,
                                                         datamunge_algorithms_GoldenRun* out) {
  datamunge_algorithms_GoldenRun r;
  memset(&r, 0, sizeof r);
  DATAMUNGE_TRY(golden_execute(f, context, a, b, tol, max_iter, NULL, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golden_section_trace(datamunge_algorithms_GoldenObjective f, void* context,
                                                           double a, double b, double tol, int max_iter,
                                                           size_t max_records,
                                                           datamunge_algorithms_GoldenTrace* out) {
  datamunge_algorithms_GoldenTrace t;
  memset(&t, 0, sizeof t);
  golden_events ev = {&t, 0, max_records};
  const datamunge_status st = golden_execute(f, context, a, b, tol, max_iter, &ev, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GoldenTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
