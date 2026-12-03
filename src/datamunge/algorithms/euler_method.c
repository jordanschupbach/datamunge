/** @file euler_method.c
 *  @brief Validated forward-Euler kernel with optional derivative capture (see euler_method.h).
 */
#include <datamunge/algorithms/euler_method.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_EulerOutcome_free(datamunge_algorithms_EulerOutcome* o) {
  if (!o) return;
  datamunge_free(o->solution.t);
  datamunge_free(o->solution.y);
  memset(o, 0, sizeof *o);
}

void datamunge_algorithms_EulerTrace_free(datamunge_algorithms_EulerTrace* t) {
  if (!t) return;
  datamunge_algorithms_EulerOutcome_free(&t->outcome);
  datamunge_free(t->derivatives);
  memset(t, 0, sizeof *t);
}

/* std::vector<T>::max_size() of libstdc++ for 8-byte doubles and 24-byte vectors: the C++ API
 * reports these container limits, so the C port keeps them. */
#define MAX_DOUBLES ((size_t)PTRDIFF_MAX / sizeof(double))
#define MAX_ROWS ((size_t)PTRDIFF_MAX / (3 * sizeof(void*)))

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euler count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euler history geometry overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

typedef struct geometry {
  size_t dimension, steps, samples, slot, updates;
} geometry;

static datamunge_status make_geometry(size_t dimension, int steps, geometry* g) {
  if (!dimension || steps < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Euler needs nonempty state and positive steps");
  const size_t n = (size_t)steps;
  size_t samples = 0, slot = 0, cells = 0, updates = 0, unused = 0;
  DATAMUNGE_TRY(add(n, 1, &samples));
  DATAMUNGE_TRY(add(dimension, 1, &slot));
  DATAMUNGE_TRY(multiply(samples, dimension, &cells));
  DATAMUNGE_TRY(multiply(n, dimension, &updates));
  if (dimension > MAX_DOUBLES || samples > MAX_DOUBLES || samples > MAX_ROWS || cells > MAX_DOUBLES)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euler intrinsic history exceeds container geometry");
  DATAMUNGE_TRY(multiply(samples, slot, &unused));
  g->dimension = dimension;
  g->steps = n;
  g->samples = samples;
  g->slot = slot;
  g->updates = updates;
  return DATAMUNGE_OK;
}

static datamunge_status trace_size(const geometry* g, size_t* out) {
  if (g->steps > MAX_ROWS) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euler derivative container exceeded");
  size_t sum = 0;
  DATAMUNGE_TRY(add(g->samples, g->steps, &sum));
  return multiply(sum, g->slot, out);
}

datamunge_status datamunge_algorithms_euler_trace_size(size_t dimension, int steps, size_t* out) {
  geometry g = {0};
  DATAMUNGE_TRY(make_geometry(dimension, steps, &g));
  return trace_size(&g, out);
}

static datamunge_status validate(datamunge_algorithms_OdeSystem f, const double* y0, size_t dim, double t0, double t1,
                                 int steps, geometry* g) {
  if (!f || !isfinite(t0) || !isfinite(t1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Euler requires a callback and finite endpoints");
  DATAMUNGE_TRY(make_geometry(dim, steps, g));
  for (size_t i = 0; i < dim; ++i)
    if (!isfinite(y0[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Euler initial state must be finite");
  return DATAMUNGE_OK;
}

static datamunge_status finite_time(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Euler time arithmetic overflow");
  *out = (double)x;
  return DATAMUNGE_OK;
}

static datamunge_status grid(double t0, double t1, const geometry* g, double* times, double* h) {
  const long double interval = (long double)t1 - t0;
  DATAMUNGE_TRY(finite_time(interval / g->steps, h));
  if (t0 != t1 && *h == 0) return datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "Euler nonzero time step underflowed");
  times[0] = t0;
  for (size_t i = 1; i < g->samples; ++i) {
    double next = t1;
    if (i != g->steps) DATAMUNGE_TRY(finite_time((long double)t0 + (long double)i * *h, &next));
    if ((t1 > t0 && next <= times[i - 1]) || (t1 < t0 && next >= times[i - 1]))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Euler rounded time grid cannot advance");
    times[i] = next;
  }
  return DATAMUNGE_OK;
}

/* Runs the kernel; derivatives (steps x dim) receives every derivative when non-NULL. */
static datamunge_status core(datamunge_algorithms_OdeSystem f, void* user, const double* y0, double t0, double t1,
                             const geometry* g, double* derivatives, datamunge_algorithms_EulerOutcome* out) {
  const size_t dim = g->dimension;
  double* scratch = NULL;
  out->solution.t = datamunge_alloc(g->samples * sizeof(double));
  out->solution.y = datamunge_alloc(g->samples * dim * sizeof(double));
  if (!derivatives) scratch = datamunge_alloc(dim * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!out->solution.t || !out->solution.y || (!derivatives && !scratch)) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Euler: out of memory");
    goto done;
  }
  out->solution.dim = dim;
  if ((st = grid(t0, t1, g, out->solution.t, &out->step_size)) != DATAMUNGE_OK) goto done;
  memcpy(out->solution.y, y0, dim * sizeof(double));
  out->solution.count = 1;
  for (size_t n = 0; n < g->steps; ++n) {
    double* d = derivatives ? derivatives + n * dim : scratch;
    const double* y = out->solution.y + n * dim;
    double* next = out->solution.y + (n + 1) * dim;
    ++out->work.rhs_calls;
    if ((st = f(out->solution.t[n], y, dim, d, user)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < dim; ++i)
      if (!isfinite(d[i])) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Euler derivative must be finite");
        goto done;
      }
    for (size_t i = 0; i < dim; ++i) {
      const double increment = out->step_size * d[i];
      if (!isfinite(increment)) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "Euler derivative increment overflow");
        goto done;
      }
      next[i] = y[i] + increment;
      if (!isfinite(next[i])) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "Euler state update overflow");
        goto done;
      }
    }
    ++out->solution.count;
    ++out->work.steps;
    out->work.scalar_updates += dim;
  }
done:
  datamunge_free(scratch);
  return st;
}

datamunge_status datamunge_algorithms_euler_method_work(datamunge_algorithms_OdeSystem f, void* user, const double* y0,
                                                        size_t dim, double t0, double t1, int steps,
                                                        datamunge_algorithms_EulerOutcome* out) {
  memset(out, 0, sizeof *out);
  geometry g;
  DATAMUNGE_TRY(validate(f, y0, dim, t0, t1, steps, &g));
  const datamunge_status st = core(f, user, y0, t0, t1, &g, NULL, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_EulerOutcome_free(out);
  return st;
}

datamunge_status datamunge_algorithms_euler_method_trace(datamunge_algorithms_OdeSystem f, void* user, const double* y0,
                                                         size_t dim, double t0, double t1, int steps,
                                                         size_t max_entries, datamunge_algorithms_EulerTrace* out) {
  memset(out, 0, sizeof *out);
  geometry g;
  size_t entries = 0;
  DATAMUNGE_TRY(validate(f, y0, dim, t0, t1, steps, &g));
  DATAMUNGE_TRY(trace_size(&g, &entries));
  if (max_entries && entries > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euler capture limit exceeded");
  out->captured_entries = entries;
  out->derivatives = datamunge_alloc(g.updates * sizeof(double));
  datamunge_status st = out->derivatives ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "Euler: out of memory");
  if (st == DATAMUNGE_OK) st = core(f, user, y0, t0, t1, &g, out->derivatives, &out->outcome);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_EulerTrace_free(out);
    return st;
  }
  out->derivative_count = g.steps;
  return DATAMUNGE_OK;
}
