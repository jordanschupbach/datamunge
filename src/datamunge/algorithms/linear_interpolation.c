/* Checked knots, one shared interval/blend producer and a uniform sine study. */
#include <datamunge/algorithms/linear_interpolation.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_LinearInterpolationEvaluation Evaluation;
typedef datamunge_algorithms_LinearInterpolationTrace Trace;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

datamunge_status datamunge_algorithms_linear_interpolation_validate(const double* xs, size_t nx, const double* ys,
                                                                   size_t ny) {
  if (nx < 2 || nx != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear interpolation complete shape");
  for (size_t i = 0; i < nx; ++i)
    if (!isfinite(xs[i]) || !isfinite(ys[i]) || (i && !(xs[i] > xs[i - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear interpolation finite strictly ordered knots");
  return DATAMUNGE_OK;
}

static void probe(Trace* capture, unsigned kind, size_t index, double knot, bool predicate) {
  if (capture) {
    datamunge_algorithms_LinearInterpolationProbe p = {index, knot, predicate, kind};
    capture->probes[capture->probe_count++] = p;
  }
}

/* Probes go into capture->probes, preallocated with 2 + bit_width(n) slots. */
static datamunge_status evaluate(const double* xs, const double* ys, size_t n, double x, Trace* capture,
                                 Evaluation* res) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear interpolation finite query");
  Evaluation out;
  memset(&out, 0, sizeof out);
  out.query = x;
  size_t k = 0;
  const bool first = x <= xs[0];
  ++out.endpoint_tests;
  probe(capture, 0, 0, xs[0], first);
  if (!first) {
    const size_t penultimate = n - 2;
    const bool last = x >= xs[penultimate];
    ++out.endpoint_tests;
    probe(capture, 1, penultimate, xs[penultimate], last);
    if (last) k = penultimate;
    else {
      size_t lo = 0, hi = n;
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const bool less = x < xs[mid];
        ++out.binary_tests;
        probe(capture, 2, mid, xs[mid], less);
        if (less) hi = mid;
        else lo = mid + 1;
      }
      k = lo - 1;
    }
  }
  out.interval = k;
  out.left_x = xs[k];
  out.right_x = xs[k + 1];
  out.left_y = ys[k];
  out.right_y = ys[k + 1];
  out.extrapolated = x < xs[0] || x > xs[n - 1];
  if (x == xs[k]) {
    out.exact_node = true;
    out.value = ys[k];
    *res = out;
    return DATAMUNGE_OK;
  }
  if (x == xs[k + 1]) {
    out.exact_node = true;
    out.fraction = 1;
    out.value = ys[k + 1];
    *res = out;
    return DATAMUNGE_OK;
  }
  const double dx = x - xs[k], width = xs[k + 1] - xs[k], t = dx / width, dy = ys[k + 1] - ys[k], scaled = t * dy,
               value = ys[k] + scaled;
  if (isfinite(dx) && isfinite(width) && isfinite(t) && isfinite(dy) && isfinite(scaled) && isfinite(value)) {
    out.fraction = t;
    out.value = value;
  } else {
    out.widened = true;
    const long double lx = xs[k], lwidth = (long double)xs[k + 1] - lx;
    out.fraction = ((long double)x - lx) / lwidth;
    if (!isfinite(out.fraction))
      return datamunge_error(DATAMUNGE_OVERFLOW, "linear interpolation widened fraction range");
    const long double wide = (long double)ys[k] + out.fraction * ((long double)ys[k + 1] - ys[k]);
    if (!isfinite(wide) || fabsl(wide) > DBL_MAX)
      return datamunge_error(DATAMUNGE_OVERFLOW, "linear interpolation output range");
    out.value = (double)wide;
  }
  *res = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_linear_interpolation_evaluate(const double* xs, const double* ys, size_t n,
                                                                   double x, Evaluation* out) {
  return evaluate(xs, ys, n, x, NULL, out);
}

static size_t bit_width(size_t n) {
  size_t w = 0;
  while (n) {
    ++w;
    n >>= 1;
  }
  return w;
}

void datamunge_algorithms_LinearInterpolationTrace_free(Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->xs);
  datamunge_free(trace->ys);
  datamunge_free(trace->probes);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_linear_interpolation_trace(const double* xs, const double* ys, size_t n,
                                                                double x, size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear interpolation finite query");
  const size_t extra = 2 + bit_width(n), max = SIZE_MAX;
  if (n > (max - extra) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "linear interpolation capture geometry");
  if (max_entries && 2 * n + extra > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "linear interpolation conservative capture quota");
  out->xs = (double*)datamunge_alloc(n * sizeof(double));
  out->ys = (double*)datamunge_alloc(n * sizeof(double));
  out->probes = (datamunge_algorithms_LinearInterpolationProbe*)datamunge_alloc(extra * sizeof *out->probes);
  if (!out->xs || !out->ys || !out->probes) {
    datamunge_algorithms_LinearInterpolationTrace_free(out);
    return no_memory();
  }
  memcpy(out->xs, xs, n * sizeof(double));
  memcpy(out->ys, ys, n * sizeof(double));
  out->knot_count = n;
  datamunge_status st = evaluate(xs, ys, n, x, out, &out->evaluation);
  if (st) {
    datamunge_algorithms_LinearInterpolationTrace_free(out);
    return st;
  }
  out->captured_entries = 2 * n + out->probe_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_linear_interpolate(const double* xs, size_t nx, const double* ys, size_t ny,
                                                        double x, double* out) {
  DATAMUNGE_TRY(datamunge_algorithms_linear_interpolation_validate(xs, nx, ys, ny));
  Evaluation e;
  DATAMUNGE_TRY(evaluate(xs, ys, nx, x, NULL, &e));
  *out = e.value;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LinearInterpolationSineStudy_free(datamunge_algorithms_LinearInterpolationSineStudy* study) {
  if (!study) return;
  datamunge_free(study->xs);
  datamunge_free(study->ys);
  datamunge_free(study->queries);
  datamunge_free(study->exact);
  datamunge_free(study->interpolated);
  memset(study, 0, sizeof *study);
}

datamunge_status datamunge_algorithms_linear_interpolation_sine_study(
    size_t nodes, size_t grid_intervals, datamunge_algorithms_LinearInterpolationSineStudy* out) {
  memset(out, 0, sizeof *out);
  if (nodes < 2 || grid_intervals == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "linear sine node/grid counts");
  const size_t max = (size_t)PTRDIFF_MAX / sizeof(double);
  if (nodes > max || grid_intervals >= max) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "linear sine complete geometry");
  const size_t q = grid_intervals + 1;
  out->xs = (double*)datamunge_alloc(nodes * sizeof(double));
  out->ys = (double*)datamunge_alloc(nodes * sizeof(double));
  out->queries = (double*)datamunge_alloc(q * sizeof(double));
  out->exact = (double*)datamunge_alloc(q * sizeof(double));
  out->interpolated = (double*)datamunge_alloc(q * sizeof(double));
  if (!out->xs || !out->ys || !out->queries || !out->exact || !out->interpolated) {
    datamunge_algorithms_LinearInterpolationSineStudy_free(out);
    return no_memory();
  }
  const double end = 2 * 3.141592653589793238462643383279502884;
  for (size_t i = 0; i < nodes; ++i) {
    const double x = end * (double)i / (double)(nodes - 1);
    out->xs[i] = x;
    out->ys[i] = sin(x);
  }
  out->node_count = nodes;
  datamunge_status st = datamunge_algorithms_linear_interpolation_validate(out->xs, nodes, out->ys, nodes);
  for (size_t i = 0; !st && i <= grid_intervals; ++i) {
    const double x = end * (double)i / (double)grid_intervals, truth = sin(x);
    Evaluation e;
    st = evaluate(out->xs, out->ys, nodes, x, NULL, &e);
    if (st) break;
    const double value = e.value;
    out->queries[i] = x;
    out->exact[i] = truth;
    out->interpolated[i] = value;
    const double err = fabs(value - truth);
    out->max_grid_error = out->max_grid_error < err ? err : out->max_grid_error;
  }
  if (st) {
    datamunge_algorithms_LinearInterpolationSineStudy_free(out);
    return st;
  }
  out->query_count = q;
  out->spacing = end / (double)(nodes - 1);
  out->error_reference = out->spacing * out->spacing / 8;
  return DATAMUNGE_OK;
}
