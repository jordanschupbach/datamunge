/** @file neville.c
 *  @brief Checked caller-order Neville producer with optional update capture.
 */
#include <datamunge/algorithms/neville.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status nev_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Neville: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status nev_mul(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Neville: count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status nev_run(const double* xs, size_t n, const double* ys, size_t y_count, double x,
                                size_t max_nodes, size_t max_trace_entries, datamunge_algorithms_NevilleTrace* out,
                                datamunge_algorithms_NevilleAnalysis* result) {
  if (n != y_count || !isfinite(x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Neville: matched shape and finite query required");
  for (size_t j = 0; j < n; ++j) {
    if (!isfinite(xs[j]) || !isfinite(ys[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Neville: finite samples required");
    for (size_t k = 0; k < j; ++k)
      if (xs[k] == xs[j]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Neville: duplicate nodes");
  }
  size_t updates = 0;
  if (n >= 2) DATAMUNGE_TRY(n % 2 ? nev_mul(n, (n - 1) / 2, &updates) : nev_mul(n / 2, n - 1, &updates));
  if (max_nodes && n > max_nodes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Neville: complete node policy");
  if (out) {
    size_t three = 0, inner = 0, total = 0;
    DATAMUNGE_TRY(nev_mul(3, n, &three));
    DATAMUNGE_TRY(nev_add(three, updates, &inner));
    DATAMUNGE_TRY(nev_add(1, inner, &total));
    out->captured_entries = total;
    if (max_trace_entries && total > max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Neville: complete capture policy");
    out->steps = (datamunge_algorithms_NevilleStep*)datamunge_alloc((updates ? updates : 1) *
                                                                    sizeof(datamunge_algorithms_NevilleStep));
    if (!out->steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "Neville: out of memory");
  }
  memset(result, 0, sizeof *result);
  result->nodes = n;
  double* p = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "Neville: out of memory");
  if (n) memcpy(p, ys, n * sizeof(double));
  for (size_t degree = 1; degree < n; ++degree)
    for (size_t j = n - 1;; --j) {
      const size_t first = j - degree;
      const double right = p[j], left = p[j - 1], a = x - xs[first], b = x - xs[j], denominator = xs[j] - xs[first],
                   r = a * right, l = b * left, numerator = r - l;
      double value = numerator / denominator;
      const bool wide = !isfinite(a) || !isfinite(b) || !isfinite(denominator) || !isfinite(r) || !isfinite(l) ||
                        !isfinite(numerator) || !isfinite(value);
      if (wide) {
        const long double ax = (long double)x - xs[first], bx = (long double)x - xs[j],
                          dx = (long double)xs[j] - xs[first];
        value = (double)((ax * right - bx * left) / dx);
        ++result->widened_updates;
      }
      if (!isfinite(value)) {
        datamunge_free(p);
        return datamunge_error(DATAMUNGE_OVERFLOW, "Neville: nonfinite update");
      }
      p[j] = value;
      if (out) {
        datamunge_algorithms_NevilleStep* s = &out->steps[result->updates];
        s->degree = degree;
        s->first = first;
        s->last = j;
        s->right_before = right;
        s->left_before = left;
        s->value = value;
        s->widened = wide;
      }
      ++result->updates;
      if (j == degree) break;
    }
  result->value = n ? p[n - 1] : 0;
  if (out) out->final_working = p;
  else datamunge_free(p);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_neville_analyze(const double* xs, size_t x_count, const double* ys,
                                                      size_t y_count, double x, size_t max_nodes,
                                                      datamunge_algorithms_NevilleAnalysis* out) {
  return nev_run(xs, x_count, ys, y_count, x, max_nodes, 0, NULL, out);
}

void datamunge_algorithms_NevilleTrace_free(datamunge_algorithms_NevilleTrace* t) {
  if (!t) return;
  datamunge_free(t->steps);
  datamunge_free(t->final_working);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_neville_trace(const double* xs, size_t x_count, const double* ys,
                                                    size_t y_count, double x, size_t max_nodes,
                                                    size_t max_trace_entries, datamunge_algorithms_NevilleTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = nev_run(xs, x_count, ys, y_count, x, max_nodes, max_trace_entries, out, &out->analysis);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NevilleTrace_free(out);
  return st;
}

static datamunge_status nev_study(datamunge_algorithms_NevilleStudy* s) {
  double prev = 0;
  s->prefix_count = 0;
  for (size_t n = 2; n <= s->node_count; ++n) {
    datamunge_algorithms_NevilleAnalysis a;
    DATAMUNGE_TRY(datamunge_algorithms_neville_analyze(s->xs, n, s->ys, n, s->query, 0, &a));
    const size_t k = s->prefix_count++;
    s->degrees[k] = (double)(n - 1);
    s->successive_changes[k] = k == 0 ? 0 : fabs(a.value - prev);
    s->estimates[k] = a.value;
    s->absolute_errors[k] = fabs(a.value - s->truth);
    prev = a.value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_neville_cosine_study(datamunge_algorithms_NevilleStudy* s) {
  memset(s, 0, sizeof *s);
  for (int i = 0; i <= 6; ++i) {
    s->xs[i] = .5 * i;
    s->ys[i] = cos(s->xs[i]);
  }
  s->node_count = 7;
  s->query = 1.25;
  s->truth = cos(1.25);
  return nev_study(s);
}

datamunge_status datamunge_algorithms_neville_zero_sample_study(datamunge_algorithms_NevilleStudy* s) {
  memset(s, 0, sizeof *s);
  for (int i = 0; i < 3; ++i) s->xs[i] = i;
  s->node_count = 3;
  s->query = .5;
  s->truth = .375;
  return nev_study(s);
}
