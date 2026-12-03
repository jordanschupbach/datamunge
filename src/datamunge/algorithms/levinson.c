/** @file levinson.c
 *  @brief Levinson-Durbin recursion with checked finite arithmetic (see levinson.h). */
#include <datamunge/algorithms/levinson.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Requires finite values. */
static datamunge_status lev_finite(const double* v, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(v[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Levinson finite input required");
  return DATAMUNGE_OK;
}

/** @brief Finite inputs and work geometry. */
static datamunge_status lev_validate(const double* row, const double* rhs, size_t n) {
  DATAMUNGE_TRY(lev_finite(row, n));
  DATAMUNGE_TRY(lev_finite(rhs, n));
  if (n && n > SIZE_MAX / n / 6) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levinson complete selected-work geometry");
  if (n > (size_t)PTRDIFF_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levinson vector geometry");
  return DATAMUNGE_OK;
}

/** @brief Requires a finite produced value (sets *bad on failure). */
static double lev_p(double value, bool* bad) {
  if (!isfinite(value)) *bad = true;
  return value;
}

/** @brief Checks one produced value against the local flag @c bad. */
#define LEV_P(v) (bad ? 0.0 : lev_p((v), &bad))

/** @brief Records a completed state of order @p k. */
static void lev_state(datamunge_algorithms_LevinsonTrace* t, const double* f, const double* b, const double* x,
                      size_t k) {
  if (!t) return;
  const size_t off = (k - 1) * k / 2;
  memcpy(t->forward + off, f, k * sizeof(double));
  memcpy(t->backward + off, b, k * sizeof(double));
  memcpy(t->solution + off, x, k * sizeof(double));
  ++t->state_count;
}

/** @brief The recursion. */
static datamunge_status lev_run(const double* row, const double* rhs, size_t n,
                                datamunge_algorithms_LevinsonTrace* trace,
                                datamunge_algorithms_LevinsonAnalysis* out) {
  memset(out, 0, sizeof *out);
  out->solved = true;
  if (!n) {
    out->solution = datamunge_alloc(1);
    return out->solution ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
  }
  if (row[0] == 0) {
    out->solved = false;
    out->breakdown_order = 1;
    out->solution = datamunge_alloc(1);
    return out->solution ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
  }
  double* buf = n <= (size_t)PTRDIFF_MAX / 6 / sizeof(double) ? datamunge_alloc(6 * n * sizeof(double)) : NULL;
  if (!buf) return DATAMUNGE_NO_MEMORY;
  double *f = buf, *b = buf + n, *x = buf + 2 * n, *fn = buf + 3 * n, *bn = buf + 4 * n, *xn = buf + 5 * n;
  bool bad = false;
  f[0] = LEV_P(1. / row[0]);
  b[0] = f[0];
  x[0] = LEV_P(rhs[0] / row[0]);
  size_t len = 1;
  if (!bad) {
    out->work.completed_orders = 1;
    lev_state(trace, f, b, x, 1);
  }
  for (size_t s = 1; s < n && !bad; ++s) {
    double ef = 0, eb = 0, ex = 0;
    for (size_t i = 0; i < s && !bad; ++i) {
      ef = LEV_P(ef + LEV_P(row[s - i] * f[i]));
      eb = LEV_P(eb + LEV_P(row[i + 1] * b[i]));
      ex = LEV_P(ex + LEV_P(row[s - i] * x[i]));
      out->work.dot_products += 3;
    }
    const double denom = LEV_P(1. - LEV_P(eb * ef));
    if (bad) break;
    if (trace) {
      datamunge_algorithms_LevinsonAttempt* a = &trace->attempts[trace->attempt_count++];
      a->order = s + 1;
      a->forward_error = ef;
      a->backward_error = eb;
      a->solution_error = ex;
      a->denominator = denom;
    }
    if (denom == 0) {
      out->solved = false;
      out->breakdown_order = s + 1;
      break;
    }
    for (size_t j = 0; j <= s && !bad; ++j) {
      const double fp = j < s ? f[j] : 0, bp = j ? b[j - 1] : 0;
      fn[j] = LEV_P(LEV_P(fp - LEV_P(ef * bp)) / denom);
      bn[j] = LEV_P(LEV_P(bp - LEV_P(eb * fp)) / denom);
      out->work.vector_updates += 2;
    }
    for (size_t j = 0; j <= s && !bad; ++j) {
      const double xp = j < s ? x[j] : 0;
      xn[j] = LEV_P(xp + LEV_P(LEV_P(rhs[s] - ex) * bn[j]));
      ++out->work.vector_updates;
    }
    if (bad) break;
    double* sw;
    sw = f, f = fn, fn = sw;
    sw = b, b = bn, bn = sw;
    sw = x, x = xn, xn = sw;
    len = s + 1;
    ++out->work.completed_orders;
    lev_state(trace, f, b, x, len);
  }
  if (bad) {
    datamunge_free(buf);
    return datamunge_error(DATAMUNGE_OVERFLOW, "Levinson nonfinite recurrence arithmetic");
  }
  out->solution = datamunge_alloc(len * sizeof(double));
  if (!out->solution) {
    datamunge_free(buf);
    return DATAMUNGE_NO_MEMORY;
  }
  memcpy(out->solution, x, len * sizeof(double));
  out->solution_size = len;
  datamunge_free(buf);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_levinson_analyze(const double* first_row, const double* rhs, size_t n,
                                                       datamunge_algorithms_LevinsonAnalysis* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(lev_validate(first_row, rhs, n));
  return lev_run(first_row, rhs, n, NULL, out);
}

datamunge_status datamunge_algorithms_levinson_solve(const double* first_row, const double* rhs, size_t n,
                                                     double* x) {
  datamunge_algorithms_LevinsonAnalysis a;
  DATAMUNGE_TRY(datamunge_algorithms_levinson_analyze(first_row, rhs, n, &a));
  if (!a.solved) {
    datamunge_algorithms_LevinsonAnalysis_free(&a);
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Levinson exact-zero leading-block breakdown");
  }
  if (n) memcpy(x, a.solution, n * sizeof(double));
  datamunge_algorithms_LevinsonAnalysis_free(&a);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_levinson_trace(const double* first_row, const double* rhs, size_t n,
                                                     size_t max_entries, datamunge_algorithms_LevinsonTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(lev_validate(first_row, rhs, n));
  size_t bound = 2 * n;
  for (size_t k = 1; k <= n; ++k) {
    const size_t extra = 1 + 3 * k + (k > 1);
    if (extra > SIZE_MAX - bound) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levinson capture geometry");
    bound += extra;
  }
  if (max_entries && bound > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levinson conservative complete quota");
  const size_t tri = n * (n + 1) / 2;
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (tri <= (size_t)PTRDIFF_MAX / sizeof(double)) {
    out->attempts = datamunge_alloc(n ? n * sizeof *out->attempts : 1);
    out->forward = datamunge_alloc(tri ? tri * sizeof(double) : 1);
    out->backward = datamunge_alloc(tri ? tri * sizeof(double) : 1);
    out->solution = datamunge_alloc(tri ? tri * sizeof(double) : 1);
    if (out->attempts && out->forward && out->backward && out->solution)
      st = lev_run(first_row, rhs, n, out, &out->analysis);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LevinsonTrace_free(out);
    return st;
  }
  out->captured_entries = 2 * n + out->attempt_count;
  for (size_t k = 1; k <= out->state_count; ++k) out->captured_entries += 1 + 3 * k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_symmetric_toeplitz_matrix(const double* first_row, size_t n, double** out) {
  *out = NULL;
  DATAMUNGE_TRY(lev_finite(first_row, n));
  if (n && (n > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)) || n > (size_t)PTRDIFF_MAX / sizeof(double) / n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toeplitz matrix geometry");
  double* m = datamunge_alloc(n ? n * n * sizeof(double) : 1);
  if (!m) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) m[i * n + j] = first_row[i > j ? i - j : j - i];
  *out = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_levinson_residual(const double* row, const double* rhs, const double* x,
                                                        size_t n, datamunge_algorithms_LevinsonResidual* out) {
  DATAMUNGE_TRY(lev_finite(row, n));
  DATAMUNGE_TRY(lev_finite(rhs, n));
  DATAMUNGE_TRY(lev_finite(x, n));
  long double amax = 0, xmax = 0, bmax = 0, rmax = 0;
  for (size_t i = 0; i < n; ++i) {
    long double dot = 0, asum = 0;
    for (size_t j = 0; j < n; ++j) {
      const long double a = row[i > j ? i - j : j - i];
      dot += a * x[j];
      asum += fabsl(a);
    }
    amax = amax < asum ? asum : amax;
    const long double ax = fabsl((long double)x[i]), ab = fabsl((long double)rhs[i]), ar = fabsl(dot - rhs[i]);
    xmax = xmax < ax ? ax : xmax;
    bmax = bmax < ab ? ab : bmax;
    rmax = rmax < ar ? ar : rmax;
    if (!isfinite(dot) || !isfinite(asum))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Toeplitz widened residual range");
  }
  const long double denom = amax * xmax + bmax;
  if (!isfinite(denom) || !isfinite(rmax))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Toeplitz widened residual norm range");
  out->infinity_norm = rmax;
  out->backward_error = denom != 0 ? rmax / denom : 0;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LevinsonAnalysis_free(datamunge_algorithms_LevinsonAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->solution);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_LevinsonTrace_free(datamunge_algorithms_LevinsonTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->attempts);
  datamunge_free(trace->forward);
  datamunge_free(trace->backward);
  datamunge_free(trace->solution);
  datamunge_algorithms_LevinsonAnalysis_free(&trace->analysis);
  memset(trace, 0, sizeof *trace);
}
