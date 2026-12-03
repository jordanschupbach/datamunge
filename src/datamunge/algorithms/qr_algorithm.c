/** @file qr_algorithm.c
 *  @brief Dense shifted Householder QR with long double accumulation, per-block deflation and
 *         optional matrix snapshots (see qr_algorithm.h). */
#include <datamunge/algorithms/qr_algorithm.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status qr_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "qr_eigenvalues: out of memory"); }

/** @brief Rounds to double and rejects a nonfinite result. */
static datamunge_status qr_finite(long double value, double* out) {
  const double x = (double)value;
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "qr_eigenvalues: nonfinite arithmetic");
  *out = x;
  return DATAMUNGE_OK;
}

#define QR_TRY(expr)                                 \
  do {                                               \
    if ((st = (expr)) != DATAMUNGE_OK) goto done;    \
  } while (0)

void datamunge_algorithms_QrResult_free(datamunge_algorithms_QrResult* result) {
  if (!result) return;
  datamunge_free(result->eigenvalues);
  datamunge_free(result->matrix);
  datamunge_free(result->steps);
  datamunge_free(result->step_matrices);
  memset(result, 0, sizeof *result);
}

/** @brief Stable insertion sort of the eigenvalues (ascending). */
static void qr_sort(double* x, size_t n) {
  for (size_t i = 1; i < n; ++i) {
    const double v = x[i];
    size_t j = i;
    while (j > 0 && v < x[j - 1]) {
      x[j] = x[j - 1];
      --j;
    }
    x[j] = v;
  }
}

/** @brief The shared solver. */
static datamunge_status qr_solve(const double* const* rows, const size_t* widths, size_t n,
                                 const datamunge_algorithms_QrOptions* o, bool capture,
                                 datamunge_algorithms_QrResult* out) {
  if (!isfinite(o->tolerance) || o->tolerance <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr_eigenvalues: tolerance must be finite and positive");
  if (o->max_order && n > o->max_order) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "qr_eigenvalues: order policy");
  for (size_t i = 0; i < n; ++i) {
    if (widths[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr_eigenvalues: nonsquare input");
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(rows[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr_eigenvalues: nonfinite input");
  }
  if (n && n > SIZE_MAX / sizeof(double) / n) return qr_oom();
  const size_t nn = n * n;
  datamunge_status st = DATAMUNGE_OK;
  double* A = (double*)datamunge_alloc(nn * sizeof(double));
  double* R = (double*)datamunge_alloc(nn * sizeof(double));
  double* Q = (double*)datamunge_alloc(nn * sizeof(double));
  long double* v = (long double*)datamunge_alloc(n * sizeof(long double));
  out->eigenvalues = (double*)datamunge_alloc(n * sizeof(double));
  if (!A || !R || !Q || !v || !out->eigenvalues) {
    st = qr_oom();
    goto done;
  }
#define AT(M, i, j) (M)[(i) * n + (j)]
  for (size_t i = 0; i < n; ++i) memcpy(A + i * n, rows[i], n * sizeof(double));
  long double symmetry_scale = 0;
  for (size_t k = 0; k < nn; ++k) {
    const long double a = fabsl((long double)A[k]);
    if (symmetry_scale < a) symmetry_scale = a;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j) {
      const long double a = AT(A, i, j), b = AT(A, j, i);
      if (fabsl(a - b) > 64 * DBL_EPSILON * symmetry_scale) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr_eigenvalues: nonsymmetric input");
        goto done;
      }
      double s = 0;
      QR_TRY(qr_finite(a / 2 + b / 2, &s));
      AT(A, i, j) = AT(A, j, i) = s;
    }
  size_t history = 0, step_cap = 0, found = 0;
  for (size_t m = n; m > 0; --m) {
    size_t iteration = 0;
    double mu = 0;
    for (;;) {
      long double tail = 0, scale = 0;
      for (size_t i = 0; i < m; ++i) {
        const long double d = fabsl((long double)AT(A, i, i));
        if (scale < d) scale = d;
        if (i + 1 < m) tail = hypotl(tail, (long double)AT(A, m - 1, i));
      }
      const bool done_block = tail <= (long double)o->tolerance * scale;
      if (capture && (iteration > 0 || done_block)) {
        if (n && n > (SIZE_MAX - 1) / n) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "qr_eigenvalues: history size overflow");
          goto done;
        }
        const size_t cost = nn + 1;
        if (cost > SIZE_MAX - history ||
            (o->max_trace_entries && (history > o->max_trace_entries || cost > o->max_trace_entries - history))) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "qr_eigenvalues: history policy");
          goto done;
        }
        history += cost;
        double tn = 0;
        QR_TRY(qr_finite(tail, &tn));
        if (out->step_count == step_cap) {
          const size_t grow = step_cap ? step_cap * 2 : 8;
          if (grow > SIZE_MAX / sizeof *out->steps || (nn && grow > SIZE_MAX / sizeof(double) / nn)) {
            st = qr_oom();
            goto done;
          }
          datamunge_algorithms_QrStep* s =
              (datamunge_algorithms_QrStep*)datamunge_realloc(out->steps, grow * sizeof *s);
          if (!s) {
            st = qr_oom();
            goto done;
          }
          out->steps = s;
          double* mats = (double*)datamunge_realloc(out->step_matrices, (nn ? grow * nn : 1) * sizeof(double));
          if (!mats) {
            st = qr_oom();
            goto done;
          }
          out->step_matrices = mats;
          step_cap = grow;
        }
        const datamunge_algorithms_QrStep rec = {m, iteration, mu, tn, done_block};
        memcpy(out->step_matrices + out->step_count * nn, A, nn * sizeof(double));
        out->steps[out->step_count++] = rec;
      }
      if (done_block) {
        out->eigenvalues[found++] = AT(A, m - 1, m - 1);
        ++out->deflations;
        for (size_t i = 0; i + 1 < m; ++i) AT(A, i, m - 1) = AT(A, m - 1, i) = 0;
        break;
      }
      if (iteration == o->max_iterations) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "qr_eigenvalues: no convergence within block budget");
        goto done;
      }
      const long double a = AT(A, m - 2, m - 2), b = AT(A, m - 2, m - 1), c = AT(A, m - 1, m - 1),
                        delta = (a - c) / 2;
      const long double denom = fabsl(delta) + hypotl(delta, b);
      QR_TRY(qr_finite(denom > 0 ? c - (delta >= 0 ? 1 : -1) * b * (b / denom) : c, &mu));
      for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < m; ++j) {
          AT(Q, i, j) = i == j ? 1 : 0;
          QR_TRY(qr_finite((long double)AT(A, i, j) - (i == j ? mu : 0), &AT(R, i, j)));
        }
      }
      for (size_t k = 0; k < m; ++k) {
        long double norm = 0;
        for (size_t i = k; i < m; ++i) norm = hypotl(norm, (long double)AT(R, i, k));
        if (norm == 0) continue;
        for (size_t i = k; i < m; ++i) v[i - k] = (long double)AT(R, i, k) / norm;
        v[0] += v[0] >= 0 ? 1 : -1;
        long double vn = 0;
        for (size_t i = 0; i < m - k; ++i) vn = hypotl(vn, v[i]);
        for (size_t i = 0; i < m - k; ++i) v[i] /= vn;
        for (size_t j = k; j < m; ++j) {
          long double dot = 0;
          for (size_t i = k; i < m; ++i) dot += v[i - k] * AT(R, i, j);
          for (size_t i = k; i < m; ++i) QR_TRY(qr_finite((long double)AT(R, i, j) - 2 * v[i - k] * dot, &AT(R, i, j)));
        }
        for (size_t i = 0; i < m; ++i) {
          long double dot = 0;
          for (size_t j = k; j < m; ++j) dot += AT(Q, i, j) * v[j - k];
          for (size_t j = k; j < m; ++j) QR_TRY(qr_finite((long double)AT(Q, i, j) - 2 * dot * v[j - k], &AT(Q, i, j)));
        }
      }
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < m; ++j) {
          long double dot = 0;
          for (size_t k = 0; k < m; ++k) dot += (long double)AT(R, i, k) * AT(Q, k, j);
          QR_TRY(qr_finite(dot + (i == j ? mu : 0), &AT(A, i, j)));
        }
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < i; ++j) {
          double s = 0;
          QR_TRY(qr_finite((long double)AT(A, i, j) / 2 + (long double)AT(A, j, i) / 2, &s));
          AT(A, i, j) = AT(A, j, i) = s;
        }
      ++iteration;
      ++out->iterations;
    }
  }
#undef AT
  qr_sort(out->eigenvalues, n);
  out->matrix = A;
  out->n = n;
  A = NULL;
done:
  datamunge_free(A);
  datamunge_free(R);
  datamunge_free(Q);
  datamunge_free(v);
  return st;
}

datamunge_status datamunge_algorithms_qr_eigenvalues_run(const double* const* rows, const size_t* widths, size_t n,
                                                         const datamunge_algorithms_QrOptions* options,
                                                         datamunge_algorithms_QrResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = qr_solve(rows, widths, n, options, false, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_QrResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_qr_eigenvalues_trace(const double* const* rows, const size_t* widths, size_t n,
                                                           const datamunge_algorithms_QrOptions* options,
                                                           datamunge_algorithms_QrResult* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = qr_solve(rows, widths, n, options, true, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_QrResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_qr_eigenvalues(const double* const* rows, const size_t* widths, size_t n,
                                                     int max_iter, double tol, double* eigenvalues) {
  if (max_iter < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr_eigenvalues: negative iteration budget");
  const datamunge_algorithms_QrOptions o = {256u, (size_t)max_iter, tol, 1000000u};
  datamunge_algorithms_QrResult r;
  DATAMUNGE_TRY(datamunge_algorithms_qr_eigenvalues_run(rows, widths, n, &o, &r));
  if (n) memcpy(eigenvalues, r.eigenvalues, n * sizeof(double));
  datamunge_algorithms_QrResult_free(&r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_qr_tridiagonal(size_t n, double diagonal, double off_diagonal, size_t max_order,
                                                     double** out) {
  *out = NULL;
  if (!isfinite(diagonal) || !isfinite(off_diagonal))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr_tridiagonal: nonfinite coefficient");
  if (max_order && n > max_order) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "qr_tridiagonal: order policy");
  if (n && n > SIZE_MAX / sizeof(double) / n) return qr_oom();
  const size_t nn = n * n;
  double* a = (double*)datamunge_calloc(nn ? nn : 1, sizeof(double));
  if (!a) return qr_oom();
  for (size_t i = 0; i < n; ++i) {
    a[i * n + i] = diagonal;
    if (i) a[i * n + i - 1] = a[(i - 1) * n + i] = off_diagonal;
  }
  *out = a;
  return DATAMUNGE_OK;
}
