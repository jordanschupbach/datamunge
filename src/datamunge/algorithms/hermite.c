/** @file hermite.c
 *  @brief Checked Hermite segment arithmetic (hermite.h). */
#include <datamunge/algorithms/hermite.h>
#include <math.h>
#include <stdint.h>

static datamunge_status validate(const double* xs, const double* ys, const double* slopes, size_t n, size_t ys_size,
                                 size_t slopes_size) {
  size_t i;
  if (n < 2 || ys_size != n || slopes_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hermite shape mismatch");
  for (i = 0; i < n; ++i) {
    if (!isfinite(xs[i]) || !isfinite(ys[i]) || !isfinite(slopes[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hermite finite inputs required");
    if (i) {
      if (!(xs[i] > xs[i - 1])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hermite nodes must strictly increase");
      if (!isfinite(xs[i] - xs[i - 1])) return datamunge_error(DATAMUNGE_OVERFLOW, "Hermite width overflow");
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status query(double x) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hermite query must be finite");
  return DATAMUNGE_OK;
}

#define FINITE(dst, expr)                                                         \
  do {                                                                            \
    (dst) = (expr);                                                               \
    if (!isfinite(dst)) return datamunge_error(DATAMUNGE_OVERFLOW, "Hermite evaluation overflow"); \
  } while (0)

static datamunge_status evaluate(const double* xs, const double* ys, const double* m, size_t n, double x,
                                 datamunge_algorithms_HermiteEvaluation* e) {
  size_t k;
  e->x = x;
  e->extrapolated = x < xs[0] || x > xs[n - 1];
  if (x <= xs[0])
    e->interval = 0;
  else if (x >= xs[n - 2])
    e->interval = n - 2;
  else {
    size_t lo = 0, hi = n; /* first index with xs[i] > x */
    while (lo < hi) {
      size_t mid = lo + (hi - lo) / 2;
      if (x < xs[mid])
        hi = mid;
      else
        lo = mid + 1;
    }
    e->interval = lo - 1;
  }
  k = e->interval;
  e->width = xs[k + 1] - xs[k];
  FINITE(e->t, (x - xs[k]) / e->width);
  FINITE(e->t2, e->t * e->t);
  FINITE(e->t3, e->t2 * e->t);
  FINITE(e->basis[0], 2 * e->t3 - 3 * e->t2 + 1);
  FINITE(e->basis[1], e->t3 - 2 * e->t2 + e->t);
  FINITE(e->basis[2], -2 * e->t3 + 3 * e->t2);
  FINITE(e->basis[3], e->t3 - e->t2);
  FINITE(e->terms[0], e->basis[0] * ys[k]);
  FINITE(e->terms[1], e->basis[1] * e->width * m[k]);
  FINITE(e->terms[2], e->basis[2] * ys[k + 1]);
  FINITE(e->terms[3], e->basis[3] * e->width * m[k + 1]);
  FINITE(e->value, e->terms[0] + e->terms[1] + e->terms[2] + e->terms[3]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hermite_evaluate(const double* xs, const double* ys, const double* slopes,
                                                       size_t n, size_t ys_size, size_t slopes_size, double x,
                                                       datamunge_algorithms_HermiteEvaluation* out) {
  datamunge_algorithms_HermiteEvaluation e = {0, 0.0, 0.0, 0.0, 0.0, 0.0, {0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0}, 0.0, 0};
  DATAMUNGE_TRY(validate(xs, ys, slopes, n, ys_size, slopes_size));
  DATAMUNGE_TRY(query(x));
  DATAMUNGE_TRY(evaluate(xs, ys, slopes, n, x, &e));
  *out = e;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hermite_evaluate_many(const double* xs, const double* ys, const double* slopes,
                                                            size_t n, size_t ys_size, size_t slopes_size,
                                                            const double* queries, size_t query_count,
                                                            size_t max_queries, double* out) {
  size_t i;
  DATAMUNGE_TRY(validate(xs, ys, slopes, n, ys_size, slopes_size));
  for (i = 0; i < query_count; ++i) DATAMUNGE_TRY(query(queries[i]));
  if ((max_queries && query_count > max_queries) || query_count > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hermite complete query limit");
  for (i = 0; i < query_count; ++i) {
    datamunge_algorithms_HermiteEvaluation e = {0};
    DATAMUNGE_TRY(evaluate(xs, ys, slopes, n, queries[i], &e));
    out[i] = e.value;
  }
  return DATAMUNGE_OK;
}
