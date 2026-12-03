/** @file levenberg_marquardt.c
 *  @brief Levenberg-Marquardt iteration (C port of the former levenberg_marquardt.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/levenberg_marquardt.h>

#include <math.h>
#include <string.h>

datamunge_optim_LevenbergMarquardtOptions datamunge_optim_LevenbergMarquardtOptions_default(void) {
  datamunge_optim_LevenbergMarquardtOptions o;
  o.initial_damping = 1e-3;
  o.max_iterations = 200;
  o.tolerance = 1e-8;
  return o;
}

/** @brief Half residual sum of squares (plain double accumulation). */
static double half_sse(const double* r, size_t m) {
  double s = 0;
  size_t k;
  for (k = 0; k < m; ++k) s += .5 * r[k] * r[k];
  return s;
}

/** @brief Copies the callee-owned residuals @p v (@p m values) into the growable @p buf. */
static datamunge_status keep(const double* v, size_t m, double** buf, size_t* cap) {
  if (m > *cap) {
    double* grown;
    if (m > (size_t)-1 / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "LevenbergMarquardt: out of memory");
    grown = (double*)datamunge_realloc(*buf, m * sizeof(double));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "LevenbergMarquardt: out of memory");
    *buf = grown;
    *cap = m;
  }
  if (m) memcpy(*buf, v, m * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_LevenbergMarquardt_optimize(const datamunge_optim_LevenbergMarquardtOptions* options,
                                                             const datamunge_optim_ResidualFunction* function, double* x,
                                                             size_t n, double* value) {
  const datamunge_optim_LevenbergMarquardtOptions o = *options;
  double *a = NULL, *b, *y, *r = NULL;
  const double* rv = NULL;
  size_t m = 0, r_cap = 0, it, k, p, q, c;
  double d, v;
  datamunge_status st = DATAMUNGE_OK;
  if (o.initial_damping <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LevenbergMarquardt: initial_damping must be positive");
  d = o.initial_damping;
  if (n && n > (size_t)-1 / sizeof(double) / (n + 2) - 1)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "LevenbergMarquardt: out of memory");
  if ((st = function->residuals(function->self, x, n, &rv, &m)) != DATAMUNGE_OK) goto done;
  if ((st = keep(rv, m, &r, &r_cap)) != DATAMUNGE_OK) goto done;
  v = half_sse(r, m);
  a = (double*)datamunge_alloc((n * (n + 2) + 1) * sizeof(double));
  if (!a) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "LevenbergMarquardt: out of memory");
    goto done;
  }
  b = a + n * n;
  y = b + n;
  for (it = 0; it < o.max_iterations; ++it) {
    const double *jac = NULL, *nr = NULL;
    size_t rows = 0, cols = 0, m2 = 0;
    double norm = 0, nv;
    if ((st = function->jacobian(function->self, x, n, &jac, &rows, &cols)) != DATAMUNGE_OK) goto done;
    if (m > 0 && (rows < m || cols < n)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LevenbergMarquardt: Jacobian has wrong dimension");
      goto done;
    }
    for (p = 0; p < n * n; ++p) a[p] = 0.0;
    for (p = 0; p < n; ++p) b[p] = 0.0;
    for (k = 0; k < m; ++k) {
      const double* row = jac + k * cols;
      for (p = 0; p < n; ++p) {
        b[p] -= row[p] * r[k];
        for (q = 0; q < n; ++q) a[p * n + q] += row[p] * row[q];
      }
    }
    for (p = 0; p < n; ++p) a[p * n + p] += d;
    for (p = 0; p < n; ++p) {
      for (q = p + 1; q < n; ++q) {
        const double z = a[q * n + p] / a[p * n + p];
        for (c = p; c < n; ++c) a[q * n + c] -= z * a[p * n + c];
        b[q] -= z * b[p];
      }
    }
    for (p = n; p-- > 0;) {
      for (q = p + 1; q < n; ++q) b[p] -= a[p * n + q] * b[q];
      b[p] /= a[p * n + p];
    }
    for (p = 0; p < n; ++p) {
      y[p] = x[p] + b[p];
      norm += b[p] * b[p];
    }
    if ((st = function->residuals(function->self, y, n, &nr, &m2)) != DATAMUNGE_OK) goto done;
    nv = half_sse(nr, m2);
    if (nv < v) {
      if ((st = keep(nr, m2, &r, &r_cap)) != DATAMUNGE_OK) goto done;
      if (n) memcpy(x, y, n * sizeof(double));
      m = m2;
      v = nv;
      d *= .3;
    } else
      d *= 10;
    if (sqrt(norm) <= o.tolerance) break;
  }
  *value = v;
done:
  datamunge_free(a);
  datamunge_free(r);
  return st;
}
