/** @file birkhoff_interpolation.c
 *  @brief Scaled derivative interpolation and checked polynomial evaluation
 *         (see birkhoff_interpolation.h).
 */
#include <datamunge/algorithms/birkhoff_interpolation.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>

static datamunge_status finite_result(double value, double* out) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "birkhoff: nonfinite arithmetic result");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status validate_evaluation(const double* coeffs, size_t n, double x) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "birkhoff: query must be finite");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(coeffs[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "birkhoff: coefficients must be finite");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_birkhoff_entry(int k, int order, double node, double* out) {
  if (k < order) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  double falling = 1;
  for (int t = 0; t < order; ++t) DATAMUNGE_TRY(finite_result(falling * (k - t), &falling));
  return finite_result(falling * pow(node, (double)(k - order)), out);
}

datamunge_status datamunge_algorithms_birkhoff_matrix(const datamunge_algorithms_BirkhoffConstraint* c, size_t n,
                                                      double* matrix) {
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "birkhoff: too many constraints");
  for (size_t i = 0; i < n; ++i)
    if (c[i].order < 0 || !isfinite(c[i].node) || !isfinite(c[i].value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "birkhoff: finite conditions with nonnegative orders required");
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < n; ++k)
      DATAMUNGE_TRY(datamunge_algorithms_birkhoff_entry((int)k, c[i].order, c[i].node, &matrix[i * n + k]));
  return DATAMUNGE_OK;
}

/* Gauss-Jordan on the n x (n + 1) augmented system m; scale has n entries. */
static datamunge_status solve(const datamunge_algorithms_BirkhoffConstraint* c, size_t n, double* m, double* scale_col,
                              double* coeffs, size_t* count) {
  const size_t w = n + 1;
  for (size_t i = 0; i < n; ++i) {
    double scale = 0;
    for (size_t k = 0; k < n; ++k) scale = fmax(scale, fabs(m[i * w + k]));
    if (scale == 0) return DATAMUNGE_OK;
    for (size_t k = 0; k < n; ++k) m[i * w + k] /= scale;
    DATAMUNGE_TRY(finite_result(c[i].value / scale, &m[i * w + n]));
  }
  for (size_t k = 0; k < n; ++k) {
    scale_col[k] = 0;
    for (size_t i = 0; i < n; ++i) scale_col[k] = fmax(scale_col[k], fabs(m[i * w + k]));
    if (scale_col[k] == 0) return DATAMUNGE_OK;
    for (size_t i = 0; i < n; ++i) m[i * w + k] /= scale_col[k];
  }
  const double tolerance = 64 * DBL_EPSILON * (double)n;
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    for (size_t row = col + 1; row < n; ++row)
      if (fabs(m[row * w + col]) > fabs(m[pivot * w + col])) pivot = row;
    if (fabs(m[pivot * w + col]) <= tolerance) return DATAMUNGE_OK;
    if (pivot != col)
      for (size_t k = 0; k < w; ++k) {
        const double t = m[col * w + k];
        m[col * w + k] = m[pivot * w + k];
        m[pivot * w + k] = t;
      }
    const double diagonal = m[col * w + col];
    for (size_t k = col + 1; k <= n; ++k) DATAMUNGE_TRY(finite_result(m[col * w + k] / diagonal, &m[col * w + k]));
    m[col * w + col] = 1;
    for (size_t row = 0; row < n; ++row) {
      if (row == col) continue;
      const double multiplier = m[row * w + col];
      for (size_t k = col + 1; k <= n; ++k)
        DATAMUNGE_TRY(finite_result(fma(-multiplier, m[col * w + k], m[row * w + k]), &m[row * w + k]));
      m[row * w + col] = 0;
    }
  }
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(finite_result(m[i * w + n] / scale_col[i], &coeffs[i]));
  *count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_birkhoff_polynomial(const datamunge_algorithms_BirkhoffConstraint* c, size_t n,
                                                          double* coeffs, size_t* count) {
  *count = 0;
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "birkhoff: too many constraints");
  if (n == 0) return datamunge_algorithms_birkhoff_matrix(c, 0, NULL);
  if (n > SIZE_MAX / sizeof(double) / (n + 2)) return datamunge_error(DATAMUNGE_NO_MEMORY, "birkhoff: out of memory");
  double* m = datamunge_alloc(n * (n + 1) * sizeof *m);
  double* square = datamunge_alloc(n * n * sizeof *square);
  double* scale_col = datamunge_alloc(n * sizeof *scale_col);
  datamunge_status st = DATAMUNGE_OK;
  if (!m || !square || !scale_col) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "birkhoff: out of memory");
  } else {
    st = datamunge_algorithms_birkhoff_matrix(c, n, square);
    if (st == DATAMUNGE_OK) {
      for (size_t i = 0; i < n; ++i)
        for (size_t k = 0; k < n; ++k) m[i * (n + 1) + k] = square[i * n + k];
      st = solve(c, n, m, scale_col, coeffs, count);
      if (st != DATAMUNGE_OK) *count = 0;
    }
  }
  datamunge_free(m);
  datamunge_free(square);
  datamunge_free(scale_col);
  return st;
}

datamunge_status datamunge_algorithms_birkhoff_eval(const double* coeffs, size_t n, double x, double* out) {
  DATAMUNGE_TRY(validate_evaluation(coeffs, n, x));
  double value = 0;
  for (size_t i = n; i-- > 0;) DATAMUNGE_TRY(finite_result(fma(value, x, coeffs[i]), &value));
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_birkhoff_eval_derivative(const double* coeffs, size_t n, double x, int order,
                                                               double* out) {
  if (order < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "birkhoff: derivative order must be nonnegative");
  DATAMUNGE_TRY(validate_evaluation(coeffs, n, x));
  if ((size_t)order >= n) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  double value = 0;
  for (size_t k = n; k-- > (size_t)order;) {
    double coefficient = coeffs[k];
    for (int t = 0; t < order && coefficient != 0; ++t)
      DATAMUNGE_TRY(finite_result(coefficient * (double)(k - (size_t)t), &coefficient));
    DATAMUNGE_TRY(finite_result(fma(value, x, coefficient), &value));
  }
  *out = value;
  return DATAMUNGE_OK;
}
