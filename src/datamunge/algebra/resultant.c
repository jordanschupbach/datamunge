/** @file resultant.c
 *  @brief Sylvester matrices, resultants and discriminants.
 */
#include <datamunge/algebra/resultant.h>

#include "detail/poly_buf.h"

#include <math.h>
#include <string.h>

/** @brief Reads (c, n) as a trimmed polynomial without copying. */
static void view(const double** c, size_t* n) {
  static const double zero[1] = {0.0};
  if (!*n) {
    *c = zero;
    *n = 1;
  }
  *n = datamunge_algebra_polynomial_trim(*c, *n);
}

/** @brief Coefficient i of (c, n), zero outside. */
static double coefficient(const double* c, size_t n, int i) {
  if (i < 0 || (size_t)i >= n) return 0.0;
  return c[i];
}

datamunge_status datamunge_algebra_sylvester_matrix(const double* a, size_t na, const double* b, size_t nb,
                                                    double** out, size_t* size) {
  view(&a, &na);
  view(&b, &nb);
  const int m = (int)na - 1;
  const int n = (int)nb - 1;
  const size_t sz = (size_t)(m + n);
  double* mat = NULL;
  if (sz) {
    mat = (double*)datamunge_alloc(sz * sz * sizeof(double));
    if (!mat) return dm_poly_no_memory();
    for (size_t k = 0; k < sz * sz; ++k) mat[k] = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j <= m; ++j) mat[(size_t)i * sz + (size_t)(i + j)] = coefficient(a, na, m - j);
    for (int i = 0; i < m; ++i)
      for (int j = 0; j <= n; ++j) mat[(size_t)(n + i) * sz + (size_t)(i + j)] = coefficient(b, nb, n - j);
  }
  *out = mat;
  *size = sz;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_determinant(const double* src, size_t n, double* out) {
  if (n == 0) {
    *out = 1.0;
    return DATAMUNGE_OK;
  }
  double* mat = (double*)datamunge_alloc(n * n * sizeof(double));
  size_t* row_of = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!mat || !row_of) {
    datamunge_free(mat);
    datamunge_free(row_of);
    return dm_poly_no_memory();
  }
  memcpy(mat, src, n * n * sizeof(double));
  for (size_t i = 0; i < n; ++i) row_of[i] = i;
#define M(r, k) mat[row_of[(r)] * n + (k)]
  double det = 1.0;
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    for (size_t row = col + 1; row < n; ++row)
      if (fabs(M(row, col)) > fabs(M(pivot, col))) pivot = row;
    if (fabs(M(pivot, col)) < 1e-14) {
      det = 0.0;
      break;
    }
    if (pivot != col) {
      const size_t t = row_of[pivot];
      row_of[pivot]  = row_of[col];
      row_of[col]    = t;
      det            = -det;
    }
    det *= M(col, col);
    for (size_t row = col + 1; row < n; ++row) {
      const double factor = M(row, col) / M(col, col);
      for (size_t k = col; k < n; ++k) M(row, k) -= factor * M(col, k);
    }
  }
#undef M
  datamunge_free(mat);
  datamunge_free(row_of);
  *out = det;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_resultant(const double* a, size_t na, const double* b, size_t nb, double* out) {
  view(&a, &na);
  view(&b, &nb);
  if (datamunge_algebra_polynomial_is_zero(a, na) || datamunge_algebra_polynomial_is_zero(b, nb)) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  const int da = (int)na - 1, db = (int)nb - 1;
  if (da == 0 || db == 0) {
    *out = pow(datamunge_algebra_polynomial_evaluate(a, na, 0.0), (double)db) *
           pow(coefficient(b, nb, db), (double)da);
    return DATAMUNGE_OK;
  }
  double* mat = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(datamunge_algebra_sylvester_matrix(a, na, b, nb, &mat, &size));
  const datamunge_status s = datamunge_algebra_determinant(mat, size, out);
  datamunge_free(mat);
  return s;
}

datamunge_status datamunge_algebra_discriminant(const double* c, size_t nc, double* out) {
  view(&c, &nc);
  const int n = (int)nc - 1;
  if (n <= 0) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  const double lead = c[n];
  const double sign = ((n * (n - 1) / 2) % 2 == 0) ? 1.0 : -1.0;
  dm_poly p = DM_POLY_INIT, d = DM_POLY_INIT;
  datamunge_status s = dm_poly_from(&p, c, nc);
  if (s == DATAMUNGE_OK) s = dm_poly_derivative(&d, &p);
  double r = 0.0;
  if (s == DATAMUNGE_OK) s = datamunge_algebra_resultant(p.c, p.n, d.c, d.n, &r);
  dm_poly_free(&p);
  dm_poly_free(&d);
  if (s == DATAMUNGE_OK) *out = sign * r / lead;
  return s;
}
