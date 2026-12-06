/** @file lanczos_analysis.c
 *  @brief Widened Ritz-vector/full-residual/Gram/projection observations behind
 *         datamunge/algorithms/lanczos_analysis.h. */
#include <datamunge/algorithms/lanczos_analysis.h>
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_LanczosRitzAnalysis_free(datamunge_algorithms_LanczosRitzAnalysis* a) {
  if (!a) return;
  datamunge_free(a->tridiagonal);
  datamunge_free(a->values);
  datamunge_free(a->coefficients);
  datamunge_free(a->vectors);
  datamunge_free(a->vector_norms);
  datamunge_free(a->residual_norms);
  memset(a, 0, sizeof *a);
}

void datamunge_algorithms_lanczos_demo_matrix(double out[900]) {
  uint32_t state = 2024;
  for (size_t i = 0; i < 30; ++i)
    for (size_t j = i; j < 30; ++j) {
      state = state * 1103515245U + 12345U;
      const double value = ((state >> 16) % 1000) / 500. - 1.;
      out[i * 30 + j] = out[j * 30 + i] = value;
    }
}

/** @brief Requires a finite widened value. */
static datamunge_status check_finite(long double x) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "Ritz nonfinite diagnostic");
  return DATAMUNGE_OK;
}

/** @brief Rounds a finite widened coordinate to double. */
static datamunge_status coordinate(long double x, double* out) {
  DATAMUNGE_TRY(check_finite(x));
  if (fabsl(x) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Ritz coordinate range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

static datamunge_status validate(const double* const* a, const size_t* as, size_t n, const double* const* v,
                                 const size_t* vs, size_t nv, const double* alpha, size_t m, const double* beta,
                                 size_t nbeta, size_t cap) {
  if (nv != m || m > n || nbeta < (m ? m - 1 : 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz result shape");
  for (size_t i = 0; i < n; ++i) {
    if (as[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz matrix shape");
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(a[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz finite matrix");
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j)
      if (a[i][j] != a[j][i]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz exact symmetry");
  for (size_t k = 0; k < nv; ++k) {
    if (vs[k] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz basis shape");
    for (size_t i = 0; i < n; ++i)
      if (!isfinite(v[k][i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz finite basis");
  }
  for (size_t i = 0; i < m; ++i)
    if (!isfinite(alpha[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz finite alpha");
  for (size_t i = 0; i < nbeta; ++i)
    if (!isfinite(beta[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz finite beta");
  if (cap && m > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ritz mode quota");
  if (m && (m > SIZE_MAX / m || n > SIZE_MAX / m)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ritz matrix geometry");
  return DATAMUNGE_OK;
}

#define TRYG(expr)                    \
  do {                                \
    if ((st = (expr)) != DATAMUNGE_OK) \
      goto done;                      \
  } while (0)

datamunge_status datamunge_algorithms_lanczos_ritz_analysis(const double* const* A, const size_t* a_sizes, size_t n,
                                                            const double* const* V, const size_t* v_sizes, size_t nv,
                                                            const double* alpha, size_t m, const double* beta,
                                                            size_t nbeta, size_t max_modes,
                                                            datamunge_algorithms_LanczosRitzAnalysis* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(A, a_sizes, n, V, v_sizes, nv, alpha, m, beta, nbeta, max_modes));
  if (m == 0) return DATAMUNGE_OK;
  datamunge_status st = DATAMUNGE_OK;
  double* T = (double*)datamunge_calloc(m * m, sizeof(double));
  double* E = (double*)datamunge_alloc(m * m * sizeof(double));
  long double* AV = NULL;
  out->modes = m;
  out->dimension = n;
  out->tridiagonal = (double*)datamunge_calloc(m * m, sizeof(double));
  out->values = (double*)datamunge_alloc(m * sizeof(double));
  out->coefficients = (double*)datamunge_alloc(m * m * sizeof(double));
  out->vectors = (double*)datamunge_calloc(n ? m * n : 1, sizeof(double));
  out->vector_norms = (long double*)datamunge_calloc(m, sizeof(long double));
  out->residual_norms = (long double*)datamunge_calloc(m, sizeof(long double));
  if (!T || !E || !out->tridiagonal || !out->values || !out->coefficients || !out->vectors || !out->vector_norms ||
      !out->residual_norms) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Ritz: out of memory");
    goto done;
  }
  double scale = 1;
  for (size_t i = 0; i < m; ++i) {
    T[i * m + i] = out->tridiagonal[i * m + i] = alpha[i];
    scale = scale < fabs(alpha[i]) ? fabs(alpha[i]) : scale;
    if (i + 1 < m) {
      T[i * m + i + 1] = T[(i + 1) * m + i] = beta[i];
      out->tridiagonal[i * m + i + 1] = out->tridiagonal[(i + 1) * m + i] = beta[i];
      scale = scale < fabs(beta[i]) ? fabs(beta[i]) : scale;
    }
  }
  {
    datamunge_cmat_f64 tv = {T, m, m, (ptrdiff_t)m, 1};
    datamunge_mat_f64 ev = {E, m, m, (ptrdiff_t)m, 1};
    TRYG(datamunge_linalg_jacobi_eigen_f64(tv, 1e-13, 100, out->values, ev));
  }
  for (size_t mode = 0; mode < m; ++mode) {
    TRYG(check_finite(out->values[mode]));
    for (size_t j = 0; j < m; ++j) TRYG(coordinate(E[j * m + mode], &out->coefficients[j * m + mode]));
    long double eigres = 0;
    for (size_t i = 0; i < m; ++i) {
      long double v = 0;
      for (size_t j = 0; j < m; ++j) v += (long double)T[i * m + j] * E[j * m + mode];
      v -= (long double)out->values[mode] * E[i * m + mode];
      TRYG(check_finite(v));
      eigres = hypotl(eigres, v);
    }
    out->projected_eigen_residual = out->projected_eigen_residual < eigres ? eigres : out->projected_eigen_residual;
    double* y = out->vectors + mode * n;
    for (size_t i = 0; i < n; ++i) {
      long double s = 0;
      for (size_t j = 0; j < m; ++j) s += (long double)V[j][i] * E[j * m + mode];
      TRYG(coordinate(s, &y[i]));
      out->vector_norms[mode] = hypotl(out->vector_norms[mode], (long double)y[i]);
    }
    if (out->vector_norms[mode] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ritz zero formed vector");
      goto done;
    }
    for (size_t i = 0; i < n; ++i) {
      long double v = 0;
      for (size_t j = 0; j < n; ++j) v += (long double)A[i][j] * y[j];
      v -= (long double)out->values[mode] * y[i];
      TRYG(check_finite(v));
      out->residual_norms[mode] = hypotl(out->residual_norms[mode], v);
    }
    TRYG(check_finite(out->vector_norms[mode]));
    TRYG(check_finite(out->residual_norms[mode]));
  }
  if (out->projected_eigen_residual > 1e-9L * scale * sqrtl((long double)m)) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Ritz projected eigensystem residual");
    goto done;
  }
  if (n && m > SIZE_MAX / sizeof(long double) / n) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Ritz: out of memory");
    goto done;
  }
  AV = (long double*)datamunge_alloc((n ? m * n : 1) * sizeof(long double));
  if (!AV) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Ritz: out of memory");
    goto done;
  }
  for (size_t j = 0; j < m; ++j)
    for (size_t i = 0; i < n; ++i) {
      long double v = 0;
      for (size_t k = 0; k < n; ++k) v += (long double)A[i][k] * V[j][k];
      TRYG(check_finite(v));
      AV[j * n + i] = v;
    }
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < m; ++j) {
      long double gram = 0, projection = 0;
      for (size_t k = 0; k < n; ++k) {
        gram += (long double)V[i][k] * V[j][k];
        projection += (long double)V[i][k] * AV[j * n + k];
      }
      TRYG(check_finite(gram));
      const long double og = fabsl(gram - (i == j ? 1.L : 0.L));
      out->orthogonality_error = out->orthogonality_error < og ? og : out->orthogonality_error;
      TRYG(check_finite(projection));
      const long double pe = fabsl(projection - T[i * m + j]);
      out->projection_error = out->projection_error < pe ? pe : out->projection_error;
    }
done:
  datamunge_free(T);
  datamunge_free(E);
  datamunge_free(AV);
  if (st != DATAMUNGE_OK) datamunge_algorithms_LanczosRitzAnalysis_free(out);
  return st;
}
