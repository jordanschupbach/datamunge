/** @file functional_pca.c
 *  @brief Centered, quadrature-weighted SVD of curves on a common grid. */
#include <datamunge/base/alloc.h>
#include <datamunge/fda/functional_pca.h>
#include <datamunge/linalg/decompositions.h>

#include "functional_grid.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_fda_FunctionalPCAFit_clear(datamunge_fda_FunctionalPCAFit* fit) {
  if (!fit) return;
  datamunge_free(fit->mean);
  datamunge_free(fit->weights);
  datamunge_free(fit->eigenfunctions);
  datamunge_free(fit->scores);
  datamunge_free(fit->eigenvalues);
  datamunge_free(fit->explained_fraction);
  memset(fit, 0, sizeof *fit);
}

/** @brief Finite reported value. */
static datamunge_status report_value(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "functional PCA: result is outside the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "functional PCA: out of memory");
}

/** @brief Fills @p fit (whose arrays are allocated) from the scratch workspace. */
static datamunge_status compute(const double* grid, datamunge_cmat_f64 curves, size_t c,
                                datamunge_fda_FunctionalPCAFit* fit, long double* work) {
  const size_t n = curves.rows, m = curves.cols, k = n < m ? n : m;
  long double *weighted = work, *U = weighted + n * m, *s = U + n * k, *V = s + k;
  long double amplitude = 0, max_weight, root_weight, total = 0;
  size_t i, j, q, rank, svd_rank;
  datamunge_linalg_SVDInfo info;
#define AT(i, j) curves.data[(ptrdiff_t)(i) * curves.row_stride + (ptrdiff_t)(j) * curves.col_stride]
  DATAMUNGE_TRY(datamunge_fda_detail_trapezoidal_weights(grid, m, fit->weights));
  if (n > (size_t)(PTRDIFF_MAX / sizeof(long double)) / m)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "functional PCA: weighted data exceed dense storage capacity");
  for (i = 0; i < n; ++i)
    for (j = 0; j < m; ++j) {
      const double x = AT(i, j);
      long double a;
      if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "functional PCA: curves must be finite");
      a = (long double)fabs(x);
      amplitude = amplitude < a ? a : amplitude;
    }
  if (amplitude == 0)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "functional PCA: centered curves have zero variance");
  max_weight = fit->weights[0];
  for (j = 1; j < m; ++j)
    if (max_weight < fit->weights[j]) max_weight = fit->weights[j];
  root_weight = sqrtl(max_weight);
  for (j = 0; j < m; ++j) {
    const long double origin = (long double)AT(0, j) / amplitude;
    long double shift = 0, weight;
    for (i = 0; i < n; ++i) shift += (long double)AT(i, j) / amplitude - origin;
    shift /= n;
    DATAMUNGE_TRY(report_value((origin + shift) * amplitude, &fit->mean[j]));
    weight = sqrtl((long double)fit->weights[j]) / root_weight;
    for (i = 0; i < n; ++i) weighted[i * m + j] = ((long double)AT(i, j) / amplitude - origin - shift) * weight;
  }
  memset(&info, 0, sizeof info);
  DATAMUNGE_TRY(datamunge_linalg_svd_ld(datamunge_cmat_ld_of(weighted, n, m), 0.0L, 60,
                                        datamunge_mat_ld_of(U, n, k), s, datamunge_mat_ld_of(V, m, k), &info));
  if (!info.converged) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "functional PCA: weighted SVD did not converge");
  svd_rank = datamunge_linalg_SVDDecomposition_rank_ld(s, k, n, m, (long double)((double)(n < m ? m : n) * DBL_EPSILON));
  rank = svd_rank < n - 1 ? svd_rank : n - 1;
  if (rank < c) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "functional PCA: too few positive-variance directions");
  for (i = 0; i < k; ++i) total = total + s[i] * s[i];
  fit->rank = rank;
  for (q = 0; q < c; ++q) {
    const long double singular_value = s[q];
    const long double sample_deviation = singular_value / sqrtl((long double)(n - 1)) * root_weight * amplitude;
    long double sign_value = 0, sign;
    DATAMUNGE_TRY(report_value(sample_deviation * sample_deviation, &fit->eigenvalues[q]));
    if (fit->eigenvalues[q] == 0)
      return datamunge_error(DATAMUNGE_OVERFLOW, "functional PCA: a positive eigenvalue rounds to zero");
    DATAMUNGE_TRY(report_value(singular_value * singular_value / total, &fit->explained_fraction[q]));
    for (j = 0; j < m; ++j) {
      const long double value = V[j * k + q] / sqrtl((long double)fit->weights[j]);
      DATAMUNGE_TRY(report_value(value, &fit->eigenfunctions[j * c + q]));
      if (fabsl(value) > fabsl(sign_value)) sign_value = value;
    }
    sign = sign_value < 0 ? -1 : 1;
    for (j = 0; j < m; ++j) fit->eigenfunctions[j * c + q] *= (double)sign;
    for (i = 0; i < n; ++i)
      DATAMUNGE_TRY(report_value(sign * U[i * k + q] * singular_value * root_weight * amplitude, &fit->scores[i * c + q]));
  }
#undef AT
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_functional_pca(const double* grid, size_t grid_size, datamunge_cmat_f64 curves,
                                              size_t components, datamunge_fda_FunctionalPCAFit* out) {
  const size_t n = curves.rows, m = curves.cols;
  datamunge_fda_FunctionalPCAFit fit;
  long double* work = NULL;
  size_t k;
  datamunge_status status;
  memset(out, 0, sizeof *out);
  if (n < 2 || m < 2 || grid_size != m || components == 0 || components > (n - 1 < m ? n - 1 : m))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "functional PCA: invalid grid, curve dimensions or component count");
  memset(&fit, 0, sizeof fit);
  fit.grid_size = m;
  fit.curve_count = n;
  fit.components = components;
  fit.weights = (double*)datamunge_alloc(m * sizeof(double));
  if (!fit.weights) return no_memory();
  k = n < m ? n : m;
  if (n <= (size_t)(PTRDIFF_MAX / sizeof(long double)) / m) {
    /* Storage for the weighted data and its SVD (the length check is reported in compute()). */
    if (n * m > SIZE_MAX / sizeof(long double) / 3 - 2 * k) {
      datamunge_fda_FunctionalPCAFit_clear(&fit);
      return no_memory();
    }
    work = (long double*)datamunge_alloc((n * m + n * k + k + m * k) * sizeof(long double));
    fit.mean = (double*)datamunge_alloc(m * sizeof(double));
    fit.eigenfunctions = (double*)datamunge_alloc(m * components * sizeof(double));
    fit.scores = (double*)datamunge_alloc(n * components * sizeof(double));
    fit.eigenvalues = (double*)datamunge_alloc(components * sizeof(double));
    fit.explained_fraction = (double*)datamunge_alloc(components * sizeof(double));
    if (!work || !fit.mean || !fit.eigenfunctions || !fit.scores || !fit.eigenvalues || !fit.explained_fraction) {
      datamunge_free(work);
      datamunge_fda_FunctionalPCAFit_clear(&fit);
      return no_memory();
    }
    memset(work, 0, (n * m + n * k + k + m * k) * sizeof(long double));
  }
  status = compute(grid, curves, components, &fit, work);
  datamunge_free(work);
  if (status != DATAMUNGE_OK) {
    datamunge_fda_FunctionalPCAFit_clear(&fit);
    return status;
  }
  *out = fit;
  return DATAMUNGE_OK;
}
