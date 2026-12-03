/** @file scalar_on_function.c
 *  @brief Penalized scalar-on-function regression on a trapezoidal integration grid.
 */
#include <datamunge/fda/scalar_on_function.h>

#include <datamunge/base/alloc.h>
#include <datamunge/fda/pspline.h>
#include <datamunge/linalg/decompositions.h>

#include "functional_grid.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define CM(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static void* zalloc(size_t count, size_t size) {
  void* p;
  if (count == 0) count = 1;
  if (count > SIZE_MAX / size) return NULL;
  p = datamunge_alloc(count * size);
  if (p) memset(p, 0, count * size);
  return p;
}

static datamunge_status report_value(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "scalar-on-function regression: value is outside the finite range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* Storage limit of a std::vector<T> (PTRDIFF_MAX / sizeof(T) elements), as the C++ checks. */
static datamunge_status check_storage(size_t rows, size_t cols, size_t element) {
  if (cols > 0 && rows > (size_t)PTRDIFF_MAX / element / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "scalar-on-function regression: dense design exceeds storage capacity");
  return DATAMUNGE_OK;
}

/* Integrated design n x k (long double, row-major, library-allocated). */
static datamunge_status integrated_design(const double* grid, size_t ng, datamunge_cmat_f64 curves,
                                          const datamunge_fda_BSplineBasisView* basis, long double** out) {
  const size_t k = basis->basis_size;
  double *weights = NULL, *evaluation = NULL, *values = NULL;
  size_t *indices = NULL, i, j, c;
  long double* design = NULL;
  int ok = ng == curves.cols && ng >= 2;
  datamunge_status st;
  *out = NULL;
  for (i = 0; ok && i < curves.rows; ++i)
    for (j = 0; ok && j < curves.cols; ++j) ok = isfinite(CM(curves, i, j));
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "scalar-on-function regression: invalid curve dimensions or values");
  weights = (double*)zalloc(ng, sizeof(double));
  if (!weights) return oom();
  st = datamunge_fda_detail_trapezoidal_weights(grid, ng, weights);
  if (st != DATAMUNGE_OK) goto done;
  if (grid[0] < basis->knots[basis->degree] || grid[ng - 1] > basis->knots[basis->basis_size]) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scalar-on-function regression: grid is outside the basis domain");
    goto done;
  }
  st = check_storage(ng, k, sizeof(double));
  if (st == DATAMUNGE_OK) st = check_storage(curves.rows, k, sizeof(long double));
  if (st != DATAMUNGE_OK) goto done;
  evaluation = (double*)zalloc(ng * k, sizeof(double));
  indices = (size_t*)zalloc(basis->degree + 1, sizeof(size_t));
  values = (double*)zalloc(basis->degree + 1, sizeof(double));
  design = (long double*)zalloc(curves.rows * k, sizeof(long double));
  if (!evaluation || !indices || !values || !design) {
    st = oom();
    goto done;
  }
  for (j = 0; j < ng; ++j) {
    size_t count = 0;
    st = datamunge_fda_bspline_basis_evaluate_point(basis, grid[j], indices, values, &count);
    if (st != DATAMUNGE_OK) goto done;
    for (c = 0; c < count; ++c) evaluation[j * k + indices[c]] = values[c];
  }
  for (i = 0; i < curves.rows; ++i)
    for (j = 0; j < ng; ++j) {
      const long double weighted = (long double)CM(curves, i, j) * weights[j];
      for (c = 0; c < k; ++c) design[i * k + c] += weighted * evaluation[j * k + c];
    }
  for (i = 0; i < curves.rows * k; ++i)
    if (!isfinite(design[i])) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "scalar-on-function regression: integrated design overflowed");
      goto done;
    }
  *out = design;
  design = NULL;
done:
  datamunge_free(weights);
  datamunge_free(evaluation);
  datamunge_free(indices);
  datamunge_free(values);
  datamunge_free(design);
  return st;
}

static datamunge_status score(const long double* design, size_t n, size_t k, double intercept,
                              const double* coefficients, double* prediction) {
  size_t i, c;
  for (i = 0; i < n; ++i) {
    long double value = intercept;
    for (c = 0; c < k; ++c) value += design[i * k + c] * coefficients[c];
    DATAMUNGE_TRY(report_value(value, &prediction[i]));
  }
  return DATAMUNGE_OK;
}

static datamunge_status validate_fit(const datamunge_fda_BSplineBasisView* basis, double intercept,
                                     const double* coefficients, size_t n_coefficients) {
  int ok = n_coefficients == basis->basis_size && isfinite(intercept);
  size_t j;
  for (j = 0; ok && j < n_coefficients; ++j) ok = isfinite(coefficients[j]);
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scalar-on-function regression: invalid fitted parameters");
  return DATAMUNGE_OK;
}

void datamunge_fda_ScalarOnFunctionFit_clear(datamunge_fda_ScalarOnFunctionFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->fitted);
  datamunge_free(fit->residuals);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_fda_scalar_on_function_coefficient_function(const datamunge_fda_BSplineBasisView* basis,
                                                                       double intercept, const double* coefficients,
                                                                       size_t n_coefficients, const double* points,
                                                                       size_t n_points, double* out) {
  size_t *indices, i, j;
  double* values;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(validate_fit(basis, intercept, coefficients, n_coefficients));
  indices = (size_t*)zalloc(basis->degree + 1, sizeof(size_t));
  values = (double*)zalloc(basis->degree + 1, sizeof(double));
  if (!indices || !values) {
    st = oom();
    goto done;
  }
  for (i = 0; i < n_points; ++i) {
    long double value = 0;
    size_t count = 0;
    if (!isfinite(points[i])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "scalar-on-function regression: evaluation points must be finite");
      goto done;
    }
    st = datamunge_fda_bspline_basis_evaluate_point(basis, points[i], indices, values, &count);
    if (st != DATAMUNGE_OK) goto done;
    for (j = 0; j < count; ++j) value += (long double)values[j] * coefficients[indices[j]];
    st = report_value(value, &out[i]);
    if (st != DATAMUNGE_OK) goto done;
  }
done:
  datamunge_free(indices);
  datamunge_free(values);
  return st;
}

datamunge_status datamunge_fda_scalar_on_function_predict(const datamunge_fda_BSplineBasisView* basis,
                                                          const double* grid, size_t grid_size, double intercept,
                                                          const double* coefficients, size_t n_coefficients,
                                                          datamunge_cmat_f64 curves, double* out) {
  long double* design = NULL;
  datamunge_status st;
  DATAMUNGE_TRY(validate_fit(basis, intercept, coefficients, n_coefficients));
  DATAMUNGE_TRY(integrated_design(grid, grid_size, curves, basis, &design));
  st = score(design, curves.rows, basis->basis_size, intercept, coefficients, out);
  datamunge_free(design);
  return st;
}

datamunge_status datamunge_fda_fit_scalar_on_function(const double* grid, size_t grid_size, datamunge_cmat_f64 curves,
                                                      const double* response, size_t n_response,
                                                      const datamunge_fda_BSplineBasisView* basis, double lambda,
                                                      size_t penalty_order, datamunge_fda_ScalarOnFunctionFit* out) {
  const size_t n = curves.rows, k = basis->basis_size;
  long double *design = NULL, *augmented = NULL, *target = NULL, *scale = NULL, *U = NULL, *s = NULL, *V = NULL,
              *parameters = NULL;
  double* difference = NULL;
  size_t penalty_rows, rows, i, j, kk;
  long double cutoff, roughness;
  datamunge_linalg_SVDInfo info;
  datamunge_fda_ScalarOnFunctionFit fit;
  datamunge_status st = DATAMUNGE_OK;
  int ok = n >= 2 && n_response == n && lambda >= 0 && isfinite(lambda) && penalty_order != 0 && penalty_order < k;
  for (i = 0; ok && i < n_response; ++i) ok = isfinite(response[i]);
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "scalar-on-function regression: invalid responses or penalty controls");
  memset(&fit, 0, sizeof fit);
  DATAMUNGE_TRY(integrated_design(grid, grid_size, curves, basis, &design));
  penalty_rows = k - penalty_order;
  st = check_storage(penalty_rows, k, sizeof(double));
  if (st != DATAMUNGE_OK) goto done;
  difference = (double*)zalloc(penalty_rows * k, sizeof(double));
  if (!difference) goto nomem;
  st = datamunge_fda_pspline_difference_matrix(k, penalty_order, difference);
  if (st != DATAMUNGE_OK) goto done;
  rows = lambda > 0 ? n + penalty_rows : n;
  if (rows < n || k == SIZE_MAX) {
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR,
                         "scalar-on-function regression: augmented design exceeds storage capacity");
    goto done;
  }
  if (rows < k + 1) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "scalar-on-function regression: augmented design has too few rows");
    goto done;
  }
  st = check_storage(rows, k + 1, sizeof(long double));
  if (st != DATAMUNGE_OK) goto done;
  kk = k + 1;
  augmented = (long double*)zalloc(rows * kk, sizeof(long double));
  target = (long double*)zalloc(rows, sizeof(long double));
  scale = (long double*)zalloc(kk, sizeof(long double));
  U = (long double*)zalloc(rows * kk, sizeof(long double));
  s = (long double*)zalloc(kk, sizeof(long double));
  V = (long double*)zalloc(kk * kk, sizeof(long double));
  parameters = (long double*)zalloc(kk, sizeof(long double));
  fit.coefficients = (double*)zalloc(k, sizeof(double));
  fit.fitted = (double*)zalloc(n, sizeof(double));
  fit.residuals = (double*)zalloc(n, sizeof(double));
  if (!augmented || !target || !scale || !U || !s || !V || !parameters || !fit.coefficients || !fit.fitted ||
      !fit.residuals)
    goto nomem;
  for (i = 0; i < n; ++i) {
    augmented[i * kk] = 1;
    target[i] = response[i];
    for (j = 0; j < k; ++j) augmented[i * kk + j + 1] = design[i * k + j];
  }
  if (lambda > 0) {
    const long double sc = sqrtl((long double)lambda);
    for (i = 0; i < penalty_rows; ++i)
      for (j = 0; j < k; ++j) augmented[(n + i) * kk + j + 1] = sc * difference[i * k + j];
  }
  /* Equilibrate the augmented columns before taking their singular values. */
  for (j = 0; j <= k; ++j) {
    for (i = 0; i < rows; ++i) {
      const long double v = fabsl(augmented[i * kk + j]);
      scale[j] = scale[j] < v ? v : scale[j];
    }
    if (!isfinite(scale[j])) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "scalar-on-function regression: augmented design overflowed");
      goto done;
    }
    if (!(scale[j] > 0)) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "scalar-on-function regression: augmented design has a zero column");
      goto done;
    }
    for (i = 0; i < rows; ++i) augmented[i * kk + j] /= scale[j];
  }
  cutoff = (long double)((double)rows * DBL_EPSILON);
  st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(augmented, rows, kk), cutoff, 60,
                               datamunge_mat_ld_of(U, rows, kk), s, datamunge_mat_ld_of(V, kk, kk), &info);
  if (st != DATAMUNGE_OK) goto done;
  /* A near-zero transformed column bounds the smallest singular value even if the Jacobi sweeps are
   * still rotating other columns. */
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, kk, rows, kk, cutoff) != kk) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "scalar-on-function regression: augmented design is rank deficient");
    goto done;
  }
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "scalar-on-function regression: augmented SVD did not converge");
    goto done;
  }
  st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, rows, kk), s, datamunge_cmat_ld_of(V, kk, kk),
                                                  cutoff, datamunge_cvec_ld_of(target, rows),
                                                  datamunge_vec_ld_of(parameters, kk));
  if (st == DATAMUNGE_OK) st = report_value(parameters[0] / scale[0], &fit.intercept);
  for (j = 0; j < k && st == DATAMUNGE_OK; ++j) st = report_value(parameters[j + 1] / scale[j + 1], &fit.coefficients[j]);
  if (st == DATAMUNGE_OK) st = score(design, n, k, fit.intercept, fit.coefficients, fit.fitted);
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i)
    st = report_value((long double)response[i] - fit.fitted[i], &fit.residuals[i]);
  if (st != DATAMUNGE_OK) goto done;
  roughness = 0;
  for (i = 0; i < penalty_rows; ++i) {
    long double value = 0;
    for (j = 0; j < k; ++j) value += (long double)difference[i * k + j] * fit.coefficients[j];
    roughness += value * value;
  }
  st = report_value(roughness, &fit.roughness);
  if (st != DATAMUNGE_OK) goto done;
  fit.basis_size = k;
  fit.n = n;
  *out = fit;
  memset(&fit, 0, sizeof fit);
  goto done;
nomem:
  st = oom();
done:
  datamunge_fda_ScalarOnFunctionFit_clear(&fit);
  datamunge_free(design);
  datamunge_free(difference);
  datamunge_free(augmented);
  datamunge_free(target);
  datamunge_free(scale);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(parameters);
  return st;
}
