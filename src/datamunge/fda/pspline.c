/** @file pspline.c
 *  @brief Penalized B-spline fits with a fixed smoothing multiplier. */
#include <datamunge/fda/pspline.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/linalg/sparse.h>

#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "pspline: out of memory");
}

/* Binomial difference weights of the given order (order + 1 values, library-allocated). */
static datamunge_status difference_coefficients(size_t order, double** out) {
  *out = NULL;
  double* c = (double*)datamunge_calloc(order + 1, sizeof(double));
  double* next = (double*)datamunge_calloc(order + 1, sizeof(double));
  if (!c || !next) {
    datamunge_free(c);
    datamunge_free(next);
    return no_memory();
  }
  c[0] = 1.0;
  for (size_t k = 0; k < order; ++k) {
    const size_t size = k + 1;
    for (size_t i = 0; i <= size; ++i) next[i] = 0.0;
    for (size_t i = 0; i < size; ++i) {
      next[i] -= c[i];
      next[i + 1] += c[i];
    }
    double* t = c;
    c = next;
    next = t;
  }
  datamunge_free(next);
  for (size_t i = 0; i <= order; ++i)
    if (!isfinite(c[i])) {
      datamunge_free(c);
      return datamunge_error(DATAMUNGE_OVERFLOW, "pspline: difference weights overflow");
    }
  *out = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_pspline_difference_matrix(size_t count, size_t order, double* out) {
  if (order == 0 || count <= order)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pspline_difference_matrix: require 0 < order < coefficient count");
  double* w;
  DATAMUNGE_TRY(difference_coefficients(order, &w));
  const size_t rows = count - order;
  memset(out, 0, rows * count * sizeof *out);
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j <= order; ++j) out[i * count + i + j] = w[j];
  datamunge_free(w);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_pspline_penalty_matrix(size_t count, size_t order, double* out) {
  if (order == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pspline_penalty_matrix: penalty order must be positive");
  if (count <= order)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pspline_penalty_matrix: coefficient count must exceed penalty order");
  double* w;
  DATAMUNGE_TRY(difference_coefficients(order, &w));
  memset(out, 0, count * count * sizeof *out);
  for (size_t row = 0; row + order < count; ++row)
    for (size_t i = 0; i <= order; ++i)
      for (size_t j = 0; j <= order; ++j) out[(row + i) * count + row + j] += w[i] * w[j];
  datamunge_free(w);
  for (size_t k = 0; k < count * count; ++k)
    if (!isfinite(out[k])) return datamunge_error(DATAMUNGE_OVERFLOW, "pspline: penalty entries overflow");
  return DATAMUNGE_OK;
}

void datamunge_fda_PSplineFit_clear(datamunge_fda_PSplineFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->fitted);
  datamunge_free(fit->residuals);
  datamunge_free(fit->penalty_matrix);
  datamunge_free(fit->leverage);
  memset(fit, 0, sizeof *fit);
}

/* Compressed sparse design (row-sorted, duplicates merged, zeros dropped). */
typedef struct {
  size_t *rows, *cols, *row_ptr;
  double* vals;
  size_t nnz, n;
} Design;

static void design_free(Design* d) {
  datamunge_free(d->rows);
  datamunge_free(d->cols);
  datamunge_free(d->row_ptr);
  datamunge_free(d->vals);
}

static datamunge_status design_build(const datamunge_fda_BSplineBasisView* basis, const double* x, size_t n, Design* d) {
  memset(d, 0, sizeof *d);
  d->n = n;
  const size_t width = basis->degree + 1;
  const size_t cap = (n * width) != 0 ? n * width : 1;
  d->rows = (size_t*)datamunge_alloc(cap * sizeof(size_t));
  d->cols = (size_t*)datamunge_alloc(cap * sizeof(size_t));
  d->vals = (double*)datamunge_alloc(cap * sizeof(double));
  d->row_ptr = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!d->rows || !d->cols || !d->vals || !d->row_ptr) {
    design_free(d);
    return no_memory();
  }
  size_t at = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t count = 0;
    datamunge_status st = datamunge_fda_bspline_basis_evaluate_point(basis, x[i], d->cols + at, d->vals + at, &count);
    if (st != DATAMUNGE_OK) {
      design_free(d);
      return st;
    }
    for (size_t k = 0; k < count; ++k) d->rows[at + k] = i;
    at += count;
  }
  size_t kept = 0;
  if (at) {
    datamunge_status st = datamunge_linalg_coo_compress_f64(d->rows, d->cols, d->vals, at, &kept);
    if (st != DATAMUNGE_OK) {
      design_free(d);
      return st;
    }
  }
  d->nnz = kept;
  datamunge_linalg_csr_row_ptr_from_coo(d->rows, kept, n, d->row_ptr);
  return DATAMUNGE_OK;
}

static void design_spmv(const Design* d, size_t cols, const double* x, double* y) {
  const datamunge_linalg_SparseCSR_f64 a = {d->n, cols, d->nnz, d->row_ptr, d->cols, d->vals};
  datamunge_linalg_SparseCSR_spmv_f64(a, x, y);
}

static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

datamunge_status datamunge_fda_fit_pspline(const double* x, size_t x_size, const double* y, size_t y_size,
                                           const datamunge_fda_BSplineBasisView* basis, double lambda,
                                           size_t penalty_order, datamunge_fda_PSplineFit* out) {
  memset(out, 0, sizeof *out);
  size_t K = 0;
  DATAMUNGE_TRY(datamunge_fda_bspline_basis_check(basis->degree, basis->knots, basis->knot_count, &K));
  if (x_size != y_size) return invalid("fit_pspline: x.size() must equal y.size()");
  if (x_size == 0) return invalid("fit_pspline: inputs must not be empty");
  if (!isfinite(lambda) || lambda < 0.0) return invalid("fit_pspline: lambda must be finite and nonnegative");
  if (penalty_order == 0) return invalid("fit_pspline: penalty order must be positive");
  if (K <= penalty_order) return invalid("fit_pspline: basis size must exceed penalty order");
  for (size_t k = 0; k < basis->knot_count; ++k)
    if (!isfinite(basis->knots[k])) return invalid("fit_pspline: knots must be finite");
  const double lo = basis->knots[basis->degree], hi = basis->knots[K];
  for (size_t i = 0; i < x_size; ++i)
    if (!isfinite(x[i]) || !isfinite(y[i]) || x[i] < lo || x[i] > hi)
      return invalid("fit_pspline: finite data within the basis domain required");
  const size_t n = y_size;

  Design d;
  DATAMUNGE_TRY(design_build(basis, x, n, &d));
  datamunge_status st = DATAMUNGE_OK;
  double* xtx = (double*)datamunge_calloc(K * K, sizeof(double));
  double* xty = (double*)datamunge_calloc(K, sizeof(double));
  double* scaled = (double*)datamunge_calloc(K * K, sizeof(double));
  double* system = (double*)datamunge_calloc(K * K, sizeof(double));
  double* L = (double*)datamunge_calloc(K * K, sizeof(double));
  double* identity = (double*)datamunge_calloc(K * K, sizeof(double));
  double* inv = (double*)datamunge_calloc(K * K, sizeof(double));
  double* diff = (double*)datamunge_calloc((K - penalty_order) * K, sizeof(double));
  double* differences = (double*)datamunge_calloc(K - penalty_order, sizeof(double));
  out->coefficients = (double*)datamunge_calloc(K, sizeof(double));
  out->fitted = (double*)datamunge_calloc(n, sizeof(double));
  out->residuals = (double*)datamunge_calloc(n, sizeof(double));
  out->penalty_matrix = (double*)datamunge_calloc(K * K, sizeof(double));
  out->leverage = (double*)datamunge_calloc(n, sizeof(double));
  if (!xtx || !xty || !scaled || !system || !L || !identity || !inv || !diff || !differences || !out->coefficients ||
      !out->fitted || !out->residuals || !out->penalty_matrix || !out->leverage) {
    st = no_memory();
    goto done;
  }
  for (size_t first = 0; first < d.nnz;) {
    const size_t row = d.rows[first];
    size_t last = first;
    while (last < d.nnz && d.rows[last] == row) ++last;
    for (size_t a = first; a < last; ++a) {
      xty[d.cols[a]] += d.vals[a] * y[row];
      xtx[d.cols[a] * K + d.cols[a]] += d.vals[a] * d.vals[a];
      for (size_t b = a + 1; b < last; ++b) {
        const double prod = d.vals[a] * d.vals[b];
        xtx[d.cols[a] * K + d.cols[b]] += prod;
        xtx[d.cols[b] * K + d.cols[a]] += prod;
      }
    }
    first = last;
  }
  if ((st = datamunge_fda_pspline_penalty_matrix(K, penalty_order, out->penalty_matrix)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_scale_f64(datamunge_cmat_f64_of(out->penalty_matrix, K, K), lambda,
                                             datamunge_mat_f64_of(scaled, K, K))) != DATAMUNGE_OK ||
      (st = datamunge_linalg_dense_add_f64(datamunge_cmat_f64_of(xtx, K, K), datamunge_cmat_f64_of(scaled, K, K),
                                           datamunge_mat_f64_of(system, K, K))) != DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; i < K; ++i) {
    if (!isfinite(xty[i])) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_pspline: non-finite normal equations");
      goto done;
    }
    for (size_t j = 0; j < K; ++j)
      if (!isfinite(system[i * K + j])) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_pspline: non-finite normal equations");
        goto done;
      }
  }
  int ok = 0;
  if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(system, K, K), datamunge_mat_f64_of(L, K, K), &ok)) !=
      DATAMUNGE_OK)
    goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_pspline: penalized normal equations are not positive definite");
    goto done;
  }
  out->basis_size = K;
  out->observations = n;
  out->lambda = lambda;
  out->penalty_order = penalty_order;
  if ((st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, K, K), ok,
                                                             datamunge_cvec_f64_of(xty, K),
                                                             datamunge_vec_f64_of(out->coefficients, K))) != DATAMUNGE_OK)
    goto done;
  design_spmv(&d, K, out->coefficients, out->fitted);
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += y[i];
  const double y_bar = sum / (double)n;
  for (size_t i = 0; i < n; ++i) out->residuals[i] = y[i] - out->fitted[i];
  for (size_t i = 0; i < n; ++i) {
    const double residual = out->residuals[i];
    const double centered = y[i] - y_bar;
    out->residual_sum_of_squares += residual * residual;
    out->total_sum_of_squares += centered * centered;
  }
  /* Squaring differences avoids cancellation in beta' P beta for almost-linear coefficients. */
  if ((st = datamunge_fda_pspline_difference_matrix(K, penalty_order, diff)) != DATAMUNGE_OK ||
      (st = datamunge_linalg_dense_matvec_f64(datamunge_cmat_f64_of(diff, K - penalty_order, K),
                                              datamunge_cvec_f64_of(out->coefficients, K),
                                              datamunge_vec_f64_of(differences, K - penalty_order))) != DATAMUNGE_OK)
    goto done;
  for (size_t i = 0; i < K - penalty_order; ++i) out->penalty += differences[i] * differences[i];
  out->objective = out->residual_sum_of_squares + lambda * out->penalty;
  if (out->total_sum_of_squares == 0.0)
    out->r_squared = (out->residual_sum_of_squares == 0.0) ? 1.0 : 0.0;
  else
    out->r_squared = 1.0 - out->residual_sum_of_squares / out->total_sum_of_squares;
  for (size_t i = 0; i < K; ++i) identity[i * K + i] = 1.0;
  if ((st = datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(datamunge_cmat_f64_of(L, K, K), ok,
                                                                    datamunge_cmat_f64_of(identity, K, K),
                                                                    datamunge_mat_f64_of(inv, K, K))) != DATAMUNGE_OK)
    goto done;
  for (size_t first = 0; first < d.nnz;) {
    const size_t row = d.rows[first];
    size_t last = first;
    while (last < d.nnz && d.rows[last] == row) ++last;
    for (size_t a = first; a < last; ++a)
      for (size_t b = first; b < last; ++b) out->leverage[row] += d.vals[a] * inv[d.cols[a] * K + d.cols[b]] * d.vals[b];
    out->effective_degrees_of_freedom += out->leverage[row];
    first = last;
  }
  out->residual_degrees_of_freedom = (double)n - out->effective_degrees_of_freedom;
  if (out->residual_degrees_of_freedom > 0.0 && n > 1 && out->total_sum_of_squares > 0.0)
    out->adjusted_r_squared =
        1.0 - (1.0 - out->r_squared) * ((double)(n - 1) / out->residual_degrees_of_freedom);
  else
    out->adjusted_r_squared = out->r_squared;
done:
  design_free(&d);
  datamunge_free(xtx);
  datamunge_free(xty);
  datamunge_free(scaled);
  datamunge_free(system);
  datamunge_free(L);
  datamunge_free(identity);
  datamunge_free(inv);
  datamunge_free(diff);
  datamunge_free(differences);
  if (st != DATAMUNGE_OK) datamunge_fda_PSplineFit_clear(out);
  return st;
}

datamunge_status datamunge_fda_pspline_uniform_knots(const double* x, size_t x_size, size_t degree, size_t basis_size,
                                                     double** knots, size_t* knot_count) {
  *knots = NULL;
  *knot_count = 0;
  if (x_size == 0) return invalid("fit_pspline: inputs must not be empty");
  for (size_t i = 0; i < x_size; ++i)
    if (!isfinite(x[i])) return invalid("fit_pspline: x must be finite");
  double lo = x[0], hi = x[0];
  for (size_t i = 1; i < x_size; ++i) {
    if (x[i] < lo) lo = x[i];
    if (hi < x[i]) hi = x[i];
  }
  DATAMUNGE_TRY(datamunge_fda_bspline_open_uniform_knots(degree, basis_size, lo, hi, knots, knot_count));
  size_t K = 0;
  const datamunge_status st = datamunge_fda_bspline_basis_check(degree, *knots, *knot_count, &K);
  if (st != DATAMUNGE_OK) {
    datamunge_free(*knots);
    *knots = NULL;
    *knot_count = 0;
  }
  return st;
}

datamunge_status datamunge_fda_pspline_predict(const datamunge_fda_BSplineBasisView* basis, const double* coefficients,
                                               size_t coefficient_count, const double* points, size_t count, double* out) {
  if (coefficient_count != basis->basis_size) return invalid("PSplineFitResult::predict: coefficient size mismatch");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(points[i])) return invalid("PSplineFitResult::predict: points must be finite");
  Design d;
  DATAMUNGE_TRY(design_build(basis, points, count, &d));
  design_spmv(&d, basis->basis_size, coefficients, out);
  design_free(&d);
  return DATAMUNGE_OK;
}

double datamunge_fda_pspline_gcv(size_t observations, double edf, double rss) {
  const double n = (double)observations;
  const double df = n - edf;
  if (!(df > 64 * DBL_EPSILON * (1.0 < n ? n : 1.0))) return INFINITY;
  return n * rss / (df * df);
}

datamunge_status datamunge_fda_pspline_loo_residuals(const double* residuals, size_t n, const double* leverage,
                                                     size_t leverage_size, double* out) {
  if (leverage_size != n) return invalid("PSplineFitResult::loo_residuals: leverage size mismatch");
  for (size_t i = 0; i < n; ++i) {
    const double denominator = 1.0 - leverage[i];
    out[i] = denominator > 64 * DBL_EPSILON ? residuals[i] / denominator : NAN;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_pspline_loo_cv(const double* residuals, size_t n, const double* leverage,
                                              size_t leverage_size, double* out) {
  if (n == 0) {
    *out = INFINITY;
    return DATAMUNGE_OK;
  }
  double* r = (double*)datamunge_alloc(n * sizeof(double));
  if (!r) return no_memory();
  datamunge_status st = datamunge_fda_pspline_loo_residuals(residuals, n, leverage, leverage_size, r);
  if (st == DATAMUNGE_OK) {
    double sum = 0.0;
    *out = INFINITY;
    size_t i = 0;
    for (; i < n; ++i) {
      if (!isfinite(r[i])) break;
      sum += r[i] * r[i];
    }
    if (i == n) *out = sum / (double)n;
  }
  datamunge_free(r);
  return st;
}
