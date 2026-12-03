/** @file lm.c
 *  @brief Fitting, inference, ANOVA, prediction, summary text and diagnostic plots of the
 *         linear model.
 */
#include <datamunge/stats/lm.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/linalg/regression.h>
#include <datamunge/linalg/sparse.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/lowess.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief pi. */
#define LM_PI 3.14159265358979323846

/* ------------------------------------------------------------------ helpers */

/** @brief Allocation-failure status. */
static datamunge_status lm_no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "LM: out of memory"); }

/** @brief Allocates @p n doubles (at least one), or NULL. */
static double* lm_doubles(size_t n) {
  if (n > SIZE_MAX / sizeof(double)) return NULL;
  return (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
}

/** @brief std::max(a, b). */
static double lm_max(double a, double b) { return a < b ? b : a; }
/** @brief std::min(a, b). */
static double lm_min(double a, double b) { return b < a ? b : a; }
/** @brief std::clamp(v, lo, hi) as min(max(v, lo), hi). */
static double lm_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Compressed COO copy of a CSR design restricted to its first @p cols columns. */
typedef struct lm_coo {
  size_t* row_idx; /**< Row indices. */
  size_t* col_idx; /**< Column indices. */
  double* values;  /**< Values. */
  size_t nnz;      /**< Entries after compression. */
} lm_coo;

/** @brief Releases a COO copy. */
static void lm_coo_free(lm_coo* c) {
  datamunge_free(c->row_idx);
  datamunge_free(c->col_idx);
  datamunge_free(c->values);
  memset(c, 0, sizeof *c);
}

/** @brief Builds the compressed COO (sorted, duplicates summed, zeros dropped) of the CSR
 *         entries of @p d whose column is below @p cols, as to_coo(SparseCSR) does. */
static datamunge_status lm_coo_of(const datamunge_stats_LmDesign* d, size_t cols, lm_coo* out) {
  const size_t total = d->row_ptr[d->rows];
  size_t i, k, n = 0;
  memset(out, 0, sizeof *out);
  out->row_idx = (size_t*)datamunge_alloc((total ? total : 1) * sizeof(size_t));
  out->col_idx = (size_t*)datamunge_alloc((total ? total : 1) * sizeof(size_t));
  out->values = lm_doubles(total);
  if (!out->row_idx || !out->col_idx || !out->values) {
    lm_coo_free(out);
    return lm_no_memory();
  }
  for (i = 0; i < d->rows; ++i)
    for (k = d->row_ptr[i]; k < d->row_ptr[i + 1]; ++k)
      if (d->col_idx[k] < cols) {
        out->row_idx[n] = i;
        out->col_idx[n] = d->col_idx[k];
        out->values[n] = d->values[k];
        ++n;
      }
  {
    const datamunge_status st = datamunge_linalg_coo_compress_f64(out->row_idx, out->col_idx, out->values, n, &out->nnz);
    if (st != DATAMUNGE_OK) lm_coo_free(out);
    return st;
  }
}

/** @brief The COO view of a copy. */
static datamunge_linalg_SparseCOO_f64 lm_coo_view(const lm_coo* c, size_t rows, size_t cols) {
  datamunge_linalg_SparseCOO_f64 v;
  v.rows = rows;
  v.cols = cols;
  v.nnz = c->nnz;
  v.row_idx = c->row_idx;
  v.col_idx = c->col_idx;
  v.values = c->values;
  return v;
}

/** @brief Work arrays of one regression. */
typedef struct lm_regression {
  double* coefficients;                       /**< p estimates. */
  double* fitted;                             /**< n fitted values. */
  double* residuals;                          /**< n residuals. */
  double* covariance;                         /**< p x p covariance. */
  double* variances;                          /**< p variances. */
  double* standard_errors;                    /**< p standard errors. */
  datamunge_linalg_RegressionSummary_f64 sum; /**< Summary. */
} lm_regression;

/** @brief Releases a regression's arrays. */
static void lm_regression_free(lm_regression* r) {
  datamunge_free(r->coefficients);
  datamunge_free(r->fitted);
  datamunge_free(r->residuals);
  datamunge_free(r->covariance);
  datamunge_free(r->variances);
  datamunge_free(r->standard_errors);
  memset(r, 0, sizeof *r);
}

/** @brief Regresses @p response on the first @p cols columns of @p d (dense QR or sparse CG). */
static datamunge_status lm_regress(const datamunge_stats_LmDesign* d, size_t cols, const double* response,
                                   datamunge_linalg_SolverOptions solver, int use_jacobi, lm_regression* r) {
  const size_t n = d->rows;
  datamunge_status st;
  memset(r, 0, sizeof *r);
  if (cols && cols > SIZE_MAX / cols) return lm_no_memory();
  r->coefficients = lm_doubles(cols);
  r->fitted = lm_doubles(n);
  r->residuals = lm_doubles(n);
  r->covariance = lm_doubles(cols * cols);
  r->variances = lm_doubles(cols);
  r->standard_errors = lm_doubles(cols);
  if (!r->coefficients || !r->fitted || !r->residuals || !r->covariance || !r->variances || !r->standard_errors) {
    lm_regression_free(r);
    return lm_no_memory();
  }
  memset(r->covariance, 0, (cols ? cols * cols : 1) * sizeof(double));
  if (d->dense) {
    double* prefix = NULL;
    const double* x = d->dense;
    size_t i;
    if (cols != d->cols) {
      /* A contiguous copy of the leading columns, as the C++ refits built. */
      prefix = lm_doubles(n * cols);
      if (!prefix) {
        lm_regression_free(r);
        return lm_no_memory();
      }
      for (i = 0; i < n; ++i) memcpy(prefix + i * cols, d->dense + i * d->cols, cols * sizeof(double));
      x = prefix;
    }
    st = datamunge_linalg_linear_regression_f64(datamunge_cmat_f64_of(x, n, cols), datamunge_cvec_f64_of(response, n),
                                                r->coefficients, r->fitted, r->residuals,
                                                datamunge_mat_f64_of(r->covariance, cols, cols), r->variances,
                                                r->standard_errors, &r->sum);
    datamunge_free(prefix);
  } else {
    lm_coo coo;
    st = lm_coo_of(d, cols, &coo);
    if (st == DATAMUNGE_OK) {
      st = datamunge_linalg_sparse_linear_regression_f64(
          lm_coo_view(&coo, n, cols), response, n, solver, use_jacobi, r->coefficients, r->fitted, r->residuals,
          datamunge_mat_f64_of(r->covariance, cols, cols), r->variances, r->standard_errors, &r->sum);
      lm_coo_free(&coo);
    }
  }
  if (st != DATAMUNGE_OK) lm_regression_free(r);
  return st;
}

/* ------------------------------------------------------------------ fit */

void datamunge_stats_LmFit_free(datamunge_stats_LmFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->t_values);
  datamunge_free(fit->p_values);
  datamunge_free(fit->covariance);
  datamunge_free(fit->xtx_inverse);
  datamunge_free(fit->fitted);
  datamunge_free(fit->residuals);
  datamunge_free(fit->leverage);
  datamunge_free(fit->standardized_residuals);
  datamunge_free(fit->studentized_residuals);
  datamunge_free(fit->cooks_distance);
  memset(fit, 0, sizeof *fit);
}

/** @brief (X'X)^-1 by Cholesky when sigma^2 = 0 (a perfect fit has no scaled covariance). */
static datamunge_status lm_gram_inverse(const datamunge_stats_LmDesign* d, size_t p, double* out) {
  double* xtx = lm_doubles(p * p);
  double* L = lm_doubles(p * p);
  double* eye = lm_doubles(p * p);
  double* xt = NULL;
  datamunge_status st = DATAMUNGE_OK;
  int ok = 0;
  size_t i;
  if (!xtx || !L || !eye) {
    st = lm_no_memory();
    goto done;
  }
  memset(xtx, 0, (p ? p * p : 1) * sizeof(double));
  if (d->dense) {
    xt = lm_doubles(p * d->rows);
    if (!xt) {
      st = lm_no_memory();
      goto done;
    }
    st = datamunge_linalg_dense_transpose_f64(datamunge_cmat_f64_of(d->dense, d->rows, p),
                                              datamunge_mat_f64_of(xt, p, d->rows));
    if (st == DATAMUNGE_OK)
      st = datamunge_linalg_dense_matmul_f64(datamunge_cmat_f64_of(xt, p, d->rows),
                                             datamunge_cmat_f64_of(d->dense, d->rows, p),
                                             datamunge_mat_f64_of(xtx, p, p));
    if (st != DATAMUNGE_OK) goto done;
  } else {
    /* regression_detail::dense_gram of the compressed COO copy. */
    lm_coo coo;
    size_t first = 0;
    st = lm_coo_of(d, d->cols, &coo);
    if (st != DATAMUNGE_OK) goto done;
    while (first < coo.nnz) {
      const size_t row = coo.row_idx[first];
      size_t last = first, a, b;
      while (last < coo.nnz && coo.row_idx[last] == row) ++last;
      for (a = first; a < last; ++a) {
        xtx[coo.col_idx[a] * p + coo.col_idx[a]] += coo.values[a] * coo.values[a];
        for (b = a + 1; b < last; ++b) {
          const double prod = coo.values[a] * coo.values[b];
          xtx[coo.col_idx[a] * p + coo.col_idx[b]] += prod;
          xtx[coo.col_idx[b] * p + coo.col_idx[a]] += prod;
        }
      }
      first = last;
    }
    lm_coo_free(&coo);
  }
  memset(L, 0, (p ? p * p : 1) * sizeof(double));
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(xtx, p, p), datamunge_mat_f64_of(L, p, p), &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LM: X^T X is not positive definite");
    goto done;
  }
  memset(eye, 0, (p ? p * p : 1) * sizeof(double));
  for (i = 0; i < p; ++i) eye[i * p + i] = 1;
  st = datamunge_linalg_CholeskyDecomposition_solve_matrix_f64(datamunge_cmat_f64_of(L, p, p), ok,
                                                               datamunge_cmat_f64_of(eye, p, p),
                                                               datamunge_mat_f64_of(out, p, p));
done:
  datamunge_free(xtx);
  datamunge_free(L);
  datamunge_free(eye);
  datamunge_free(xt);
  return st;
}

/** @brief Hat-matrix diagonal and the residual-based influence measures. */
static void lm_diagnostics(const datamunge_stats_LmDesign* d, const double* weights, datamunge_stats_LmFit* f) {
  const size_t n = f->observations, p = f->rank;
  const double* xi = f->xtx_inverse;
  size_t i;
  for (i = 0; i < n; ++i) {
    const double working = weights ? f->residuals[i] * sqrt(weights[i]) : f->residuals[i];
    double h = 0.0, denom, std_resid, df, ext_variance;
    if (!d->dense) {
      size_t a, b;
      for (a = d->row_ptr[i]; a < d->row_ptr[i + 1]; ++a)
        for (b = d->row_ptr[i]; b < d->row_ptr[i + 1]; ++b)
          h += d->values[a] * xi[d->col_idx[a] * p + d->col_idx[b]] * d->values[b];
    } else {
      const double* row = d->dense + i * d->cols;
      size_t a, b;
      for (a = 0; a < p; ++a) {
        double acc = 0.0;
        for (b = 0; b < p; ++b) acc += xi[a * p + b] * row[b];
        h += row[a] * acc;
      }
    }
    h = lm_clamp(h, 0.0, 1.0 - 1e-12);
    f->leverage[i] = h;
    denom = f->sigma * sqrt(lm_max(1.0 - h, 1e-12));
    std_resid = (denom > 0.0) ? working / denom : 0.0;
    f->standardized_residuals[i] = std_resid;
    df = (double)f->degrees_of_freedom;
    ext_variance = (df - 1.0) / lm_max(df - std_resid * std_resid, 1e-12);
    f->studentized_residuals[i] = (ext_variance > 0.0) ? std_resid * sqrt(ext_variance) : std_resid;
    f->cooks_distance[i] = (p > 0) ? (std_resid * std_resid / (double)p) * (h / lm_max(1.0 - h, 1e-12)) : 0.0;
  }
}

datamunge_status datamunge_stats_lm_fit(const datamunge_stats_LmDesign* design, const double* response,
                                        const double* y, const double* weights, const double* raw_dense,
                                        int has_intercept, datamunge_linalg_SolverOptions solver, int use_jacobi,
                                        datamunge_stats_LmFit* out) {
  datamunge_stats_LmFit f;
  lm_regression r;
  const size_t n = design->rows, p = design->cols;
  size_t i, j, num_predictors;
  double tss = 0.0, rss = 0.0, sum_w = 0.0, sum_wy = 0.0, centre, ess, intercept_df;
  datamunge_status st;
  memset(&f, 0, sizeof f);
  DATAMUNGE_TRY(lm_regress(design, p, response, solver, use_jacobi, &r));
  f.coefficients = r.coefficients;
  f.standard_errors = r.standard_errors;
  f.covariance = r.covariance;
  r.coefficients = r.standard_errors = r.covariance = NULL;
  f.sigma2 = r.sum.sigma2;
  f.sigma = r.sum.sigma;
  f.r_squared = r.sum.r_squared;
  f.adjusted_r_squared = r.sum.adjusted_r_squared;
  f.observations = r.sum.observations;
  f.degrees_of_freedom = r.sum.degrees_of_freedom;
  f.rank = p;
  if (raw_dense) {
    memset(r.residuals, 0, (n ? n : 1) * sizeof(double));
    st = datamunge_linalg_dense_matvec_f64(datamunge_cmat_f64_of(raw_dense, n, p),
                                           datamunge_cvec_f64_of(f.coefficients, p),
                                           datamunge_vec_f64_of(r.residuals, n));
    if (st != DATAMUNGE_OK) goto fail;
    f.fitted = r.residuals; /* the regression's residual buffer holds X b */
    r.residuals = NULL;
  } else {
    f.fitted = r.fitted;
    r.fitted = NULL;
  }
  lm_regression_free(&r);

  f.t_values = lm_doubles(p);
  f.p_values = lm_doubles(p);
  f.xtx_inverse = lm_doubles(p * p);
  f.residuals = lm_doubles(n);
  f.leverage = lm_doubles(n);
  f.standardized_residuals = lm_doubles(n);
  f.studentized_residuals = lm_doubles(n);
  f.cooks_distance = lm_doubles(n);
  if (!f.t_values || !f.p_values || !f.xtx_inverse || !f.residuals || !f.leverage || !f.standardized_residuals ||
      !f.studentized_residuals || !f.cooks_distance) {
    st = lm_no_memory();
    goto fail;
  }
  for (i = 0; i < n; ++i) f.residuals[i] = y[i] - f.fitted[i];

  if (f.sigma2 > 0.0) {
    st = datamunge_linalg_dense_scale_f64(datamunge_cmat_f64_of(f.covariance, p, p), 1.0 / f.sigma2,
                                          datamunge_mat_f64_of(f.xtx_inverse, p, p));
  } else {
    st = lm_gram_inverse(design, p, f.xtx_inverse);
  }
  if (st != DATAMUNGE_OK) goto fail;

  for (j = 0; j < p; ++j) {
    double c = 0;
    f.t_values[j] = (f.standard_errors[j] > 0.0) ? f.coefficients[j] / f.standard_errors[j] : INFINITY;
    st = datamunge_random_student_t_cdf(fabs(f.t_values[j]), (double)f.degrees_of_freedom, &c);
    if (st != DATAMUNGE_OK) goto fail;
    f.p_values[j] = 2.0 * (1.0 - c);
  }

  /* R's summary.lm: TSS is the weighted spread about the weighted mean of the raw y when the model
   * has an intercept, and about 0 when it has none. */
  for (i = 0; i < n; ++i) {
    const double w = weights ? weights[i] : 1.0;
    sum_w += w;
    sum_wy += w * y[i];
  }
  centre = has_intercept ? sum_wy / sum_w : 0.0;
  for (i = 0; i < n; ++i) {
    const double w = weights ? weights[i] : 1.0;
    const double dd = y[i] - centre;
    tss += w * dd * dd;
    rss += w * f.residuals[i] * f.residuals[i];
  }
  ess = tss - rss;
  intercept_df = has_intercept ? 1.0 : 0.0;
  f.r_squared = (tss == 0.0) ? (rss == 0.0 ? 1.0 : 0.0) : (1.0 - rss / tss);
  f.adjusted_r_squared = (f.degrees_of_freedom > 0 && tss != 0.0)
                             ? 1.0 - (1.0 - f.r_squared) * (((double)f.observations - intercept_df) /
                                                            (double)f.degrees_of_freedom)
                             : f.r_squared;
  num_predictors = p - (has_intercept ? 1u : 0u);
  if (num_predictors > 0 && f.degrees_of_freedom > 0 && f.sigma2 > 0.0) {
    double c = 0;
    f.f_statistic = (ess / (double)num_predictors) / f.sigma2;
    st = datamunge_random_f_cdf(f.f_statistic, (double)num_predictors, (double)f.degrees_of_freedom, &c);
    if (st != DATAMUNGE_OK) goto fail;
    f.f_p_value = 1.0 - c;
  } else {
    f.f_statistic = NAN;
    f.f_p_value = NAN;
  }
  lm_diagnostics(design, weights, &f);
  *out = f;
  return DATAMUNGE_OK;
fail:
  lm_regression_free(&r);
  datamunge_stats_LmFit_free(&f);
  return st;
}

/* ------------------------------------------------------------------ inference */

datamunge_status datamunge_stats_lm_anova(const datamunge_stats_LmDesign* design, const double* response,
                                          int has_intercept, const size_t* group_sizes, size_t ngroups,
                                          double sigma2, size_t residual_df, datamunge_linalg_SolverOptions solver,
                                          int use_jacobi, datamunge_stats_AnovaRow* out) {
  const size_t intercept_cols = has_intercept ? 1u : 0u;
  size_t running_cols = intercept_cols, g;
  double previous_rss = 0;
  /* Residual sum of squares of the leading-prefix refit (|y|^2 for zero columns). */
  if (intercept_cols == 0) {
    size_t i;
    double s = 0.0;
    for (i = 0; i < design->rows; ++i) s += response[i] * response[i];
    previous_rss = s;
  } else {
    lm_regression r;
    DATAMUNGE_TRY(lm_regress(design, intercept_cols, response, solver, use_jacobi, &r));
    previous_rss = r.sum.residual_sum_of_squares;
    lm_regression_free(&r);
  }
  for (g = 0; g < ngroups; ++g) {
    const size_t df = group_sizes[g];
    double rss, seq_ss, c = 0;
    datamunge_stats_AnovaRow row;
    running_cols += df;
    if (running_cols == 0) {
      size_t i;
      double s = 0.0;
      for (i = 0; i < design->rows; ++i) s += response[i] * response[i];
      rss = s;
    } else {
      lm_regression r;
      DATAMUNGE_TRY(lm_regress(design, running_cols, response, solver, use_jacobi, &r));
      rss = r.sum.residual_sum_of_squares;
      lm_regression_free(&r);
    }
    seq_ss = previous_rss - rss;
    row.degrees_of_freedom = df;
    row.sum_sq = seq_ss;
    row.mean_sq = (df > 0) ? seq_ss / (double)df : 0.0;
    row.f_value = row.mean_sq / sigma2;
    DATAMUNGE_TRY(datamunge_random_f_cdf(row.f_value, (double)df, (double)residual_df, &c));
    row.p_value = 1.0 - c;
    out[g] = row;
    previous_rss = rss;
  }
  out[ngroups].degrees_of_freedom = residual_df;
  out[ngroups].sum_sq = previous_rss;
  out[ngroups].mean_sq = sigma2;
  out[ngroups].f_value = 0.0;
  out[ngroups].p_value = 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lm_confidence_intervals(const double* coefficients, const double* standard_errors,
                                                         size_t p, size_t df, double level, double* lower,
                                                         double* upper) {
  const double alpha = 1.0 - level;
  double t_crit = 0;
  size_t j;
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(1.0 - alpha / 2.0, (double)df, &t_crit));
  for (j = 0; j < p; ++j) {
    const double margin = t_crit * standard_errors[j];
    lower[j] = coefficients[j] - margin;
    upper[j] = coefficients[j] + margin;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lm_predict(const double* x, size_t m, size_t p, const double* coefficients,
                                            const double* xtx_inverse, double sigma2, size_t df,
                                            datamunge_stats_PredictionInterval interval, double level, double* fit,
                                            double* se, double* lower, double* upper) {
  size_t i;
  double t_crit = 0;
  for (i = 0; i < m; ++i) {
    double s = 0.0;
    size_t j;
    for (j = 0; j < p; ++j) s += x[i * p + j] * coefficients[j];
    fit[i] = s;
  }
  if (interval == DATAMUNGE_STATS_PREDICTION_INTERVAL_NONE) return DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(1.0 - (1.0 - level) / 2.0, (double)df, &t_crit));
  for (i = 0; i < m; ++i) {
    const double* row = x + i * p;
    double q = 0.0, var_fit, s;
    size_t a, b;
    for (a = 0; a < p; ++a) {
      double acc = 0.0;
      for (b = 0; b < p; ++b) acc += xtx_inverse[a * p + b] * row[b];
      q += row[a] * acc;
    }
    var_fit = sigma2 * q;
    s = (interval == DATAMUNGE_STATS_PREDICTION_INTERVAL_CONFIDENCE) ? sqrt(var_fit) : sqrt(sigma2 + var_fit);
    se[i] = s;
    lower[i] = fit[i] - t_crit * s;
    upper[i] = fit[i] + t_crit * s;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lm_predict_dense(const double* x, size_t m, size_t k, const double* coefficients,
                                                  int has_intercept, double* out) {
  const size_t offset = has_intercept ? 1 : 0;
  size_t i, j;
  for (i = 0; i < m; ++i) out[i] = offset ? coefficients[0] : 0;
  for (i = 0; i < m; ++i)
    for (j = 0; j < k; ++j) {
      const double value = x[i * k + j];
      if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM: prediction values must be finite");
      out[i] += value * coefficients[j + offset];
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lm_predict_sparse(const size_t* row_ptr, const size_t* col_idx, const double* values,
                                                   size_t m, const double* coefficients, int has_intercept,
                                                   double* out) {
  const size_t offset = has_intercept ? 1 : 0;
  size_t i, k;
  for (i = 0; i < m; ++i) out[i] = offset ? coefficients[0] : 0;
  for (i = 0; i < m; ++i)
    for (k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
      if (!isfinite(values[k]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM: prediction values must be finite");
      out[i] += values[k] * coefficients[col_idx[k] + offset];
    }
  return DATAMUNGE_OK;
}

double datamunge_stats_lm_log_likelihood(const double* weights, size_t nweights, size_t n, double rss) {
  const double nn = (double)n;
  double sum_log = 0.0;
  size_t i;
  for (i = 0; i < nweights; ++i) sum_log += log(weights[i]);
  return 0.5 * (sum_log - nn * (log(2.0 * LM_PI) + 1.0 - log(nn) + log(rss)));
}

double datamunge_stats_lm_aic(double log_likelihood, size_t rank) {
  return -2.0 * log_likelihood + 2.0 * (double)(rank + 1);
}

double datamunge_stats_lm_bic(double log_likelihood, size_t n, size_t rank) {
  return -2.0 * log_likelihood + log((double)n) * (double)(rank + 1);
}

datamunge_status datamunge_stats_lm_nested_anova(size_t reduced_n, size_t reduced_df, double reduced_rss,
                                                 size_t full_n, size_t full_df, double full_rss,
                                                 datamunge_stats_NestedAnova* out) {
  datamunge_stats_NestedAnova a;
  double d0, d1, c = 0;
  if (reduced_n != full_n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "anova: the models were fit to different numbers of rows");
  if (full_df >= reduced_df)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "anova: the full model must have fewer residual degrees of freedom");
  a.reduced_df = reduced_df;
  a.full_df = full_df;
  a.reduced_rss = reduced_rss;
  a.full_rss = full_rss;
  a.df = a.reduced_df - a.full_df;
  a.sum_sq = a.reduced_rss - a.full_rss;
  d0 = (double)a.df;
  d1 = (double)a.full_df;
  a.f_value = (a.sum_sq / d0) / (a.full_rss / d1);
  DATAMUNGE_TRY(datamunge_random_f_cdf(a.f_value, d0, d1, &c));
  a.p_value = 1.0 - c;
  *out = a;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ summary */

/** @brief Stable merge sort of @p n doubles ascending (@p tmp has n slots). */
static void lm_sort(double* v, double* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof(double));
  }
}

/** @brief R's default (type 7) sample quantile of sorted data. */
static double lm_quantile7(const double* sorted, size_t n, double p) {
  double h;
  size_t lo, hi;
  if (n == 1) return sorted[0];
  h = ((double)n - 1.0) * p;
  lo = (size_t)floor(h);
  hi = lo + 1 < n - 1 ? lo + 1 : n - 1;
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

/** @brief Fixed notation, or scientific (3 digits) for very large or small magnitudes. */
static void lm_format_stat(char* buf, size_t size, double v, int precision) {
  const double mag = fabs(v);
  if (isnan(v)) datamunge_text_snprintf(buf, size, "NaN");
  else if (isinf(v)) datamunge_text_snprintf(buf, size, v > 0 ? "Inf" : "-Inf");
  else if (v != 0.0 && (mag >= 1e6 || mag < 1e-4)) datamunge_text_snprintf(buf, size, "%.3e", v);
  else datamunge_text_snprintf(buf, size, "%.*f", precision, v);
}

/** @brief A p-value with 4 decimals, or scientific below 1e-4. */
static void lm_format_pvalue(char* buf, size_t size, double p) {
  if (p < 1e-4) datamunge_text_snprintf(buf, size, "%.3e", p);
  else datamunge_text_snprintf(buf, size, "%.4f", p);
}

/** @brief R's significance code of a p-value. */
static const char* lm_stars(double p) {
  if (p < 0.001) return "***";
  if (p < 0.01) return "**";
  if (p < 0.05) return "*";
  if (p < 0.1) return ".";
  return "";
}

datamunge_status datamunge_stats_lm_summary(datamunge_text formula, const datamunge_text* names,
                                            const datamunge_stats_LmFit* fit, int has_intercept, char** out) {
  /* Fixed notation of |v| < 1e6 needs at most 7 + 1 + precision characters; 400 is ample. */
  char a[400], b[400], c[400], d[400], e[400];
  datamunge_text_buffer buf = {0};
  const size_t n = fit->observations;
  double* sorted = lm_doubles(2 * n);
  size_t j;
  if (!sorted) return lm_no_memory();
  memcpy(sorted, fit->residuals, n * sizeof(double));
  lm_sort(sorted, sorted + n, n);
  datamunge_text_append(&buf, (datamunge_text){"Call:\nlm(formula = ", 19});
  datamunge_text_append(&buf, formula);
  datamunge_text_appendf(&buf, ")\n\nResiduals:\n     Min       1Q   Median       3Q      Max\n");
  lm_format_stat(a, sizeof a, sorted[0], 4);
  lm_format_stat(b, sizeof b, lm_quantile7(sorted, n, 0.25), 4);
  lm_format_stat(c, sizeof c, lm_quantile7(sorted, n, 0.5), 4);
  lm_format_stat(d, sizeof d, lm_quantile7(sorted, n, 0.75), 4);
  lm_format_stat(e, sizeof e, sorted[n - 1], 4);
  datamunge_text_appendf(&buf, "%9s %8s %8s %8s %8s\n\n", a, b, c, d, e);
  datamunge_free(sorted);
  datamunge_text_appendf(&buf, "Coefficients:\n%-16s%11s %11s %9s %11s\n", "", "Estimate", "Std. Error", "t value",
                         "Pr(>|t|)");
  for (j = 0; j < fit->rank; ++j) {
    const size_t len = names[j].size;
    datamunge_text_append(&buf, names[j]);
    if (len < 16) datamunge_text_appendf(&buf, "%*s", (int)(16 - len), "");
    lm_format_stat(a, sizeof a, fit->coefficients[j], 5);
    lm_format_stat(b, sizeof b, fit->standard_errors[j], 5);
    lm_format_stat(c, sizeof c, fit->t_values[j], 4);
    lm_format_pvalue(d, sizeof d, fit->p_values[j]);
    datamunge_text_appendf(&buf, "%11s %11s %9s %11s %s\n", a, b, c, d, lm_stars(fit->p_values[j]));
  }
  datamunge_text_appendf(&buf, "---\nSignif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1\n\n");
  lm_format_stat(a, sizeof a, fit->sigma, 4);
  datamunge_text_appendf(&buf, "Residual standard error: %s on %zu degrees of freedom\n", a, fit->degrees_of_freedom);
  lm_format_stat(a, sizeof a, fit->r_squared, 4);
  lm_format_stat(b, sizeof b, fit->adjusted_r_squared, 4);
  datamunge_text_appendf(&buf, "Multiple R-squared:  %s,  Adjusted R-squared:  %s\n", a, b);
  if (!isnan(fit->f_statistic)) {
    const size_t num_predictors = fit->rank - (has_intercept ? 1u : 0u);
    lm_format_stat(a, sizeof a, fit->f_statistic, 4);
    lm_format_pvalue(b, sizeof b, fit->f_p_value);
    datamunge_text_appendf(&buf, "F-statistic: %s on %zu and %zu DF,  p-value: %s\n", a, num_predictors,
                           fit->degrees_of_freedom, b);
  }
  return datamunge_text_take(&buf, out);
}

/* ------------------------------------------------------------------ plots */

/** @brief Colour of the diagnostic plots' points (R's default black, softened). */
static const datamunge_plot_RGB lm_point_color = {55, 65, 81, 1.0};
/** @brief Colour of the lowess smoothers (R's red). */
static const datamunge_plot_RGB lm_smooth_color = {220, 38, 38, 1.0};
/** @brief Colour of reference lines and Cook's contours. */
static const datamunge_plot_RGB lm_guide_color = {148, 163, 184, 1.0};
/** @brief The empty label. */
static const datamunge_text lm_empty = {"", 0};

/** @brief Padded [lo, hi] range of @p n values, widened by @p pad of the span on each side (a zero
 *         span becomes +/- 1); the minimum is the first smallest, the maximum the last largest. */
static void lm_padded_range(const double* v, size_t n, double pad, double* lo_out, double* hi_out) {
  double lo = v[0], hi = v[0], span;
  size_t i;
  for (i = 1; i < n; ++i) {
    if (v[i] < lo) lo = v[i];
    if (!(v[i] < hi)) hi = v[i];
  }
  span = hi - lo;
  if (span <= 0.0) {
    *lo_out = lo - 1.0;
    *hi_out = hi + 1.0;
    return;
  }
  *lo_out = lo - pad * span;
  *hi_out = hi + pad * span;
}

/** @brief Indices of the @p k largest scores, largest first; equal scores keep index order. */
static size_t lm_top_k(const double* score, size_t n, size_t k, size_t* out) {
  size_t r, i, m = 0;
  if (k > n) k = n;
  for (r = 0; r < k; ++r) {
    size_t best = SIZE_MAX;
    for (i = 0; i < n; ++i) {
      size_t t;
      int taken = 0;
      for (t = 0; t < m; ++t)
        if (out[t] == i) taken = 1;
      if (taken) continue;
      if (best == SIZE_MAX || score[i] > score[best]) best = i;
    }
    out[m++] = best;
  }
  return m;
}

/** @brief Labels the points @p ids with their 1-based data rows, right of each point, or left of
 *         it when that would leave the x range. */
static datamunge_status lm_label_points(datamunge_plot_PlotBuilder* p, const double* x, const double* y,
                                        const size_t* ids, size_t nids, double x_lo, double x_hi,
                                        const size_t* rows) {
  static const datamunge_plot_RGB label_color = {75, 85, 99, 1.0};
  const double dx = 0.035 * (x_hi - x_lo);
  size_t k;
  for (k = 0; k < nids; ++k) {
    const size_t i = ids[k];
    const int left = x[i] + 2.0 * dx > x_hi;
    const double tx = left ? x[i] - dx : x[i] + dx;
    char text[32];
    datamunge_text t;
    const int len = datamunge_text_snprintf(text, sizeof text, "%zu", rows[i] + 1);
    t.data = text;
    t.size = (size_t)len;
    DATAMUNGE_TRY(datamunge_plot_text(p, tx, y[i], t, label_color, 13.0, 0.5));
  }
  return DATAMUNGE_OK;
}

/** @brief Adds a lowess smoother of (x, y) (span 2/3, 3 iterations); @p smooth receives n values
 *         (or *count 0 below three points). */
static datamunge_status lm_add_smoother(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                        double* sx, double* sy, size_t* count) {
  *count = 0;
  if (n < 3) return DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_stats_lowess(x, y, n, 2.0 / 3.0, 3, -1.0, sx, sy));
  DATAMUNGE_TRY(datamunge_plot_line(p, sx, n, sy, n, lm_empty, lm_smooth_color, 2.0));
  *count = n;
  return DATAMUNGE_OK;
}

/** @brief Sets explicit limits and the three texts. */
static datamunge_status lm_finish_plot(datamunge_plot_PlotBuilder* p, double x_lo, double x_hi, double y_lo,
                                       double y_hi, const char* title, const char* xlab, const char* ylab) {
  datamunge_text t;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), x_lo, x_hi));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), y_lo, y_hi));
  t.data = title;
  t.size = strlen(title);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, t));
  t.data = xlab;
  t.size = strlen(xlab);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, t));
  t.data = ylab;
  t.size = strlen(ylab);
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, t);
}

datamunge_status datamunge_stats_lm_plot_residuals_vs_fitted(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_stats_LmFit* fit, const size_t* rows) {
  const size_t n = fit->observations;
  double* work = lm_doubles(4 * n);
  size_t ids[3], nids, i, ns = 0;
  double x_lo, x_hi, y_lo, y_hi;
  datamunge_status st;
  if (!work) return lm_no_memory();
  /* work: ys (residuals then smooth, 2n), smoother x (n), |residuals| (n). */
  if ((st = datamunge_plot_abline(p, 0.0, 0.0, lm_guide_color, 1.0)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_plot_points(p, fit->fitted, n, fit->residuals, n, lm_empty, lm_point_color, 3.0)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = lm_add_smoother(p, fit->fitted, fit->residuals, n, work + 2 * n, work + n, &ns)) != DATAMUNGE_OK)
    goto done;
  memcpy(work, fit->residuals, n * sizeof(double));
  lm_padded_range(fit->fitted, n, 0.06, &x_lo, &x_hi);
  lm_padded_range(work, n + ns, 0.06, &y_lo, &y_hi);
  for (i = 0; i < n; ++i) work[3 * n + i] = fabs(fit->residuals[i]);
  nids = lm_top_k(work + 3 * n, n, 3, ids);
  if ((st = lm_label_points(p, fit->fitted, fit->residuals, ids, nids, x_lo, x_hi, rows)) != DATAMUNGE_OK) goto done;
  st = lm_finish_plot(p, x_lo, x_hi, y_lo, y_hi, "Residuals vs Fitted", "Fitted values", "Residuals");
done:
  datamunge_free(work);
  return st;
}

/** @brief Stable merge sort of indices by key ascending (@p tmp has n slots). */
static void lm_sort_index(size_t* idx, size_t* tmp, size_t n, const double* key) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = key[idx[j]] < key[idx[i]] ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

datamunge_status datamunge_stats_lm_plot_normal_qq(datamunge_plot_PlotBuilder* p, const datamunge_stats_LmFit* fit,
                                                   const size_t* rows) {
  const size_t n = fit->observations;
  const double* s = fit->standardized_residuals;
  double* work = lm_doubles(5 * n);
  size_t* order = (size_t*)datamunge_alloc((n ? 2 * n : 1) * sizeof(size_t));
  size_t ids[3], nids, i;
  double a, x_lo, x_hi, y_lo, y_hi;
  double *theoretical, *sample, *x_of, *y_of, *abs_res;
  datamunge_status st = DATAMUNGE_OK;
  if (!work || !order) {
    st = lm_no_memory();
    goto done;
  }
  theoretical = work;
  sample = work + n;
  x_of = work + 2 * n;
  y_of = work + 3 * n;
  abs_res = work + 4 * n;
  for (i = 0; i < n; ++i) order[i] = i;
  lm_sort_index(order, order + n, n, s);
  /* R's ppoints(): (i - a) / (n + 1 - 2a) with a = 3/8 for n <= 10, else 1/2. */
  a = n <= 10 ? 0.375 : 0.5;
  for (i = 0; i < n; ++i) {
    st = datamunge_random_normal_quantile(((double)(i + 1) - a) / ((double)n + 1.0 - 2.0 * a), 0.0, 1.0,
                                          &theoretical[i]);
    if (st != DATAMUNGE_OK) goto done;
    sample[i] = s[order[i]];
    x_of[order[i]] = theoretical[i];
    y_of[order[i]] = sample[i];
  }
  lm_padded_range(theoretical, n, 0.06, &x_lo, &x_hi);
  lm_padded_range(sample, n, 0.06, &y_lo, &y_hi);
  if (n >= 2) {
    /* Line through the sample and normal quartiles (R's qqline), clipped to the plot area. */
    const double q1 = lm_quantile7(sample, n, 0.25), q3 = lm_quantile7(sample, n, 0.75);
    double z1 = 0, z3 = 0, slope, intercept, x0 = x_lo, x1 = x_hi;
    if ((st = datamunge_random_normal_quantile(0.25, 0.0, 1.0, &z1)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_random_normal_quantile(0.75, 0.0, 1.0, &z3)) != DATAMUNGE_OK) goto done;
    slope = (q3 - q1) / (z3 - z1);
    intercept = q1 - slope * z1;
    if (slope != 0.0) {
      const double xa = (y_lo - intercept) / slope, xb = (y_hi - intercept) / slope;
      x0 = lm_max(x0, lm_min(xa, xb));
      x1 = lm_min(x1, lm_max(xa, xb));
    }
    if (x1 > x0) {
      const double lx[2] = {x0, x1}, ly[2] = {intercept + slope * x0, intercept + slope * x1};
      if ((st = datamunge_plot_line(p, lx, 2, ly, 2, lm_empty, lm_guide_color, 1.5)) != DATAMUNGE_OK) goto done;
    }
  }
  if ((st = datamunge_plot_points(p, theoretical, n, sample, n, lm_empty, lm_point_color, 3.0)) != DATAMUNGE_OK)
    goto done;
  for (i = 0; i < n; ++i) abs_res[i] = fabs(s[i]);
  nids = lm_top_k(abs_res, n, 3, ids);
  if ((st = lm_label_points(p, x_of, y_of, ids, nids, x_lo, x_hi, rows)) != DATAMUNGE_OK) goto done;
  st = lm_finish_plot(p, x_lo, x_hi, y_lo, y_hi, "Normal Q-Q", "Theoretical quantiles", "Standardized residuals");
done:
  datamunge_free(work);
  datamunge_free(order);
  return st;
}

datamunge_status datamunge_stats_lm_plot_scale_location(datamunge_plot_PlotBuilder* p,
                                                        const datamunge_stats_LmFit* fit, const size_t* rows) {
  const size_t n = fit->observations;
  double* work = lm_doubles(4 * n + 1);
  size_t ids[3], nids, i, ns = 0;
  double x_lo, x_hi, y_lo, y_hi;
  datamunge_status st;
  double *sq, *ys, *sx;
  if (!work) return lm_no_memory();
  sq = work;          /* n */
  ys = work + n;      /* sq, smooth, 0: up to 2n + 1 */
  sx = work + 3 * n + 1; /* n */
  for (i = 0; i < n; ++i) sq[i] = sqrt(fabs(fit->standardized_residuals[i]));
  if ((st = datamunge_plot_points(p, fit->fitted, n, sq, n, lm_empty, lm_point_color, 3.0)) != DATAMUNGE_OK) goto done;
  if ((st = lm_add_smoother(p, fit->fitted, sq, n, sx, ys + n, &ns)) != DATAMUNGE_OK) goto done;
  memcpy(ys, sq, n * sizeof(double));
  ys[n + ns] = 0.0;
  lm_padded_range(fit->fitted, n, 0.06, &x_lo, &x_hi);
  lm_padded_range(ys, n + ns + 1, 0.04, &y_lo, &y_hi);
  nids = lm_top_k(sq, n, 3, ids);
  if ((st = lm_label_points(p, fit->fitted, sq, ids, nids, x_lo, x_hi, rows)) != DATAMUNGE_OK) goto done;
  st = lm_finish_plot(p, x_lo, x_hi, y_lo, y_hi, "Scale-Location", "Fitted values", "sqrt(|standardized residuals|)");
done:
  datamunge_free(work);
  return st;
}

datamunge_status datamunge_stats_lm_plot_residuals_vs_leverage(datamunge_plot_PlotBuilder* p,
                                                               const datamunge_stats_LmFit* fit,
                                                               const size_t* rows) {
  static const datamunge_plot_RGB contour_label = {100, 116, 139, 1.0};
  static const double levels[2] = {0.5, 1.0}, signs[2] = {1.0, -1.0};
  const size_t n = fit->observations;
  const double p_coef = (double)fit->rank;
  double* xs = n < SIZE_MAX / sizeof(double) ? lm_doubles(n + 1) : NULL;
  size_t ids[3], nids, li, si;
  double x_lo, x_hi, y_lo, y_hi;
  if (!xs || n >= SIZE_MAX / sizeof(double)) {
    datamunge_free(xs);
    return lm_no_memory();
  }
  memcpy(xs, fit->leverage, n * sizeof(double));
  xs[n] = 0.0;
  lm_padded_range(xs, n + 1, 0.06, &x_lo, &x_hi);
  lm_padded_range(fit->standardized_residuals, n, 0.08, &y_lo, &y_hi);
  datamunge_free(xs);
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0.0, 0.0, lm_guide_color, 1.0));
  /* Cook's distance D = r^2 h / (p (1 - h)), so the contour is r = +/- sqrt(D p (1 - h) / h).
   * |r| falls as h grows, so the part inside the y limits starts where |r| = Y. */
  for (li = 0; li < 2; ++li) {
    for (si = 0; si < 2; ++si) {
      const double level = levels[li], sign = signs[si];
      const double y_edge = sign > 0 ? y_hi : -y_lo;
      double c, h_from, h_to, hx[61], ry[61], span, offset, label_y;
      datamunge_text label;
      int k;
      if (y_edge <= 0.0) continue;
      c = level * p_coef;
      h_from = lm_max(c / (y_edge * y_edge + c), 1e-6);
      h_to = lm_min(x_hi, 1.0 - 1e-6);
      if (h_from >= h_to) continue;
      for (k = 0; k <= 60; ++k) {
        const double h = h_from + (h_to - h_from) * k / 60.0;
        hx[k] = h;
        ry[k] = lm_clamp(sign * sqrt(c * (1.0 - h) / h), y_lo, y_hi);
      }
      DATAMUNGE_TRY(datamunge_plot_line(p, hx, 61, ry, 61, lm_empty, lm_guide_color, 1.5));
      label.data = level == 0.5 ? "0.5" : "1";
      label.size = level == 0.5 ? 3 : 1;
      span = y_hi - y_lo;
      /* The D = 1 curve lies outside the D = 0.5 curve: label each on its outer or inner side. */
      offset = (level == 1.0 ? 0.045 : -0.02) * span;
      label_y = lm_clamp(ry[60] + sign * offset, y_lo + 0.04 * span, y_hi - 0.04 * span);
      DATAMUNGE_TRY(datamunge_plot_text(p, h_to - 0.04 * (x_hi - x_lo), label_y, label, contour_label, 12.0, 0.5));
    }
  }
  DATAMUNGE_TRY(datamunge_plot_points(p, fit->leverage, n, fit->standardized_residuals, n, lm_empty, lm_point_color,
                                      3.0));
  nids = lm_top_k(fit->cooks_distance, n, 3, ids);
  DATAMUNGE_TRY(lm_label_points(p, fit->leverage, fit->standardized_residuals, ids, nids, x_lo, x_hi, rows));
  return lm_finish_plot(p, x_lo, x_hi, y_lo, y_hi, "Residuals vs Leverage", "Leverage", "Standardized residuals");
}
