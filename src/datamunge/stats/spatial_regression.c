/** @file spatial_regression.c
 *  @brief Concentrated likelihoods, log-determinants and asymptotic covariances of SAR and SEM
 *         models (see spatial_regression.h).
 */
#include <datamunge/stats/spatial_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define PI 3.141592653589793
#define SQRT2 1.4142135623730951

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static double* zeros(size_t count) {
  double* p = (double*)datamunge_alloc((count ? count : 1) * sizeof(double));
  if (p)
    for (size_t i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

static double cm(datamunge_cmat_f64 a, size_t i, size_t j) {
  return a.data[(ptrdiff_t)i * a.row_stride + (ptrdiff_t)j * a.col_stride];
}

/** @brief Checks the inputs shared by both models. */
static datamunge_status validate(const double* y, size_t n, datamunge_cmat_f64 x, datamunge_cmat_f64 w) {
  if (n == 0 || x.rows != n || w.rows != n || w.cols != n || x.cols == 0 || n <= x.cols + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial regression: need n > p + 1 and matching y, X and W");
  int finite = 1;
  for (size_t i = 0; i < n && finite; ++i) finite = isfinite(y[i]);
  for (size_t i = 0; i < n && finite; ++i)
    for (size_t j = 0; j < x.cols && finite; ++j) finite = isfinite(cm(x, i, j));
  for (size_t i = 0; i < n && finite; ++i)
    for (size_t j = 0; j < n && finite; ++j) finite = isfinite(cm(w, i, j));
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial regression: inputs must be finite");
  for (size_t i = 0; i < n; ++i)
    if (cm(w, i, i) != 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial regression: the weight diagonal must be zero");
  return DATAMUNGE_OK;
}

/** @brief Shared working state (row-major copies and scratch). */
typedef struct Work {
  size_t n, p;
  const double* y;
  double* x;   /* n x p */
  double* w;   /* n x n */
  double* eig; /* eigenvalues, or NULL for LU */
  double* a;   /* n x n scratch */
  size_t* piv; /* n */
  double *xtx, *xty, *L; /* p x p, p, p x p (OLS) */
  double *xl, *yl, *wy, *wx, *beta, *resid;
} Work;

/** @brief Ordinary least squares by the normal equations (Cholesky). */
static datamunge_status ols(Work* s, const double* x, const double* y, double* beta, double* r) {
  const size_t n = s->n, p = s->p;
  for (size_t a = 0; a < p; ++a) {
    for (size_t b = 0; b <= a; ++b) {
      double sum = 0;
      for (size_t i = 0; i < n; ++i) sum += x[i * p + a] * x[i * p + b];
      s->xtx[a * p + b] = s->xtx[b * p + a] = sum;
    }
    s->xty[a] = 0.0;
    for (size_t i = 0; i < n; ++i) s->xty[a] += x[i * p + a] * y[i];
  }
  for (size_t i = 0; i < p * p; ++i) s->L[i] = 0.0;
  int ok = 0;
  datamunge_status st =
      datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(s->xtx, p, p), datamunge_mat_f64_of(s->L, p, p), &ok);
  if (st != DATAMUNGE_OK) return st;
  if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spatial regression: the design matrix is rank deficient");
  for (size_t a = 0; a < p; ++a) beta[a] = 0.0;
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(s->L, p, p), ok,
                                                        datamunge_cvec_f64_of(s->xty, p), datamunge_vec_f64_of(beta, p));
  if (st != DATAMUNGE_OK) return st;
  memcpy(r, y, n * sizeof(double));
  for (size_t i = 0; i < n; ++i)
    for (size_t a = 0; a < p; ++a) r[i] -= x[i * p + a] * beta[a];
  return DATAMUNGE_OK;
}

/** @brief out = W v (out zeroed first). */
static void times(const double* w, size_t n, const double* v, double* out) {
  for (size_t i = 0; i < n; ++i) {
    out[i] = 0.0;
    for (size_t j = 0; j < n; ++j) out[i] += w[i * n + j] * v[j];
  }
}

/** @brief LU factors of I - r W in s->a / s->piv. */
static datamunge_status factor_filter(Work* s, double r, int* singular) {
  const size_t n = s->n;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) s->a[i * n + j] = (i == j ? 1.0 : 0.0) - r * s->w[i * n + j];
  return datamunge_linalg_lu_f64(datamunge_mat_f64_of(s->a, n, n), s->piv, singular);
}

/** @brief log|I - r W| by LU (-inf when singular). */
static datamunge_status lu_value(Work* s, double r, double* out) {
  int singular = 0;
  datamunge_status st = factor_filter(s, r, &singular);
  if (st != DATAMUNGE_OK) return st;
  if (singular) {
    *out = -INFINITY;
    return DATAMUNGE_OK;
  }
  double sum = 0;
  for (size_t i = 0; i < s->n; ++i) sum += log(fabs(s->a[i * s->n + i]));
  *out = sum;
  return DATAMUNGE_OK;
}

static double eig_value(const double* e, size_t n, double r) {
  double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += log(fabs(1 - r * e[i]));
  return sum;
}

/** @brief log|I - r W|. */
static datamunge_status log_det(Work* s, double r, double* out) {
  if (s->eig) {
    *out = eig_value(s->eig, s->n, r);
    return DATAMUNGE_OK;
  }
  return lu_value(s, r, out);
}

/** @brief Uses eigenvalues of the symmetrised W when that is exact (sets s->eig). */
static datamunge_status make_log_determinant(Work* s) {
  const size_t n = s->n;
  const double* w = s->w;
  double* sym = zeros(n * n);
  double* e = zeros(n);
  double* vectors = zeros(n * n);
  datamunge_status st = DATAMUNGE_OK;
  if (!sym || !e || !vectors) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      const double a = w[i * n + j], b = w[j * n + i];
      if ((a == 0) != (b == 0) || a * b < 0) goto done; /* not similar to a symmetric matrix: use LU */
      sym[i * n + j] = a == 0 ? 0.0 : copysign(sqrt(a * b), a);
    }
  if ((st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(sym, n, n), e,
                                                 datamunge_mat_f64_of(vectors, n, n))) != DATAMUNGE_OK)
    goto done;
  {
    const double f = fabs(e[0]), l = fabs(e[n - 1]);
    const double scale = f < l ? l : f;
    if (!(scale > 0)) goto done;
    const double r = 0.5 / scale;
    double up = 0, down = 0;
    if ((st = lu_value(s, r, &up)) != DATAMUNGE_OK) goto done;
    if ((st = lu_value(s, -r, &down)) != DATAMUNGE_OK) goto done;
    if (fabs(eig_value(e, n, r) - up) < 1e-8 * (double)n && fabs(eig_value(e, n, -r) - down) < 1e-8 * (double)n) {
      s->eig = e;
      e = NULL;
    }
  }
done:
  datamunge_free(sym);
  datamunge_free(e);
  datamunge_free(vectors);
  return st;
}

/** @brief Concentrated log-likelihood callback. */
typedef datamunge_status (*Objective)(Work* s, double r, double* out);

/** @brief Maximises @p f on (lo, hi) by a 200-point grid and golden-section refinement. */
static datamunge_status maximise(Work* s, Objective f, double lo, double hi, double* out) {
  enum { GRID = 200 };
  double x[GRID + 1];
  for (int k = 0; k <= GRID; ++k) x[k] = 0.0;
  size_t best = 1;
  double fb = -INFINITY;
  datamunge_status st;
  for (int k = 1; k < GRID; ++k) {
    x[k] = lo + (hi - lo) * k / GRID;
    double v = 0;
    if ((st = f(s, x[k], &v)) != DATAMUNGE_OK) return st;
    if (v > fb) fb = v, best = (size_t)k;
  }
  double a = best == 1 ? lo + (hi - lo) * 1e-9 : x[best - 1];
  double b = best == GRID - 1 ? hi - (hi - lo) * 1e-9 : x[best + 1];
  const double g = (sqrt(5.0) - 1) / 2;
  double x1 = b - g * (b - a), x2 = a + g * (b - a), f1 = 0, f2 = 0;
  if ((st = f(s, x1, &f1)) != DATAMUNGE_OK) return st;
  if ((st = f(s, x2, &f2)) != DATAMUNGE_OK) return st;
  for (;;) {
    const double span = fabs(a) + fabs(b);
    if (!(b - a > 1e-12 * (1.0 < span ? span : 1.0))) break;
    if (f1 >= f2) {
      b = x2, x2 = x1, f2 = f1;
      x1 = b - g * (b - a);
      if ((st = f(s, x1, &f1)) != DATAMUNGE_OK) return st;
    } else {
      a = x1, x1 = x2, f1 = f2;
      x2 = a + g * (b - a);
      if ((st = f(s, x2, &f2)) != DATAMUNGE_OK) return st;
    }
  }
  *out = f1 >= f2 ? x1 : x2;
  return DATAMUNGE_OK;
}

/** @brief Inverse of I - r W by LU, column by column, into @p inv. */
static datamunge_status inverse_filter(Work* s, double r, double* inv) {
  const size_t n = s->n;
  int singular = 0;
  datamunge_status st = factor_filter(s, r, &singular);
  if (st != DATAMUNGE_OK) return st;
  if (singular) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spatial regression: I - rho W is singular");
  double* e = zeros(n);
  double* col = zeros(n);
  if (!e || !col) {
    datamunge_free(e);
    datamunge_free(col);
    return no_memory();
  }
  for (size_t j = 0; j < n && st == DATAMUNGE_OK; ++j) {
    e[j] = 1;
    for (size_t i = 0; i < n; ++i) col[i] = 0.0;
    st = datamunge_linalg_LUDecomposition_solve_f64(datamunge_cmat_f64_of(s->a, n, n), s->piv, singular,
                                                    datamunge_cvec_f64_of(e, n), datamunge_vec_f64_of(col, n));
    e[j] = 0;
    for (size_t i = 0; i < n; ++i) inv[i * n + j] = col[i];
  }
  datamunge_free(e);
  datamunge_free(col);
  return st;
}

/** @brief out = a b for n x n matrices, skipping zero entries of a. */
static void product(const double* a, const double* b, size_t n, double* out) {
  for (size_t i = 0; i < n * n; ++i) out[i] = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t l = 0; l < n; ++l) {
      const double v = a[i * n + l];
      if (v == 0) continue;
      for (size_t j = 0; j < n; ++j) out[i * n + j] += v * b[l * n + j];
    }
}

/** @brief tr(A), tr(A A), tr(A' A). */
static void traces(const double* a, size_t n, double* t, double* taa, double* tata) {
  *t = *taa = *tata = 0;
  for (size_t i = 0; i < n; ++i) {
    *t += a[i * n + i];
    for (size_t j = 0; j < n; ++j) {
      *taa += a[i * n + j] * a[j * n + i];
      *tata += a[i * n + j] * a[i * n + j];
    }
  }
}

/** @brief Inverse of a symmetric positive definite m x m matrix by Cholesky. */
static datamunge_status spd_inverse(const double* a, size_t m, double* inv) {
  double* L = zeros(m * m);
  double* e = zeros(m);
  double* col = zeros(m);
  datamunge_status st = DATAMUNGE_OK;
  int ok = 0;
  if (!L || !e || !col) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, m, m), datamunge_mat_f64_of(L, m, m), &ok)) !=
      DATAMUNGE_OK)
    goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "spatial regression: the information matrix is singular");
    goto done;
  }
  for (size_t j = 0; j < m && st == DATAMUNGE_OK; ++j) {
    e[j] = 1;
    for (size_t i = 0; i < m; ++i) col[i] = 0.0;
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, m, m), ok,
                                                          datamunge_cvec_f64_of(e, m), datamunge_vec_f64_of(col, m));
    e[j] = 0;
    for (size_t i = 0; i < m; ++i) inv[i * m + j] = col[i];
  }
done:
  datamunge_free(L);
  datamunge_free(e);
  datamunge_free(col);
  return st;
}

static double two_sided(double z) { return erfc(fabs(z) / SQRT2); }

/** @brief Likelihood summaries and Wald statistics shared by both models. */
static void finish(datamunge_stats_SpatialRegressionResult* r, size_t n, double ols_sse) {
  const double nd = (double)n;
  r->ols_log_likelihood = -nd / 2 * (log(2 * PI) + log(ols_sse / nd) + 1);
  const double lr = 2 * (r->log_likelihood - r->ols_log_likelihood);
  r->lr_statistic = 0.0 < lr ? lr : 0.0;
  r->lr_p_value = erfc(sqrt(r->lr_statistic / 2));
  r->aic = -2 * r->log_likelihood + 2 * (double)(r->p + 2);
  r->spatial_z = r->spatial_parameter / r->spatial_se;
  r->spatial_p_value = two_sided(r->spatial_z);
  for (size_t k = 0; k < r->p; ++k) {
    r->z[k] = r->coefficients[k] / r->standard_errors[k];
    r->p_values[k] = two_sided(r->z[k]);
  }
}

/** @brief Search interval from options and eigenvalues. */
static datamunge_status interval(const Work* s, const datamunge_stats_SpatialRegressionOptions* options, double* lo,
                                 double* hi) {
  *lo = -1;
  *hi = 1;
  if (s->eig) {
    const double emax = s->eig[0], emin = s->eig[s->n - 1];
    if (emin < 0) *lo = 1 / emin;
    if (emax > 0) *hi = 1 / emax;
  }
  if (!isnan(options->lower)) *lo = options->lower;
  if (!isnan(options->upper)) *hi = options->upper;
  if (!(*lo < *hi) || !isfinite(*lo) || !isfinite(*hi))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial regression: the search interval is empty");
  return DATAMUNGE_OK;
}

void datamunge_stats_SpatialRegressionResult_clear(datamunge_stats_SpatialRegressionResult* r) {
  if (!r) return;
  datamunge_free(r->coefficients);
  datamunge_free(r->standard_errors);
  datamunge_free(r->z);
  datamunge_free(r->p_values);
  datamunge_free(r->fitted);
  datamunge_free(r->residuals);
  datamunge_free(r->impacts);
  memset(r, 0, sizeof *r);
}

static void work_free(Work* s) {
  datamunge_free(s->x);
  datamunge_free(s->w);
  datamunge_free(s->eig);
  datamunge_free(s->a);
  datamunge_free(s->piv);
  datamunge_free(s->xtx);
  datamunge_free(s->xty);
  datamunge_free(s->L);
  datamunge_free(s->xl);
  datamunge_free(s->yl);
  datamunge_free(s->wy);
  datamunge_free(s->wx);
  datamunge_free(s->beta);
  datamunge_free(s->resid);
  memset(s, 0, sizeof *s);
}

/** @brief Validates, copies inputs, prepares the log-determinant, bounds and output arrays. */
static datamunge_status setup(Work* s, const double* y, size_t n, datamunge_cmat_f64 x, datamunge_cmat_f64 w,
                              const datamunge_stats_SpatialRegressionOptions* options,
                              datamunge_stats_SpatialRegressionResult* out, double* lo, double* hi) {
  memset(s, 0, sizeof *s);
  memset(out, 0, sizeof *out);
  datamunge_status st = validate(y, n, x, w);
  if (st != DATAMUNGE_OK) return st;
  const size_t p = x.cols;
  if (n > SIZE_MAX / sizeof(double) / n) return no_memory();
  s->n = n;
  s->p = p;
  s->y = y;
  s->x = zeros(n * p);
  s->w = zeros(n * n);
  s->a = zeros(n * n);
  s->piv = (size_t*)datamunge_alloc(n * sizeof(size_t));
  s->xtx = zeros(p * p);
  s->xty = zeros(p);
  s->L = zeros(p * p);
  s->xl = zeros(n * p);
  s->yl = zeros(n);
  s->wy = zeros(n);
  s->wx = zeros(n * p);
  s->beta = zeros(p);
  s->resid = zeros(n);
  out->coefficients = zeros(p);
  out->standard_errors = zeros(p);
  out->z = zeros(p);
  out->p_values = zeros(p);
  out->fitted = zeros(n);
  out->residuals = zeros(n);
  if (!s->x || !s->w || !s->a || !s->piv || !s->xtx || !s->xty || !s->L || !s->xl || !s->yl || !s->wy || !s->wx ||
      !s->beta || !s->resid || !out->coefficients || !out->standard_errors || !out->z || !out->p_values ||
      !out->fitted || !out->residuals)
    return no_memory();
  out->p = p;
  out->n = n;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < p; ++j) s->x[i * p + j] = cm(x, i, j);
    for (size_t j = 0; j < n; ++j) s->w[i * n + j] = cm(w, i, j);
  }
  if ((st = make_log_determinant(s)) != DATAMUNGE_OK) return st;
  if ((st = interval(s, options, lo, hi)) != DATAMUNGE_OK) return st;
  out->lower = *lo;
  out->upper = *hi;
  times(s->w, n, y, s->wy);
  return DATAMUNGE_OK;
}

/** @brief Lag-model state for the concentrated likelihood. */
typedef struct Lag {
  Work work; /* must be first */
  double *e0, *el;
} Lag;

static double lag_sse(const Lag* l, double r) {
  double sum = 0;
  for (size_t i = 0; i < l->work.n; ++i) sum += (l->e0[i] - r * l->el[i]) * (l->e0[i] - r * l->el[i]);
  return sum;
}

static datamunge_status lag_loglik(Work* s, double r, double* out) {
  const Lag* l = (const Lag*)s;
  const double nd = (double)s->n;
  double d = 0;
  datamunge_status st = log_det(s, r, &d);
  if (st != DATAMUNGE_OK) return st;
  *out = -nd / 2 * (log(2 * PI) + log(lag_sse(l, r) / nd) + 1) + d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_spatial_lag_regression(const double* y, size_t n, datamunge_cmat_f64 x,
                                                        datamunge_cmat_f64 weights,
                                                        const datamunge_stats_SpatialRegressionOptions* options,
                                                        datamunge_stats_SpatialRegressionResult* out) {
  Lag lag;
  memset(&lag, 0, sizeof lag);
  Work* s = &lag.work;
  double lo = 0, hi = 0;
  double *b0 = NULL, *bl = NULL, *ainv = NULL, *wa = NULL, *xb = NULL, *waxb = NULL, *info = NULL, *cov = NULL;
  datamunge_status st = setup(s, y, n, x, weights, options, out, &lo, &hi);
  if (st != DATAMUNGE_OK) goto done;
  const size_t p = s->p;
  const double nd = (double)n;
  lag.e0 = zeros(n);
  lag.el = zeros(n);
  b0 = zeros(p);
  bl = zeros(p);
  ainv = zeros(n * n);
  wa = zeros(n * n);
  xb = zeros(n);
  waxb = zeros(n);
  info = zeros((p + 2) * (p + 2));
  cov = zeros((p + 2) * (p + 2));
  out->impacts = (datamunge_stats_SpatialImpact*)datamunge_alloc(p * sizeof(datamunge_stats_SpatialImpact));
  if (!lag.e0 || !lag.el || !b0 || !bl || !ainv || !wa || !xb || !waxb || !info || !cov || !out->impacts) {
    st = no_memory();
    goto done;
  }
  out->impact_count = p;
  if ((st = ols(s, s->x, y, b0, lag.e0)) != DATAMUNGE_OK) goto done;
  if ((st = ols(s, s->x, s->wy, bl, lag.el)) != DATAMUNGE_OK) goto done;
  double rho = 0;
  if ((st = maximise(s, lag_loglik, lo, hi, &rho)) != DATAMUNGE_OK) goto done;
  out->spatial_parameter = rho;
  if ((st = lag_loglik(s, rho, &out->log_likelihood)) != DATAMUNGE_OK) goto done;
  out->sigma2 = lag_sse(&lag, rho) / nd;
  for (size_t k = 0; k < p; ++k) out->coefficients[k] = b0[k] - rho * bl[k];
  /* Information matrix of (beta, rho, sigma^2). */
  if ((st = inverse_filter(s, rho, ainv)) != DATAMUNGE_OK) goto done;
  product(s->w, ainv, n, wa);
  double tr = 0, trwawa = 0, trwatwa = 0;
  traces(wa, n, &tr, &trwawa, &trwatwa);
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < p; ++k) xb[i] += s->x[i * p + k] * out->coefficients[k];
  times(wa, n, xb, waxb);
  const double s2 = out->sigma2;
  const size_t m = p + 2;
  for (size_t a = 0; a < p; ++a) {
    for (size_t b = 0; b < p; ++b) {
      double v = 0;
      for (size_t i = 0; i < n; ++i) v += s->x[i * p + a] * s->x[i * p + b];
      info[a * m + b] = v / s2;
    }
    double v = 0;
    for (size_t i = 0; i < n; ++i) v += s->x[i * p + a] * waxb[i];
    info[a * m + p] = info[p * m + a] = v / s2;
  }
  double q = 0;
  for (size_t i = 0; i < n; ++i) q += waxb[i] * waxb[i];
  info[p * m + p] = trwawa + trwatwa + q / s2;
  info[p * m + p + 1] = info[(p + 1) * m + p] = tr / s2;
  info[(p + 1) * m + p + 1] = nd / (2 * s2 * s2);
  if ((st = spd_inverse(info, m, cov)) != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < p; ++k) out->standard_errors[k] = sqrt(cov[k * m + k]);
  out->spatial_se = sqrt(cov[p * m + p]);
  /* Fitted values y - innovations (as spatialreg) and impacts. */
  double trace_inv = 0, total_inv = 0;
  for (size_t i = 0; i < n; ++i) {
    trace_inv += ainv[i * n + i];
    for (size_t j = 0; j < n; ++j) total_inv += ainv[i * n + j];
  }
  for (size_t i = 0; i < n; ++i) {
    out->fitted[i] = rho * s->wy[i] + xb[i];
    out->residuals[i] = y[i] - out->fitted[i];
  }
  for (size_t k = 0; k < p; ++k) {
    datamunge_stats_SpatialImpact im;
    im.direct = out->coefficients[k] * trace_inv / nd;
    im.total = out->coefficients[k] * total_inv / nd;
    im.indirect = im.total - im.direct;
    out->impacts[k] = im;
  }
  double ols_sse = 0;
  for (size_t i = 0; i < n; ++i) ols_sse += lag.e0[i] * lag.e0[i];
  finish(out, n, ols_sse);
done:
  work_free(s);
  datamunge_free(lag.e0);
  datamunge_free(lag.el);
  datamunge_free(b0);
  datamunge_free(bl);
  datamunge_free(ainv);
  datamunge_free(wa);
  datamunge_free(xb);
  datamunge_free(waxb);
  datamunge_free(info);
  datamunge_free(cov);
  if (st != DATAMUNGE_OK) datamunge_stats_SpatialRegressionResult_clear(out);
  return st;
}

/** @brief Filtered design and response (s->xl, s->yl) at lambda @p l. */
static void filtered(Work* s, double l) {
  const size_t n = s->n, p = s->p;
  for (size_t i = 0; i < n; ++i) {
    s->yl[i] = s->y[i] - l * s->wy[i];
    for (size_t k = 0; k < p; ++k) s->xl[i * p + k] = s->x[i * p + k] - l * s->wx[i * p + k];
  }
}

static datamunge_status error_loglik(Work* s, double l, double* out) {
  const double nd = (double)s->n;
  filtered(s, l);
  datamunge_status st = ols(s, s->xl, s->yl, s->beta, s->resid);
  if (st != DATAMUNGE_OK) return st;
  double sum = 0;
  for (size_t i = 0; i < s->n; ++i) sum += s->resid[i] * s->resid[i];
  double d = 0;
  if ((st = log_det(s, l, &d)) != DATAMUNGE_OK) return st;
  *out = -nd / 2 * (log(2 * PI) + log(sum / nd) + 1) + d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_spatial_error_regression(const double* y, size_t n, datamunge_cmat_f64 x,
                                                          datamunge_cmat_f64 weights,
                                                          const datamunge_stats_SpatialRegressionOptions* options,
                                                          datamunge_stats_SpatialRegressionResult* out) {
  Work work;
  Work* s = &work;
  double lo = 0, hi = 0;
  double *col = NULL, *wc = NULL, *xtx = NULL, *cov = NULL, *ainv = NULL, *wb = NULL, *e0 = NULL, *b0 = NULL;
  datamunge_status st = setup(s, y, n, x, weights, options, out, &lo, &hi);
  if (st != DATAMUNGE_OK) goto done;
  const size_t p = s->p;
  const double nd = (double)n;
  col = zeros(n);
  wc = zeros(n);
  xtx = zeros(p * p);
  cov = zeros(p * p);
  ainv = zeros(n * n);
  wb = zeros(n * n);
  e0 = zeros(n);
  b0 = zeros(p);
  if (!col || !wc || !xtx || !cov || !ainv || !wb || !e0 || !b0) {
    st = no_memory();
    goto done;
  }
  for (size_t k = 0; k < p; ++k) {
    for (size_t i = 0; i < n; ++i) col[i] = s->x[i * p + k];
    times(s->w, n, col, wc);
    for (size_t i = 0; i < n; ++i) s->wx[i * p + k] = wc[i];
  }
  double lambda = 0;
  if ((st = maximise(s, error_loglik, lo, hi, &lambda)) != DATAMUNGE_OK) goto done;
  out->spatial_parameter = lambda;
  if ((st = error_loglik(s, lambda, &out->log_likelihood)) != DATAMUNGE_OK) goto done;
  filtered(s, lambda);
  if ((st = ols(s, s->xl, s->yl, out->coefficients, out->residuals)) != DATAMUNGE_OK) goto done;
  double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += out->residuals[i] * out->residuals[i];
  out->sigma2 = sum / nd;
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b < p; ++b) {
      double v = 0;
      for (size_t i = 0; i < n; ++i) v += s->xl[i * p + a] * s->xl[i * p + b];
      xtx[a * p + b] = v / out->sigma2;
    }
  if ((st = spd_inverse(xtx, p, cov)) != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < p; ++k) out->standard_errors[k] = sqrt(cov[k * p + k]);
  if ((st = inverse_filter(s, lambda, ainv)) != DATAMUNGE_OK) goto done;
  product(s->w, ainv, n, wb);
  double tr = 0, trwbwb = 0, trwbtwb = 0;
  traces(wb, n, &tr, &trwbwb, &trwbtwb);
  const double s2 = out->sigma2;
  {
    double info[4], inv2[4];
    info[0] = trwbwb + trwbtwb;
    info[1] = info[2] = tr / s2;
    info[3] = nd / (2 * s2 * s2);
    if ((st = spd_inverse(info, 2, inv2)) != DATAMUNGE_OK) goto done;
    out->spatial_se = sqrt(inv2[0]);
  }
  /* Residuals are the innovations (I - lambda W)(y - X beta), as in spatialreg. */
  for (size_t i = 0; i < n; ++i) out->fitted[i] = y[i] - out->residuals[i];
  if ((st = ols(s, s->x, y, b0, e0)) != DATAMUNGE_OK) goto done;
  double ols_sse = 0;
  for (size_t i = 0; i < n; ++i) ols_sse += e0[i] * e0[i];
  finish(out, n, ols_sse);
done:
  work_free(s);
  datamunge_free(col);
  datamunge_free(wc);
  datamunge_free(xtx);
  datamunge_free(cov);
  datamunge_free(ainv);
  datamunge_free(wb);
  datamunge_free(e0);
  datamunge_free(b0);
  if (st != DATAMUNGE_OK) datamunge_stats_SpatialRegressionResult_clear(out);
  return st;
}
