/** @file beta_regression.c
 *  @brief Fisher scoring for beta regression with independent mean and precision designs.
 */
#include <datamunge/stats/beta_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include "../random/kernels.h"
#include "likelihood_newton.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Beta mean and its complement, computed independently in both tails. */
static void inverse_logit(long double eta, long double* value, long double* complement) {
  const long double small = expl(-fabsl(eta));
  const long double scale = 1 + small;
  if (eta >= 0) {
    *value = 1 / scale;
    *complement = small / scale;
  } else {
    *value = small / scale;
    *complement = 1 / scale;
  }
}

/* digamma(x) minus log(x) for positive shapes. */
static long double digamma_remainder(long double x) {
  long double t = x, adjustment = 0, u, u2, correction;
  for (; t < 16; ++t) adjustment -= 1 / t;
  u = 1 / t;
  u2 = u * u;
  correction = -u / 2 - u2 * (1.0L / 12 - u2 * (1.0L / 120 - u2 * (1.0L / 252 - u2 * (1.0L / 240 - u2 * (1.0L / 132)))));
  return t == x ? correction : adjustment + (logl(t) - logl(x)) + correction;
}

/* x^2 trigamma(x) - x, retaining its large-shape limit. */
static long double trigamma_remainder(long double x) {
  long double t = x, adjustment = 0, u, u2, ratio, correction;
  for (; t < 16; ++t) {
    const long double r = x / t;
    adjustment += r * r;
  }
  u = 1 / t;
  u2 = u * u;
  ratio = x / t;
  correction = .5L + u * (1.0L / 6 - u2 * (1.0L / 30 - u2 * (1.0L / 42 - u2 * (1.0L / 30 - u2 * (5.0L / 66)))));
  return adjustment + ratio * (ratio * correction - (t - x));
}

/* Converts a finite working value to double. */
static datamunge_status to_double(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "beta regression: result outside the finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/* Copies a design after scaling its columns by their largest absolute values. */
static datamunge_status scale_design(datamunge_cmat_f64 design, long double* scaled, long double* scales) {
  size_t i, j;
  for (j = 0; j < design.cols; ++j) {
    scales[j] = 0;
    for (i = 0; i < design.rows; ++i) {
      const long double v = fabsl((long double)AT(design, i, j));
      scales[j] = scales[j] < v ? v : scales[j];
    }
    if (scales[j] == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta regression: design contains a zero column");
    for (i = 0; i < design.rows; ++i) scaled[i * design.cols + j] = AT(design, i, j) / scales[j];
  }
  return DATAMUNGE_OK;
}

typedef struct response {
  long double value, log_value, log_complement;
} response;

/* One evaluation slot: value, score (d) and information (d x d, lower triangle). */
typedef struct slot {
  long double value;
  long double* score;
  long double* info;
  int valid;
} slot;

typedef struct problem {
  const long double *x, *z; /* n x p and n x q scaled designs (row-major) */
  const response* data;
  const long double* weights;
  size_t n, p, q;
  slot slots[2];
} problem;

/* Joint weighted objective and Fisher information for both linear predictors. */
static void evaluate(const problem* pr, const long double* coefficients, slot* r) {
  const size_t p = pr->p, q = pr->q, d = p + q;
  size_t i, j, k;
  r->valid = 0;
  r->value = -HUGE_VALL;
  for (j = 0; j < d; ++j) r->score[j] = 0;
  for (j = 0; j < d * d; ++j) r->info[j] = 0;
  r->value = 0;
  for (i = 0; i < pr->n; ++i) {
    const long double* xr = pr->x + i * p;
    const long double* zr = pr->z + i * q;
    long double eta = 0.0L, log_phi = 0.0L, mu, nu, phi, a, b, y, log_y, log_ny, weight, mean_scale, log_mu, log_nu;
    long double ca, cb, cp, kernel, precision_score, mean_score, ta, tb, tp, xx, xz, zz, neg;
    for (j = 0; j < p; ++j) eta = eta + xr[j] * coefficients[j];
    for (j = 0; j < q; ++j) log_phi = log_phi + zr[j] * coefficients[p + j];
    inverse_logit(eta, &mu, &nu);
    phi = expl(log_phi);
    a = phi * mu;
    b = phi * nu;
    if (!(a > 0 && b > 0) || phi > DBL_MAX || !isfinite(phi)) goto invalid;
    y = pr->data[i].value;
    log_y = pr->data[i].log_value;
    log_ny = pr->data[i].log_complement;
    weight = pr->weights[i];
    mean_scale = a * nu;
    neg = -eta;
    log_mu = -(0.0L < neg ? neg : 0.0L) - log1pl(expl(-fabsl(eta)));
    log_nu = log_mu - eta;
    ca = digamma_remainder(a);
    cb = digamma_remainder(b);
    cp = digamma_remainder(phi);
    if (a >= 16 && b >= 16) {
      const long double deviance = datamunge_random_beta_deviance(a, b, (1 - y) / y, fmal(phi, y, -a));
      kernel = datamunge_random_beta_kernel_log(a, b, deviance);
      precision_score = -deviance + a * (cp - ca) + b * (cp - cb);
    } else {
      kernel = a * log_y + b * log_ny - datamunge_random_count_log_beta(a, b);
      precision_score = a * (log_y - log_mu + cp - ca) + b * (log_ny - log_nu + cp - cb);
    }
    mean_score = mean_scale * (log_y - log_ny - eta + cb - ca);
    ta = trigamma_remainder(a);
    tb = trigamma_remainder(b);
    tp = trigamma_remainder(phi);
    xx = weight * (mean_scale + nu * nu * ta + mu * mu * tb);
    xz = weight * (nu * ta - mu * tb);
    zz = weight * (ta + tb - tp);
    if (!isfinite(kernel) || !isfinite(mean_score) || !isfinite(precision_score)) goto invalid;
    r->value += weight * (kernel - log_y - log_ny);
    for (j = 0; j < p; ++j) {
      r->score[j] += weight * mean_score * xr[j];
      for (k = 0; k <= j; ++k) r->info[j * d + k] += xx * xr[j] * xr[k];
    }
    for (j = 0; j < q; ++j) {
      r->score[p + j] += weight * precision_score * zr[j];
      for (k = 0; k < p; ++k) r->info[(p + j) * d + k] += xz * zr[j] * xr[k];
      for (k = 0; k <= j; ++k) r->info[(p + j) * d + p + k] += zz * zr[j] * zr[k];
    }
  }
  r->valid = 1;
  return;
invalid:
  r->valid = 0;
  r->value = -HUGE_VALL;
}

static datamunge_status newton_evaluate(void* user, const long double* beta, size_t d, int which, long double* value,
                                        const long double** score, size_t* score_size, datamunge_cmat_ld* info) {
  problem* pr = (problem*)user;
  slot* s = &pr->slots[which];
  (void)d;
  evaluate(pr, beta, s);
  *value = s->value;
  if (s->valid) {
    *score = s->score;
    *score_size = pr->p + pr->q;
    *info = datamunge_cmat_ld_of(s->info, pr->p + pr->q, pr->p + pr->q);
  } else {
    *score = NULL;
    *score_size = 0;
    *info = datamunge_cmat_ld_of(NULL, 0, 0);
  }
  return DATAMUNGE_OK;
}

static datamunge_status newton_accept(void* user) {
  problem* pr = (problem*)user;
  const slot t = pr->slots[0];
  pr->slots[0] = pr->slots[1];
  pr->slots[1] = t;
  return DATAMUNGE_OK;
}

/* Largest change across the mean and precision predictors. */
static datamunge_status newton_effect(void* user, const long double* step, size_t count, long double* maximum,
                                      int* separates) {
  const problem* pr = (const problem*)user;
  long double greatest = 0;
  size_t i, j;
  (void)count;
  for (i = 0; i < pr->n; ++i) {
    const long double* xr = pr->x + i * pr->p;
    const long double* zr = pr->z + i * pr->q;
    long double s = 0.0L, t = 0.0L;
    for (j = 0; j < pr->p; ++j) s = s + xr[j] * step[j];
    s = fabsl(s);
    greatest = greatest < s ? s : greatest;
    for (j = 0; j < pr->q; ++j) t = t + zr[j] * step[pr->p + j];
    t = fabsl(t);
    greatest = greatest < t ? t : greatest;
  }
  *maximum = greatest;
  *separates = 0;
  return DATAMUNGE_OK;
}

void datamunge_stats_BetaRegressionResult_clear(datamunge_stats_BetaRegressionResult* r) {
  if (!r) return;
  datamunge_free(r->mean_coefficients);
  datamunge_free(r->precision_coefficients);
  datamunge_free(r->covariance);
  datamunge_free(r->fitted_mean);
  datamunge_free(r->fitted_precision);
  memset(r, 0, sizeof *r);
}

static int all_finite(datamunge_cmat_f64 m) {
  size_t i, j;
  for (i = 0; i < m.rows; ++i)
    for (j = 0; j < m.cols; ++j)
      if (!isfinite(AT(m, i, j))) return 0;
  return 1;
}

datamunge_status datamunge_stats_beta_regression_predict(datamunge_cmat_f64 mean_design,
                                                         datamunge_cmat_f64 precision_design,
                                                         const double* mean_coefficients, size_t p,
                                                         const double* precision_coefficients, size_t q, double* mean,
                                                         double* precision) {
  const size_t n = mean_design.rows;
  size_t i, j;
  int ok = mean_design.cols == p && precision_design.cols == q && precision_design.rows == n &&
           all_finite(mean_design) && all_finite(precision_design);
  for (j = 0; ok && j < p; ++j) ok = isfinite(mean_coefficients[j]);
  for (j = 0; ok && j < q; ++j) ok = isfinite(precision_coefficients[j]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta regression: incompatible prediction inputs");
  for (i = 0; i < n; ++i) {
    long double eta = 0.0L, log_phi = 0.0L, mu, nu;
    double m = 0, ph = 0;
    for (j = 0; j < p; ++j) eta = eta + (long double)AT(mean_design, i, j) * mean_coefficients[j];
    for (j = 0; j < q; ++j) log_phi = log_phi + (long double)AT(precision_design, i, j) * precision_coefficients[j];
    inverse_logit(eta, &mu, &nu);
    DATAMUNGE_TRY(to_double(mu, &m));
    DATAMUNGE_TRY(to_double(expl(log_phi), &ph));
    if (!(m > 0 && m < 1 && ph > 0))
      return datamunge_error(DATAMUNGE_OVERFLOW, "beta regression: predicted parameter rounded to the domain boundary");
    mean[i] = m;
    precision[i] = ph;
  }
  return DATAMUNGE_OK;
}

/* All working buffers of one fit. */
typedef struct workspace {
  long double *x, *z, *xs, *zs, *xu, *xsv, *xv, *zu, *zsv, *zv;
  long double *weights, *logits, *start, *beta, *fitted, *ones, *pint, *pdir, *eye, *inverse;
  long double *s0, *s1;
  response* data;
} workspace;

static void workspace_free(workspace* w) {
  long double** fields[] = {&w->x, &w->z, &w->xs, &w->zs, &w->xu, &w->xsv, &w->xv, &w->zu, &w->zsv, &w->zv,
                            &w->weights, &w->logits, &w->start, &w->beta, &w->fitted, &w->ones, &w->pint,
                            &w->pdir, &w->eye, &w->inverse, &w->s0, &w->s1};
  size_t i;
  for (i = 0; i < sizeof fields / sizeof fields[0]; ++i) datamunge_free(*fields[i]);
  datamunge_free(w->data);
}

static long double* ld_alloc(size_t count) {
  if (count == 0) count = 1;
  if (count > SIZE_MAX / sizeof(long double)) return NULL;
  return (long double*)datamunge_alloc(count * sizeof(long double));
}

datamunge_status datamunge_stats_beta_regression(datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design,
                                                 const double* response_values, size_t n_response,
                                                 const double* weights, size_t n_weights, size_t max_iterations,
                                                 double tolerance, datamunge_stats_BetaRegressionResult* out) {
  const size_t n = mean_design.rows, p = mean_design.cols, q = precision_design.cols;
  const size_t limit = SIZE_MAX;
  size_t i, j, d, kx, kz;
  workspace w;
  datamunge_linalg_SVDInfo xinfo = {0}, zinfo = {0};
  datamunge_stats_NewtonObjective objective;
  datamunge_stats_NewtonFit fit;
  datamunge_stats_BetaRegressionResult result;
  problem pr;
  long double weight_sum = 0.0L, max_error = 0, max_logit = 1, relative_variance = 0, initial_precision, clamped, t;
  int ok, all_positive;
  datamunge_status st = DATAMUNGE_OK;

  ok = !(p == 0 || q == 0 || n < (p < q ? q : p) || precision_design.rows != n || n_response != n ||
         (n_weights != 0 && n_weights != n) || max_iterations == 0 || !(tolerance > 0 && tolerance < 1) ||
         !all_finite(mean_design) || !all_finite(precision_design));
  for (i = 0; ok && i < n_response; ++i) ok = response_values[i] > 0 && response_values[i] < 1;
  for (i = 0; ok && i < n_weights; ++i) ok = weights[i] > 0 && isfinite(weights[i]);
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta regression: invalid design, response, weight or control");
  if (p > limit - q || p + q > limit / (p + q))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "beta regression: coefficient matrix exceeds capacity");
  d = p + q;
  kx = p; /* min(n, p) since n >= p */
  kz = q;
  memset(&w, 0, sizeof w);
  memset(&fit, 0, sizeof fit);
  memset(&result, 0, sizeof result);
  if (n > SIZE_MAX / (d + 2)) return oom();
  w.x = ld_alloc(n * p);
  w.z = ld_alloc(n * q);
  w.xs = ld_alloc(p);
  w.zs = ld_alloc(q);
  w.xu = ld_alloc(n * kx);
  w.xsv = ld_alloc(kx);
  w.xv = ld_alloc(p * kx);
  w.zu = ld_alloc(n * kz);
  w.zsv = ld_alloc(kz);
  w.zv = ld_alloc(q * kz);
  w.weights = ld_alloc(n);
  w.logits = ld_alloc(n);
  w.start = ld_alloc(d);
  w.beta = ld_alloc(d);
  w.fitted = ld_alloc(n);
  w.ones = ld_alloc(n);
  w.pint = ld_alloc(q);
  w.pdir = ld_alloc(n);
  w.s0 = ld_alloc(d + d * d);
  w.s1 = ld_alloc(d + d * d);
  w.data = (response*)datamunge_alloc((n ? n : 1) * sizeof(response));
  if (!w.x || !w.z || !w.xs || !w.zs || !w.xu || !w.xsv || !w.xv || !w.zu || !w.zsv || !w.zv || !w.weights ||
      !w.logits || !w.start || !w.beta || !w.fitted || !w.ones || !w.pint || !w.pdir || !w.s0 || !w.s1 || !w.data) {
    st = oom();
    goto done;
  }
  st = scale_design(mean_design, w.x, w.xs);
  if (st == DATAMUNGE_OK) st = scale_design(precision_design, w.z, w.zs);
  if (st == DATAMUNGE_OK)
    st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(w.x, n, p), 0.0L, 60, datamunge_mat_ld_of(w.xu, n, kx), w.xsv,
                                 datamunge_mat_ld_of(w.xv, p, kx), &xinfo);
  if (st == DATAMUNGE_OK)
    st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(w.z, n, q), 0.0L, 60, datamunge_mat_ld_of(w.zu, n, kz), w.zsv,
                                 datamunge_mat_ld_of(w.zv, q, kz), &zinfo);
  if (st != DATAMUNGE_OK) goto done;
  if (!xinfo.converged || !zinfo.converged || datamunge_linalg_SVDDecomposition_rank_ld(w.xsv, kx, n, p, -1) != p ||
      datamunge_linalg_SVDDecomposition_rank_ld(w.zsv, kz, n, q, -1) != q) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta regression: rank-deficient design");
    goto done;
  }

  for (i = 0; i < n; ++i) w.weights[i] = n_weights ? weights[i] : 1;
  for (i = 0; i < n; ++i) weight_sum = weight_sum + w.weights[i];
  if (!isfinite(weight_sum)) {
    st = datamunge_error(DATAMUNGE_OVERFLOW, "beta regression: weight sum exceeds working range");
    goto done;
  }
  for (i = 0; i < n; ++i) {
    const long double y = response_values[i];
    w.data[i].value = y;
    w.data[i].log_value = logl(y);
    w.data[i].log_complement = log1pl(-y);
    w.logits[i] = w.data[i].log_value - w.data[i].log_complement;
    w.weights[i] /= weight_sum;
  }
  st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(w.xu, n, kx), w.xsv,
                                                  datamunge_cmat_ld_of(w.xv, p, kx), -1,
                                                  datamunge_cvec_ld_of(w.logits, n), datamunge_vec_ld_of(w.start, p));
  if (st == DATAMUNGE_OK)
    st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(w.x, n, p), datamunge_cvec_ld_of(w.start, p),
                                          datamunge_vec_ld_of(w.fitted, n));
  for (i = 0; i < n; ++i) w.ones[i] = 1;
  if (st == DATAMUNGE_OK)
    st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(w.zu, n, kz), w.zsv,
                                                    datamunge_cmat_ld_of(w.zv, q, kz), -1,
                                                    datamunge_cvec_ld_of(w.ones, n), datamunge_vec_ld_of(w.pint, q));
  if (st == DATAMUNGE_OK)
    st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(w.z, n, q), datamunge_cvec_ld_of(w.pint, q),
                                          datamunge_vec_ld_of(w.pdir, n));
  if (st != DATAMUNGE_OK) goto done;
  for (i = 0; i < n; ++i) {
    long double mu, nu, e, l, difference;
    inverse_logit(w.fitted[i], &mu, &nu);
    e = fabsl(w.logits[i] - w.fitted[i]);
    max_error = max_error < e ? e : max_error;
    l = fabsl(w.logits[i]);
    max_logit = max_logit < l ? l : max_logit;
    difference = w.data[i].value - mu;
    relative_variance += w.weights[i] * difference * difference / (mu * nu);
  }
  all_positive = 1;
  for (i = 0; i < n && all_positive; ++i) all_positive = w.pdir[i] > 0;
  if (max_error <= 64 * LDBL_EPSILON * max_logit && all_positive) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta regression: a perfect logit fit with unbounded precision");
    goto done;
  }
  clamped = 1 / relative_variance - 1;
  t = clamped < 1.0L ? 1.0L : clamped;
  initial_precision = logl(10000.0L < t ? 10000.0L : t);
  for (j = 0; j < q; ++j) w.start[p + j] = w.pint[j] * initial_precision;

  pr.x = w.x;
  pr.z = w.z;
  pr.data = w.data;
  pr.weights = w.weights;
  pr.n = n;
  pr.p = p;
  pr.q = q;
  pr.slots[0].score = w.s0;
  pr.slots[0].info = w.s0 + d;
  pr.slots[1].score = w.s1;
  pr.slots[1].info = w.s1 + d;
  objective.evaluate = newton_evaluate;
  objective.accept = newton_accept;
  objective.step_effect = newton_effect;
  objective.user = &pr;
  memcpy(w.beta, w.start, d * sizeof(long double));
  st = datamunge_stats_maximize_likelihood_newton(w.beta, d, max_iterations, tolerance, 0, &objective, &fit);
  if (st != DATAMUNGE_OK) goto done;

  {
    const long double* coefficients = fit.found ? w.beta : w.start;
    long double value;
    if (fit.found)
      value = fit.value;
    else {
      evaluate(&pr, w.start, &pr.slots[0]);
      value = pr.slots[0].value;
    }
    result.mean_coefficients = (double*)datamunge_alloc(p * sizeof(double));
    result.precision_coefficients = (double*)datamunge_alloc(q * sizeof(double));
    result.fitted_mean = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
    result.fitted_precision = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
    if (!result.mean_coefficients || !result.precision_coefficients || !result.fitted_mean ||
        !result.fitted_precision) {
      st = oom();
      goto done;
    }
    result.mean_size = p;
    result.precision_size = q;
    result.n = n;
    st = to_double(weight_sum * value, &result.log_likelihood);
    if (st != DATAMUNGE_OK) goto done;
    result.iterations = fit.found ? fit.iterations : 0;
    if (!fit.found)
      result.status = DATAMUNGE_STATS_BETA_REGRESSION_NUMERICAL_FAILURE;
    else
      switch (fit.status) {
        case DATAMUNGE_STATS_NEWTON_CONVERGED: result.status = DATAMUNGE_STATS_BETA_REGRESSION_CONVERGED; break;
        case DATAMUNGE_STATS_NEWTON_NUMERICAL_FAILURE:
          result.status = DATAMUNGE_STATS_BETA_REGRESSION_NUMERICAL_FAILURE;
          break;
        default: result.status = DATAMUNGE_STATS_BETA_REGRESSION_ITERATION_LIMIT; break;
      }
    for (j = 0; j < p && st == DATAMUNGE_OK; ++j)
      st = to_double(coefficients[j] / w.xs[j], &result.mean_coefficients[j]);
    for (j = 0; j < q && st == DATAMUNGE_OK; ++j)
      st = to_double(coefficients[p + j] / w.zs[j], &result.precision_coefficients[j]);
    if (st != DATAMUNGE_OK) goto done;
    if (result.status == DATAMUNGE_STATS_BETA_REGRESSION_CONVERGED) {
      w.eye = ld_alloc(d * d);
      w.inverse = ld_alloc(d * d);
      result.covariance = (double*)datamunge_alloc(d * d * sizeof(double));
      if (!w.eye || !w.inverse || !result.covariance) {
        st = oom();
        goto done;
      }
      st = datamunge_linalg_dense_set_identity_ld(datamunge_mat_ld_of(w.eye, d, d));
      if (st == DATAMUNGE_OK)
        st = datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(
            datamunge_cmat_ld_of(fit.factor, fit.factor_size, fit.factor_size), fit.factor_ok,
            datamunge_cmat_ld_of(w.eye, d, d), datamunge_mat_ld_of(w.inverse, d, d));
      for (i = 0; i < d && st == DATAMUNGE_OK; ++i)
        for (j = 0; j <= i && st == DATAMUNGE_OK; ++j) {
          const long double si = i < p ? w.xs[i] : w.zs[i - p];
          const long double sj = j < p ? w.xs[j] : w.zs[j - p];
          double v = 0;
          st = to_double(w.inverse[i * d + j] / si / sj / weight_sum, &v);
          result.covariance[i * d + j] = result.covariance[j * d + i] = v;
        }
      if (st != DATAMUNGE_OK) goto done;
      result.covariance_size = d;
    }
    st = datamunge_stats_beta_regression_predict(mean_design, precision_design, result.mean_coefficients, p,
                                                 result.precision_coefficients, q, result.fitted_mean,
                                                 result.fitted_precision);
    if (st != DATAMUNGE_OK) goto done;
    *out = result;
    memset(&result, 0, sizeof result);
  }
done:
  datamunge_stats_BetaRegressionResult_clear(&result);
  datamunge_stats_NewtonFit_clear(&fit);
  workspace_free(&w);
  return st;
}
