/** @file meta_analysis.c
 *  @brief Inverse-variance pooling, heterogeneity statistics, tau^2 estimators, meta-regression with
 *         influence diagnostics, and small-study tests (C port of the former meta_analysis.cpp).
 */
#include <datamunge/stats/meta_analysis.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Allocation-failure status. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Zeroed array of a * b doubles (NULL on overflow or failure). */
static double* dalloc(size_t a, size_t b) {
  if (b > SIZE_MAX / sizeof(double)) return NULL;
  return (double*)datamunge_calloc(a, b * sizeof(double));
}

/** @brief Element (i, j) of a read-only view. */
static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

/** @brief A k x 1 view of ones backed by one shared element. */
static datamunge_cmat_f64 ones(size_t k) {
  static const double one = 1.0;
  datamunge_cmat_f64 v;
  v.data = &one;
  v.rows = k;
  v.cols = 1;
  v.row_stride = 0;
  v.col_stride = 0;
  return v;
}

/** @brief std::max(0.0, v). */
static double max0(double v) { return 0.0 < v ? v : 0.0; }

/** @brief Standard normal distribution function. */
static datamunge_status ncdf(double x, double* out) { return datamunge_random_normal_cdf(x, 0.0, 1.0, out); }

/** @brief Standard normal quantile. */
static datamunge_status nquant(double p, double* out) { return datamunge_random_normal_quantile(p, 0.0, 1.0, out); }

/** @brief Two-sided p-value 2 (1 - F(|st|)) from the normal (df NaN) or t distribution. */
static datamunge_status two_sided(double st, double df, double* out) {
  double c = 0;
  if (isnan(df))
    DATAMUNGE_TRY(ncdf(fabs(st), &c));
  else
    DATAMUNGE_TRY(datamunge_random_student_t_cdf(fabs(st), df, &c));
  *out = 2 * (1 - c);
  return DATAMUNGE_OK;
}

/** @brief Validates study effects and variances. */
static datamunge_status check_studies(const double* y, size_t ny, const double* v, size_t nv, double confidence,
                                      const char* what) {
  if (ny == 0 || ny != nv)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need equal-length, nonempty effects and variances", what);
  for (size_t i = 0; i < ny; ++i)
    if (!isfinite(y[i]) || !(v[i] > 0) || !isfinite(v[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: effects must be finite and variances positive", what);
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: confidence must be in (0, 1)", what);
  return DATAMUNGE_OK;
}

/** @brief Cochran's Q and the derived heterogeneity statistics. */
static datamunge_status heterogeneity(const double* y, const double* v, size_t k, datamunge_stats_MetaAnalysis* out) {
  double sw = 0, swy = 0;
  for (size_t i = 0; i < k; ++i) sw += 1 / v[i], swy += y[i] / v[i];
  const double ce = swy / sw;
  double q = 0;
  for (size_t i = 0; i < k; ++i) q += (y[i] - ce) * (y[i] - ce) / v[i];
  const double df = (double)k - 1;
  out->q = q;
  out->q_df = df;
  if (df > 0)
    DATAMUNGE_TRY(datamunge_random_chi_squared_survival(q, df, &out->q_p_value));
  else
    out->q_p_value = NAN;
  out->i2 = df > 0 && q > 0 ? 100 * max0((q - df) / q) : (df > 0 ? 0.0 : NAN);
  out->h2 = df > 0 ? q / df : NAN;
  return DATAMUNGE_OK;
}

/** @brief Default-initialised result (as the C++ MetaAnalysis{}). */
static void meta_init(datamunge_stats_MetaAnalysis* m) {
  memset(m, 0, sizeof *m);
  m->df = NAN;
  m->variance_scale = 1.0;
  m->converged = 1;
}

void datamunge_stats_MetaAnalysis_clear(datamunge_stats_MetaAnalysis* m) {
  if (!m) return;
  datamunge_free(m->weights);
  memset(m, 0, sizeof *m);
}

datamunge_status datamunge_stats_common_effect_meta(const double* effects, size_t n_effects, const double* variances,
                                                    size_t n_variances, double confidence,
                                                    datamunge_stats_MetaAnalysis* out) {
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, confidence, "common_effect_meta"));
  datamunge_stats_MetaAnalysis m;
  meta_init(&m);
  m.k = n_effects;
  double sw = 0, swy = 0;
  for (size_t i = 0; i < m.k; ++i) sw += 1 / variances[i], swy += effects[i] / variances[i];
  m.estimate = swy / sw;
  m.standard_error = 1 / sqrt(sw);
  m.statistic = m.estimate / m.standard_error;
  datamunge_status st = two_sided(m.statistic, NAN, &m.p_value);
  if (st != DATAMUNGE_OK) return st;
  double z = 0;
  DATAMUNGE_TRY(nquant(0.5 + confidence / 2, &z));
  m.lower = m.estimate - z * m.standard_error;
  m.upper = m.estimate + z * m.standard_error;
  m.weights = dalloc(m.k, 1);
  if (!m.weights) return no_memory();
  for (size_t i = 0; i < m.k; ++i) m.weights[i] = 1 / variances[i] / sw;
  st = heterogeneity(effects, variances, m.k, &m);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_MetaAnalysis_clear(&m);
    return st;
  }
  m.tau2 = m.tau = 0;
  m.tau2_lower = m.tau2_upper = NAN;
  m.prediction_lower = m.lower;
  m.prediction_upper = m.upper;
  *out = m;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------------------------------ */
/* Weighted fits                                                                               */

/** @brief Weighted least-squares quantities of the mixed-effects model at a given tau2. */
typedef struct WeightedFit {
  size_t k;           /**< Studies. */
  size_t q;           /**< Design columns. */
  double* beta;       /**< q coefficients. */
  double* covariance; /**< q x q (X'WX)^{-1}. */
  double* p;          /**< k x k P = W - W X (X'WX)^{-1} X' W. */
  double* py;         /**< P y. */
  double ypy;         /**< y' P y. */
  double ypppy;       /**< y' P P y. */
  double trace_p;     /**< tr(P). */
  double trace_pp;    /**< tr(P P). */
  double trace_w;     /**< tr(W). */
  double trace_ww;    /**< tr(W W). */
  double log_det_xwx; /**< log det(X'WX). */
  double sum_log_var; /**< sum log(v_i + tau2). */
} WeightedFit;

/** @brief Releases a weighted fit. */
static void wfit_free(WeightedFit* f) {
  datamunge_free(f->beta);
  datamunge_free(f->covariance);
  datamunge_free(f->p);
  datamunge_free(f->py);
  memset(f, 0, sizeof *f);
}

/** @brief Computes the weighted fit at tau2 (INVALID_ARGUMENT if X'WX is singular). */
static datamunge_status weighted_fit(const double* y, const double* v, size_t k, datamunge_cmat_f64 x, double tau2,
                                     WeightedFit* f) {
  const size_t q = x.cols;
  memset(f, 0, sizeof *f);
  f->k = k;
  f->q = q;
  datamunge_status st = DATAMUNGE_OK;
  double* w = dalloc(k, 1);
  double* a = dalloc(q, q);
  double* b = dalloc(q, 1);
  double* L = dalloc(q, q);
  double* e = dalloc(q, 1);
  double* col = dalloc(q, 1);
  double* wx = dalloc(k, q);
  double* wxc = dalloc(k, q);
  f->beta = dalloc(q, 1);
  f->covariance = dalloc(q, q);
  f->p = dalloc(k, k);
  f->py = dalloc(k, 1);
  if (!w || !a || !b || !L || !e || !col || !wx || !wxc || !f->beta || !f->covariance || !f->p || !f->py) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < k; ++i) {
    w[i] = 1 / (v[i] + tau2);
    f->trace_w += w[i], f->trace_ww += w[i] * w[i], f->sum_log_var += log(v[i] + tau2);
  }
  for (size_t i = 0; i < k; ++i)
    for (size_t r = 0; r < q; ++r) {
      b[r] += at(x, i, r) * w[i] * y[i];
      for (size_t c = 0; c < q; ++c) a[r * q + c] += at(x, i, r) * w[i] * at(x, i, c);
    }
  {
    int ok = 0;
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, q, q), datamunge_mat_f64_of(L, q, q), &ok);
    if (st != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "meta-analysis: the weighted design matrix is singular");
      goto done;
    }
  }
  const datamunge_cmat_f64 Lv = datamunge_cmat_f64_of(L, q, q);
  st = datamunge_linalg_CholeskyDecomposition_solve_f64(Lv, 1, datamunge_cvec_f64_of(b, q),
                                                        datamunge_vec_f64_of(f->beta, q));
  if (st != DATAMUNGE_OK) goto done;
  for (size_t c = 0; c < q; ++c) {
    for (size_t r = 0; r < q; ++r) e[r] = 0.0;
    e[c] = 1;
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(Lv, 1, datamunge_cvec_f64_of(e, q),
                                                          datamunge_vec_f64_of(col, q));
    if (st != DATAMUNGE_OK) goto done;
    for (size_t r = 0; r < q; ++r) f->covariance[r * q + c] = col[r];
  }
  for (size_t r = 0; r < q; ++r) f->log_det_xwx += 2 * log(L[r * q + r]);
  for (size_t i = 0; i < k; ++i)
    for (size_t r = 0; r < q; ++r) wx[i * q + r] = w[i] * at(x, i, r);
  for (size_t i = 0; i < k; ++i)
    for (size_t c = 0; c < q; ++c)
      for (size_t r = 0; r < q; ++r) wxc[i * q + c] += wx[i * q + r] * f->covariance[r * q + c];
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j) {
      double s = 0;
      for (size_t c = 0; c < q; ++c) s += wxc[i * q + c] * wx[j * q + c];
      f->p[i * k + j] = (i == j ? w[i] : 0.0) - s;
    }
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j) f->py[i] += f->p[i * k + j] * y[j];
  for (size_t i = 0; i < k; ++i) {
    f->ypy += y[i] * f->py[i];
    f->ypppy += f->py[i] * f->py[i];
    f->trace_p += f->p[i * k + i];
    for (size_t j = 0; j < k; ++j) f->trace_pp += f->p[i * k + j] * f->p[j * k + i];
  }
done:
  datamunge_free(w);
  datamunge_free(a);
  datamunge_free(b);
  datamunge_free(L);
  datamunge_free(e);
  datamunge_free(col);
  datamunge_free(wx);
  datamunge_free(wxc);
  if (st != DATAMUNGE_OK) wfit_free(f);
  return st;
}

/** @brief y' P(tau2) y. */
static datamunge_status generalised_q(const double* y, const double* v, size_t k, datamunge_cmat_f64 x, double tau2,
                                      double* out) {
  WeightedFit f;
  DATAMUNGE_TRY(weighted_fit(y, v, k, x, tau2, &f));
  *out = f.ypy;
  wfit_free(&f);
  return DATAMUNGE_OK;
}

/** @brief Solves Q(tau2) = target for tau2 >= 0 by bisection (0 if Q(0) <= target). */
static datamunge_status solve_generalised_q(const double* y, const double* v, size_t k, datamunge_cmat_f64 x,
                                            double target, double tolerance, size_t max_iterations,
                                            size_t* iterations, double* out) {
  *iterations = 0;
  double g = 0;
  DATAMUNGE_TRY(generalised_q(y, v, k, x, 0.0, &g));
  if (g <= target) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  double lo = 0, hi = 1;
  for (size_t i = 0; i < k; ++i) hi = hi < 10 * v[i] ? 10 * v[i] : hi;
  for (;;) {
    DATAMUNGE_TRY(generalised_q(y, v, k, x, hi, &g));
    if (!(g > target)) break;
    hi *= 4;
  }
  for (; *iterations < max_iterations && hi - lo > tolerance * (1e-8 < hi ? hi : 1e-8); ++*iterations) {
    const double mid = (lo + hi) / 2;
    DATAMUNGE_TRY(generalised_q(y, v, k, x, mid, &g));
    if (g > target)
      lo = mid;
    else
      hi = mid;
  }
  *out = (lo + hi) / 2;
  return DATAMUNGE_OK;
}

/** @brief Restricted (or ordinary) log-likelihood at the fit, up to a constant. */
static double model_log_likelihood(const WeightedFit* f, int restricted) {
  return -0.5 * (f->sum_log_var + f->ypy + (restricted ? f->log_det_xwx : 0.0));
}

/** @brief Estimated tau2 and iteration diagnostics. */
typedef struct TauFit {
  double tau2;       /**< The estimate. */
  size_t iterations; /**< Iterations used. */
  int converged;     /**< Whether the iteration converged. */
} TauFit;

/** @brief Estimates tau2 for the model y = X beta + u + e. */
static datamunge_status estimate_tau2(const double* y, const double* v, size_t k, datamunge_cmat_f64 x,
                                      const datamunge_stats_RandomEffectsOptions* options, TauFit* out) {
  const double df = (double)k - (double)x.cols;
  WeightedFit f0;
  DATAMUNGE_TRY(weighted_fit(y, v, k, x, 0.0, &f0));
  out->tau2 = 0;
  out->iterations = 0;
  out->converged = 1;
  const double dl = max0((f0.ypy - df) / f0.trace_p);
  wfit_free(&f0);
  switch (options->estimator) {
    case DATAMUNGE_STATS_TAU_DERSIMONIAN_LAIRD:
      out->tau2 = dl;
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_TAU_PAULE_MANDEL:
      DATAMUNGE_TRY(solve_generalised_q(y, v, k, x, df, options->tolerance, options->max_iterations, &out->iterations,
                                        &out->tau2));
      out->converged = out->iterations < options->max_iterations;
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_TAU_REML:
    case DATAMUNGE_STATS_TAU_ML: {
      const int reml = options->estimator == DATAMUNGE_STATS_TAU_REML;
      double tau2 = dl;
      out->converged = 0;
      for (out->iterations = 1; out->iterations <= options->max_iterations; ++out->iterations) {
        WeightedFit f;
        DATAMUNGE_TRY(weighted_fit(y, v, k, x, tau2, &f));
        const double step = reml ? (f.ypppy - f.trace_p) / f.trace_pp : (f.ypppy - f.trace_w) / f.trace_ww;
        double next = max0(tau2 + step);
        const double base = model_log_likelihood(&f, reml);
        wfit_free(&f);
        for (int h = 0; h < 50; ++h) {
          WeightedFit fn;
          DATAMUNGE_TRY(weighted_fit(y, v, k, x, next, &fn));
          const double ll = model_log_likelihood(&fn, reml);
          wfit_free(&fn);
          if (!(ll < base - 1e-12)) break;
          next = max0(tau2 + (next - tau2) / 2);
        }
        const double change = fabs(next - tau2);
        tau2 = next;
        if (change <= options->tolerance * (1.0 < tau2 ? tau2 : 1.0)) {
          out->converged = 1;
          break;
        }
      }
      if (options->max_iterations < out->iterations) out->iterations = options->max_iterations;
      out->tau2 = tau2;
      return DATAMUNGE_OK;
    }
    default:
      return DATAMUNGE_OK;
  }
}

datamunge_stats_RandomEffectsOptions datamunge_stats_RandomEffectsOptions_default(void) {
  datamunge_stats_RandomEffectsOptions o;
  o.estimator = DATAMUNGE_STATS_TAU_REML;
  o.confidence = 0.95;
  o.inference = DATAMUNGE_STATS_META_WALD;
  o.t_prediction = 0;
  o.max_iterations = 1000;
  o.tolerance = 1e-12;
  return o;
}

datamunge_status datamunge_stats_random_effects_meta(const double* effects, size_t n_effects, const double* variances,
                                                     size_t n_variances,
                                                     const datamunge_stats_RandomEffectsOptions* options,
                                                     datamunge_stats_MetaAnalysis* out) {
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, options->confidence, "random_effects_meta"));
  const size_t k = n_effects;
  if (k < 2 || (options->t_prediction && k < 3))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "random_effects_meta: need at least two studies (three for a t prediction interval)");
  const datamunge_cmat_f64 x = ones(k);
  TauFit tf;
  DATAMUNGE_TRY(estimate_tau2(effects, variances, k, x, options, &tf));
  datamunge_stats_MetaAnalysis m;
  meta_init(&m);
  m.k = k;
  DATAMUNGE_TRY(heterogeneity(effects, variances, k, &m));
  m.tau2 = tf.tau2;
  m.tau = sqrt(tf.tau2);
  m.iterations = tf.iterations;
  m.converged = tf.converged;
  WeightedFit f;
  DATAMUNGE_TRY(weighted_fit(effects, variances, k, x, tf.tau2, &f));
  datamunge_status st = DATAMUNGE_OK;
  m.estimate = f.beta[0];
  double z = 0;
  st = nquant(0.5 + options->confidence / 2, &z);
  if (st != DATAMUNGE_OK) goto fail;
  double crit_mean = z;
  if (options->inference != DATAMUNGE_STATS_META_WALD) {
    m.df = (double)k - 1;
    m.variance_scale = f.ypy / m.df;
    if (options->inference == DATAMUNGE_STATS_META_HARTUNG_KNAPP_TRUNCATED)
      m.variance_scale = 1.0 < m.variance_scale ? m.variance_scale : 1.0;
    st = datamunge_random_student_t_quantile(0.5 + options->confidence / 2, m.df, &crit_mean);
    if (st != DATAMUNGE_OK) goto fail;
  }
  m.standard_error = sqrt(m.variance_scale * f.covariance[0]);
  m.statistic = m.estimate / m.standard_error;
  st = two_sided(m.statistic, m.df, &m.p_value);
  if (st != DATAMUNGE_OK) goto fail;
  m.lower = m.estimate - crit_mean * m.standard_error;
  m.upper = m.estimate + crit_mean * m.standard_error;
  wfit_free(&f);
  {
    double sw = 0;
    for (size_t i = 0; i < k; ++i) sw += 1 / (variances[i] + tf.tau2);
    m.weights = dalloc(k, 1);
    if (!m.weights) return no_memory();
    for (size_t i = 0; i < k; ++i) m.weights[i] = 1 / (variances[i] + tf.tau2) / sw;
  }
  st = weighted_fit(effects, variances, k, x, 0.0, &f);
  if (st != DATAMUNGE_OK) goto fail_weights;
  {
    const double s2 = ((double)k - 1) / f.trace_p;
    wfit_free(&f);
    m.i2 = 100 * tf.tau2 / (tf.tau2 + s2);
    m.h2 = (tf.tau2 + s2) / s2;
  }
  {
    double crit = crit_mean;
    if (options->t_prediction) {
      st = datamunge_random_student_t_quantile(0.5 + options->confidence / 2, (double)k - 2, &crit);
      if (st != DATAMUNGE_OK) goto fail_weights;
    }
    const double half = crit * sqrt(m.standard_error * m.standard_error + tf.tau2);
    m.prediction_lower = m.estimate - half;
    m.prediction_upper = m.estimate + half;
  }
  {
    const double df = (double)k - 1, alpha = 1 - options->confidence;
    size_t it = 0;
    double target = 0;
    st = datamunge_random_chi_squared_quantile(1 - alpha / 2, df, &target);
    if (st == DATAMUNGE_OK) st = solve_generalised_q(effects, variances, k, x, target, 1e-12, 2000, &it, &m.tau2_lower);
    if (st == DATAMUNGE_OK) st = datamunge_random_chi_squared_quantile(alpha / 2, df, &target);
    if (st == DATAMUNGE_OK) st = solve_generalised_q(effects, variances, k, x, target, 1e-12, 2000, &it, &m.tau2_upper);
    if (st != DATAMUNGE_OK) goto fail_weights;
  }
  *out = m;
  return DATAMUNGE_OK;
fail:
  wfit_free(&f);
  return st;
fail_weights:
  datamunge_stats_MetaAnalysis_clear(&m);
  return st;
}

/* ------------------------------------------------------------------------------------------ */
/* Meta-regression                                                                             */

/** @brief Releases the influence arrays. */
static void influence_clear(datamunge_stats_MetaInfluence* inf) {
  datamunge_free(inf->hat);
  datamunge_free(inf->weight);
  datamunge_free(inf->standardized_residuals);
  datamunge_free(inf->studentized_residuals);
  datamunge_free(inf->dffits);
  datamunge_free(inf->cooks_distance);
  datamunge_free(inf->covariance_ratio);
  datamunge_free(inf->tau2_deleted);
  datamunge_free(inf->qe_deleted);
  datamunge_free(inf->dfbetas);
  datamunge_free(inf->influential);
  memset(inf, 0, sizeof *inf);
}

void datamunge_stats_MetaRegression_clear(datamunge_stats_MetaRegression* r) {
  if (!r) return;
  datamunge_free(r->coefficients);
  datamunge_free(r->standard_errors);
  datamunge_free(r->statistics);
  datamunge_free(r->p_values);
  datamunge_free(r->lower);
  datamunge_free(r->upper);
  datamunge_free(r->covariance);
  datamunge_free(r->fitted);
  datamunge_free(r->residuals);
  datamunge_free(r->weights);
  influence_clear(&r->influence);
  memset(r, 0, sizeof *r);
}

datamunge_stats_MetaRegressionOptions datamunge_stats_MetaRegressionOptions_default(void) {
  datamunge_stats_MetaRegressionOptions o;
  o.model = datamunge_stats_RandomEffectsOptions_default();
  o.influence = 0;
  return o;
}

/** @brief Core fit of a meta-regression on a full design matrix (no influence diagnostics). */
static datamunge_status fit_meta_regression(const double* y, const double* v, size_t k, datamunge_cmat_f64 x,
                                            const datamunge_stats_RandomEffectsOptions* options, double r2_reference,
                                            datamunge_stats_MetaRegression* r) {
  const size_t p = x.cols;
  memset(r, 0, sizeof *r);
  r->df = NAN;
  r->variance_scale = 1.0;
  r->converged = 1;
  r->k = k;
  r->p = p;
  datamunge_status st = DATAMUNGE_OK;
  WeightedFit f, f0;
  memset(&f, 0, sizeof f);
  memset(&f0, 0, sizeof f0);
  double* sub = NULL;
  double* subL = NULL;
  double* b = NULL;
  double* sol = NULL;
  TauFit tf;
  st = estimate_tau2(y, v, k, x, options, &tf);
  if (st != DATAMUNGE_OK) goto done;
  r->tau2 = tf.tau2;
  r->iterations = tf.iterations;
  r->converged = tf.converged;
  st = weighted_fit(y, v, k, x, tf.tau2, &f);
  if (st != DATAMUNGE_OK) goto done;
  st = weighted_fit(y, v, k, x, 0.0, &f0);
  if (st != DATAMUNGE_OK) goto done;
  const double resid_df = (double)(k - p);
  r->qe = f0.ypy;
  r->qe_df = resid_df;
  st = datamunge_random_chi_squared_survival(r->qe, resid_df, &r->qe_p_value);
  if (st != DATAMUNGE_OK) goto done;
  const double s2 = resid_df / f0.trace_p;
  r->i2 = 100 * r->tau2 / (r->tau2 + s2);
  r->h2 = (r->tau2 + s2) / s2;
  double crit = 0;
  st = nquant(0.5 + options->confidence / 2, &crit);
  if (st != DATAMUNGE_OK) goto done;
  if (options->inference != DATAMUNGE_STATS_META_WALD) {
    r->df = resid_df;
    r->variance_scale = f.ypy / resid_df;
    if (options->inference == DATAMUNGE_STATS_META_HARTUNG_KNAPP_TRUNCATED)
      r->variance_scale = 1.0 < r->variance_scale ? r->variance_scale : 1.0;
    st = datamunge_random_student_t_quantile(0.5 + options->confidence / 2, r->df, &crit);
    if (st != DATAMUNGE_OK) goto done;
  }
  r->covariance = dalloc(p, p);
  r->coefficients = dalloc(p, 1);
  r->standard_errors = dalloc(p, 1);
  r->statistics = dalloc(p, 1);
  r->p_values = dalloc(p, 1);
  r->lower = dalloc(p, 1);
  r->upper = dalloc(p, 1);
  r->fitted = dalloc(k, 1);
  r->residuals = dalloc(k, 1);
  r->weights = dalloc(k, 1);
  if (!r->covariance || !r->coefficients || !r->standard_errors || !r->statistics || !r->p_values || !r->lower ||
      !r->upper || !r->fitted || !r->residuals || !r->weights) {
    st = no_memory();
    goto done;
  }
  for (size_t a = 0; a < p; ++a)
    for (size_t c = 0; c < p; ++c) r->covariance[a * p + c] = r->variance_scale * f.covariance[a * p + c];
  for (size_t j = 0; j < p; ++j) r->coefficients[j] = f.beta[j];
  for (size_t j = 0; j < p; ++j) {
    const double se = sqrt(r->covariance[j * p + j]), sv = f.beta[j] / se;
    r->standard_errors[j] = se;
    r->statistics[j] = sv;
    st = two_sided(sv, r->df, &r->p_values[j]);
    if (st != DATAMUNGE_OK) goto done;
    r->lower[j] = f.beta[j] - crit * se;
    r->upper[j] = f.beta[j] + crit * se;
  }
  {
    const size_t m = p - 1;
    r->qm_df = (double)m;
    if (m > 0) {
      sub = dalloc(m, m);
      subL = dalloc(m, m);
      b = dalloc(m, 1);
      sol = dalloc(m, 1);
      if (!sub || !subL || !b || !sol) {
        st = no_memory();
        goto done;
      }
      for (size_t a = 0; a < m; ++a) {
        b[a] = f.beta[a + 1];
        for (size_t c = 0; c < m; ++c) sub[a * m + c] = r->covariance[(a + 1) * p + (c + 1)];
      }
      int ok = 0;
      st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(sub, m, m), datamunge_mat_f64_of(subL, m, m), &ok);
      if (st == DATAMUNGE_OK)
        st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(subL, m, m), ok,
                                                              datamunge_cvec_f64_of(b, m), datamunge_vec_f64_of(sol, m));
      if (st != DATAMUNGE_OK) goto done;
      double qm = 0;
      for (size_t a = 0; a < m; ++a) qm += b[a] * sol[a];
      if (isnan(r->df)) {
        r->qm = qm;
        st = datamunge_random_chi_squared_survival(qm, r->qm_df, &r->qm_p_value);
      } else {
        r->qm = qm / r->qm_df;
        double c = 0;
        st = datamunge_random_f_cdf(r->qm, r->qm_df, r->df, &c);
        r->qm_p_value = 1 - c;
      }
      if (st != DATAMUNGE_OK) goto done;
    }
  }
  {
    double sw = 0;
    for (size_t i = 0; i < k; ++i) sw += 1 / (v[i] + tf.tau2);
    for (size_t i = 0; i < k; ++i) {
      double fit = 0;
      for (size_t j = 0; j < p; ++j) fit += at(x, i, j) * f.beta[j];
      r->fitted[i] = fit;
      r->residuals[i] = y[i] - fit;
      r->weights[i] = 1 / (v[i] + tf.tau2) / sw;
    }
  }
  {
    const double alpha = 1 - options->confidence;
    size_t it = 0;
    double target = 0;
    st = datamunge_random_chi_squared_quantile(1 - alpha / 2, resid_df, &target);
    if (st == DATAMUNGE_OK) st = solve_generalised_q(y, v, k, x, target, 1e-12, 2000, &it, &r->tau2_lower);
    if (st == DATAMUNGE_OK) st = datamunge_random_chi_squared_quantile(alpha / 2, resid_df, &target);
    if (st == DATAMUNGE_OK) st = solve_generalised_q(y, v, k, x, target, 1e-12, 2000, &it, &r->tau2_upper);
    if (st != DATAMUNGE_OK) goto done;
  }
  if (isnan(r2_reference)) {
    r->r2 = NAN;
  } else if (r2_reference > 0) {
    const double val = 100 * (r2_reference - r->tau2) / r2_reference;
    const double t = val < 0.0 ? 0.0 : val;
    r->r2 = 100.0 < t ? 100.0 : t;
  } else {
    r->r2 = 0.0;
  }
done:
  wfit_free(&f);
  wfit_free(&f0);
  datamunge_free(sub);
  datamunge_free(subL);
  datamunge_free(b);
  datamunge_free(sol);
  if (st != DATAMUNGE_OK) datamunge_stats_MetaRegression_clear(r);
  return st;
}

/** @brief Log-determinant from a Cholesky factor of the p x p matrix @p a (partial when not SPD). */
static datamunge_status log_det_spd(const double* a, size_t p, double* out) {
  double* L = dalloc(p, p);
  if (!L) return no_memory();
  int ok = 0;
  const datamunge_status st =
      datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, p, p), datamunge_mat_f64_of(L, p, p), &ok);
  double s = 0;
  for (size_t i = 0; i < p; ++i) s += 2 * log(L[i * p + i]);
  datamunge_free(L);
  *out = s;
  return st;
}

/** @brief out = a v for a p x p matrix (out must not alias v). */
static void apply(const double* a, size_t p, const double* v, double* out) {
  for (size_t i = 0; i < p; ++i) {
    out[i] = 0.0;
    for (size_t j = 0; j < p; ++j) out[i] += a[i * p + j] * v[j];
  }
}

/** @brief out = T C T' (out must not alias c). */
static void transform(const double* c, const double* tr, size_t p, double* out) {
  for (size_t i = 0; i < p * p; ++i) out[i] = 0.0;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < p; ++j)
      for (size_t a = 0; a < p; ++a)
        for (size_t b = 0; b < p; ++b) out[i * p + j] += tr[i * p + a] * c[a * p + b] * tr[j * p + b];
}

/** @brief Maps coefficients to the original moderator scale and recomputes the coefficient table. */
static datamunge_status map_coefficients(datamunge_stats_MetaRegression* r, const double* tr, double confidence) {
  const size_t p = r->p;
  double* beta = dalloc(p, 1);
  double* cov = dalloc(p, p);
  if (!beta || !cov) {
    datamunge_free(beta);
    datamunge_free(cov);
    return no_memory();
  }
  apply(tr, p, r->coefficients, beta);
  memcpy(r->coefficients, beta, p * sizeof(double));
  transform(r->covariance, tr, p, cov);
  memcpy(r->covariance, cov, p * p * sizeof(double));
  datamunge_free(beta);
  datamunge_free(cov);
  double crit = 0;
  if (isnan(r->df))
    DATAMUNGE_TRY(nquant(0.5 + confidence / 2, &crit));
  else
    DATAMUNGE_TRY(datamunge_random_student_t_quantile(0.5 + confidence / 2, r->df, &crit));
  for (size_t j = 0; j < p; ++j) {
    const double se = sqrt(r->covariance[j * p + j]), sv = r->coefficients[j] / se;
    r->standard_errors[j] = se;
    r->statistics[j] = sv;
    DATAMUNGE_TRY(two_sided(sv, r->df, &r->p_values[j]));
    r->lower[j] = r->coefficients[j] - crit * se;
    r->upper[j] = r->coefficients[j] + crit * se;
  }
  return DATAMUNGE_OK;
}

/** @brief Fills the standardised design rows (intercept, then (x - centre) / scale). */
static void design(datamunge_cmat_f64 moderators, const double* centre, const double* scale, size_t m,
                   const size_t* rows, size_t n, double* x) {
  const size_t p = m + 1;
  for (size_t a = 0; a < n; ++a) {
    x[a * p] = 1.0;
    for (size_t j = 0; j < m; ++j) x[a * p + j + 1] = (at(moderators, rows[a], j) - centre[j]) / scale[j];
  }
}

/** @brief Leave-one-out influence diagnostics of the fitted (mapped) regression @p r. */
static datamunge_status influence(const double* effects, const double* variances, size_t k, datamunge_cmat_f64 mods,
                                  const double* centre, const double* scale, const double* x, const double* tr,
                                  const double* cov_std, const double* beta_std,
                                  const datamunge_stats_RandomEffectsOptions* model, datamunge_stats_MetaRegression* r) {
  const size_t p = r->p, m = p - 1;
  datamunge_stats_MetaInfluence* inf = &r->influence;
  const datamunge_cmat_f64 xv = datamunge_cmat_f64_of(x, k, p);
  datamunge_status st = DATAMUNGE_OK;
  WeightedFit f;
  memset(&f, 0, sizeof f);
  double* h = dalloc(k, k);
  size_t* rows = (size_t*)datamunge_calloc(k, sizeof(size_t));
  double* yy = dalloc(k, 1);
  double* vv = dalloc(k, 1);
  double* xd = dalloc(k, p);
  double* diff_std = dalloc(p, 1);
  double* sol = dalloc(p, 1);
  double* covL = dalloc(p, p);
  double* vdel = dalloc(p, p);
  double* diff = dalloc(p, 1);
  inf->count = k;
  inf->p = p;
  inf->hat = dalloc(k, 1);
  inf->weight = dalloc(k, 1);
  inf->standardized_residuals = dalloc(k, 1);
  inf->studentized_residuals = dalloc(k, 1);
  inf->dffits = dalloc(k, 1);
  inf->cooks_distance = dalloc(k, 1);
  inf->covariance_ratio = dalloc(k, 1);
  inf->tau2_deleted = dalloc(k, 1);
  inf->qe_deleted = dalloc(k, 1);
  inf->dfbetas = dalloc(k, p);
  inf->influential = (unsigned char*)datamunge_calloc(k, 1);
  if (!h || !rows || !yy || !vv || !xd || !diff_std || !sol || !covL || !vdel || !diff || !inf->hat || !inf->weight ||
      !inf->standardized_residuals || !inf->studentized_residuals || !inf->dffits || !inf->cooks_distance ||
      !inf->covariance_ratio || !inf->tau2_deleted || !inf->qe_deleted || !inf->dfbetas || !inf->influential) {
    st = no_memory();
    goto done;
  }
  st = weighted_fit(effects, variances, k, xv, r->tau2, &f);
  if (st != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j) {
      double s = 0;
      for (size_t a = 0; a < p; ++a)
        for (size_t b = 0; b < p; ++b) s += x[i * p + a] * f.covariance[a * p + b] * x[j * p + b];
      h[i * k + j] = s / (variances[j] + r->tau2);
    }
  for (size_t i = 0; i < k; ++i) {
    inf->hat[i] = h[i * k + i];
    inf->weight[i] = 100 * r->weights[i];
    double var = 0;
    for (size_t j = 0; j < k; ++j) {
      const double a = (i == j ? 1.0 : 0.0) - h[i * k + j];
      var += a * a * (variances[j] + r->tau2);
    }
    inf->standardized_residuals[i] = r->residuals[i] / sqrt(var);
  }
  double logdet_full = 0;
  st = log_det_spd(cov_std, p, &logdet_full);
  if (st != DATAMUNGE_OK) goto done;
  {
    const double pd = (double)p, kd = (double)k;
    for (size_t i = 0; i < k; ++i) {
      size_t n = 0;
      for (size_t j = 0; j < k; ++j)
        if (j != i) rows[n] = j, yy[n] = effects[j], vv[n] = variances[j], ++n;
      design(mods, centre, scale, m, rows, n, xd);
      datamunge_stats_MetaRegression d;
      st = fit_meta_regression(yy, vv, n, datamunge_cmat_f64_of(xd, n, p), model, NAN, &d);
      if (st != DATAMUNGE_OK) goto done;
      inf->tau2_deleted[i] = d.tau2;
      inf->qe_deleted[i] = d.qe;
      double pred = 0, pvar = 0;
      for (size_t a = 0; a < p; ++a) {
        pred += x[i * p + a] * d.coefficients[a];
        for (size_t b = 0; b < p; ++b) pvar += x[i * p + a] * d.covariance[a * p + b] * x[i * p + b];
      }
      inf->studentized_residuals[i] = (effects[i] - pred) / sqrt(variances[i] + d.tau2 + pvar);
      inf->dffits[i] = (r->fitted[i] - pred) / sqrt(inf->hat[i] * (d.tau2 + variances[i]));
      for (size_t a = 0; a < p; ++a) diff_std[a] = beta_std[a] - d.coefficients[a];
      {
        int ok = 0;
        for (size_t a = 0; a < p * p; ++a) covL[a] = 0.0;
        st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(cov_std, p, p), datamunge_mat_f64_of(covL, p, p), &ok);
        if (st == DATAMUNGE_OK)
          st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(covL, p, p), ok,
                                                                datamunge_cvec_f64_of(diff_std, p),
                                                                datamunge_vec_f64_of(sol, p));
        if (st != DATAMUNGE_OK) {
          datamunge_stats_MetaRegression_clear(&d);
          goto done;
        }
      }
      double cook = 0;
      for (size_t a = 0; a < p; ++a) cook += diff_std[a] * sol[a];
      inf->cooks_distance[i] = cook;
      double logdet_d = 0;
      st = log_det_spd(d.covariance, p, &logdet_d);
      if (st != DATAMUNGE_OK) {
        datamunge_stats_MetaRegression_clear(&d);
        goto done;
      }
      inf->covariance_ratio[i] = exp(logdet_d - logdet_full);
      WeightedFit fd;
      st = weighted_fit(effects, variances, k, xv, d.tau2, &fd);
      if (st != DATAMUNGE_OK) {
        datamunge_stats_MetaRegression_clear(&d);
        goto done;
      }
      transform(fd.covariance, tr, p, vdel);
      wfit_free(&fd);
      apply(tr, p, diff_std, diff);
      int big = 0;
      for (size_t a = 0; a < p; ++a) {
        const double dfb = diff[a] / sqrt(d.variance_scale * vdel[a * p + a]);
        inf->dfbetas[i * p + a] = dfb;
        big = big || fabs(dfb) > 1;
      }
      datamunge_stats_MetaRegression_clear(&d);
      int flag = fabs(inf->dffits[i]) > 3 * sqrt(pd / (kd - pd));
      if (!flag) {
        double c = 0;
        st = datamunge_random_chi_squared_cdf(cook, pd, &c);
        if (st != DATAMUNGE_OK) goto done;
        flag = c > 0.5 || inf->hat[i] > 3 * pd / kd || big;
      }
      inf->influential[i] = (unsigned char)(flag != 0);
    }
  }
done:
  wfit_free(&f);
  datamunge_free(h);
  datamunge_free(rows);
  datamunge_free(yy);
  datamunge_free(vv);
  datamunge_free(xd);
  datamunge_free(diff_std);
  datamunge_free(sol);
  datamunge_free(covL);
  datamunge_free(vdel);
  datamunge_free(diff);
  if (st != DATAMUNGE_OK) influence_clear(inf);
  return st;
}

datamunge_status datamunge_stats_meta_regression(const double* effects, size_t n_effects, const double* variances,
                                                 size_t n_variances, datamunge_cmat_f64 moderators,
                                                 const datamunge_stats_MetaRegressionOptions* options,
                                                 datamunge_stats_MetaRegression* out) {
  DATAMUNGE_TRY(check_studies(effects, n_effects, variances, n_variances, options->model.confidence, "meta_regression"));
  const size_t k = n_effects, m = moderators.cols, p = m + 1;
  if (moderators.rows != k || m == 0 || k <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "meta_regression: need a k x m moderator matrix with m >= 1 and k > m + 1");
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < m; ++j)
      if (!isfinite(at(moderators, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "meta_regression: moderators must be finite");
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_MetaRegression r;
  memset(&r, 0, sizeof r);
  double* centre = dalloc(m, 1);
  double* scale = dalloc(m, 1);
  double* tr = dalloc(p, p);
  size_t* all = (size_t*)datamunge_calloc(k, sizeof(size_t));
  double* x = dalloc(k, p);
  double* cov_std = dalloc(p, p);
  double* beta_std = dalloc(p, 1);
  if (!centre || !scale || !tr || !all || !x || !cov_std || !beta_std) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < m; ++j) {
    for (size_t i = 0; i < k; ++i) centre[j] += at(moderators, i, j) / (double)k;
    for (size_t i = 0; i < k; ++i)
      scale[j] += (at(moderators, i, j) - centre[j]) * (at(moderators, i, j) - centre[j]);
    scale[j] = sqrt(scale[j] / (double)k);
    if (!(scale[j] > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "meta_regression: a moderator is constant");
      goto done;
    }
  }
  tr[0] = 1;
  for (size_t j = 0; j < m; ++j) {
    tr[(j + 1) * p + (j + 1)] = 1 / scale[j];
    tr[j + 1] = -centre[j] / scale[j];
  }
  for (size_t i = 0; i < k; ++i) all[i] = i;
  design(moderators, centre, scale, m, all, k, x);
  {
    TauFit null_fit;
    st = estimate_tau2(effects, variances, k, ones(k), &options->model, &null_fit);
    if (st != DATAMUNGE_OK) goto done;
    st = fit_meta_regression(effects, variances, k, datamunge_cmat_f64_of(x, k, p), &options->model, null_fit.tau2,
                             &r);
    if (st != DATAMUNGE_OK) goto done;
  }
  memcpy(cov_std, r.covariance, p * p * sizeof(double));
  memcpy(beta_std, r.coefficients, p * sizeof(double));
  st = map_coefficients(&r, tr, options->model.confidence);
  if (st != DATAMUNGE_OK) goto done;
  if (!options->influence) goto done;
  if (k <= p + 1) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "meta_regression: influence diagnostics need k > p + 1");
    goto done;
  }
  st = influence(effects, variances, k, moderators, centre, scale, x, tr, cov_std, beta_std, &options->model, &r);
done:
  datamunge_free(centre);
  datamunge_free(scale);
  datamunge_free(tr);
  datamunge_free(all);
  datamunge_free(x);
  datamunge_free(cov_std);
  datamunge_free(beta_std);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_MetaRegression_clear(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------------------------------ */
/* Small-study tests                                                                           */

datamunge_stats_EggerOptions datamunge_stats_EggerOptions_default(void) {
  datamunge_stats_EggerOptions o;
  o.predictor = DATAMUNGE_STATS_SMALL_STUDY_STANDARD_ERROR;
  o.model = DATAMUNGE_STATS_SMALL_STUDY_WEIGHTED_REGRESSION;
  o.sample_sizes = NULL;
  o.sample_size_count = 0;
  o.inverse_variance_weights = 1;
  o.random_effects = datamunge_stats_RandomEffectsOptions_default();
  return o;
}

datamunge_status datamunge_stats_egger_test(const double* effects, size_t n_effects, const double* variances,
                                            size_t n_variances, const datamunge_stats_EggerOptions* options,
                                            datamunge_stats_EggerTest* out) {
  DATAMUNGE_TRY(
      check_studies(effects, n_effects, variances, n_variances, options->random_effects.confidence, "egger_test"));
  const size_t k = n_effects;
  if (k < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "egger_test: need at least three studies");
  const int needs_n = options->predictor == DATAMUNGE_STATS_SMALL_STUDY_SAMPLE_SIZE ||
                      options->predictor == DATAMUNGE_STATS_SMALL_STUDY_INVERSE_SAMPLE_SIZE ||
                      options->predictor == DATAMUNGE_STATS_SMALL_STUDY_INVERSE_SQRT_SAMPLE_SIZE;
  if (needs_n) {
    int valid = options->sample_size_count == k;
    for (size_t i = 0; valid && i < options->sample_size_count; ++i)
      valid = options->sample_sizes[i] > 0 && isfinite(options->sample_sizes[i]);
    if (!valid)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "egger_test: sample-size predictors need k positive sample sizes");
  }
  double* pred = dalloc(k, 1);
  double* w = dalloc(k, 1);
  if (!pred || !w) {
    datamunge_free(pred);
    datamunge_free(w);
    return no_memory();
  }
  for (size_t i = 0; i < k; ++i) {
    switch (options->predictor) {
      case DATAMUNGE_STATS_SMALL_STUDY_STANDARD_ERROR: pred[i] = sqrt(variances[i]); break;
      case DATAMUNGE_STATS_SMALL_STUDY_VARIANCE: pred[i] = variances[i]; break;
      case DATAMUNGE_STATS_SMALL_STUDY_SAMPLE_SIZE: pred[i] = options->sample_sizes[i]; break;
      case DATAMUNGE_STATS_SMALL_STUDY_INVERSE_SAMPLE_SIZE: pred[i] = 1 / options->sample_sizes[i]; break;
      case DATAMUNGE_STATS_SMALL_STUDY_INVERSE_SQRT_SAMPLE_SIZE: pred[i] = 1 / sqrt(options->sample_sizes[i]); break;
      default: break;
    }
  }
  const double conf = options->random_effects.confidence;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_EggerTest e;
  memset(&e, 0, sizeof e);
  e.df = NAN;
  if (options->model == DATAMUNGE_STATS_SMALL_STUDY_RANDOM_EFFECTS) {
    datamunge_stats_MetaRegressionOptions ro;
    ro.model = options->random_effects;
    ro.influence = 0;
    datamunge_stats_MetaRegression r;
    st = datamunge_stats_meta_regression(effects, k, variances, k, datamunge_cmat_f64_of(pred, k, 1), &ro, &r);
    if (st != DATAMUNGE_OK) goto done;
    e.slope = r.coefficients[1];
    e.slope_se = r.standard_errors[1];
    e.statistic = r.statistics[1];
    e.df = r.df;
    e.p_value = r.p_values[1];
    e.limit_estimate = r.coefficients[0];
    e.limit_se = r.standard_errors[0];
    e.limit_lower = r.lower[0];
    e.limit_upper = r.upper[0];
    e.dispersion = r.variance_scale;
    e.tau2 = r.tau2;
    datamunge_stats_MetaRegression_clear(&r);
    goto done;
  }
  {
    double mean = 0;
    for (size_t i = 0; i < k; ++i) mean += pred[i] / (double)k;
    double s0 = 0, s1 = 0, s2 = 0, t0 = 0, t1 = 0;
    for (size_t i = 0; i < k; ++i) {
      w[i] = options->inverse_variance_weights ? 1 / variances[i] : 1.0;
      const double c = pred[i] - mean;
      s0 += w[i], s1 += w[i] * c, s2 += w[i] * c * c, t0 += w[i] * effects[i], t1 += w[i] * c * effects[i];
    }
    const double det = s0 * s2 - s1 * s1;
    if (!(det > 1e-14 * s0 * s2)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "egger_test: the predictor is constant");
      goto done;
    }
    const double b1 = (s0 * t1 - s1 * t0) / det, a0 = (s2 * t0 - s1 * t1) / det;
    double rss = 0;
    for (size_t i = 0; i < k; ++i) {
      const double res = effects[i] - a0 - b1 * (pred[i] - mean);
      rss += w[i] * res * res;
    }
    e.df = (double)k - 2;
    e.dispersion = rss / e.df;
    const double va = e.dispersion * s2 / det, vb = e.dispersion * s0 / det, cab = -e.dispersion * s1 / det;
    e.slope = b1;
    e.slope_se = sqrt(vb);
    e.statistic = b1 / e.slope_se;
    st = two_sided(e.statistic, e.df, &e.p_value);
    if (st != DATAMUNGE_OK) goto done;
    e.limit_estimate = a0 - b1 * mean;
    e.limit_se = sqrt(va + mean * mean * vb - 2 * mean * cab);
    double crit = 0;
    st = datamunge_random_student_t_quantile(0.5 + conf / 2, e.df, &crit);
    if (st != DATAMUNGE_OK) goto done;
    e.limit_lower = e.limit_estimate - crit * e.limit_se;
    e.limit_upper = e.limit_estimate + crit * e.limit_se;
    e.tau2 = 0;
  }
done:
  datamunge_free(pred);
  datamunge_free(w);
  if (st != DATAMUNGE_OK) return st;
  *out = e;
  return DATAMUNGE_OK;
}
