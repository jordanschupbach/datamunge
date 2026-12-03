/** @file gev.c
 *  @brief GEV likelihood, Newton fitting with numerical derivatives, L-moments, return levels and
 *         profiles.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/gev.h>

#include "extreme_detail.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Euler-Mascheroni constant. */
static const double euler_gamma = 0.57721566490153286;
/** @brief ln 2 (the double nearest, as std::numbers::ln2). */
static const double ln2 = 0.693147180559945309417232121458176568;

/** @brief log(1 + xi z) / xi, continuous at xi = 0 (value z); NaN outside the support. */
static double reduced_log(double xi, double z) {
  if (xi == 0) return z;
  const double a = xi * z;
  if (a <= -1) return NAN;
  return fabs(a) < 1e-8 ? z * (1 - a / 2 + a * a / 3) : log1p(a) / xi;
}

/** @brief GEV log likelihood (-inf outside the support or for sigma <= 0). */
static double log_likelihood(const double* x, size_t n, double mu, double sigma, double xi) {
  if (!(sigma > 0) || !isfinite(mu) || !isfinite(xi)) return -INFINITY;
  double ll = -(double)n * log(sigma);
  for (size_t i = 0; i < n; ++i) {
    const double z = (x[i] - mu) / sigma;
    const double r = reduced_log(xi, z);
    if (isnan(r)) return -INFINITY;
    /* log t = xi r; the density term -(1 + 1/xi) log t = -(xi + 1) r. */
    ll += -(xi + 1) * r - exp(-r);
  }
  return ll;
}

static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Sample L-moments l1, l2 and the L-skewness t3. */
static datamunge_status l_moments(const double* data, size_t count, double out[3]) {
  double* x = (double*)datamunge_alloc(count * sizeof(double));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "fit_gev: out of memory");
  memcpy(x, data, count * sizeof(double));
  qsort(x, count, sizeof(double), compare_double);
  const double n = (double)count;
  double b0 = 0, b1 = 0, b2 = 0;
  for (size_t i = 0; i < count; ++i) {
    const double j = (double)i;
    b0 += x[i] / n;
    b1 += j / (n - 1) * x[i] / n;
    b2 += j * (j - 1) / ((n - 1) * (n - 2)) * x[i] / n;
  }
  datamunge_free(x);
  const double l2 = 2 * b1 - b0, l3 = 6 * b2 - 6 * b1 + b0;
  out[0] = b0;
  out[1] = l2;
  out[2] = l3 / l2;
  return DATAMUNGE_OK;
}

/** @brief Return level mu + sigma (yp^-xi - 1) / xi, continuous at xi = 0 (mu - sigma log yp). */
static double level_of(double mu, double sigma, double xi, double yp) {
  const double ly = log(yp);
  const double factor = fabs(xi) < 1e-10 ? -ly : expm1(-xi * ly) / xi;
  return mu + sigma * factor;
}

/** @brief Validates block maxima. */
static datamunge_status validate(const double* x, size_t n) {
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_gev: need at least 3 maxima");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_gev: maxima must be finite");
  double lo = x[0], hi = x[0];
  for (size_t i = 1; i < n; ++i) {
    if (x[i] < lo) lo = x[i];
    if (hi < x[i]) hi = x[i];
  }
  if (hi == lo) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_gev: maxima must not all be equal");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gev_cdf(double x, double location, double scale, double shape, double* out) {
  if (!(scale > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gev_cdf: scale must be positive");
  const double z = (x - location) / scale;
  const double r = reduced_log(shape, z);
  *out = isnan(r) ? (shape > 0 ? 0.0 : 1.0) : exp(-exp(-r));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gev_quantile(double p, double location, double scale, double shape, double* out) {
  if (!(p > 0 && p < 1) || !(scale > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gev_quantile: need p in (0, 1) and scale > 0");
  *out = level_of(location, scale, shape, -log(p));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gev_log_density(double x, double location, double scale, double shape, double* out) {
  if (!(scale > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gev_log_density: scale must be positive");
  *out = log_likelihood(&x, 1, location, scale, shape);
  return DATAMUNGE_OK;
}

datamunge_stats_GevOptions datamunge_stats_GevOptions_default(void) {
  datamunge_stats_GevOptions o;
  o.method = DATAMUNGE_STATS_GEV_MAXIMUM_LIKELIHOOD;
  o.gumbel = false;
  o.max_iterations = 200;
  o.tolerance = 1e-10;
  return o;
}

/** @brief Likelihood in (mu, log sigma[, xi]) or, when @p natural, in (mu, sigma[, xi]). */
typedef struct FitObjective {
  const double* x;
  size_t n;
  bool gumbel;
  bool natural;
} FitObjective;

static datamunge_status fit_evaluate(void* user, const double* p, size_t k, double* value) {
  (void)k;
  const FitObjective* o = (const FitObjective*)user;
  *value = log_likelihood(o->x, o->n, p[0], o->natural ? p[1] : exp(p[1]), o->gumbel ? 0.0 : p[2]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_gev(const double* maxima, size_t n, const datamunge_stats_GevOptions* options,
                                         datamunge_stats_GevFit* out) {
  const datamunge_stats_GevOptions opt = options ? *options : datamunge_stats_GevOptions_default();
  DATAMUNGE_TRY(validate(maxima, n));
  datamunge_stats_GevFit fit;
  memset(&fit, 0, sizeof fit);
  fit.n = n;
  fit.gumbel = opt.gumbel;
  double lm[3] = {0, 0, 0};
  DATAMUNGE_TRY(l_moments(maxima, n, lm));
  const double l1 = lm[0], l2 = lm[1], t3 = lm[2];
  /* L-moment estimates (Hosking, Wallis and Wood 1985); k = -xi. */
  double mu = 0, sigma = 0, xi = 0;
  if (opt.gumbel) {
    sigma = l2 / ln2;
    mu = l1 - euler_gamma * sigma;
  } else {
    const double c = 2 / (3 + t3) - ln2 / log(3.0);
    const double k = 7.8590 * c + 2.9554 * c * c;
    const double g = tgamma(1 + k);
    sigma = fabs(k) < 1e-12 ? l2 / ln2 : l2 * k / (-expm1(-k * ln2) * g);
    mu = fabs(k) < 1e-12 ? l1 - euler_gamma * sigma : l1 - sigma * (1 - g) / k;
    xi = -k;
  }
  fit.location = mu, fit.scale = sigma, fit.shape = xi;
  fit.location_se = fit.scale_se = fit.shape_se = NAN;
  if (opt.method == DATAMUNGE_STATS_GEV_L_MOMENTS) {
    fit.log_likelihood = log_likelihood(maxima, n, mu, sigma, xi);
    fit.converged = true;
  } else {
    /* Newton in (mu, log sigma[, xi]); fall back to the Gumbel start if the L-moment start is
       infeasible. */
    FitObjective fo = {maxima, n, opt.gumbel, false};
    const datamunge_stats_ExtremeObjective f = {fit_evaluate, &fo};
    double p[3] = {mu, log(sigma), xi};
    const size_t dim = opt.gumbel ? 2 : 3;
    double start = 0;
    fit_evaluate(&fo, p, dim, &start);
    if (!isfinite(start) && !opt.gumbel) {
      const double s = l2 / ln2;
      p[0] = l1 - euler_gamma * s;
      p[1] = log(s);
      p[2] = 0.0;
    }
    int converged = 0;
    DATAMUNGE_TRY(datamunge_stats_extreme_newton(&f, p, dim, opt.max_iterations, opt.tolerance, &fit.iterations,
                                                 &converged));
    fit.converged = converged != 0;
    fit.location = p[0], fit.scale = exp(p[1]), fit.shape = opt.gumbel ? 0.0 : p[2];
    fit_evaluate(&fo, p, dim, &fit.log_likelihood);
    /* Observed information in the natural (mu, sigma[, xi]) parameters. */
    FitObjective natural = {maxima, n, opt.gumbel, true};
    const datamunge_stats_ExtremeObjective fn = {fit_evaluate, &natural};
    const double q[3] = {fit.location, fit.scale, fit.shape};
    double g[3] = {0, 0, 0}, h[9] = {0}, info[9] = {0}, L[9] = {0};
    DATAMUNGE_TRY(datamunge_stats_extreme_derivatives(&fn, q, dim, g, h));
    for (size_t i = 0; i < dim; ++i)
      for (size_t j = 0; j < dim; ++j) info[i * dim + j] = -h[i * dim + j];
    int ok = 0;
    DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(info, dim, dim), datamunge_mat_f64_of(L, dim, dim), &ok));
    if (ok) {
      fit.covariance_size = dim;
      for (size_t i = 0; i < dim; ++i) {
        double e[3] = {0, 0, 0}, col[3] = {0, 0, 0};
        e[i] = 1;
        DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, dim, dim), ok,
                                                                       datamunge_cvec_f64_of(e, dim),
                                                                       datamunge_vec_f64_of(col, dim)));
        for (size_t j = 0; j < dim; ++j) fit.covariance[j * dim + i] = col[j];
      }
      fit.location_se = sqrt(fit.covariance[0]);
      fit.scale_se = sqrt(fit.covariance[dim + 1]);
      if (!opt.gumbel) fit.shape_se = sqrt(fit.covariance[2 * dim + 2]);
    }
  }
  const double params = opt.gumbel ? 2.0 : 3.0;
  fit.aic = -2 * fit.log_likelihood + 2 * params;
  *out = fit;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gumbel_test(const double* maxima, size_t n, datamunge_stats_GumbelTest* out) {
  datamunge_stats_GumbelTest t;
  memset(&t, 0, sizeof t);
  DATAMUNGE_TRY(datamunge_stats_fit_gev(maxima, n, NULL, &t.gev));
  datamunge_stats_GevOptions gumbel = datamunge_stats_GevOptions_default();
  gumbel.gumbel = true;
  DATAMUNGE_TRY(datamunge_stats_fit_gev(maxima, n, &gumbel, &t.gumbel));
  const double lr = 2 * (t.gev.log_likelihood - t.gumbel.log_likelihood);
  t.statistic = 0.0 < lr ? lr : 0.0;
  DATAMUNGE_TRY(datamunge_random_chi_squared_survival(t.statistic, 1.0, &t.p_value));
  *out = t;
  return DATAMUNGE_OK;
}

/** @brief Profile objective: mu = z - sigma factor(xi), in (log sigma[, xi]). */
typedef struct ProfileObjective {
  const double* x;
  size_t n;
  double z;
  double yp;
  bool free_shape;
} ProfileObjective;

static datamunge_status profile_evaluate(void* user, const double* p, size_t k, double* value) {
  (void)k;
  const ProfileObjective* o = (const ProfileObjective*)user;
  const double sigma = exp(p[0]), xi = o->free_shape ? p[1] : 0.0;
  *value = log_likelihood(o->x, o->n, o->z - (level_of(0, sigma, xi, o->yp)), sigma, xi);
  return DATAMUNGE_OK;
}

/** @brief State shared by the profile searches. */
typedef struct ProfileSearch {
  const double* x;
  size_t n;
  double yp;
  double scale;
  double shape;
  bool free_shape;
  size_t dim;
} ProfileSearch;

/** @brief Profile log likelihood at return level @p z, warm-started from (and updating) @p start. */
static datamunge_status profile(const ProfileSearch* s, double z, double start[2], double* out) {
  ProfileObjective po = {s->x, s->n, z, s->yp, s->free_shape};
  const datamunge_stats_ExtremeObjective f = {profile_evaluate, &po};
  double best[2] = {0, 0};
  double best_val = -INFINITY, v = 0;
  profile_evaluate(&po, start, s->dim, &v);
  if (v > best_val) best_val = v, best[0] = start[0], best[1] = start[1];
  static const double xis_tail[7] = {0.0, -0.1, 0.1, -0.2, 0.2, -0.4, 0.4};
  static const double sms[3] = {1.0, 0.5, 2.0};
  for (int a = 0; a < 8; ++a) {
    const double xi = a == 0 ? s->shape : xis_tail[a - 1];
    for (int b = 0; b < 3; ++b) {
      double cand[2];
      cand[0] = log(s->scale * sms[b]);
      cand[1] = s->free_shape ? xi : 0.0;
      profile_evaluate(&po, cand, s->dim, &v);
      if (v > best_val) best_val = v, best[0] = cand[0], best[1] = cand[1];
    }
  }
  if (!isfinite(best_val)) {
    *out = -INFINITY;
    return DATAMUNGE_OK;
  }
  size_t it = 0;
  int converged = 0;
  DATAMUNGE_TRY(datamunge_stats_extreme_newton(&f, best, s->dim, 200, 1e-9, &it, &converged));
  start[0] = best[0];
  start[1] = best[1];
  profile_evaluate(&po, best, s->dim, out);
  return DATAMUNGE_OK;
}

/** @brief One profile-likelihood limit in @p direction (NaN if not found within 60 expansions). */
static datamunge_status search(const ProfileSearch* s, double level, double standard_error, double lmax, double crit,
                               double direction, double* out) {
  double start[2] = {log(s->scale), s->free_shape ? s->shape : 0.0};
  const double unit = isfinite(standard_error) && standard_error > 0 ? standard_error : 0.1 * fabs(level) + 1e-3;
  double inside = level, outside = NAN;
  double step = unit;
  for (int i = 0; i < 60; ++i) {
    const double z = level + direction * step;
    double v = 0;
    DATAMUNGE_TRY(profile(s, z, start, &v));
    if (lmax - v > crit) {
      outside = z;
      break;
    }
    inside = z;
    step *= 1.5;
  }
  if (isnan(outside)) {
    *out = NAN;
    return DATAMUNGE_OK;
  }
  for (int i = 0; i < 80; ++i) {
    const double fi = fabs(inside);
    if (!(fabs(outside - inside) > 1e-10 * (1.0 < fi ? fi : 1.0))) break;
    const double mid = (inside + outside) / 2;
    double v = 0;
    DATAMUNGE_TRY(profile(s, mid, start, &v));
    if (lmax - v > crit)
      outside = mid;
    else
      inside = mid;
  }
  *out = (inside + outside) / 2;
  return DATAMUNGE_OK;
}

#define CAT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

datamunge_status datamunge_stats_gev_return_level(double location, double scale, double shape, double log_lik,
                                                  datamunge_cmat_f64 covariance, const double* maxima, size_t n,
                                                  double period, double confidence,
                                                  datamunge_stats_GevReturnLevel* out) {
  if (!(period > 1) || !(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gev_return_level: need period > 1 and confidence in (0, 1)");
  if (covariance.rows == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "gev_return_level: needs a maximum-likelihood fit with a covariance");
  DATAMUNGE_TRY(validate(maxima, n));
  datamunge_stats_GevReturnLevel r;
  memset(&r, 0, sizeof r);
  r.period = period;
  const double yp = -log1p(-1 / period);
  r.level = level_of(location, scale, shape, yp);
  /* Delta method: gradient of z_T with respect to (mu, sigma[, xi]). Entries beyond the
     covariance's columns count as zero. */
  const size_t k = covariance.rows;
  double* grad = (double*)datamunge_calloc(k < 2 ? 2 : k, sizeof(double));
  if (!grad) return datamunge_error(DATAMUNGE_NO_MEMORY, "gev_return_level: out of memory");
  grad[0] = 1;
  grad[1] = level_of(0, 1, shape, yp);
  if (k == 3) {
    const double e = 1e-6;
    grad[2] = (level_of(location, scale, shape + e, yp) - level_of(location, scale, shape - e, yp)) / (2 * e);
  }
  double var = 0;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j) var += grad[i] * (j < covariance.cols ? CAT(covariance, i, j) : 0.0) * grad[j];
  datamunge_free(grad);
  r.standard_error = sqrt(var);
  double zq = 0, chi = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(1 - (1 - confidence) / 2, 0.0, 1.0, &zq));
  r.wald_lower = r.level - zq * r.standard_error, r.wald_upper = r.level + zq * r.standard_error;

  /* Profile likelihood: mu = z - sigma factor(xi); maximize over (log sigma[, xi]). */
  DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(confidence, 1.0, &chi));
  const double crit = chi / 2;
  const ProfileSearch s = {maxima, n, yp, scale, shape, k == 3, k == 3 ? 2u : 1u};
  DATAMUNGE_TRY(search(&s, r.level, r.standard_error, log_lik, crit, -1, &r.profile_lower));
  DATAMUNGE_TRY(search(&s, r.level, r.standard_error, log_lik, crit, 1, &r.profile_upper));
  *out = r;
  return DATAMUNGE_OK;
}
