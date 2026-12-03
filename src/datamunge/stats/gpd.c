/** @file gpd.c
 *  @brief GPD likelihood, Newton fitting, return levels with profile intervals and threshold
 *         diagnostics.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/gpd.h>

#include "extreme_detail.h"

#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "gpd: out of memory"); }

/** @brief log(1 + xi z) / xi continuous at 0 (value z); NaN outside the support. */
static double reduced_log(double xi, double z) {
  if (xi == 0) return z;
  const double a = xi * z;
  if (a <= -1) return NAN;
  return fabs(a) < 1e-8 ? z * (1 - a / 2 + a * a / 3) : log1p(a) / xi;
}

/** @brief GPD log likelihood of the excesses. */
static double log_likelihood(const double* y, size_t n, double sigma, double xi) {
  if (!(sigma > 0) || !isfinite(xi)) return -INFINITY;
  double ll = -(double)n * log(sigma);
  for (size_t i = 0; i < n; ++i) {
    const double r = reduced_log(xi, y[i] / sigma);
    if (isnan(r)) return -INFINITY;
    ll -= (xi + 1) * r;
  }
  return ll;
}

/** @brief [(m zeta)^xi - 1] / xi, continuous at 0 (log m zeta). */
static double factor(double xi, double lmz) { return fabs(xi) < 1e-10 ? lmz : expm1(xi * lmz) / xi; }

/** @brief Library-allocated excesses of @p data over @p u. */
static datamunge_status excesses(const double* data, size_t n, double u, double** y, size_t* k) {
  *k = 0;
  *y = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!*y) return no_memory();
  for (size_t i = 0; i < n; ++i)
    if (data[i] > u) (*y)[(*k)++] = data[i] - u;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gpd_cdf(double y, double scale, double shape, double* out) {
  if (!(scale > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gpd_cdf: scale must be positive");
  if (y <= 0) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  const double r = reduced_log(shape, y / scale);
  *out = isnan(r) ? 1.0 : -expm1(-r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gpd_quantile(double p, double scale, double shape, double* out) {
  if (!(p >= 0 && p < 1) || !(scale > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gpd_quantile: need p in [0, 1) and scale > 0");
  *out = scale * factor(shape, -log1p(-p));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gpd_log_density(double y, double scale, double shape, double* out) {
  if (!(scale > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gpd_log_density: scale must be positive");
  *out = y < 0 ? -INFINITY : log_likelihood(&y, 1, scale, shape);
  return DATAMUNGE_OK;
}

datamunge_stats_GpdOptions datamunge_stats_GpdOptions_default(void) {
  datamunge_stats_GpdOptions o;
  o.exponential = false;
  o.max_iterations = 200;
  o.tolerance = 1e-10;
  return o;
}

/** @brief Likelihood in (log sigma[, xi]) or, when @p natural, in (sigma[, xi]). */
typedef struct FitObjective {
  const double* y;
  size_t n;
  bool exponential;
  bool natural;
} FitObjective;

static datamunge_status fit_evaluate(void* user, const double* p, size_t k, double* value) {
  (void)k;
  const FitObjective* o = (const FitObjective*)user;
  *value = log_likelihood(o->y, o->n, o->natural ? p[0] : exp(p[0]), o->exponential ? 0.0 : p[1]);
  return DATAMUNGE_OK;
}

/** @brief Fits the excesses @p y (k values, k >= 3). */
static datamunge_status fit_excesses(const double* y, size_t k, const datamunge_stats_GpdOptions* opt,
                                     datamunge_stats_GpdFit* fit) {
  /* Moment start: mean m and variance v of the excesses give xi = (1 - m^2/v)/2, sigma = m (1 - xi). */
  double m = 0, v = 0;
  for (size_t i = 0; i < k; ++i) m += y[i] / (double)k;
  for (size_t i = 0; i < k; ++i) v += (y[i] - m) * (y[i] - m) / (double)(k - 1);
  double xi0 = 0.0;
  if (!opt->exponential) {
    const double t0 = 0.5 * (1 - m * m / v);
    const double t = t0 < -0.4 ? -0.4 : t0;
    xi0 = 0.4 < t ? 0.4 : t;
  }
  FitObjective fo = {y, k, opt->exponential, false};
  const datamunge_stats_ExtremeObjective f = {fit_evaluate, &fo};
  const size_t dim = opt->exponential ? 1 : 2;
  double p[2] = {log(m * (1 - xi0)), xi0};
  double start = 0;
  fit_evaluate(&fo, p, dim, &start);
  if (!isfinite(start)) {
    p[0] = log(m);
    p[1] = 0.0;
  }
  int converged = 0;
  DATAMUNGE_TRY(datamunge_stats_extreme_newton(&f, p, dim, opt->max_iterations, opt->tolerance, &fit->iterations,
                                               &converged));
  fit->converged = converged != 0;
  fit->scale = exp(p[0]), fit->shape = opt->exponential ? 0.0 : p[1];
  fit_evaluate(&fo, p, dim, &fit->log_likelihood);
  fit->scale_se = fit->shape_se = NAN;
  FitObjective natural = {y, k, opt->exponential, true};
  const datamunge_stats_ExtremeObjective fn = {fit_evaluate, &natural};
  const double q[2] = {fit->scale, fit->shape};
  double g[2] = {0, 0}, h[4] = {0}, info[4] = {0}, L[4] = {0};
  DATAMUNGE_TRY(datamunge_stats_extreme_derivatives(&fn, q, dim, g, h));
  for (size_t i = 0; i < dim; ++i)
    for (size_t j = 0; j < dim; ++j) info[i * dim + j] = -h[i * dim + j];
  int ok = 0;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(info, dim, dim), datamunge_mat_f64_of(L, dim, dim), &ok));
  if (ok) {
    fit->covariance_size = dim;
    for (size_t i = 0; i < dim; ++i) {
      double e[2] = {0, 0}, col[2] = {0, 0};
      e[i] = 1;
      DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, dim, dim), ok,
                                                                     datamunge_cvec_f64_of(e, dim),
                                                                     datamunge_vec_f64_of(col, dim)));
      for (size_t j = 0; j < dim; ++j) fit->covariance[j * dim + i] = col[j];
    }
    fit->scale_se = sqrt(fit->covariance[0]);
    if (!opt->exponential) fit->shape_se = sqrt(fit->covariance[3]);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_gpd(const double* data, size_t n, double threshold,
                                         const datamunge_stats_GpdOptions* options, datamunge_stats_GpdFit* out) {
  const datamunge_stats_GpdOptions opt = options ? *options : datamunge_stats_GpdOptions_default();
  int finite = isfinite(threshold);
  for (size_t i = 0; i < n && finite; ++i) finite = isfinite(data[i]);
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_gpd: data and threshold must be finite");
  double* y = NULL;
  size_t k = 0;
  DATAMUNGE_TRY(excesses(data, n, threshold, &y, &k));
  datamunge_status st = DATAMUNGE_OK;
  if (k < 3) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_gpd: need at least 3 exceedances");
  } else {
    datamunge_stats_GpdFit fit;
    memset(&fit, 0, sizeof fit);
    fit.threshold = threshold, fit.exponential = opt.exponential;
    fit.exceedances = k, fit.observations = n;
    fit.exceedance_rate = (double)k / (double)n;
    st = fit_excesses(y, k, &opt, &fit);
    if (st == DATAMUNGE_OK) *out = fit;
  }
  datamunge_free(y);
  return st;
}

/** @brief Profile state of one return-level search. */
typedef struct Profile {
  const double* y;
  size_t n;
  double u;
  double lmz;
  bool exponential;
} Profile;

/** @brief Log likelihood at shape @p s with sigma = (level - u) / factor(s). */
static double profile_ll(const Profile* pr, double level, double s) {
  const double fac = factor(s, pr->lmz);
  return fac > 0 ? log_likelihood(pr->y, pr->n, (level - pr->u) / fac, s) : -INFINITY;
}

/** @brief Profile log likelihood at return level @p level, warm-started from @p xi_start. */
static double profile(const Profile* pr, double level, double* xi_start) {
  if (!(level > pr->u)) return -INFINITY;
  if (pr->exponential) return profile_ll(pr, level, 0.0);
  /* Golden-section search on xi around the warm start, after a coarse scan. */
  double best = *xi_start, best_v = profile_ll(pr, level, *xi_start);
  for (double s = -0.9; s <= 1.5; s += 0.05) {
    const double v = profile_ll(pr, level, s);
    if (v > best_v) best_v = v, best = s;
  }
  double a = best - 0.06, b = best + 0.06;
  const double gr = (sqrt(5.0) - 1) / 2;
  double c = b - gr * (b - a), d = a + gr * (b - a), fc = profile_ll(pr, level, c), fd = profile_ll(pr, level, d);
  for (int i = 0; i < 100 && b - a > 1e-12; ++i) {
    if (fc > fd)
      b = d, d = c, fd = fc, c = b - gr * (b - a), fc = profile_ll(pr, level, c);
    else
      a = c, c = d, fc = fd, d = a + gr * (b - a), fd = profile_ll(pr, level, d);
  }
  *xi_start = (a + b) / 2;
  const double last = profile_ll(pr, level, *xi_start);
  return best_v < last ? last : best_v;
}

/** @brief One profile-likelihood limit in @p direction (NaN if not found). */
static double search(const Profile* pr, double xi, double level, double standard_error, double lmax, double crit,
                     double direction) {
  double xi_start = xi;
  const double unit = isfinite(standard_error) && standard_error > 0 ? standard_error : 0.1 * (level - pr->u);
  double inside = level, outside = NAN, step = unit;
  for (int i = 0; i < 60; ++i) {
    const double z = level + direction * step;
    if (lmax - profile(pr, z, &xi_start) > crit) {
      outside = z;
      break;
    }
    inside = z;
    step *= 1.5;
  }
  if (isnan(outside)) return NAN;
  for (int i = 0; i < 80; ++i) {
    const double fi = fabs(inside);
    if (!(fabs(outside - inside) > 1e-10 * (1.0 < fi ? fi : 1.0))) break;
    const double mid = (inside + outside) / 2;
    if (lmax - profile(pr, mid, &xi_start) > crit)
      outside = mid;
    else
      inside = mid;
  }
  return (inside + outside) / 2;
}

/** @brief Covariance entry (i, j), 0 outside the stored size. */
static double cov(const datamunge_stats_GpdFit* fit, size_t i, size_t j) {
  const size_t k = fit->covariance_size;
  return i < k && j < k ? fit->covariance[i * k + j] : 0.0;
}

datamunge_status datamunge_stats_gpd_return_level(const datamunge_stats_GpdFit* fit, const double* data, size_t n,
                                                  double period, double per_period, double confidence,
                                                  double extremal_index, datamunge_stats_GpdReturnLevel* out) {
  if (!(per_period > 0) || !(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "gpd_return_level: need per_period > 0 and confidence in (0, 1)");
  if (!(extremal_index > 0 && extremal_index <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gpd_return_level: extremal_index must be in (0, 1]");
  if (fit->covariance_size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gpd_return_level: the fit has no covariance");
  datamunge_stats_GpdReturnLevel r;
  memset(&r, 0, sizeof r);
  r.period = period, r.observations = period * per_period;
  const double zeta = fit->exceedance_rate, nobs = (double)fit->observations;
  const double theta = extremal_index;
  const double lmz = log(r.observations * zeta * theta);
  if (!(lmz > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "gpd_return_level: period too short (m * zeta * theta must exceed 1)");
  const double u = fit->threshold, sigma = fit->scale, xi = fit->shape;
  r.level = u + sigma * factor(xi, lmz);
  /* Delta method over (zeta, sigma[, xi]) with var(zeta) = zeta (1 - zeta) / n. */
  const double dzeta = sigma * pow(r.observations * zeta * theta, xi) / zeta;
  const double dsigma = factor(xi, lmz);
  double var = dzeta * dzeta * zeta * (1 - zeta) / nobs + dsigma * dsigma * cov(fit, 0, 0);
  if (!fit->exponential) {
    const double e = 1e-6;
    const double dxi = sigma * (factor(xi + e, lmz) - factor(xi - e, lmz)) / (2 * e);
    var += dxi * dxi * cov(fit, 1, 1) + 2 * dsigma * dxi * cov(fit, 0, 1);
  }
  r.standard_error = sqrt(var);
  double zq = 0, chi = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(1 - (1 - confidence) / 2, 0.0, 1.0, &zq));
  r.wald_lower = r.level - zq * r.standard_error, r.wald_upper = r.level + zq * r.standard_error;

  /* Profile likelihood in x_m: sigma = (x_m - u) / factor(xi); maximize over xi. */
  double* y = NULL;
  size_t k = 0;
  DATAMUNGE_TRY(excesses(data, n, u, &y, &k));
  datamunge_status st = datamunge_random_chi_squared_quantile(confidence, 1.0, &chi);
  if (st == DATAMUNGE_OK) {
    const double crit = chi / 2;
    const Profile pr = {y, k, u, lmz, fit->exponential};
    r.profile_lower = search(&pr, xi, r.level, r.standard_error, fit->log_likelihood, crit, -1);
    r.profile_upper = search(&pr, xi, r.level, r.standard_error, fit->log_likelihood, crit, 1);
    *out = r;
  }
  datamunge_free(y);
  return st;
}

datamunge_status datamunge_stats_threshold_diagnostics(const double* data, size_t n, const double* thresholds,
                                                       size_t n_thresholds, double confidence,
                                                       datamunge_stats_ThresholdDiagnostic** out, size_t* out_size) {
  int finite = 1;
  for (size_t i = 0; i < n && finite; ++i) finite = isfinite(data[i]);
  if (!finite || !(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "threshold_diagnostics: finite data and confidence in (0, 1) required");
  double zq = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(1 - (1 - confidence) / 2, 0.0, 1.0, &zq));
  datamunge_stats_ThresholdDiagnostic* result =
      (datamunge_stats_ThresholdDiagnostic*)datamunge_alloc((n_thresholds ? n_thresholds : 1) * sizeof *result);
  if (!result) return no_memory();
  size_t count = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t t = 0; t < n_thresholds && st == DATAMUNGE_OK; ++t) {
    const double u = thresholds[t];
    double* y = NULL;
    size_t ky = 0;
    if ((st = excesses(data, n, u, &y, &ky)) != DATAMUNGE_OK) break;
    if (ky >= 2) {
      datamunge_stats_ThresholdDiagnostic d;
      memset(&d, 0, sizeof d);
      d.threshold = u, d.exceedances = ky;
      const double k = (double)ky;
      double m = 0, v = 0;
      for (size_t i = 0; i < ky; ++i) m += y[i] / k;
      for (size_t i = 0; i < ky; ++i) v += (y[i] - m) * (y[i] - m) / (k - 1);
      d.mean_excess = m;
      d.mean_excess_lower = m - zq * sqrt(v / k), d.mean_excess_upper = m + zq * sqrt(v / k);
      d.shape = d.shape_lower = d.shape_upper = NAN;
      d.modified_scale = d.modified_scale_lower = d.modified_scale_upper = NAN;
      if (ky >= 10) {
        datamunge_stats_GpdFit f;
        st = datamunge_stats_fit_gpd(data, n, u, NULL, &f);
        if (st == DATAMUNGE_OK && f.covariance_size == 2) {
          d.shape = f.shape;
          d.shape_lower = f.shape - zq * f.shape_se, d.shape_upper = f.shape + zq * f.shape_se;
          d.modified_scale = f.scale - f.shape * u;
          /* var(sigma - xi u) = var(sigma) - 2u cov + u^2 var(xi). */
          const double vs = f.covariance[0] - 2 * u * f.covariance[1] + u * u * f.covariance[3];
          d.modified_scale_lower = d.modified_scale - zq * sqrt(vs);
          d.modified_scale_upper = d.modified_scale + zq * sqrt(vs);
        }
      }
      if (st == DATAMUNGE_OK) result[count++] = d;
    }
    datamunge_free(y);
  }
  if (st != DATAMUNGE_OK || count == 0) {
    datamunge_free(result);
    result = NULL;
  }
  if (st == DATAMUNGE_OK) {
    *out = result;
    *out_size = count;
  }
  return st;
}
