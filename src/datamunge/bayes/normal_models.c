/** @file normal_models.c
 *  @brief Exact posteriors of Normal mean and hierarchical Normal models. */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/normal_models.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief pi as std::numbers::pi. */
static const double pi = 3.141592653589793238462643383279502884;

/** @brief Fails unless y and sigma are non-empty, equal-length and sigma is positive. */
static datamunge_status check_data(size_t y_size, const double* sigma, size_t sigma_size, const char* who) {
  if (y_size == 0 || y_size != sigma_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: y and sigma must be non-empty and the same length", who);
  for (size_t i = 0; i < sigma_size; ++i)
    if (!(sigma[i] > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: sigma must be positive", who);
  return DATAMUNGE_OK;
}

/** @brief Total variances sigma_j^2 + tau^2. */
static void total_variances(const double* sigma, size_t n, double tau, double* v) {
  for (size_t j = 0; j < n; ++j) v[j] = sigma[j] * sigma[j] + tau * tau;
}

/** @brief Posterior of mu given total variances v. */
static datamunge_bayes_NormalPosterior mu_given_variances(const double* y, const double* v, size_t n, double mu0,
                                                          double mu_sd) {
  double precision = 1.0 / (mu_sd * mu_sd);
  double weighted = mu0 * precision;
  for (size_t j = 0; j < n; ++j) {
    precision += 1.0 / v[j];
    weighted += y[j] / v[j];
  }
  datamunge_bayes_NormalPosterior post = {weighted / precision, sqrt(1.0 / precision)};
  return post;
}

/** @brief log p(y | tau) from the conjugate update of mu. */
static double log_marginal(const double* y, const double* v, size_t n, double mu0, double mu_sd,
                           datamunge_bayes_NormalPosterior post) {
  double out = log(post.sd / mu_sd) - 0.5 * (mu0 * mu0 / (mu_sd * mu_sd) - post.mean * post.mean / (post.sd * post.sd));
  for (size_t j = 0; j < n; ++j) out -= 0.5 * log(2.0 * pi * v[j]) + 0.5 * y[j] * y[j] / v[j];
  return out;
}

static double nonnegative(double x) { return 0.0 < x ? x : 0.0; }

datamunge_status datamunge_bayes_normal_mean_posterior(const double* y, size_t y_size, const double* sigma,
                                                       size_t sigma_size, double mu0, double tau0,
                                                       datamunge_bayes_NormalPosterior* out) {
  DATAMUNGE_TRY(check_data(y_size, sigma, sigma_size, "normal_mean_posterior"));
  if (!(tau0 > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normal_mean_posterior: tau0 must be positive");
  double precision = isinf(tau0) ? 0.0 : 1.0 / (tau0 * tau0);
  double weighted = isinf(tau0) ? 0.0 : mu0 * precision;
  for (size_t i = 0; i < y_size; ++i) {
    const double w = 1.0 / (sigma[i] * sigma[i]);
    precision += w;
    weighted += w * y[i];
  }
  out->mean = weighted / precision;
  out->sd = sqrt(1.0 / precision);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_hierarchical_normal_log_marginal(const double* y, size_t y_size, const double* sigma,
                                                                  size_t sigma_size, double mu0, double mu_sd,
                                                                  double tau, double* out) {
  DATAMUNGE_TRY(check_data(y_size, sigma, sigma_size, "hierarchical_normal_log_marginal"));
  if (!(mu_sd > 0.0) || isinf(mu_sd) || !(tau >= 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "hierarchical_normal_log_marginal: need finite mu_sd > 0 and tau >= 0");
  if (y_size > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "hierarchical_normal_log_marginal: out of memory");
  double* v = (double*)datamunge_alloc(y_size * sizeof(double));
  if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "hierarchical_normal_log_marginal: out of memory");
  total_variances(sigma, y_size, tau, v);
  *out = log_marginal(y, v, y_size, mu0, mu_sd, mu_given_variances(y, v, y_size, mu0, mu_sd));
  datamunge_free(v);
  return DATAMUNGE_OK;
}

void datamunge_bayes_HierarchicalNormalPosterior_free(datamunge_bayes_HierarchicalNormalPosterior* posterior) {
  if (!posterior) return;
  datamunge_free(posterior->tau);
  datamunge_free(posterior->tau_density);
  datamunge_free(posterior->theta_mean);
  datamunge_free(posterior->theta_sd);
  datamunge_free(posterior->shrinkage);
  memset(posterior, 0, sizeof *posterior);
}

/** @brief Quantile of tau from the cumulative node weights (each node's mass spread over its cell). */
static double tau_quantile(const double* tau, const double* w, size_t n, double p) {
  double cum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (cum + w[i] >= p) {
      const double lo = i == 0 ? 0.0 : 0.5 * (tau[i - 1] + tau[i]);
      const double hi = i + 1 < n ? 0.5 * (tau[i] + tau[i + 1]) : tau[i];
      return lo + (hi - lo) * (p - cum) / w[i];
    }
    cum += w[i];
  }
  return tau[n - 1];
}

datamunge_status datamunge_bayes_hierarchical_normal_posterior(const double* y, size_t y_size, const double* sigma,
                                                               size_t sigma_size, double mu0, double mu_sd,
                                                               double tau_scale, size_t grid_points,
                                                               datamunge_bayes_HierarchicalNormalPosterior* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(check_data(y_size, sigma, sigma_size, "hierarchical_normal_posterior"));
  if (!(mu_sd > 0.0) || isinf(mu_sd) || !(tau_scale > 0.0) || grid_points < 10)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "hierarchical_normal_posterior: need finite mu_sd > 0, tau_scale > 0, grid_points >= 10");
  const size_t n = grid_points, J = y_size;
  if (n > SIZE_MAX / sizeof(double) / 6 || J > SIZE_MAX / sizeof(double) / 6)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "hierarchical_normal_posterior: out of memory");
  datamunge_bayes_HierarchicalNormalPosterior r;
  memset(&r, 0, sizeof r);
  double* scratch = (double*)datamunge_alloc((4 * n + 3 * J) * sizeof(double));
  r.tau = (double*)datamunge_alloc(n * sizeof(double));
  r.tau_density = (double*)datamunge_alloc(n * sizeof(double));
  r.theta_mean = (double*)datamunge_alloc(J * sizeof(double));
  r.theta_sd = (double*)datamunge_alloc(J * sizeof(double));
  r.shrinkage = (double*)datamunge_alloc(J * sizeof(double));
  if (!scratch || !r.tau || !r.tau_density || !r.theta_mean || !r.theta_sd || !r.shrinkage) {
    datamunge_free(scratch);
    datamunge_bayes_HierarchicalNormalPosterior_free(&r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "hierarchical_normal_posterior: out of memory");
  }
  r.grid_points = n;
  r.groups = J;
  double* logw = scratch;
  double* mu_m = logw + n;
  double* mu_s = mu_m + n;
  double* w = mu_s + n;
  double* v = w + n;
  double* th1 = v + J;
  double* th2 = th1 + J;
  for (size_t i = 0; i < n; ++i) {
    const double u = ((double)i + 0.5) / (double)n;
    const double tau = tau_scale * tan(pi * u / 2.0);
    total_variances(sigma, J, tau, v);
    const datamunge_bayes_NormalPosterior post = mu_given_variances(y, v, J, mu0, mu_sd);
    r.tau[i] = tau;
    logw[i] = log_marginal(y, v, J, mu0, mu_sd, post);
    mu_m[i] = post.mean;
    mu_s[i] = post.sd;
  }
  size_t largest = 0;
  for (size_t i = 1; i < n; ++i)
    if (logw[largest] < logw[i]) largest = i;
  const double top = logw[largest];
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) total += (w[i] = exp(logw[i] - top));
  for (size_t i = 0; i < n; ++i) w[i] /= total;
  r.log_evidence = top + log(total / (double)n);

  /* Density in tau: p(tau | y) = p(y | tau) p(tau) / p(y). */
  for (size_t i = 0; i < n; ++i) {
    const double z = r.tau[i] / tau_scale;
    const double prior = 2.0 / (pi * tau_scale * (1.0 + z * z));
    r.tau_density[i] = exp(logw[i] - r.log_evidence) * prior;
  }

  double m1 = 0.0, m2 = 0.0, t1 = 0.0, t2 = 0.0;
  for (size_t j = 0; j < J; ++j) th1[j] = th2[j] = r.shrinkage[j] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double tau = r.tau[i];
    m1 += w[i] * mu_m[i];
    m2 += w[i] * (mu_s[i] * mu_s[i] + mu_m[i] * mu_m[i]);
    t1 += w[i] * tau;
    t2 += w[i] * tau * tau;
    for (size_t j = 0; j < J; ++j) {
      const double b = sigma[j] * sigma[j] / (sigma[j] * sigma[j] + tau * tau);
      const double mean = b * mu_m[i] + (1.0 - b) * y[j];
      const double var = (1.0 - b) * sigma[j] * sigma[j] + b * b * mu_s[i] * mu_s[i];
      th1[j] += w[i] * mean;
      th2[j] += w[i] * (var + mean * mean);
      r.shrinkage[j] += w[i] * b;
    }
  }
  r.mu_mean = m1;
  r.mu_sd = sqrt(nonnegative(m2 - m1 * m1));
  r.tau_mean = t1;
  r.tau_sd = sqrt(nonnegative(t2 - t1 * t1));
  for (size_t j = 0; j < J; ++j) {
    r.theta_mean[j] = th1[j];
    r.theta_sd[j] = sqrt(nonnegative(th2[j] - th1[j] * th1[j]));
  }
  r.tau_q05 = tau_quantile(r.tau, w, n, 0.05);
  r.tau_q50 = tau_quantile(r.tau, w, n, 0.50);
  r.tau_q95 = tau_quantile(r.tau, w, n, 0.95);
  datamunge_free(scratch);
  *out = r;
  return DATAMUNGE_OK;
}
