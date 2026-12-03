/** @file distributions.c
 *  @brief Plain double log densities and log mass functions (distributions.h). */
#include <datamunge/bayes/distributions.h>

#include <float.h>
#include <math.h>

/** @brief pi, for the log densities. */
#define DM_BAYES_PI 3.14159265358979323846

double datamunge_bayes_normal_lpdf(double x, double mu, double sigma) {
  const double z = (x - mu) / sigma;
  return -log(sigma) - 0.5 * log(2.0 * DM_BAYES_PI) - 0.5 * z * z;
}

double datamunge_bayes_cauchy_lpdf(double x, double x0, double gamma) {
  const double z = (x - x0) / gamma;
  return -log(DM_BAYES_PI * gamma) - log(1.0 + z * z);
}

double datamunge_bayes_laplace_lpdf(double x, double mu, double b) { return -log(2.0 * b) - fabs(x - mu) / b; }

double datamunge_bayes_exponential_lpdf(double x, double rate) { return log(rate) - rate * x; }

double datamunge_bayes_gamma_lpdf(double x, double shape, double rate) {
  return shape * log(rate) - lgamma(shape) + (shape - 1.0) * log(x) - rate * x;
}

double datamunge_bayes_beta_lpdf(double x, double alpha, double beta) {
  const double lbeta = lgamma(alpha) + lgamma(beta) - lgamma(alpha + beta);
  return (alpha - 1.0) * log(x) + (beta - 1.0) * log(1.0 - x) - lbeta;
}

double datamunge_bayes_student_t_lpdf(double x, double nu, double mu, double sigma) {
  const double z = (x - mu) / sigma;
  const double const_term = lgamma((nu + 1.0) / 2.0) - lgamma(nu / 2.0) - 0.5 * log(nu * DM_BAYES_PI) - log(sigma);
  return const_term - (nu + 1.0) / 2.0 * log(1.0 + z * z / nu);
}

double datamunge_bayes_softplus(double x) {
  return (x < 0.0 ? 0.0 : x) /* std::max(x, 0.0) */ + log1p(exp(-fabs(x)));
}

double datamunge_bayes_log_add_exp(double a, double b) {
  return (a < b ? b : a) /* std::max(a, b) */ + datamunge_bayes_softplus(-fabs(a - b));
}

double datamunge_bayes_bernoulli_logit_lpmf(double y, double logit_p) {
  return -y * datamunge_bayes_softplus(-logit_p) - (1.0 - y) * datamunge_bayes_softplus(logit_p);
}

double datamunge_bayes_poisson_log_lpmf(double y, double log_rate) {
  return y * log_rate - exp(log_rate) - lgamma(y + 1.0);
}

double datamunge_bayes_binomial_logit_lpmf(double successes, double trials, double logit_p) {
  const double failures = trials - successes;
  const double log_choose = lgamma(trials + 1.0) - lgamma(successes + 1.0) - lgamma(failures + 1.0);
  return log_choose - successes * datamunge_bayes_softplus(-logit_p) - failures * datamunge_bayes_softplus(logit_p);
}

double datamunge_bayes_neg_binomial_2_log_lpmf(double y, double log_mean, double precision) {
  const double log_ratio = log_mean - log(precision);
  const double log_coefficient = lgamma(y + precision) - lgamma(precision) - lgamma(y + 1.0);
  return log_coefficient - precision * datamunge_bayes_softplus(log_ratio) - y * datamunge_bayes_softplus(-log_ratio);
}

double datamunge_bayes_gamma_log_mean_lpdf(double y, double log_mean, double shape) {
  const double log_scaled_y = log(y) - log_mean + log(shape);
  return shape * log_scaled_y - exp(log_scaled_y) - lgamma(shape) - log(y);
}

double datamunge_bayes_zero_inflated_poisson_log_lpmf(double y, double log_rate, double zero_logit) {
  double structural, ordinary;
  if (y != 0.0)
    return datamunge_bayes_bernoulli_logit_lpmf(0, zero_logit) + datamunge_bayes_poisson_log_lpmf(y, log_rate);
  structural = datamunge_bayes_bernoulli_logit_lpmf(1, zero_logit);
  /* If the Poisson rate overflows, its zero log mass rounds to negative infinity. */
  if (log_rate > log(DBL_MAX)) return structural;
  ordinary = datamunge_bayes_bernoulli_logit_lpmf(0, zero_logit) + datamunge_bayes_poisson_log_lpmf(0, log_rate);
  return datamunge_bayes_log_add_exp(structural, ordinary);
}
