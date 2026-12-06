/** @file glm_family.c
 *  @brief Mean, link and deviance arithmetic shared by GLM and GAM.
 */
#include <datamunge/stats/glm_family.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>

/** @brief Applies the alternate-link derivative floor, including when the input is NaN.
 *  @param value Computed derivative.
 *  @return The derivative when greater than machine epsilon, or machine epsilon otherwise. */
static double epsilon_floor(double value) {
  return value > DBL_EPSILON ? value : DBL_EPSILON;
}

datamunge_status datamunge_stats_glm_link(datamunge_stats_GLMFamily f, double mu,
    datamunge_stats_GLMBinomialLink binomial, double* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: missing link output");
  switch (f) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN:
      *out = mu;
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_GLM_BINOMIAL:
      if (binomial == DATAMUNGE_STATS_GLM_PROBIT)
        return datamunge_random_normal_quantile(mu, 0.0, 1.0, out);
      *out = binomial == DATAMUNGE_STATS_GLM_CLOGLOG ? log(-log1p(-mu)) : log(mu) - log1p(-mu);
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_GLM_POISSON:
      *out = log(mu);
      return DATAMUNGE_OK;
    case DATAMUNGE_STATS_GLM_GAMMA:
      *out = 1.0 / mu;
      return DATAMUNGE_OK;
  }
  *out = mu;
  return DATAMUNGE_OK;
}

double datamunge_stats_glm_inverse_link(datamunge_stats_GLMFamily f, double eta, datamunge_stats_GLMBinomialLink binomial) {
  switch (f) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN:
      return eta;
    case DATAMUNGE_STATS_GLM_BINOMIAL: {
      double p;
      if (binomial == DATAMUNGE_STATS_GLM_PROBIT)
        p = .5 * erfc(-eta / 0x1.6a09e667f3bcdp+0);
      else if (binomial == DATAMUNGE_STATS_GLM_CLOGLOG)
        p = -expm1(-exp(eta));
      else {
        const double e = exp(-fabs(eta));
        p = eta >= 0 ? 1.0 / (1.0 + e) : e / (1.0 + e);
      }
      if (p < DBL_EPSILON) return DBL_EPSILON;
      return p > 1.0 - DBL_EPSILON ? 1.0 - DBL_EPSILON : p;
    }
    case DATAMUNGE_STATS_GLM_POISSON:
      return exp(eta);
    case DATAMUNGE_STATS_GLM_GAMMA:
      return 1.0 / eta;
  }
  return eta;
}

double datamunge_stats_glm_mean_derivative(datamunge_stats_GLMFamily f, double eta, double mu, datamunge_stats_GLMBinomialLink binomial) {
  switch (f) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN:
      return 1;
    case DATAMUNGE_STATS_GLM_BINOMIAL:
      if (binomial == DATAMUNGE_STATS_GLM_PROBIT)
        return epsilon_floor(exp(-.5 * eta * eta) / 0x1.40d931ff62705p+1);
      if (binomial == DATAMUNGE_STATS_GLM_CLOGLOG) {
        const double intensity = exp(eta);
        return isfinite(intensity)
            ? epsilon_floor(exp(eta - intensity))
            : DBL_EPSILON;
      }
      return mu * (1 - mu);
    case DATAMUNGE_STATS_GLM_POISSON:
      return mu;
    case DATAMUNGE_STATS_GLM_GAMMA:
      return -mu * mu;
  }
  return 1;
}

// d(eta)/d(mu) = g'(mu)
double datamunge_stats_glm_link_derivative(datamunge_stats_GLMFamily f, double mu) {
  switch (f) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN:
      return 1.0;
    case DATAMUNGE_STATS_GLM_BINOMIAL:
      return 1.0 / (mu * (1.0 - mu));
    case DATAMUNGE_STATS_GLM_POISSON:
      return 1.0 / mu;
    case DATAMUNGE_STATS_GLM_GAMMA:
      return -1.0 / (mu * mu);
  }
  return 1.0;
}

double datamunge_stats_glm_variance(datamunge_stats_GLMFamily f, double mu) {
  switch (f) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN:
      return 1.0;
    case DATAMUNGE_STATS_GLM_BINOMIAL:
      return mu * (1.0 - mu);
    case DATAMUNGE_STATS_GLM_POISSON:
      return mu;
    case DATAMUNGE_STATS_GLM_GAMMA:
      return mu * mu;
  }
  return 1.0;
}

long double datamunge_stats_binomial_deviance_part(long double x, long double mean) {
  if (x == 0)
    return mean;
  if (mean == 0)
    return INFINITY;
  const long double delta = x - mean;
  if (fabsl(delta) > .1L * (x + mean))
    return x * logl(x / mean) - delta;
  const long double v = delta / (x + mean);
  const long double square = v * v;
  long double sum = delta * v;
  long double term = 2 * x * v;
  for (int k = 3; k <= 19; k += 2) {
    term *= square;
    sum += term / k;
  }
  return sum;
}

double datamunge_stats_glm_unit_deviance(datamunge_stats_GLMFamily f, double y, double mu) {
  switch (f) {
    case DATAMUNGE_STATS_GLM_GAUSSIAN: {
      const double d = y - mu;
      return d * d;
    }
    case DATAMUNGE_STATS_GLM_BINOMIAL: {
      if (y == 0)
        return -2 * log1p(-mu);
      if (y == 1)
        return -2 * log(mu);
      const long double observed = y, expected = mu;
      return (double)(2 * (datamunge_stats_binomial_deviance_part(observed, expected) +
                                      datamunge_stats_binomial_deviance_part(1 - observed, 1 - expected)));
    }
    case DATAMUNGE_STATS_GLM_POISSON: {
      const double a = (y > 0.0) ? y * log(y / mu) : 0.0;
      return 2.0 * (a - (y - mu));
    }
    case DATAMUNGE_STATS_GLM_GAMMA:
      if (isinf(mu))
        return INFINITY;
      return 2.0 * (-log(y / mu) + (y - mu) / mu);
  }
  return 0.0;
}

datamunge_status datamunge_stats_glm_validate_response(datamunge_stats_GLMFamily f, double y) {
  if (!isfinite(y)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: response must be finite");
  if (f == DATAMUNGE_STATS_GLM_BINOMIAL && y != 0 && y != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: binomial family requires a response of exactly 0 or 1, found %.6f", y);
  if (f == DATAMUNGE_STATS_GLM_POISSON && y < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: poisson family requires a non-negative response, found %.6f", y);
  if (f == DATAMUNGE_STATS_GLM_GAMMA && y <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GLM: Gamma family requires a strictly positive response, found %.6f", y);
  return DATAMUNGE_OK;
}
double datamunge_stats_glm_working_derivative(datamunge_stats_GLMFamily family, double eta, double mu,
    datamunge_stats_GLMBinomialLink link) {
  if (family == DATAMUNGE_STATS_GLM_BINOMIAL && link != DATAMUNGE_STATS_GLM_LOGIT)
    return 1.0 / datamunge_stats_glm_mean_derivative(family, eta, mu, link);
  return datamunge_stats_glm_link_derivative(family, mu);
}

double datamunge_stats_glm_initial_mean(datamunge_stats_GLMFamily family, double y, double prior) {
  if (family == DATAMUNGE_STATS_GLM_BINOMIAL) {
    const double mu = (prior * y + 0.5) / (prior + 1.0);
    return mu < DBL_EPSILON ? DBL_EPSILON : mu > 1 - DBL_EPSILON ? 1 - DBL_EPSILON : mu;
  }
  return family == DATAMUNGE_STATS_GLM_POISSON ? y + 0.1 : y;
}

