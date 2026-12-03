/** @file variates.c
 *  @brief Gamma, chi-square and binomial variates; Dirichlet densities and samplers (ports of
 *         variates.cpp, simplex_sampling.cpp and the Dirichlet part of count_distributions.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/variates.h>

#include <float.h>
#include <math.h>

#include "kernels.h"

datamunge_status datamunge_random_gamma_variate(datamunge_random_Source* source, double shape, double scale,
                                                double* out) {
  if (!(shape > 0) || !isfinite(shape) || !(scale > 0) || !isfinite(scale))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gamma_variate: shape and scale must be positive and finite");
  long double log_draw = 0;
  DATAMUNGE_TRY(datamunge_random_gamma_draw_log(source, shape, 1.0L, &log_draw));
  *out = scale * (double)expl(log_draw);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_chi_squared_variate(datamunge_random_Source* source, double df, double* out) {
  if (!(df > 0) || !isfinite(df))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "chi_squared_variate: degrees of freedom must be positive and finite");
  return datamunge_random_gamma_variate(source, df / 2, 2.0, out);
}

/* Successes among n <= 64 Bernoulli(q) trials (0 < q <= 1/2), by geometric gaps. */
static datamunge_status small_binomial(datamunge_random_Source* source, size_t n, long double q, size_t* out) {
  size_t k = 0, position = 0; /* trials consumed so far */
  const long double log_failure = log1pl(-q);
  for (;;) {
    long double u = 0;
    DATAMUNGE_TRY(datamunge_random_positive_uniform(source, &u));
    const long double gap = floorl(logl(u) / log_failure); /* failures before the next success */
    if (!(gap < (long double)(n - position))) break;
    position += (size_t)gap + 1;
    ++k;
  }
  *out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_binomial_variate(datamunge_random_Source* source, size_t trials,
                                                   double probability, size_t* out) {
  if (!(probability >= 0.0 && probability <= 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binomial_variate: probability must be in [0, 1]");
  size_t n = trials, k = 0;
  long double p = probability;
  while (n > 64 && p > 0 && p < 1) {
    /* X = the i-th smallest of n uniforms, a Beta(i, n + 1 - i) draw from two gammas. */
    const size_t i = 1 + n / 2;
    long double log_a = 0, log_b = 0;
    DATAMUNGE_TRY(datamunge_random_gamma_draw_log(source, (long double)i, 1.0L, &log_a));
    DATAMUNGE_TRY(datamunge_random_gamma_draw_log(source, (long double)(n + 1 - i), 1.0L, &log_b));
    const long double x = 1 / (1 + expl(log_b - log_a));
    if (x >= p) { /* the i - 1 smaller uniforms are uniform on [0, x) */
      n = i - 1;
      p = p / x;
    } else { /* i successes; the n - i larger uniforms are uniform on (x, 1] */
      k += i;
      n -= i;
      p = (p - x) / (1 - x);
    }
    if (p > 1) p = 1;
    if (p < 0) p = 0;
  }
  if (n == 0 || p <= 0) {
    *out = k;
    return DATAMUNGE_OK;
  }
  if (p >= 1) {
    *out = k + n;
    return DATAMUNGE_OK;
  }
  size_t successes = 0;
  if (p > .5L) {
    DATAMUNGE_TRY(small_binomial(source, n, 1 - p, &successes));
    successes = n - successes;
  } else {
    DATAMUNGE_TRY(small_binomial(source, n, p, &successes));
  }
  *out = k + successes;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ Dirichlet */

datamunge_status datamunge_random_check_concentration(const double* concentration, size_t size) {
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Dirichlet: need at least one concentration");
  for (size_t i = 0; i < size; ++i)
    if (!(concentration[i] > 0 && isfinite(concentration[i])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Dirichlet: concentrations must be finite and positive");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_dirichlet_log_pdf(const double* point, size_t point_size, const double* concentration,
                                                    size_t size, double* out) {
  DATAMUNGE_TRY(datamunge_random_check_concentration(concentration, size));
  if (point_size != size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Dirichlet: point and concentration sizes differ");
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(point[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Dirichlet: point must be finite");
  long double total = 0.L;
  int nonpositive = 0;
  for (size_t i = 0; i < size; ++i) {
    total = total + point[i];
    if (point[i] <= 0) nonpositive = 1;
  }
  if (fabsl(total - 1) > 64 * DBL_EPSILON || nonpositive) {
    *out = -INFINITY;
    return DATAMUNGE_OK;
  }
  /* Conditional beta densities factor the simplex density. Traverse backwards to preserve
   * even tiny remaining coordinate/shape sums. */
  long double remainder = point[size - 1], shape_sum = concentration[size - 1], log_density = 0;
  for (size_t i = size - 1; i > 0; --i) {
    const long double x = point[i - 1], a = concentration[i - 1], b = shape_sum;
    const long double log_kernel =
        a >= 16 && b >= 16
            ? datamunge_random_beta_kernel_log(
                  a, b, datamunge_random_beta_deviance(a, b, remainder / x, (x * b - remainder * a) / (x + remainder)))
            : -datamunge_random_count_log_beta(a, b) - a * log1pl(remainder / x) - b * log1pl(x / remainder);
    log_density += log_kernel + logl(x + remainder) - logl(x) - logl(remainder) + logl(total);
    remainder += x;
    shape_sum += a;
  }
  *out = (double)log_density;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_dirichlet_multinomial_log_pmf(const size_t* counts, size_t counts_size,
                                                                const double* concentration, size_t size,
                                                                double* out) {
  DATAMUNGE_TRY(datamunge_random_check_concentration(concentration, size));
  if (counts_size != size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Dirichlet\xe2\x80\x93multinomial: counts and concentration sizes differ");
  size_t total = 0;
  long double shape_sum = 0;
  for (size_t i = 0; i < size; ++i) {
    if (counts[i] > SIZE_MAX - total)
      return datamunge_error(DATAMUNGE_OVERFLOW, "Dirichlet\xe2\x80\x93multinomial: total count is too large");
    total += counts[i];
    shape_sum += concentration[i];
  }
  if (total == 0 || size == 1) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  /* Independent negative binomials with common odds give the compound law conditional on
   * their total. Make that total its own mean. */
  const long double odds = (long double)total / shape_sum;
  long double result = -datamunge_random_negative_binomial_log_mass(total, (long double)total, shape_sum, odds);
  for (size_t i = 0; i < size; ++i) {
    const long double shape = concentration[i];
    result += datamunge_random_negative_binomial_log_mass(counts[i], shape * odds, shape, odds);
  }
  *out = (double)(result < 0.L ? result : 0.L);
  return DATAMUNGE_OK;
}

/* Gamma weights rescaled by their largest (normalization is left to the caller). */
static datamunge_status simplex_weights(datamunge_random_Source* source, const double* concentration, size_t size,
                                        long double* weights) {
  long double smallest = concentration[0];
  for (size_t i = 1; i < size; ++i)
    if (concentration[i] < smallest) smallest = concentration[i];
  const long double log_scale = smallest < 128 / LDBL_MAX ? smallest : 1.L;
  for (size_t i = 0; i < size; ++i)
    DATAMUNGE_TRY(datamunge_random_gamma_draw_log(source, concentration[i], log_scale, &weights[i]));
  long double maximum = weights[0];
  for (size_t i = 1; i < size; ++i)
    if (maximum < weights[i]) maximum = weights[i];
  for (size_t i = 0; i < size; ++i) weights[i] = expl((weights[i] - maximum) / log_scale);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_dirichlet_sample(datamunge_random_Source* source, const double* concentration,
                                                   size_t size, double* out) {
  DATAMUNGE_TRY(datamunge_random_check_concentration(concentration, size));
  if (size == 1) {
    out[0] = 1;
    return DATAMUNGE_OK;
  }
  long double* weights = (long double*)datamunge_alloc(size * sizeof *weights);
  if (!weights) return datamunge_error(DATAMUNGE_NO_MEMORY, "dirichlet_sample: out of memory");
  const datamunge_status status = simplex_weights(source, concentration, size, weights);
  if (status == DATAMUNGE_OK) {
    long double total = 0.L;
    for (size_t i = 0; i < size; ++i) total = total + weights[i];
    for (size_t i = 0; i < size; ++i) out[i] = (double)(weights[i] / total);
  }
  datamunge_free(weights);
  return status;
}

datamunge_status datamunge_random_dirichlet_multinomial_sample(datamunge_random_Source* source, size_t trials,
                                                               const double* concentration, size_t size,
                                                               size_t* out) {
  DATAMUNGE_TRY(datamunge_random_check_concentration(concentration, size));
  for (size_t i = 0; i < size; ++i) out[i] = 0;
  if (trials == 0 || size == 1) {
    out[size - 1] = trials;
    return DATAMUNGE_OK;
  }
  long double* weights = (long double*)datamunge_alloc(2 * size * sizeof *weights);
  if (!weights) return datamunge_error(DATAMUNGE_NO_MEMORY, "dirichlet_multinomial_sample: out of memory");
  long double* suffix = weights + size;
  datamunge_status status = simplex_weights(source, concentration, size, weights);
  if (status == DATAMUNGE_OK) {
    suffix[size - 1] = weights[size - 1];
    for (size_t i = size - 1; i > 0; --i) suffix[i - 1] = suffix[i] + weights[i - 1];
    for (size_t i = 0; i + 1 < size && trials > 0; ++i) {
      const long double rest = suffix[i + 1];
      const long double smaller = rest < weights[i] ? rest : weights[i];
      const double probability = (double)(smaller / suffix[i]);
      size_t count = 0;
      status = datamunge_random_binomial_variate(source, trials, probability, &count);
      if (status != DATAMUNGE_OK) break;
      out[i] = weights[i] <= rest ? count : trials - count;
      trials -= out[i];
    }
    if (status == DATAMUNGE_OK) out[size - 1] = trials;
  }
  datamunge_free(weights);
  return status;
}
