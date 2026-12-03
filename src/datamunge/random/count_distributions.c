/** @file count_distributions.c
 *  @brief Literal C port of the negative binomial and beta-binomial functions of
 *         count_distributions.cpp (long double precision preserved). */
#include <datamunge/random/count_distributions.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#include "kernels.h"

static long double min_l(long double a, long double b) { return b < a ? b : a; }
static long double max_l(long double a, long double b) { return a < b ? b : a; }

static datamunge_status check_negative_binomial(double mean, double precision) {
  if (!(mean >= 0 && precision > 0) || !isfinite(mean) || !isfinite(precision))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative binomial: invalid mean or precision");
  return DATAMUNGE_OK;
}

static datamunge_status check_beta_binomial(double alpha, double beta) {
  if (!(alpha > 0 && beta > 0) || !isfinite(alpha) || !isfinite(beta))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beta-binomial: shapes must be positive and finite");
  return DATAMUNGE_OK;
}

static long double small_beta_log_normalization(long double a, long double b) {
  /* log(1/(a B(a,b))) tends to zero with a. Keep that term at its natural scale. */
  long double normalization = 0;
  if (b < 16) {
    for (int j = 1; j < b; ++j) normalization += log1pl(a / j);
  } else {
    const long double log_gamma_one_plus_a =
        a < 1e-5L ? a * (-0.5772156649015328606L + a * (0.8224670334241132182L - a * 0.4006856343865314285L))
                  : lgammal(1 + a);
    normalization = datamunge_random_gamma_increment(b, a) - log_gamma_one_plus_a;
  }
  return normalization;
}

static long double small_beta_log_cdf(long double a, long double b, long double p, long double odds) {
  long double sum = 0, factor = 1;
  for (int j = 1; j < 40 && j < b; ++j) {
    factor *= ((j - b) * p) / j;
    const long double next = sum + factor * (a / (a + j));
    if (next == sum) break;
    sum = next;
  }
  return -a * log1pl(odds) + small_beta_log_normalization(a, b) + log1pl(sum);
}

static long double small_beta_integrand(long double a, long double b, long double start, long double offset) {
  return expl((b - 1) * log1pl(-offset / (b - start)) + (a - 1) * log1pl(offset / start));
}

static long double small_beta_upper_tail(long double a, long double b, long double p) {
  const long double start = b * p;
  if (start > 750) return 0;
  /* For v = b*x, the integrand is proportional to (1-v/b)^(b-1)*v^(a-1). On this branch b > 50,
   * so the integrand decreases at least exponentially at rate (b-1)/b. Factor its value at the
   * start out of the integral. */
  static const long double nodes[4] = {.183434642495649805L, .525532409916328986L, .796666477413626740L,
                                       .960289856497536232L};
  static const long double weights[4] = {.362683783378361983L, .313706645877887287L, .222381034453374471L,
                                         .101228536290376259L};
  const long double end = min_l(48.0L, b - start);
  long double integral = 0;
  for (long double lo = 0; lo < end;) {
    const long double hi = min_l(end, lo + (lo < 4 ? .125L : .5L));
    const long double mid = (lo + hi) / 2;
    const long double half_width = (hi - lo) / 2;
    for (int j = 0; j < 4; ++j) {
      const long double offset = half_width * nodes[j];
      integral += half_width * weights[j] *
                  (small_beta_integrand(a, b, start, mid - offset) + small_beta_integrand(a, b, start, mid + offset));
    }
    lo = hi;
  }
  return (a / start) * expl((b - 1) * log1pl(-p) + a * logl(p) + small_beta_log_normalization(a, b)) * integral;
}

static int use_poisson_limit(long double k, long double mean, long double precision) {
  const long double tolerance = DBL_EPSILON * precision / 8;
  return max_l(k, mean) < tolerance && fabsl(k - mean) < sqrtl(tolerance);
}

static double negative_binomial_tail(size_t k, double mean, double precision, int lower_tail) {
  const long double a = precision;
  const long double b = (long double)k + 1;
  const long double ratio = (long double)mean / a;
  if (k == 0) {
    const long double log_mass = -a * log1pl(ratio);
    return (double)(lower_tail ? expl(log_mass) : -expm1l(log_mass));
  }
  if (use_poisson_limit((long double)k, mean, a)) {
    double value = NAN; /* the arguments are valid: shape >= 2, scale 1, mean finite */
    (void)datamunge_random_gamma_cdf(mean, (double)b, 1, !lower_tail, &value);
    return value;
  }
  const long double p = 1 / (1 + ratio), q = 1 / (1 + 1 / ratio);
  if (a <= 1 && b * p <= .5L) {
    const long double log_cdf = small_beta_log_cdf(a, b, p, ratio);
    return (double)(lower_tail ? expl(log_cdf) : -expm1l(log_cdf));
  }
  if (a <= 1 && p < .01L) {
    const long double upper = small_beta_upper_tail(a, b, p);
    return (double)(lower_tail ? 1 - upper : upper);
  }
  const int direct_lower = p < .5L ? p < (a + 1) / (a + b + 2) : q > (b + 1) / (a + b + 2);
  if (k < 16 && direct_lower && p > .9L) {
    long double sum = 0;
    for (size_t j = 0; j <= k; ++j) sum += expl(datamunge_random_negative_binomial_log_mass(j, mean, a, ratio));
    return (double)(lower_tail ? sum : 1 - sum);
  }
  long double log_front;
  if (a >= 16 && b >= 16) {
    const long double crossing = p * (b - mean);
    const long double deviance = datamunge_random_beta_deviance(a, b, ratio, crossing);
    if (min_l(a, b) >= 1e11L) return (double)datamunge_random_large_beta_tail(a, b, crossing, deviance, lower_tail);
    log_front = datamunge_random_beta_kernel_log(a, b, deviance);
  } else {
    /* The kernel divided by B(a,b) equals (a+b-1)*q times mass(a,b-1). */
    log_front = logl(a + k) - log1pl(1 / ratio) + datamunge_random_negative_binomial_log_mass(k, mean, a, ratio);
  }
  const long double front = expl(log_front);
  if (front == 0) return (double)(lower_tail != direct_lower);
  const long double fraction = direct_lower ? datamunge_random_incomplete_beta_cf_ld(a, b, p, 100000) / a
                                            : datamunge_random_incomplete_beta_cf_ld(b, a, q, 100000) / b;
  const long double log_tail = min_l(0.0L, log_front + logl(fraction));
  return (double)(lower_tail == direct_lower ? expl(log_tail) : -expm1l(log_tail));
}

static long double beta_binomial_zero(size_t n, long double a, long double b) {
  if (n <= 128 || a + b == b) {
    if (a + b == b && n > 128) return -a * log1pl((long double)n / b);
    long double sum = 0;
    for (size_t i = 0; i < n; ++i) sum -= log1pl(a / (b + i));
    return sum;
  }
  return datamunge_random_gamma_increment(b, (long double)n) - datamunge_random_gamma_increment(a + b, (long double)n);
}

static long double beta_binomial_log_step(size_t k, size_t n, long double a, long double b) {
  return logl(((long double)(n - k)) / (b + (n - k - 1))) + logl((a + k) / ((long double)k + 1));
}

datamunge_status datamunge_random_negative_binomial_pmf(size_t k, double mean, double precision, double* out) {
  DATAMUNGE_TRY(check_negative_binomial(mean, precision));
  if (mean == 0) {
    *out = k == 0 ? 1 : 0;
    return DATAMUNGE_OK;
  }
  const long double a = precision, x = (long double)k;
  const long double ratio = (long double)mean / a;
  if (use_poisson_limit(x, mean, a)) return datamunge_random_gamma_pdf(mean, (double)(x + 1), 1.0, out);
  *out = (double)expl(datamunge_random_negative_binomial_log_mass(k, mean, a, ratio));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_negative_binomial_cdf(size_t k, double mean, double precision, int lower_tail,
                                                        double* out) {
  DATAMUNGE_TRY(check_negative_binomial(mean, precision));
  lower_tail = lower_tail != 0;
  *out = mean == 0 ? (double)lower_tail : negative_binomial_tail(k, mean, precision, lower_tail);
  return DATAMUNGE_OK;
}

static int negative_binomial_reaches(size_t k, double probability, double mean, double precision) {
  return probability <= .5 ? negative_binomial_tail(k, mean, precision, 1) >= probability
                           : negative_binomial_tail(k, mean, precision, 0) <= 1 - probability;
}

datamunge_status datamunge_random_negative_binomial_quantile(double probability, double mean, double precision,
                                                             size_t* out) {
  DATAMUNGE_TRY(check_negative_binomial(mean, precision));
  DATAMUNGE_TRY(datamunge_random_require_probability(probability, "negative_binomial_quantile"));
  if (mean == 0 || probability == 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  const size_t maximum = SIZE_MAX;
  if (probability == 1) {
    *out = maximum;
    return DATAMUNGE_OK;
  }
  size_t lo = 0, hi = 1;
  while (hi < maximum && !negative_binomial_reaches(hi, probability, mean, precision)) {
    lo = hi + 1;
    hi = hi > maximum / 2 ? maximum : hi * 2;
  }
  while (lo < hi) {
    const size_t k = lo + (hi - lo) / 2;
    if (negative_binomial_reaches(k, probability, mean, precision))
      hi = k;
    else
      lo = k + 1;
  }
  *out = lo;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_beta_binomial_pmf(size_t k, size_t trials, double alpha, double beta, double* out) {
  DATAMUNGE_TRY(check_beta_binomial(alpha, beta));
  if (k > trials) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (k > trials - k) {
    k = trials - k;
    const double t = alpha;
    alpha = beta;
    beta = t;
  }
  if (k <= 128) {
    long double mass = beta_binomial_zero(trials, alpha, beta);
    for (size_t i = 0; i < k; ++i) mass += beta_binomial_log_step(i, trials, alpha, beta);
    *out = (double)expl(mass);
    return DATAMUNGE_OK;
  }
  const long double x = (long double)k, y = (long double)(trials - k);
  const long double result = -datamunge_random_count_log_beta(x + 1, y + 1) - logl(x + y + 1) +
                             datamunge_random_gamma_increment(alpha, x) + datamunge_random_gamma_increment(beta, y) -
                             datamunge_random_gamma_increment((long double)alpha + beta, x + y);
  const long double e = expl(result);
  *out = (double)(e < 0.0L ? 0.0L : (1.0L < e ? 1.0L : e));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_beta_binomial_cdf(size_t k, size_t trials, double alpha, double beta,
                                                    int lower_tail, double* out) {
  DATAMUNGE_TRY(check_beta_binomial(alpha, beta));
  lower_tail = lower_tail != 0;
  if (k >= trials) {
    *out = (double)lower_tail;
    return DATAMUNGE_OK;
  }
  if (!lower_tail) {
    k = trials - k - 1;
    const double t = alpha;
    alpha = beta;
    beta = t;
  }
  long double mass = beta_binomial_zero(trials, alpha, beta);
  long double sum = expl(mass);
  for (size_t i = 0; i < k; ++i) {
    mass += beta_binomial_log_step(i, trials, alpha, beta);
    sum += expl(mass);
  }
  *out = (double)(sum < 1.0L ? sum : 1.0L);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_beta_binomial_quantile(double probability, size_t trials, double alpha, double beta,
                                                         size_t* out) {
  DATAMUNGE_TRY(check_beta_binomial(alpha, beta));
  DATAMUNGE_TRY(datamunge_random_require_probability(probability, "beta_binomial_quantile"));
  if (probability == 0) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  if (probability == 1) {
    *out = trials;
    return DATAMUNGE_OK;
  }
  const int reverse = probability > .5;
  if (reverse) {
    const double t = alpha;
    alpha = beta;
    beta = t;
  }
  long double mass = beta_binomial_zero(trials, alpha, beta);
  long double sum = 0;
  for (size_t i = 0; i < trials; ++i) {
    sum += expl(mass);
    if (reverse ? (double)(1 - sum) < probability : (double)sum >= probability) {
      *out = reverse ? trials - i : i;
      return DATAMUNGE_OK;
    }
    mass += beta_binomial_log_step(i, trials, alpha, beta);
  }
  *out = reverse ? 0 : trials;
  return DATAMUNGE_OK;
}
