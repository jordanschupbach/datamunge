/** @file test_common.c
 *  @brief Finite-domain checks and tails shared by the classical tests (test_common.h). */
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>
#include <math.h>

/** @brief std::clamp(v, lo, hi) as std::min(std::max(v, lo), hi). */
static double tc_clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

datamunge_status datamunge_stats_detail_check_alternative(datamunge_stats_Alternative a) {
  if (a != DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED && a != DATAMUNGE_STATS_ALTERNATIVE_LESS &&
      a != DATAMUNGE_STATS_ALTERNATIVE_GREATER)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypothesis test: invalid alternative");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_check_confidence(double level) {
  if (!isfinite(level) || !(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypothesis test: require 0 < conf_level < 1");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_check_sample(const double* x, size_t n, size_t minimum) {
  size_t i;
  if (n < minimum) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypothesis test: too few observations");
  for (i = 0; i < n; ++i)
    if (!isfinite(x[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypothesis test: observations must be finite");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_test_moments(const double* x, size_t n, datamunge_stats_TestMoments* out) {
  long double mean = 0, ss = 0;
  size_t      i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, n, 2));
  for (i = 0; i < n; ++i) mean += (long double)x[i] / (long double)n;
  for (i = 0; i < n; ++i) {
    const long double d = x[i] - mean;
    ss += d * d;
  }
  out->mean     = mean;
  out->variance = ss / (long double)(n - 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_normal_test_p(double z, datamunge_stats_Alternative a, double* out) {
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(a));
  if (a == DATAMUNGE_STATS_ALTERNATIVE_LESS) *out = .5 * erfc(-z / sqrt(2.0));
  else if (a == DATAMUNGE_STATS_ALTERNATIVE_GREATER) *out = .5 * erfc(z / sqrt(2.0));
  else *out = erfc(fabs(z) / sqrt(2.0));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_student_test_p(double t, double df, datamunge_stats_Alternative a,
                                                       double* out) {
  double c = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(a));
  if (a == DATAMUNGE_STATS_ALTERNATIVE_LESS) return datamunge_random_student_t_cdf(t, df, out);
  if (a == DATAMUNGE_STATS_ALTERNATIVE_GREATER) return datamunge_random_student_t_cdf(-t, df, out);
  DATAMUNGE_TRY(datamunge_random_student_t_cdf(-fabs(t), df, &c));
  c    = 2 * c;
  *out = c < 1.0 ? c : 1.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_detail_f_test_survival(double x, double df1, double df2, double* out) {
  double z;
  if (isinf(x)) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  z = (double)(df2 / ((long double)df2 + (long double)df1 * x));
  return datamunge_random_regularized_incomplete_beta(.5 * df2, .5 * df1, z, out);
}

double datamunge_stats_detail_chi_squared_test_survival(double x, double df) {
  double a, z;
  if (isinf(x)) return 0;
  a = .5 * df;
  z = .5 * x;
  if (z == 0) return 1;
  return tc_clamp(z < a + 1 ? 1 - datamunge_random_incomplete_gamma_series(a, z) : datamunge_random_incomplete_gamma_cf(a, z),
                  0.0, 1.0);
}

long double datamunge_stats_detail_test_log_choose(size_t n, size_t k) {
  return lgammal((long double)n + 1) - lgammal((long double)k + 1) - lgammal((long double)(n - k) + 1);
}

/** @brief log of the binomial pmf at @p k in long double. */
static long double tc_log_pmf(size_t n, size_t k, double p) {
  return datamunge_stats_detail_test_log_choose(n, k) + (long double)k * logl((long double)p) +
         (long double)(n - k) * log1pl(-(long double)p);
}

datamunge_status datamunge_stats_detail_binomial_test_p(size_t x, size_t n, double p, datamunge_stats_Alternative a,
                                                        double* out) {
  long double threshold, sum = 0;
  size_t      k;
  if (p == 0) {
    *out = a == DATAMUNGE_STATS_ALTERNATIVE_LESS || x == 0 ? 1 : 0;
    return DATAMUNGE_OK;
  }
  if (p == 1) {
    *out = a == DATAMUNGE_STATS_ALTERNATIVE_GREATER || x == n ? 1 : 0;
    return DATAMUNGE_OK;
  }
  if (a == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    if (x == n) {
      *out = 1;
      return DATAMUNGE_OK;
    }
    return datamunge_random_regularized_incomplete_beta((double)(n - x), (double)(x + 1), 1 - p, out);
  }
  if (a == DATAMUNGE_STATS_ALTERNATIVE_GREATER) {
    if (x == 0) {
      *out = 1;
      return DATAMUNGE_OK;
    }
    return datamunge_random_regularized_incomplete_beta((double)x, (double)(n - x + 1), p, out);
  }
  threshold = tc_log_pmf(n, x, p) + log1pl(1e-7L);
  for (k = 0;; ++k) {
    const long double lp = tc_log_pmf(n, k, p);
    if (lp <= threshold) sum += expl(lp);
    if (k == n) break;
  }
  *out = tc_clamp((double)sum, 0.0, 1.0);
  return DATAMUNGE_OK;
}
