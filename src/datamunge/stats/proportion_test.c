/** @file proportion_test.c
 *  @brief Score, exact and trend inference for proportions and Poisson rates. */
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/proportion_test.h>

#include <float.h>
#include <math.h>

/** @brief -1, 0 or 1 by sign. */
static double sign_of(double v) {
  return (double)((v > 0.0) - (v < 0.0));
}

/** @brief std::clamp(v, lo, hi) for lo <= hi. */
static double clamp_d(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief Standard normal quantile. */
static datamunge_status std_normal_quantile(double p, double* out) {
  return datamunge_random_normal_quantile(p, 0.0, 1.0, out);
}

/** @brief Sets the label and moves @p result into @p out. */
static datamunge_status commit(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* result,
                               const char* method) {
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
  return DATAMUNGE_OK;
}

/** @brief Uncorrected Wilson score interval for x successes of n trials. */
static void wilson_interval(double x, double n, double z, double* lower, double* upper) {
  const double p_hat = x / n;
  const double denom = 1.0 + z * z / n;
  const double center = (p_hat + z * z / (2.0 * n)) / denom;
  const double half = z * sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n)) / denom;
  *lower = clamp_d(center - half, 0.0, 1.0);
  *upper = clamp_d(center + half, 0.0, 1.0);
}

/** @brief Inverts a beta CDF with 200 bisection steps. */
static datamunge_status beta_quantile(double target, double a, double b, double* out) {
  double lo = 0.0, hi = 1.0, v = 0;
  int i;
  for (i = 0; i < 200; ++i) {
    const double mid = 0.5 * (lo + hi);
    DATAMUNGE_TRY(datamunge_random_regularized_incomplete_beta(a, b, mid, &v));
    if (v < target)
      lo = mid;
    else
      hi = mid;
  }
  *out = 0.5 * (lo + hi);
  return DATAMUNGE_OK;
}

/** @brief Positive finite exposure. */
static datamunge_status check_exposure(double exposure) {
  if (!(exposure > 0) || !isfinite(exposure))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Poisson rate interval: exposure must be positive and finite");
  return DATAMUNGE_OK;
}

/** @brief Beta-odds lower-tail quantile, evaluated on the stable side of one half. */
static datamunge_status beta_lower_odds(double tail, double a, double b, long double* out) {
  double v = 0, lo = 0, hi = .5, log_beta;
  int i;
  DATAMUNGE_TRY(datamunge_random_regularized_incomplete_beta(a, b, .5, &v));
  if (v >= tail) {
    double q = 0;
    long double p;
    DATAMUNGE_TRY(beta_quantile(tail, a, b, &q));
    p = q;
    *out = p / (1 - p);
    return DATAMUNGE_OK;
  }
  log_beta = datamunge_random_log_beta(a, b);
  for (i = 0; i < 200; ++i) {
    const double mid = .5 * (lo + hi);
    const double log_density = a * log1p(-mid) + b * log(mid) - log_beta;
    double probability;
    if (mid > (b + 1) / (a + b + 2)) {
      probability = exp(log_density) * datamunge_random_incomplete_beta_cf_f64(a, b, 1 - mid, 200) / a;
    } else {
      DATAMUNGE_TRY(datamunge_random_regularized_incomplete_beta(b, a, mid, &v));
      probability = 1 - v;
    }
    if (probability > tail)
      lo = mid;
    else
      hi = mid;
  }
  {
    const long double complement = .5 * (lo + hi);
    *out = (1 - complement) / complement;
  }
  return DATAMUNGE_OK;
}

/** @brief Widened binomial counts. */
typedef struct RiskSample {
  long double successes;
  long double failures;
  long double size;
} RiskSample;

/** @brief Signed constrained score for a risk ratio at most one. */
static long double risk_ratio_z(const RiskSample* first, const RiskSample* second, long double log_ratio) {
  const long double ratio = expl(log_ratio);
  const long double gap = -expm1l(log_ratio);
  const long double successes = first->successes + second->successes;
  const long double a = ratio * (first->size + second->size);
  const long double u = gap * (successes + second->failures) - ratio * (first->failures + second->failures);
  const long double d = gap * second->failures;
  const long double discriminant = sqrtl(u * u + 4 * a * d);
  const long double risk2 = 2 * successes / (a + successes + d + discriminant);
  const long double failure2 = u < 0 ? (discriminant - u) / (2 * a) : d == 0 ? 0 : (2 * d) / (discriminant + u);
  const long double risk1 = ratio * risk2;
  const long double failure1 = gap + ratio * failure2;
  const long double variance = risk1 * failure1 / first->size + ratio * ratio * risk2 * failure2 / second->size;
  const long double residual =
      first->successes > first->failures && second->successes > second->failures
          ? gap + fmal(ratio, second->failures / second->size, -first->failures / first->size)
          : fmal(-ratio, second->successes / second->size, first->successes / first->size);
  return variance == 0 ? 0 : residual / sqrtl(variance);
}

/** @brief Midpoint of two long doubles without overflow (from the P0811R3 specification). */
static long double midpoint_ld(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Inverts the upper-tail score to the lower log ratio bound. */
static long double lower_risk_ratio(const RiskSample* first, const RiskSample* second, long double accepted_log_ratio,
                                    long double critical) {
  long double lo = -512.L, hi = accepted_log_ratio;
  int i;
  for (i = 0; i < 160; ++i) {
    const long double mid = midpoint_ld(lo, hi);
    long double z;
    if (mid == lo || mid == hi) break;
    z = mid <= 0 ? risk_ratio_z(first, second, mid) : -risk_ratio_z(second, first, -mid);
    if (z > critical)
      lo = mid;
    else
      hi = mid;
  }
  return midpoint_ld(lo, hi);
}

datamunge_status datamunge_stats_proportion_test_one_sample(size_t successes, size_t n, double p,
                                                            datamunge_stats_Alternative alternative, int correct,
                                                            double conf_level,
                                                            datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double x, nd, p_hat, diff, yates, se, z, alpha, crit = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  if (!isfinite(p) || p < 0 || p > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion test: invalid null probability");
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion_test_one_sample: n must be > 0");
  if (successes > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion_test_one_sample: successes must be <= n");
  x = (double)successes;
  nd = (double)n;
  p_hat = x / nd;
  diff = p_hat - p;
  if (correct) {
    const double h = 0.5 / nd, f = fabs(diff);
    yates = f < h ? f : h;
  } else {
    yates = 0.0;
  }
  if (p == 0 || p == 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "proportion_test: require 0 < null p < 1; use binomial_test for endpoints");
  se = sqrt(p * (1.0 - p) / nd);
  z = (diff - sign_of(diff) * yates) / se;
  result.statistic = z * z;
  result.parameter1 = 1.0;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z, alternative, &result.p_value));
  result.estimate1 = p_hat;
  result.alternative = alternative;
  alpha = 1.0 - conf_level;
  result.has_conf_int = 1;
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) {
    DATAMUNGE_TRY(std_normal_quantile(1.0 - 0.5 * alpha, &crit));
    wilson_interval(x, nd, crit, &result.conf_int_lower, &result.conf_int_upper);
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    DATAMUNGE_TRY(std_normal_quantile(conf_level, &crit));
    wilson_interval(x, nd, crit, &result.conf_int_lower, &result.conf_int_upper);
    result.conf_int_lower = 0.0;
  } else {
    DATAMUNGE_TRY(std_normal_quantile(conf_level, &crit));
    wilson_interval(x, nd, crit, &result.conf_int_lower, &result.conf_int_upper);
    result.conf_int_upper = 1.0;
  }
  return commit(out, &result,
                correct ? "1-sample proportions test with continuity correction" : "1-sample proportions test");
}

datamunge_status datamunge_stats_proportion_test_two_sample(size_t successes1, size_t n1, size_t successes2, size_t n2,
                                                            datamunge_stats_Alternative alternative, int correct,
                                                            double conf_level,
                                                            datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double x1, n1d, x2, n2d, p1, p2, p_pool, diff, inv_n_sum, yates, se_pooled, z, alpha, se_unpooled, correction;
  double crit = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  if (n1 == 0 || n2 == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion_test_two_sample: n1 and n2 must be > 0");
  if (successes1 > n1 || successes2 > n2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion_test_two_sample: successes must be <= n");
  x1 = (double)successes1;
  n1d = (double)n1;
  x2 = (double)successes2;
  n2d = (double)n2;
  p1 = x1 / n1d;
  p2 = x2 / n2d;
  p_pool = (x1 + x2) / (n1d + n2d);
  diff = p1 - p2;
  inv_n_sum = 1.0 / n1d + 1.0 / n2d;
  if (correct) {
    const double h = 0.5 * inv_n_sum, f = fabs(diff);
    yates = f < h ? f : h;
  } else {
    yates = 0.0;
  }
  se_pooled = sqrt(p_pool * (1.0 - p_pool) * inv_n_sum);
  z = se_pooled > 0 ? (diff - sign_of(diff) * yates) / se_pooled : 0;
  result.statistic = z * z;
  result.parameter1 = 1.0;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z, alternative, &result.p_value));
  result.estimate1 = p1;
  result.estimate2 = p2;
  result.alternative = alternative;
  alpha = 1.0 - conf_level;
  se_unpooled = sqrt(p1 * (1.0 - p1) / n1d + p2 * (1.0 - p2) / n2d);
  correction = correct ? 0.5 * inv_n_sum : 0.0;
  result.has_conf_int = 1;
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) {
    double half;
    DATAMUNGE_TRY(std_normal_quantile(1.0 - 0.5 * alpha, &crit));
    half = crit * se_unpooled + correction;
    result.conf_int_lower = clamp_d(diff - half, -1.0, 1.0);
    result.conf_int_upper = clamp_d(diff + half, -1.0, 1.0);
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    DATAMUNGE_TRY(std_normal_quantile(conf_level, &crit));
    result.conf_int_lower = -1.0;
    result.conf_int_upper = clamp_d(diff + crit * se_unpooled + correction, -1.0, 1.0);
  } else {
    DATAMUNGE_TRY(std_normal_quantile(conf_level, &crit));
    result.conf_int_lower = clamp_d(diff - crit * se_unpooled - correction, -1.0, 1.0);
    result.conf_int_upper = 1.0;
  }
  return commit(out, &result,
                correct ? "2-sample test for equality of proportions with continuity correction"
                        : "2-sample test for equality of proportions");
}

datamunge_status datamunge_stats_binomial_test(size_t successes, size_t n, double p,
                                               datamunge_stats_Alternative alternative, double conf_level,
                                               datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double alpha, x, nd;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  if (!isfinite(p) || p < 0 || p > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proportion test: invalid null probability");
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binomial_test: n must be > 0");
  if (successes > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binomial_test: successes must be <= n");
  result.statistic = (double)successes;
  result.parameter1 = (double)n;
  result.estimate1 = (double)successes / (double)n;
  result.alternative = alternative;
  DATAMUNGE_TRY(datamunge_stats_detail_binomial_test_p(successes, n, p, alternative, &result.p_value));
  alpha = 1.0 - conf_level;
  result.has_conf_int = 1;
  x = (double)successes;
  nd = (double)n;
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) {
    if (successes == 0)
      result.conf_int_lower = 0.0;
    else
      DATAMUNGE_TRY(beta_quantile(0.5 * alpha, x, nd - x + 1.0, &result.conf_int_lower));
    if (successes == n)
      result.conf_int_upper = 1.0;
    else
      DATAMUNGE_TRY(beta_quantile(1.0 - 0.5 * alpha, x + 1.0, nd - x, &result.conf_int_upper));
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    result.conf_int_lower = 0.0;
    if (successes == n)
      result.conf_int_upper = 1.0;
    else
      DATAMUNGE_TRY(beta_quantile(conf_level, x + 1.0, nd - x, &result.conf_int_upper));
  } else {
    if (successes == 0)
      result.conf_int_lower = 0.0;
    else
      DATAMUNGE_TRY(beta_quantile(1.0 - conf_level, x, nd - x + 1.0, &result.conf_int_lower));
    result.conf_int_upper = 1.0;
  }
  return commit(out, &result, "Exact binomial test");
}

datamunge_status datamunge_stats_newcombe_difference_interval(size_t successes1, size_t n1, size_t successes2,
                                                              size_t n2, double confidence_level,
                                                              datamunge_stats_ProportionDifferenceInterval* out) {
  double p1, p2, z = 0, lower1, upper1, lower2, upper2, difference, lo, hi;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  if (n1 == 0 || n2 == 0 || successes1 > n1 || successes2 > n2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "newcombe_difference_interval: invalid counts");
  p1 = (double)successes1 / (double)n1;
  p2 = (double)successes2 / (double)n2;
  DATAMUNGE_TRY(std_normal_quantile((1 - confidence_level) / 2, &z));
  z = -z;
  wilson_interval((double)successes1, (double)n1, z, &lower1, &upper1);
  wilson_interval((double)successes2, (double)n2, z, &lower2, &upper2);
  difference = p1 - p2;
  lo = difference - hypot(p1 - lower1, upper2 - p2);
  hi = difference + hypot(upper1 - p1, p2 - lower2);
  out->difference = difference;
  out->lower = -1. < lo ? lo : -1.;
  out->upper = hi < 1. ? hi : 1.;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_risk_ratio_score_interval(size_t successes1, size_t n1, size_t successes2, size_t n2,
                                                           double confidence_level,
                                                           datamunge_stats_RiskRatioInterval* out) {
  RiskSample first, second;
  long double estimate, center, lower, upper;
  double critical = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  if (n1 == 0 || n2 == 0 || successes1 > n1 || successes2 > n2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "risk_ratio_score_interval: invalid counts");
  if (successes1 == 0 && successes2 == 0) {
    out->has_estimate = 0;
    out->estimate = 0;
    out->lower = 0;
    out->upper = INFINITY;
    return DATAMUNGE_OK;
  }
  first.successes = (long double)successes1;
  first.failures = (long double)(n1 - successes1);
  first.size = (long double)n1;
  second.successes = (long double)successes2;
  second.failures = (long double)(n2 - successes2);
  second.size = (long double)n2;
  estimate = (first.successes / first.size) / (second.successes / second.size);
  center = successes1 == 0 ? -512.L : successes2 == 0 ? 512.L : logl(estimate);
  DATAMUNGE_TRY(std_normal_quantile((1 - confidence_level) / 2, &critical));
  critical = -critical;
  out->has_estimate = 1;
  if (critical == 0) {
    out->estimate = (double)estimate;
    out->lower = (double)estimate;
    out->upper = (double)estimate;
    return DATAMUNGE_OK;
  }
  lower = successes1 == 0 ? 0 : expl(lower_risk_ratio(&first, &second, center, critical));
  upper = successes2 == 0 ? (long double)INFINITY : expl(-lower_risk_ratio(&second, &first, -center, critical));
  out->estimate = (double)estimate;
  out->lower = (double)lower;
  out->upper = (double)upper;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_poisson_rate_interval(size_t events, double exposure, double confidence_level,
                                                       datamunge_stats_PoissonRateInterval* out) {
  double tail, count, lower = 0, upper = 0;
  DATAMUNGE_TRY(check_exposure(exposure));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  tail = (1 - confidence_level) / 2;
  count = (double)events;
  if (events != 0) DATAMUNGE_TRY(datamunge_random_gamma_quantile(tail, count, 1.0, 1, &lower));
  DATAMUNGE_TRY(datamunge_random_gamma_quantile(tail, count + 1, 1, 0, &upper));
  out->has_estimate = 1;
  out->estimate = count / exposure;
  out->lower = lower / exposure;
  out->upper = upper / exposure;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_poisson_rate_ratio_interval(size_t events1, double exposure1, size_t events2,
                                                             double exposure2, double confidence_level,
                                                             datamunge_stats_PoissonRateInterval* out) {
  double tail, first, second, estimate, lower, upper;
  long double log_exposure_ratio, odds = 0;
  DATAMUNGE_TRY(check_exposure(exposure1));
  DATAMUNGE_TRY(check_exposure(exposure2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  if (events1 == 0 && events2 == 0) {
    out->has_estimate = 0;
    out->estimate = 0;
    out->lower = 0;
    out->upper = INFINITY;
    return DATAMUNGE_OK;
  }
  tail = (1 - confidence_level) / 2;
  first = (double)events1;
  second = (double)events2;
  log_exposure_ratio = logl((long double)exposure2) - logl((long double)exposure1);
  estimate = events1 == 0   ? 0.0
             : events2 == 0 ? INFINITY
                            : (double)expl(log_exposure_ratio + logl((long double)events1 / (long double)events2));
  if (events1 == 0) {
    lower = 0;
  } else {
    DATAMUNGE_TRY(beta_lower_odds(tail, first, second + 1, &odds));
    lower = (double)expl(log_exposure_ratio + logl(odds));
  }
  if (events2 == 0) {
    upper = INFINITY;
  } else {
    DATAMUNGE_TRY(beta_lower_odds(tail, second, first + 1, &odds));
    upper = (double)expl(log_exposure_ratio - logl(odds));
  }
  out->has_estimate = 1;
  out->estimate = estimate;
  out->lower = lower;
  out->upper = upper;
  return DATAMUNGE_OK;
}

/** @brief Scaled score of category i (1-based spacing without scores). */
static long double category_score(const double* scores, size_t n_scores, size_t i, long double scale) {
  return (n_scores == 0 ? (long double)(i + 1) : (long double)scores[i]) / scale;
}

datamunge_status datamunge_stats_cochran_armitage_test(const size_t* successes, size_t n_successes,
                                                       const size_t* trials, size_t n_trials, const double* scores,
                                                       size_t n_scores, datamunge_stats_Alternative alternative,
                                                       datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  long double scale, origin, positive = 0, negative = 0, weighted_score = 0, total, success_probability;
  long double failure_probability, center, sum_squares = 0, numerator = 0;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (n_trials < 2 || n_successes != n_trials || (n_scores != 0 && n_scores != n_trials))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cochran_armitage_test: mismatched inputs or too few groups");
  scale = n_scores == 0 ? (long double)n_trials : 0;
  for (i = 0; i < n_scores; ++i) {
    long double magnitude;
    if (!isfinite(scores[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cochran_armitage_test: scores must be finite");
    magnitude = fabsl((long double)scores[i]);
    scale = scale < magnitude ? magnitude : scale;
  }
  if (scale == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cochran_armitage_test: scores must vary");
  origin = category_score(scores, n_scores, 0, scale);
  for (i = 0; i < n_trials; ++i) {
    if (trials[i] == 0 || successes[i] > trials[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cochran_armitage_test: invalid counts");
    positive += successes[i];
    negative += trials[i] - successes[i];
    weighted_score += trials[i] * (category_score(scores, n_scores, i, scale) - origin);
  }
  if (!(positive > 0 && negative > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cochran_armitage_test: outcomes must vary");
  total = positive + negative;
  success_probability = positive / total;
  failure_probability = negative / total;
  center = weighted_score / total;
  for (i = 0; i < n_trials; ++i) {
    const long double centered_score = (category_score(scores, n_scores, i, scale) - origin) - center;
    long double residual;
    sum_squares += trials[i] * centered_score * centered_score;
    residual = failure_probability * successes[i] - success_probability * (trials[i] - successes[i]);
    numerator += centered_score * residual;
  }
  if (!(sum_squares > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cochran_armitage_test: scores must vary");
  result.statistic = (double)(numerator / sqrtl(success_probability * failure_probability * sum_squares));
  result.alternative = alternative;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(result.statistic, alternative, &result.p_value));
  return commit(out, &result, "Cochran-Armitage trend test");
}
