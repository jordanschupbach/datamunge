/** @file variance_test.c
 *  @brief Checked sample variances, F tails and the bisection F quantile of var.test(). */
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/variance_test.h>

#include <math.h>

/** @brief Positive finite sample variance of at least two finite observations. */
static datamunge_status sample_variance(const double* x, size_t n, double* out) {
  datamunge_stats_TestMoments m = {0, 0};
  double v;
  DATAMUNGE_TRY(datamunge_stats_detail_test_moments(x, n, &m));
  v = (double)m.variance;
  if (!(v > 0) || !isfinite(v))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "f_test_variance: positive finite variances required");
  *out = v;
  return DATAMUNGE_OK;
}

/** @brief Inverts a lower F tail with a zero lower bracket (bisection until the bracket stops moving). */
static datamunge_status lower_f_quantile(double p, double df1, double df2, double* out) {
  double lo = 0, hi = 1, c = 0;
  int i;
  for (;;) {
    DATAMUNGE_TRY(datamunge_random_f_cdf(hi, df1, df2, &c));
    if (!(c < p)) break;
    hi *= 2;
  }
  for (i = 0; i < 200; ++i) {
    const double mid = lo + (hi - lo) / 2;
    if (mid == lo || mid == hi) break;
    DATAMUNGE_TRY(datamunge_random_f_cdf(mid, df1, df2, &c));
    if (c < p)
      lo = mid;
    else
      hi = mid;
  }
  *out = lo + (hi - lo) / 2;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_f_test_variance(const double* x, size_t nx, const double* y, size_t ny,
                                                 datamunge_stats_Alternative alternative, double conf_level,
                                                 datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double df1, df2, vx = 0, vy = 0, estimate, upper = 0, lower = 0, alpha, q = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  if (nx < 2 || ny < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "f_test_variance: each sample needs at least 2 observations");
  df1 = (double)(nx - 1);
  df2 = (double)(ny - 1);
  DATAMUNGE_TRY(sample_variance(x, nx, &vx));
  DATAMUNGE_TRY(sample_variance(y, ny, &vy));
  estimate = vx / vy;

  result.statistic = estimate;
  result.parameter1 = df1;
  result.parameter2 = df2;
  result.estimate1 = estimate;
  result.alternative = alternative;

  DATAMUNGE_TRY(datamunge_stats_detail_f_test_survival(estimate, df1, df2, &upper));
  DATAMUNGE_TRY(datamunge_stats_detail_f_test_survival(1 / estimate, df2, df1, &lower));
  alpha = 1.0 - conf_level;
  result.has_conf_int = 1;
  switch (alternative) {
    case DATAMUNGE_STATS_ALTERNATIVE_LESS:
      result.p_value = lower;
      result.conf_int_lower = 0.0;
      DATAMUNGE_TRY(lower_f_quantile(alpha, df1, df2, &q));
      result.conf_int_upper = estimate / q;
      break;
    case DATAMUNGE_STATS_ALTERNATIVE_GREATER:
      result.p_value = upper;
      DATAMUNGE_TRY(lower_f_quantile(alpha, df2, df1, &q));
      result.conf_int_lower = estimate * q;
      result.conf_int_upper = INFINITY;
      break;
    case DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED:
    default:
      result.p_value = 2.0 * (upper < lower ? upper : lower);
      DATAMUNGE_TRY(lower_f_quantile(.5 * alpha, df2, df1, &q));
      result.conf_int_lower = estimate * q;
      DATAMUNGE_TRY(lower_f_quantile(.5 * alpha, df1, df2, &q));
      result.conf_int_upper = estimate / q;
      break;
  }
  if (result.p_value > 1.0) result.p_value = 1.0;
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(
      &result, datamunge_text_of("F test to compare two variances")));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}
