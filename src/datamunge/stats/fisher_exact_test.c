/** @file fisher_exact_test.c
 *  @brief Conditional hypergeometric sums of Fisher's exact 2x2 test (long double). */
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/fisher_exact_test.h>

#include <math.h>
#include <stdint.h>

/** @brief Conditional log probability of k with fixed margins. */
static long double log_pmf(size_t total, size_t row1, size_t col1, size_t k) {
  return datamunge_stats_detail_test_log_choose(col1, k) + datamunge_stats_detail_test_log_choose(total - col1, row1 - k) -
         datamunge_stats_detail_test_log_choose(total, row1);
}

datamunge_status datamunge_stats_fisher_exact_test_2x2(size_t a, size_t b, size_t c, size_t d,
                                                       datamunge_stats_Alternative alternative,
                                                       datamunge_stats_HypothesisTestResult* out) {
  const size_t counts[4] = {a, b, c, d};
  size_t total = 0, row1, col1, lo, hi, k, i;
  long double threshold, sum = 0, numerator, denominator;
  double p;
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  for (i = 0; i < 4; ++i) {
    if (counts[i] > SIZE_MAX - total)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fisher_exact_test_2x2: count total overflow");
    total += counts[i];
  }
  row1 = a + b;
  col1 = a + c;
  lo = row1 > total - col1 ? row1 - (total - col1) : 0;
  hi = col1 < row1 ? col1 : row1;
  threshold = log_pmf(total, row1, col1, a) + log1pl(1e-7L);
  for (k = lo;; ++k) {
    const long double lp = log_pmf(total, row1, col1, k);
    if ((alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS && k <= a) ||
        (alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER && k >= a) ||
        (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED && lp <= threshold))
      sum += expl(lp);
    if (k == hi) break;
  }
  result.statistic = (double)a;
  result.alternative = alternative;
  numerator = (long double)a * d;
  denominator = (long double)b * c;
  result.estimate1 = denominator > 0 ? (double)(numerator / denominator) : numerator > 0 ? INFINITY : NAN;
  p = (double)sum;
  {
    const double t = p < 0.0 ? 0.0 : p;
    result.p_value = 1.0 < t ? 1.0 : t;
  }
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(
      &result, datamunge_text_of("Fisher's Exact Test for Count Data")));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}
