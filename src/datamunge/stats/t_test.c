/** @file t_test.c
 *  @brief Classical t test statistics, domain checks and stable probabilities. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/t_test.h>

#include <math.h>
#include <string.h>

/** @brief Sample moments and count used by t statistics. */
typedef struct MeanVar {
  double mean;
  double variance;
  size_t n;
} MeanVar;

/** @brief Checked sample moments (at least two observations). */
static datamunge_status mean_variance(const double* x, size_t n, MeanVar* out) {
  datamunge_stats_TestMoments m = {0, 0};
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t_test: need at least 2 observations");
  DATAMUNGE_TRY(datamunge_stats_detail_test_moments(x, n, &m));
  out->mean = (double)m.mean;
  out->variance = (double)m.variance;
  out->n = n;
  return DATAMUNGE_OK;
}

/** @brief Writes Student confidence bounds into @p result. */
static datamunge_status fill_ci(datamunge_stats_HypothesisTestResult* result, double estimate, double se, double df,
                                double conf_level, datamunge_stats_Alternative alternative) {
  double crit = 0;
  result->has_conf_int = 1;
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) {
    DATAMUNGE_TRY(datamunge_random_student_t_quantile(1.0 - 0.5 * (1.0 - conf_level), df, &crit));
    result->conf_int_lower = estimate - crit * se;
    result->conf_int_upper = estimate + crit * se;
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    DATAMUNGE_TRY(datamunge_random_student_t_quantile(conf_level, df, &crit));
    result->conf_int_lower = -INFINITY;
    result->conf_int_upper = estimate + crit * se;
  } else {
    DATAMUNGE_TRY(datamunge_random_student_t_quantile(conf_level, df, &crit));
    result->conf_int_lower = estimate - crit * se;
    result->conf_int_upper = INFINITY;
  }
  return DATAMUNGE_OK;
}

/** @brief Replaces @p out with @p r (numeric fields) and the method label @p method. */
static datamunge_status commit(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* r,
                               const char* method) {
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(r, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_t_test_one_sample(const double* x, size_t n, double mu,
                                                   datamunge_stats_Alternative alternative, double conf_level,
                                                   datamunge_stats_HypothesisTestResult* out) {
  MeanVar mv = {0, 0, 0};
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  if (!isfinite(mu)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t_test: mu must be finite");
  DATAMUNGE_TRY(mean_variance(x, n, &mv));
  {
    const double se = sqrt(mv.variance / (double)mv.n);
    double df, t;
    if (!(se > 0) || !isfinite(se))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t_test: standard error must be positive and finite");
    df = (double)(mv.n - 1);
    t = (mv.mean - mu) / se;
    result.statistic = t;
    result.parameter1 = df;
    DATAMUNGE_TRY(datamunge_stats_detail_student_test_p(t, df, alternative, &result.p_value));
    result.estimate1 = mv.mean;
    result.alternative = alternative;
    DATAMUNGE_TRY(fill_ci(&result, mv.mean, se, df, conf_level, alternative));
  }
  return commit(out, &result, "One Sample t-test");
}

datamunge_status datamunge_stats_t_test_two_sample(const double* x, size_t nx, const double* y, size_t ny,
                                                   int equal_variance, datamunge_stats_Alternative alternative,
                                                   double conf_level, datamunge_stats_HypothesisTestResult* out) {
  MeanVar mx = {0, 0, 0}, my = {0, 0, 0};
  double n1, n2, se, df, estimate, t;
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  DATAMUNGE_TRY(mean_variance(x, nx, &mx));
  DATAMUNGE_TRY(mean_variance(y, ny, &my));
  n1 = (double)mx.n;
  n2 = (double)my.n;
  if (equal_variance) {
    const double pooled_var = ((n1 - 1.0) * mx.variance + (n2 - 1.0) * my.variance) / (n1 + n2 - 2.0);
    se = sqrt(pooled_var * (1.0 / n1 + 1.0 / n2));
    df = n1 + n2 - 2.0;
  } else {
    const double v1 = mx.variance / n1;
    const double v2 = my.variance / n2;
    double w1, w2;
    se = sqrt(v1 + v2);
    w1 = v1 / (v1 + v2);
    w2 = v2 / (v1 + v2);
    df = 1 / (w1 * w1 / (n1 - 1) + w2 * w2 / (n2 - 1));
  }
  if (!(se > 0) || !isfinite(se) || !isfinite(df))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t_test: standard error must be positive and finite");
  estimate = mx.mean - my.mean;
  if (!isfinite(estimate)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t_test: mean difference overflow");
  t = estimate / se;
  result.statistic = t;
  result.parameter1 = df;
  DATAMUNGE_TRY(datamunge_stats_detail_student_test_p(t, df, alternative, &result.p_value));
  result.estimate1 = mx.mean;
  result.estimate2 = my.mean;
  result.alternative = alternative;
  DATAMUNGE_TRY(fill_ci(&result, estimate, se, df, conf_level, alternative));
  return commit(out, &result, equal_variance ? "Two Sample t-test" : "Welch Two Sample t-test");
}

datamunge_status datamunge_stats_t_test_paired(const double* x, const double* y, size_t nx, size_t ny,
                                               datamunge_stats_Alternative alternative, double conf_level,
                                               datamunge_stats_HypothesisTestResult* out) {
  double* diff;
  size_t i;
  datamunge_status status;
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  if (nx != ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t_test_paired: x and y must have the same length");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 2));
  diff = (double*)datamunge_alloc(nx * sizeof(double));
  if (!diff) return datamunge_error(DATAMUNGE_NO_MEMORY, "t_test_paired: out of memory");
  for (i = 0; i < nx; ++i) diff[i] = x[i] - y[i];
  status = datamunge_stats_t_test_one_sample(diff, nx, 0.0, alternative, conf_level, &result);
  datamunge_free(diff);
  if (status != DATAMUNGE_OK) {
    datamunge_stats_HypothesisTestResult_clear(&result);
    return status;
  }
  status = datamunge_stats_HypothesisTestResult_set_method(&result, datamunge_text_of("Paired t-test"));
  if (status != DATAMUNGE_OK) {
    datamunge_stats_HypothesisTestResult_clear(&result);
    return status;
  }
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}
