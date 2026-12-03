/** @file wilcoxon_test.c
 *  @brief Rank sums, tie-corrected variances and normal tails of the Wilcoxon tests. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/wilcoxon_test.h>

#include <math.h>
#include <string.h>

/** @brief -1, 0 or 1 by sign. */
static double sign_of(double v) {
  return (double)((v > 0.0) - (v < 0.0));
}

/** @brief Continuity correction of the selected tail around @p centred = statistic - mean. */
static double correction_of(datamunge_stats_Alternative alternative, double centred) {
  switch (alternative) {
    case DATAMUNGE_STATS_ALTERNATIVE_GREATER: return 0.5;
    case DATAMUNGE_STATS_ALTERNATIVE_LESS: return -0.5;
    case DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED:
    default: return 0.5 * sign_of(centred);
  }
}

/** @brief Sets the label and moves @p result into @p out. */
static datamunge_status commit(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* result,
                               const char* method) {
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_wilcoxon_signed_rank_test(const double* x, size_t size, double mu,
                                                           datamunge_stats_Alternative alternative,
                                                           datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double *diff, *abs_diff, *ranks, n, w_plus = 0.0, mean_w, tie_sum = 0, var_w, sigma, z;
  size_t i, m = 0;
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, size, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (!isfinite(mu)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wilcoxon: mu must be finite");
  diff = (double*)datamunge_alloc(3 * size * sizeof(double));
  if (!diff) return datamunge_error(DATAMUNGE_NO_MEMORY, "wilcoxon_signed_rank_test: out of memory");
  for (i = 0; i < size; ++i)
    if (x[i] != mu) diff[m++] = x[i] - mu;
  abs_diff = diff + m;
  ranks = abs_diff + m;
  status = datamunge_stats_detail_check_sample(diff, m, 1);
  if (status == DATAMUNGE_OK) {
    n = (double)m;
    for (i = 0; i < m; ++i) abs_diff[i] = fabs(diff[i]);
    status = datamunge_stats_rank_with_ties(abs_diff, m, ranks);
  }
  if (status == DATAMUNGE_OK) {
    for (i = 0; i < m; ++i)
      if (diff[i] > 0.0) w_plus += ranks[i];
    status = datamunge_stats_tie_correction_sum(abs_diff, m, &tie_sum);
  }
  datamunge_free(diff);
  if (status != DATAMUNGE_OK) return status;
  n = (double)m;
  mean_w = n * (n + 1.0) / 4.0;
  var_w = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0 - tie_sum / 48.0;
  if (!(var_w > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wilcoxon: rank variance is zero");
  sigma = sqrt(var_w);
  z = (w_plus - mean_w - correction_of(alternative, w_plus - mean_w)) / sigma;
  result.statistic = w_plus;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z, alternative, &result.p_value));
  result.estimate1 = mu;
  result.alternative = alternative;
  return commit(out, &result, "Wilcoxon signed rank test with continuity correction");
}

datamunge_status datamunge_stats_wilcoxon_rank_sum_test(const double* x, size_t nx, const double* y, size_t ny,
                                                        datamunge_stats_Alternative alternative,
                                                        datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double *combined, *ranks, n1, n2, rank_sum_x = 0.0, w, n, mean_w, tie_sum = 0, var_w, sigma, z;
  size_t i, total;
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  n1 = (double)nx;
  n2 = (double)ny;
  total = nx + ny;
  combined = (double*)datamunge_alloc(2 * total * sizeof(double));
  if (!combined) return datamunge_error(DATAMUNGE_NO_MEMORY, "wilcoxon_rank_sum_test: out of memory");
  ranks = combined + total;
  memcpy(combined, x, nx * sizeof(double));
  memcpy(combined + nx, y, ny * sizeof(double));
  status = datamunge_stats_rank_with_ties(combined, total, ranks);
  if (status == DATAMUNGE_OK) {
    for (i = 0; i < nx; ++i) rank_sum_x += ranks[i];
    status = datamunge_stats_tie_correction_sum(combined, total, &tie_sum);
  }
  datamunge_free(combined);
  if (status != DATAMUNGE_OK) return status;
  w = rank_sum_x - n1 * (n1 + 1.0) / 2.0;
  n = n1 + n2;
  mean_w = n1 * n2 / 2.0;
  var_w = (n1 * n2 / 12.0) * ((n + 1.0) - tie_sum / (n * (n - 1.0)));
  if (!(var_w > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wilcoxon: rank variance is zero");
  sigma = sqrt(var_w);
  z = (w - mean_w - correction_of(alternative, w - mean_w)) / sigma;
  result.statistic = w;
  DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p(z, alternative, &result.p_value));
  result.alternative = alternative;
  return commit(out, &result, "Wilcoxon rank sum test with continuity correction");
}
