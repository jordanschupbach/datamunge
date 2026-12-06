/** @file robust_tests.c
 *  @brief Trimmed means and projected rank variances for independent samples.
 */
#include <datamunge/stats/robust_tests.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/robust_summary.h>

#include <math.h>
#include <string.h>

/* Satterthwaite degrees of freedom without squaring raw variances. */
static double satterthwaite(long double a, long double b, size_t na, size_t nb) {
  const long double wa = a / (a + b);
  const long double wb = b / (a + b);
  return (double)(1 / (wa * wa / (long double)(na - 1) + wb * wb / (long double)(nb - 1)));
}

/* Rank-based superiority estimate and variance terms. */
typedef struct superiority_moments {
  long double probability; /* P(X > Y) + P(X = Y)/2 */
  long double variance_x;
  long double variance_y;
} superiority_moments;

/* Tie-aware placements from pooled and within-sample midranks. */
static datamunge_status superiority(const double* x, size_t nx, const double* y, size_t ny,
                                    superiority_moments* out) {
  double *pooled, *pooled_ranks, *xp, *yp;
  double first_x, first_y;
  datamunge_stats_TestMoments mx, my = {0};
  datamunge_status st;
  long double probability, t;
  size_t i, total;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 2));
  total = nx + ny;
  if (total > ((size_t)-1) / (2 * sizeof(double))) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  pooled = (double*)datamunge_alloc(2 * total * sizeof(double));
  xp = (double*)datamunge_alloc(total * sizeof(double));
  if (!pooled || !xp) {
    datamunge_free(pooled);
    datamunge_free(xp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  pooled_ranks = pooled + total;
  yp = xp + nx;
  memcpy(pooled, x, nx * sizeof(double));
  memcpy(pooled + nx, y, ny * sizeof(double));
  st = datamunge_stats_rank_with_ties(pooled, total, pooled_ranks);
  if (st == DATAMUNGE_OK) st = datamunge_stats_rank_with_ties(x, nx, xp);
  if (st == DATAMUNGE_OK) st = datamunge_stats_rank_with_ties(y, ny, yp);
  if (st != DATAMUNGE_OK) goto done;

  /* Subtracting the within-group rank leaves wins plus half the cross-group ties.
   * Center on the first placement so identical placements have exact zero variance. */
  first_x = pooled_ranks[0] - xp[0];
  first_y = pooled_ranks[nx] - yp[0];
  for (i = 0; i < nx; ++i) xp[i] = (pooled_ranks[i] - xp[i] - first_x) / (double)ny;
  for (i = 0; i < ny; ++i) yp[i] = (pooled_ranks[nx + i] - yp[i] - first_y) / (double)nx;

  st = datamunge_stats_detail_test_moments(xp, nx, &mx);
  if (st == DATAMUNGE_OK) st = datamunge_stats_detail_test_moments(yp, ny, &my);
  if (st != DATAMUNGE_OK) goto done;
  /* std::clamp(v, 0, 1) */
  probability = mx.mean + (long double)first_x / (long double)ny;
  t = probability < 0.0L ? 0.0L : probability;
  out->probability = 1.0L < t ? 1.0L : t;
  out->variance_x = mx.variance / (long double)nx;
  out->variance_y = my.variance / (long double)ny;
done:
  datamunge_free(pooled);
  datamunge_free(xp);
  return st;
}

datamunge_status datamunge_stats_yuen_test(const double* x, size_t nx, const double* y, size_t ny, double trim,
                                           datamunge_stats_Alternative alternative, double conf_level,
                                           datamunge_stats_HypothesisTestResult* result) {
  datamunge_stats_TrimmedSummary mx, my;
  size_t hx, hy;
  long double vx, vy, se, difference, margin;
  double df, statistic, alpha, q, p;
  const double infinity = HUGE_VAL;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  DATAMUNGE_TRY(datamunge_stats_trimmed_summary(x, nx, trim, &mx));
  DATAMUNGE_TRY(datamunge_stats_trimmed_summary(y, ny, trim, &my));
  hx = nx - 2 * (size_t)(trim * (double)nx);
  hy = ny - 2 * (size_t)(trim * (double)ny);
  if (hx < 2 || hy < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "yuen_test: need at least two retained observations per group");

  vx = mx.winsorized_variance * (long double)(nx - 1) / (long double)hx / (long double)(hx - 1);
  vy = my.winsorized_variance * (long double)(ny - 1) / (long double)hy / (long double)(hy - 1);
  se = sqrtl(vx + vy);
  if (!(se > 0 && isfinite(se)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "yuen_test: standard error must be positive and finite");

  difference = (long double)mx.trimmed_mean - my.trimmed_mean;
  df = satterthwaite(vx, vy, hx, hy);
  statistic = (double)(difference / se);
  alpha = (1 - conf_level) / (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED ? 2 : 1);
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(alpha, df, &q));
  margin = -q * se;
  DATAMUNGE_TRY(datamunge_stats_detail_student_test_p(statistic, df, alternative, &p));

  datamunge_stats_HypothesisTestResult_clear(result);
  *result = datamunge_stats_HypothesisTestResult_init();
  result->statistic = statistic;
  result->parameter1 = df;
  result->p_value = p;
  result->estimate1 = mx.trimmed_mean;
  result->estimate2 = my.trimmed_mean;
  result->has_conf_int = 1;
  result->conf_int_lower = alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS ? -infinity : (double)(difference - margin);
  result->conf_int_upper =
      alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER ? infinity : (double)(difference + margin);
  result->alternative = alternative;
  return datamunge_stats_HypothesisTestResult_set_method(
      result, datamunge_text_of("Yuen's unequal-variance trimmed-mean t test"));
}

datamunge_status datamunge_stats_brunner_munzel_test(const double* x, size_t nx, const double* y, size_t ny,
                                                     datamunge_stats_Alternative alternative,
                                                     datamunge_stats_HypothesisTestResult* result) {
  superiority_moments effect;
  long double variance;
  double df, statistic, p;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(superiority(x, nx, y, ny, &effect));
  variance = effect.variance_x + effect.variance_y;
  if (!(variance > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "brunner_munzel_test: rank-placement variance is zero");
  df = satterthwaite(effect.variance_x, effect.variance_y, nx, ny);
  statistic = (double)((effect.probability - .5L) / sqrtl(variance));
  DATAMUNGE_TRY(datamunge_stats_detail_student_test_p(statistic, df, alternative, &p));

  datamunge_stats_HypothesisTestResult_clear(result);
  *result = datamunge_stats_HypothesisTestResult_init();
  result->statistic = statistic;
  result->parameter1 = df;
  result->p_value = p;
  result->estimate1 = (double)effect.probability;
  result->alternative = alternative;
  /* U+2013 EN DASH */
  return datamunge_stats_HypothesisTestResult_set_method(
      result, datamunge_text_of("Brunner\xE2\x80\x93Munzel test with Student t reference"));
}

datamunge_status datamunge_stats_cliffs_delta(const double* x, size_t nx, const double* y, size_t ny,
                                              double conf_level, datamunge_stats_CliffsDeltaResult* out) {
  superiority_moments effect;
  long double variance;
  double delta, standard_error, df, q, margin, lo, hi;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  DATAMUNGE_TRY(superiority(x, nx, y, ny, &effect));
  variance = effect.variance_x + effect.variance_y;
  delta = (double)(2 * effect.probability - 1);
  standard_error = (double)(2 * sqrtl(variance));
  out->estimate = delta;
  out->standard_error = standard_error;
  out->has_confidence_interval = 0;
  out->lower = 0;
  out->upper = 0;
  if (variance == 0) return DATAMUNGE_OK;

  df = satterthwaite(effect.variance_x, effect.variance_y, nx, ny);
  DATAMUNGE_TRY(datamunge_random_student_t_quantile((1 - conf_level) / 2, df, &q));
  margin = -q * standard_error;
  lo = delta - margin;
  hi = delta + margin;
  out->lower = -1.0 < lo ? lo : -1.0; /* std::max(-1.0, lo) */
  out->upper = hi < 1.0 ? hi : 1.0;   /* std::min(1.0, hi) */
  out->has_confidence_interval = 1;
  return DATAMUNGE_OK;
}
