/** @file anova_test.c
 *  @brief Classical anova test statistics, domain checks and stable probabilities. */

#include <datamunge/stats/anova_test.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/tukey_hsd.h>

#include <float.h>
#include <math.h>
#include <string.h>

/* ------------------------------------------------------------------ helpers */

/** @brief Requires nonempty groups whose counts exactly partition finite values. */
static datamunge_status validate_groups(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                        const char* fn) {
  size_t total = 0, g;
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least 2 groups", fn);
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 2));
  for (g = 0; g < k; ++g) {
    const size_t size = group_sizes[g];
    if (size == 0 || size > n - total) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: invalid group size", fn);
    total += size;
  }
  if (total != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: group sizes must sum to observations", fn);
  return DATAMUNGE_OK;
}

/** @brief Group moments used in unequal-variance comparisons. */
typedef struct GroupMoments {
  long double mean;          /**< Sample mean. */
  long double mean_variance; /**< Unbiased sample variance divided by group size. */
  long double df;            /**< Group size minus one. */
} GroupMoments;

/** @brief Computes centred, widened moments for nonconstant independent groups.
 *  @param groups Receives k summaries (datamunge_alloc). */
static datamunge_status group_moments(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                      const char* fn, GroupMoments** groups) {
  size_t offset = 0, g;
  GroupMoments* out;
  *groups = NULL;
  DATAMUNGE_TRY(validate_groups(values, n, group_sizes, k, fn));
  out = (GroupMoments*)datamunge_alloc(k * sizeof *out);
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "%s: out of memory", fn);
  for (g = 0; g < k; ++g) {
    const size_t size = group_sizes[g];
    long double origin, mean = 0, m2 = 0, df, variance;
    size_t i;
    if (size < 2) {
      datamunge_free(out);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: each group needs at least two observations", fn);
    }
    origin = values[offset];
    for (i = 0; i < size; ++i) {
      const long double centered = values[offset + i] - origin;
      const long double delta = centered - mean;
      mean += delta / (long double)(i + 1);
      m2 += delta * (centered - mean);
    }
    df = (long double)(size - 1);
    variance = m2 / df / (long double)size;
    if (!(variance > 0) || !isfinite(variance)) {
      datamunge_free(out);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: each group needs positive finite variance", fn);
    }
    out[g].mean = origin + mean;
    out[g].mean_variance = variance;
    out[g].df = df;
    offset += size;
  }
  *groups = out;
  return DATAMUNGE_OK;
}

/** @brief Narrows a computed result while checking representability. */
static datamunge_status finite_result(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unequal-variance comparison: result overflow");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Midpoint of two long doubles without overflow, following the reference algorithm of
 *         P0811R3 ("Well-behaved interpolation for numbers and pointers", S. D. Mccauley). */
static long double midpoint_ld(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Bottom-up merge sort of doubles (tmp holds n entries). */
static void sort_doubles(double* v, double* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, j = lo;
      while (a < mid && b < hi) tmp[j++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[j++] = v[a++];
      while (b < hi) tmp[j++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Absolute deviations from group means or medians, in input order.
 *  @param deviations Receives n values (datamunge_alloc). */
static datamunge_status absolute_group_deviations(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                                  int median_center, double** deviations) {
  double *out, *sorted = NULL;
  size_t first = 0, g;
  datamunge_status st = DATAMUNGE_OK;
  *deviations = NULL;
  DATAMUNGE_TRY(validate_groups(values, n, group_sizes, k, "group scale test"));
  out = (double*)datamunge_alloc(n * sizeof *out);
  if (median_center && out) sorted = (double*)datamunge_alloc(2 * n * sizeof *sorted);
  if (!out || (median_center && !sorted)) {
    datamunge_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "group scale test: out of memory");
  }
  for (g = 0; g < k && st == DATAMUNGE_OK; ++g) {
    const size_t size = group_sizes[g];
    long double center = 0;
    size_t i;
    if (size < 2) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "group scale test: each group needs two observations");
      break;
    }
    if (median_center) {
      memcpy(sorted, values + first, size * sizeof *sorted);
      sort_doubles(sorted, sorted + n, size);
      center = midpoint_ld((long double)sorted[(size - 1) / 2], (long double)sorted[size / 2]);
    } else {
      const long double origin = values[first];
      for (i = 0; i < size; ++i) center += (values[first + i] - origin) / (long double)size;
      center += origin;
    }
    for (i = 0; i < size && st == DATAMUNGE_OK; ++i)
      st = finite_result(fabsl(values[first + i] - center), &out[first + i]);
    first += size;
  }
  datamunge_free(sorted);
  if (st != DATAMUNGE_OK) {
    datamunge_free(out);
    return st;
  }
  *deviations = out;
  return DATAMUNGE_OK;
}

/** @brief Stores @p r in @p out with its method label, or clears it on failure. */
static datamunge_status finish(datamunge_stats_HypothesisTestResult* r, const char* method,
                               datamunge_stats_HypothesisTestResult* out) {
  const datamunge_status st = datamunge_stats_HypothesisTestResult_set_method(r, datamunge_text_of(method));
  if (st != DATAMUNGE_OK) {
    datamunge_stats_HypothesisTestResult_clear(r);
    return st;
  }
  *out = *r;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ tests */

datamunge_status datamunge_stats_welch_anova(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                            datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  GroupMoments* groups;
  long double kk, origin, weight_sum = 0, weighted_sum = 0, center, between = 0, correction = 0;
  size_t g;
  datamunge_status st;
  DATAMUNGE_TRY(group_moments(values, n, group_sizes, k, "welch_anova", &groups));
  kk = (long double)k;
  origin = groups[0].mean;
  for (g = 0; g < k; ++g) {
    weight_sum += 1 / groups[g].mean_variance;
    weighted_sum += (groups[g].mean - origin) / groups[g].mean_variance;
  }
  center = weighted_sum / weight_sum;
  for (g = 0; g < k; ++g) {
    const long double residual = (groups[g].mean - origin) - center;
    const long double complement = 1 - 1 / (groups[g].mean_variance * weight_sum);
    between += residual * residual / groups[g].mean_variance;
    correction += complement * complement / groups[g].df;
  }
  datamunge_free(groups);
  r.parameter1 = (double)(kk - 1);
  st = finite_result((kk * kk - 1) / (3 * correction), &r.parameter2);
  if (st == DATAMUNGE_OK)
    st = finite_result(between / (kk - 1) / (1 + 2 * (kk - 2) * correction / (kk * kk - 1)), &r.statistic);
  if (st == DATAMUNGE_OK) st = datamunge_stats_detail_f_test_survival(r.statistic, r.parameter1, r.parameter2, &r.p_value);
  if (st != DATAMUNGE_OK) return st;
  return finish(&r, "Welch one-way analysis of means", out);
}

datamunge_status datamunge_stats_games_howell(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                             double confidence_level, datamunge_stats_GamesHowellComparison** rows,
                                             size_t* n_rows) {
  GroupMoments* groups;
  datamunge_stats_GamesHowellComparison* out;
  size_t i, j, m = 0;
  datamunge_status st = DATAMUNGE_OK;
  *rows = NULL;
  *n_rows = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  DATAMUNGE_TRY(group_moments(values, n, group_sizes, k, "games_howell", &groups));
  out = (datamunge_stats_GamesHowellComparison*)datamunge_alloc(k * (k - 1) / 2 * sizeof *out);
  if (!out) {
    datamunge_free(groups);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "games_howell: out of memory");
  }
  for (j = 1; j < k && st == DATAMUNGE_OK; ++j) {
    for (i = 0; i < j && st == DATAMUNGE_OK; ++i) {
      const long double variance = groups[j].mean_variance + groups[i].mean_variance;
      const long double a = groups[j].mean_variance / variance;
      const long double b = groups[i].mean_variance / variance;
      const double df = (double)(1 / (a * a / groups[j].df + b * b / groups[i].df));
      const long double difference = groups[j].mean - groups[i].mean;
      const long double scale = sqrtl(variance / 2);
      double critical, q;
      long double width;
      datamunge_stats_GamesHowellComparison* row = &out[m];
      st = datamunge_stats_studentized_range_quantile(confidence_level, k, df, &critical);
      if (st != DATAMUNGE_OK) break;
      width = critical * scale;
      q = (double)(fabsl(difference) / scale);
      row->group1 = j;
      row->group2 = i;
      row->degrees_of_freedom = df;
      st = finite_result(difference, &row->difference);
      if (st == DATAMUNGE_OK) st = finite_result(difference - width, &row->lower);
      if (st == DATAMUNGE_OK) st = finite_result(difference + width, &row->upper);
      if (st == DATAMUNGE_OK) st = datamunge_stats_studentized_range_cdf(q, k, df, 0, &row->p_adjusted);
      ++m;
    }
  }
  datamunge_free(groups);
  if (st != DATAMUNGE_OK) {
    datamunge_free(out);
    return st;
  }
  *rows = out;
  *n_rows = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_levene_test(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                            int median_center, datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult r;
  double* deviations;
  datamunge_status st;
  DATAMUNGE_TRY(absolute_group_deviations(values, n, group_sizes, k, median_center, &deviations));
  st = datamunge_stats_one_way_anova(deviations, n, group_sizes, k, &r);
  datamunge_free(deviations);
  if (st != DATAMUNGE_OK) return st;
  return finish(&r, median_center ? "Brown-Forsythe test of equal variances" : "Levene test of equal variances", out);
}

datamunge_status datamunge_stats_bartlett_test(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                              datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  GroupMoments* groups;
  long double pooled_sum = 0, reciprocal_df = 0, residual_df, log_pooled, numerator = 0;
  double statistic = 0;
  size_t g;
  datamunge_status st;
  DATAMUNGE_TRY(group_moments(values, n, group_sizes, k, "bartlett_test", &groups));
  for (g = 0; g < k; ++g) {
    pooled_sum += groups[g].df * groups[g].mean_variance * (groups[g].df + 1);
    reciprocal_df += 1 / groups[g].df;
  }
  residual_df = (long double)(n - k);
  log_pooled = logl(pooled_sum / residual_df);
  for (g = 0; g < k; ++g)
    numerator += groups[g].df * (log_pooled - logl(groups[g].mean_variance * (groups[g].df + 1)));
  datamunge_free(groups);
  r.parameter1 = (double)(k - 1);
  st = finite_result(numerator / (1 + (reciprocal_df - 1 / residual_df) / (3 * r.parameter1)), &statistic);
  if (st != DATAMUNGE_OK) return st;
  r.statistic = 0.0 < statistic ? statistic : 0.0;
  r.p_value = datamunge_stats_detail_chi_squared_test_survival(r.statistic, r.parameter1);
  return finish(&r, "Bartlett test of homogeneity of variances", out);
}

datamunge_status datamunge_stats_fligner_killeen_test(const double* values, size_t n, const size_t* group_sizes,
                                                     size_t k, datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  double *deviations, *scores, nn, mean = 0.0, within_total = 0, between = 0;
  size_t i, g, first = 0;
  int all_same = 1;
  datamunge_status st;
  DATAMUNGE_TRY(absolute_group_deviations(values, n, group_sizes, k, 1, &deviations));
  scores = (double*)datamunge_alloc(n * sizeof *scores);
  if (!scores) {
    datamunge_free(deviations);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "fligner_killeen_test: out of memory");
  }
  st = datamunge_stats_rank_with_ties(deviations, n, scores);
  datamunge_free(deviations);
  nn = (double)n;
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i)
    st = datamunge_random_normal_quantile(0.5 + scores[i] / (2 * (nn + 1)), 0.0, 1.0, &scores[i]);
  if (st != DATAMUNGE_OK) {
    datamunge_free(scores);
    return st;
  }
  for (i = 0; i < n; ++i) mean += scores[i];
  mean /= nn;
  for (g = 0; g < k; ++g) {
    const size_t size = group_sizes[g];
    double sum = 0;
    for (i = first; i < first + size; ++i) {
      const double centered = scores[i] - mean;
      sum += centered;
      within_total += centered * centered;
    }
    between += sum * sum / (double)size;
    first += size;
  }
  for (i = 0; i < n; ++i)
    if (!(scores[i] == scores[0])) all_same = 0;
  datamunge_free(scores);
  if (!(within_total > 0) || all_same)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fligner_killeen_test: all absolute deviations have the same rank");
  r.parameter1 = (double)(k - 1);
  r.statistic = between * (nn - 1) / within_total;
  r.p_value = datamunge_stats_detail_chi_squared_test_survival(r.statistic, r.parameter1);
  return finish(&r, "Fligner-Killeen test of homogeneity of variances", out);
}

datamunge_status datamunge_stats_one_way_anova(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                              datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  double n_total, grand_mean = 0.0, ss_between = 0.0, ss_within = 0.0, df1, df2, f_stat;
  size_t offset = 0, g, i;
  DATAMUNGE_TRY(validate_groups(values, n, group_sizes, k, "one_way_anova"));
  n_total = (double)n;
  for (i = 0; i < n; ++i) grand_mean += values[i];
  grand_mean /= n_total;
  for (g = 0; g < k; ++g) {
    const size_t size = group_sizes[g];
    double group_mean = 0.0, dg;
    for (i = 0; i < size; ++i) group_mean += values[offset + i];
    group_mean /= (double)size;
    for (i = 0; i < size; ++i) {
      const double d = values[offset + i] - group_mean;
      ss_within += d * d;
    }
    dg = group_mean - grand_mean;
    ss_between += (double)size * dg * dg;
    offset += size;
  }
  df1 = (double)(k - 1);
  df2 = n_total - (double)k;
  if (df2 <= 0 || !(ss_within > 0) || !isfinite(ss_between) || !isfinite(ss_within))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "one_way_anova: positive finite within-group variation and residual df required");
  f_stat = (ss_between / df1) / (ss_within / df2);
  r.statistic = f_stat;
  r.parameter1 = df1;
  r.parameter2 = df2;
  DATAMUNGE_TRY(datamunge_stats_detail_f_test_survival(f_stat, df1, df2, &r.p_value));
  return finish(&r, "One-way analysis of means", out);
}

datamunge_status datamunge_stats_kruskal_wallis_test(const double* values, size_t n, const size_t* group_sizes,
                                                    size_t k, datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  double *ranks, n_total, h = 0.0, tie_sum, correction, df;
  size_t offset = 0, g, i;
  datamunge_status st;
  DATAMUNGE_TRY(validate_groups(values, n, group_sizes, k, "kruskal_wallis_test"));
  ranks = (double*)datamunge_alloc(n * sizeof *ranks);
  if (!ranks) return datamunge_error(DATAMUNGE_NO_MEMORY, "kruskal_wallis_test: out of memory");
  st = datamunge_stats_rank_with_ties(values, n, ranks);
  if (st != DATAMUNGE_OK) {
    datamunge_free(ranks);
    return st;
  }
  n_total = (double)n;
  for (g = 0; g < k; ++g) {
    const size_t size = group_sizes[g];
    double rank_sum = 0.0;
    for (i = 0; i < size; ++i) rank_sum += ranks[offset + i];
    h += rank_sum * rank_sum / (double)size;
    offset += size;
  }
  datamunge_free(ranks);
  h = 12.0 / (n_total * (n_total + 1.0)) * h - 3.0 * (n_total + 1.0);
  DATAMUNGE_TRY(datamunge_stats_tie_correction_sum(values, n, &tie_sum));
  correction = 1.0 - tie_sum / (n_total * n_total * n_total - n_total);
  if (!(correction > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kruskal_wallis_test: all values are tied");
  h = h / correction;
  h = 0.0 < h ? h : 0.0;
  df = (double)(k - 1);
  r.statistic = h;
  r.parameter1 = df;
  r.p_value = datamunge_stats_detail_chi_squared_test_survival(h, df);
  return finish(&r, "Kruskal-Wallis rank sum test", out);
}

datamunge_status datamunge_stats_dunn_test(const double* values, size_t n, const size_t* group_sizes, size_t k,
                                          datamunge_stats_PAdjustMethod adjustment,
                                          datamunge_stats_DunnComparison** rows, size_t* n_rows) {
  double *ranks, *raw = NULL, *adjusted = NULL;
  long double *group_means, center, sum_squares = 0, variance;
  datamunge_stats_DunnComparison* out = NULL;
  size_t offset = 0, g, i, j, m = 0, pairs;
  datamunge_status st;
  *rows = NULL;
  *n_rows = 0;
  DATAMUNGE_TRY(validate_groups(values, n, group_sizes, k, "dunn_test"));
  ranks = (double*)datamunge_alloc(n * sizeof *ranks);
  group_means = (long double*)datamunge_alloc(k * sizeof *group_means);
  if (!ranks || !group_means) {
    datamunge_free(ranks);
    datamunge_free(group_means);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "dunn_test: out of memory");
  }
  st = datamunge_stats_rank_with_ties(values, n, ranks);
  if (st != DATAMUNGE_OK) goto done;
  center = ((long double)n + 1) / 2;
  for (g = 0; g < k; ++g) {
    const size_t size = group_sizes[g];
    long double group_sum = 0;
    for (i = 0; i < size; ++i) {
      const long double centered_rank = ranks[offset + i] - center;
      group_sum += centered_rank;
      sum_squares += centered_rank * centered_rank;
    }
    group_means[g] = group_sum / (long double)size;
    offset += size;
  }
  if (sum_squares == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dunn_test: all observations are tied");
    goto done;
  }
  variance = sum_squares / (long double)(n - 1);
  pairs = k * (k - 1) / 2;
  out = (datamunge_stats_DunnComparison*)datamunge_alloc(pairs * sizeof *out);
  raw = (double*)datamunge_alloc(2 * pairs * sizeof *raw);
  if (!out || !raw) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "dunn_test: out of memory");
    goto done;
  }
  adjusted = raw + pairs;
  for (j = 1; j < k && st == DATAMUNGE_OK; ++j) {
    for (i = 0; i < j; ++i) {
      const long double difference = group_means[j] - group_means[i];
      const long double error =
          sqrtl(variance * (1.0L / (long double)group_sizes[i] + 1.0L / (long double)group_sizes[j]));
      const double z = (double)(difference / error);
      double p;
      st = datamunge_stats_detail_normal_test_p(z, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &p);
      if (st != DATAMUNGE_OK) break;
      out[m].group1 = j;
      out[m].group2 = i;
      out[m].rank_difference = (double)difference;
      out[m].statistic = z;
      out[m].p_value = p;
      out[m].p_adjusted = p;
      raw[m++] = p;
    }
  }
  if (st == DATAMUNGE_OK) st = datamunge_stats_p_adjust(raw, m, adjustment, adjusted);
  if (st == DATAMUNGE_OK)
    for (i = 0; i < m; ++i) out[i].p_adjusted = adjusted[i];
done:
  datamunge_free(ranks);
  datamunge_free(group_means);
  datamunge_free(raw);
  if (st != DATAMUNGE_OK) {
    datamunge_free(out);
    return st;
  }
  *rows = out;
  *n_rows = m;
  return DATAMUNGE_OK;
}
