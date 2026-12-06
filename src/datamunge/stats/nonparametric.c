/** @file nonparametric.c
 *  @brief Classical rank and sign inference and empirical CDF plots (nonparametric.h).
 *
 *  Sorting uses a private merge sort (values are finite, so the order of equal values only decides
 *  which of +0 and -0 starts a tied run in the ECDF steps).
 */
#include <datamunge/stats/nonparametric.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/anova_test.h>
#include <datamunge/stats/chi_squared_test.h>
#include <datamunge/stats/correlation_test.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/fisher_exact_test.h>
#include <datamunge/stats/wilcoxon_test.h>
#include <datamunge/vector.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const char k_oom[] = "nonparametric test: out of memory";

/** @brief Allocates @p count elements of @p size bytes (one byte for zero; NULL on overflow). */
static void* alloc_array(size_t count, size_t size) {
  if (count && size > SIZE_MAX / count) return NULL;
  return datamunge_alloc(count ? count * size : 1);
}

/** @brief Stable bottom-up merge sort of @p n finite doubles (@p tmp holds n more). */
static void sort_values(double* a, double* tmp, size_t n) {
  size_t width, lo, i, j, k, mid, hi;
  double *src = a, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = src[j] < src[i] ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != a) memcpy(a, src, n * sizeof *a);
}

/** @brief Element @p i of a strided view. */
static double at(datamunge_cvec_f64 v, size_t i) { return v.data[(ptrdiff_t)i * v.stride]; }

/** @brief Moves @p result into @p out after setting its method. */
static datamunge_status commit(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* result,
                               const char* method) {
  datamunge_status st = datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method));
  if (st != DATAMUNGE_OK) {
    datamunge_stats_HypothesisTestResult_clear(result);
    return st;
  }
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
  return DATAMUNGE_OK;
}

/** @brief Moves a complete @p result into @p out (releasing what @p out held). */
static void replace(datamunge_stats_HypothesisTestResult* out, datamunge_stats_HypothesisTestResult* result) {
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
}

/** @brief Validates (in order) and concatenates at least two finite, nonempty groups.
 *  @param pooled Receives the concatenation (datamunge_alloc).  @param total Receives its length. */
static datamunge_status pooled_sample(const datamunge_cvec_f64* groups, size_t k, double** pooled, size_t* total) {
  size_t g, i, n = 0, offset = 0;
  double* out;
  datamunge_status st;
  *pooled = NULL;
  *total = 0;
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonparametric test: need at least two groups");
  for (g = 0; g < k; ++g) {
    if (groups[g].size > SIZE_MAX - n) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    n += groups[g].size;
  }
  out = (double*)alloc_array(n, sizeof *out);
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  for (g = 0; g < k; ++g) {
    for (i = 0; i < groups[g].size; ++i) out[offset + i] = at(groups[g], i);
    st = datamunge_stats_detail_check_sample(out + offset, groups[g].size, 1);
    if (st != DATAMUNGE_OK) {
      datamunge_free(out);
      return st;
    }
    offset += groups[g].size;
  }
  *pooled = out;
  *total = n;
  return DATAMUNGE_OK;
}

/** @brief Validates paired inputs; @p out receives the differences x - y (datamunge_alloc). */
static datamunge_status paired_differences(const double* x, size_t nx, const double* y, size_t ny, double** out) {
  double* d;
  size_t i;
  datamunge_status st;
  *out = NULL;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 1));
  if (nx != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "paired test: lengths differ");
  d = (double*)alloc_array(nx, sizeof *d);
  if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  for (i = 0; i < nx; ++i) d[i] = x[i] - y[i];
  st = datamunge_stats_detail_check_sample(d, nx, 1);
  if (st != DATAMUNGE_OK) {
    datamunge_free(d);
    return st;
  }
  *out = d;
  return DATAMUNGE_OK;
}

/** @brief Right-tailed chi-square result for a rank statistic. */
static datamunge_status rank_chi_square(double statistic, double df, const char* method,
                                        datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  result.statistic = statistic;
  result.parameter1 = df;
  result.p_value = datamunge_stats_detail_chi_squared_test_survival(statistic, df);
  return commit(out, &result, method);
}

/** @brief Tie sums for the Kendall score variance. */
typedef struct KendallTieSums {
  long double pairs;    /**< Sum of t(t-1). */
  long double triples;  /**< Sum of t(t-1)(t-2). */
  long double weighted; /**< Sum of t(t-1)(2t+5). */
} KendallTieSums;

/** @brief Sums over equal-value runs of a sorted copy of @p values. */
static datamunge_status kendall_tie_sums(const double* values, size_t n, KendallTieSums* out) {
  double* v = (double*)alloc_array(n, 2 * sizeof *v);
  size_t first = 0, last;
  out->pairs = out->triples = out->weighted = 0;
  if (!v || n > SIZE_MAX / 2) {
    datamunge_free(v);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  memcpy(v, values, n * sizeof *v);
  sort_values(v, v + n, n);
  while (first != n) {
    long double t, pairs;
    last = first + 1;
    while (last != n && !(v[last] != v[first])) ++last;
    t = (long double)(last - first);
    pairs = t * (t - 1);
    out->pairs += pairs;
    out->triples += pairs * (t - 2);
    out->weighted += pairs * (2 * t + 5);
    first = last;
  }
  datamunge_free(v);
  return DATAMUNGE_OK;
}

/** @brief Exact null tail of the Kendall score among @p n untied pairs (n <= 50). */
static datamunge_status exact_kendall_p(size_t n, long long observed, datamunge_stats_Alternative alternative,
                                        double* out) {
  const size_t total = n * (n - 1) / 2 + 1;
  long double* p = (long double*)alloc_array(total, sizeof *p);
  long double* next = (long double*)alloc_array(total, sizeof *next);
  long double* swap;
  long double tail = 0;
  size_t size = 1, m, k, d;
  long long pairs;
  double value;
  if (!p || !next) {
    datamunge_free(p);
    datamunge_free(next);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  p[0] = 1;
  for (m = 2; m <= n; ++m) {
    const size_t grown = size + m - 1;
    for (k = 0; k < grown; ++k) next[k] = 0;
    for (k = 0; k < size; ++k) {
      const long double mass = p[k] / (long double)m;
      for (d = 0; d < m; ++d) next[k + d] += mass;
    }
    swap = p, p = next, next = swap;
    size = grown;
  }
  pairs = (long long)(size - 1);
  for (k = 0; k < size; ++k) {
    const long long score = pairs - 2 * (long long)k;
    const int selected = alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS      ? score <= observed
                         : alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER ? score >= observed
                                                                              : llabs(score) >= llabs(observed);
    if (selected) tail += p[k];
  }
  datamunge_free(p);
  datamunge_free(next);
  value = (double)tail;
  *out = value < 1. ? value : 1.;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_kendall_correlation_test(const double* x, size_t nx, const double* y, size_t ny,
                                                         datamunge_stats_Alternative alternative,
                                                         datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  datamunge_stats_KendallTau tau;
  long long score;
  long double n, pairs;
  int exact;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(datamunge_stats_kendall_tau(x, nx, y, ny, &tau));
  score = tau.concordant - tau.discordant;
  n = (long double)nx;
  pairs = n * (n - 1) / 2;
  if ((long double)(tau.ties_x + tau.ties_xy) == pairs || (long double)(tau.ties_y + tau.ties_xy) == pairs)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kendall test: both margins must vary");
  exact = nx <= 50 && tau.ties_x == 0 && tau.ties_y == 0 && tau.ties_xy == 0;
  result.statistic = (double)score;
  result.parameter1 = (double)n;
  result.estimate1 = tau.tau_b;
  result.alternative = alternative;
  if (exact) {
    DATAMUNGE_TRY(exact_kendall_p(nx, score, alternative, &result.p_value));
    return commit(out, &result, "Kendall rank correlation (exact permutation)");
  } else {
    KendallTieSums a, b;
    long double variance;
    DATAMUNGE_TRY(kendall_tie_sums(x, nx, &a));
    DATAMUNGE_TRY(kendall_tie_sums(y, ny, &b));
    variance = (2 * pairs * (2 * n + 5) - a.weighted - b.weighted) / 18 + a.pairs * b.pairs / (4 * pairs) +
               a.triples * b.triples / (18 * pairs * (n - 2));
    DATAMUNGE_TRY(datamunge_stats_detail_normal_test_p((double)((long double)score / sqrtl(variance)), alternative,
                                                       &result.p_value));
    return commit(out, &result, "Kendall rank correlation (tie-corrected normal approximation)");
  }
}

datamunge_status datamunge_stats_jonckheere_terpstra_test(const datamunge_cvec_f64* groups, size_t k,
                                                         datamunge_stats_Alternative alternative,
                                                         datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  datamunge_stats_HypothesisTestResult kendall = datamunge_stats_HypothesisTestResult_init();
  double *pooled = NULL, *order = NULL;
  size_t n = 0, size = 0, g, i;
  long double between_pairs = 0, wins;
  int constant = 1;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  DATAMUNGE_TRY(pooled_sample(groups, k, &pooled, &n));
  order = (double*)alloc_array(n, sizeof *order);
  if (!order) {
    datamunge_free(pooled);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  for (g = 0; g < k; ++g) {
    between_pairs += (long double)size * groups[g].size;
    for (i = 0; i < groups[g].size; ++i) order[size++] = (double)g;
  }
  result.alternative = alternative;
  result.parameter1 = (double)n;
  result.parameter2 = (double)between_pairs;
  for (i = 0; i < n; ++i)
    if (!(pooled[i] == pooled[0])) constant = 0;
  if (constant) {
    datamunge_free(pooled);
    datamunge_free(order);
    result.p_value = 1;
    result.statistic = (double)(between_pairs / 2);
    result.estimate1 = .5;
    return commit(out, &result, "Jonckheere\xe2\x80\x93Terpstra ordered-groups test");
  }
  st = datamunge_stats_kendall_correlation_test(order, n, pooled, n, alternative, &kendall);
  datamunge_free(pooled);
  datamunge_free(order);
  if (st != DATAMUNGE_OK) return st;
  wins = (between_pairs + kendall.statistic) / 2;
  result.statistic = (double)wins;
  result.estimate1 = (double)(wins / between_pairs);
  result.p_value = kendall.p_value;
  datamunge_stats_HypothesisTestResult_clear(&kendall);
  return commit(out, &result, "Jonckheere\xe2\x80\x93Terpstra ordered-groups test");
}

datamunge_status datamunge_stats_quadrant_test(const double* x, size_t nx, const double* y, size_t ny,
                                              datamunge_stats_Alternative alternative,
                                              datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double mx = 0, my = 0;
  size_t counts[4] = {0, 0, 0, 0}, a, b, c, d, n, i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 2));
  if (nx != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quadrant test: lengths differ");
  DATAMUNGE_TRY(datamunge_vector_median(x, nx, &mx));
  DATAMUNGE_TRY(datamunge_vector_median(y, ny, &my));
  for (i = 0; i < nx; ++i)
    if (x[i] != mx && y[i] != my) ++counts[2 * (x[i] < mx) + (y[i] < my)];
  a = counts[0], b = counts[1], c = counts[2], d = counts[3];
  if (a + b == 0 || c + d == 0 || a + c == 0 || b + d == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quadrant test: median signs must vary in both retained margins");
  n = a + b + c + d;
  DATAMUNGE_TRY(datamunge_stats_fisher_exact_test_2x2(a, b, c, d, alternative, &result));
  result.parameter1 = (double)n;
  result.estimate1 = ((double)(a + d) - (double)(b + c)) / (double)n;
  return commit(out, &result, "Median quadrant association (conditional Fisher exact)");
}

/** @brief The sign test with an explicit method label. */
static datamunge_status sign_test(const double* values, size_t size, double median,
                                  datamunge_stats_Alternative alternative, const char* method,
                                  datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  size_t positive = 0, negative = 0, n, i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, size, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (!isfinite(median)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sign test: median must be finite");
  for (i = 0; i < size; ++i) {
    positive += values[i] > median;
    negative += values[i] < median;
  }
  n = positive + negative;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sign test: every value equals the null median");
  result.statistic = (double)positive;
  result.parameter1 = (double)n;
  result.estimate1 = (double)positive / (double)n;
  DATAMUNGE_TRY(datamunge_stats_detail_binomial_test_p(positive, n, 0.5, alternative, &result.p_value));
  result.alternative = alternative;
  return commit(out, &result, method);
}

datamunge_status datamunge_stats_sign_test(const double* values, size_t n, double median,
                                          datamunge_stats_Alternative alternative,
                                          datamunge_stats_HypothesisTestResult* out) {
  return sign_test(values, n, median, alternative, "Exact sign test", out);
}

datamunge_status datamunge_stats_paired_sign_test(const double* x, size_t nx, const double* y, size_t ny,
                                                 datamunge_stats_Alternative alternative,
                                                 datamunge_stats_HypothesisTestResult* out) {
  double* d;
  datamunge_status st;
  DATAMUNGE_TRY(paired_differences(x, nx, y, ny, &d));
  st = sign_test(d, nx, 0, alternative, "Paired exact sign test", out);
  datamunge_free(d);
  return st;
}

datamunge_status datamunge_stats_wilcoxon_paired_test(const double* x, size_t nx, const double* y, size_t ny,
                                                     datamunge_stats_Alternative alternative,
                                                     datamunge_stats_HypothesisTestResult* out) {
  double* d;
  size_t nonzero = 0, i;
  datamunge_status st;
  DATAMUNGE_TRY(paired_differences(x, nx, y, ny, &d));
  for (i = 0; i < nx; ++i) nonzero += d[i] != 0;
  if (nonzero <= 100) {
    st = datamunge_stats_wilcoxon_signed_rank_exact_test(d, nx, 0, alternative, out);
  } else {
    datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
    st = datamunge_stats_wilcoxon_signed_rank_test(d, nx, 0, alternative, &result);
    if (st == DATAMUNGE_OK) replace(out, &result);
  }
  datamunge_free(d);
  return st;
}

datamunge_status datamunge_stats_wilcoxon_signed_rank_exact_test(const double* values, size_t n, double mu,
                                                                datamunge_stats_Alternative alternative,
                                                                datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double magnitude[100], ranks[100];
  unsigned char positive[100];
  long double* probabilities = NULL;
  long double p = 0;
  size_t count = 0, i, size, sum = 1, j;
  int observed = 0, total, weight;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (!isfinite(mu)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exact signed rank: invalid null location");
  for (i = 0; i < n; ++i) {
    double difference;
    if (values[i] == mu) continue;
    difference = values[i] - mu;
    if (!isfinite(difference) || count == 100)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "exact signed rank: need at most 100 finite nonzero differences");
    magnitude[count] = fabs(difference);
    positive[count] = difference > 0;
    ++count;
  }
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(magnitude, count, 1));
  DATAMUNGE_TRY(datamunge_stats_rank_with_ties(magnitude, count, ranks));
  for (i = 0; i < count; ++i) sum += (size_t)(int)(2 * ranks[i]);
  probabilities = (long double*)alloc_array(sum, sizeof *probabilities);
  if (!probabilities) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  for (j = 0; j < sum; ++j) probabilities[j] = 0;
  probabilities[0] = 1;
  size = 1;
  for (i = 0; i < count; ++i) {
    /* Doubling average ranks gives integral indices even when there are ties. */
    weight = (int)(2 * ranks[i]);
    if (positive[i]) observed += weight;
    for (j = size; j-- > 0;) {
      probabilities[j] *= 0.5L;
      probabilities[j + (size_t)weight] += probabilities[j];
    }
    size += (size_t)weight;
  }
  total = (int)(size - 1);
  for (i = 0; i <= (size_t)total; ++i) {
    const int v = (int)i;
    const int selected = alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS      ? v <= observed
                         : alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER ? v >= observed
                                                                              : abs(2 * v - total) >= abs(2 * observed - total);
    if (selected) p += probabilities[i];
  }
  datamunge_free(probabilities);
  result.statistic = observed / 2.;
  result.parameter1 = (double)count;
  result.estimate1 = mu;
  result.p_value = (double)p < 1. ? (double)p : 1.;
  result.alternative = alternative;
  return commit(out, &result, "Wilcoxon signed rank test (exact conditional sign flips)");
}

datamunge_status datamunge_stats_median_test(const datamunge_cvec_f64* groups, size_t k,
                                            datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double *pooled, *table, median = 0;
  size_t n, g, i;
  datamunge_status st;
  DATAMUNGE_TRY(pooled_sample(groups, k, &pooled, &n));
  st = datamunge_vector_median(pooled, n, &median);
  datamunge_free(pooled);
  if (st != DATAMUNGE_OK) return st;
  table = (double*)alloc_array(k, 2 * sizeof *table);
  if (!table) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  for (g = 0; g < k; ++g) {
    double above = 0, below = 0;
    for (i = 0; i < groups[g].size; ++i) {
      const double x = at(groups[g], i);
      above += x > median;
      below += x < median;
    }
    table[2 * g] = above;
    table[2 * g + 1] = below;
  }
  st = datamunge_stats_chi_squared_test_independence(table, 2 * k, k, 2, 0, &result);
  datamunge_free(table);
  if (st != DATAMUNGE_OK) return st;
  result.estimate1 = median;
  return commit(out, &result, "Mood median test (Pearson chi-square)");
}

datamunge_status datamunge_stats_van_der_waerden_test(const datamunge_cvec_f64* groups, size_t k,
                                                     datamunge_stats_HypothesisTestResult* out) {
  double *pooled, *scores;
  size_t n, g, i, first = 0;
  double total;
  long double between = 0;
  datamunge_stats_TestMoments moments = {0};
  datamunge_status st;
  DATAMUNGE_TRY(pooled_sample(groups, k, &pooled, &n));
  scores = (double*)alloc_array(n, sizeof *scores);
  if (!scores) {
    datamunge_free(pooled);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  st = datamunge_stats_rank_with_ties(pooled, n, scores);
  datamunge_free(pooled);
  total = (double)n;
  for (i = 0; st == DATAMUNGE_OK && i < n; ++i)
    st = datamunge_random_normal_quantile(scores[i] / (total + 1), 0.0, 1.0, &scores[i]);
  if (st == DATAMUNGE_OK) st = datamunge_stats_detail_test_moments(scores, n, &moments);
  if (st == DATAMUNGE_OK && !(moments.variance > 0))
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "van der Waerden test: no score variation");
  if (st != DATAMUNGE_OK) {
    datamunge_free(scores);
    return st;
  }
  for (g = 0; g < k; ++g) {
    const size_t size = groups[g].size;
    long double sum = 0, delta;
    for (i = 0; i < size; ++i) sum = sum + scores[first + i];
    delta = sum / size - moments.mean;
    between += size * delta * delta;
    first += size;
  }
  datamunge_free(scores);
  return rank_chi_square((double)(between / moments.variance), (double)(k - 1), "van der Waerden normal scores test",
                         out);
}

datamunge_status datamunge_stats_kruskal_wallis_test_groups(const datamunge_cvec_f64* groups, size_t k,
                                                           datamunge_stats_HypothesisTestResult* out) {
  double* pooled;
  size_t* sizes;
  size_t n, g;
  datamunge_status st;
  DATAMUNGE_TRY(pooled_sample(groups, k, &pooled, &n));
  sizes = (size_t*)alloc_array(k, sizeof *sizes);
  if (!sizes) {
    datamunge_free(pooled);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  for (g = 0; g < k; ++g) sizes[g] = groups[g].size;
  {
    datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
    st = datamunge_stats_kruskal_wallis_test(pooled, n, sizes, k, &result);
    if (st == DATAMUNGE_OK) replace(out, &result);
  }
  datamunge_free(pooled);
  datamunge_free(sizes);
  return st;
}

datamunge_status datamunge_stats_friedman_test(const datamunge_cvec_f64* blocks, size_t n_blocks,
                                              datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  size_t k, b, j;
  long double *sums, total_ties = 0, n, treatments, correction, statistic, inner = 0;
  double *block, *ranks, ties;
  datamunge_status st = DATAMUNGE_OK;
  if (n_blocks < 2 || blocks[0].size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Friedman test: need at least two blocks and treatments");
  k = blocks[0].size;
  sums = (long double*)alloc_array(k, sizeof *sums);
  block = (double*)alloc_array(k, sizeof *block);
  ranks = (double*)alloc_array(k, sizeof *ranks);
  if (!sums || !block || !ranks) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (j = 0; j < k; ++j) sums[j] = 0;
  n = (long double)n_blocks;
  treatments = (long double)k;
  for (b = 0; b < n_blocks; ++b) {
    if (blocks[b].size != k) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Friedman test: ragged blocks");
      goto done;
    }
    for (j = 0; j < k; ++j) block[j] = at(blocks[b], j);
    st = datamunge_stats_detail_check_sample(block, k, 1);
    if (st == DATAMUNGE_OK) st = datamunge_stats_rank_with_ties(block, k, ranks);
    if (st != DATAMUNGE_OK) goto done;
    for (j = 0; j < k; ++j) sums[j] += ranks[j] - (treatments + 1) / 2;
    st = datamunge_stats_tie_correction_sum(block, k, &ties);
    if (st != DATAMUNGE_OK) goto done;
    total_ties += ties;
  }
  correction = 1 - total_ties / (n * treatments * (treatments * treatments - 1));
  if (!(correction > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Friedman test: no within-block variation");
    goto done;
  }
  for (j = 0; j < k; ++j) inner = inner + sums[j] * sums[j];
  statistic = 12 * inner / (n * treatments * (treatments + 1) * correction);
  result.statistic = (double)statistic;
  result.parameter1 = (double)(k - 1);
  result.p_value = datamunge_stats_detail_chi_squared_test_survival(result.statistic, result.parameter1);
  result.parameter2 = (double)n;
  st = commit(out, &result, "Friedman rank sum test");
done:
  datamunge_free(sums);
  datamunge_free(block);
  datamunge_free(ranks);
  return st;
}

/** @brief Appends the empirical step function of @p sample over [lo, hi] as a line layer. */
static datamunge_status add_ecdf(datamunge_plot_PlotBuilder* p, const double* sample, size_t n, double lo, double hi,
                                 datamunge_text label, datamunge_plot_RGB color) {
  /* s holds the sorted copy and the sort's scratch; the line has at most 2 n + 2 points. */
  const int fits = n <= SIZE_MAX / 2 - 1;
  double* s = fits ? (double*)alloc_array(n, 2 * sizeof *s) : NULL;
  double* x = fits ? (double*)alloc_array(2 * n + 2, sizeof *x) : NULL;
  double* y = fits ? (double*)alloc_array(2 * n + 2, sizeof *y) : NULL;
  size_t first = 0, next, m = 0;
  datamunge_status st;
  if (!s || !x || !y) {
    datamunge_free(s);
    datamunge_free(x);
    datamunge_free(y);
    return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  }
  memcpy(s, sample, n * sizeof *s);
  sort_values(s, s + n, n);
  x[m] = lo, y[m] = 0, ++m;
  while (first != n) {
    next = first + 1;
    while (next != n && !(s[next] != s[first])) ++next;
    x[m] = s[first], y[m] = y[m - 1], ++m;
    x[m] = s[first], y[m] = (double)next / (double)n, ++m;
    first = next;
  }
  x[m] = hi, y[m] = 1, ++m;
  st = datamunge_plot_line(p, x, m, y, m, label, color, 2.0);
  datamunge_free(s);
  datamunge_free(x);
  datamunge_free(y);
  return st;
}

datamunge_status datamunge_stats_empirical_cdf_plot(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                   const double* y, size_t ny, datamunge_text x_label,
                                                   datamunge_text y_label) {
  const datamunge_plot_RGB blue = {36, 105, 172, 1.0}, orange = {182, 83, 29, 1.0};
  double xmin, xmax, ymin, ymax, lo, hi;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 1));
  /* First smallest and last largest, as std::minmax_element. */
  xmin = xmax = x[0];
  for (i = 1; i < nx; ++i) {
    if (x[i] < xmin) xmin = x[i];
    if (!(x[i] < xmax)) xmax = x[i];
  }
  ymin = ymax = y[0];
  for (i = 1; i < ny; ++i) {
    if (y[i] < ymin) ymin = y[i];
    if (!(y[i] < ymax)) ymax = y[i];
  }
  lo = ymin < xmin ? ymin : xmin;
  hi = xmax < ymax ? ymax : xmax;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Empirical distributions")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Observation")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Cumulative probability")));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.17));
  DATAMUNGE_TRY(add_ecdf(p, x, nx, lo, hi, x_label, blue));
  return add_ecdf(p, y, ny, lo, hi, y_label, orange);
}
