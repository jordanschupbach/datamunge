/** @file classical_tests.c
 *  @brief Classical rank, blocked and categorical hypothesis tests (classical_tests.h).
 *
 *  The pooled order of the scale tests comes from a private stable merge sort of indices; the
 *  statistic only depends on the tied groups, not on the order inside them.
 */
#include <datamunge/stats/classical_tests.h>

#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/nonparametric.h>
#include <datamunge/stats/wilcoxon_test.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static const char k_oom[] = "classical test: out of memory";

/** @brief Allocates @p count elements of @p size bytes (one byte for zero; NULL on overflow). */
static void* alloc_array(size_t count, size_t size) {
  if (count && size > SIZE_MAX / count) return NULL;
  return datamunge_alloc(count ? count * size : 1);
}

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

/** @brief Stable bottom-up merge sort of the indices @p idx by @p key (@p tmp holds n more). */
static void sort_indices(size_t* idx, size_t* tmp, size_t n, const double* key) {
  size_t width, lo, i, j, k, mid, hi;
  size_t *src = idx, *dst = tmp, *swap;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      mid = lo + width < n ? lo + width : n;
      hi = lo + 2 * width < n ? lo + 2 * width : n;
      i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = key[src[j]] < key[src[i]] ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
    }
    swap = src, src = dst, dst = swap;
  }
  if (src != idx) memcpy(idx, src, n * sizeof *idx);
}

/** @brief Two-sample conditional score statistic with either inward rank scheme. */
static datamunge_status scale_score_test(const double* x, size_t nx, const double* y, size_t ny,
                                         datamunge_stats_Alternative alternative, int siegel,
                                         datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  datamunge_stats_TestMoments moments;
  size_t n, i, j, lo, hi, rank, first_count, *order = NULL;
  double *pooled = NULL, *scores = NULL, z;
  long double observed = 0, average, sd;
  datamunge_status st;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, nx, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, ny, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (nx > SIZE_MAX / 2 - ny) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
  n = nx + ny;
  pooled = (double*)alloc_array(n, sizeof *pooled);
  scores = (double*)alloc_array(n, sizeof *scores);
  order = (size_t*)alloc_array(n, 2 * sizeof *order);
  if (!pooled || !scores || !order) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  memcpy(pooled, x, nx * sizeof *x);
  memcpy(pooled + nx, y, ny * sizeof *y);
  for (i = 0; i < n; ++i) order[i] = i;
  sort_indices(order, order + n, n, pooled);
  if (siegel) {
    lo = 0, hi = n;
    for (rank = 0; rank < n; ++rank) scores[(rank % 4 == 0 || rank % 4 == 3) ? lo++ : --hi] = (double)(rank + 1);
  } else {
    for (i = 0; i < n; ++i) scores[i] = (double)(i + 1 < n - i ? i + 1 : n - i);
  }
  for (i = 0; i < n;) {
    long double sum = 0.L;
    size_t t;
    j = i + 1;
    first_count = order[i] < nx;
    while (j < n && pooled[order[j]] == pooled[order[i]]) first_count += order[j++] < nx;
    for (t = i; t < j; ++t) sum = sum + scores[t];
    average = sum / (long double)(j - i);
    for (t = i; t < j; ++t) scores[t] = (double)average;
    observed += (long double)first_count * average;
    i = j;
  }
  st = datamunge_stats_detail_test_moments(scores, n, &moments);
  if (st != DATAMUNGE_OK) goto done;
  if (!(moments.variance > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scale test: pooled scores have no variation");
    goto done;
  }
  sd = sqrtl(moments.variance * (long double)nx * (long double)ny / (long double)n);
  result.statistic = (double)observed;
  result.alternative = alternative;
  /* Large first-sample spread produces a small score sum. */
  st = datamunge_stats_detail_normal_test_p((double)(((long double)nx * moments.mean - observed) / sd), alternative,
                                            &z);
  if (st != DATAMUNGE_OK) goto done;
  result.p_value = z;
  st = commit(out, &result,
              siegel ? "Siegel-Tukey scale test (normal approximation)"
                     : "Ansari-Bradley scale test (normal approximation)");
done:
  datamunge_free(pooled);
  datamunge_free(scores);
  datamunge_free(order);
  return st;
}

datamunge_status datamunge_stats_mann_whitney_test(const double* x, size_t nx, const double* y, size_t ny,
                                                   datamunge_stats_Alternative alternative,
                                                   datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  DATAMUNGE_TRY(datamunge_stats_wilcoxon_rank_sum_test(x, nx, y, ny, alternative, &result));
  result.estimate1 = result.statistic / ((double)nx * (double)ny);
  replace(out, &result);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_siegel_tukey_test(const double* x, size_t nx, const double* y, size_t ny,
                                                   datamunge_stats_Alternative alternative,
                                                   datamunge_stats_HypothesisTestResult* out) {
  return scale_score_test(x, nx, y, ny, alternative, 1, out);
}

datamunge_status datamunge_stats_ansari_bradley_test(const double* x, size_t nx, const double* y, size_t ny,
                                                     datamunge_stats_Alternative alternative,
                                                     datamunge_stats_HypothesisTestResult* out) {
  return scale_score_test(x, nx, y, ny, alternative, 0, out);
}

datamunge_status datamunge_stats_kendall_w_test(const datamunge_cvec_f64* blocks, size_t n,
                                                datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double w, t;
  DATAMUNGE_TRY(datamunge_stats_friedman_test(blocks, n, &result));
  /* std::clamp(w, 0., 1.) */
  w = result.statistic / (result.parameter1 * result.parameter2);
  t = w < 0. ? 0. : w;
  result.estimate1 = 1. < t ? 1. : t;
  return commit(out, &result, "Kendall concordance (Friedman chi-square reference)");
}

datamunge_status datamunge_stats_page_trend_test(const datamunge_cvec_f64* blocks, size_t n,
                                                 datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  size_t k, b, j;
  long double center, statistic = 0, centered = 0, spread = 0, weights_ss = 0;
  double *block = NULL, *ranks = NULL, p;
  datamunge_status st = DATAMUNGE_OK;
  if (n < 2 || blocks[0].size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Page test: need at least two rows and columns");
  k = blocks[0].size;
  center = ((long double)k + 1) / 2;
  for (j = 0; j < k; ++j) {
    const long double weight = (long double)(j + 1) - center;
    weights_ss += weight * weight;
  }
  block = (double*)alloc_array(k, sizeof *block);
  ranks = (double*)alloc_array(k, sizeof *ranks);
  if (!block || !ranks) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (b = 0; b < n; ++b) {
    if (blocks[b].size != k) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Page test: ragged blocks");
      goto done;
    }
    for (j = 0; j < k; ++j) block[j] = datamunge_cvec_f64_get(blocks[b], j);
    st = datamunge_stats_detail_check_sample(block, k, 1);
    if (st == DATAMUNGE_OK) st = datamunge_stats_rank_with_ties(block, k, ranks);
    if (st != DATAMUNGE_OK) goto done;
    for (j = 0; j < k; ++j) {
      const long double deviation = ranks[j] - center;
      statistic += (long double)(j + 1) * (long double)ranks[j];
      centered += ((long double)(j + 1) - center) * deviation;
      spread += deviation * deviation;
    }
  }
  if (!(spread > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Page test: no within-block rank variation");
    goto done;
  }
  result.statistic = (double)statistic;
  result.parameter1 = (double)n;
  result.parameter2 = (double)k;
  result.alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
  st = datamunge_stats_detail_normal_test_p(
      (double)(centered / sqrtl(spread * weights_ss / (long double)(k - 1))), result.alternative, &p);
  if (st != DATAMUNGE_OK) goto done;
  result.p_value = p;
  st = commit(out, &result, "Page ordered rank test (normal approximation)");
done:
  datamunge_free(block);
  datamunge_free(ranks);
  return st;
}

datamunge_status datamunge_stats_cochran_q_test(const datamunge_cvec_i32* blocks, size_t n,
                                                datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  datamunge_cvec_f64* views = NULL;
  double* values = NULL;
  size_t b, j, total = 0, offset = 0;
  datamunge_status st;
  for (b = 0; b < n; ++b) {
    for (j = 0; j < blocks[b].size; ++j) {
      const int32_t v = datamunge_cvec_i32_get(blocks[b], j);
      if (!(v == 0 || v == 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cochran Q: outcomes must be binary");
    }
    if (blocks[b].size > SIZE_MAX / sizeof(double) - total) return datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    total += blocks[b].size;
  }
  views = (datamunge_cvec_f64*)alloc_array(n, sizeof *views);
  values = (double*)alloc_array(total, sizeof *values);
  if (!views || !values) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, k_oom);
    goto done;
  }
  for (b = 0; b < n; ++b) {
    for (j = 0; j < blocks[b].size; ++j) values[offset + j] = datamunge_cvec_i32_get(blocks[b], j);
    views[b] = datamunge_cvec_f64_of(values + offset, blocks[b].size);
    offset += blocks[b].size;
  }
  st = datamunge_stats_friedman_test(views, n, &result);
  if (st == DATAMUNGE_OK) st = commit(out, &result, "Cochran Q test");
done:
  datamunge_free(views);
  datamunge_free(values);
  return st;
}

datamunge_status datamunge_stats_mcnemar_test(size_t first_only, size_t second_only,
                                              datamunge_stats_Alternative alternative,
                                              datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  size_t n;
  double p = 1;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (first_only > SIZE_MAX - second_only)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "McNemar: discordant count overflows");
  n = first_only + second_only;
  result.statistic = (double)first_only;
  result.parameter1 = (double)n;
  result.estimate1 = n == 0 ? 0 : (double)first_only / (double)n;
  result.alternative = alternative;
  if (n != 0) DATAMUNGE_TRY(datamunge_stats_detail_binomial_test_p(first_only, n, 0.5, alternative, &p));
  result.p_value = p;
  return commit(out, &result, "Exact McNemar test");
}

datamunge_status datamunge_stats_mcnemar_test_paired(const int* first, size_t n_first, const int* second,
                                                     size_t n_second, datamunge_stats_Alternative alternative,
                                                     datamunge_stats_HypothesisTestResult* out) {
  size_t first_only = 0, second_only = 0, i;
  if (n_first == 0 || n_first != n_second)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "McNemar: need nonempty paired observations");
  for (i = 0; i < n_first; ++i) {
    const int a = first[i], b = second[i];
    if (a < 0 || a > 1 || b < 0 || b > 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "McNemar: outcomes must be binary");
    first_only += a > b;
    second_only += b > a;
  }
  return datamunge_stats_mcnemar_test(first_only, second_only, alternative, out);
}

datamunge_status datamunge_stats_mantel_haenszel_test(const size_t* strata, size_t n, int correct,
                                                      datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  long double residual = 0, variance = 0, numerator = 0, denominator = 0, distance, r;
  size_t s;
  for (s = 0; s < n; ++s) {
    const long double a = (long double)strata[4 * s], b = (long double)strata[4 * s + 1],
                      c = (long double)strata[4 * s + 2], d = (long double)strata[4 * s + 3];
    const long double total = a + b + c + d;
    if (total <= 1) continue;
    residual += (a * d - b * c) / total;
    variance += (a + b) * (c + d) * (a + c) * (b + d) / (total * total * (total - 1));
    numerator += a * d / total;
    denominator += b * c / total;
  }
  if (!(variance > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mantel-Haenszel: no informative strata");
  r = fabsl(residual) - (correct ? 0.5L : 0.L);
  distance = 0.L < r ? r : 0.L;
  result.statistic = (double)(distance * distance / variance);
  result.parameter1 = 1;
  result.estimate1 = denominator == 0 ? (double)INFINITY : (double)(numerator / denominator);
  result.p_value = datamunge_stats_detail_chi_squared_test_survival(result.statistic, 1);
  return commit(out, &result,
                correct ? "Cochran-Mantel-Haenszel test with continuity correction" : "Cochran-Mantel-Haenszel test");
}
