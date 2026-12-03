/** @file delong.c
 *  @brief Tie-aware placement values and DeLong covariances (long double accumulation). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/delong.h>
#include <datamunge/stats/detail/test_common.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Counts each class and requires two of each. */
static datamunge_status class_sizes(const int* truth, size_t n, size_t sizes[2]) {
  size_t i;
  sizes[0] = sizes[1] = 0;
  for (i = 0; i < n; ++i) {
    if (truth[i] != 0 && truth[i] != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeLong AUC: labels must be 0 or 1");
    ++sizes[truth[i]];
  }
  if (sizes[0] < 2 || sizes[1] < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeLong AUC: need at least two cases and two controls");
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of indices by increasing score. */
static void sort_by_score(size_t* order, size_t* tmp, size_t n, const double* scores) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, k = i;
      while (a < mid && b < end) tmp[k++] = scores[order[b]] < scores[order[a]] ? order[b++] : order[a++];
      while (a < mid) tmp[k++] = order[a++];
      while (b < end) tmp[k++] = order[b++];
    }
    memcpy(order, tmp, n * sizeof(size_t));
  }
}

/** @brief Doubled tie-aware win counts of each observation (wins) and their case total. */
static datamunge_status placements(const int* truth, size_t n, const size_t sizes[2], const double* scores,
                                   size_t n_scores, size_t* order, size_t* tmp, long double* wins,
                                   long double* total) {
  size_t below[2] = {0, 0}, first, i;
  if (n_scores != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeLong AUC: score length must equal the number of labels");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(scores, n_scores, 1));
  for (i = 0; i < n; ++i) order[i] = i;
  sort_by_score(order, tmp, n, scores);
  *total = 0;
  for (first = 0; first < n;) {
    size_t ties[2] = {0, 0}, end = first;
    long double case_wins, control_wins;
    while (end < n && scores[order[end]] == scores[order[first]]) {
      ++ties[truth[order[end]]];
      ++end;
    }
    case_wins = 2.L * below[0] + ties[0];
    control_wins = 2.L * (sizes[1] - below[1] - ties[1]) + ties[1];
    for (i = first; i < end; ++i) wins[order[i]] = truth[order[i]] == 1 ? case_wins : control_wins;
    *total += case_wins * ties[1];
    below[0] += ties[0];
    below[1] += ties[1];
    first = end;
  }
  return DATAMUNGE_OK;
}

/** @brief Case plus control covariance contributions of two placements. */
static long double placement_covariance(const int* truth, size_t n, const size_t sizes[2], const long double* a_wins,
                                        long double a_total, const long double* b_wins, long double b_total,
                                        long double twice_pairs) {
  long double sum[2] = {0, 0}, controls, cases;
  size_t i;
  for (i = 0; i < n; ++i) {
    const int label = truth[i];
    const long double left = a_wins[i] * sizes[label] - a_total;
    const long double right = b_wins[i] * sizes[label] - b_total;
    sum[label] += left * right;
  }
  controls = sum[0] / sizes[0] / (sizes[0] - 1);
  cases = sum[1] / sizes[1] / (sizes[1] - 1);
  return (controls + cases) / twice_pairs / twice_pairs;
}

/** @brief Index scratch (order, tmp) of 2n entries. */
static size_t* alloc_order(size_t n) {
  if (n > SIZE_MAX / (2 * sizeof(size_t))) return NULL;
  return (size_t*)datamunge_alloc((2 * n + 1) * sizeof(size_t));
}

datamunge_status datamunge_stats_delong_auc_covariance(const int* truth, size_t n, const double* const* scores,
                                                       const size_t* lengths, size_t curves, double** areas_out,
                                                       double** covariance_out) {
  size_t sizes[2] = {0, 0}, c, i, j;
  size_t* order;
  long double *wins, *totals, twice_pairs;
  double *areas, *covariance;
  datamunge_status status = DATAMUNGE_OK;
  *areas_out = NULL;
  *covariance_out = NULL;
  if (curves == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeLong AUC: need at least one score vector");
  if (curves > ((size_t)PTRDIFF_MAX / sizeof(double)) / curves)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DeLong AUC: too many curves for a covariance matrix");
  DATAMUNGE_TRY(class_sizes(truth, n, sizes));
  twice_pairs = 2.L * sizes[0] * sizes[1];
  if (n > SIZE_MAX / sizeof(long double) / curves) return datamunge_error(DATAMUNGE_NO_MEMORY, "DeLong AUC: out of memory");
  order = alloc_order(n);
  wins = (long double*)datamunge_alloc((curves * n + 1) * sizeof(long double));
  totals = (long double*)datamunge_alloc(curves * sizeof(long double));
  areas = (double*)datamunge_alloc(curves * sizeof(double));
  covariance = (double*)datamunge_alloc(curves * curves * sizeof(double));
  if (!order || !wins || !totals || !areas || !covariance) {
    datamunge_free(order);
    datamunge_free(wins);
    datamunge_free(totals);
    datamunge_free(areas);
    datamunge_free(covariance);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "DeLong AUC: out of memory");
  }
  for (c = 0; c < curves && status == DATAMUNGE_OK; ++c) {
    status = placements(truth, n, sizes, scores[c], lengths[c], order, order + n, wins + c * n, &totals[c]);
    if (status == DATAMUNGE_OK) areas[c] = (double)(totals[c] / twice_pairs);
  }
  if (status == DATAMUNGE_OK) {
    for (i = 0; i < curves; ++i) {
      for (j = i; j < curves; ++j) {
        const double cov = (double)placement_covariance(truth, n, sizes, wins + i * n, totals[i], wins + j * n,
                                                        totals[j], twice_pairs);
        covariance[i * curves + j] = cov;
        covariance[j * curves + i] = cov;
      }
    }
  }
  datamunge_free(order);
  datamunge_free(wins);
  datamunge_free(totals);
  if (status != DATAMUNGE_OK) {
    datamunge_free(areas);
    datamunge_free(covariance);
    return status;
  }
  *areas_out = areas;
  *covariance_out = covariance;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_delong_auc_test(const int* truth, size_t n, const double* first, size_t n_first,
                                                 const double* second, size_t n_second, double conf_level,
                                                 datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  size_t sizes[2] = {0, 0}, i;
  size_t* order;
  long double *contrast, *other, contrast_total = 0, other_total = 0, twice_pairs, delta, se, margin;
  double q = 0;
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  DATAMUNGE_TRY(class_sizes(truth, n, sizes));
  twice_pairs = 2.L * sizes[0] * sizes[1];
  order = alloc_order(n);
  contrast = (long double*)datamunge_alloc((2 * n + 1) * sizeof(long double));
  if (!order || !contrast) {
    datamunge_free(order);
    datamunge_free(contrast);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "DeLong AUC: out of memory");
  }
  other = contrast + n;
  status = placements(truth, n, sizes, first, n_first, order, order + n, contrast, &contrast_total);
  if (status == DATAMUNGE_OK)
    status = placements(truth, n, sizes, second, n_second, order, order + n, other, &other_total);
  datamunge_free(order);
  if (status != DATAMUNGE_OK) {
    datamunge_free(contrast);
    return status;
  }
  result.estimate1 = (double)(contrast_total / twice_pairs);
  result.estimate2 = (double)(other_total / twice_pairs);
  contrast_total -= other_total;
  for (i = 0; i < n; ++i) contrast[i] -= other[i];
  delta = contrast_total / twice_pairs;
  se = sqrtl(placement_covariance(truth, n, sizes, contrast, contrast_total, contrast, contrast_total, twice_pairs));
  datamunge_free(contrast);
  if (se > 0)
    result.statistic = (double)(delta / se);
  else if (delta != 0)
    result.statistic = copysign(INFINITY, (double)delta);
  DATAMUNGE_TRY(
      datamunge_stats_detail_normal_test_p(result.statistic, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &result.p_value));
  DATAMUNGE_TRY(datamunge_random_normal_quantile((1 - conf_level) / 2, 0.0, 1.0, &q));
  margin = -q * se;
  result.has_conf_int = 1;
  {
    const long double lo = delta - margin, hi = delta + margin;
    result.conf_int_lower = (double)(-1.L < lo ? lo : -1.L);
    result.conf_int_upper = (double)(hi < 1.L ? hi : 1.L);
  }
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(&result, datamunge_text_of("Paired DeLong ROC AUC test")));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}
