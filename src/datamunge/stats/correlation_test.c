/** @file correlation_test.c
 *  @brief Pearson and Spearman correlation tests and Kendall's tau (correlation_test.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/correlation_test.h>
#include <datamunge/stats/detail/ranking.h>
#include <datamunge/stats/detail/test_common.h>
#include <math.h>
#include <string.h>

/** @brief Sample Pearson correlation, clamped to [-1, 1]. */
static datamunge_status pearson_r(const double* x, const double* y, size_t n, double* out) {
  datamunge_stats_TestMoments mx, my;
  long double                 xx = 0, yy = 0, xy = 0;
  double                      r, t;
  size_t                      i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, n, 3));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, n, 3));
  DATAMUNGE_TRY(datamunge_stats_detail_test_moments(x, n, &mx));
  DATAMUNGE_TRY(datamunge_stats_detail_test_moments(y, n, &my));
  for (i = 0; i < n; ++i) {
    const long double a = x[i] - mx.mean, b = y[i] - my.mean;
    xx += a * a;
    yy += b * b;
    xy += a * b;
  }
  if (!(xx > 0) || !(yy > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "correlation_test: constant sample");
  r    = (double)(xy / sqrtl(xx) / sqrtl(yy));
  t    = r < -1.0 ? -1.0 : r; /* std::clamp(r, -1.0, 1.0) */
  *out = 1.0 < t ? 1.0 : t;
  return DATAMUNGE_OK;
}

/** @brief t statistic r sqrt((n - 2) / (1 - r^2)) and its p-value. */
static datamunge_status from_r(double r, double n, datamunge_stats_Alternative alternative,
                               datamunge_stats_HypothesisTestResult* result) {
  const double df = n - 2.0;
  double       t;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  t                   = r * sqrt(df / (1.0 - r * r));
  result->statistic   = t;
  result->parameter1  = df;
  DATAMUNGE_TRY(datamunge_stats_detail_student_test_p(t, df, alternative, &result->p_value));
  result->estimate1   = r;
  result->alternative = alternative;
  return DATAMUNGE_OK;
}

/** @brief Sets the method and moves @p result into @p out. */
static datamunge_status finish(datamunge_stats_HypothesisTestResult* result, const char* method,
                               datamunge_stats_HypothesisTestResult* out) {
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pearson_correlation_test(const double* x, size_t nx, const double* y, size_t ny,
                                                          datamunge_stats_Alternative alternative, double conf_level,
                                                          datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double                               n, r = 0, z, se_z, crit = 0;
  if (nx != ny || nx < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pearson_correlation_test: x and y must have equal length >= 3");
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(conf_level));
  n = (double)nx;
  DATAMUNGE_TRY(pearson_r(x, y, nx, &r));
  DATAMUNGE_TRY(from_r(r, n, alternative, &result));
  if (n <= 3) return finish(&result, "Pearson's product-moment correlation", out);
  z                   = atanh(r);
  se_z                = 1.0 / sqrt(n - 3.0);
  result.has_conf_int = 1;
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) {
    DATAMUNGE_TRY(datamunge_random_normal_quantile(1.0 - 0.5 * (1.0 - conf_level), 0.0, 1.0, &crit));
    result.conf_int_lower = tanh(z - crit * se_z);
    result.conf_int_upper = tanh(z + crit * se_z);
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    DATAMUNGE_TRY(datamunge_random_normal_quantile(conf_level, 0.0, 1.0, &crit));
    result.conf_int_lower = -1.0;
    result.conf_int_upper = tanh(z + crit * se_z);
  } else {
    DATAMUNGE_TRY(datamunge_random_normal_quantile(conf_level, 0.0, 1.0, &crit));
    result.conf_int_lower = tanh(z - crit * se_z);
    result.conf_int_upper = 1.0;
  }
  return finish(&result, "Pearson's product-moment correlation", out);
}

datamunge_status datamunge_stats_spearman_correlation_test(const double* x, size_t nx, const double* y, size_t ny,
                                                           datamunge_stats_Alternative          alternative,
                                                           datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double*                              ranks;
  double                               rho = 0;
  datamunge_status                     s;
  if (nx != ny || nx < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "spearman_correlation_test: x and y must have equal length >= 3");
  ranks = (double*)datamunge_alloc(2 * nx * sizeof(double));
  if (!ranks) return datamunge_error(DATAMUNGE_NO_MEMORY, "spearman_correlation_test: out of memory");
  s = datamunge_stats_rank_with_ties(x, nx, ranks);
  if (s == DATAMUNGE_OK) s = datamunge_stats_rank_with_ties(y, ny, ranks + nx);
  if (s == DATAMUNGE_OK) s = pearson_r(ranks, ranks + nx, nx, &rho);
  datamunge_free(ranks);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(from_r(rho, (double)nx, alternative, &result));
  return finish(&result, "Spearman's rank correlation rho", out);
}

/** @brief Sort keys: by (x, y) when @p by_y is 0, else by y alone. */
typedef struct kt_keys {
  const double* x;
  const double* y;
  int           by_y;
} kt_keys;

static int kt_less(const kt_keys* k, size_t a, size_t b) {
  if (k->by_y) return k->y[a] < k->y[b];
  return k->x[a] != k->x[b] ? k->x[a] < k->x[b] : k->y[a] < k->y[b];
}

/** @brief Stable bottom-up merge sort of @p order (the counts only depend on the sorted keys). */
static void kt_sort(size_t* order, size_t* tmp, size_t n, const kt_keys* keys) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = kt_less(keys, order[j], order[i]) ? order[j++] : order[i++];
      while (i < mid) tmp[k++] = order[i++];
      while (j < hi) tmp[k++] = order[j++];
    }
    memcpy(order, tmp, n * sizeof *order);
  }
}

/** @brief Tied pairs among adjacent equal runs: mode 0 x, 1 x and y, 2 y. */
static long long kt_tied(const size_t* order, size_t n, const double* x, const double* y, int mode) {
  long long total = 0, run = 1;
  size_t    k;
  for (k = 1; k < n; ++k) {
    const size_t a = order[k - 1], b = order[k];
    const int    same = mode == 0 ? x[a] == x[b] : mode == 1 ? (x[a] == x[b] && y[a] == y[b]) : y[a] == y[b];
    if (same) {
      ++run;
    } else {
      total += run * (run - 1) / 2;
      run = 1;
    }
  }
  return total + run * (run - 1) / 2;
}

datamunge_status datamunge_stats_kendall_tau(const double* x, size_t nx, const double* y, size_t ny,
                                             datamunge_stats_KendallTau* out) {
  const size_t               n = nx;
  size_t *                   order, *tmp, width, lo, k;
  double *                   v, *buffer, *v_base;
  long long                  n_x, n_xy, n_y, swaps = 0, n0;
  kt_keys                    keys;
  datamunge_stats_KendallTau r;
  double                     denom;
  if (nx != ny || nx < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kendall_tau: need two equal-length vectors of length >= 2");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(x, n, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(y, n, 2));
  order  = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  v      = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!order || !v) {
    datamunge_free(order);
    datamunge_free(v);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "kendall_tau: out of memory");
  }
  tmp    = order + n;
  v_base = v;
  buffer = v + n;
  for (k = 0; k < n; ++k) order[k] = k;
  keys.x    = x;
  keys.y    = y;
  keys.by_y = 0;
  kt_sort(order, tmp, n, &keys);
  n_x  = kt_tied(order, n, x, y, 0);
  n_xy = kt_tied(order, n, x, y, 1);
  /* Merge sort on y counts the swaps: each is a pair with x_i < x_j (or tied x) and y_i > y_j. */
  for (k = 0; k < n; ++k) v[k] = y[order[k]];
  for (width = 1; width < n; width *= 2) {
    double* t;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       i = lo, j = mid, kk = lo;
      while (i < mid && j < hi) {
        if (v[j] < v[i]) {
          swaps += (long long)(mid - i);
          buffer[kk++] = v[j++];
        } else {
          buffer[kk++] = v[i++];
        }
      }
      while (i < mid) buffer[kk++] = v[i++];
      while (j < hi) buffer[kk++] = v[j++];
    }
    t      = v;
    v      = buffer;
    buffer = t;
  }
  keys.by_y = 1;
  kt_sort(order, tmp, n, &keys);
  n_y = kt_tied(order, n, x, y, 2);
  datamunge_free(order);
  datamunge_free(v_base);

  n0           = (long long)n * (long long)(n - 1) / 2;
  r.ties_xy    = n_xy;
  r.ties_x     = n_x - n_xy;
  r.ties_y     = n_y - n_xy;
  r.discordant = swaps; /* pairs tied in x are sorted by y, so they never swap */
  r.concordant = n0 - n_x - n_y + n_xy - r.discordant;
  r.tau_a      = (double)(r.concordant - r.discordant) / (double)n0;
  denom        = sqrt((double)(n0 - n_x) * (double)(n0 - n_y));
  r.tau_b      = denom > 0 ? (double)(r.concordant - r.discordant) / denom : 0.0;
  *out         = r;
  return DATAMUNGE_OK;
}
