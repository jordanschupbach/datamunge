/** @file lm_covariance.c
 *  @brief Heteroscedastic, serial-correlation and cluster sandwich covariance of linear models
 *         (datamunge/stats/lm_covariance.h).
 */
#include <datamunge/stats/lm_covariance.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Midpoint without overflow, correctly rounded where possible (algorithm of P0811R3).
 *  Same helper as cluster_covariance.c (kept private there). */
static long double lc_midpoint(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a;
  const long double abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Adds the symmetric part of multiplier * a b' to the lower triangle of @p sum (p x p). */
static void lc_add_cross_product(long double* sum, size_t p, const long double* a, const long double* b,
                                 long double multiplier) {
  size_t i, j;
  for (i = 0; i < p; ++i)
    for (j = 0; j <= i; ++j) sum[i * p + j] += multiplier * lc_midpoint(a[i] * b[j], b[i] * a[j]);
}

/** @brief Mirrors multiplier * sum into @p out and checks the finite double range. */
static datamunge_status lc_finish(const long double* sum, size_t p, long double multiplier, double* out) {
  size_t i, j;
  for (i = 0; i < p; ++i) {
    for (j = 0; j <= i; ++j) {
      const long double value = multiplier * sum[i * p + j];
      if (!isfinite(value) || fabsl(value) > DBL_MAX)
        return datamunge_error(DATAMUNGE_OVERFLOW, "LM covariance: entry exceeds finite double range");
      out[i * p + j] = out[j * p + i] = (double)value;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Allocates an n x p long double array, guarding the size product. */
static long double* lc_alloc_ld(size_t n, size_t p) {
  if (p != 0 && n > SIZE_MAX / sizeof(long double) / p) return NULL;
  return (long double*)datamunge_alloc((n * p != 0 ? n * p : 1) * sizeof(long double));
}

datamunge_status datamunge_stats_lm_sandwich_scores(const datamunge_stats_LmDesign* design, const double* xtx_inverse,
                                                   const double* residuals, const double* weights,
                                                   datamunge_stats_HcCovariance estimator, long double* scores) {
  const size_t n = design->rows, p = design->cols;
  const int leverage_adjusted =
      estimator == DATAMUNGE_STATS_HC_COVARIANCE_HC2 || estimator == DATAMUNGE_STATS_HC_COVARIANCE_HC3;
  size_t i, j, k;
  for (i = 0; i < n * p; ++i) scores[i] = 0;
  for (i = 0; i < n; ++i) {
    long double* score = scores + i * p;
    long double leverage = 0, residual;
    if (!design->dense) {
      const size_t first = design->row_ptr[i], last = design->row_ptr[i + 1];
      for (j = 0; j < p; ++j)
        for (k = first; k < last; ++k)
          score[j] += (long double)xtx_inverse[j * p + design->col_idx[k]] * design->values[k];
      if (leverage_adjusted)
        for (k = first; k < last; ++k) leverage += score[design->col_idx[k]] * design->values[k];
    } else {
      const double* row = design->dense + i * p;
      for (j = 0; j < p; ++j)
        for (k = 0; k < p; ++k) score[j] += (long double)xtx_inverse[j * p + k] * row[k];
      if (leverage_adjusted)
        for (j = 0; j < p; ++j) leverage += score[j] * row[j];
    }
    residual = residuals[i];
    if (weights) residual *= sqrt(weights[i]);
    if (leverage_adjusted) {
      const long double remaining = 1 - leverage;
      if (!(remaining > 16 * DBL_EPSILON))
        return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "LM covariance: leverage equals one to working precision");
      residual /= estimator == DATAMUNGE_STATS_HC_COVARIANCE_HC2 ? sqrtl(remaining) : remaining;
    }
    for (j = 0; j < p; ++j) score[j] *= residual;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lm_heteroscedastic_covariance(const datamunge_stats_LmDesign* design,
                                                              const double* xtx_inverse, const double* residuals,
                                                              const double* weights, size_t residual_df,
                                                              datamunge_stats_HcCovariance estimator, double* out) {
  const size_t n = design->rows, p = design->cols;
  long double *scores, *sum;
  long double multiplier;
  datamunge_status st;
  size_t i;
  if (estimator != DATAMUNGE_STATS_HC_COVARIANCE_HC0 && estimator != DATAMUNGE_STATS_HC_COVARIANCE_HC1 &&
      estimator != DATAMUNGE_STATS_HC_COVARIANCE_HC2 && estimator != DATAMUNGE_STATS_HC_COVARIANCE_HC3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM covariance: unrecognized HC estimator");
  scores = lc_alloc_ld(n, p);
  sum = lc_alloc_ld(p, p);
  if (!scores || !sum) {
    datamunge_free(scores);
    datamunge_free(sum);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "LM covariance: out of memory");
  }
  st = datamunge_stats_lm_sandwich_scores(design, xtx_inverse, residuals, weights, estimator, scores);
  if (st == DATAMUNGE_OK) {
    for (i = 0; i < p * p; ++i) sum[i] = 0;
    for (i = 0; i < n; ++i) lc_add_cross_product(sum, p, scores + i * p, scores + i * p, 1);
    multiplier = estimator == DATAMUNGE_STATS_HC_COVARIANCE_HC1 ? (long double)n / residual_df : 1;
    st = lc_finish(sum, p, multiplier, out);
  }
  datamunge_free(scores);
  datamunge_free(sum);
  return st;
}

datamunge_status datamunge_stats_lm_newey_west_covariance(const datamunge_stats_LmDesign* design,
                                                         const double* xtx_inverse, const double* residuals,
                                                         const double* weights, size_t residual_df, size_t max_lag,
                                                         int adjust_degrees_of_freedom, double* out) {
  const size_t n = design->rows, p = design->cols;
  long double *scores, *sum;
  datamunge_status st;
  size_t i, lag;
  if (max_lag >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LM Newey-West covariance: lag must be less than fitted row count");
  if (max_lag == 0)
    return datamunge_stats_lm_heteroscedastic_covariance(
        design, xtx_inverse, residuals, weights, residual_df,
        adjust_degrees_of_freedom ? DATAMUNGE_STATS_HC_COVARIANCE_HC1 : DATAMUNGE_STATS_HC_COVARIANCE_HC0, out);
  scores = lc_alloc_ld(n, p);
  sum = lc_alloc_ld(p, p);
  if (!scores || !sum) {
    datamunge_free(scores);
    datamunge_free(sum);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "LM covariance: out of memory");
  }
  st = datamunge_stats_lm_sandwich_scores(design, xtx_inverse, residuals, weights, DATAMUNGE_STATS_HC_COVARIANCE_HC0,
                                          scores);
  if (st == DATAMUNGE_OK) {
    long double multiplier;
    for (i = 0; i < p * p; ++i) sum[i] = 0;
    for (i = 0; i < n; ++i) lc_add_cross_product(sum, p, scores + i * p, scores + i * p, 1);
    for (lag = 1; lag <= max_lag; ++lag) {
      const long double weight = 1 - (long double)lag / (max_lag + 1);
      for (i = lag; i < n; ++i) lc_add_cross_product(sum, p, scores + i * p, scores + (i - lag) * p, 2 * weight);
    }
    multiplier = adjust_degrees_of_freedom ? (long double)n / residual_df : 1;
    st = lc_finish(sum, p, multiplier, out);
  }
  datamunge_free(scores);
  datamunge_free(sum);
  return st;
}

datamunge_status datamunge_stats_lm_cluster_robust_covariance(const datamunge_stats_LmDesign* design,
                                                             const double* xtx_inverse, const double* residuals,
                                                             const double* weights, size_t residual_df,
                                                             const int64_t* const* labels, size_t ndims,
                                                             int finite_sample_adjustment,
                                                             datamunge_stats_ClusterCovarianceResult* out) {
  const size_t n = design->rows, p = design->cols;
  long double* scores = lc_alloc_ld(n, p);
  datamunge_status st;
  if (!scores) return datamunge_error(DATAMUNGE_NO_MEMORY, "LM covariance: out of memory");
  st = datamunge_stats_lm_sandwich_scores(design, xtx_inverse, residuals, weights, DATAMUNGE_STATS_HC_COVARIANCE_HC0,
                                          scores);
  if (st == DATAMUNGE_OK)
    st = datamunge_stats_cluster_covariance_from_scores(scores, n, n ? p : 0, labels, ndims, residual_df,
                                                        finite_sample_adjustment, out);
  datamunge_free(scores);
  return st;
}
