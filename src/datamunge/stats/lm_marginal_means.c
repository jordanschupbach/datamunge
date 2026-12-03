/** @file lm_marginal_means.c
 *  @brief Marginal means and contrasts for a fitted linear model (datamunge/stats/lm_marginal_means.h).
 */
#include <datamunge/stats/lm_marginal_means.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

/** @brief Narrows a finite estimate, covariance entry or limit. */
static datamunge_status lmm_output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "LM::estimated_marginal_means: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Allocates rows x cols zeroed long doubles (at least one), or NULL. */
static long double* lmm_zeros(size_t rows, size_t cols) {
  long double* m;
  size_t i, count;
  if (cols != 0 && rows > SIZE_MAX / sizeof(long double) / cols) return NULL;
  count = rows * cols;
  m = (long double*)datamunge_alloc((count ? count : 1) * sizeof(long double));
  if (m)
    for (i = 0; i < count; ++i) m[i] = 0;
  return m;
}

/** @brief Evaluates a family of linear functions (count x p) and propagates the coefficient covariance. */
static datamunge_status lmm_summarize(const long double* functions, size_t count, size_t p, const double* beta,
                                      const double* covariance, size_t df, double confidence_level, int simultaneous,
                                      datamunge_stats_MarginalEstimate* estimates, double* out_covariance) {
  size_t family_size, i, j, k;
  double tail, quantile, critical;
  long double* projected;
  datamunge_status st = DATAMUNGE_OK;
  if (count == 0) return DATAMUNGE_OK;
  family_size = simultaneous ? count : 1u;
  tail = (1 - confidence_level) / (2.0 * (double)family_size);
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(tail, (double)df, &quantile));
  critical = -quantile;
  projected = lmm_zeros(count, p);
  if (!projected) return datamunge_error(DATAMUNGE_NO_MEMORY, "LM::estimated_marginal_means: out of memory");
  for (i = 0; i < count; ++i)
    for (j = 0; j < p; ++j)
      for (k = 0; k < p; ++k) projected[i * p + j] += functions[i * p + k] * covariance[k * p + j];

  for (i = 0; i < count && st == DATAMUNGE_OK; ++i) {
    long double estimate = 0, variance = 0, se, half_width;
    datamunge_stats_MarginalEstimate e;
    for (j = 0; j < p; ++j) estimate += functions[i * p + j] * beta[j];
    for (j = 0; j <= i; ++j) {
      long double entry = 0;
      double narrowed = 0;
      for (k = 0; k < p; ++k) entry += projected[i * p + k] * functions[j * p + k];
      if (i == j) {
        /* Roundoff in a covariance quadratic form can put a zero just below zero. */
        entry = entry < 0.0L ? 0.0L : entry;
        variance = entry;
      }
      st = lmm_output(entry, &narrowed);
      if (st != DATAMUNGE_OK) break;
      out_covariance[i * count + j] = out_covariance[j * count + i] = narrowed;
    }
    if (st != DATAMUNGE_OK) break;
    se = sqrtl(variance);
    half_width = critical * se;
    if ((st = lmm_output(estimate, &e.estimate)) != DATAMUNGE_OK) break;
    if ((st = lmm_output(se, &e.standard_error)) != DATAMUNGE_OK) break;
    if ((st = lmm_output(estimate - half_width, &e.lower)) != DATAMUNGE_OK) break;
    if ((st = lmm_output(estimate + half_width, &e.upper)) != DATAMUNGE_OK) break;
    estimates[i] = e;
  }
  datamunge_free(projected);
  return st;
}

datamunge_status datamunge_stats_lm_marginal_means(const double* x, size_t n, size_t p, const size_t* groups,
                                                  size_t ngroups, const double* weights, const double* contrasts,
                                                  size_t ncontrasts, size_t contrast_cols, const double* coefficients,
                                                  const double* covariance, size_t residual_df,
                                                  double confidence_level, int simultaneous,
                                                  datamunge_stats_MarginalEstimate* means, double* means_covariance,
                                                  datamunge_stats_MarginalEstimate* contrast_estimates,
                                                  double* contrast_covariance) {
  double* max_weights;
  long double *total_weights, *mean_rows, *comparison;
  datamunge_status st;
  size_t i, j, k;
  if (n == 0 || !(confidence_level > 0 && confidence_level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM::estimated_marginal_means: invalid grid or interval options");
  if (weights)
    for (i = 0; i < n; ++i)
      if (!(weights[i] >= 0 && isfinite(weights[i])))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "LM::estimated_marginal_means: invalid weight or contrast coefficient");
  for (i = 0; i < ncontrasts * contrast_cols; ++i)
    if (!isfinite(contrasts[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "LM::estimated_marginal_means: invalid weight or contrast coefficient");
  for (i = 0; i < n * p; ++i)
    if (!isfinite(x[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "LM::estimated_marginal_means: missing or nonfinite grid predictor");

  max_weights = (double*)datamunge_alloc((ngroups ? ngroups : 1) * sizeof(double));
  if (!max_weights) return datamunge_error(DATAMUNGE_NO_MEMORY, "LM::estimated_marginal_means: out of memory");
  for (k = 0; k < ngroups; ++k) max_weights[k] = 0;
  for (i = 0; i < n; ++i) {
    const double w = weights ? weights[i] : 1.0;
    max_weights[groups[i]] = max_weights[groups[i]] < w ? w : max_weights[groups[i]];
  }
  for (k = 0; k < ngroups; ++k)
    if (max_weights[k] == 0.0) {
      datamunge_free(max_weights);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "LM::estimated_marginal_means: every group needs positive total weight");
    }
  if (contrast_cols != ngroups && (ncontrasts != 0 || contrast_cols != 0)) {
    datamunge_free(max_weights);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LM::estimated_marginal_means: contrast columns must match groups");
  }
  total_weights = lmm_zeros(ngroups, 1);
  mean_rows = lmm_zeros(ngroups, p);
  comparison = lmm_zeros(ncontrasts, p);
  if (!total_weights || !mean_rows || !comparison) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "LM::estimated_marginal_means: out of memory");
  } else {
    for (i = 0; i < n; ++i) {
      const size_t group = groups[i];
      const long double value = (long double)(weights ? weights[i] : 1.0) / max_weights[group];
      total_weights[group] += value;
      for (j = 0; j < p; ++j) mean_rows[group * p + j] += value * x[i * p + j];
    }
    for (i = 0; i < ngroups; ++i)
      for (j = 0; j < p; ++j) mean_rows[i * p + j] /= total_weights[i];
    for (i = 0; i < ncontrasts; ++i)
      for (j = 0; j < p; ++j)
        for (k = 0; k < ngroups; ++k) comparison[i * p + j] += contrasts[i * ngroups + k] * mean_rows[k * p + j];
    st = lmm_summarize(mean_rows, ngroups, p, coefficients, covariance, residual_df, confidence_level, simultaneous,
                       means, means_covariance);
    if (st == DATAMUNGE_OK)
      st = lmm_summarize(comparison, ncontrasts, p, coefficients, covariance, residual_df, confidence_level,
                         simultaneous, contrast_estimates, contrast_covariance);
  }
  datamunge_free(max_weights);
  datamunge_free(total_weights);
  datamunge_free(mean_rows);
  datamunge_free(comparison);
  return st;
}
