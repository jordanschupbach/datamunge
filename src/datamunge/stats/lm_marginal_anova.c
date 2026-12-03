/** @file lm_marginal_anova.c
 *  @brief Marginal term tests with the full linear model's error estimate
 *         (datamunge/stats/lm_marginal_anova.h).
 */
#include <datamunge/stats/lm_marginal_anova.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

/** @brief Whether sorted @p a contains every element of sorted @p b (multiset inclusion). */
static int lma_includes(const size_t* a, size_t na, const size_t* b, size_t nb) {
  size_t i = 0, j = 0;
  while (i < na && j < nb) {
    if (b[j] < a[i]) return 0;
    if (!(a[i] < b[j])) ++j;
    ++i;
  }
  return j == nb;
}

/** @brief Extra sum of squares of the final columns of a joint hypothesis.
 *
 *  Cholesky whitening first projects out the restriction on the omitted (adjusting) columns; the
 *  squared whitened coordinates of the tested columns give the conditional Wald quadratic form.
 *  The coefficient scale is removed before factoring to accommodate columns in different units.
 *  @param work 2 count^2 + 2 count long doubles of scratch. */
static datamunge_status lma_term_sum_sq(const double* coefficients, size_t p, const double* covariance,
                                        const size_t* columns, size_t count, size_t omitted,
                                        long double variance_scale, long double* work, double* out) {
  long double* correlation = work;
  long double* L = correlation + count * count;
  long double* scale = L + count * count;
  long double* transformed = scale + count;
  long double sum_sq = 0;
  size_t i, j;
  int ok = 0;
  for (i = 0; i < 2 * count * count + 2 * count; ++i) work[i] = 0;
  for (i = 0; i < count; ++i) {
    scale[i] = sqrtl((long double)covariance[columns[i] * p + columns[i]]);
    if (!(scale[i] > 0) || !isfinite(scale[i]))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LM::marginal_anova: degenerate coefficient information");
    correlation[i * count + i] = 1;
    for (j = 0; j < i; ++j)
      correlation[i * count + j] = covariance[columns[i] * p + columns[j]] / scale[i] / scale[j];
  }
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(correlation, count, count),
                                             datamunge_mat_ld_of(L, count, count), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LM::marginal_anova: hypothesis lost numerical estimability");
  for (i = 0; i < count; ++i) {
    long double value = (long double)coefficients[columns[i]] / scale[i];
    for (j = 0; j < i; ++j) value = fmal(-L[i * count + j], transformed[j], value);
    transformed[i] = value / L[i * count + i];
    if (i >= omitted) sum_sq += transformed[i] * transformed[i];
  }
  sum_sq *= variance_scale;
  if (!isfinite(sum_sq) || sum_sq > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "LM::marginal_anova: nonfinite term sum of squares");
  *out = (double)sum_sq;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lm_marginal_anova(const double* coefficients, size_t p, const double* covariance,
                                                  const double* xtx_inverse, double sigma2, size_t residual_df,
                                                  double rss, int has_intercept,
                                                  const datamunge_stats_LmTermGroup* terms, size_t nterms,
                                                  datamunge_stats_MarginalAnovaType type,
                                                  datamunge_stats_AnovaRow* out) {
  const size_t intercept = has_intercept ? 1 : 0;
  size_t total = 0, t, c, k;
  size_t* columns;
  long double* work;
  datamunge_status st = DATAMUNGE_OK;
  if (type != DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_II && type != DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_III)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM::marginal_anova: unknown ANOVA type");
  if (nterms == 0) return DATAMUNGE_OK;
  for (t = 0; t < nterms; ++t) {
    if (terms[t].ncolumns > SIZE_MAX - total) return datamunge_error(DATAMUNGE_NO_MEMORY, "LM::marginal_anova: out of memory");
    total += terms[t].ncolumns;
  }
  if (total > SIZE_MAX / sizeof(size_t) || (total != 0 && total > (SIZE_MAX / sizeof(long double) - 2) / (2 * total + 2)))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "LM::marginal_anova: out of memory");
  columns = (size_t*)datamunge_alloc((total ? total : 1) * sizeof(size_t));
  work = (long double*)datamunge_alloc((2 * total * total + 2 * total + 1) * sizeof(long double));
  if (!columns || !work) {
    datamunge_free(columns);
    datamunge_free(work);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "LM::marginal_anova: out of memory");
  }
  for (t = 0; t < nterms && st == DATAMUNGE_OK; ++t) {
    const datamunge_stats_LmTermGroup* term = &terms[t];
    size_t count = 0, omitted, df;
    double sum_sq = 0, mean_sq, statistic, pv;
    if (type == DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_II)
      for (c = 0; c < nterms; ++c)
        if (terms[c].nfactors > term->nfactors &&
            lma_includes(terms[c].factors, terms[c].nfactors, term->factors, term->nfactors))
          for (k = 0; k < terms[c].ncolumns; ++k) columns[count++] = terms[c].column_indices[k] + intercept;
    omitted = count;
    for (k = 0; k < term->ncolumns; ++k) columns[count++] = term->column_indices[k] + intercept;
    df = term->ncolumns;
    st = sigma2 > 0 ? lma_term_sum_sq(coefficients, p, covariance, columns, count, omitted, sigma2, work, &sum_sq)
                    : lma_term_sum_sq(coefficients, p, xtx_inverse, columns, count, omitted, 1, work, &sum_sq);
    if (st != DATAMUNGE_OK) break;
    mean_sq = sum_sq / (double)df;
    statistic = mean_sq / sigma2;
    if (isnan(statistic)) {
      pv = statistic;
    } else {
      st = datamunge_stats_detail_f_test_survival(statistic, (double)df, (double)residual_df, &pv);
      if (st != DATAMUNGE_OK) break;
    }
    out[t].degrees_of_freedom = df;
    out[t].sum_sq = sum_sq;
    out[t].mean_sq = mean_sq;
    out[t].f_value = statistic;
    out[t].p_value = pv;
  }
  datamunge_free(columns);
  datamunge_free(work);
  if (st != DATAMUNGE_OK) return st;
  out[nterms].degrees_of_freedom = residual_df;
  out[nterms].sum_sq = rss;
  out[nterms].mean_sq = sigma2;
  out[nterms].f_value = 0;
  out[nterms].p_value = 0;
  return DATAMUNGE_OK;
}
