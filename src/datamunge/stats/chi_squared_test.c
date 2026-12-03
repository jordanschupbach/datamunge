/** @file chi_squared_test.c
 *  @brief Chi-square and power-divergence tests (chi_squared_test.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/chi_squared_test.h>
#include <datamunge/stats/detail/test_common.h>
#include <math.h>
#include <string.h>

/** @brief Validates counts and probabilities; *probs receives an owned copy (uniform if none). */
static datamunge_status gof_check(const double* observed, size_t n, const double* probabilities,
                                  size_t probability_count, double** probs, double* total) {
  double  probability_sum = 0, sum = 0.0;
  double* p;
  size_t  i, k;
  *probs = NULL;
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared_goodness_of_fit: need at least 2 categories");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(observed, n, 2));
  for (i = 0; i < n; ++i)
    if (observed[i] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared: counts must be nonnegative");
  k = probability_count == 0 ? n : probability_count;
  if (k != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "chi_squared_goodness_of_fit: expected_probabilities size mismatch");
  p = (double*)datamunge_alloc(n * sizeof(double));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "chi_squared: out of memory");
  for (i = 0; i < n; ++i) p[i] = probability_count == 0 ? 1.0 / (double)n : probabilities[i];
  for (i = 0; i < n; ++i) {
    if (!isfinite(p[i]) || p[i] <= 0) {
      datamunge_free(p);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "chi_squared: expected probabilities must be positive and finite");
    }
    probability_sum += p[i];
  }
  if (fabs(probability_sum - 1) > 1e-10) {
    datamunge_free(p);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared: probabilities must sum to one");
  }
  for (i = 0; i < n; ++i) sum += observed[i];
  if (!(sum > 0) || !isfinite(sum)) {
    datamunge_free(p);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared: positive finite total required");
  }
  *probs = p;
  *total = sum;
  return DATAMUNGE_OK;
}

/** @brief Moves @p result into @p out after setting its method. */
static datamunge_status finish(datamunge_stats_HypothesisTestResult* result, const char* method,
                               datamunge_stats_HypothesisTestResult* out) {
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(result, datamunge_text_of(method)));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = *result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_chi_squared_goodness_of_fit(const double* observed, size_t n,
                                                             const double* probabilities, size_t probability_count,
                                                             datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double*                              p      = NULL;
  double                               total = 0, statistic = 0.0, df;
  size_t                               i;
  DATAMUNGE_TRY(gof_check(observed, n, probabilities, probability_count, &p, &total));
  for (i = 0; i < n; ++i) {
    const double expected = total * p[i];
    const double diff     = observed[i] - expected;
    statistic += diff * diff / expected;
  }
  datamunge_free(p);
  df                = (double)(n - 1);
  result.statistic  = statistic;
  result.parameter1 = df;
  result.p_value    = datamunge_stats_detail_chi_squared_test_survival(statistic, df);
  return finish(&result, "Chi-squared test for given probabilities", out);
}

datamunge_status datamunge_stats_power_divergence_test(const double* observed, size_t n, const double* probabilities,
                                                       size_t probability_count, double power,
                                                       size_t estimated_parameters,
                                                       datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double*                              p      = NULL;
  double                               total = 0;
  long double                          sum = 0.0L, count = 0.0L, lambda, divergence = 0, scaled;
  int                                  reverse;
  size_t                               i;
  DATAMUNGE_TRY(gof_check(observed, n, probabilities, probability_count, &p, &total));
  if (!isfinite(power) || estimated_parameters >= n - 1) {
    datamunge_free(p);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power_divergence_test: invalid power or degrees of freedom");
  }
  for (i = 0; i < n; ++i) sum = sum + p[i];
  for (i = 0; i < n; ++i) count = count + observed[i];
  /* Swapping observed and expected maps lambda to -1 - lambda and avoids dividing by a small
   * value near the reverse likelihood-ratio limit. */
  reverse = power < -.5;
  lambda  = reverse ? -1 - (long double)power : power;
  for (i = 0; i < n; ++i) {
    const long double expected = count * (p[i] / sum);
    const long double x        = reverse ? expected : observed[i];
    const long double y        = reverse ? observed[i] : expected;
    long double       difference, relative;
    if (x == 0) {
      divergence += y;
      continue;
    }
    if (y == 0 && lambda >= 0) {
      divergence = (long double)INFINITY;
      break;
    }
    difference = x - y;
    relative   = y == 0 ? (long double)INFINITY : difference / y;
    /* The linear residuals sum to zero: subtract them term by term, evaluating the Taylor
     * remainder directly near equality. */
    if (fabsl(relative) < 1e-3L && fabsl(lambda * relative) < 1e-3L) {
      long double term = .5L, series = term;
      int         order;
      for (order = 3; order <= 7; ++order) {
        term *= ((lambda - (order - 2)) * relative) / order;
        series += term;
      }
      divergence += ((difference * relative) * (lambda + 1)) * series;
    } else {
      const long double log_ratio = y == 0 ? relative : logl(x / y);
      divergence += x * (lambda == 0 ? log_ratio : expm1l(lambda * log_ratio) / lambda) - difference;
    }
  }
  datamunge_free(p);
  scaled            = 2 * (divergence / (lambda + 1));
  result.statistic  = (double)(0.0L < scaled ? scaled : 0.0L);
  result.parameter1 = (double)(n - 1 - estimated_parameters);
  result.p_value    = datamunge_stats_detail_chi_squared_test_survival(result.statistic, result.parameter1);
  return finish(&result, "Cressie-Read power-divergence test", out);
}

datamunge_status datamunge_stats_chi_squared_test_independence(const double* table, size_t size, size_t nrows,
                                                               size_t ncols, int correct,
                                                               datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  double *                             row_sums, *col_sums;
  double                               total = 0.0, statistic = 0.0, df;
  int                                  apply_yates;
  size_t                               i, j;
  if (nrows < 2 || ncols < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared_test_independence: need at least a 2x2 table");
  if (nrows > size / ncols || size != nrows * ncols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "chi_squared_test_independence: table size must equal nrows * ncols");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(table, size, 4));
  for (i = 0; i < size; ++i)
    if (table[i] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared: counts must be nonnegative");
  row_sums = (double*)datamunge_calloc(nrows, sizeof(double));
  col_sums = (double*)datamunge_calloc(ncols, sizeof(double));
  if (!row_sums || !col_sums) {
    datamunge_free(row_sums);
    datamunge_free(col_sums);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "chi_squared: out of memory");
  }
  for (i = 0; i < nrows; ++i)
    for (j = 0; j < ncols; ++j) {
      const double v = table[i * ncols + j];
      row_sums[i] += v;
      col_sums[j] += v;
      total += v;
    }
  if (!isfinite(total)) {
    datamunge_free(row_sums);
    datamunge_free(col_sums);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared: total overflow");
  }
  for (i = 0; i < nrows; ++i)
    if (!(row_sums[i] > 0)) goto margins;
  for (j = 0; j < ncols; ++j)
    if (!(col_sums[j] > 0)) goto margins;
  apply_yates = correct && nrows == 2 && ncols == 2;
  for (i = 0; i < nrows; ++i)
    for (j = 0; j < ncols; ++j) {
      const double expected = (row_sums[i] / total) * col_sums[j];
      double       diff     = fabs(table[i * ncols + j] - expected);
      if (apply_yates) diff = 0.0 < diff - 0.5 ? diff - 0.5 : 0.0;
      statistic += diff * diff / expected;
    }
  datamunge_free(row_sums);
  datamunge_free(col_sums);
  df                = (double)((nrows - 1) * (ncols - 1));
  result.statistic  = statistic;
  result.parameter1 = df;
  result.p_value    = datamunge_stats_detail_chi_squared_test_survival(statistic, df);
  return finish(&result,
                apply_yates ? "Pearson's Chi-squared test with Yates' continuity correction"
                            : "Pearson's Chi-squared test",
                out);
margins:
  datamunge_free(row_sums);
  datamunge_free(col_sums);
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chi_squared: positive margins required");
}
