/** @file lm_specification.c
 *  @brief Auxiliary-regression diagnostics for fitted linear models (datamunge/stats/lm_specification.h).
 */
#include <datamunge/stats/lm_specification.h>

#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Sum of squares and rank of an auxiliary regression. */
typedef struct lsp_Projection {
  size_t rank;           /**< Numerical dimension of the fitted subspace. */
  long double explained; /**< Squared norm of the fitted part. */
  long double residual;  /**< Squared norm of the part orthogonal to the fitted subspace. */
} lsp_Projection;

/** @brief Allocates rows x cols zeroed long doubles (at least one), or NULL on overflow/failure. */
static long double* lsp_zeros(size_t rows, size_t cols) {
  long double* m;
  size_t i, count;
  if (cols != 0 && rows > SIZE_MAX / sizeof(long double) / cols) return NULL;
  count = rows * cols;
  m = (long double*)datamunge_alloc((count ? count : 1) * sizeof(long double));
  if (m)
    for (i = 0; i < count; ++i) m[i] = 0;
  return m;
}

/** @brief Out-of-memory status. */
static datamunge_status lsp_no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "LM specification test: out of memory");
}

/** @brief Stores a pivoted QR factor in the n x c design (row-major) and its reflector multipliers.
 *  The active part of each eliminated column stores its Householder vector.
 *  @param multipliers Receives up to min(n, c) multipliers.  @param rank Receives their count. */
static void lsp_factor_design(long double* d, size_t n, size_t c, long double* multipliers, size_t* rank_out) {
  const size_t limit = c < n ? c : n;
  size_t i, j, rank = 0;
  long double cutoff = 0;
  for (j = 0; j < c; ++j) {
    long double scale = 0;
    for (i = 0; i < n; ++i) {
      const long double a = fabsl(d[i * c + j]);
      scale = scale < a ? a : scale;
    }
    if (scale > 0)
      for (i = 0; i < n; ++i) d[i * c + j] /= scale;
  }
  for (; rank < limit; ++rank) {
    size_t pivot = rank;
    long double largest_norm2 = 0, norm, reflector_norm2 = 0, multiplier;
    for (j = rank; j < c; ++j) {
      long double norm2 = 0;
      for (i = rank; i < n; ++i) norm2 += d[i * c + j] * d[i * c + j];
      if (norm2 > largest_norm2) {
        pivot = j;
        largest_norm2 = norm2;
      }
    }
    norm = sqrtl(largest_norm2);
    if (rank == 0) cutoff = norm * (n < c ? c : n) * DBL_EPSILON;
    if (!(norm > cutoff)) break;
    for (i = rank; i < n; ++i) {
      const long double t = d[i * c + rank];
      d[i * c + rank] = d[i * c + pivot];
      d[i * c + pivot] = t;
      d[i * c + rank] /= norm;
    }
    d[rank * c + rank] += copysignl(1.0L, d[rank * c + rank]);
    for (i = rank; i < n; ++i) reflector_norm2 += d[i * c + rank] * d[i * c + rank];
    multiplier = 2 / reflector_norm2;
    multipliers[rank] = multiplier;
    for (j = rank + 1; j < c; ++j) {
      long double dot = 0;
      for (i = rank; i < n; ++i) dot += d[i * c + rank] * d[i * c + j];
      for (i = rank; i < n; ++i) d[i * c + j] -= d[i * c + rank] * (multiplier * dot);
    }
  }
  *rank_out = rank;
}

/** @brief Applies one stored Householder reflector to a vector of n values. */
static void lsp_reflect(const long double* d, size_t n, size_t c, size_t column, long double multiplier,
                        long double* values) {
  long double dot = 0;
  size_t i;
  for (i = column; i < n; ++i) dot += d[i * c + column] * values[i];
  for (i = column; i < n; ++i) values[i] -= d[i * c + column] * (multiplier * dot);
}

/** @brief Projects a response (n values) onto the rescaled auxiliary column space (factors @p d). */
static datamunge_status lsp_project(long double* d, size_t n, size_t c, const long double* response,
                                    lsp_Projection* out) {
  const size_t limit = c < n ? c : n;
  long double* multipliers = lsp_zeros(limit, 1);
  long double* transformed = lsp_zeros(n, 1);
  size_t rank, j;
  long double explained = 0, residual = 0;
  if (!multipliers || !transformed) {
    datamunge_free(multipliers);
    datamunge_free(transformed);
    return lsp_no_memory();
  }
  lsp_factor_design(d, n, c, multipliers, &rank);
  for (j = 0; j < n; ++j) transformed[j] = response[j];
  for (j = 0; j < rank; ++j) lsp_reflect(d, n, c, j, multipliers[j], transformed);
  for (j = 0; j < rank; ++j) explained = explained + transformed[j] * transformed[j];
  for (j = rank; j < n; ++j) residual = residual + transformed[j] * transformed[j];
  out->rank = rank;
  out->explained = explained;
  out->residual = residual;
  datamunge_free(multipliers);
  datamunge_free(transformed);
  return DATAMUNGE_OK;
}

/** @brief Ratio of successive squared differences to the residual sum of squares. */
static datamunge_status lsp_durbin_watson_ratio(const long double* r, size_t n, long double* out) {
  long double numerator = 0, denominator = 0;
  size_t i;
  for (i = 1; i < n; ++i) {
    const long double difference = r[i] - r[i - 1];
    numerator += difference * difference;
  }
  for (i = 0; i < n; ++i) denominator = denominator + r[i] * r[i];
  if (!(denominator > 0))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "LM Durbin-Watson: residual statistic is undefined");
  *out = numerator / denominator;
  return DATAMUNGE_OK;
}

/** @brief Partial F ratio with a roundoff guard for exact fits. */
static double lsp_partial_f(const lsp_Projection* projection, double df1, double df2) {
  const long double precision = 16 * DBL_EPSILON;
  return projection->residual <= precision * precision * projection->explained
             ? HUGE_VAL
             : (double)((projection->explained / df1) / (projection->residual / df2));
}

/** @brief Centers column j of the n x c design so the auxiliary regression has an implicit intercept. */
static void lsp_center_column(long double* d, size_t n, size_t c, size_t j) {
  const long double origin = d[j];
  long double mean = 0;
  size_t i;
  for (i = 0; i < n; ++i) {
    d[i * c + j] -= origin;
    mean += d[i * c + j] / (long double)n;
  }
  for (i = 0; i < n; ++i) d[i * c + j] -= mean;
}

/** @brief Builds the centered auxiliary variance predictors and the optional White expansion. */
static datamunge_status lsp_variance_design(const double* input, size_t rows, size_t p, size_t n, int expand,
                                            long double** out, size_t* columns_out) {
  const size_t max = SIZE_MAX;
  size_t columns, i, j, k;
  long double* d;
  int finite = 1;
  for (i = 0; i < rows * p; ++i)
    if (!isfinite(input[i])) finite = 0;
  if (rows != n || p == 0 || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LM variance test: predictors must be finite and align with fitted rows");
  if (expand && (p == max || p > (max - p) / (p + 1)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LM White test: auxiliary column count exceeds index range");
  columns = expand ? p + p * (p + 1) / 2 : p;
  if (n != 0 && columns > max / n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LM variance test: auxiliary matrix size exceeds index range");
  d = lsp_zeros(n, columns);
  if (!d) return lsp_no_memory();
  for (j = 0; j < p; ++j) {
    long double scale = 0;
    for (i = 0; i < n; ++i) {
      const long double a = fabsl((long double)input[i * p + j]);
      scale = scale < a ? a : scale;
    }
    if (scale == 0) continue;
    for (i = 0; i < n; ++i) d[i * columns + j] = input[i * p + j] / scale;
    lsp_center_column(d, n, columns, j);
  }
  if (expand) {
    size_t column = p;
    for (j = 0; j < p; ++j) {
      for (k = j; k < p; ++k, ++column) {
        for (i = 0; i < n; ++i) d[i * columns + column] = d[i * columns + j] * d[i * columns + k];
        lsp_center_column(d, n, columns, column);
      }
    }
  }
  *out = d;
  *columns_out = columns;
  return DATAMUNGE_OK;
}

/** @brief Fills a Greater-tail result and its method label. */
static datamunge_status lsp_result(double statistic, double parameter1, double parameter2, double p_value,
                                   double estimate1, datamunge_stats_Alternative alternative, const char* method,
                                   datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_text m;
  m.data = method;
  m.size = strlen(method);
  r.statistic = statistic;
  r.parameter1 = parameter1;
  r.parameter2 = parameter2;
  r.p_value = p_value;
  r.estimate1 = estimate1;
  r.alternative = alternative;
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(&r, m));
  *out = r;
  return DATAMUNGE_OK;
}

/** @brief Gaussian or studentized statistic on a centered auxiliary design (consumes @p residuals). */
static datamunge_status lsp_variance_test(long double* d, size_t c, long double* residuals, size_t n,
                                          int studentized, const char* method,
                                          datamunge_stats_HypothesisTestResult* out) {
  long double mean = 0, total, r2;
  const long double precision = 16 * DBL_EPSILON;
  lsp_Projection projection;
  double statistic, df;
  size_t i;
  for (i = 0; i < n; ++i) {
    residuals[i] *= residuals[i];
    mean += residuals[i];
  }
  mean /= n;
  for (i = 0; i < n; ++i) residuals[i] -= mean;
  DATAMUNGE_TRY(lsp_project(d, n, c, residuals, &projection));
  total = projection.explained + projection.residual;
  if (!(total > n * precision * precision) || projection.rank == 0 || projection.rank >= n - 1)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "LM variance test: auxiliary regression has undefined inference");
  r2 = projection.explained / total;
  statistic = (double)(studentized ? n * r2 : projection.explained / (2 * mean * mean));
  df = (double)projection.rank;
  return lsp_result(statistic, df, 0, datamunge_stats_detail_chi_squared_test_survival(statistic, df), (double)r2,
                    DATAMUNGE_STATS_ALTERNATIVE_GREATER, method, out);
}

datamunge_status datamunge_stats_lm_scaled_working_residuals(const datamunge_stats_LmSpecificationModel* model,
                                                            long double* values) {
  const size_t n = model->design.rows;
  long double maximum = 0, response_scale = 0;
  size_t i;
  for (i = 0; i < n; ++i) {
    long double a, b;
    values[i] = (long double)model->residuals[i] * (!model->weights ? 1 : sqrtl((long double)model->weights[i]));
    a = fabsl(values[i]);
    maximum = maximum < a ? a : maximum;
    b = fabsl((long double)model->response[i]);
    response_scale = response_scale < b ? b : response_scale;
  }
  if (!isfinite(maximum) || !(maximum > 16 * DBL_EPSILON * response_scale))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "LM specification test: residuals are numerically zero or nonfinite");
  for (i = 0; i < n; ++i) values[i] /= maximum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lm_augmented_working_design(const datamunge_stats_LmSpecificationModel* model,
                                                            size_t additional_columns, long double** out) {
  const datamunge_stats_LmDesign* x = &model->design;
  const size_t n = x->rows, rank = x->cols;
  const size_t max_columns = n ? SIZE_MAX / n : SIZE_MAX;
  size_t c, i, j, k;
  long double* d;
  if (additional_columns > max_columns - rank)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR,
                           "LM specification test: augmented matrix size exceeds index range");
  c = rank + additional_columns;
  d = lsp_zeros(n, c);
  if (!d) return lsp_no_memory();
  for (i = 0; i < n; ++i) {
    if (!x->dense) {
      for (k = x->row_ptr[i]; k < x->row_ptr[i + 1]; ++k) d[i * c + x->col_idx[k]] = x->values[k];
    } else {
      for (j = 0; j < rank; ++j) d[i * c + j] = x->dense[i * rank + j];
    }
  }
  *out = d;
  return DATAMUNGE_OK;
}

/** @brief Shared body of the Breusch-Pagan and White tests. */
static datamunge_status lsp_heteroscedasticity(const datamunge_stats_LmSpecificationModel* model,
                                               const double* predictors, size_t rows, size_t cols, int expand,
                                               int studentized, const char* method,
                                               datamunge_stats_HypothesisTestResult* out) {
  const size_t n = model->design.rows;
  long double *d = NULL, *residuals;
  size_t c = 0;
  datamunge_status st;
  DATAMUNGE_TRY(lsp_variance_design(predictors, rows, cols, n, expand, &d, &c));
  residuals = lsp_zeros(n, 1);
  if (!residuals) {
    datamunge_free(d);
    return lsp_no_memory();
  }
  st = datamunge_stats_lm_scaled_working_residuals(model, residuals);
  if (st == DATAMUNGE_OK) st = lsp_variance_test(d, c, residuals, n, studentized, method, out);
  datamunge_free(d);
  datamunge_free(residuals);
  return st;
}

datamunge_status datamunge_stats_lm_breusch_pagan(const datamunge_stats_LmSpecificationModel* model,
                                                 const double* predictors, size_t rows, size_t cols, int studentized,
                                                 datamunge_stats_HypothesisTestResult* out) {
  return lsp_heteroscedasticity(model, predictors, rows, cols, 0, studentized,
                                studentized ? "Studentized Breusch-Pagan test" : "Gaussian Breusch-Pagan test", out);
}

datamunge_status datamunge_stats_lm_white_heteroscedasticity(const datamunge_stats_LmSpecificationModel* model,
                                                            const double* predictors, size_t rows, size_t cols,
                                                            datamunge_stats_HypothesisTestResult* out) {
  return lsp_heteroscedasticity(model, predictors, rows, cols, 1, 1, "White heteroscedasticity test", out);
}

/** @brief Ascending comparison of unsigned powers for qsort. */
static int lsp_compare_unsigned(const void* a, const void* b) {
  const unsigned x = *(const unsigned*)a, y = *(const unsigned*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_lm_ramsey_reset(const datamunge_stats_LmSpecificationModel* model,
                                                const unsigned* powers, size_t npowers,
                                                datamunge_stats_HypothesisTestResult* out) {
  const size_t n = model->design.rows, rank = model->design.cols;
  long double fitted_scale = 0, *residuals = NULL, *d = NULL;
  lsp_Projection projection;
  datamunge_status st;
  size_t i, j, c;
  double df1, df2, statistic, pv;
  {
    int valid = npowers != 0;
    if (valid) {
      unsigned* sorted;
      if (npowers > SIZE_MAX / sizeof(unsigned)) return lsp_no_memory();
      sorted = (unsigned*)datamunge_alloc(npowers * sizeof(unsigned));
      if (!sorted) return lsp_no_memory();
      memcpy(sorted, powers, npowers * sizeof(unsigned));
      qsort(sorted, npowers, sizeof(unsigned), lsp_compare_unsigned);
      if (sorted[0] < 2) valid = 0;
      for (i = 1; i < npowers && valid; ++i)
        if (sorted[i] == sorted[i - 1]) valid = 0;
      datamunge_free(sorted);
    }
    if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM RESET: specify distinct powers of at least two");
  }
  for (i = 0; i < n; ++i) {
    const long double a = fabsl((long double)model->fitted[i]);
    fitted_scale = fitted_scale < a ? a : fitted_scale;
  }
  if (!(fitted_scale > 0) || !isfinite(fitted_scale))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "LM RESET: fitted values give no usable powers");
  residuals = lsp_zeros(n, 1);
  if (!residuals) return lsp_no_memory();
  st = datamunge_stats_lm_scaled_working_residuals(model, residuals);
  if (st == DATAMUNGE_OK) st = datamunge_stats_lm_augmented_working_design(model, npowers, &d);
  if (st != DATAMUNGE_OK) {
    datamunge_free(residuals);
    return st;
  }
  c = rank + npowers;
  for (i = 0; i < n; ++i) {
    const long double value = model->fitted[i] / fitted_scale;
    const long double weight = !model->weights ? 1 : sqrtl((long double)model->weights[i]);
    for (j = 0; j < npowers; ++j) d[i * c + rank + j] = weight * powl(value, (long double)powers[j]);
  }
  st = lsp_project(d, n, c, residuals, &projection);
  datamunge_free(d);
  datamunge_free(residuals);
  DATAMUNGE_TRY(st);
  if (projection.rank <= rank || projection.rank >= n)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "LM RESET: additional terms must add rank and leave residual degrees of freedom");
  df1 = (double)(projection.rank - rank);
  df2 = (double)(n - projection.rank);
  statistic = lsp_partial_f(&projection, df1, df2);
  DATAMUNGE_TRY(datamunge_stats_detail_f_test_survival(statistic, df1, df2, &pv));
  return lsp_result(statistic, df1, df2, pv, 0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, "Ramsey RESET", out);
}

/** @brief Maps a vector into the residual space: zeroes the fitted coordinates and applies the reflectors in
 *         reverse order. */
static void lsp_from_residual_space(const long double* d, size_t n, size_t c, const long double* multipliers,
                                    size_t m, long double* values) {
  size_t j;
  for (j = 0; j < m; ++j) values[j] = 0.0L;
  for (j = m; j > 0; --j) lsp_reflect(d, n, c, j - 1, multipliers[j - 1], values);
}

datamunge_status datamunge_stats_lm_durbin_watson(const datamunge_stats_LmSpecificationModel* model,
                                                 datamunge_random_Source* source, size_t simulations,
                                                 datamunge_stats_Alternative alternative,
                                                 datamunge_stats_HypothesisTestResult* out) {
  const size_t n = model->design.rows, rank = model->design.cols;
  long double *observed = NULL, *d = NULL, *multipliers = NULL, *draw = NULL;
  long double statistic = 0, tolerance, denominator, lower_tail, upper_tail, probability;
  size_t m = 0, lower = 0, upper = 0, i, j;
  datamunge_status st;
  if (simulations == 0 ||
      (alternative != DATAMUNGE_STATS_ALTERNATIVE_LESS && alternative != DATAMUNGE_STATS_ALTERNATIVE_GREATER &&
       alternative != DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LM Durbin-Watson: invalid simulation count or alternative");
  observed = lsp_zeros(n, 1);
  if (!observed) return lsp_no_memory();
  st = datamunge_stats_lm_scaled_working_residuals(model, observed);
  if (st == DATAMUNGE_OK) st = datamunge_stats_lm_augmented_working_design(model, 0, &d);
  if (st == DATAMUNGE_OK) {
    multipliers = lsp_zeros(rank < n ? rank : n, 1);
    draw = lsp_zeros(n, 1);
    if (!multipliers || !draw) st = lsp_no_memory();
  }
  if (st == DATAMUNGE_OK) {
    lsp_factor_design(d, n, rank, multipliers, &m);
    if (m != rank || rank >= n)
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "LM Durbin-Watson: no usable numerical residual space");
  }
  if (st == DATAMUNGE_OK) {
    for (j = 0; j < m; ++j) lsp_reflect(d, n, rank, j, multipliers[j], observed);
    lsp_from_residual_space(d, n, rank, multipliers, m, observed);
    st = lsp_durbin_watson_ratio(observed, n, &statistic);
  }
  if (st == DATAMUNGE_OK) {
    tolerance = 32 * LDBL_EPSILON * (1.0L < statistic ? statistic : 1.0L);
    for (i = 0; i < simulations && st == DATAMUNGE_OK; ++i) {
      long double value = 0;
      for (j = m; j < n; ++j) {
        double z;
        st = datamunge_random_normal(source, &z);
        if (st != DATAMUNGE_OK) break;
        draw[j] = z;
      }
      if (st != DATAMUNGE_OK) break;
      lsp_from_residual_space(d, n, rank, multipliers, m, draw);
      st = lsp_durbin_watson_ratio(draw, n, &value);
      if (st != DATAMUNGE_OK) break;
      lower += value <= statistic + tolerance;
      upper += value >= statistic - tolerance;
    }
  }
  datamunge_free(observed);
  datamunge_free(d);
  datamunge_free(multipliers);
  datamunge_free(draw);
  DATAMUNGE_TRY(st);
  denominator = (long double)simulations + 1;
  lower_tail = ((long double)lower + 1) / denominator;
  upper_tail = ((long double)upper + 1) / denominator;
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER) {
    probability = lower_tail;
  } else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS) {
    probability = upper_tail;
  } else {
    const long double smaller = upper_tail < lower_tail ? upper_tail : lower_tail;
    const long double doubled = 2 * smaller;
    probability = doubled < 1.0L ? doubled : 1.0L;
  }
  return lsp_result((double)statistic, (double)simulations, 0, (double)probability, 0, alternative,
                    "Durbin-Watson test (conditional Gaussian simulation)", out);
}

datamunge_status datamunge_stats_lm_breusch_godfrey(const datamunge_stats_LmSpecificationModel* model, size_t lags,
                                                   int use_f, datamunge_stats_HypothesisTestResult* out) {
  const size_t n = model->design.rows, rank = model->design.cols;
  long double *residuals, *d = NULL, explained;
  lsp_Projection projection;
  datamunge_status st;
  size_t lag, i, c;
  double df1, df2, statistic, pv;
  if (lags == 0 || lags >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LM Breusch-Godfrey: lag must be positive and less than the fitted row count");
  residuals = lsp_zeros(n, 1);
  if (!residuals) return lsp_no_memory();
  st = datamunge_stats_lm_scaled_working_residuals(model, residuals);
  if (st == DATAMUNGE_OK) st = datamunge_stats_lm_augmented_working_design(model, lags, &d);
  if (st != DATAMUNGE_OK) {
    datamunge_free(residuals);
    return st;
  }
  c = rank + lags;
  for (lag = 1; lag <= lags; ++lag)
    for (i = lag; i < n; ++i) d[i * c + rank + lag - 1] = residuals[i - lag];
  st = lsp_project(d, n, c, residuals, &projection);
  datamunge_free(d);
  datamunge_free(residuals);
  DATAMUNGE_TRY(st);
  if (projection.rank <= rank || projection.rank >= n)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "LM Breusch-Godfrey: lags must add rank and leave residual degrees of freedom");
  df1 = (double)(projection.rank - rank);
  df2 = (double)(n - projection.rank);
  explained = projection.explained / (projection.explained + projection.residual);
  statistic = use_f ? lsp_partial_f(&projection, df1, df2) : (double)(n * explained);
  if (use_f) {
    DATAMUNGE_TRY(datamunge_stats_detail_f_test_survival(statistic, df1, df2, &pv));
  } else {
    pv = datamunge_stats_detail_chi_squared_test_survival(statistic, df1);
  }
  return lsp_result(statistic, df1, use_f ? df2 : 0, pv, (double)explained, DATAMUNGE_STATS_ALTERNATIVE_GREATER,
                    use_f ? "Breusch-Godfrey F test" : "Breusch-Godfrey LM test", out);
}
