/** @file time_series.c
 *  @brief Differencing, ACF, PACF (Durbin-Levinson) and the Ljung-Box test.
 */
#include <datamunge/stats/time_series.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Allocates @p count doubles, failing as std::vector<double>(count) would. */
static datamunge_status ts_alloc(size_t count, double** out) {
  *out = NULL;
  if (count > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  if (count == 0) return DATAMUNGE_OK;
  *out = (double*)datamunge_alloc(count * sizeof(double));
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "time series: out of memory");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_difference(const double* x, size_t n, size_t lag, size_t differences, double** out,
                                            size_t* count) {
  *out = NULL;
  *count = 0;
  if (lag == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "difference: lag must be at least 1");
  if (n < lag * differences + 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "difference: series too short");
  double* v = NULL;
  DATAMUNGE_TRY(ts_alloc(n, &v));
  if (n) memcpy(v, x, n * sizeof(double));
  size_t size = n;
  for (size_t d = 0; d < differences; ++d) {
    if (size < lag) { /* the next length would wrap around */
      datamunge_free(v);
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
    }
    /* In place: step t writes v[t - lag] after reading v[t] and v[t - lag], neither yet written. */
    for (size_t t = lag; t < size; ++t) v[t - lag] = v[t] - v[t - lag];
    size -= lag;
  }
  if (size == 0) {
    datamunge_free(v);
    v = NULL;
  }
  *out = v;
  *count = size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_acf(const double* x, size_t n, size_t max_lag, double** out) {
  *out = NULL;
  if (n < 2 || max_lag >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "acf: need max_lag < length of series");
  double mean = 0.0;
  for (size_t i = 0; i < n; ++i) mean += x[i];
  mean /= (double)n;
  double c0 = 0.0;
  for (size_t i = 0; i < n; ++i) c0 += (x[i] - mean) * (x[i] - mean);
  if (c0 == 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "acf: series is constant");
  double* r = NULL;
  DATAMUNGE_TRY(ts_alloc(max_lag + 1, &r));
  for (size_t k = 0; k <= max_lag; ++k) {
    double s = 0.0;
    for (size_t t = 0; t + k < n; ++t) s += (x[t] - mean) * (x[t + k] - mean);
    r[k] = s / c0;
  }
  *out = r;
  return DATAMUNGE_OK;
}

/** @brief Durbin-Levinson recursion on autocorrelations r_0..r_order; @p partial (optional)
 *  receives the partial autocorrelations and @p phi (order + 1 entries) the final coefficients. */
static datamunge_status ts_durbin_levinson(const double* r, size_t order, double* partial, double* phi) {
  double* prev = NULL;
  DATAMUNGE_TRY(ts_alloc(order + 1, &prev));
  for (size_t j = 0; j <= order; ++j) phi[j] = prev[j] = 0.0;
  double v = 1.0; /* prediction error variance, relative to r_0 */
  for (size_t k = 1; k <= order; ++k) {
    double num = r[k];
    for (size_t j = 1; j < k; ++j) num -= prev[j] * r[k - j];
    const double kk = num / v;
    phi[k] = kk;
    for (size_t j = 1; j < k; ++j) phi[j] = prev[j] - kk * prev[k - j];
    v *= 1.0 - kk * kk;
    if (partial) partial[k - 1] = kk;
    memcpy(prev, phi, (order + 1) * sizeof(double));
  }
  datamunge_free(prev);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_pacf(const double* x, size_t n, size_t max_lag, double** out) {
  *out = NULL;
  if (max_lag == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pacf: max_lag must be at least 1");
  double *r = NULL, *partial = NULL, *phi = NULL;
  DATAMUNGE_TRY(datamunge_stats_acf(x, n, max_lag, &r));
  datamunge_status status = ts_alloc(max_lag, &partial);
  if (status == DATAMUNGE_OK) status = ts_alloc(max_lag + 1, &phi);
  if (status == DATAMUNGE_OK) status = ts_durbin_levinson(r, max_lag, partial, phi);
  datamunge_free(r);
  datamunge_free(phi);
  if (status != DATAMUNGE_OK) {
    datamunge_free(partial);
    return status;
  }
  *out = partial;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_yule_walker(const double* x, size_t n, size_t order, double** out) {
  *out = NULL;
  if (order == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "yule_walker: order must be at least 1");
  double *r = NULL, *phi = NULL, *coef = NULL;
  DATAMUNGE_TRY(datamunge_stats_acf(x, n, order, &r));
  datamunge_status status = ts_alloc(order + 1, &phi);
  if (status == DATAMUNGE_OK) status = ts_durbin_levinson(r, order, NULL, phi);
  if (status == DATAMUNGE_OK) status = ts_alloc(order, &coef);
  if (status == DATAMUNGE_OK) memcpy(coef, phi + 1, order * sizeof(double));
  datamunge_free(r);
  datamunge_free(phi);
  if (status != DATAMUNGE_OK) return status;
  *out = coef;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ccf(const double* x, const double* y, size_t n, size_t y_size, size_t max_lag,
                                     double** out) {
  *out = NULL;
  if (y_size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ccf: series must have the same length");
  if (n < 2 || max_lag >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ccf: need max_lag < length of series");
  double mx = 0.0, my = 0.0;
  for (size_t t = 0; t < n; ++t) mx += x[t], my += y[t];
  mx /= (double)n;
  my /= (double)n;
  double sx = 0.0, sy = 0.0;
  for (size_t t = 0; t < n; ++t) sx += (x[t] - mx) * (x[t] - mx), sy += (y[t] - my) * (y[t] - my);
  if (sx == 0.0 || sy == 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ccf: series is constant");
  const double scale = sqrt(sx * sy);
  const size_t size = 2 * max_lag + 1;
  double* r = NULL;
  DATAMUNGE_TRY(ts_alloc(size, &r));
  for (size_t i = 0; i < size; ++i) {
    const ptrdiff_t k = (ptrdiff_t)i - (ptrdiff_t)max_lag;
    double s = 0.0;
    for (size_t t = 0; t < n; ++t) {
      const ptrdiff_t u = (ptrdiff_t)t + k;
      if (u >= 0 && u < (ptrdiff_t)n) s += (x[(size_t)u] - mx) * (y[t] - my);
    }
    r[i] = s / scale;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_arma_acf(const double* ar, size_t p, const double* ma, size_t q, size_t max_lag,
                                          double** out) {
  *out = NULL;
  /* psi-weights until they are negligible, then autocovariances from their products. */
  size_t capacity = 64, size = 1;
  double* psi = (double*)datamunge_alloc(capacity * sizeof(double));
  if (!psi) return datamunge_error(DATAMUNGE_NO_MEMORY, "arma_acf: out of memory");
  psi[0] = 1.0;
  double tail = 1.0;
  for (size_t j = 1; j < 200000; ++j) {
    double v = j <= q ? ma[j - 1] : 0.0;
    for (size_t i = 1; i <= p && i <= j; ++i) v += ar[i - 1] * psi[j - i];
    if (size == capacity) {
      double* grown = (double*)datamunge_realloc(psi, 2 * capacity * sizeof(double));
      if (!grown) {
        datamunge_free(psi);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "arma_acf: out of memory");
      }
      psi = grown;
      capacity *= 2;
    }
    psi[size++] = v;
    tail = 0.99 * tail + fabs(v); /* smoothed recent magnitude */
    if (j > q + p + max_lag && j > 50 && tail < 1e-14) break;
    if (!isfinite(v) || fabs(v) > 1e12) break;
  }
  if (tail >= 1e-14) {
    datamunge_free(psi);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arma_acf: psi-weights do not die out; AR part not stationary");
  }
  double* gamma = NULL;
  const datamunge_status status = ts_alloc(max_lag + 1, &gamma);
  if (status != DATAMUNGE_OK) {
    datamunge_free(psi);
    return status;
  }
  for (size_t k = 0; k <= max_lag; ++k) {
    gamma[k] = 0.0;
    for (size_t j = 0; j + k < size; ++j) gamma[k] += psi[j] * psi[j + k];
  }
  for (size_t k = 1; k <= max_lag; ++k) gamma[k] /= gamma[0];
  gamma[0] = 1.0;
  datamunge_free(psi);
  *out = gamma;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ljung_box_test(const double* residuals, size_t n, size_t lag, size_t fitdf,
                                                datamunge_stats_HypothesisTestResult* out) {
  *out = datamunge_stats_HypothesisTestResult_init();
  if (lag <= fitdf) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ljung_box_test: lag must exceed fitdf");
  double* r = NULL;
  DATAMUNGE_TRY(datamunge_stats_acf(residuals, n, lag, &r));
  double q = 0.0;
  for (size_t k = 1; k <= lag; ++k) q += r[k] * r[k] / (double)(n - k);
  datamunge_free(r);
  q *= (double)n * (double)(n + 2);
  const double df = (double)(lag - fitdf);
  double cdf = 0;
  DATAMUNGE_TRY(datamunge_random_chi_squared_cdf(q, df, &cdf));
  out->statistic = q;
  out->parameter1 = df;
  out->p_value = 1.0 - cdf;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_rolling_origin_errors(const double* y, size_t n, datamunge_stats_Forecaster forecaster,
                                                       void* userdata, size_t initial, size_t horizon, size_t step,
                                                       double** errors, size_t* rows) {
  *errors = NULL;
  *rows = 0;
  if (initial == 0 || initial >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rolling_origin_errors: need 1 <= initial < length");
  if (horizon == 0 || step == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rolling_origin_errors: horizon and step must be positive");
  if (!forecaster) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rolling_origin_errors: empty forecaster");
  if (horizon > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  double* table = NULL;
  size_t count = 0, capacity = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t origin = initial; origin < n; origin += step) {
    double* f = NULL;
    size_t f_count = 0;
    status = forecaster(y, origin, horizon, &f, &f_count, userdata);
    if (status != DATAMUNGE_OK) {
      datamunge_free(f);
      break;
    }
    if (f_count < horizon) {
      datamunge_free(f);
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rolling_origin_errors: forecaster returned too few values");
      break;
    }
    if (count == capacity) {
      const size_t grown_capacity = capacity ? 2 * capacity : 8;
      double* grown = grown_capacity > SIZE_MAX / sizeof(double) / horizon
                          ? NULL
                          : (double*)datamunge_realloc(table, grown_capacity * horizon * sizeof(double));
      if (!grown) {
        datamunge_free(f);
        status = datamunge_error(DATAMUNGE_NO_MEMORY, "rolling_origin_errors: out of memory");
        break;
      }
      table = grown;
      capacity = grown_capacity;
    }
    double* row = table + count * horizon;
    for (size_t h = 0; h < horizon; ++h) row[h] = NAN;
    for (size_t h = 0; h < horizon && origin + h < n; ++h) row[h] = y[origin + h] - f[h];
    datamunge_free(f);
    ++count;
  }
  if (status != DATAMUNGE_OK) {
    datamunge_free(table);
    return status;
  }
  *errors = table;
  *rows = count;
  return DATAMUNGE_OK;
}
