/** @file time_series.h
 *  @brief Time-series building blocks: differencing, sample autocorrelation and partial
 *         autocorrelation (Durbin-Levinson), Yule-Walker, cross-correlation, theoretical ARMA
 *         autocorrelation, the Ljung-Box test and rolling-origin forecast errors.
 *
 *  Every array output is allocated with datamunge_alloc() and released with datamunge_free()
 *  (NULL when empty).
 *
 *  C++: datamunge/stats/time_series.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_TIME_SERIES_H
#define DATAMUNGE_STATS_TIME_SERIES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Lagged differences applied @p differences times (R's diff()).
 *  @param out Receives n - lag*differences values.  @param count Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("difference: lag must be at least 1",
 *          "difference: series too short") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_difference(const double* x, size_t n, size_t lag, size_t differences,
                                                            double** out, size_t* count);

/** @brief Sample autocorrelations r_0..r_max_lag (r_0 = 1).
 *  @param out Receives max_lag + 1 values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("acf: need max_lag < length of series",
 *          "acf: series is constant") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_acf(const double* x, size_t n, size_t max_lag, double** out);

/** @brief Partial autocorrelations at lags 1..max_lag (Durbin-Levinson).
 *  @param out Receives max_lag values.
 *  @return As datamunge_stats_acf(), or "pacf: max_lag must be at least 1". */
DATAMUNGE_C_API datamunge_status datamunge_stats_pacf(const double* x, size_t n, size_t max_lag, double** out);

/** @brief Yule-Walker AR coefficients phi_1..phi_order.
 *  @param out Receives @p order values.
 *  @return As datamunge_stats_acf(), or "yule_walker: order must be at least 1". */
DATAMUNGE_C_API datamunge_status datamunge_stats_yule_walker(const double* x, size_t n, size_t order, double** out);

/** @brief Sample cross-correlations at lags -max_lag..max_lag (as R's ccf).
 *  @param out Receives 2*max_lag + 1 values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ccf: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ccf(const double* x, const double* y, size_t n, size_t y_size,
                                                     size_t max_lag, double** out);

/** @brief Theoretical autocorrelations of an ARMA process from its psi-weights.
 *  @param out Receives max_lag + 1 values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("arma_acf: psi-weights do not die out; AR
 *          part not stationary") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_arma_acf(const double* ar, size_t p, const double* ma, size_t q,
                                                          size_t max_lag, double** out);

/** @brief Ljung-Box portmanteau test on @p lag autocorrelations with lag - fitdf degrees of freedom.
 *  @param out Receives statistic, parameter1 (df) and p_value; other fields as
 *         datamunge_stats_HypothesisTestResult_init() (method NULL).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ljung_box_test: lag must exceed fitdf", or as
 *          datamunge_stats_acf()) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ljung_box_test(const double* residuals, size_t n, size_t lag,
                                                                size_t fitdf,
                                                                datamunge_stats_HypothesisTestResult* out);

/** @brief Forecasting callback: forecasts @p horizon values after @p history.
 *  @param history The first @p length values of the series.
 *  @param forecast Receives the forecasts (datamunge_alloc; the library frees them).
 *  @param forecast_count Receives their number (at least @p horizon).
 *  @return DATAMUNGE_OK, or a failure (with datamunge_error()) that stops the evaluation. */
typedef datamunge_status (*datamunge_stats_Forecaster)(const double* history, size_t length, size_t horizon,
                                                       double** forecast, size_t* forecast_count, void* userdata);

/** @brief Rolling-origin (time-series cross-validation) forecast errors.
 *
 *  Origins are initial, initial + step, ... below n; row r holds y[origin+h] - f[h] for
 *  h < horizon, NaN past the end of the series.
 *  @param forecaster The forecaster (non-NULL).  @param userdata Passed to @p forecaster.
 *  @param errors Receives rows x horizon values, row-major.  @param rows Receives the number of origins.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("rolling_origin_errors: ..."), the
 *          forecaster's status or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_rolling_origin_errors(const double* y, size_t n,
                                                                       datamunge_stats_Forecaster forecaster,
                                                                       void* userdata, size_t initial, size_t horizon,
                                                                       size_t step, double** errors, size_t* rows);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TIME_SERIES_H */
