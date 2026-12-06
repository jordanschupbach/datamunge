/** @file forecast_evaluation.h
 *  @brief Rolling-origin evaluation of naive forecasts. C++: forecast_evaluation.hpp. */
#ifndef DATAMUNGE_NN_FORECAST_EVALUATION_H
#define DATAMUNGE_NN_FORECAST_EVALUATION_H

#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caller-owned packed Float64 output buffers for naive forecast evaluation.
 *  Buffers are naturally aligned and disjoint, in row-major order. Model
 *  order is persistence then seasonal naive. Dimensions use the origin,
 *  lead, and draw counts passed to datamunge_nn_naive_forecast_backtest().
 *  @par Example
 *  @code{.c}
 *  double observations[2], points[4], scale[1], ensemble[8], mase[4], smape[4], crps[4];
 *  datamunge_nn_NaiveForecastBacktest output = {observations, points, scale, ensemble, mase, smape, crps};
 *  @endcode
 *  @see datamunge_nn_naive_forecast_backtest() */
typedef struct datamunge_nn_NaiveForecastBacktest {
  double* actual; /**< Target values [origins, 1, leads]. */
  double* point;  /**< Point forecasts [origins, 2, leads]. */
  double* scale;  /**< Expanding seasonal absolute error [origins, 1, 1]. */
  double* draws;  /**< Forecasts plus same-lead historical residuals [origins, 2, leads, draws]. */
  double* mase;   /**< Mean absolute scaled error [2, leads]. */
  double* smape;  /**< Mean symmetric absolute percentage error [2, leads]. */
  double* crps;   /**< Mean empirical continuous ranked probability score [2, leads]. */
} datamunge_nn_NaiveForecastBacktest;

/** @brief Check that rolling origins, leads and prior residual windows fit the series.
 *  @param size Number of observations in the series.
 *  @param origins Strictly increasing zero-based first target indices.
 *  @param origin_count Positive number of origins.
 *  @param season Positive seasonal lag.
 *  @param leads Positive horizon at most season.
 *  @param draws Positive number of hindcast residual draws.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const int64_t origins[] = {5};
 *  datamunge_nn_naive_forecast_check_windows(7, origins, 1, 2, 2, 2);
 *  @endcode
 *  @see datamunge_nn_naive_forecast_backtest() */
DATAMUNGE_C_API datamunge_status datamunge_nn_naive_forecast_check_windows(
    int64_t size, const int64_t* origins, size_t origin_count, int64_t season, int64_t leads, int64_t draws);

/** @brief Check that all observations are finite before allocating forecasts.
 *  @param series Packed Float64 observations.
 *  @param size Number of observations.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  const double observations[] = {0, 1, 2, 3};
 *  datamunge_nn_naive_forecast_check_series(observations, 4);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_naive_forecast_check_series(const double* series, int64_t size);

/** @brief Forecast at each origin and score both models across origins.
 *  A hindcast draw uses a target strictly before its forecast origin. MASE
 *  uses the expanding seasonal scale and zero-over-zero sMAPE contributes zero.
 *  @param series Packed finite Float64 observations.
 *  @param size Number of observations.
 *  @param origins Strictly increasing zero-based first target indices.
 *  @param origin_count Positive number of origins.
 *  @param season Positive seasonal lag.
 *  @param leads Positive horizon at most season.
 *  @param draws Positive number of prior residual draws.
 *  @param out Writable buffers. See datamunge_nn_NaiveForecastBacktest for their shapes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *          A failure while scoring can leave partial array outputs.
 *  @par Example
 *  @code{.c}
 *  const double observations[] = {0, 1, 2, 3, 4, 5, 6};
 *  const int64_t origins[] = {5};
 *  double actual[2], point[4], scale[1], ensemble[8], mase[4], smape[4], crps[4];
 *  datamunge_nn_NaiveForecastBacktest output = {actual, point, scale, ensemble, mase, smape, crps};
 *  datamunge_nn_naive_forecast_backtest(observations, 7, origins, 1, 2, 2, 2, &output);
 *  @endcode
 *  @par References
 *  - Hyndman and Koehler (2006), https://doi.org/10.1016/j.ijforecast.2006.03.001 .
 *  - Gneiting and Raftery (2007), https://doi.org/10.1198/016214506000001437 . */
DATAMUNGE_C_API datamunge_status datamunge_nn_naive_forecast_backtest(
    const double* series, int64_t size, const int64_t* origins, size_t origin_count,
    int64_t season, int64_t leads, int64_t draws, const datamunge_nn_NaiveForecastBacktest* out);

DATAMUNGE_C_END
#endif
