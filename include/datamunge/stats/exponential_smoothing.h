/** @file exponential_smoothing.h
 *  @brief Holt-Winters exponential smoothing (additive or damped trend, additive or multiplicative
 *         season) fitted by one-step SSE with differential evolution.
 *
 *  C++: datamunge/stats/exponential_smoothing.hpp (ExponentialSmoothing) wraps this API: the class
 *  keeps the fitted scalars, series and final state that datamunge_stats_exponential_smoothing_fit()
 *  returns and passes them back to the forecast functions.
 */
#ifndef DATAMUNGE_STATS_EXPONENTIAL_SMOOTHING_H
#define DATAMUNGE_STATS_EXPONENTIAL_SMOOTHING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Trend component (C++ TrendType). */
typedef enum datamunge_stats_TrendType {
  DATAMUNGE_STATS_TREND_TYPE_NONE = 0,           /**< No trend. */
  DATAMUNGE_STATS_TREND_TYPE_ADDITIVE = 1,       /**< Additive (Holt) trend. */
  DATAMUNGE_STATS_TREND_TYPE_ADDITIVE_DAMPED = 2 /**< Additive trend damped by phi. */
} datamunge_stats_TrendType;

/** @brief Seasonal component (C++ SeasonalType). */
typedef enum datamunge_stats_SeasonalType {
  DATAMUNGE_STATS_SEASONAL_TYPE_NONE = 0,          /**< No season. */
  DATAMUNGE_STATS_SEASONAL_TYPE_ADDITIVE = 1,      /**< Additive season. */
  DATAMUNGE_STATS_SEASONAL_TYPE_MULTIPLICATIVE = 2 /**< Multiplicative season. */
} datamunge_stats_SeasonalType;

/** @brief Model and fitting controls (C++ ExponentialSmoothingOptions). Negative smoothing
 *         parameters are fitted; others are pinned. */
typedef struct datamunge_stats_ExponentialSmoothingOptions {
  datamunge_stats_TrendType trend;       /**< Trend component. */
  datamunge_stats_SeasonalType seasonal; /**< Seasonal component. */
  size_t seasonal_period;                /**< Season length (at least 2 when seasonal). */
  double alpha;                          /**< Level smoothing, or -1 to fit. */
  double beta;                           /**< Trend smoothing, or -1 to fit. */
  double gamma;                          /**< Seasonal smoothing, or -1 to fit. */
  double phi;                            /**< Damping factor, or -1 to fit. */
  size_t de_population_size;             /**< Differential evolution population (default 40). */
  size_t de_max_generations;             /**< Differential evolution generations (default 250). */
  uint64_t seed;                         /**< Differential evolution seed (default 42). */
} datamunge_stats_ExponentialSmoothingOptions;

/** @brief Fitted scalars and final state of a smoothing model. */
typedef struct datamunge_stats_ExponentialSmoothingFit {
  size_t warmup;         /**< Observations used to initialize the state (not scored). */
  size_t n;              /**< Series length. */
  size_t free_params;    /**< Number of fitted smoothing parameters. */
  double alpha;          /**< Level smoothing. */
  double beta;           /**< Trend smoothing (0 without trend). */
  double gamma;          /**< Seasonal smoothing (0 without season). */
  double phi;            /**< Damping (1 unless damped). */
  double sse;            /**< Sum of squared one-step errors. */
  double sigma2;         /**< sse / (n - warmup). */
  double log_likelihood; /**< Gaussian log-likelihood. */
  double aic;            /**< Akaike information criterion. */
  double bic;            /**< Bayesian information criterion. */
  double final_level;    /**< Level after the last observation. */
  double final_trend;    /**< Trend after the last observation. */
} datamunge_stats_ExponentialSmoothingFit;

/** @brief The C++ defaults (no trend or season, all parameters fitted, DE 40 x 250, seed 42). */
DATAMUNGE_C_API datamunge_stats_ExponentialSmoothingOptions datamunge_stats_ExponentialSmoothingOptions_default(void);

/** @brief Length of the final seasonal state for @p options: seasonal_period when seasonal, else 0. */
DATAMUNGE_C_API size_t datamunge_stats_exponential_smoothing_season_size(
    const datamunge_stats_ExponentialSmoothingOptions* options);

/** @brief Fits the model to @p y.
 *  @param options Model.  @param y Series.  @param n Its length.
 *  @param fit Receives the scalars.
 *  @param fitted, residuals Caller buffers of @p n values (warmup entries: y and 0).
 *  @param level, trend, season Caller buffers of @p n state values after each observation (NaN during warmup).
 *  @param final_season Caller buffer of datamunge_stats_exponential_smoothing_season_size() values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ExponentialSmoothing: seasonal_period must be at least 2
 *          when seasonal smoothing is enabled", "ExponentialSmoothing: series too short for the requested
 *          trend/seasonal configuration"), a differential evolution error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_exponential_smoothing_fit(
    const datamunge_stats_ExponentialSmoothingOptions* options, const double* y, size_t n,
    datamunge_stats_ExponentialSmoothingFit* fit, double* fitted, double* residuals, double* level, double* trend,
    double* season, double* final_season);

/** @brief Point forecasts for leads 1..horizon into @p out (horizon values). */
DATAMUNGE_C_API void datamunge_stats_exponential_smoothing_forecast(
    const datamunge_stats_ExponentialSmoothingOptions* options, const datamunge_stats_ExponentialSmoothingFit* fit,
    const double* final_season, size_t horizon, double* out);

/** @brief Closed-form forecast standard errors (additive models) for leads 1..horizon.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("ExponentialSmoothing::forecast_standard_errors: no
 *          closed form for multiplicative seasonality"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_exponential_smoothing_forecast_standard_errors(
    const datamunge_stats_ExponentialSmoothingOptions* options, const datamunge_stats_ExponentialSmoothingFit* fit,
    size_t horizon, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EXPONENTIAL_SMOOTHING_H */
