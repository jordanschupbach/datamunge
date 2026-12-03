/** @file structural.h
 *  @brief Basic structural time-series models (R's StructTS): local level, local linear trend and the basic
 *         structural model, fitted by L-BFGS on the Kalman filter likelihood.
 *
 *  C++: datamunge/stats/structural.hpp (StructuralModel, StructuralOptions, StructuralFit, StructuralForecast)
 *  wraps this API.
 */
#ifndef DATAMUNGE_STATS_STRUCTURAL_H
#define DATAMUNGE_STATS_STRUCTURAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Model type (C++ StructuralModel). */
typedef enum datamunge_stats_StructuralModel {
  DATAMUNGE_STATS_STRUCTURAL_LOCAL_LEVEL = 0,        /**< Random-walk level plus noise. */
  DATAMUNGE_STATS_STRUCTURAL_LOCAL_LINEAR_TREND = 1, /**< Adds a stochastic slope. */
  DATAMUNGE_STATS_STRUCTURAL_BASIC_SEASONAL = 2      /**< Trend plus dummy seasonal. */
} datamunge_stats_StructuralModel;

/** @brief Fit controls (C++ StructuralOptions). */
typedef struct datamunge_stats_StructuralOptions {
  datamunge_stats_StructuralModel model; /**< Model type (default local level). */
  size_t period;                         /**< Seasonal period (>= 2 for the basic structural model). */
  size_t max_iterations;                 /**< L-BFGS iteration limit (default 1000). */
} datamunge_stats_StructuralOptions;

/** @brief A fitted model (C++ StructuralFit); arrays are library-allocated, released by _clear(). */
typedef struct datamunge_stats_StructuralFit {
  datamunge_stats_StructuralModel model; /**< Model type. */
  size_t period;                         /**< Seasonal period (0 without seasonality). */
  double level_variance;                 /**< Level disturbance variance. */
  double slope_variance;                 /**< Slope disturbance variance (0 for the local level). */
  double seasonal_variance;              /**< Seasonal disturbance variance (0 without seasonality). */
  double irregular_variance;             /**< Observation variance. */
  double log_likelihood;                 /**< Gaussian log likelihood. */
  int converged;                         /**< Whether the final gradient was below 1e-5. */
  size_t n;                              /**< Series length. */
  size_t components;                     /**< Component columns c (1, 2 or 3). */
  size_t state_size;                     /**< State dimension m. */
  double* standardized_residuals;        /**< n values (NaN where missing). */
  double* filtered;                      /**< n x c row-major filtered components. */
  double* smoothed;                      /**< n x c row-major smoothed components. */
  double* final_state;                   /**< m filtered states at the last time. */
  double* final_covariance;              /**< m x m row-major covariance. */
} datamunge_stats_StructuralFit;

/** @brief The C++ defaults (local level, period 0, 1000 iterations). */
DATAMUNGE_C_API datamunge_stats_StructuralOptions datamunge_stats_StructuralOptions_default(void);

/** @brief Releases the fit's arrays and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_StructuralFit_clear(datamunge_stats_StructuralFit* fit);

/** @brief Fits a structural model to @p y (NaN marks a missing value; y[0] must be observed).
 *  @param options Options (NULL for defaults).  @param fit Receives the fit (left empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("fit_structural: the first value must be observed",
 *          "fit_structural: values must be finite or NaN", "fit_structural: need at least three observed values",
 *          "fit_structural: series is constant", "fit_structural: the basic structural model needs period >= 2"),
 *          an optimizer error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_structural(const double* y, size_t n,
                                                                const datamunge_stats_StructuralOptions* options,
                                                                datamunge_stats_StructuralFit* fit);

/** @brief Forecasts @p horizon steps from the fit's final state (only the model, period, variances,
 *         state_size, final_state and final_covariance are read).
 *  @param mean,standard_error horizon values each.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("forecast_structural: horizon must be positive",
 *          "forecast_structural: the final state does not match the model") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_forecast_structural(const datamunge_stats_StructuralFit* fit,
                                                                     size_t horizon, double* mean,
                                                                     double* standard_error);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_STRUCTURAL_H */
