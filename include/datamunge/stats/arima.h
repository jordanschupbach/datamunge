/** @file arima.h
 *  @brief Seasonal ARIMA(p, d, q)(P, D, Q)_s fitted by conditional sum of squares (CSS) with
 *         differential evolution, with point forecasts, psi-weights and forecast standard errors.
 *
 *  The series is differenced d times at lag 1 and then D times at lag s; the AR/MA
 *  coefficients (and, when d == D == 0 and include_mean is set, a mean) minimize the CSS of the
 *  expanded regular x seasonal recursion over the box [-coefficient_bound, coefficient_bound]
 *  (the mean over the differenced mean +/- 4 max(sd, 1e-6)) with
 *  datamunge_optim_DifferentialEvolution_optimize() (default strategies, the given population,
 *  generations and seed). Every array in datamunge_stats_ARIMA is library-allocated; release a
 *  fitted model with datamunge_stats_ARIMA_clear().
 *
 *  C++: datamunge/stats/arima.hpp (ARIMA, ARIMAOptions) wraps this API.
 */
#ifndef DATAMUNGE_STATS_ARIMA_H
#define DATAMUNGE_STATS_ARIMA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Model orders and optimizer settings (C++ ARIMAOptions). */
typedef struct datamunge_stats_ARIMAOptions {
  size_t   p;                  /**< Non-seasonal AR order. Default 0. */
  size_t   d;                  /**< Non-seasonal differencing order. Default 0. */
  size_t   q;                  /**< Non-seasonal MA order. Default 0. */
  size_t   seasonal_p;         /**< Seasonal AR order P. Default 0. */
  size_t   seasonal_d;         /**< Seasonal differencing order D. Default 0. */
  size_t   seasonal_q;         /**< Seasonal MA order Q. Default 0. */
  size_t   seasonal_period;    /**< Seasonal period s (nonzero when P, D or Q is). Default 0. */
  int      include_mean;       /**< Fit a mean when d == D == 0. Default 1. */
  size_t   de_population_size; /**< Differential-evolution population. Default 60. */
  size_t   de_max_generations; /**< Differential-evolution generations. Default 400. */
  double   coefficient_bound;  /**< Coefficient box half-width. Default 1.5. */
  uint64_t seed;               /**< Optimizer seed. Default 42. */
} datamunge_stats_ARIMAOptions;

/** @brief A fitted seasonal ARIMA model (C++ ARIMA). */
typedef struct datamunge_stats_ARIMA {
  datamunge_stats_ARIMAOptions options; /**< Options of the fit. */
  double* phi;            /**< Regular AR coefficients (p). */
  double* theta;          /**< Regular MA coefficients (q). */
  double* seasonal_phi;   /**< Seasonal AR coefficients (P). */
  double* seasonal_theta; /**< Seasonal MA coefficients (Q). */
  double  mean;           /**< Fitted mean of the differenced series (0 if not fit). */
  size_t  n;              /**< Length of the input series. */
  size_t  n_used;         /**< Residuals in the CSS sum. */
  double  sigma2;         /**< CSS sum of squares over n_used. */
  double  log_likelihood; /**< Gaussian log-likelihood at the CSS estimate. */
  double  aic;            /**< Akaike information criterion. */
  double  bic;            /**< Bayesian information criterion. */
  double* fitted;         /**< One-step-ahead fitted values (n). */
  double* residuals;      /**< One-step-ahead residuals (n; zero for the presample). */
  double* combined_ar;    /**< Expanded AR regression coefficients (combined_ar_size). */
  size_t  combined_ar_size;   /**< p + P s. */
  double* combined_ma;        /**< Expanded MA coefficients without the leading 1 (combined_ma_size). */
  size_t  combined_ma_size;   /**< q + Q s. */
  double* w;                  /**< Fully-differenced series (w_size). */
  size_t  w_size;             /**< Its length. */
  double* w_residuals;        /**< CSS residuals aligned to w (w_size). */
  double* full_ar_regression; /**< y-space AR regression coefficients (full_ar_size). */
  size_t  full_ar_size;       /**< combined_ar_size + d + D s. */
  double* full_ma_regression; /**< y-space MA coefficients (combined_ma_size values). */
  double* regular_diff_tail;  /**< d values: the last value before each regular difference. */
  double* seasonal_diff_tail; /**< D x s values: the last s values before each seasonal difference. */
} datamunge_stats_ARIMA;

/** @brief The documented defaults of datamunge_stats_ARIMAOptions. */
DATAMUNGE_C_API datamunge_stats_ARIMAOptions datamunge_stats_ARIMAOptions_default(void);

/** @brief Fits the model to @p y (n values) into @p out (zeroed first; cleared on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ARIMA: seasonal_period must be nonzero when
 *          a seasonal order is given", "ARIMA: series too short for the requested differencing
 *          order", "ARIMA: series too short for the requested seasonal differencing order",
 *          "ARIMA: not enough observations (after differencing) for the requested AR order", or a
 *          differential-evolution option error); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ARIMA_fit(const double* y, size_t n,
                                                           const datamunge_stats_ARIMAOptions* options,
                                                           datamunge_stats_ARIMA* out);

/** @brief Releases the arrays of @p model and zeroes it (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_ARIMA_clear(datamunge_stats_ARIMA* model);

/** @brief Point forecasts 1..horizon steps ahead (future innovations zero) on the original scale.
 *  @param out Receives @p horizon values.  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ARIMA_forecast(const datamunge_stats_ARIMA* model, size_t horizon,
                                                                double* out);

/** @brief The first @p count psi-weights (psi_0 = 1) of the y-space MA(infinity) form.
 *  @param out Receives @p count values.  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ARIMA_psi_weights(const datamunge_stats_ARIMA* model, size_t count,
                                                                   double* out);

/** @brief Point forecasts and standard errors sqrt(sigma2 sum_{j<=h} psi_j^2).
 *  @param point Receives @p horizon forecasts.  @param se Receives @p horizon standard errors.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ARIMA_forecast_with_intervals(const datamunge_stats_ARIMA* model,
                                                                               size_t horizon, double* point,
                                                                               double* se);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ARIMA_H */
