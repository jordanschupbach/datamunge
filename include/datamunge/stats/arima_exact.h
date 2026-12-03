/** @file arima_exact.h
 *  @brief Exact Gaussian likelihood of seasonal ARIMA(p, d, q)(P, D, Q)_s models by Kalman
 *         filtering, maximum likelihood fits (optionally with regressors) with missing
 *         observations, and forecasts.
 *
 *  The state space form is R's `stats::makeARIMA`: a Harvey ARMA block of dimension
 *  r = max(p + sP, q + sQ + 1) started from its stationary covariance (doubling algorithm),
 *  extended by d + sD differencing states with diffuse prior variance 1e6. Observations whose
 *  prediction variance is 1e4 or more are left out of the likelihood, as in R; NaN marks a
 *  missing observation, which the filter skips. Fits maximize the profile likelihood with
 *  datamunge_optim_LBFGS_optimize() (central-difference gradients) over partial-autocorrelation
 *  coordinates, and the covariance is the inverse numerical Hessian of -loglik.
 *
 *  C++: datamunge/stats/arima_exact.hpp (arima_likelihood, fit_arima_exact,
 *  forecast_arima_exact) wraps this API.
 *
 *  References: G. Gardner, A. C. Harvey and G. D. A. Phillips (1980), Algorithm AS 154, Applied
 *  Statistics 29(3), 311-322; R. H. Jones (1980), Technometrics 22(3), 389-395; O. E.
 *  Barndorff-Nielsen and G. Schou (1973), J. Multivariate Analysis 3(4), 408-419.
 */
#ifndef DATAMUNGE_STATS_ARIMA_EXACT_H
#define DATAMUNGE_STATS_ARIMA_EXACT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Orders of a seasonal ARIMA(p,d,q)(P,D,Q)_s model (C++ ArimaOrder). */
typedef struct datamunge_stats_ArimaOrder {
  size_t p;          /**< Regular AR order. */
  size_t d;          /**< Regular differences. */
  size_t q;          /**< Regular MA order. */
  size_t seasonal_p; /**< Seasonal AR order P. */
  size_t seasonal_d; /**< Seasonal differences D. */
  size_t seasonal_q; /**< Seasonal MA order Q. */
  size_t period;     /**< Seasonal period s; at least 2 when P, D or Q is positive. */
} datamunge_stats_ArimaOrder;

/** @brief Borrowed ARMA coefficients with R's sign conventions (C++ ArimaCoefficients).
 *
 *  phi(B) = 1 - sum phi_i B^i, theta(B) = 1 + sum theta_j B^j, likewise seasonally. Each pointer
 *  may be NULL when its size is 0. */
typedef struct datamunge_stats_ArimaCoefficients {
  const double* ar;          /**< phi_1..phi_p. */
  size_t        ar_size;     /**< Number of AR coefficients. */
  const double* ma;          /**< theta_1..theta_q. */
  size_t        ma_size;     /**< Number of MA coefficients. */
  const double* seasonal_ar; /**< Phi_1..Phi_P. */
  size_t        seasonal_ar_size; /**< Number of seasonal AR coefficients. */
  const double* seasonal_ma; /**< Theta_1..Theta_Q. */
  size_t        seasonal_ma_size; /**< Number of seasonal MA coefficients. */
} datamunge_stats_ArimaCoefficients;

/** @brief Scalar results of datamunge_stats_arima_likelihood() (C++ ArimaLikelihood without residuals). */
typedef struct datamunge_stats_ArimaLikelihood {
  double log_likelihood;    /**< Log likelihood with sigma^2 concentrated out. */
  double sigma2;            /**< sum v_t^2 / F_t over the terms in the likelihood, divided by their count. */
  size_t observations_used; /**< Nonmissing observations minus d + sD. */
} datamunge_stats_ArimaLikelihood;

/** @brief Evaluates the exact likelihood by the Kalman filter.
 *  @param y Series of @p n values; NaN marks a missing value.
 *  @param n Length of @p y.
 *  @param order Model orders.
 *  @param coefficients Coefficients whose sizes match the orders.
 *  @param mean Mean subtracted before filtering.
 *  @param out Receives the log likelihood, sigma^2 and observation count.
 *  @param residuals Receives @p n standardized innovations (NaN where missing); may be NULL when
 *         @p n is 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("arima: seasonal terms need a period of at
 *          least 2", "arima: coefficient lengths must match the orders", "arima: coefficients must
 *          be finite", "arima_likelihood: values must be finite or NaN, and the mean finite",
 *          "arima: non-stationary AR part", "arima_likelihood: too few observations");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_arima_likelihood(const double* y, size_t n,
                                                                  const datamunge_stats_ArimaOrder*        order,
                                                                  const datamunge_stats_ArimaCoefficients* coefficients,
                                                                  double mean, datamunge_stats_ArimaLikelihood* out,
                                                                  double* residuals);

/** @brief Options of datamunge_stats_fit_arima_exact() (C++ ExactArimaOptions). */
typedef struct datamunge_stats_ExactArimaOptions {
  datamunge_stats_ArimaOrder order;        /**< Model orders. Default all 0. */
  int                        include_mean; /**< Estimate a mean (ignored when d or D is positive). Default 1. */
  datamunge_cmat_f64 regressors; /**< n x k finite regressors; 0 x 0 (data may be NULL) for none. */
  const datamunge_text* regressor_names; /**< Names of the regressor columns, or NULL. */
  size_t regressor_name_count;           /**< 0 (names "x1", "x2", ...) or k. */
  size_t max_iterations;                 /**< L-BFGS iteration limit. Default 500. */
} datamunge_stats_ExactArimaOptions;

/** @brief The documented defaults of datamunge_stats_ExactArimaOptions.
 *  @return Options with include_mean = 1, max_iterations = 500 and everything else zero. */
DATAMUNGE_C_API datamunge_stats_ExactArimaOptions datamunge_stats_ExactArimaOptions_default(void);

/** @brief A maximum likelihood fit and its final filter state (C++ ExactArimaFit).
 *
 *  Every array is library-allocated; release with datamunge_stats_ExactArimaFit_clear(). */
typedef struct datamunge_stats_ExactArimaFit {
  datamunge_stats_ArimaOrder order; /**< Fitted orders. */
  double* ar;               /**< order.p AR coefficients. */
  double* ma;               /**< order.q MA coefficients. */
  double* seasonal_ar;      /**< order.seasonal_p seasonal AR coefficients. */
  double* seasonal_ma;      /**< order.seasonal_q seasonal MA coefficients. */
  double  mean;             /**< Estimated mean (0 when not estimated). */
  double* regression;       /**< regression_size regression coefficients. */
  size_t  regression_size;  /**< Number of regressor columns. */
  double* estimates;        /**< estimate_count estimates: ar, ma, sar, sma, intercept, regression. */
  size_t  estimate_count;   /**< Number of estimates k. */
  char**  names;            /**< estimate_count NUL-terminated names ("ar1", ..., "intercept", regressor names). */
  size_t* name_sizes;       /**< Byte length of each name (names may contain NUL bytes). */
  double* covariance;       /**< k x k row-major inverse numerical Hessian of -loglik (zero if not positive definite). */
  double* standard_errors;  /**< k square roots of the covariance diagonal (NaN when unavailable). */
  double  sigma2;           /**< Innovation variance estimate. */
  double  log_likelihood;   /**< Maximized log likelihood. */
  double  aic;              /**< -2 loglik + 2 (k + 1). */
  size_t  observations_used; /**< Nonmissing observations minus d + sD. */
  double* residuals;        /**< residual_count standardized innovations (NaN where missing). */
  size_t  residual_count;   /**< Length of the series. */
  int     converged;        /**< Largest search-coordinate gradient of -loglik/n at most 1e-4. */
  double* final_state;      /**< state_size filtered state a_{n|n}. */
  size_t  state_size;       /**< State dimension r + d + sD. */
  double* final_state_covariance; /**< state_size x state_size row-major covariance divided by sigma^2. */
} datamunge_stats_ExactArimaFit;

/** @brief Fits a seasonal ARIMA model, optionally with regressors, by exact maximum likelihood.
 *  @param y Series of @p n values; NaN marks a missing value.
 *  @param n Length of @p y.
 *  @param options Orders, mean term, regressors and iteration limit.
 *  @param out Receives the fit (zeroed first; cleared on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("arima: seasonal terms need a period of at
 *          least 2", "fit_arima_exact: values must be finite or NaN", "fit_arima_exact: regressors
 *          need one row per observation", "fit_arima_exact: regressors must be finite",
 *          "fit_arima_exact: need one name per regressor", "fit_arima_exact: too few observations
 *          for the model", "arima: non-stationary AR part" when the search ends on the boundary);
 *          DATAMUNGE_RUNTIME_ERROR when an eigendecomposition does not converge;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_arima_exact(const double* y, size_t n,
                                                                 const datamunge_stats_ExactArimaOptions* options,
                                                                 datamunge_stats_ExactArimaFit*           out);

/** @brief Releases the arrays of @p fit and zeroes it (NULL-safe).
 *  @param fit The fit. */
DATAMUNGE_C_API void datamunge_stats_ExactArimaFit_clear(datamunge_stats_ExactArimaFit* fit);

/** @brief Borrowed model and filter state that forecasts start from. */
typedef struct datamunge_stats_ExactArimaState {
  datamunge_stats_ArimaOrder        order;        /**< Orders (only d, D and the period are used). */
  datamunge_stats_ArimaCoefficients coefficients; /**< ARMA coefficients (sizes need not match the orders). */
  double                            mean;         /**< Mean added to every forecast. */
  const double*                     regression;   /**< regression_size regression coefficients. */
  size_t                            regression_size; /**< Number of regressor columns k. */
  double                            sigma2;       /**< Innovation variance. */
  const double*                     final_state;  /**< final_state_size filtered state. */
  size_t                            final_state_size; /**< Its length. */
  datamunge_cmat_f64                final_state_covariance; /**< Filtered covariance divided by sigma^2. */
} datamunge_stats_ExactArimaState;

/** @brief Views the model and final state of @p fit.
 *  @param fit A fit from datamunge_stats_fit_arima_exact().
 *  @return A state borrowing the arrays of @p fit. */
DATAMUNGE_C_API datamunge_stats_ExactArimaState datamunge_stats_ExactArimaFit_state(const datamunge_stats_ExactArimaFit* fit);

/** @brief Forecasts by running the Kalman prediction step from the end of the sample.
 *  @param state Model and final filter state.
 *  @param horizon Number of steps ahead.
 *  @param future_regressors horizon x k regressor values (ignored when k is 0).
 *  @param mean Receives @p horizon forecast means.
 *  @param standard_error Receives @p horizon prediction standard errors.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("arima: non-stationary AR part",
 *          "forecast_arima_exact: fit has no filter state" when the state or its covariance is
 *          not of the model's dimension, "forecast_arima_exact: need horizon rows of future
 *          regressors, one column each"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_forecast_arima_exact(const datamunge_stats_ExactArimaState* state,
                                                                      size_t horizon,
                                                                      datamunge_cmat_f64 future_regressors,
                                                                      double* mean, double* standard_error);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ARIMA_EXACT_H */
