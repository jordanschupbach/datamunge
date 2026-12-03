/** @file beta_regression.h
 *  @brief Beta regression with a logit mean predictor and a log precision predictor, fitted by
 *         safeguarded Fisher scoring in long double.
 *
 *  Designs are read-only row-major views; the response lies in (0, 1).
 *
 *  C++: datamunge/stats/beta_regression.hpp wraps this API (beta_regression,
 *  BetaRegressionResult::predict).
 */
#ifndef DATAMUNGE_STATS_BETA_REGRESSION_H
#define DATAMUNGE_STATS_BETA_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Optimization outcome (C++ BetaRegressionStatus). */
typedef enum datamunge_stats_BetaRegressionStatus {
  DATAMUNGE_STATS_BETA_REGRESSION_CONVERGED = 0,        /**< Fisher scoring reached the tolerance. */
  DATAMUNGE_STATS_BETA_REGRESSION_ITERATION_LIMIT = 1,  /**< The update budget was exhausted. */
  DATAMUNGE_STATS_BETA_REGRESSION_NUMERICAL_FAILURE = 2 /**< No reliable update was possible. */
} datamunge_stats_BetaRegressionStatus;

/** @brief Fitted beta regression (C++ BetaRegressionResult); release with
 *  datamunge_stats_BetaRegressionResult_clear(). Arrays are library-allocated. */
typedef struct datamunge_stats_BetaRegressionResult {
  double* mean_coefficients;      /**< p coefficients of the logit mean predictor. */
  size_t mean_size;               /**< p. */
  double* precision_coefficients; /**< q coefficients of the log precision predictor. */
  size_t precision_size;          /**< q. */
  double* covariance;             /**< (p + q) x (p + q) row-major inverse information, or NULL on failure. */
  size_t covariance_size;         /**< p + q when covariance is set, else 0. */
  double* fitted_mean;            /**< n fitted mean proportions. */
  double* fitted_precision;       /**< n fitted precisions. */
  size_t n;                       /**< Number of observations. */
  double log_likelihood;          /**< Weighted log likelihood including the beta normalizer. */
  size_t iterations;              /**< Accepted scoring updates. */
  datamunge_stats_BetaRegressionStatus status; /**< Optimization outcome. */
} datamunge_stats_BetaRegressionResult;

/** @brief Releases the arrays of @p r and zeroes it (NULL is allowed).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_stats_BetaRegressionResult_clear(datamunge_stats_BetaRegressionResult* r);

/** @brief Fits the model.
 *  @param mean_design n x p design of the logit mean.
 *  @param precision_design n x q design of the log precision.
 *  @param response n proportions in (0, 1).  @param n_response Their number.
 *  @param weights Positive finite case weights, or NULL with @p n_weights 0 for unit weights.
 *  @param n_weights Number of weights (0 or n).
 *  @param max_iterations Maximum accepted updates (C++ default 200, must be positive).
 *  @param tolerance Stopping tolerance in (0, 1) (C++ default 1e-9).
 *  @param out Receives the result (overwritten without freeing).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("beta regression: invalid design, response, weight or
 *          control", "...: design contains a zero column", "...: rank-deficient design", "...: a perfect logit
 *          fit with unbounded precision"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW ("beta regression: weight
 *          sum exceeds working range", "...: result outside the finite double range", "...: predicted parameter
 *          rounded to the domain boundary"); DATAMUNGE_RUNTIME_ERROR; or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_beta_regression(datamunge_cmat_f64 mean_design,
                                                                 datamunge_cmat_f64 precision_design,
                                                                 const double* response, size_t n_response,
                                                                 const double* weights, size_t n_weights,
                                                                 size_t max_iterations, double tolerance,
                                                                 datamunge_stats_BetaRegressionResult* out);

/** @brief Predicted means and precisions at new designs.
 *  @param mean_design m x p design.  @param precision_design m x q design.
 *  @param mean_coefficients p coefficients.  @param p Their number.
 *  @param precision_coefficients q coefficients.  @param q Their number.
 *  @param mean Receives m means (caller buffer).  @param precision Receives m precisions (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("beta regression: incompatible prediction inputs"), or
 *          DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_beta_regression_predict(datamunge_cmat_f64 mean_design,
                                                                         datamunge_cmat_f64 precision_design,
                                                                         const double* mean_coefficients, size_t p,
                                                                         const double* precision_coefficients,
                                                                         size_t q, double* mean, double* precision);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_BETA_REGRESSION_H */
