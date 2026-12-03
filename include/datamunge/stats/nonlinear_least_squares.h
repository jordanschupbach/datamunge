/** @file nonlinear_least_squares.h
 *  @brief Nonlinear weighted least squares (damped Gauss-Newton in scaled SVD coordinates) with
 *         linearized covariance and profile likelihood-ratio intervals.
 *
 *  C++: datamunge/stats/nonlinear_least_squares.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_NONLINEAR_LEAST_SQUARES_H
#define DATAMUNGE_STATS_NONLINEAR_LEAST_SQUARES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/profile_likelihood.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Mean function: writes the @p n predictions at @p parameters (p values) into @p mean.
 *  Nonfinite predictions reject a trial point; a non-OK status aborts the fit and is returned. */
typedef datamunge_status (*datamunge_stats_NonlinearMeanFn)(void* user, const double* parameters, size_t p,
                                                             double* mean, size_t n);

/** @brief Jacobian of the mean: writes the n x p derivative matrix at @p parameters into @p jacobian.
 *  A non-OK status aborts the fit and is returned. */
typedef datamunge_status (*datamunge_stats_NonlinearJacobianFn)(void* user, const double* parameters, size_t p,
                                                                 datamunge_mat_f64 jacobian);

/** @brief Profile one parameter with its own search options (C++ NonlinearProfileRequest). */
typedef struct datamunge_stats_NonlinearProfileRequest {
  size_t parameter;                                 /**< Zero-based parameter index. */
  datamunge_stats_ProfileLikelihoodOptions options; /**< Search controls for this parameter. */
} datamunge_stats_NonlinearProfileRequest;

/** @brief Weights, derivatives and controls (C++ NonlinearLeastSquaresOptions). */
typedef struct datamunge_stats_NonlinearLeastSquaresOptions {
  const double* weights;                              /**< Relative precisions (n), or NULL for equal. */
  size_t weights_size;                                /**< 0 or n. */
  datamunge_stats_NonlinearJacobianFn jacobian;       /**< Optional Jacobian (NULL: finite differences). */
  void* jacobian_user;                                /**< Passed to jacobian. */
  const datamunge_stats_NonlinearProfileRequest* profiles; /**< Profile requests. */
  size_t profiles_size;                               /**< Their number. */
  size_t max_iterations;                              /**< Trial budget per fit (default 300). */
  double gradient_tolerance;                          /**< Normalized score target (default 1e-8). */
} datamunge_stats_NonlinearLeastSquaresOptions;

/** @brief Scalar summaries of a fit. */
typedef struct datamunge_stats_NonlinearLeastSquaresResult {
  double residual_sum_squares; /**< Weighted residual sum of squares. */
  double residual_variance;    /**< Divided by n - p. */
} datamunge_stats_NonlinearLeastSquaresResult;

/** @brief Default options (no weights, no Jacobian, no profiles, 300 trials, tolerance 1e-8). */
DATAMUNGE_C_API datamunge_stats_NonlinearLeastSquaresOptions datamunge_stats_NonlinearLeastSquaresOptions_default(
    void);

/** @brief Fits a user mean function to a finite response.
 *  @param response Observations (n > p).  @param n Their number.
 *  @param initial Starting parameters.  @param p Their number (>= 1).
 *  @param mean Mean callback (required).  @param mean_user Passed to @p mean.
 *  @param options Options.
 *  @param parameters Receives p fitted parameters.  @param covariance Receives the p x p covariance.
 *  @param fitted Receives n fitted means.  @param residuals Receives n unweighted residuals.
 *  @param intervals Receives options->profiles_size intervals (may be NULL when none).
 *  @param out Receives the scalar summaries.
 *  @return DATAMUNGE_OK; INVALID_ARGUMENT (inputs or controls), DOMAIN_ERROR (invalid predictions
 *          or derivatives, zero SSE when profiling), RUNTIME_ERROR (iteration or factorization
 *          failure, unidentified parameter), OVERFLOW (non-representable result), a callback's
 *          status, a profile search error or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_nonlinear_least_squares(
    const double* response, size_t n, const double* initial, size_t p, datamunge_stats_NonlinearMeanFn mean,
    void* mean_user, const datamunge_stats_NonlinearLeastSquaresOptions* options, double* parameters,
    datamunge_mat_f64 covariance, double* fitted, double* residuals,
    datamunge_stats_ProfileLikelihoodInterval* intervals, datamunge_stats_NonlinearLeastSquaresResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NONLINEAR_LEAST_SQUARES_H */
