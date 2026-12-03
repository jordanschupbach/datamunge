/** @file proximal_least_squares.h
 *  @brief Private: shared preparation and accelerated proximal steps for penalized least
 *         squares (long double working precision), used by the fused and group lasso.
 *
 *  C++: src/datamunge/stats/proximal_least_squares.hpp wraps this (its templates adapt C++
 *  proximal operators and stopping rules to the callbacks below).
 */
#ifndef DATAMUNGE_STATS_PROXIMAL_LEAST_SQUARES_H
#define DATAMUNGE_STATS_PROXIMAL_LEAST_SQUARES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Read-only weighted quadratic problem: working design (rows x cols, row-major) and responses. */
typedef struct datamunge_stats_ProximalProblem {
  const long double* x; /**< Centered, optionally scaled predictors times square-root weights. */
  size_t rows;          /**< Observations. */
  size_t cols;          /**< Working slopes. */
  const long double* y; /**< Centered responses times square-root weights (rows values). */
} datamunge_stats_ProximalProblem;

/** @brief Proximal operator applied in place to @p count values at @p curvature.
 *  @return DATAMUNGE_OK or a failure that stops the solver. */
typedef datamunge_status (*datamunge_stats_ProximalOperator)(long double* values, size_t count, long double curvature,
                                                             void* userdata);

/** @brief Stopping rule: sets *done when @p beta is stationary given the smooth @p gradient.
 *  @return DATAMUNGE_OK or a failure that stops the solver. */
typedef datamunge_status (*datamunge_stats_ProximalStationary)(const long double* beta, const long double* gradient,
                                                               size_t count, bool* done, void* userdata);

/** @brief Converts a finite working scalar to double.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW ("penalized least squares: value exceeds the finite
 *          reporting range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_proximal_output(long double value, double* out);

/** @brief Soft thresholding copysign(max(|value| - threshold, 0), value). */
DATAMUNGE_C_API long double datamunge_stats_proximal_soft_threshold(long double value, long double threshold);

/** @brief Centers a validated design and response and applies normalized case weights.
 *  @param design Nonempty validated predictors.  @param response One value per row.
 *  @param case_weights Positive weights per row, or NULL with @p case_weight_count 0 (all one).
 *  @param standardize Scale nonconstant columns to unit working norm.
 *  @param x Receives rows x cols working predictors.  @param y Receives rows working responses.
 *  @param centers Receives cols weighted column means.  @param scales Receives cols scales.
 *  @param intercept Receives the weighted response mean.  @param curvature Receives the largest
 *         squared working column norm (1 when standardized).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (no rows), DATAMUNGE_OVERFLOW
 *          ("penalized least squares: predictor norm exceeds the working range") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_proximal_prepare(datamunge_cmat_f64 design, const double* response,
                                                                  const double* case_weights, size_t case_weight_count,
                                                                  bool standardize, long double* x, long double* y,
                                                                  long double* centers, long double* scales,
                                                                  long double* intercept, long double* curvature);

/** @brief Half the squared residual norm and its gradient at @p beta (@p count slopes).
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW ("penalized least squares: loss or gradient exceeds
 *          the working range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_proximal_evaluate(const datamunge_stats_ProximalProblem* problem,
                                                                   const long double* beta, size_t count,
                                                                   long double* loss, long double* gradient);

/** @brief One valid proximal step from @p origin, doubling *curvature until the quadratic bound holds.
 *  @param candidate Receives @p count slopes.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR ("penalized least squares: could not bound
 *          quadratic curvature"), the operator's status or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_proximal_step(const datamunge_stats_ProximalProblem* problem,
                                                               const long double* origin, const long double* gradient,
                                                               size_t count, long double* curvature,
                                                               datamunge_stats_ProximalOperator prox, void* prox_data,
                                                               long double* candidate);

/** @brief Accelerated proximal descent with gradient restart.
 *  @param beta Starting slopes (@p count), replaced with the final slopes.
 *  @param curvature Current curvature estimate, updated by backtracking.
 *  @param limit Cap on accepted updates.
 *  @param loss Receives the loss at the final slopes.  @param gradient Receives @p count gradient values.
 *  @param iterations Receives the accepted updates.  @param converged Receives the stopping rule's verdict.
 *  @return DATAMUNGE_OK or the status of a failing step, evaluation or callback. */
DATAMUNGE_C_API datamunge_status datamunge_stats_proximal_solve(
    const datamunge_stats_ProximalProblem* problem, long double* beta, size_t count, long double* curvature,
    size_t limit, datamunge_stats_ProximalOperator prox, void* prox_data, datamunge_stats_ProximalStationary stationary,
    void* stationary_data, long double* loss, long double* gradient, size_t* iterations, bool* converged);

/** @brief Predictions intercept + design * coefficients (fma in long double) on finite raw rows.
 *  @param out Receives design.rows values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("penalized least squares: invalid prediction
 *          dimensions or data") or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_proximal_predict(datamunge_cmat_f64 design, const double* coefficients,
                                                                  size_t count, double intercept, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PROXIMAL_LEAST_SQUARES_H */
