/** @file gauss_newton.h
 *  @brief Undamped Gauss-Newton for scalar-input curve fitting y ~ f(params, x): column-scaled
 *         QR least-squares steps, analytic or central-difference Jacobians, and a full trace.
 *
 *  Residuals are model minus observed. Every model value, derivative and intermediate result is
 *  checked to be finite. C++: datamunge/algorithms/gauss_newton.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_GAUSS_NEWTON_H
#define DATAMUNGE_ALGORITHMS_GAUSS_NEWTON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Model callbacks. A non-OK status from a callback stops the fit and is returned. */
typedef struct datamunge_algorithms_GaussNewtonModel {
  void* self; /**< Passed to both callbacks. */
  /** @brief Stores f(params, x) in @p out (@p p parameters). */
  datamunge_status (*value)(void* self, const double* params, size_t p, double x, double* out);
  /** @brief Stores the p partial derivatives at (params, x) in @p row; NULL selects central
   *  differences with step cbrt(eps) max(1, |p_j|). */
  datamunge_status (*jacobian)(void* self, const double* params, size_t p, double x, double* row);
} datamunge_algorithms_GaussNewtonModel;

/** @brief One linearization (C++ GaussNewtonLinearization); arrays are library-allocated. */
typedef struct datamunge_algorithms_GaussNewtonLinearization {
  size_t n;              /**< Observations. */
  size_t p;              /**< Parameters. */
  double* residuals;     /**< n model-minus-observed residuals. */
  double* jacobian;      /**< n x p row-major residual derivatives. */
  double* step;          /**< p-element full least-squares update. */
  double sse;            /**< Sum of squared residuals. */
  double gradient_inf;   /**< Infinity norm of J^T r. */
  double linearized_sse; /**< Sum of squares of r + J step. */
} datamunge_algorithms_GaussNewtonLinearization;

/** @brief One evaluated state of the trace (C++ GaussNewtonIteration). */
typedef struct datamunge_algorithms_GaussNewtonIteration {
  int iteration;         /**< Completed full updates at this state. */
  double* params;        /**< p current parameters (library-allocated). */
  double sse;            /**< Current SSE. */
  double gradient_inf;   /**< Current infinity norm of J^T r. */
  double step_norm;      /**< Norm of the incoming update (zero initially). */
  double next_step_norm; /**< Norm of the proposed update. */
  double linearized_sse; /**< Predicted SSE after the proposed update. */
} datamunge_algorithms_GaussNewtonIteration;

/** @brief Fit result (C++ GaussNewtonResult); arrays are library-allocated. */
typedef struct datamunge_algorithms_GaussNewtonResult {
  size_t p;                    /**< Parameters. */
  double* params;              /**< Final parameters. */
  int iterations;              /**< Completed full updates. */
  double sse;                  /**< SSE at the final parameters. */
  bool step_tolerance_met;     /**< Whether the last proposed step norm is <= tol. */
  size_t n;                    /**< Observations. */
  double* residuals;           /**< Final residuals. */
  size_t history_count;        /**< Number of trace rows. */
  datamunge_algorithms_GaussNewtonIteration* history; /**< Initial and all completed states. */
} datamunge_algorithms_GaussNewtonResult;

/** @brief Releases the arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_GaussNewtonLinearization_clear(
    datamunge_algorithms_GaussNewtonLinearization* lin);
/** @brief Releases the arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_GaussNewtonResult_clear(datamunge_algorithms_GaussNewtonResult* result);

/** @brief Residuals, Jacobian and the full Gauss-Newton step at @p params.
 *  @return DATAMUNGE_OK; INVALID_ARGUMENT (bad sizes or a nonfinite value); RUNTIME_ERROR (rank
 *          deficient Jacobian); NO_MEMORY; or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_newton_linearize(
    const datamunge_algorithms_GaussNewtonModel* model, const double* xs, const double* ys, size_t n,
    const double* params, size_t p, datamunge_algorithms_GaussNewtonLinearization* out);

/** @brief Iterates full Gauss-Newton steps from @p params0 until the proposed step norm is at most
 *         @p tol or @p max_iter updates were taken.
 *  @return As datamunge_algorithms_gauss_newton_linearize(); INVALID_ARGUMENT also for max_iter < 0
 *          or a tol that is not finite and positive. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gauss_newton(const datamunge_algorithms_GaussNewtonModel* model,
                                                                   const double* xs, const double* ys, size_t n,
                                                                   const double* params0, size_t p, int max_iter,
                                                                   double tol,
                                                                   datamunge_algorithms_GaussNewtonResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GAUSS_NEWTON_H */
