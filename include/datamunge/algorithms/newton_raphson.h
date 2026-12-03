/** @file newton_raphson.h
 *  @brief Checked Newton-Raphson root iteration with callback/inspection histories.
 *
 *  For index = 0, 1, ...: evaluate f(x); stop when |f(x)| < tol or index == max_iter; otherwise
 *  evaluate f'(x), stop when it is exactly zero, and update x -= f(x) / f'(x).
 *
 *  C++: datamunge/algorithms/newton_raphson.hpp wraps this API.
 *
 *  Reference: Ypma (1995), Historical development of the Newton-Raphson method, SIAM Review 37(4).
 */
#ifndef DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_H
#define DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Callback: writes g(x) to *out; a non-OK status stops the iteration and is returned. */
typedef datamunge_status (*datamunge_algorithms_NewtonRaphsonFunction)(void* context, double x, double* out);

/** @brief First numerical stopping route. */
typedef enum datamunge_algorithms_NewtonRaphsonStop {
  DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_RESIDUAL = 0,        /**< |f| < tol. */
  DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ZERO_DERIVATIVE = 1, /**< f' exactly zero. */
  DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_ITERATION_LIMIT = 2  /**< Update budget exhausted. */
} datamunge_algorithms_NewtonRaphsonStop;

/** @brief Result and work. */
typedef struct datamunge_algorithms_NewtonRaphsonRun {
  datamunge_algorithms_RootResult result;      /**< Root, residual, legacy iterations and flag. */
  datamunge_algorithms_NewtonRaphsonStop stop; /**< Stopping route. */
  size_t function_calls;                       /**< f callbacks. */
  size_t derivative_calls;                     /**< f' callbacks. */
  size_t inspections;                          /**< Residual checks. */
  size_t updates;                              /**< Updates. */
} datamunge_algorithms_NewtonRaphsonRun;

/** @brief One callback call. */
typedef struct datamunge_algorithms_NewtonRaphsonEvaluation {
  double x;        /**< Argument. */
  double value;    /**< Finite return value. */
  bool derivative; /**< True for f', false for f. */
} datamunge_algorithms_NewtonRaphsonEvaluation;

/** @brief One residual inspection. */
typedef struct datamunge_algorithms_NewtonRaphsonStep {
  double x;                  /**< Inspected point. */
  double fx;                 /**< f(x). */
  double derivative;         /**< f'(x) if evaluated, else zero. */
  double correction;         /**< f / f' if updated, else zero. */
  double next;               /**< Next point if updated, else x. */
  bool derivative_evaluated; /**< Whether f' was called. */
  bool updated;              /**< Whether an update was applied. */
  bool at_limit;             /**< Final cap inspection. */
} datamunge_algorithms_NewtonRaphsonStep;

/** @brief Controls, run and histories. Release with datamunge_algorithms_NewtonRaphsonTrace_free(). */
typedef struct datamunge_algorithms_NewtonRaphsonTrace {
  double initial;                                            /**< Starting point. */
  double tolerance;                                          /**< Residual tolerance. */
  int max_iterations;                                        /**< Update cap. */
  datamunge_algorithms_NewtonRaphsonRun run;                 /**< Result and work. */
  datamunge_algorithms_NewtonRaphsonEvaluation* evaluations; /**< Library-allocated callback calls. */
  size_t evaluation_count;                                   /**< Number of callback calls. */
  datamunge_algorithms_NewtonRaphsonStep* steps;             /**< Library-allocated inspections. */
  size_t step_count;                                         /**< Number of inspections. */
  size_t captured_entries;                                   /**< 3 + callbacks + inspections. */
} datamunge_algorithms_NewtonRaphsonTrace;

/** @brief "residual", "zero-derivative", "iteration-limit" or "unknown".
 *  @param stop The route.
 *  @return A static string. */
DATAMUNGE_C_API const char* datamunge_algorithms_newton_raphson_stop_name(datamunge_algorithms_NewtonRaphsonStop stop);

/** @brief Releases @p trace's arrays and zeroes them (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NewtonRaphsonTrace_free(datamunge_algorithms_NewtonRaphsonTrace* trace);

/** @brief Runs Newton-Raphson from @p x0.
 *  @param f Function (NULL is rejected).
 *  @param df Derivative (NULL is rejected).
 *  @param context Context passed to both callbacks.
 *  @param x0 Finite start.
 *  @param tol Finite nonnegative strict residual tolerance.
 *  @param max_iter Update budget in [0, INT_MAX).
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls or callbacks;
 *          DATAMUNGE_DOMAIN_ERROR for a nonfinite callback value; DATAMUNGE_OVERFLOW for a nonfinite
 *          correction or point; a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_raphson_run(
    datamunge_algorithms_NewtonRaphsonFunction f, datamunge_algorithms_NewtonRaphsonFunction df, void* context,
    double x0, double tol, int max_iter, datamunge_algorithms_NewtonRaphsonRun* out);

/** @brief As datamunge_algorithms_newton_raphson_run(), recording callbacks and inspections.
 *  @param f Function.
 *  @param df Derivative.
 *  @param context Context passed to both callbacks.
 *  @param x0 Finite start.
 *  @param tol Finite nonnegative strict residual tolerance.
 *  @param max_iter Update budget in [0, INT_MAX).
 *  @param max_entries Cap on captured_entries (3 + callbacks + inspections), admitted before each
 *         record; zero disables it.
 *  @param out Receives the trace; release with datamunge_algorithms_NewtonRaphsonTrace_free().
 *  @return As the run; DATAMUNGE_LENGTH_ERROR over the cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_newton_raphson_trace(
    datamunge_algorithms_NewtonRaphsonFunction f, datamunge_algorithms_NewtonRaphsonFunction df, void* context,
    double x0, double tol, int max_iter, size_t max_entries, datamunge_algorithms_NewtonRaphsonTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NEWTON_RAPHSON_H */
