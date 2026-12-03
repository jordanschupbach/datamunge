/** @file halley.h
 *  @brief Halley's cubically convergent root iteration with work counts and inspection records.
 *
 *  For j = 0..max_iter: evaluate f(x) and stop when |f(x)| < tol or j == max_iter; otherwise
 *  evaluate f'(x), f''(x), the denominator 2 f'^2 - f f'' (stop when exactly zero) and update
 *  x -= 2 f f' / denominator.
 *
 *  C++: datamunge/algorithms/halley.hpp wraps this API.
 *
 *  Reference: Halley (1694); Traub (1964), Iterative Methods for the Solution of Equations.
 */
#ifndef DATAMUNGE_ALGORITHMS_HALLEY_H
#define DATAMUNGE_ALGORITHMS_HALLEY_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Callback: writes g(x) to *out; a non-OK status stops the iteration and is returned. */
typedef datamunge_status (*datamunge_algorithms_HalleyFunction)(void* context, double x, double* out);

/** @brief Terminating branch. */
typedef enum datamunge_algorithms_HalleyStop {
  DATAMUNGE_ALGORITHMS_HALLEY_RESIDUAL = 0,         /**< |f| < tol. */
  DATAMUNGE_ALGORITHMS_HALLEY_ZERO_DENOMINATOR = 1, /**< 2 d^2 - f d2 is exactly zero. */
  DATAMUNGE_ALGORITHMS_HALLEY_ITERATION_LIMIT = 2   /**< Update budget used. */
} datamunge_algorithms_HalleyStop;

/** @brief Callback and update counts. */
typedef struct datamunge_algorithms_HalleyWork {
  size_t f_calls;   /**< f evaluations. */
  size_t df_calls;  /**< First derivative evaluations. */
  size_t d2f_calls; /**< Second derivative evaluations. */
  size_t updates;   /**< Completed updates. */
} datamunge_algorithms_HalleyWork;

/** @brief Result, stop and work. */
typedef struct datamunge_algorithms_HalleyRun {
  datamunge_algorithms_RootResult result; /**< Final estimate, residual flag and legacy count. */
  datamunge_algorithms_HalleyStop stop;   /**< Terminating branch. */
  datamunge_algorithms_HalleyWork work;   /**< Counts. */
} datamunge_algorithms_HalleyRun;

/** @brief One f inspection and its optional update. */
typedef struct datamunge_algorithms_HalleyStep {
  int inspection;             /**< One-based f inspection. */
  double x;                   /**< Input to f. */
  double fx;                  /**< f(x). */
  bool derivatives_evaluated; /**< Whether df and d2f were called. */
  double derivative;          /**< df(x) when evaluated. */
  double second_derivative;   /**< d2f(x) when evaluated. */
  double denominator;         /**< 2 d d - f d2 when evaluated. */
  double next;                /**< Next iterate, or x when no update. */
  bool updated;               /**< Whether an update was applied. */
} datamunge_algorithms_HalleyStep;

/** @brief Run and records. Release with datamunge_algorithms_HalleyTrace_free(). */
typedef struct datamunge_algorithms_HalleyTrace {
  datamunge_algorithms_HalleyRun run;     /**< Result, stop and work. */
  datamunge_algorithms_HalleyStep* steps; /**< Library-allocated records. */
  size_t step_count;                      /**< Number of records. */
} datamunge_algorithms_HalleyTrace;

/** @brief Releases @p trace's records and zeroes the list (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HalleyTrace_free(datamunge_algorithms_HalleyTrace* trace);

/** @brief Runs Halley's method from @p x0.
 *  @param f Function (NULL is rejected).
 *  @param df First derivative (NULL is rejected).
 *  @param d2f Second derivative (NULL is rejected).
 *  @param context Context passed to all three callbacks.
 *  @param x0 Finite start.
 *  @param tol Finite nonnegative strict residual tolerance.
 *  @param max_iter Update budget in [0, INT_MAX).
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls or callbacks;
 *          DATAMUNGE_DOMAIN_ERROR for a nonfinite callback value; DATAMUNGE_OVERFLOW for nonfinite
 *          update arithmetic; a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_halley_run(datamunge_algorithms_HalleyFunction f,
                                                                 datamunge_algorithms_HalleyFunction df,
                                                                 datamunge_algorithms_HalleyFunction d2f,
                                                                 void* context, double x0, double tol, int max_iter,
                                                                 datamunge_algorithms_HalleyRun* out);

/** @brief As datamunge_algorithms_halley_run(), recording every inspection (each record is admitted
 *         before its callbacks run).
 *  @param f Function.
 *  @param df First derivative.
 *  @param d2f Second derivative.
 *  @param context Context passed to all three callbacks.
 *  @param x0 Finite start.
 *  @param tol Finite nonnegative strict residual tolerance.
 *  @param max_iter Update budget in [0, INT_MAX).
 *  @param max_entries Record cap; zero disables it.
 *  @param out Receives the trace; release with datamunge_algorithms_HalleyTrace_free().
 *  @return As the run; DATAMUNGE_LENGTH_ERROR over the cap; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_halley_trace(datamunge_algorithms_HalleyFunction f,
                                                                   datamunge_algorithms_HalleyFunction df,
                                                                   datamunge_algorithms_HalleyFunction d2f,
                                                                   void* context, double x0, double tol,
                                                                   int max_iter, size_t max_entries,
                                                                   datamunge_algorithms_HalleyTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HALLEY_H */
