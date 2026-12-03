/** @file bisection.h
 *  @brief Finite-value bisection with separate position/residual tolerances and bracket traces.
 *
 *  Endpoints are ordered, both are evaluated (a zero stops immediately), and same-sign nonzero
 *  values give the default unconverged result. Each iteration evaluates the overflow-safe
 *  midpoint and stops on a zero value, a residual below a positive residual tolerance, a
 *  rounded radius max(c - a, b - c) below the position tolerance, stagnation or the budget.
 *
 *  C++: datamunge/algorithms/bisection.hpp wraps this API.
 *
 *  Reference: NIST DLMF, section 3.8(iii), Bisection Method.
 */
#ifndef DATAMUNGE_ALGORITHMS_BISECTION_H
#define DATAMUNGE_ALGORITHMS_BISECTION_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Callback: writes f(x) to *out; a non-OK status stops the search and is returned. */
typedef datamunge_status (*datamunge_algorithms_BisectionFunction)(void* context, double x, double* out);

/** @brief Reason the loop stopped. */
typedef enum datamunge_algorithms_BisectionStop {
  DATAMUNGE_ALGORITHMS_BISECTION_NO_BRACKET = 0,     /**< Same-sign nonzero endpoint values. */
  DATAMUNGE_ALGORITHMS_BISECTION_ENDPOINT = 1,       /**< Zero value at an endpoint. */
  DATAMUNGE_ALGORITHMS_BISECTION_EXACT_VALUE = 2,    /**< Zero value at a midpoint. */
  DATAMUNGE_ALGORITHMS_BISECTION_RESIDUAL = 3,       /**< Residual tolerance passed. */
  DATAMUNGE_ALGORITHMS_BISECTION_INTERVAL = 4,       /**< Radius below the position tolerance. */
  DATAMUNGE_ALGORITHMS_BISECTION_STAGNATION = 5,     /**< Midpoint rounded to an endpoint. */
  DATAMUNGE_ALGORITHMS_BISECTION_ITERATION_LIMIT = 6 /**< Budget exhausted. */
} datamunge_algorithms_BisectionStop;

/** @brief Stopping controls. */
typedef struct datamunge_algorithms_BisectionOptions {
  double x_tolerance;        /**< Positive finite position tolerance (C++ default 1e-10). */
  double residual_tolerance; /**< Nonnegative finite residual tolerance; zero disables it. */
  int max_iterations;        /**< Positive midpoint-evaluation budget (C++ default 200). */
} datamunge_algorithms_BisectionOptions;

/** @brief Pre-update bracket, values and midpoint of one iteration. */
typedef struct datamunge_algorithms_BisectionStep {
  double lower;      /**< Lower endpoint before the update. */
  double upper;      /**< Upper endpoint before the update. */
  double f_lower;    /**< f(lower). */
  double f_upper;    /**< f(upper). */
  double midpoint;   /**< Overflow-safe midpoint. */
  double f_midpoint; /**< f(midpoint). */
  double radius;     /**< Rounded max(midpoint - lower, upper - midpoint). */
} datamunge_algorithms_BisectionStep;

/** @brief Result, stop reason, terminal bracket and steps. Release with
 *         datamunge_algorithms_BisectionTrace_free(). */
typedef struct datamunge_algorithms_BisectionTrace {
  datamunge_algorithms_RootResult result;   /**< Estimate, flag, iterations and |f|. */
  datamunge_algorithms_BisectionStop stop;  /**< Stopping reason. */
  datamunge_algorithms_BisectionStep* steps; /**< Library-allocated steps (NULL when not recorded or none). */
  size_t step_count;                        /**< Number of steps. */
  size_t evaluations;                       /**< Callback calls. */
  double lower;                             /**< Terminal lower endpoint. */
  double upper;                             /**< Terminal upper endpoint. */
  double radius;                            /**< Rounded distance bound (infinity when rejected). */
} datamunge_algorithms_BisectionTrace;

/** @brief Stable name: "no bracket", "endpoint", "zero callback", "residual", "interval",
 *         "stagnation", "iteration limit" or "unknown".
 *  @param stop The reason.
 *  @return A static string. */
DATAMUNGE_C_API const char* datamunge_algorithms_bisection_stop_name(datamunge_algorithms_BisectionStop stop);

/** @brief Releases @p trace's steps and zeroes the step list (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BisectionTrace_free(datamunge_algorithms_BisectionTrace* trace);

/** @brief Runs bisection on [a, b] (either order).
 *  @param f Callback (NULL is rejected).
 *  @param context Its context.
 *  @param a Finite endpoint.
 *  @param b Finite endpoint.
 *  @param options Tolerances and budget.
 *  @param record Nonzero to record the steps.
 *  @param out Receives the trace; release with datamunge_algorithms_BisectionTrace_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a NULL callback, nonfinite endpoints or invalid
 *          options; DATAMUNGE_DOMAIN_ERROR for a nonfinite callback value; a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bisection_trace(datamunge_algorithms_BisectionFunction f,
                                                                      void* context, double a, double b,
                                                                      datamunge_algorithms_BisectionOptions options,
                                                                      int record,
                                                                      datamunge_algorithms_BisectionTrace* out);

/** @brief Historical combined-tolerance bisection (x and residual tolerance both @p tol).
 *  @param f Callback (NULL is rejected).
 *  @param context Its context.
 *  @param a Finite endpoint.
 *  @param b Finite endpoint.
 *  @param tol Positive finite tolerance.
 *  @param max_iter Positive budget.
 *  @param out Receives the result.
 *  @return As datamunge_algorithms_bisection_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bisection(datamunge_algorithms_BisectionFunction f, void* context,
                                                                double a, double b, double tol, int max_iter,
                                                                datamunge_algorithms_RootResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BISECTION_H */
