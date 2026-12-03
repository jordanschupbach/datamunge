/** @file ridders.h
 *  @brief Ridders' method on a finite bracket with normalized exponential interpolation.
 *
 *  Endpoints are ordered and evaluated; a zero stops, same-sign values stop with NO_BRACKET.
 *  Each iteration evaluates the overflow-safe midpoint, forms the long double Ridders correction
 *  from values scaled by their largest magnitude, falls back to the midpoint when the correction
 *  is nonfinite or outside the open bracket, evaluates a distinct correction, and keeps a
 *  sign-changing bracket.
 *
 *  C++: datamunge/algorithms/ridders.hpp wraps this API.
 *
 *  Reference: Ridders (1979), A new algorithm for computing a single root of a real continuous
 *  function, IEEE Transactions on Circuits and Systems 26(11), doi:10.1109/TCS.1979.1084580.
 */
#ifndef DATAMUNGE_ALGORITHMS_RIDDERS_H
#define DATAMUNGE_ALGORITHMS_RIDDERS_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Callback: writes f(x) to *out; a non-OK status stops the search and is returned. */
typedef datamunge_status (*datamunge_algorithms_RiddersFunction)(void* context, double x, double* out);

/** @brief Stopping branch. */
typedef enum datamunge_algorithms_RiddersStop {
  DATAMUNGE_ALGORITHMS_RIDDERS_NO_BRACKET = 0, /**< Nonzero endpoint values have equal signs. */
  DATAMUNGE_ALGORITHMS_RIDDERS_RESIDUAL = 1,   /**< Zero or positive residual threshold passed. */
  DATAMUNGE_ALGORITHMS_RIDDERS_INTERVAL = 2,   /**< Positive interval tolerance passed. */
  DATAMUNGE_ALGORITHMS_RIDDERS_STAGNATION = 3, /**< Midpoint rounded to an endpoint. */
  DATAMUNGE_ALGORITHMS_RIDDERS_BUDGET = 4      /**< Iteration budget exhausted. */
} datamunge_algorithms_RiddersStop;

/** @brief Controls (C++ defaults 100, 1e-10, 1e-10, 1000000, 1000000). */
typedef struct datamunge_algorithms_RiddersOptions {
  size_t max_iterations;     /**< Completed iterations, including zero; must fit int. */
  double residual_tolerance; /**< Finite nonnegative residual threshold; zero means exact zero only. */
  double x_tolerance;        /**< Finite nonnegative bracket width threshold; zero disables. */
  size_t max_evaluations;    /**< Callback calls; zero disables. */
  size_t max_trace_entries;  /**< One record per evaluation and completed iteration; zero disables. */
} datamunge_algorithms_RiddersOptions;

/** @brief One callback query. */
typedef struct datamunge_algorithms_RiddersEvaluation {
  double x;     /**< Queried position. */
  double value; /**< Finite callback result. */
} datamunge_algorithms_RiddersEvaluation;

/** @brief One completed iteration. */
typedef struct datamunge_algorithms_RiddersStep {
  double a;                        /**< Lower endpoint before the step. */
  double b;                        /**< Upper endpoint before the step. */
  double fa;                       /**< Value at a. */
  double fb;                       /**< Value at b. */
  double midpoint;                 /**< Queried midpoint. */
  double midpoint_value;           /**< Midpoint value. */
  long double normalized_radicand; /**< Scaled fm^2 - fa*fb; zero when the midpoint stops. */
  double candidate;                /**< Accepted correction or midpoint. */
  double candidate_value;          /**< Candidate value. */
  bool correction_evaluated;       /**< Whether a distinct correction was evaluated. */
  bool safeguarded;                /**< Whether the correction fell back to the midpoint. */
  double a_after;                  /**< Lower endpoint after the step. */
  double b_after;                  /**< Upper endpoint after the step. */
} datamunge_algorithms_RiddersStep;

/** @brief Result, diagnostics and optional histories. Release with datamunge_algorithms_RiddersRun_free(). */
typedef struct datamunge_algorithms_RiddersRun {
  datamunge_algorithms_RootResult result;          /**< Selected point and residual. */
  datamunge_algorithms_RiddersStop stop;           /**< Stopping branch. */
  bool bracketed;                                  /**< Endpoint zero or opposite endpoint signs. */
  double lower;                                    /**< Final lower endpoint. */
  double upper;                                    /**< Final upper endpoint. */
  size_t function_evaluations;                     /**< Callback invocations. */
  datamunge_algorithms_RiddersEvaluation* evaluations; /**< Captured queries (capture only). */
  size_t evaluation_count;                         /**< Number of evaluations. */
  datamunge_algorithms_RiddersStep* steps;         /**< Captured iterations (capture only). */
  size_t step_count;                               /**< Number of steps. */
} datamunge_algorithms_RiddersRun;

/** @brief Returns the default controls. */
DATAMUNGE_C_API datamunge_algorithms_RiddersOptions datamunge_algorithms_RiddersOptions_default(void);

/** @brief Runs Ridders' method.
 *  @param f Callback (non-NULL).  @param context Passed to @p f.
 *  @param a First endpoint.  @param b Second endpoint.
 *  @param options Controls (NULL for the defaults).
 *  @param capture Nonzero to record evaluations and steps.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Ridders: callback/endpoints/controls",
 *          "Ridders: nonfinite callback"); DATAMUNGE_LENGTH_ERROR ("Ridders: callback policy",
 *          "Ridders: history policy"); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ridders_run(datamunge_algorithms_RiddersFunction f,
                                                                  void* context, double a, double b,
                                                                  const datamunge_algorithms_RiddersOptions* options,
                                                                  int capture, datamunge_algorithms_RiddersRun* out);

/** @brief Releases the histories of @p run (NULL allowed) and zeroes them. */
DATAMUNGE_C_API void datamunge_algorithms_RiddersRun_free(datamunge_algorithms_RiddersRun* run);

/** @brief Ridders' method with tolerance @p tol for both residual and width and @p max_iter iterations.
 *  @return As datamunge_algorithms_ridders_run(), plus DATAMUNGE_INVALID_ARGUMENT ("Ridders: negative
 *          budget") for a negative @p max_iter. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ridders(datamunge_algorithms_RiddersFunction f, void* context,
                                                              double a, double b, double tol, int max_iter,
                                                              datamunge_algorithms_RootResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RIDDERS_H */
