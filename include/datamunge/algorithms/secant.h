/** @file secant.h
 *  @brief The unbracketed secant method with normalized long double proposals.
 *
 *  Evaluates both start points (a passing residual stops), then repeatedly proposes the secant
 *  root from values scaled by their largest magnitude, stopping on a horizontal secant, a
 *  proposal outside the finite double range, stagnation, a passing residual or the budget.
 *
 *  C++: datamunge/algorithms/secant.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SECANT_H
#define DATAMUNGE_ALGORITHMS_SECANT_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Callback: writes f(x) to *out; a non-OK status stops the iteration and is returned. */
typedef datamunge_status (*datamunge_algorithms_SecantFunction)(void* context, double x, double* out);

/** @brief Stopping outcome. */
typedef enum datamunge_algorithms_SecantStop {
  DATAMUNGE_ALGORITHMS_SECANT_RESIDUAL = 0,         /**< Zero or positive residual threshold passed. */
  DATAMUNGE_ALGORITHMS_SECANT_HORIZONTAL = 1,       /**< Equal retained values. */
  DATAMUNGE_ALGORITHMS_SECANT_STAGNATION = 2,       /**< Proposal rounded to the latest point. */
  DATAMUNGE_ALGORITHMS_SECANT_ARITHMETIC_RANGE = 3, /**< Proposal nonfinite or beyond double range. */
  DATAMUNGE_ALGORITHMS_SECANT_BUDGET = 4            /**< Correction-attempt budget exhausted. */
} datamunge_algorithms_SecantStop;

/** @brief Controls (C++ defaults 100, 1e-10, 1000000, 1000000). */
typedef struct datamunge_algorithms_SecantOptions {
  size_t max_iterations;    /**< Correction attempts, including zero; must fit int. */
  double tolerance;         /**< Finite nonnegative absolute residual tolerance. */
  size_t max_evaluations;   /**< Callback invocations; zero disables. */
  size_t max_trace_entries; /**< One record per evaluation/proposal; zero disables. */
} datamunge_algorithms_SecantOptions;

/** @brief One callback query. */
typedef struct datamunge_algorithms_SecantEvaluation {
  double x;     /**< Queried position. */
  double value; /**< Finite callback result. */
} datamunge_algorithms_SecantEvaluation;

/** @brief One proposal. */
typedef struct datamunge_algorithms_SecantStep {
  double previous;                    /**< Earlier retained point. */
  double current;                     /**< Latest retained point. */
  double f_previous;                  /**< Earlier value. */
  double f_current;                   /**< Latest value. */
  long double normalized_denominator; /**< f_current/scale - f_previous/scale; zero when horizontal. */
  long double proposal;               /**< Proposed position (may be nonfinite). */
  bool evaluated;                     /**< Whether the proposal was queried. */
  double value;                       /**< Its value, zero when not evaluated. */
} datamunge_algorithms_SecantStep;

/** @brief Result, diagnostics and optional histories. Release with datamunge_algorithms_SecantRun_free(). */
typedef struct datamunge_algorithms_SecantRun {
  datamunge_algorithms_RootResult result;             /**< Queried point and residual. */
  datamunge_algorithms_SecantStop stop;               /**< Stopping outcome. */
  size_t proposals;                                   /**< Proposal attempts. */
  size_t function_evaluations;                        /**< Callback calls. */
  datamunge_algorithms_SecantEvaluation* evaluations; /**< Captured queries (capture only). */
  size_t evaluation_count;                            /**< Number of evaluations. */
  datamunge_algorithms_SecantStep* steps;             /**< Captured proposals (capture only). */
  size_t step_count;                                  /**< Number of steps. */
} datamunge_algorithms_SecantRun;

/** @brief Returns the default controls. */
DATAMUNGE_C_API datamunge_algorithms_SecantOptions datamunge_algorithms_SecantOptions_default(void);

/** @brief Runs the secant method from @p x0 (earlier) and @p x1 (latest).
 *  @param f Callback (non-NULL).  @param context Passed to @p f.
 *  @param x0 Earlier point.  @param x1 Latest point.  @param options Controls (NULL for defaults).
 *  @param capture Nonzero to record evaluations and steps.  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("secant: callback/points/controls", "secant:
 *          nonfinite callback"); DATAMUNGE_LENGTH_ERROR ("secant: callback policy", "secant: capture
 *          policy"); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_secant_run(datamunge_algorithms_SecantFunction f, void* context,
                                                                 double x0, double x1,
                                                                 const datamunge_algorithms_SecantOptions* options,
                                                                 int capture, datamunge_algorithms_SecantRun* out);

/** @brief Releases the histories of @p run (NULL allowed) and zeroes them. */
DATAMUNGE_C_API void datamunge_algorithms_SecantRun_free(datamunge_algorithms_SecantRun* run);

/** @brief The secant method with residual tolerance @p tol and @p max_iter attempts.
 *  @return As datamunge_algorithms_secant_run(), plus DATAMUNGE_INVALID_ARGUMENT ("secant: negative
 *          attempt budget") for a negative @p max_iter. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_secant(datamunge_algorithms_SecantFunction f, void* context,
                                                             double x0, double x1, double tol, int max_iter,
                                                             datamunge_algorithms_RootResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SECANT_H */
