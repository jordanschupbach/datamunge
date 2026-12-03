/** @file root_finding.h
 *  @brief False position (regula falsi), plain or Illinois, with checked finite interpolation,
 *         work counters and an optional evaluation/step trace.
 *
 *  C++: datamunge/algorithms/root_finding.hpp wraps this API (false_position, false_position_work,
 *  false_position_trace and the policy/stop names). The aggregated root finders (bisection,
 *  ridders, ...) have their own C headers.
 */
#ifndef DATAMUNGE_ALGORITHMS_ROOT_FINDING_H
#define DATAMUNGE_ALGORITHMS_ROOT_FINDING_H

#include <datamunge/algorithms/root_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Scalar callback: stores f(x) in @p out; a non-OK status aborts the solver. */
typedef datamunge_status (*datamunge_algorithms_FalsePositionFunction)(void* context, double x, double* out);

/** @brief Weighting policy (values match C++ FalsePositionPolicy). */
typedef enum datamunge_algorithms_FalsePositionPolicy {
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_PLAIN = 0,   /**< Ordinary regula falsi. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_ILLINOIS = 1 /**< Halve the opposite weight after repeated same-side updates. */
} datamunge_algorithms_FalsePositionPolicy;

/** @brief Terminal reason (values match C++ FalsePositionStop). */
typedef enum datamunge_algorithms_FalsePositionStop {
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_NO_BRACKET = 0,       /**< Endpoint values share a sign. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_ENDPOINT = 1,         /**< An endpoint value was zero. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_EXACT_VALUE = 2,      /**< A trial value was zero. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_RESIDUAL = 3,         /**< Residual tolerance passed. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_INTERVAL = 4,         /**< Coordinate tolerance passed. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_STAGNATION = 5,       /**< Trial rounded to an endpoint. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_WEIGHT_UNDERFLOW = 6, /**< Illinois halving reached zero. */
  DATAMUNGE_ALGORITHMS_FALSE_POSITION_ITERATION_LIMIT = 7   /**< Trial budget exhausted. */
} datamunge_algorithms_FalsePositionStop;

/** @brief Controls (C++ defaults: Illinois, 1e-10, 0, 200). */
typedef struct datamunge_algorithms_FalsePositionOptions {
  datamunge_algorithms_FalsePositionPolicy policy; /**< Weighting policy. */
  double residual_tolerance;                       /**< |f| tolerance; zero disables. */
  double x_tolerance;                              /**< Radius tolerance; zero disables. */
  int max_iterations;                              /**< Positive trial budget. */
} datamunge_algorithms_FalsePositionOptions;

/** @brief Result, terminal state and work. */
typedef struct datamunge_algorithms_FalsePositionOutcome {
  datamunge_algorithms_RootResult result;      /**< Legacy result. */
  datamunge_algorithms_FalsePositionStop stop; /**< Terminal reason. */
  size_t evaluations;                          /**< Callback calls, including both endpoints. */
  size_t guarded_interpolations;               /**< Trials using scaled positive weights. */
  size_t weight_halvings;                      /**< Illinois halvings. */
  double a;                                    /**< First endpoint of the last bracket. */
  double b;                                    /**< Second endpoint of the last bracket. */
  double f_a;                                  /**< Callback value at a. */
  double f_b;                                  /**< Callback value at b. */
  double weight_a;                             /**< Interpolation weight of a. */
  double weight_b;                             /**< Interpolation weight of b. */
  double radius;                               /**< Rounded max distance of the last estimate to a/b. */
} datamunge_algorithms_FalsePositionOutcome;

/** @brief One callback evaluation. */
typedef struct datamunge_algorithms_FalsePositionEvaluation {
  int role;          /**< -1 initial a, +1 initial b, 0 trial. */
  double coordinate; /**< Argument. */
  double value;      /**< Finite value. */
} datamunge_algorithms_FalsePositionEvaluation;

/** @brief One trial, recorded before its update. */
typedef struct datamunge_algorithms_FalsePositionStep {
  double a;          /**< First endpoint. */
  double b;          /**< Second endpoint. */
  double f_a;        /**< Value at a. */
  double f_b;        /**< Value at b. */
  double weight_a;   /**< Weight of a. */
  double weight_b;   /**< Weight of b. */
  double estimate;   /**< Trial point. */
  double f_estimate; /**< Value at the trial point. */
  double radius;     /**< Max distance from the estimate to a/b. */
  int replaced;      /**< -1 replaced a, +1 replaced b, 0 terminal. */
  bool damped;       /**< Whether a weight was halved. */
  bool guarded;      /**< Whether guarded interpolation was used. */
} datamunge_algorithms_FalsePositionStep;

/** @brief Outcome plus history. Release with datamunge_algorithms_FalsePositionTrace_free(). */
typedef struct datamunge_algorithms_FalsePositionTrace {
  datamunge_algorithms_FalsePositionOutcome outcome;         /**< Outcome. */
  datamunge_algorithms_FalsePositionEvaluation* evaluations; /**< Evaluations in call order. */
  size_t evaluation_count;                                   /**< Their number. */
  datamunge_algorithms_FalsePositionStep* steps;             /**< One record per trial. */
  size_t step_count;                                         /**< Their number. */
  size_t captured_entries;                                   /**< evaluation_count + step_count. */
} datamunge_algorithms_FalsePositionTrace;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_FalsePositionOptions datamunge_algorithms_FalsePositionOptions_default(void);

/** @brief Stable policy name ("plain", "illinois", "unknown"). */
DATAMUNGE_C_API const char* datamunge_algorithms_false_position_policy_name(
    datamunge_algorithms_FalsePositionPolicy policy);

/** @brief Stable stop name ("no bracket", "endpoint", "zero callback", ..., "unknown"). */
DATAMUNGE_C_API const char* datamunge_algorithms_false_position_stop_name(datamunge_algorithms_FalsePositionStop stop);

/** @brief Runs false position on [a, b].
 *  @param f Callback (NULL is invalid).  @param context Passed to @p f.
 *  @param options Controls (NULL for defaults).  @param out Receives the outcome.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("false position requires finite endpoints/controls,
 *          supported policy, callback and positive budget"); DATAMUNGE_DOMAIN_ERROR ("false-position
 *          callback returned nonfinite value"); a callback's own failure status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_false_position_work(
    datamunge_algorithms_FalsePositionFunction f, void* context, double a, double b,
    const datamunge_algorithms_FalsePositionOptions* options, datamunge_algorithms_FalsePositionOutcome* out);

/** @brief As datamunge_algorithms_false_position_work(), retaining every evaluation and step.
 *  @param max_entries Whole-record quota; zero disables.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As above, plus DATAMUNGE_LENGTH_ERROR ("false-position capture exceeds whole-record limit",
 *          "false-position capture count overflow") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_false_position_trace(
    datamunge_algorithms_FalsePositionFunction f, void* context, double a, double b,
    const datamunge_algorithms_FalsePositionOptions* options, size_t max_entries,
    datamunge_algorithms_FalsePositionTrace* out);

/** @brief Releases the arrays of @p trace (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_FalsePositionTrace_free(datamunge_algorithms_FalsePositionTrace* trace);

/** @brief Legacy residual-only Illinois false position.
 *  @param tol Positive finite residual tolerance.  @param max_iter Positive trial budget.
 *  @return As datamunge_algorithms_false_position_work(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("false-position legacy tolerance must be positive finite"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_false_position(datamunge_algorithms_FalsePositionFunction f,
                                                                     void* context, double a, double b, double tol,
                                                                     int max_iter, datamunge_algorithms_RootResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ROOT_FINDING_H */
