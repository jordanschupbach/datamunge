/** @file rounding_functions.h
 *  @brief Scalar rounding rules with exact-half handling and widened bias summaries.
 *
 *  C++: datamunge/algorithms/rounding_functions.hpp wraps this API (round_with, RoundMode, ...).
 */
#ifndef DATAMUNGE_ALGORITHMS_ROUNDING_FUNCTIONS_H
#define DATAMUNGE_ALGORITHMS_ROUNDING_FUNCTIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Rounding rule (same values as C++ RoundMode). */
typedef enum datamunge_algorithms_RoundMode {
  DATAMUNGE_ALGORITHMS_ROUND_HALF_TO_EVEN = 0,         /**< Exact halves select an even integer. */
  DATAMUNGE_ALGORITHMS_ROUND_HALF_AWAY_FROM_ZERO = 1,  /**< Exact halves select the larger magnitude. */
  DATAMUNGE_ALGORITHMS_ROUND_HALF_UP = 2,              /**< Exact halves round toward +infinity. */
  DATAMUNGE_ALGORITHMS_ROUND_HALF_DOWN = 3,            /**< Exact halves round toward -infinity. */
  DATAMUNGE_ALGORITHMS_ROUND_TOWARD_ZERO = 4,          /**< Truncate. */
  DATAMUNGE_ALGORITHMS_ROUND_CEIL = 5,                 /**< Ceiling. */
  DATAMUNGE_ALGORITHMS_ROUND_FLOOR = 6                 /**< Floor. */
} datamunge_algorithms_RoundMode;

/** @brief One per-value rounding decision. */
typedef struct datamunge_algorithms_RoundingStep {
  double input;       /**< Finite input. */
  double lower;       /**< Floor of the input. */
  long double fraction; /**< Widened input-minus-floor fraction. */
  bool tie;           /**< Whether the fraction of |x| equals exactly one half. */
  double rounded;     /**< Selected output. */
  double error;       /**< rounded - input. */
  double mean_error;  /**< Widened running signed-error mean. */
} datamunge_algorithms_RoundingStep;

/** @brief Outputs and summary of one sample. Release with datamunge_algorithms_RoundingRun_free(). */
typedef struct datamunge_algorithms_RoundingRun {
  datamunge_algorithms_RoundMode mode;      /**< Selected rule. */
  double* rounded;                          /**< Outputs in caller order. */
  size_t size;                              /**< Number of outputs. */
  double mean_error;                        /**< Widened mean error; zero for empty input. */
  size_t ties;                              /**< Represented half-integers. */
  datamunge_algorithms_RoundingStep* steps; /**< Per-value decisions (trace only), else NULL. */
  size_t steps_size;                        /**< Number of steps. */
} datamunge_algorithms_RoundingRun;

/** @brief The stable name of a rule ("half-to-even", ...).
 *  @param mode The rule.
 *  @param out Receives a static NUL-terminated name.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("rounding: unsupported rule"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_round_mode_name(datamunge_algorithms_RoundMode mode, const char** out);

/** @brief Rounds x by the rule (nonfinite values and zeros pass through).
 *  @param x Value.
 *  @param mode Rule.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for an unsupported rule. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_round_with(double x, datamunge_algorithms_RoundMode mode, double* out);

/** @brief Round half to even. @param x Value. @return The result. */
DATAMUNGE_C_API double datamunge_algorithms_round_half_to_even(double x);
/** @brief Round half away from zero. @param x Value. @return The result. */
DATAMUNGE_C_API double datamunge_algorithms_round_half_away_from_zero(double x);
/** @brief Round half up. @param x Value. @return The result. */
DATAMUNGE_C_API double datamunge_algorithms_round_half_up(double x);
/** @brief Round half down. @param x Value. @return The result. */
DATAMUNGE_C_API double datamunge_algorithms_round_half_down(double x);
/** @brief Truncate toward zero. @param x Value. @return The result. */
DATAMUNGE_C_API double datamunge_algorithms_round_toward_zero(double x);

/** @brief Rounds a finite sample and summarizes the signed error.
 *  @param values Finite values.
 *  @param size Number of values.
 *  @param mode Rule.
 *  @param max_values Size cap; zero disables it.
 *  @param capture Nonzero to record every decision.
 *  @param out Receives the run; release with datamunge_algorithms_RoundingRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (unsupported rule, nonfinite sample);
 *          DATAMUNGE_LENGTH_ERROR ("rounding: sample policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rounding_run(const double* values, size_t size,
                                                                   datamunge_algorithms_RoundMode mode, size_t max_values,
                                                                   int capture, datamunge_algorithms_RoundingRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_RoundingRun_free(datamunge_algorithms_RoundingRun* run);

/** @brief The 60 tie fixtures 0.5, 1.5, ..., 59.5.
 *  @param out Caller buffer of 60 values. */
DATAMUNGE_C_API void datamunge_algorithms_rounding_example_ties(double out[60]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ROUNDING_FUNCTIONS_H */
