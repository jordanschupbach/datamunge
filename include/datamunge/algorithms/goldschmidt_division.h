/** @file goldschmidt_division.h
 *  @brief Goldschmidt multiplicative division with normalization state, work and update records.
 *
 *  |d| = m 2^e with m in [0.5, 1); N = n 2^-e, D = m; each update multiplies both by f = 2 - D
 *  and stops once |D - 1| < 1e-16 or the budget is spent. The quotient is sign(d) N.
 *
 *  C++: datamunge/algorithms/goldschmidt_division.hpp wraps this API.
 *
 *  Reference: Goldschmidt (1964), Applications of division by convergence, MIT thesis.
 */
#ifndef DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_DIVISION_H
#define DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_DIVISION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Scaled numerator and denominator. */
typedef struct datamunge_algorithms_GoldschmidtState {
  double numerator;   /**< Scaled numerator. */
  double denominator; /**< Positive denominator state. */
} datamunge_algorithms_GoldschmidtState;

/** @brief Stopping condition. */
typedef enum datamunge_algorithms_GoldschmidtStop {
  DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_TOLERANCE = 0,      /**< |D - 1| < 1e-16 after an update. */
  DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_ITERATION_LIMIT = 1 /**< Budget exhausted. */
} datamunge_algorithms_GoldschmidtStop;

/** @brief Result, states and counts. */
typedef struct datamunge_algorithms_GoldschmidtRun {
  double quotient;                                   /**< sign * final numerator. */
  double sign;                                       /**< +1 or -1. */
  int exponent;                                      /**< frexp exponent of |d|. */
  datamunge_algorithms_GoldschmidtState initial;     /**< State before iterating. */
  datamunge_algorithms_GoldschmidtState final_state; /**< State after the updates. */
  int updates;                                       /**< Completed updates. */
  size_t loop_multiplications;                       /**< Two per update. */
  datamunge_algorithms_GoldschmidtStop stop;         /**< Stop reason. */
} datamunge_algorithms_GoldschmidtRun;

/** @brief One update. */
typedef struct datamunge_algorithms_GoldschmidtStep {
  int update;                                   /**< One-based update number. */
  datamunge_algorithms_GoldschmidtState before; /**< State read. */
  double factor;                                /**< 2 - before.denominator. */
  datamunge_algorithms_GoldschmidtState after;  /**< State written. */
} datamunge_algorithms_GoldschmidtStep;

/** @brief Run and updates. Release with datamunge_algorithms_GoldschmidtTrace_free(). */
typedef struct datamunge_algorithms_GoldschmidtTrace {
  datamunge_algorithms_GoldschmidtRun run;    /**< The run. */
  datamunge_algorithms_GoldschmidtStep* steps; /**< Updates in order. */
  size_t step_count;                          /**< Number of updates. */
} datamunge_algorithms_GoldschmidtTrace;

/** @brief "tolerance", "iteration_limit" or "unknown". */
DATAMUNGE_C_API const char* datamunge_algorithms_goldschmidt_stop_name(datamunge_algorithms_GoldschmidtStop stop);
/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GoldschmidtTrace_free(datamunge_algorithms_GoldschmidtTrace* t);

/** @brief n / d with 60 updates at most.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a nonfinite operand or a zero divisor. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_goldschmidt_division(double numerator, double denominator,
                                                                           double* out);
/** @brief Run with an explicit budget.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid operands or a negative budget. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_goldschmidt_run(double numerator, double denominator,
                                                                      int max_updates,
                                                                      datamunge_algorithms_GoldschmidtRun* out);
/** @brief Run recording every update (max_records 0 disables the quota).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR when the next update exceeds the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_goldschmidt_trace(double numerator, double denominator,
                                                                        int max_updates, size_t max_records,
                                                                        datamunge_algorithms_GoldschmidtTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_DIVISION_H */
