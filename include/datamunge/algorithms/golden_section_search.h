/** @file golden_section_search.h
 *  @brief Golden-section maximization of a unimodal callback with bracket states and records.
 *
 *  With rho = (sqrt 5 - 1) / 2, probes c = b - rho (b - a) and d = a + rho (b - a); when
 *  f(c) < f(d) the bracket becomes [c, b], otherwise [a, d], reusing one cached probe. The loop
 *  runs while b - a > tol and fewer than max_iter updates were made; the result is the midpoint
 *  with a fresh evaluation there.
 *
 *  C++: datamunge/algorithms/golden_section_search.hpp wraps this API.
 *
 *  Reference: Kiefer (1953), Sequential minimax search for a maximum, Proc. AMS 4(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_GOLDEN_SECTION_SEARCH_H
#define DATAMUNGE_ALGORITHMS_GOLDEN_SECTION_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Objective: writes f(x) to *out; a non-OK status stops the search and is returned. */
typedef datamunge_status (*datamunge_algorithms_GoldenObjective)(void* context, double x, double* out);

/** @brief Midpoint, its value and completed updates. */
typedef struct datamunge_algorithms_GoldenResult {
  double argmax; /**< 0.5 (a + b). */
  double value;  /**< f(argmax). */
  int iterations; /**< Completed updates. */
} datamunge_algorithms_GoldenResult;

/** @brief Stop reason. */
typedef enum datamunge_algorithms_GoldenStop {
  DATAMUNGE_ALGORITHMS_GOLDEN_WIDTH = 0,          /**< b - a <= tol. */
  DATAMUNGE_ALGORITHMS_GOLDEN_ITERATION_LIMIT = 1 /**< Update limit reached. */
} datamunge_algorithms_GoldenStop;

/** @brief Bracket, probes and cached values. */
typedef struct datamunge_algorithms_GoldenState {
  double a;  /**< Left endpoint. */
  double b;  /**< Right endpoint. */
  double c;  /**< Left probe. */
  double d;  /**< Right probe. */
  double fc; /**< f(c). */
  double fd; /**< f(d). */
} datamunge_algorithms_GoldenState;

/** @brief Result, final state, evaluations and stop. */
typedef struct datamunge_algorithms_GoldenRun {
  datamunge_algorithms_GoldenResult result;     /**< Result. */
  datamunge_algorithms_GoldenState final_state; /**< Final state. */
  size_t evaluations;                           /**< Callback calls (iterations + 3). */
  datamunge_algorithms_GoldenStop stop;         /**< Stop reason. */
} datamunge_algorithms_GoldenRun;

/** @brief Record kinds. */
typedef enum datamunge_algorithms_GoldenEventKind {
  DATAMUNGE_ALGORITHMS_GOLDEN_INITIAL = 0, /**< Initial probes evaluated. */
  DATAMUNGE_ALGORITHMS_GOLDEN_STEP = 1,    /**< One update. */
  DATAMUNGE_ALGORITHMS_GOLDEN_STOP = 2     /**< Midpoint evaluated. */
} datamunge_algorithms_GoldenEventKind;

/** @brief One record. */
typedef struct datamunge_algorithms_GoldenEvent {
  datamunge_algorithms_GoldenEventKind kind; /**< Kind. */
  int iteration;                             /**< Completed updates. */
  bool kept_right;                           /**< Step kept [c, b]. */
  datamunge_algorithms_GoldenState before;   /**< State before. */
  datamunge_algorithms_GoldenState after;    /**< State after. */
  double evaluated_x;                        /**< Fresh probe or midpoint (0 for initial). */
  double evaluated_value;                    /**< Its value (0 for initial). */
  size_t evaluations;                        /**< Cumulative calls. */
} datamunge_algorithms_GoldenEvent;

/** @brief Run and records. Release with datamunge_algorithms_GoldenTrace_free(). */
typedef struct datamunge_algorithms_GoldenTrace {
  datamunge_algorithms_GoldenRun run;       /**< The run. */
  datamunge_algorithms_GoldenEvent* events; /**< Records. */
  size_t event_count;                       /**< Number of records. */
} datamunge_algorithms_GoldenTrace;

/** @brief "width", "iteration_limit" or "unknown". */
DATAMUNGE_C_API const char* datamunge_algorithms_golden_stop_name(datamunge_algorithms_GoldenStop stop);
/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GoldenTrace_free(datamunge_algorithms_GoldenTrace* t);

/** @brief Maximizes @p f over [a, b].
 *  @return DATAMUNGE_INVALID_ARGUMENT for nonfinite or unordered endpoints, a negative or nonfinite tol or a
 *          negative max_iter; DATAMUNGE_OVERFLOW for nonfinite coordinate arithmetic; DATAMUNGE_DOMAIN_ERROR for a
 *          nonfinite objective value; a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golden_section_run(datamunge_algorithms_GoldenObjective f,
                                                                         void* context, double a, double b, double tol,
                                                                         int max_iter,
                                                                         datamunge_algorithms_GoldenRun* out);
/** @brief As datamunge_algorithms_golden_section_run() with records (max_records 0 disables the quota); a record
 *         is admitted before its evaluations.
 *  @return As datamunge_algorithms_golden_section_run(); DATAMUNGE_LENGTH_ERROR over the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_golden_section_trace(datamunge_algorithms_GoldenObjective f,
                                                                           void* context, double a, double b,
                                                                           double tol, int max_iter,
                                                                           size_t max_records,
                                                                           datamunge_algorithms_GoldenTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GOLDEN_SECTION_SEARCH_H */
