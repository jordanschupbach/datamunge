/** @file ternary_search.h
 *  @brief Ternary search for the extremum of a unimodal function on a finite bracket: evaluate
 *         two interior thirds, keep the side that can still contain the extremum, and stop at a
 *         width tolerance, an iteration cap or when no representable strict reduction remains.
 *         Counts every objective evaluation and optionally records each comparison.
 *
 *  C++: datamunge/algorithms/ternary_search.hpp wraps this API (datamunge::algorithms::ternary_search_max_run,
 *  ternary_search_max_trace, ternary_search_max and the _min counterparts).
 *
 *  Reference: J. Kiefer (1953), Sequential Minimax Search for a Maximum, Proc. AMS 4(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_TERNARY_SEARCH_H
#define DATAMUNGE_ALGORITHMS_TERNARY_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Objective: writes f(@p x) to @p value. A non-OK status stops the search and is returned. */
typedef datamunge_status (*datamunge_algorithms_TernaryObjective)(double x, double* value, void* user);

/** @brief Final midpoint and reductions. */
typedef struct datamunge_algorithms_TernaryResult {
  double x;       /**< Midpoint of the final bracket. */
  double value;   /**< Objective at x. */
  int iterations; /**< Completed reductions. */
} datamunge_algorithms_TernaryResult;

/** @brief Stopping controls. */
typedef struct datamunge_algorithms_TernaryOptions {
  double tolerance;   /**< Finite nonnegative width tolerance (default 1e-9). */
  int max_iterations; /**< Nonnegative reduction cap (default 200). */
  size_t max_records; /**< Captured reductions; zero disables (default 1000000). */
} datamunge_algorithms_TernaryOptions;

/** @brief One comparison. */
typedef struct datamunge_algorithms_TernaryStep {
  double lo_before;    /**< Left endpoint before. */
  double hi_before;    /**< Right endpoint before. */
  double first;        /**< First interior point. */
  double second;       /**< Second interior point. */
  double first_value;  /**< Objective at first. */
  double second_value; /**< Objective at second. */
  bool kept_left;      /**< Kept [lo, second] rather than [first, hi]. */
  double lo_after;     /**< Left endpoint after. */
  double hi_after;     /**< Right endpoint after. */
} datamunge_algorithms_TernaryStep;

/** @brief Result, bracket, flags and history. Release with datamunge_algorithms_TernaryRun_free(). */
typedef struct datamunge_algorithms_TernaryRun {
  datamunge_algorithms_TernaryResult result; /**< Final midpoint evaluation. */
  double lo;                /**< Final left endpoint. */
  double hi;                /**< Final right endpoint. */
  bool converged;           /**< Final width (in long double) <= tolerance. */
  bool precision_limited;   /**< Stopped because no strict reduction was representable. */
  size_t evaluations;       /**< Objective calls. */
  datamunge_algorithms_TernaryStep* steps; /**< Comparisons (trace only). */
  size_t step_count;        /**< Number of comparisons. */
} datamunge_algorithms_TernaryRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_TernaryOptions datamunge_algorithms_TernaryOptions_default(void);

/** @brief Maximizes @p f on [lo, hi] (ties keep the left part).
 *  @param options Controls (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ternary controls"); DATAMUNGE_DOMAIN_ERROR
 *          ("ternary finite objective"); DATAMUNGE_LENGTH_ERROR ("ternary evaluations"); the callback's
 *          status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ternary_search_max_run(
    datamunge_algorithms_TernaryObjective f, void* user, double lo, double hi,
    const datamunge_algorithms_TernaryOptions* options, datamunge_algorithms_TernaryRun* out);

/** @brief As datamunge_algorithms_ternary_search_max_run(), also recording every comparison
 *         (additional DATAMUNGE_LENGTH_ERROR "ternary history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ternary_search_max_trace(
    datamunge_algorithms_TernaryObjective f, void* user, double lo, double hi,
    const datamunge_algorithms_TernaryOptions* options, datamunge_algorithms_TernaryRun* out);

/** @brief Minimizes @p f on [lo, hi] (ties keep the left part); otherwise as the _max_ variant. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ternary_search_min_run(
    datamunge_algorithms_TernaryObjective f, void* user, double lo, double hi,
    const datamunge_algorithms_TernaryOptions* options, datamunge_algorithms_TernaryRun* out);

/** @brief As datamunge_algorithms_ternary_search_min_run(), also recording every comparison. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ternary_search_min_trace(
    datamunge_algorithms_TernaryObjective f, void* user, double lo, double hi,
    const datamunge_algorithms_TernaryOptions* options, datamunge_algorithms_TernaryRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_TernaryRun_free(datamunge_algorithms_TernaryRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TERNARY_SEARCH_H */
