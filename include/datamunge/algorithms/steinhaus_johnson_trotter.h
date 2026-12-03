/** @file steinhaus_johnson_trotter.h
 *  @brief Steinhaus-Johnson-Trotter permutation generation (largest mobile value, adjacent swaps),
 *         with value trajectories, work counters and optional direction history.
 *
 *  C++: datamunge/algorithms/steinhaus_johnson_trotter.hpp wraps this API
 *  (datamunge::algorithms::sjt_run, sjt_trace, sjt_permutations).
 *
 *  Reference: H. F. Trotter (1962), Algorithm 115: Perm, Communications of the ACM 5(8);
 *  S. M. Johnson (1963), Generation of permutations by adjacent transposition, Math. Comp. 17.
 */
#ifndef DATAMUNGE_ALGORITHMS_STEINHAUS_JOHNSON_TROTTER_H
#define DATAMUNGE_ALGORITHMS_STEINHAUS_JOHNSON_TROTTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work and output limits (zero disables a limit). */
typedef struct datamunge_algorithms_SJTOptions {
  size_t max_permutations;   /**< Output rows (default 1000000). */
  size_t max_output_values;  /**< rows * (2n + 1) (default 10000000). */
  size_t max_mobile_tests;   /**< Mobile candidate tests (default 10000000). */
  size_t max_history_values; /**< rows * (n + 2) when tracing (default 5000000). */
} datamunge_algorithms_SJTOptions;

/** @brief One initial or transition state. */
typedef struct datamunge_algorithms_SJTStep {
  size_t permutation_index; /**< Row in the output. */
  int mobile;               /**< Largest mobile value (0 for the initial state). */
  int from;                 /**< Position before the swap (-1 initially). */
  int to;                   /**< Position after the swap (-1 initially). */
  int* directions;          /**< n + 1 directions (-1 or +1) per value; slot 0 unused. Owned by the run. */
} datamunge_algorithms_SJTStep;

/** @brief Generated stream. Release with datamunge_algorithms_SJTRun_free(). */
typedef struct datamunge_algorithms_SJTRun {
  size_t n;                  /**< Order. */
  size_t permutation_count;  /**< Rows (n!; one empty row for n = 0). */
  int* permutations;         /**< permutation_count x n values 1..n, identity first. */
  size_t* value_positions;   /**< permutation_count x n: position of value v+1 after row k at [k*n + v]. */
  size_t mobile_tests;       /**< Candidate tests, including the final search. */
  size_t adjacent_swaps;     /**< Swaps performed. */
  size_t direction_flips;    /**< Direction reversals. */
  datamunge_algorithms_SJTStep* history; /**< Initial plus transition states (trace only). */
  size_t history_count;      /**< Number of states. */
  int* history_directions;   /**< Storage behind history[k].directions. */
} datamunge_algorithms_SJTRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_SJTOptions datamunge_algorithms_SJTOptions_default(void);

/** @brief Generates all n! permutations.
 *  @param n Order (below INT_MAX).
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("SJT: int indices", "SJT: factorial capacity",
 *          "SJT: factorial rows", "SJT: rows", "SJT: complete output", "SJT: mobile tests",
 *          "SJT: flip capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sjt_run(size_t n, const datamunge_algorithms_SJTOptions* options,
                                                              datamunge_algorithms_SJTRun* out);

/** @brief As datamunge_algorithms_sjt_run(), also recording the direction history
 *         (additional DATAMUNGE_LENGTH_ERROR "SJT: complete history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sjt_trace(size_t n, const datamunge_algorithms_SJTOptions* options,
                                                                datamunge_algorithms_SJTRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_SJTRun_free(datamunge_algorithms_SJTRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STEINHAUS_JOHNSON_TROTTER_H */
