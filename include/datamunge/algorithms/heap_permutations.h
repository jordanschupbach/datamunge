/** @file heap_permutations.h
 *  @brief Heap's algorithm (recursive form): all n! orderings of an integer list, with complete
 *         count preflight, work counters and optional swap history.
 *
 *  C++: datamunge/algorithms/heap_permutations.hpp wraps this API.
 *
 *  Reference: B. R. Heap (1963), Permutations by Interchanges, The Computer Journal 6(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_HEAP_PERMUTATIONS_H
#define DATAMUNGE_ALGORITHMS_HEAP_PERMUTATIONS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Exact output and recursion counts for n items. */
typedef struct datamunge_algorithms_HeapPermutationSize {
  size_t permutations;    /**< n! rows (1 at n = 0). */
  size_t copied_values;   /**< n * n! output values. */
  size_t recursive_calls; /**< C0 = C1 = 1, Cn = 1 + n * C(n-1). */
} datamunge_algorithms_HeapPermutationSize;

/** @brief Output and history caps (zero disables a cap). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_HeapPermutationOptions {
  size_t max_permutations;  /**< Row cap. */
  size_t max_values;        /**< Output-value cap. */
  size_t max_trace_entries; /**< Swap-record cap (trace only). */
} datamunge_algorithms_HeapPermutationOptions;

/** @brief Work performed by one run. */
typedef struct datamunge_algorithms_HeapPermutationWork {
  size_t recursive_calls; /**< Invocations including base calls. */
  size_t emissions;       /**< Rows emitted. */
  size_t swaps;           /**< Swaps performed. */
  size_t even_swaps;      /**< Swaps at an even-sized prefix. */
  size_t odd_swaps;       /**< Swaps at an odd-sized prefix. */
  size_t copied_values;   /**< Values copied into rows. */
} datamunge_algorithms_HeapPermutationWork;

/** @brief One swap between emissions. */
typedef struct datamunge_algorithms_HeapPermutationSwap {
  size_t output_index; /**< Next output row (at least 1). */
  size_t prefix_size;  /**< Recursive prefix k (at least 2). */
  size_t block;        /**< Completed (k-1)-prefix block index i. */
  size_t left;         /**< i for even k, otherwise 0. */
  size_t right;        /**< k - 1. */
  int left_value;      /**< Value at left before the swap. */
  int right_value;     /**< Value at right before the swap. */
} datamunge_algorithms_HeapPermutationSwap;

/** @brief Rows (row-major, rows x width) and work. Release with
 *         datamunge_algorithms_HeapPermutationRun_free(). */
typedef struct datamunge_algorithms_HeapPermutationRun {
  int* values;                                   /**< rows * width values (NULL when empty). */
  size_t rows;                                   /**< Number of rows (n!). */
  size_t width;                                  /**< Row length (n). */
  datamunge_algorithms_HeapPermutationWork work; /**< Work counters. */
} datamunge_algorithms_HeapPermutationRun;

/** @brief A run plus its swap history. Release with
 *         datamunge_algorithms_HeapPermutationTrace_free(). */
typedef struct datamunge_algorithms_HeapPermutationTrace {
  datamunge_algorithms_HeapPermutationRun run;     /**< Rows and work. */
  datamunge_algorithms_HeapPermutationSwap* swaps; /**< Swaps in order (NULL when none). */
  size_t swap_count;                               /**< Number of swaps (n! - 1). */
} datamunge_algorithms_HeapPermutationTrace;

/** @brief Exact counts for @p n items.
 *  @param n Item count.
 *  @param out Receives the counts.
 *  @return DATAMUNGE_LENGTH_ERROR ("Heap count overflow", "Heap count increment overflow") when a
 *          count exceeds SIZE_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_heap_permutation_size(size_t n,
                                                                           datamunge_algorithms_HeapPermutationSize* out);

/** @brief All n! orderings in Heap's recursive order.
 *  @param items The items (duplicates allowed).
 *  @param n Item count.
 *  @param options Caps.
 *  @param out Receives the run (zeroed first).
 *  @return Count errors as datamunge_algorithms_heap_permutation_size();
 *          DATAMUNGE_LENGTH_ERROR ("Heap complete output limit") when a cap is exceeded;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_heap_permutations_run(
    const int* items, size_t n, datamunge_algorithms_HeapPermutationOptions options,
    datamunge_algorithms_HeapPermutationRun* out);

/** @brief datamunge_algorithms_heap_permutations_run() recording every swap.
 *  @param items The items.
 *  @param n Item count.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run, plus DATAMUNGE_LENGTH_ERROR ("Heap complete history limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_heap_permutations_trace(
    const int* items, size_t n, datamunge_algorithms_HeapPermutationOptions options,
    datamunge_algorithms_HeapPermutationTrace* out);

/** @brief Releases a run's rows (accepts NULL) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_HeapPermutationRun_free(datamunge_algorithms_HeapPermutationRun* run);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HeapPermutationTrace_free(datamunge_algorithms_HeapPermutationTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HEAP_PERMUTATIONS_H */
