/** @file selection_sort.h
 *  @brief Selection sort with exact comparison accounting, pass histories and a seeded study.
 *
 *  C++: datamunge/algorithms/selection_sort.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SELECTION_SORT_H
#define DATAMUNGE_ALGORITHMS_SELECTION_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of example arrays (sizes 5, 10, ..., 200). */
#define DATAMUNGE_ALGORITHMS_SELECTION_SORT_EXAMPLE_COUNT 40
/** @brief Total ints in all example arrays (5 + 10 + ... + 200). */
#define DATAMUNGE_ALGORITHMS_SELECTION_SORT_EXAMPLE_TOTAL 4100

/** @brief Size, work and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_SelectionSortOptions {
  size_t max_keys;          /**< Input key count (default 1000000). */
  size_t max_comparisons;   /**< Strict value comparisons (default 20000000). */
  size_t max_trace_entries; /**< Pass records plus full after-pass copies (default 1000000). */
} datamunge_algorithms_SelectionSortOptions;

/** @brief One completed pass; its after-state is row `pass` of the run's afters. */
typedef struct datamunge_algorithms_SelectionSortStep {
  size_t position;      /**< Prefix position filled. */
  size_t minimum_index; /**< First minimum address in the pre-swap suffix. */
  int minimum;          /**< Selected minimum value. */
  bool swapped;         /**< Whether the minimum was not already in place. */
  size_t comparisons;   /**< Comparisons in this pass. */
} datamunge_algorithms_SelectionSortStep;

/** @brief Work counters and optional history. Release with datamunge_algorithms_SelectionSortRun_free(). */
typedef struct datamunge_algorithms_SelectionSortRun {
  size_t comparisons;                          /**< Strict value comparisons. */
  size_t swaps;                                /**< Non-self swaps. */
  datamunge_algorithms_SelectionSortStep* steps; /**< Passes (trace only), else NULL. */
  size_t steps_size;                           /**< Number of passes recorded. */
  int* afters;                                 /**< steps_size rows of size ints. */
  size_t size;                                 /**< Key count (row length of afters). */
} datamunge_algorithms_SelectionSortRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SelectionSortOptions datamunge_algorithms_SelectionSortOptions_default(void) {
  datamunge_algorithms_SelectionSortOptions o;
  o.max_keys = 1000000;
  o.max_comparisons = 20000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Sorts values in place after checking every policy up front.
 *  @param values Keys (unchanged on failure).
 *  @param size Key count.
 *  @param options Policies.
 *  @param capture Nonzero to record every pass.
 *  @param out Receives counters; release with datamunge_algorithms_SelectionSortRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("selection: keys", "selection: work capacity",
 *          "selection: complete comparison policy", "selection: complete history policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_selection_sort_run(int* values, size_t size,
                                                                         datamunge_algorithms_SelectionSortOptions options,
                                                                         int capture,
                                                                         datamunge_algorithms_SelectionSortRun* out);

/** @brief Releases a run's history (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SelectionSortRun_free(datamunge_algorithms_SelectionSortRun* run);

/** @brief The seeded study: 40 shuffled permutations of 0..n-1 for n = 5, 10, ..., 200, drawn in
 *  order from MT19937 (seed 2) with a Fisher-Yates shuffle over datamunge_random_uniform_u64.
 *  @param out Caller buffer of DATAMUNGE_ALGORITHMS_SELECTION_SORT_EXAMPLE_TOTAL ints; array k
 *         (size 5(k+1)) starts at offset 5k(k+1)/2. */
DATAMUNGE_C_API void datamunge_algorithms_selection_sort_example_arrays(int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SELECTION_SORT_H */
