/** @file insertion_sort.h
 *  @brief Stable strict-shift insertion sort of ints with work counters, original identities and
 *         optional complete post-insertion snapshots.
 *
 *  C++: datamunge/algorithms/insertion_sort.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_INSERTION_SORT_H
#define DATAMUNGE_ALGORITHMS_INSERTION_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_InsertionSortOptions {
  size_t max_elements;        /**< Input length cap. */
  size_t max_history_entries; /**< Snapshot logical-entry cap (trace only). */
} datamunge_algorithms_InsertionSortOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_InsertionSortWork {
  size_t comparisons; /**< Strict larger-than key comparisons. */
  size_t shifts;      /**< Predecessor-to-right writes. */
  size_t placements;  /**< Final key writes, one per insertion. */
} datamunge_algorithms_InsertionSortWork;

/** @brief Sorted values with original positions. Release with
 *         datamunge_algorithms_InsertionSortRun_free(). */
typedef struct datamunge_algorithms_InsertionSortRun {
  int* values;                                 /**< Nondecreasing values (NULL when empty). */
  size_t* identities;                          /**< Original zero-based positions (NULL when empty). */
  size_t size;                                 /**< Element count. */
  datamunge_algorithms_InsertionSortWork work; /**< Work counters. */
} datamunge_algorithms_InsertionSortRun;

/** @brief One insertion; its working state is row (step number) of the trace's step arrays. */
typedef struct datamunge_algorithms_InsertionSortStep {
  size_t index;        /**< Outer insertion position, 1..n-1. */
  int key;             /**< Key held during this insertion. */
  size_t key_identity; /**< Original identity of the key. */
  size_t destination;  /**< Final key destination. */
  size_t comparisons;  /**< Key tests for this insertion. */
  size_t shifts;       /**< Shifts for this insertion. */
} datamunge_algorithms_InsertionSortStep;

/** @brief Run plus input and snapshots. Release with datamunge_algorithms_InsertionSortTrace_free(). */
typedef struct datamunge_algorithms_InsertionSortTrace {
  datamunge_algorithms_InsertionSortRun run;    /**< Final state. */
  int* original;                                /**< Unchanged input (run.size values). */
  datamunge_algorithms_InsertionSortStep* steps; /**< Insertions in order. */
  size_t step_count;                            /**< Number of insertions (n - 1, or 0). */
  int* step_values;                             /**< step_count * run.size values after each placement. */
  size_t* step_identities;                      /**< step_count * run.size identities after each placement. */
} datamunge_algorithms_InsertionSortTrace;

/** @brief Sorts @p values ascending in place (stable).
 *  @param values The values.
 *  @param n Count.
 *  @return DATAMUNGE_LENGTH_ERROR ("insertion count") if a counter would overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_insertion_sort(int* values, size_t n);

/** @brief Sorts a copy, tracking identities and work.
 *  @param values The values.
 *  @param n Count.
 *  @param options Caps.
 *  @param out Receives the run (zeroed first).
 *  @return DATAMUNGE_LENGTH_ERROR ("insertion complete input cap", "insertion count");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_insertion_sort_run(const int* values, size_t n,
                                                                         datamunge_algorithms_InsertionSortOptions options,
                                                                         datamunge_algorithms_InsertionSortRun* out);

/** @brief datamunge_algorithms_insertion_sort_run() recording a snapshot after every insertion.
 *  @param values The values.
 *  @param n Count.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run, plus DATAMUNGE_LENGTH_ERROR ("insertion snapshot width",
 *          "insertion complete history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_insertion_sort_trace(
    const int* values, size_t n, datamunge_algorithms_InsertionSortOptions options,
    datamunge_algorithms_InsertionSortTrace* out);

/** @brief Releases a run (accepts NULL) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_InsertionSortRun_free(datamunge_algorithms_InsertionSortRun* run);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_InsertionSortTrace_free(datamunge_algorithms_InsertionSortTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_INSERTION_SORT_H */
