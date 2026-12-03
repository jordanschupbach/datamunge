/** @file shell_sort.h
 *  @brief Shell sort (gaps n/2, n/4, ..., 1) and plain insertion sort with exact work and pass histories.
 *
 *  C++: datamunge/algorithms/shell_sort.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHELL_SORT_H
#define DATAMUNGE_ALGORITHMS_SHELL_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of example arrays (sizes 10, 20, ..., 400). */
#define DATAMUNGE_ALGORITHMS_SHELL_SORT_EXAMPLE_COUNT 40
/** @brief Total ints in all example arrays (10 + 20 + ... + 400). */
#define DATAMUNGE_ALGORITHMS_SHELL_SORT_EXAMPLE_TOTAL 8200

/** @brief Size, work and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_ShellSortOptions {
  size_t max_keys;           /**< Input size (default 1000000). */
  size_t max_comparisons;    /**< Key comparisons (default 20000000). */
  size_t max_history_values; /**< Retained keys plus pass records (default 1000000). */
} datamunge_algorithms_ShellSortOptions;

/** @brief One gap pass; its after-state is row k of the run's afters. */
typedef struct datamunge_algorithms_ShellSortPass {
  size_t gap;         /**< Gap used. */
  size_t comparisons; /**< Key comparisons in this pass. */
  size_t shifts;      /**< Displaced key assignments in this pass. */
} datamunge_algorithms_ShellSortPass;

/** @brief Work counters and optional history. Release with datamunge_algorithms_ShellSortRun_free(). */
typedef struct datamunge_algorithms_ShellSortRun {
  size_t comparisons;                         /**< Key comparisons. */
  size_t shifts;                              /**< Displaced key assignments. */
  datamunge_algorithms_ShellSortPass* passes; /**< Passes (trace only), else NULL. */
  size_t passes_size;                         /**< Number of passes. */
  int* afters;                                /**< passes_size rows of size ints. */
  size_t size;                                /**< Key count. */
} datamunge_algorithms_ShellSortRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_ShellSortOptions datamunge_algorithms_ShellSortOptions_default(void) {
  datamunge_algorithms_ShellSortOptions o;
  o.max_keys = 1000000;
  o.max_comparisons = 20000000;
  o.max_history_values = 1000000;
  return o;
}

/** @brief Sorts values in place by gapped insertion.
 *  @param values Keys (partially sorted on a work-policy failure).
 *  @param size Key count.
 *  @param options Policies.
 *  @param trace Nonzero to record every pass.
 *  @param insertion Nonzero for plain insertion sort (gap 1 only).
 *  @param out Receives counters; release with datamunge_algorithms_ShellSortRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("shell: keys", "shell: comparisons", "shell: shifts",
 *          "shell: history capacity", "shell: history"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shell_sort_run(int* values, size_t size,
                                                                     datamunge_algorithms_ShellSortOptions options, int trace,
                                                                     int insertion, datamunge_algorithms_ShellSortRun* out);

/** @brief Releases a run's history (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_ShellSortRun_free(datamunge_algorithms_ShellSortRun* run);

/** @brief The seeded study: 40 shuffled permutations of 0..n-1 for n = 10, 20, ..., 400, drawn in
 *  order from MT19937 (seed 3) with a Fisher-Yates shuffle over datamunge_random_uniform_u64.
 *  @param out Caller buffer of DATAMUNGE_ALGORITHMS_SHELL_SORT_EXAMPLE_TOTAL ints; array k (size
 *         10(k+1)) starts at offset 10k(k+1)/2. */
DATAMUNGE_C_API void datamunge_algorithms_shell_sort_example_arrays(int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHELL_SORT_H */
