/** @file cycle_sort.h
 *  @brief Write-minimal cycle sort with exact operation counts, placement traces and the
 *         misplaced-element write lower bound.
 *
 *  C++: datamunge/algorithms/cycle_sort.hpp wraps this API (datamunge::algorithms::cycle_sort,
 *  cycle_sort_work, cycle_sort_trace, cycle_sort_write_lower_bound).
 *
 *  Reference: Haddon (1990), Cycle-Sort: a linear sorting method, The Computer Journal 33(4), 365-367.
 */
#ifndef DATAMUNGE_ALGORITHMS_CYCLE_SORT_H
#define DATAMUNGE_ALGORITHMS_CYCLE_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Operation counts of one cycle sort. */
typedef struct datamunge_algorithms_CycleSortWork {
  size_t array_writes;         /**< Value-cell assignments (at most n). */
  size_t rank_comparisons;     /**< Suffix key < held-item tests. */
  size_t equality_comparisons; /**< Candidate key == held-item tests. */
  size_t duplicate_skips;      /**< True equality tests. */
  size_t rank_scans;           /**< Complete suffix scans. */
  size_t outer_starts;         /**< n-1 for n >= 2. */
  size_t cycle_count;          /**< Nontrivial rotations. */
} datamunge_algorithms_CycleSortWork;

/** @brief One write of a rotation. */
typedef struct datamunge_algorithms_CycleSortPlacement {
  size_t cycle_start;              /**< Outer start owning the rotation. */
  size_t rank_begin;               /**< start + smaller suffix values. */
  size_t target;                   /**< Destination after equal-value skips. */
  int value;                       /**< Value written. */
  int displaced_value;             /**< Value overwritten. */
  size_t original_index;           /**< Input index of the written item. */
  size_t displaced_original_index; /**< Input index of the displaced item. */
  size_t duplicate_skips;          /**< Equal candidates skipped. */
  size_t rank_comparisons;         /**< Comparisons of this rank scan. */
  bool closes_cycle;               /**< target == cycle_start. */
} datamunge_algorithms_CycleSortPlacement;

/** @brief Sorted output, identities and every write. Release with datamunge_algorithms_CycleSortTrace_free(). */
typedef struct datamunge_algorithms_CycleSortTrace {
  size_t size;                                       /**< Number of values n. */
  int* input;                                        /**< Original values. */
  int* output;                                       /**< Sorted values. */
  size_t* original_indices;                          /**< Final input identity of each slot. */
  datamunge_algorithms_CycleSortWork work;           /**< Counts. */
  datamunge_algorithms_CycleSortPlacement* placements; /**< Writes in order. */
  size_t placement_count;                            /**< Number of writes. */
} datamunge_algorithms_CycleSortTrace;

/** @brief Sorts @p values ascending in place with cycle sort, optionally counting work.
 *  @param values Values.
 *  @param n Number of values.
 *  @param work NULL, or receives the counts.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("cycle_sort: work count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cycle_sort(int* values, size_t n,
                                                                 datamunge_algorithms_CycleSortWork* work);

/** @brief Cycle sort of a copy with every write recorded.
 *  @param values Values.
 *  @param n Number of values.
 *  @param max_elements Budget on @p n; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("cycle_sort: complete trace element cap exceeded");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cycle_sort_trace(const int* values, size_t n, size_t max_elements,
                                                                       datamunge_algorithms_CycleSortTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CycleSortTrace_free(datamunge_algorithms_CycleSortTrace* trace);

/** @brief Number of positions whose value differs from the sorted order (a lower bound on writes).
 *  @param values Values.
 *  @param n Number of values.
 *  @param out Receives the bound.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cycle_sort_write_lower_bound(const int* values, size_t n,
                                                                                   size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CYCLE_SORT_H */
