/** @file odd_even_sort.h
 *  @brief Serial odd-even transposition sort (odd phase then even phase per round until a round
 *         makes no swap), with carried original identities and comparison/phase histories.
 *
 *  C++: datamunge/algorithms/odd_even_sort.hpp wraps this API (odd_even_sort, odd_even_sort_run,
 *  odd_even_sort_trace, odd_even_sort_demo_input).
 *
 *  Reference: Habermann (1972), Parallel neighbor-sort, Carnegie Mellon technical report.
 */
#ifndef DATAMUNGE_ALGORITHMS_ODD_EVEN_SORT_H
#define DATAMUNGE_ALGORITHMS_ODD_EVEN_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counts. */
typedef struct datamunge_algorithms_OddEvenSortWork {
  size_t rounds;      /**< Rounds, including the final zero-swap round. */
  size_t phases;      /**< Phases (twice rounds). */
  size_t comparisons; /**< Key comparisons. */
  size_t swaps;       /**< Exchanges. */
} datamunge_algorithms_OddEvenSortWork;

/** @brief One comparison. */
typedef struct datamunge_algorithms_OddEvenSortComparison {
  size_t phase;    /**< Phase ordinal. */
  size_t left;     /**< Left slot. */
  int left_value;  /**< Left key before. */
  int right_value; /**< Right key before. */
  size_t left_id;  /**< Left identity before. */
  size_t right_id; /**< Right identity before. */
  bool swapped;    /**< Strict inversion exchanged. */
} datamunge_algorithms_OddEvenSortComparison;

/** @brief One phase (values and identities after it at index * n in the trace arrays). */
typedef struct datamunge_algorithms_OddEvenSortPhase {
  size_t ordinal;     /**< Phase ordinal. */
  bool odd;           /**< Odd phase (slots 1, 3, ...). */
  size_t comparisons; /**< Comparisons in the phase. */
  size_t swaps;       /**< Exchanges in the phase. */
} datamunge_algorithms_OddEvenSortPhase;

/** @brief Histories. Release with datamunge_algorithms_OddEvenSortTrace_free(). */
typedef struct datamunge_algorithms_OddEvenSortTrace {
  datamunge_algorithms_OddEvenSortComparison* comparisons; /**< Every comparison. */
  size_t comparison_count;                                 /**< Number of comparisons. */
  datamunge_algorithms_OddEvenSortPhase* phases;           /**< Every phase. */
  int* phase_values;                                       /**< n values per phase. */
  size_t* phase_ids;                                       /**< n identities per phase. */
  size_t phase_count;                                      /**< Number of phases. */
  size_t captured_entries;                                 /**< 3n + comparisons + phases (1 + 2n). */
} datamunge_algorithms_OddEvenSortTrace;

/** @brief Sorts in place.
 *  @param a Values.  @param n Count.  @param ids Buffer of n identities (initialized 0..n-1, carried), or NULL.
 *  @param work Receives the counts (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("odd-even count geometry"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_odd_even_sort(int* a, size_t n, size_t* ids,
                                                                    datamunge_algorithms_OddEvenSortWork* work);

/** @brief Sorts in place with histories (identities always carried).
 *  @param a Values.  @param n Count.  @param ids Buffer of n identities.  @param work Receives the counts.
 *  @param max_entries History cap; zero disables it.
 *  @param trace Receives the histories (zeroed on failure).
 *  @return As datamunge_algorithms_odd_even_sort(), plus DATAMUNGE_LENGTH_ERROR ("odd-even capture quota")
 *          and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_odd_even_sort_trace(int* a, size_t n, size_t* ids,
                                                                          datamunge_algorithms_OddEvenSortWork* work,
                                                                          size_t max_entries,
                                                                          datamunge_algorithms_OddEvenSortTrace* trace);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_OddEvenSortTrace_free(datamunge_algorithms_OddEvenSortTrace* trace);

/** @brief The demonstration input {5, 3, 8, 1, 9, 2, 7}.  @param values Buffer of 7 values. */
DATAMUNGE_C_API void datamunge_algorithms_odd_even_sort_demo_input(int values[7]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ODD_EVEN_SORT_H */
