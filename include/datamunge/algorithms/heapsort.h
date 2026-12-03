/** @file heapsort.h
 *  @brief Iterative in-place heapsort of 64-bit integers with optional work counters and complete
 *         boundary snapshots and exchange history.
 *
 *  C++: datamunge/algorithms/heapsort.hpp wraps this API.
 *
 *  Reference: J. W. J. Williams (1964), Algorithm 232: Heapsort, CACM 7(6); R. W. Floyd (1964),
 *  Algorithm 245: Treesort 3, CACM 7(12).
 */
#ifndef DATAMUNGE_ALGORITHMS_HEAPSORT_H
#define DATAMUNGE_ALGORITHMS_HEAPSORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Heapsort phase (C++ HeapSortPhase). */
typedef enum datamunge_algorithms_HeapSortPhase {
  DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_INPUT = 0,  /**< Initial unchanged working array. */
  DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_BUILD = 1,  /**< Bottom-up heap construction. */
  DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_EXTRACT = 2 /**< Root parking and reduced-prefix repair. */
} datamunge_algorithms_HeapSortPhase;

/** @brief Work counters of one phase. */
typedef struct datamunge_algorithms_HeapSortWork {
  size_t sift_calls;      /**< sift_down invocations. */
  size_t sift_visits;     /**< Loop entries, including terminal checks. */
  size_t key_comparisons; /**< child > candidate comparisons. */
  size_t sift_swaps;      /**< Exchanges while descending a sift path. */
  size_t root_swaps;      /**< Root-to-tail extraction exchanges. */
} datamunge_algorithms_HeapSortWork;

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_HeapSortOptions {
  size_t max_values;        /**< Input size cap. */
  size_t max_trace_entries; /**< Logical capture cap (trace only). */
} datamunge_algorithms_HeapSortOptions;

/** @brief One exchange. */
typedef struct datamunge_algorithms_HeapSortSwap {
  datamunge_algorithms_HeapSortPhase phase; /**< Build or extract. */
  size_t heap_size;                         /**< Active prefix length. */
  size_t left;                              /**< First exchanged index. */
  size_t right;                             /**< Second exchanged index. */
  int64_t left_before;                      /**< First value before the exchange. */
  int64_t right_before;                     /**< Second value before the exchange. */
  int root_parking;                         /**< Nonzero only for root-to-tail extraction. */
} datamunge_algorithms_HeapSortSwap;

/** @brief One boundary checkpoint; its working values are row @c k of the trace's state_values. */
typedef struct datamunge_algorithms_HeapSortSnapshot {
  datamunge_algorithms_HeapSortPhase phase; /**< Checkpoint phase. */
  size_t heap_size;                         /**< Prefix length; the sorted suffix starts here. */
  size_t swaps_done;                        /**< Exchanges preceding this snapshot. */
} datamunge_algorithms_HeapSortSnapshot;

/** @brief Sorted output and per-phase work. Release with datamunge_algorithms_HeapSortRun_free(). */
typedef struct datamunge_algorithms_HeapSortRun {
  int64_t* data;                                /**< Ascending output (NULL when empty). */
  size_t size;                                  /**< Element count. */
  datamunge_algorithms_HeapSortWork build;      /**< Bottom-up phase work. */
  datamunge_algorithms_HeapSortWork extraction; /**< Extraction phase work. */
} datamunge_algorithms_HeapSortRun;

/** @brief Run plus snapshots and exchanges. Release with datamunge_algorithms_HeapSortTrace_free(). */
typedef struct datamunge_algorithms_HeapSortTrace {
  datamunge_algorithms_HeapSortRun run;          /**< Sorted output and work. */
  datamunge_algorithms_HeapSortSnapshot* states; /**< Snapshots in order. */
  int64_t* state_values;                         /**< state_count * run.size working values. */
  size_t state_count;                            /**< Number of snapshots. */
  datamunge_algorithms_HeapSortSwap* swaps;      /**< Exchanges in order. */
  size_t swap_count;                             /**< Number of exchanges. */
  size_t captured_entries;                       /**< Logical retained units. */
} datamunge_algorithms_HeapSortTrace;

/** @brief Rearranges @p data into a max heap (bottom-up).
 *  @param data The values.
 *  @param n Count. */
DATAMUNGE_C_API void datamunge_algorithms_build_max_heap(int64_t* data, size_t n);

/** @brief Whether @p data satisfies the max-heap property.
 *  @param data The values.
 *  @param n Count.
 *  @return Nonzero for a max heap. */
DATAMUNGE_C_API int datamunge_algorithms_is_max_heap(const int64_t* data, size_t n);

/** @brief Sorts @p data ascending in place.
 *  @param data The values.
 *  @param n Count. */
DATAMUNGE_C_API void datamunge_algorithms_heapsort(int64_t* data, size_t n);

/** @brief Sorts a copy of @p data and counts the work of each phase.
 *  @param data The values.
 *  @param n Count.
 *  @param options Caps.
 *  @param out Receives the run (zeroed first).
 *  @return DATAMUNGE_LENGTH_ERROR ("heapsort complete input limit", "heapsort count overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_heapsort_run(const int64_t* data, size_t n,
                                                                   datamunge_algorithms_HeapSortOptions options,
                                                                   datamunge_algorithms_HeapSortRun* out);

/** @brief datamunge_algorithms_heapsort_run() recording snapshots and exchanges.
 *  @param data The values.
 *  @param n Count.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run, plus DATAMUNGE_LENGTH_ERROR ("heapsort complete snapshot limit",
 *          "heapsort online event limit", "heapsort count product overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_heapsort_trace(const int64_t* data, size_t n,
                                                                     datamunge_algorithms_HeapSortOptions options,
                                                                     datamunge_algorithms_HeapSortTrace* out);

/** @brief Releases a run (accepts NULL) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_HeapSortRun_free(datamunge_algorithms_HeapSortRun* run);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HeapSortTrace_free(datamunge_algorithms_HeapSortTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HEAPSORT_H */
