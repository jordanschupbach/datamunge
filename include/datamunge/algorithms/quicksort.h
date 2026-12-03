/** @file quicksort.h
 *  @brief Median-of-three Lomuto quicksort (sixteen-key insertion cutoff, smaller-side
 *         recursion) with counted work and optional range histories.
 *
 *  C++: datamunge/algorithms/quicksort.hpp wraps this API (datamunge::algorithms::quicksort_run,
 *  quicksort_trace, quicksort, quicksort_scaling).
 *
 *  Reference: Hoare (1962), Quicksort; Sedgewick (1978), Implementing Quicksort programs.
 */
#ifndef DATAMUNGE_ALGORITHMS_QUICKSORT_H
#define DATAMUNGE_ALGORITHMS_QUICKSORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (C++ defaults 20000000 and 1000000; zero disables a cap). */
typedef struct datamunge_algorithms_QuicksortOptions {
  size_t max_operations;    /**< Comparisons, swaps and insertion writes combined. */
  size_t max_trace_entries; /**< Range length plus one per record. */
} datamunge_algorithms_QuicksortOptions;

/** @brief One partition or insertion range; its keys afterwards are
 *         result->step_values[values_offset .. values_offset + hi - lo). */
typedef struct datamunge_algorithms_QuicksortStep {
  size_t lo;            /**< Inclusive range start. */
  size_t hi;            /**< Exclusive range end. */
  size_t pivot_index;   /**< Final pivot position; hi for insertion records. */
  size_t depth;         /**< Smaller-side recursion depth (from one). */
  bool insertion;       /**< Whether the insertion cutoff handled the range. */
  size_t values_offset; /**< Start of the range copy in step_values. */
} datamunge_algorithms_QuicksortStep;

/** @brief Counters and optional history. Release with datamunge_algorithms_QuicksortResult_free(). */
typedef struct datamunge_algorithms_QuicksortResult {
  datamunge_algorithms_QuicksortStep* steps; /**< Records (trace only). */
  size_t step_count;                         /**< Number of records. */
  int64_t* step_values;                      /**< Range copies. */
  uint64_t comparisons;                      /**< Key comparisons. */
  size_t swaps;                              /**< Swap calls, including self-swaps. */
  size_t writes;                             /**< Insertion assignments. */
  size_t operations;                         /**< comparisons + swaps + writes. */
  size_t partitions;                         /**< Lomuto partitions. */
  size_t max_depth;                          /**< Peak recursion depth (0 for fewer than two keys). */
} datamunge_algorithms_QuicksortResult;

/** @brief Measured comparisons for one generated array. */
typedef struct datamunge_algorithms_QuicksortScaling {
  size_t size;          /**< Keys. */
  uint64_t comparisons; /**< Key comparisons. */
  double reference;     /**< n log2 n (0 for n = 0). */
} datamunge_algorithms_QuicksortScaling;

/** @brief Sorts @p data ascending in place.
 *  @param data Keys (sorted on success; partially sorted on failure).
 *  @param n Number of keys.
 *  @param options Caps.
 *  @param capture Whether to record ranges.
 *  @param out Receives counters (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("quicksort: work policy", "quicksort: history
 *          policy", "quicksort: signed indexing capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quicksort_sort(int64_t* data, size_t n,
                                                                     const datamunge_algorithms_QuicksortOptions* options,
                                                                     bool capture,
                                                                     datamunge_algorithms_QuicksortResult* out);

/** @brief Sorts in place without caps.
 *  @param data Keys.
 *  @param n Number of keys.
 *  @param comparisons Receives the comparison count (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quicksort(int64_t* data, size_t n, uint64_t* comparisons);

/** @brief Sorts arrays of raw MT19937-64 words modulo 1000000, one per size, with default caps.
 *  @param sizes Sizes in generation order.
 *  @param count Number of sizes.
 *  @param seed Seed (C++ default 20240927).
 *  @param max_keys Cap on all keys (C++ default 1000000; zero disables).
 *  @param out Caller buffer of @p count rows.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("quicksort_scaling: key capacity",
 *          "quicksort_scaling: key policy", "quicksort: work policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quicksort_scaling(const size_t* sizes, size_t count,
                                                                        uint64_t seed, size_t max_keys,
                                                                        datamunge_algorithms_QuicksortScaling* out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_QuicksortResult_free(datamunge_algorithms_QuicksortResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_QUICKSORT_H */
