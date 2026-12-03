/** @file pigeonhole_sort.h
 *  @brief Checked dense-range integer pigeonhole sort with placement and scan counts.
 *
 *  C++: datamunge/algorithms/pigeonhole_sort.hpp wraps this API (datamunge::algorithms::
 *  pigeonhole_sort, pigeonhole_sort_run, pigeonhole_sort_trace).
 *
 *  Reference: NIST DADS, pigeonhole sort.
 */
#ifndef DATAMUNGE_ALGORITHMS_PIGEONHOLE_SORT_H
#define DATAMUNGE_ALGORITHMS_PIGEONHOLE_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Dense-range and history caps; zero disables each (C++ defaults: 1000000, 1000000). */
typedef struct datamunge_algorithms_PigeonholeOptions {
  size_t max_holes;         /**< Maximum dense buckets, including empty ones. */
  size_t max_trace_entries; /**< Placement records plus bucket counts. */
} datamunge_algorithms_PigeonholeOptions;

/** @brief Range metadata and producer counts of one sort. */
typedef struct datamunge_algorithms_PigeonholeRun {
  bool has_range;       /**< False for the empty/singleton early return. */
  int minimum;          /**< Minimum (when has_range). */
  int maximum;          /**< Maximum (when has_range). */
  size_t holes;         /**< Bucket count, including empty buckets. */
  size_t placements;    /**< Input-to-bucket appends. */
  size_t scanned_holes; /**< Buckets scanned during emission. */
  size_t emitted;       /**< Values emitted (zero for the early return). */
} datamunge_algorithms_PigeonholeRun;

/** @brief One append of an input value to its bucket. */
typedef struct datamunge_algorithms_PigeonholePlacement {
  size_t input_index; /**< Original input position. */
  int value;          /**< The value. */
  size_t hole;        /**< value - minimum (widened). */
  size_t count_after; /**< Bucket size after the append. */
} datamunge_algorithms_PigeonholePlacement;

/** @brief Placements and final bucket sizes. Release with datamunge_algorithms_PigeonholeTrace_free(). */
typedef struct datamunge_algorithms_PigeonholeTrace {
  datamunge_algorithms_PigeonholeRun run;               /**< Counts. */
  datamunge_algorithms_PigeonholePlacement* placements; /**< Appends in input order. */
  size_t placement_count;                               /**< Number of appends. */
  size_t* occupancies;                                  /**< Final bucket sizes in value order. */
  size_t occupancy_count;                               /**< Number of buckets. */
} datamunge_algorithms_PigeonholeTrace;

/** @brief Sorts @p n ints ascending in place by dense value buckets.
 *  @param a Values (unchanged on failure).
 *  @param n Number of values.
 *  @param options Caps (max_trace_entries unused).
 *  @param run NULL, or receives the counts.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("pigeonhole dense range policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pigeonhole_sort(int* a, size_t n,
                                                                      datamunge_algorithms_PigeonholeOptions options,
                                                                      datamunge_algorithms_PigeonholeRun* run);

/** @brief As datamunge_algorithms_pigeonhole_sort(), recording appends and bucket sizes.
 *  @param a Values, sorted in place (unchanged on failure).
 *  @param n Number of values.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As pigeonhole_sort, plus DATAMUNGE_LENGTH_ERROR ("pigeonhole history policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pigeonhole_sort_trace(
    int* a, size_t n, datamunge_algorithms_PigeonholeOptions options, datamunge_algorithms_PigeonholeTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PigeonholeTrace_free(datamunge_algorithms_PigeonholeTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PIGEONHOLE_SORT_H */
