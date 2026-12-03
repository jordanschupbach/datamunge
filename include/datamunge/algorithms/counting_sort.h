/** @file counting_sort.h
 *  @brief Stable bounded-integer counting sort with owned permutations, bucket boundaries and
 *         actual reverse-placement traces.
 *
 *  C++: datamunge/algorithms/counting_sort.hpp wraps this API (datamunge::algorithms::counting_sort,
 *  counting_sort_analyze, counting_sort_trace).
 *
 *  Reference: Pat Morin, Open Data Structures (C++), Section 11.2.
 */
#ifndef DATAMUNGE_ALGORITHMS_COUNTING_SORT_H
#define DATAMUNGE_ALGORITHMS_COUNTING_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Inclusive maximum bucket count (hard ceiling for every call). */
#define DATAMUNGE_ALGORITHMS_COUNTING_SORT_MAX_RANGE INT64_C(1000000000)

/** @brief Logical operations actually performed by the counting-sort kernel. */
typedef struct datamunge_algorithms_CountingSortWork {
  size_t range_items;      /**< Items visited by automatic range discovery; zero for explicit ranges. */
  size_t count_increments; /**< Histogram increments, one per item. */
  size_t prefix_steps;     /**< Bucket-prefix iterations, including empty buckets. */
  size_t placements;       /**< Reverse-scan output assignments, one per item. */
} datamunge_algorithms_CountingSortWork;

/** @brief Sorted keys, stable identities and bucket boundaries.
 *  Release with datamunge_algorithms_CountingSortAnalysis_free(). */
typedef struct datamunge_algorithms_CountingSortAnalysis {
  int64_t min_value;          /**< Inclusive lower key bound. */
  int64_t max_value;          /**< Inclusive upper key bound. */
  size_t size;                /**< Number of keys (length of output and original_indices). */
  int64_t* output;            /**< Ascending keys. */
  size_t* original_indices;   /**< Output-to-input permutation. */
  size_t buckets;             /**< Number of buckets (0 for empty input). */
  size_t* counts;             /**< Histogram, @c buckets entries. */
  size_t* starts;             /**< First output slot per bucket. */
  size_t* ends;               /**< One-past-end cursor per bucket before placement. */
  datamunge_algorithms_CountingSortWork work; /**< Actual logical work. */
} datamunge_algorithms_CountingSortAnalysis;

/** @brief One right-to-left assignment with a predecremented end cursor. */
typedef struct datamunge_algorithms_CountingSortPlacement {
  size_t input_index;   /**< Original input position. */
  int64_t key;          /**< Input key. */
  size_t bucket;        /**< Offset from the lower bound. */
  size_t cursor_before; /**< Cursor before the decrement. */
  size_t output_index;  /**< Assigned output slot. */
} datamunge_algorithms_CountingSortPlacement;

/** @brief Analysis plus @c analysis.size placement events in execution order.
 *  Release with datamunge_algorithms_CountingSortTrace_free(). */
typedef struct datamunge_algorithms_CountingSortTrace {
  datamunge_algorithms_CountingSortAnalysis analysis;     /**< Analysis. */
  datamunge_algorithms_CountingSortPlacement* placements; /**< analysis.size events. */
} datamunge_algorithms_CountingSortTrace;

/** @brief Stably sorts @p data ascending in place, discovering its range.
 *  @param data Keys.
 *  @param n Number of keys.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("counting_sort: hard bucket ceiling exceeded",
 *          "counting_sort: bucket count is not representable"); DATAMUNGE_NO_MEMORY. @p data is
 *          unchanged on failure. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_counting_sort(int64_t* data, size_t n);

/** @brief Stably sorts @p data ascending in place within the inclusive range [@p min_value, @p max_value].
 *  @param data Keys.
 *  @param n Number of keys.
 *  @param min_value Lower bound.
 *  @param max_value Upper bound.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("counting_sort: inverted range",
 *          "counting_sort: key outside range"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_counting_sort_range(int64_t* data, size_t n, int64_t min_value,
                                                                          int64_t max_value);

/** @brief Analyzes a stable sort of @p data with automatically discovered bounds (zero for empty input).
 *  @param data Keys.
 *  @param n Number of keys.
 *  @param max_buckets Bucket budget; zero disables it.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR (also "counting_sort: bucket budget exceeded");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_counting_sort_analyze(
    const int64_t* data, size_t n, size_t max_buckets, datamunge_algorithms_CountingSortAnalysis* out);

/** @brief Analyzes a stable sort of @p data within caller-supplied inclusive bounds.
 *  @param data Keys.
 *  @param n Number of keys.
 *  @param min_value Lower bound.
 *  @param max_value Upper bound.
 *  @param max_buckets Bucket budget; zero disables it.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return As datamunge_algorithms_counting_sort_range(), plus the bucket budget error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_counting_sort_analyze_range(
    const int64_t* data, size_t n, int64_t min_value, int64_t max_value, size_t max_buckets,
    datamunge_algorithms_CountingSortAnalysis* out);

/** @brief Analysis plus every actual reverse placement.
 *  @param data Keys.
 *  @param n Number of keys.
 *  @param min_value Lower bound.
 *  @param max_value Upper bound.
 *  @param max_buckets Bucket budget; zero disables it.
 *  @param max_placements Event budget; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_counting_sort_analyze_range(), plus DATAMUNGE_LENGTH_ERROR
 *          ("counting_sort: complete placement budget exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_counting_sort_trace(const int64_t* data, size_t n,
                                                                          int64_t min_value, int64_t max_value,
                                                                          size_t max_buckets, size_t max_placements,
                                                                          datamunge_algorithms_CountingSortTrace* out);

/** @brief Releases an analysis's arrays and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_CountingSortAnalysis_free(datamunge_algorithms_CountingSortAnalysis* analysis);

/** @brief Releases a trace's arrays and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CountingSortTrace_free(datamunge_algorithms_CountingSortTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_COUNTING_SORT_H */
