/** @file bucket_sort.h
 *  @brief Integer bucket sort (n equal-width range buckets, stable insertion sort per bucket),
 *         with an optional record of scatter and insertion work, plus input generators.
 *
 *  C++: datamunge/algorithms/bucket_sort.hpp wraps this API (datamunge::algorithms::bucket_sort,
 *  bucket_sort_trace, bucket_sort_index, bucket_sort_workloads, bucket_sort_collision_input).
 *
 *  Reference: Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms, section 8.4.
 */
#ifndef DATAMUNGE_ALGORITHMS_BUCKET_SORT_H
#define DATAMUNGE_ALGORITHMS_BUCKET_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One bucket: its values are trace->scattered[offset .. offset+size) in encounter order and
 *         trace->output[offset .. offset+size) after insertion sort. */
typedef struct datamunge_algorithms_BucketSortBucket {
  size_t offset;          /**< Start of the bucket in scattered/output. */
  size_t size;            /**< Number of values. */
  size_t key_comparisons; /**< predecessor > key tests. */
  size_t shifts;          /**< Predecessor moves. */
  size_t placements;      /**< Final key stores. */
} datamunge_algorithms_BucketSortBucket;

/** @brief Input, output and per-bucket work of one sort. Release with datamunge_algorithms_BucketSortTrace_free(). */
typedef struct datamunge_algorithms_BucketSortTrace {
  int* input;               /**< Copy of the input. */
  int* output;              /**< Ascending result. */
  size_t size;              /**< Number of values (input and output). */
  int minimum;              /**< Smallest value (0 when empty). */
  int maximum;              /**< Largest value (0 when empty). */
  uint64_t span;            /**< maximum - minimum + 1 (0 when empty). */
  bool shortcut;            /**< No scatter was needed (at most one value or all equal). */
  size_t bucket_count;      /**< Buckets allocated (0 on shortcut). */
  size_t* bucket_of_input;  /**< Bucket of each input value (NULL on shortcut). */
  int* scattered;           /**< Bucket contents in encounter order, bucket after bucket (NULL on shortcut). */
  datamunge_algorithms_BucketSortBucket* buckets; /**< bucket_count records. */
  size_t nonempty_buckets;  /**< Nonempty buckets. */
  size_t max_occupancy;     /**< Largest bucket. */
  size_t occupancy_square_sum; /**< Sum of squared bucket sizes. */
  size_t key_comparisons;   /**< Total comparisons. */
  size_t shifts;            /**< Total shifts. */
  size_t placements;        /**< Total placements. */
} datamunge_algorithms_BucketSortTrace;

/** @brief Scatter index floor((value - minimum) * bucket_count / span), computed exactly.
 *  @param value Value in [minimum, maximum].
 *  @param minimum Range minimum.
 *  @param maximum Range maximum.
 *  @param bucket_count Positive bucket count.
 *  @param out Receives the index.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("bucket sort requires a positive bucket count
 *          and an in-range value"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bucket_sort_index(int value, int minimum, int maximum,
                                                                        size_t bucket_count, size_t* out);

/** @brief Sorts @p values ascending in place.
 *  @param values The values.
 *  @param n Number of values.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY (values unchanged on failure). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bucket_sort(int* values, size_t n);

/** @brief Sorts a copy of @p values, recording the scatter and insertion work.
 *  @param values The values.
 *  @param n Number of values.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("bucket sort trace counter overflow", "bucket sort
 *          occupancy square overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bucket_sort_trace(const int* values, size_t n,
                                                                        datamunge_algorithms_BucketSortTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BucketSortTrace_free(datamunge_algorithms_BucketSortTrace* trace);

/** @brief Paired samples: uniform integers in [0, 999] and clamped normal(500, 4) values truncated
 *         to int, alternating draws from MT19937 (32-bit) seeded with @p seed; when count >= 2 the
 *         first two clustered values are set to 0 and 999.
 *  @param count Samples per workload.
 *  @param seed Engine seed.
 *  @param uniform Receives @p count values.
 *  @param clustered Receives @p count values.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bucket_sort_workloads(size_t count, uint32_t seed, int* uniform,
                                                                            int* clustered);

/** @brief 0, a cluster 1..k (descending or ascending), then (k+2)(k+1): k values share bucket one.
 *  @param cluster_size k.
 *  @param descending Whether the cluster is descending.
 *  @param out Receives k + 2 values (library-allocated, release with datamunge_free()).
 *  @param count Receives k + 2.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("bucket sort collision endpoint does not fit int");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bucket_sort_collision_input(size_t cluster_size, bool descending,
                                                                                  int** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BUCKET_SORT_H */
