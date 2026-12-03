/** @file merge_sort.h
 *  @brief Stable top-down merge sort with one reusable scratch buffer, operation counts, and
 *         optional capture of every key comparison, scratch/copyback write and merge interval.
 *
 *  C++: datamunge/algorithms/merge_sort.hpp wraps this API (datamunge::algorithms::merge_sort,
 *  merge_sort_pairs, merge_sort_analyze, merge_sort_trace, merge_sort_pairs_trace,
 *  merge_sort_comparison_bound, merge_sort_demo_values, merge_sort_demo_pairs).
 */
#ifndef DATAMUNGE_ALGORITHMS_MERGE_SORT_H
#define DATAMUNGE_ALGORITHMS_MERGE_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Key plus payload (C++: MergeSortItem). */
typedef struct datamunge_algorithms_MergeSortItem {
  int64_t key; /**< Ordering key. */
  int64_t tag; /**< Payload, never compared. */
} datamunge_algorithms_MergeSortItem;

/** @brief Keyed int pair, sorted by first only (C++: std::pair<int,int>). */
typedef struct datamunge_algorithms_MergeSortPair {
  int first;  /**< Key. */
  int second; /**< Payload. */
} datamunge_algorithms_MergeSortPair;

/** @brief Operation counts (C++: MergeSortWork). */
typedef struct datamunge_algorithms_MergeSortWork {
  size_t comparisons;    /**< Strict key comparisons. */
  size_t scratch_writes; /**< Writes into the buffer. */
  size_t copy_writes;    /**< Buffer-to-data writes. */
  size_t merges;         /**< Nontrivial merges. */
  size_t max_depth;      /**< Largest recursion depth (root is 1). */
} datamunge_algorithms_MergeSortWork;

/** @brief One key comparison (C++: MergeSortComparison). */
typedef struct datamunge_algorithms_MergeSortComparison {
  size_t lo;         /**< Merge start. */
  size_t mid;        /**< Run boundary. */
  size_t hi;         /**< Merge end. */
  size_t left;       /**< Left front. */
  size_t right;      /**< Right front. */
  int64_t left_key;  /**< Left key. */
  int64_t right_key; /**< Right key. */
  bool take_right;   /**< right_key < left_key. */
} datamunge_algorithms_MergeSortComparison;

/** @brief One element write (C++: MergeSortWrite). */
typedef struct datamunge_algorithms_MergeSortWrite {
  bool copyback;                           /**< Copyback (true) or scratch write (false). */
  size_t source;                           /**< Source position. */
  size_t destination;                      /**< Destination position. */
  datamunge_algorithms_MergeSortItem item; /**< Item copied. */
} datamunge_algorithms_MergeSortWrite;

/** @brief One completed merge (C++: MergeSortCommit). */
typedef struct datamunge_algorithms_MergeSortCommit {
  size_t lo;          /**< Start. */
  size_t mid;         /**< Boundary. */
  size_t hi;          /**< End. */
  size_t first_write; /**< First write record of this merge. */
  size_t past_write;  /**< Past-last write record of this merge. */
} datamunge_algorithms_MergeSortCommit;

/** @brief Complete record. Release with datamunge_algorithms_MergeSortTrace_free(). */
typedef struct datamunge_algorithms_MergeSortTrace {
  datamunge_algorithms_MergeSortItem* input;            /**< Original items. */
  datamunge_algorithms_MergeSortItem* output;           /**< Sorted items. */
  size_t item_count;                                    /**< Number of items. */
  datamunge_algorithms_MergeSortWork work;              /**< Counters. */
  datamunge_algorithms_MergeSortComparison* comparisons; /**< Comparisons. */
  size_t comparison_count;                              /**< Number of comparisons. */
  datamunge_algorithms_MergeSortWrite* writes;          /**< Writes in execution order. */
  size_t write_count;                                   /**< Number of writes. */
  datamunge_algorithms_MergeSortCommit* merges;         /**< Merges in postorder. */
  size_t merge_count;                                   /**< Number of merges. */
  size_t captured_entries;                              /**< Logical capture count. */
} datamunge_algorithms_MergeSortTrace;

/** @brief Sorts int64 values in place.
 *  @param data Values.
 *  @param n Number of values.
 *  @param work Receives the counters, or NULL.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_merge_sort_i64(int64_t* data, size_t n,
                                                                     datamunge_algorithms_MergeSortWork* work);

/** @brief Stably sorts pairs by first in place.
 *  @param data Pairs.
 *  @param n Number of pairs.
 *  @param work Receives the counters, or NULL.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_merge_sort_pairs(datamunge_algorithms_MergeSortPair* data,
                                                                       size_t n,
                                                                       datamunge_algorithms_MergeSortWork* work);

/** @brief Sorts with capture; items are tagged with their original index.
 *  @param data Values.
 *  @param n Number of values.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("merge-sort endpoint capture", "merge-sort
 *          complete capture", ...); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_merge_sort_trace(const int64_t* data, size_t n,
                                                                       size_t max_entries,
                                                                       datamunge_algorithms_MergeSortTrace* out);

/** @brief Sorts pairs with capture (key = first, tag = second).
 *  @param data Pairs.
 *  @param n Number of pairs.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_merge_sort_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_merge_sort_pairs_trace(
    const datamunge_algorithms_MergeSortPair* data, size_t n, size_t max_entries,
    datamunge_algorithms_MergeSortTrace* out);

/** @brief Worst-case comparisons n*ceil(log2 n) - 2^ceil(log2 n) + 1 (0 for n <= 1).
 *  @param n Element count.
 *  @param out Receives the bound.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("merge-sort comparison bound"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_merge_sort_comparison_bound(size_t n, size_t* out);

/** @brief Demonstration values {4, 1, 3, 2, 6, 5, 2, 6}.
 *  @param count Receives 8.
 *  @return Static array. */
DATAMUNGE_C_API const int64_t* datamunge_algorithms_merge_sort_demo_values(size_t* count);

/** @brief Demonstration pairs with duplicate keys.
 *  @param count Receives 7.
 *  @return Static array. */
DATAMUNGE_C_API const datamunge_algorithms_MergeSortPair* datamunge_algorithms_merge_sort_demo_pairs(size_t* count);

/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MergeSortTrace_free(datamunge_algorithms_MergeSortTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MERGE_SORT_H */
