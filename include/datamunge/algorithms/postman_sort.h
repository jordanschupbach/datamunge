/** @file postman_sort.h
 *  @brief Byte-MSD distribution sorting (postman's sort) of uint32 keys with bucket and
 *         insertion records.
 *
 *  C++: datamunge/algorithms/postman_sort.hpp wraps this API (datamunge::algorithms::
 *  postman_sort, postman_sort_run, postman_sort_trace, postman_uniform_keys).
 *
 *  Reference: Knuth, The Art of Computer Programming, Volume 3, section 5.2.5 (radix sorting).
 */
#ifndef DATAMUNGE_ALGORITHMS_POSTMAN_SORT_H
#define DATAMUNGE_ALGORITHMS_POSTMAN_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work, history and insertion-cutoff policies (C++ defaults: 10000000, 1000000, 32). */
typedef struct datamunge_algorithms_PostmanOptions {
  size_t max_operations;    /**< Selected loop-event cap; zero disables it. */
  size_t max_trace_entries; /**< 1 per insertion node, 514 per radix node; zero disables it. */
  size_t insertion_cutoff;  /**< Ranges of at most this many keys use insertion sort. */
} datamunge_algorithms_PostmanOptions;

/** @brief Selected event counts of one sort. */
typedef struct datamunge_algorithms_PostmanRun {
  size_t nodes;         /**< Recursive calls, including insertion fallbacks. */
  size_t radix_nodes;   /**< Byte-distribution passes. */
  size_t key_scans;     /**< Histogram reads. */
  size_t distributions; /**< Writes into the temporary buckets. */
  size_t copybacks;     /**< Temporary-to-array writes. */
  size_t comparisons;   /**< Insertion key comparisons. */
  size_t moves;         /**< Insertion shifts and final placements. */
  size_t prefix_steps;  /**< Count prefix additions (256 per radix node). */
  size_t operations;    /**< Sum of the six selected loop counters. */
} datamunge_algorithms_PostmanRun;

/** @brief One range visit; counts/offsets are zero for insertion nodes. */
typedef struct datamunge_algorithms_PostmanNode {
  size_t lo;            /**< Inclusive index. */
  size_t hi;            /**< Exclusive index. */
  int shift;            /**< Byte shift 24, 16, 8, 0, or -8 at the final fallback. */
  bool insertion;       /**< Whether the insertion fallback ran. */
  size_t counts[256];   /**< Key counts by current byte. */
  size_t offsets[257];  /**< Prefix offsets relative to lo. */
} datamunge_algorithms_PostmanNode;

/** @brief Counts and preorder node history. Release with datamunge_algorithms_PostmanTrace_free(). */
typedef struct datamunge_algorithms_PostmanTrace {
  datamunge_algorithms_PostmanRun run;     /**< Counts. */
  datamunge_algorithms_PostmanNode* nodes; /**< Visits in preorder. */
  size_t node_count;                       /**< Number of visits. */
} datamunge_algorithms_PostmanTrace;

/** @brief Sorts @p n keys ascending in place (stable byte-MSD with insertion fallback).
 *  @param a Keys (an unspecified permutation of the input on failure).
 *  @param n Number of keys.
 *  @param options Policies.
 *  @param run NULL, or receives the counts.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("postman work cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_postman_sort(uint32_t* a, size_t n,
                                                                   datamunge_algorithms_PostmanOptions options,
                                                                   datamunge_algorithms_PostmanRun* run);

/** @brief As datamunge_algorithms_postman_sort(), recording every node.
 *  @param a Keys, sorted in place.
 *  @param n Number of keys.
 *  @param options Policies.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As postman_sort, plus DATAMUNGE_LENGTH_ERROR ("postman history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_postman_sort_trace(uint32_t* a, size_t n,
                                                                         datamunge_algorithms_PostmanOptions options,
                                                                         datamunge_algorithms_PostmanTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PostmanTrace_free(datamunge_algorithms_PostmanTrace* trace);

/** @brief Low 32 bits of @p count successive std::mt19937_64(@p seed) outputs.
 *  @param count Number of keys.
 *  @param seed Generator seed (C++ default 22).
 *  @param max_keys Cap on @p count; zero disables it.
 *  @param out Receives the library-allocated keys (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("postman fixture count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_postman_uniform_keys(size_t count, uint64_t seed, size_t max_keys,
                                                                           uint32_t** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POSTMAN_SORT_H */
