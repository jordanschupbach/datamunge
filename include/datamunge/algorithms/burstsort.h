/** @file burstsort.h
 *  @brief Byte-ordered burst-trie string sorting (Sinha-Zobel burstsort with index buckets, dense
 *         byte directories and full-string leaf sorting), with complete structure traces.
 *
 *  Strings are given as datamunge_text views and compared in unsigned byte order, equal strings
 *  by input index. Leaf buckets are sorted with a top-down merge sort (split at lo+(hi-lo)/2; the
 *  right element is taken only when strictly smaller), so comparison counts are a fixed function of
 *  the input.
 *
 *  C++: datamunge/algorithms/burstsort.hpp wraps this API (datamunge::algorithms::burstsort,
 *  burstsort_with_options, burstsort_trace, burstsort_prefix).
 *
 *  Reference: R. Sinha and J. Zobel (2004), Cache-Conscious Sorting of Large Sets of Strings with
 *  Dynamic Tries, ACM Journal of Experimental Algorithmics 9.
 */
#ifndef DATAMUNGE_ALGORITHMS_BURSTSORT_H
#define DATAMUNGE_ALGORITHMS_BURSTSORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Bucket capacity and node budget. */
typedef struct datamunge_algorithms_BurstSortOptions {
  size_t bucket_capacity; /**< Positive maximum leaf size (C++ default 8). */
  size_t max_nodes;       /**< Node budget including the root; zero for unlimited. */
} datamunge_algorithms_BurstSortOptions;

/** @brief One trie node; its terminal ids are trace.terminal_indices[terminal_begin .. +terminal_count). */
typedef struct datamunge_algorithms_BurstSortNode {
  size_t parent;               /**< Parent (root: itself, 0). */
  unsigned char incoming_byte; /**< Byte from the parent. */
  size_t depth;                /**< Prefix length. */
  size_t strings;              /**< Subtree string count. */
  size_t terminal_begin;       /**< First terminal id in the pool. */
  size_t terminal_count;       /**< Strings ending here. */
} datamunge_algorithms_BurstSortNode;

/** @brief One occupied slot in collection preorder; leaf ids are trace.slot_input_indices /
 *  trace.slot_sorted_indices [indices_begin .. +indices_count) (empty for a child slot). */
typedef struct datamunge_algorithms_BurstSortSlot {
  size_t node;             /**< Owning node. */
  unsigned char value;     /**< Routing byte. */
  size_t child;            /**< Child node, or 0 for a leaf. */
  size_t strings;          /**< Leaf or subtree count. */
  size_t sort_comparisons; /**< Leaf comparator calls. */
  size_t indices_begin;    /**< First id in the pools. */
  size_t indices_count;    /**< Leaf size, 0 for a child. */
} datamunge_algorithms_BurstSortSlot;

/** @brief One burst. */
typedef struct datamunge_algorithms_BurstSortBurst {
  size_t node;                /**< Parent of the overflowing slot. */
  unsigned char value;        /**< Slot byte. */
  size_t child;               /**< New child. */
  size_t child_depth;         /**< Its depth. */
  size_t strings;             /**< Ids redistributed. */
  size_t trigger_input_index; /**< Id being processed. */
} datamunge_algorithms_BurstSortBurst;

/** @brief Complete run. Release with datamunge_algorithms_BurstSortTrace_free(). */
typedef struct datamunge_algorithms_BurstSortTrace {
  size_t count;                                 /**< Number of strings. */
  size_t* output_input_indices;                 /**< Stable sorted order (count entries). */
  bool shortcut;                                /**< Fewer than two strings: no trie. */
  size_t bucket_capacity;                       /**< Capacity used. */
  datamunge_algorithms_BurstSortNode* nodes;    /**< Nodes in creation order. */
  size_t node_count;                            /**< Number of nodes. */
  size_t* terminal_indices;                     /**< Terminal id pool. */
  datamunge_algorithms_BurstSortSlot* slots;    /**< Slots in collection preorder. */
  size_t slot_count;                            /**< Number of slots. */
  size_t* slot_input_indices;                   /**< Leaf ids before sorting. */
  size_t* slot_sorted_indices;                  /**< Leaf ids after sorting. */
  datamunge_algorithms_BurstSortBurst* bursts;  /**< Bursts in order. */
  size_t burst_count;                           /**< Number of bursts. */
  size_t insertion_visits;                      /**< (node,string) work items. */
  size_t byte_routes;                           /**< Routing byte reads. */
  size_t redistributed_strings;                 /**< Ids moved at bursts. */
  size_t leaf_comparisons;                      /**< Leaf comparator calls. */
  size_t collection_slot_scans;                 /**< Directory checks. */
  size_t max_depth;                             /**< Deepest node. */
} datamunge_algorithms_BurstSortTrace;

/** @brief Sorted order of @p count strings.
 *  @param input Strings.
 *  @param count Number of strings.
 *  @param options Capacity and budget.
 *  @param order Receives count input indices in sorted order (caller-provided).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("burstsort bucket capacity must be positive");
 *          DATAMUNGE_LENGTH_ERROR ("burstsort node budget exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_burstsort(const datamunge_text* input, size_t count,
                                                               datamunge_algorithms_BurstSortOptions options, size_t* order);

/** @brief Sorts with every node, slot and burst recorded.
 *  @param input Strings.
 *  @param count Number of strings.
 *  @param options Capacity and budget.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_burstsort(), plus DATAMUNGE_OVERFLOW ("burstsort trace counter overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_burstsort_trace(const datamunge_text* input, size_t count,
                                                                     datamunge_algorithms_BurstSortOptions options,
                                                                     datamunge_algorithms_BurstSortTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BurstSortTrace_free(datamunge_algorithms_BurstSortTrace* trace);

/** @brief Prefix of @p node from parent links (checked).
 *  @param nodes Nodes (only parent, incoming_byte and depth are read).
 *  @param node_count Number of nodes.
 *  @param node Node.
 *  @param prefix Receives NUL-terminated library-owned bytes (datamunge_free()); NULL on failure.
 *  @param size Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("burstsort node is absent"); DATAMUNGE_INVALID_ARGUMENT
 *          ("burstsort root metadata is malformed", "burstsort parent is not an earlier node", "burstsort prefix
 *          depths are inconsistent"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_burstsort_prefix(const datamunge_algorithms_BurstSortNode* nodes,
                                                                      size_t node_count, size_t node, char** prefix,
                                                                      size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BURSTSORT_H */
