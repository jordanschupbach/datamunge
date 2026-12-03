/** @file prufer.h
 *  @brief Checked smallest-leaf Prüfer bijection between labeled trees and codes, with leaf-set
 *         transitions and an exhaustive Cayley enumeration check.
 *
 *  Edges are flat arrays of (u, v) pairs. Leaf-set snapshots of the traces live in one pool:
 *  step k's sets are leaf_pool[before_offset .. + before_size) and [after_offset .. + after_size),
 *  each ascending.
 *
 *  C++: datamunge/algorithms/prufer.hpp wraps this API (datamunge::algorithms::tree_to_prufer,
 *  tree_to_prufer_trace, prufer_to_tree, prufer_to_tree_trace, prufer_enumeration).
 *
 *  Reference: Prüfer (1918), Neuer Beweis eines Satzes über Permutationen, Archiv der Mathematik
 *  und Physik 27, 142-144.
 */
#ifndef DATAMUNGE_ALGORITHMS_PRUFER_H
#define DATAMUNGE_ALGORITHMS_PRUFER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Vertex and history caps; zero disables each (C++ defaults: 1000000, 1000000). */
typedef struct datamunge_algorithms_PruferOptions {
  size_t max_vertices;      /**< Maximum vertex count. */
  size_t max_trace_entries; /**< Initial leaves plus one per record plus copied leaf ids. */
} datamunge_algorithms_PruferOptions;

/** @brief One smallest-leaf removal or the final decoding connection. */
typedef struct datamunge_algorithms_PruferStep {
  size_t leaf;                   /**< Chosen smallest leaf. */
  size_t neighbor;               /**< Emitted neighbor or consumed code entry. */
  size_t neighbor_degree_before; /**< Neighbor degree before the decrement. */
  size_t neighbor_degree_after;  /**< Neighbor degree after the decrement. */
  bool final_edge;               /**< True only for decoding's final connection. */
  size_t before_offset;          /**< Leaves before removal, in leaf_pool. */
  size_t before_size;            /**< Number of leaves before. */
  size_t after_offset;           /**< Leaves after the updates, in leaf_pool. */
  size_t after_size;             /**< Number of leaves after. */
} datamunge_algorithms_PruferStep;

/** @brief Code, survivors and optional history. Release with datamunge_algorithms_PruferEncoding_free(). */
typedef struct datamunge_algorithms_PruferEncoding {
  size_t* sequence;                       /**< Code of length n - 2. */
  size_t sequence_size;                   /**< n - 2. */
  size_t survivors[2];                    /**< The two unremoved vertices, ascending. */
  size_t* initial_leaves;                 /**< Initial leaf set (trace only). */
  size_t initial_size;                    /**< Its size. */
  datamunge_algorithms_PruferStep* steps; /**< Removals (trace only). */
  size_t step_count;                      /**< Number of steps. */
  size_t* leaf_pool;                      /**< Snapshot storage. */
  size_t adjacency_entries_examined;      /**< Neighbor-list entries tested while encoding. */
} datamunge_algorithms_PruferEncoding;

/** @brief Decoded edges and optional history. Release with datamunge_algorithms_PruferDecoding_free(). */
typedef struct datamunge_algorithms_PruferDecoding {
  size_t* edges;                          /**< n - 1 (leaf, neighbor) pairs, flat; final pair last. */
  size_t edge_count;                      /**< n - 1. */
  size_t* initial_leaves;                 /**< Initial leaf set (trace only). */
  size_t initial_size;                    /**< Its size. */
  datamunge_algorithms_PruferStep* steps; /**< n - 2 consumptions and the final connection (trace only). */
  size_t step_count;                      /**< Number of steps. */
  size_t* leaf_pool;                      /**< Snapshot storage. */
} datamunge_algorithms_PruferDecoding;

/** @brief Exhaustive enumeration summary. */
typedef struct datamunge_algorithms_PruferEnumeration {
  size_t vertices;       /**< n. */
  size_t sequences;      /**< Codes decoded. */
  size_t distinct_trees; /**< Distinct canonical edge lists. */
  size_t cayley_count;   /**< n^(n-2). */
} datamunge_algorithms_PruferEnumeration;

/** @brief Encodes a labeled tree (default caps, no history).
 *  @param n Number of vertices (at least 2).
 *  @param edges 2 * @p edge_count endpoints.
 *  @param edge_count Number of edges (must be n - 1).
 *  @param out Receives the encoding (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("prufer needs two vertices", "prufer edge
 *          count", "prufer endpoint or self loop", "prufer graph not a tree"); DATAMUNGE_LENGTH_ERROR
 *          ("prufer vertex cap"); DATAMUNGE_RUNTIME_ERROR (internal invariants); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tree_to_prufer(size_t n, const size_t* edges, size_t edge_count,
                                                                     datamunge_algorithms_PruferEncoding* out);

/** @brief As datamunge_algorithms_tree_to_prufer(), recording leaf-set transitions.
 *  @param n Number of vertices.
 *  @param edges Endpoints.
 *  @param edge_count Number of edges.
 *  @param options Caps.
 *  @param out Receives the encoding (zeroed on failure).
 *  @return As tree_to_prufer, plus DATAMUNGE_LENGTH_ERROR ("prufer history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tree_to_prufer_trace(size_t n, const size_t* edges,
                                                                           size_t edge_count,
                                                                           datamunge_algorithms_PruferOptions options,
                                                                           datamunge_algorithms_PruferEncoding* out);

/** @brief Decodes a code of length n - 2 (default caps, no history).
 *  @param sequence Code entries, each below n.
 *  @param size Code length.
 *  @param out Receives the decoding (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("prufer code label"); DATAMUNGE_LENGTH_ERROR
 *          ("prufer length overflow", "prufer vertex cap"); DATAMUNGE_RUNTIME_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prufer_to_tree(const size_t* sequence, size_t size,
                                                                     datamunge_algorithms_PruferDecoding* out);

/** @brief As datamunge_algorithms_prufer_to_tree(), recording leaf-set transitions.
 *  @param sequence Code entries.
 *  @param size Code length.
 *  @param options Caps.
 *  @param out Receives the decoding (zeroed on failure).
 *  @return As prufer_to_tree, plus DATAMUNGE_LENGTH_ERROR ("prufer history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prufer_to_tree_trace(const size_t* sequence, size_t size,
                                                                           datamunge_algorithms_PruferOptions options,
                                                                           datamunge_algorithms_PruferDecoding* out);

/** @brief Decodes every code for @p n vertices and counts distinct trees.
 *  @param n Number of vertices (at least 2).
 *  @param max_sequences Cap on n^(n-2) (C++ default 1000000); zero disables it.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("prufer needs two vertices");
 *          DATAMUNGE_LENGTH_ERROR ("prufer vertex cap", "Cayley count overflow", "Cayley enumeration
 *          cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prufer_enumeration(size_t n, size_t max_sequences,
                                                                         datamunge_algorithms_PruferEnumeration* out);

/** @brief Releases an encoding and zeroes it (NULL is ignored).
 *  @param e The encoding. */
DATAMUNGE_C_API void datamunge_algorithms_PruferEncoding_free(datamunge_algorithms_PruferEncoding* e);

/** @brief Releases a decoding and zeroes it (NULL is ignored).
 *  @param d The decoding. */
DATAMUNGE_C_API void datamunge_algorithms_PruferDecoding_free(datamunge_algorithms_PruferDecoding* d);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PRUFER_H */
