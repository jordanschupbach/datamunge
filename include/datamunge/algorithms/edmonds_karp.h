/** @file edmonds_karp.h
 *  @brief Edmonds-Karp maximum flow (Ford-Fulkerson with breadth-first shortest augmenting paths),
 *         with complete BFS records, residual updates and work counts.
 *
 *  Residual arcs: input edge i gives arc 2i (forward) and arc 2i+1 (its reverse).
 *
 *  C++: datamunge/algorithms/edmonds_karp.hpp wraps this API (datamunge::algorithms::edmonds_karp,
 *  edmonds_karp_work, edmonds_karp_trace_base_entries, edmonds_karp_trace).
 *
 *  References: L. R. Ford and D. R. Fulkerson (1956), Maximal flow through a network; J. Edmonds and
 *  R. M. Karp (1972), Theoretical improvements in algorithmic efficiency for network flow problems.
 */
#ifndef DATAMUNGE_ALGORITHMS_EDMONDS_KARP_H
#define DATAMUNGE_ALGORITHMS_EDMONDS_KARP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Directed capacitated edge. */
typedef struct datamunge_algorithms_FlowEdge {
  size_t from;     /**< Tail vertex. */
  size_t to;       /**< Head vertex. */
  double capacity; /**< Finite nonnegative capacity. */
} datamunge_algorithms_FlowEdge;

/** @brief Flow value, per-edge flows and source-side cut. Release with datamunge_algorithms_MaxFlowResult_free(). */
typedef struct datamunge_algorithms_MaxFlowResult {
  double max_flow;            /**< Net source-to-sink flow. */
  double* edge_flow;          /**< Flow of each input edge. */
  size_t edge_count;          /**< Number of edges. */
  size_t* min_cut_source_side; /**< Residual source-reachable vertices, ascending. */
  size_t min_cut_size;        /**< Number of such vertices. */
} datamunge_algorithms_MaxFlowResult;

/** @brief Work counts. */
typedef struct datamunge_algorithms_EdmondsKarpWork {
  size_t bfs_calls;           /**< Searches, including the final one. */
  size_t bfs_arc_inspections; /**< Adjacency entries examined. */
  size_t augmentations;       /**< Pushes. */
  size_t path_arc_updates;    /**< Sum of pushed path lengths. */
  size_t max_path_edges;      /**< Longest path pushed. */
} datamunge_algorithms_EdmondsKarpWork;

/** @brief One residual update of a push. */
typedef struct datamunge_algorithms_EdmondsKarpPathArc {
  size_t input_edge;      /**< Input edge index. */
  size_t from;            /**< Oriented tail. */
  size_t to;              /**< Oriented head. */
  bool reverse;           /**< Whether the reverse arc was used. */
  double residual_before; /**< Used residual before. */
  double residual_after;  /**< After. */
  double paired_before;   /**< Opposite residual before. */
  double paired_after;    /**< After. */
} datamunge_algorithms_EdmondsKarpPathArc;

/** @brief One BFS; its levels and parents are trace.search_levels / trace.search_parents
 *  [index*vertex_count .. +vertex_count) (level n = unreached, parent SIZE_MAX = none). */
typedef struct datamunge_algorithms_EdmondsKarpSearch {
  double flow_before;         /**< Total flow before the search. */
  size_t bfs_arc_inspections; /**< Entries examined. */
} datamunge_algorithms_EdmondsKarpSearch;

/** @brief One push; its arcs are trace.path_arcs[path_begin .. +path_count). */
typedef struct datamunge_algorithms_EdmondsKarpAugmentation {
  size_t search;      /**< Search that found the path. */
  double amount;      /**< Bottleneck. */
  double flow_before; /**< Total before. */
  double flow_after;  /**< Total after. */
  size_t path_begin;  /**< First arc in the pool. */
  size_t path_count;  /**< Number of arcs. */
} datamunge_algorithms_EdmondsKarpAugmentation;

/** @brief Complete run. Release with datamunge_algorithms_EdmondsKarpTrace_free(). */
typedef struct datamunge_algorithms_EdmondsKarpTrace {
  size_t vertex_count;                                   /**< n. */
  datamunge_algorithms_FlowEdge* edges;                  /**< Copy of the input edges. */
  size_t edge_count;                                     /**< Number of edges. */
  size_t source;                                         /**< Source. */
  size_t sink;                                           /**< Sink. */
  datamunge_algorithms_MaxFlowResult result;             /**< Result. */
  datamunge_algorithms_EdmondsKarpWork work;             /**< Work. */
  datamunge_algorithms_EdmondsKarpSearch* searches;      /**< Searches. */
  size_t search_count;                                   /**< Number of searches. */
  size_t* search_levels;                                 /**< search_count*n levels. */
  size_t* search_parents;                                /**< search_count*n parent arcs. */
  datamunge_algorithms_EdmondsKarpAugmentation* augmentations; /**< Pushes. */
  size_t augmentation_count;                             /**< Number of pushes. */
  datamunge_algorithms_EdmondsKarpPathArc* path_arcs;    /**< Arc pool. */
  size_t path_arc_count;                                 /**< Entries in the pool. */
  size_t captured_entries;                               /**< Logical retained entries. */
} datamunge_algorithms_EdmondsKarpTrace;

/** @brief Maximum flow with work counts.
 *  @param n Vertex count.
 *  @param edges Edges.
 *  @param edge_count Number of edges.
 *  @param source Source.
 *  @param sink Distinct sink.
 *  @param out Receives the result (zeroed on failure).
 *  @param work Receives the work (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Edmonds-Karp: distinct valid terminals required",
 *          "Edmonds-Karp: invalid finite capacity edge"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW
 *          ("Edmonds-Karp: positive sum overflow"); DATAMUNGE_RUNTIME_ERROR (lost progress); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_edmonds_karp(size_t n, const datamunge_algorithms_FlowEdge* edges,
                                                                   size_t edge_count, size_t source, size_t sink,
                                                                   datamunge_algorithms_MaxFlowResult* out,
                                                                   datamunge_algorithms_EdmondsKarpWork* work);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_MaxFlowResult_free(datamunge_algorithms_MaxFlowResult* result);

/** @brief Minimum trace entries: edge_count + 2 + 2n.
 *  @param n Vertex count (at least 2).
 *  @param edge_count Number of edges.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Edmonds-Karp: at least two vertices required");
 *          DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_edmonds_karp_trace_base_entries(size_t n, size_t edge_count,
                                                                                      size_t* out);

/** @brief Maximum flow with every search and push recorded.
 *  @param n Vertex count.
 *  @param edges Edges.
 *  @param edge_count Number of edges.
 *  @param source Source.
 *  @param sink Sink.
 *  @param max_entries Cap on retained entries; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_edmonds_karp(), plus DATAMUNGE_LENGTH_ERROR ("Edmonds-Karp: initial capture
 *          limit exceeded", "Edmonds-Karp: capture limit exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_edmonds_karp_trace(size_t n, const datamunge_algorithms_FlowEdge* edges,
                                                                         size_t edge_count, size_t source, size_t sink,
                                                                         size_t max_entries,
                                                                         datamunge_algorithms_EdmondsKarpTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EdmondsKarpTrace_free(datamunge_algorithms_EdmondsKarpTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_EDMONDS_KARP_H */
