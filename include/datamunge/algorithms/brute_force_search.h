/** @file brute_force_search.h
 *  @brief Directed shortest simple-path backtracking with incumbent-bound diagnostics.
 *
 *  Vertices are 0..n-1 and arcs are interleaved directed (u, v) pairs, inspected in their
 *  per-source input order (loops and parallel arcs allowed). The search is an explicit-stack
 *  DFS over simple path prefixes: only vertices on the live path are marked, goals are
 *  terminal, and after an incumbent of L vertices is found a non-goal prefix with at least L
 *  vertices is terminal too. Equal shortest alternatives keep the first discovered path. All
 *  terminals and endpoints are validated before anything is allocated.
 *
 *  C++: datamunge/algorithms/brute_force_search.hpp wraps this API.
 *
 *  Reference: NIST DADS, exhaustive search,
 *  https://xlinux.nist.gov/dads/HTML/exhaustiveSearch.html.
 */
#ifndef DATAMUNGE_ALGORITHMS_BRUTE_FORCE_SEARCH_H
#define DATAMUNGE_ALGORITHMS_BRUTE_FORCE_SEARCH_H

#include <datamunge/algorithms/basic_path_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Optional complete-search visit budget and retained-path choice. */
typedef struct datamunge_algorithms_BruteForceTraceOptions {
  size_t max_visits; /**< Maximum entered path prefixes, or zero for no limit. */
  bool record_paths; /**< Copy each entered prefix into the trace's path pool. */
} datamunge_algorithms_BruteForceTraceOptions;

/** @brief One entered simple-path prefix and its local decision/probe counts. The prefix
 *         itself lives in the owning trace's pooled path_values. */
typedef struct datamunge_algorithms_BruteForceStep {
  size_t id;                        /**< Preorder visit index (the step's index). */
  size_t parent;                    /**< Parent visit index; the root uses zero. */
  size_t vertex;                    /**< Last vertex of the entered path. */
  size_t depth;                     /**< Number of edges in the entered path. */
  size_t path_offset;               /**< Start of the prefix in the trace's path_values. */
  size_t path_size;                 /**< Prefix length (zero when paths were not recorded). */
  size_t incumbent_vertices_before; /**< Incumbent vertex count at entry; zero means none yet. */
  size_t incumbent_vertices_after;  /**< Count after this visit's own goal decision. */
  size_t edges_examined;            /**< Adjacency entries inspected while this visit is active. */
  size_t cycle_rejections;          /**< Those entries targeting a vertex already on the path. */
  bool goal;                        /**< This visit reaches the goal. */
  bool improved;                    /**< The goal visit replaced the incumbent. */
  bool pruned;                      /**< Non-goal prefix cut off by the incumbent bound. */
} datamunge_algorithms_BruteForceStep;

/** @brief Library-owned result and DFS diagnostics. Release with
 *         datamunge_algorithms_BruteForceTrace_free(). */
typedef struct datamunge_algorithms_BruteForceTrace {
  datamunge_algorithms_BasicPathResult result; /**< Same result as the ordinary call. */
  datamunge_algorithms_BruteForceStep* steps;  /**< Preorder entered-prefix records. */
  size_t step_count;                           /**< Number of steps. */
  size_t* path_values;      /**< Pooled entered prefixes (empty unless paths_recorded). */
  size_t path_values_size;  /**< Number of pooled entries. */
  size_t edges_examined;    /**< All adjacency entries inspected. */
  size_t cycle_rejections;  /**< Entries rejected because their endpoint was on the live path. */
  size_t bound_prunes;      /**< Non-goal prefixes cut off by the incumbent bound. */
  size_t goal_visits;       /**< Entered goal prefixes. */
  size_t improvements;      /**< Strict incumbent replacements, including the first path. */
  size_t max_depth;         /**< Maximum entered path edge count. */
  bool paths_recorded;      /**< Whether each step owns its entered prefix. */
} datamunge_algorithms_BruteForceTrace;

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BruteForceTrace_free(datamunge_algorithms_BruteForceTrace* t);

/** @brief Minimum-edge directed path by DFS over simple prefixes with an incumbent bound.
 *  @param n Vertex count (both terminals must be in [0, n)).
 *  @param edges Interleaved directed (u, v) arcs (may be NULL when edge_count is 0).
 *  @param edge_count Number of arcs.
 *  @param start Initial vertex.
 *  @param goal Goal vertex.
 *  @param out Receives the path (empty on failure), the entered-prefix count and found.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("search: terminal", "search: endpoint");
 *          DATAMUNGE_OVERFLOW ("brute-force search counter exceeds size_t");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_brute_force_search(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal,
    datamunge_algorithms_BasicPathResult* out);

/** @brief The same search, recording every entered prefix, decision and counter.
 *  @param n Vertex count.
 *  @param edges Interleaved directed (u, v) arcs.
 *  @param edge_count Number of arcs.
 *  @param start Initial vertex.
 *  @param goal Goal vertex.
 *  @param options Visit budget (zero is unlimited) and prefix recording.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_brute_force_search(), plus DATAMUNGE_RUNTIME_ERROR
 *          ("brute-force search visit budget exhausted") before an excess visit. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_brute_force_search_trace(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal,
    datamunge_algorithms_BruteForceTraceOptions options, datamunge_algorithms_BruteForceTrace* out);

/** @brief Every directed non-loop arc between n vertices, in lexicographic (u, v) order.
 *  @param n Number of vertices.
 *  @param out_edges Receives n*(n-1) interleaved (u, v) pairs (NULL when empty); release with
 *         datamunge_free().
 *  @param out_count Receives the number of arcs.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("complete directed graph arc count exceeds
 *          size_t"); DATAMUNGE_LENGTH_ERROR ("complete directed graph exceeds vector
 *          capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_complete_directed_graph_edges(size_t n, size_t** out_edges,
                                                                                    size_t* out_count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BRUTE_FORCE_SEARCH_H */
