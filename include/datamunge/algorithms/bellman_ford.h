/** @file bellman_ford.h
 *  @brief Single-source shortest paths with negative weights: Bellman-Ford in passes and in queue
 *         form (Moore/SPFA), with negative-cycle extraction.
 *
 *  C++: datamunge/algorithms/bellman_ford.hpp wraps this API.
 *
 *  References: Bellman (1958), On a routing problem; Ford (1956); Moore (1959), The shortest path
 *  through a maze.
 */
#ifndef DATAMUNGE_ALGORITHMS_BELLMAN_FORD_H
#define DATAMUNGE_ALGORITHMS_BELLMAN_FORD_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/algorithms/path_common.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Distances, predecessor tree, negative cycle and work. Release with
 *         datamunge_algorithms_BellmanFordResult_free(). */
typedef struct datamunge_algorithms_BellmanFordResult {
  size_t n;                     /**< Vertex count (length of distance and predecessor). */
  double* distance;             /**< Shortest distances (infinity when unreachable). */
  size_t* predecessor;          /**< Predecessors (DATAMUNGE_ALGORITHMS_NO_PREDECESSOR when none). */
  bool has_negative_cycle;      /**< Whether a reachable negative cycle exists. */
  size_t* negative_cycle;       /**< One negative cycle in edge order (NULL when none). */
  size_t negative_cycle_size;   /**< Its length. */
  size_t passes;                /**< Rounds run. */
  size_t* relaxations_per_pass; /**< Successful relaxations per round (passes entries). */
  size_t edge_checks;           /**< Edges examined. */
} datamunge_algorithms_BellmanFordResult;

/** @brief Releases @p result's arrays and zeroes it (NULL is allowed).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_BellmanFordResult_free(datamunge_algorithms_BellmanFordResult* result);

/** @brief Pass-based Bellman-Ford with early exit and a final negative-cycle pass.
 *  @param n Vertex count.
 *  @param edges Directed edges (u -> v, weight); may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param source Source vertex.
 *  @param out Receives the result; release with datamunge_algorithms_BellmanFordResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT "bellman_ford: source vertex out of range" or
 *          "...: edge endpoint out of range"; DATAMUNGE_LENGTH_ERROR for an unrepresentable n;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bellman_ford(size_t n,
                                                                   const datamunge_algorithms_WeightedEdge* edges,
                                                                   size_t edge_count, size_t source,
                                                                   datamunge_algorithms_BellmanFordResult* out);

/** @brief Queue-based Bellman-Ford (only out-edges of vertices improved in the previous round).
 *  @param n Vertex count.
 *  @param edges Directed edges; may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param source Source vertex.
 *  @param out Receives the result; release with datamunge_algorithms_BellmanFordResult_free().
 *  @return As datamunge_algorithms_bellman_ford() (messages prefixed "bellman_ford_queue"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bellman_ford_queue(
    size_t n, const datamunge_algorithms_WeightedEdge* edges, size_t edge_count, size_t source,
    datamunge_algorithms_BellmanFordResult* out);

/** @brief Path from the source to @p target read from a predecessor tree.
 *  @param distance Distances (n entries).
 *  @param predecessor Predecessors (n entries).
 *  @param n Vertex count.
 *  @param target End vertex.
 *  @param path Receives the library-allocated path starting at the source (NULL when empty;
 *         empty when unreachable or the tree contains a cycle); release with datamunge_free().
 *  @param path_size Receives its length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT "shortest_path_to: target out of range";
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bellman_ford_path_to(const double* distance,
                                                                           const size_t* predecessor, size_t n,
                                                                           size_t target, size_t** path,
                                                                           size_t* path_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BELLMAN_FORD_H */
