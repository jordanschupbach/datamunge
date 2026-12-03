/** @file dag_longest_path.h
 *  @brief Longest paths from a source in a weighted DAG: FIFO Kahn ordering then maximum
 *         relaxations, with an execution trace, checked witness recovery and band generators.
 *
 *  C++: datamunge/algorithms/dag_longest_path.hpp wraps this API
 *  (datamunge::algorithms::dag_longest_paths, dag_longest_paths_trace, dag_longest_path_to,
 *  dag_forward_band_edges).
 */
#ifndef DATAMUNGE_ALGORITHMS_DAG_LONGEST_PATH_H
#define DATAMUNGE_ALGORITHMS_DAG_LONGEST_PATH_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Distances (-infinity when unreachable) and predecessor vertices (n as sentinel).
 *  Release with datamunge_algorithms_LongestPathResult_free(). */
typedef struct datamunge_algorithms_LongestPathResult {
  double* distance;    /**< n distances. */
  size_t* predecessor; /**< n parent ids. */
  size_t n;            /**< Vertex count. */
} datamunge_algorithms_LongestPathResult;

/** @brief Ordering and relaxation counters. */
typedef struct datamunge_algorithms_DagLongestPathWork {
  size_t topological_pops;        /**< FIFO removals. */
  size_t topological_edge_visits; /**< Indegree decrements. */
  size_t reachable_vertices;      /**< Finite-distance vertices processed. */
  size_t relaxation_attempts;     /**< Outgoing edge candidates from reachable vertices. */
  size_t improvements;            /**< Strict distance increases. */
} datamunge_algorithms_DagLongestPathWork;

/** @brief One relaxation attempt. */
typedef struct datamunge_algorithms_DagRelaxation {
  size_t edge_index;        /**< Original edge index. */
  double from_distance;     /**< Distance of the edge's tail. */
  double previous_distance; /**< Destination distance before the attempt. */
  double candidate;         /**< from_distance + weight. */
  bool improved;            /**< Whether the destination was raised. */
} datamunge_algorithms_DagRelaxation;

/** @brief Complete execution record. Release with datamunge_algorithms_DagLongestPathTrace_free(). */
typedef struct datamunge_algorithms_DagLongestPathTrace {
  size_t source;                                  /**< Source vertex. */
  datamunge_algorithms_WeightedEdge* edges;       /**< Copy of the input edges. */
  size_t edge_count;                              /**< Number of edges m. */
  datamunge_algorithms_LongestPathResult result;  /**< Final distances and predecessors. */
  size_t* predecessor_edge;                       /**< n chosen edge ids (m when none). */
  size_t* topological_order;                      /**< n vertices in FIFO removal order. */
  datamunge_algorithms_DagRelaxation* relaxations; /**< Attempts in execution order. */
  size_t relaxation_count;                        /**< Number of attempts. */
  datamunge_algorithms_DagLongestPathWork work;   /**< Counters. */
} datamunge_algorithms_DagLongestPathTrace;

/** @brief A recovered path. Release with datamunge_algorithms_DagPath_free(). */
typedef struct datamunge_algorithms_DagPath {
  bool found;            /**< Whether the target was reached. */
  size_t* vertices;      /**< Vertex ids from source to target. */
  size_t vertex_count;   /**< Number of vertices. */
  size_t* edge_indices;  /**< Edge ids between consecutive vertices. */
  size_t edge_count;     /**< Number of edges (vertex_count - 1 when found). */
  double weight;         /**< Target distance, or -infinity. */
} datamunge_algorithms_DagPath;

/** @brief Releases @p r's arrays and zeroes it (NULL is allowed).  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_LongestPathResult_free(datamunge_algorithms_LongestPathResult* r);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DagLongestPathTrace_free(datamunge_algorithms_DagLongestPathTrace* t);
/** @brief Releases @p p's arrays and zeroes it (NULL is allowed).  @param p The path. */
DATAMUNGE_C_API void datamunge_algorithms_DagPath_free(datamunge_algorithms_DagPath* p);

/** @brief Longest distances from @p source.
 *  @param n Vertex count.
 *  @param edges Directed (u, v, finite weight) edges (may be NULL when @p m is 0).
 *  @param m Number of edges.
 *  @param source Source id in [0, n).
 *  @param out Receives the result; release with datamunge_algorithms_LongestPathResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DAG longest paths: invalid edge", "...: source
 *          out of range", "...: graph contains a cycle"); DATAMUNGE_OVERFLOW ("DAG longest paths:
 *          nonfinite reachable candidate"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dag_longest_paths(size_t n,
                                                                       const datamunge_algorithms_WeightedEdge* edges,
                                                                       size_t m, size_t source,
                                                                       datamunge_algorithms_LongestPathResult* out);

/** @brief As datamunge_algorithms_dag_longest_paths(), recording the whole execution.
 *  @param n Vertex count.
 *  @param edges Directed edges.
 *  @param m Number of edges.
 *  @param source Source id.
 *  @param max_vertices Vertex cap (0 disables).
 *  @param max_edges Edge cap (0 disables).
 *  @param out Receives the trace; release with datamunge_algorithms_DagLongestPathTrace_free().
 *  @return As the plain call; DATAMUNGE_LENGTH_ERROR ("DAG longest paths: complete input cap
 *          exceeded"); DATAMUNGE_OVERFLOW ("DAG longest paths: work overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dag_longest_paths_trace(
    size_t n, const datamunge_algorithms_WeightedEdge* edges, size_t m, size_t source, size_t max_vertices,
    size_t max_edges, datamunge_algorithms_DagLongestPathTrace* out);

/** @brief Recovers and checks the chosen path to @p target from trace parts (which may come from
 *         a caller-built record of any shape).
 *  @param source Trace source.
 *  @param edges Trace edges.
 *  @param m Number of edges.
 *  @param distance Distances; their count n defines the vertex range.
 *  @param n Number of distances.
 *  @param predecessor Predecessor vertices.
 *  @param predecessor_count Their count (must be n).
 *  @param predecessor_edge Predecessor edges.
 *  @param predecessor_edge_count Their count (must be n).
 *  @param target Target vertex.
 *  @param out Receives the path; release with datamunge_algorithms_DagPath_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("DAG path: target out of range");
 *          DATAMUNGE_INVALID_ARGUMENT ("DAG path: malformed result/source", "...: inconsistent
 *          unreachable markers", "...: nonfinite reachable distance", "...: predecessor cycle",
 *          "...: missing predecessor edge", "...: inconsistent predecessor edge", "...: inconsistent
 *          distance recurrence"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dag_longest_path_to(
    size_t source, const datamunge_algorithms_WeightedEdge* edges, size_t m, const double* distance, size_t n,
    const size_t* predecessor, size_t predecessor_count, const size_t* predecessor_edge,
    size_t predecessor_edge_count, size_t target, datamunge_algorithms_DagPath* out);

/** @brief Edges u -> u+d for 1 <= d <= width, by increasing u then d.
 *  @param n Vertex count.
 *  @param width Maximum forward difference (clamped to n-1).
 *  @param weight Common finite weight.
 *  @param max_edges Output cap (0 disables).
 *  @param out Receives library-allocated edges (NULL when none); release with datamunge_free().
 *  @param count Receives the number of edges.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DAG band: nonfinite weight");
 *          DATAMUNGE_LENGTH_ERROR ("DAG band: count overflow", "DAG band: count sum overflow",
 *          "DAG band: complete edge cap exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dag_forward_band_edges(size_t n, size_t width, double weight,
                                                                            size_t max_edges,
                                                                            datamunge_algorithms_WeightedEdge** out,
                                                                            size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DAG_LONGEST_PATH_H */
