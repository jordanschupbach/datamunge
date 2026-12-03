/** @file dijkstra.h
 *  @brief Dijkstra single-source shortest paths (lazy binary heap) with work counters and an
 *         optional bounded event trace.
 *
 *  Heap entries are ordered by (distance, vertex); a strictly better candidate pushes a new entry
 *  and stale entries are skipped on removal.
 *
 *  C++: datamunge/algorithms/dijkstra.hpp wraps this API.
 *
 *  Reference: Dijkstra (1959), A note on two problems in connexion with graphs, Numer. Math. 1.
 */
#ifndef DATAMUNGE_ALGORITHMS_DIJKSTRA_H
#define DATAMUNGE_ALGORITHMS_DIJKSTRA_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/algorithms/path_common.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Distances and predecessors. Release with datamunge_algorithms_ShortestPathResult_free(). */
typedef struct datamunge_algorithms_ShortestPathResult {
  size_t n;            /**< Vertex count. */
  double* distance;    /**< Distances (infinity when unreachable). */
  size_t* predecessor; /**< Parents (DATAMUNGE_ALGORITHMS_NO_PREDECESSOR for source/unreachable). */
} datamunge_algorithms_ShortestPathResult;

/** @brief Actual traversal counters. */
typedef struct datamunge_algorithms_DijkstraWork {
  size_t input_edges;            /**< Input arcs. */
  size_t edges_examined;         /**< Arcs visited from settled tails. */
  size_t successful_relaxations; /**< Strict distance decreases. */
  size_t heap_pushes;            /**< Pushes including the source entry. */
  size_t heap_pops;              /**< All removals. */
  size_t stale_pops;             /**< Removed keys greater than the live distance. */
  size_t settled_vertices;       /**< Fresh removals. */
  size_t max_heap_size;          /**< Peak live entries. */
} datamunge_algorithms_DijkstraWork;

/** @brief One heap removal. */
typedef struct datamunge_algorithms_DijkstraPop {
  size_t vertex;           /**< Removed vertex. */
  double key;              /**< Stored tentative distance. */
  double live_distance;    /**< Current best distance at removal. */
  bool stale;              /**< key > live_distance. */
  size_t heap_before;      /**< Entries before removal. */
  size_t heap_after;       /**< Entries after the expansion. */
  size_t relaxation_begin; /**< First associated relaxation record. */
  size_t relaxation_count; /**< Number of associated relaxation records. */
} datamunge_algorithms_DijkstraPop;

/** @brief One outgoing-arc inspection. */
typedef struct datamunge_algorithms_DijkstraRelaxation {
  size_t edge_index;         /**< Index into the input edges. */
  size_t from;               /**< Settled tail. */
  size_t to;                 /**< Destination. */
  double weight;             /**< Arc weight. */
  double from_distance;      /**< Tail distance. */
  double distance_before;    /**< Destination distance before. */
  double candidate;          /**< from_distance + weight. */
  size_t predecessor_before; /**< Previous parent. */
  bool improved;             /**< candidate < distance_before. */
  size_t heap_after;         /**< Heap size after the inspection. */
} datamunge_algorithms_DijkstraRelaxation;

/** @brief Result, work and histories. Release with datamunge_algorithms_DijkstraTrace_free(). */
typedef struct datamunge_algorithms_DijkstraTrace {
  size_t source;                                       /**< Source. */
  datamunge_algorithms_ShortestPathResult result;      /**< Distances and parents. */
  datamunge_algorithms_DijkstraWork work;              /**< Counters. */
  size_t* predecessor_edge;                            /**< Chosen arc per vertex (result.n entries). */
  size_t* settled_order;                               /**< Fresh-pop vertices. */
  size_t settled_count;                                /**< Length of settled_order. */
  datamunge_algorithms_DijkstraPop* pops;              /**< All removals. */
  size_t pop_count;                                    /**< Number of removals. */
  datamunge_algorithms_DijkstraRelaxation* relaxations; /**< All inspections. */
  size_t relaxation_count;                             /**< Number of inspections. */
} datamunge_algorithms_DijkstraTrace;

/** @brief Releases @p r's arrays and zeroes it (NULL is allowed).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_ShortestPathResult_free(datamunge_algorithms_ShortestPathResult* r);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DijkstraTrace_free(datamunge_algorithms_DijkstraTrace* t);

/** @brief Shortest paths from @p source over nonnegative finite weights.
 *  @param n Vertex count.
 *  @param edges Directed arcs; may be NULL when edge_count is 0.
 *  @param edge_count Number of arcs.
 *  @param source Source vertex.
 *  @param out Receives the result; release with datamunge_algorithms_ShortestPathResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an out-of-range source/endpoint or a
 *          nonfinite/negative weight; DATAMUNGE_OVERFLOW for a nonfinite route sum;
 *          DATAMUNGE_LENGTH_ERROR on counter or size limits; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dijkstra(size_t n, const datamunge_algorithms_WeightedEdge* edges,
                                                               size_t edge_count, size_t source,
                                                               datamunge_algorithms_ShortestPathResult* out);

/** @brief As datamunge_algorithms_dijkstra(), recording pops and relaxations.
 *  @param n Vertex count.
 *  @param edges Directed arcs.
 *  @param edge_count Number of arcs.
 *  @param source Source vertex.
 *  @param max_events Cap on pops + relaxations, admitted before each; zero disables it.
 *  @param out Receives the trace; release with datamunge_algorithms_DijkstraTrace_free().
 *  @return As datamunge_algorithms_dijkstra(); DATAMUNGE_LENGTH_ERROR "dijkstra: actual-event cap exceeded". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dijkstra_trace(size_t n,
                                                                     const datamunge_algorithms_WeightedEdge* edges,
                                                                     size_t edge_count, size_t source,
                                                                     size_t max_events,
                                                                     datamunge_algorithms_DijkstraTrace* out);

/** @brief Path from the source to @p target (empty when target >= n or unreachable).
 *  @param distance Distances (n entries).
 *  @param n Number of distances.
 *  @param predecessor Parents (predecessor_size entries).
 *  @param predecessor_size Number of parents (must equal n for a reachable target).
 *  @param target End vertex.
 *  @param path Receives the library-allocated path (NULL when empty); release with datamunge_free().
 *  @param path_size Receives its length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for mismatched sizes, an invalid parent or cycle,
 *          or an invalid visited distance; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dijkstra_reconstruct_path(const double* distance, size_t n,
                                                                                const size_t* predecessor,
                                                                                size_t predecessor_size, size_t target,
                                                                                size_t** path, size_t* path_size);

/** @brief @p count parallel arcs 0 -> 1 with weights count, count - 1, ..., 1 (a stale-pop workload).
 *  @param count Arc count (at most 2^53).
 *  @param max_edges Cap on count; zero disables it.
 *  @param out Receives the library-allocated arcs (NULL when count is 0); release with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR "dijkstra workload: complete edge/capacity limit";
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dijkstra_parallel_workload(
    size_t count, size_t max_edges, datamunge_algorithms_WeightedEdge** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DIJKSTRA_H */
