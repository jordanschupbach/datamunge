/** @file topological_sort.h
 *  @brief Kahn's topological sort with a FIFO ready queue: emission order and positions, longest-
 *         path levels, initial and remaining indegrees (a nonzero remainder witnesses a cycle),
 *         work counters, an optional event record, and an order checker.
 *
 *  C++: datamunge/algorithms/topological_sort.hpp wraps this API (datamunge::algorithms::topological_sort_run,
 *  topological_sort_trace, topological_sort, is_topological_order).
 *
 *  Reference: A. B. Kahn (1962), Topological Sorting of Large Networks, Commun. ACM 5(11).
 */
#ifndef DATAMUNGE_ALGORITHMS_TOPOLOGICAL_SORT_H
#define DATAMUNGE_ALGORITHMS_TOPOLOGICAL_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A directed edge from -> to. */
typedef struct datamunge_algorithms_TopologicalEdge {
  size_t from; /**< Tail. */
  size_t to;   /**< Head. */
} datamunge_algorithms_TopologicalEdge;

/** @brief Geometry and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_TopologicalOptions {
  size_t max_vertices; /**< Vertices (default 1000000). */
  size_t max_edges;    /**< Edge entries (default 20000000). */
  size_t max_records;  /**< Captured events (default 1000000). */
} datamunge_algorithms_TopologicalOptions;

/** @brief One event. */
typedef struct datamunge_algorithms_TopologicalStep {
  const char* action;   /**< Static "source", "emit", "edge" or "cycle". */
  size_t vertex;        /**< Source/emitted/edge-tail vertex; n for cycle. */
  size_t other;         /**< Edge head; n when unused. */
  size_t degree_before; /**< Head indegree before the decrement (0 otherwise). */
  size_t degree_after;  /**< Head indegree after the decrement (0 otherwise). */
  size_t ready;         /**< Queue size after the event. */
  size_t emitted;       /**< Emitted vertices after the event. */
} datamunge_algorithms_TopologicalStep;

/** @brief Order, per-vertex state, counters and history. Release with datamunge_algorithms_TopologicalRun_free(). */
typedef struct datamunge_algorithms_TopologicalRun {
  bool is_dag;                 /**< Every vertex was emitted. */
  size_t* emitted;             /**< FIFO emission order (the order when is_dag). */
  size_t emitted_count;        /**< Number emitted. */
  size_t* positions;           /**< Emission position per vertex, n if never emitted. */
  size_t* levels;              /**< Longest-path level lower bound per vertex. */
  size_t* initial_indegree;    /**< Incoming edges per vertex. */
  size_t* remaining_indegree;  /**< Indegrees after the queue empties. */
  size_t n;                    /**< Vertices. */
  size_t edge_visits;          /**< Decrements executed. */
  size_t enqueues;             /**< Queue pushes. */
  datamunge_algorithms_TopologicalStep* steps; /**< Events (trace only). */
  size_t step_count;           /**< Number of events. */
} datamunge_algorithms_TopologicalRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_TopologicalOptions datamunge_algorithms_TopologicalOptions_default(void);

/** @brief Sorts the graph on @p n vertices; a cycle is reported through is_dag, not as an error.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("topological endpoint"); DATAMUNGE_LENGTH_ERROR
 *          ("topological complete geometry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_topological_sort_run(
    size_t n, const datamunge_algorithms_TopologicalEdge* edges, size_t edge_count,
    const datamunge_algorithms_TopologicalOptions* options, datamunge_algorithms_TopologicalRun* out);

/** @brief As datamunge_algorithms_topological_sort_run(), also recording every event
 *         (additional DATAMUNGE_LENGTH_ERROR "topological history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_topological_sort_trace(
    size_t n, const datamunge_algorithms_TopologicalEdge* edges, size_t edge_count,
    const datamunge_algorithms_TopologicalOptions* options, datamunge_algorithms_TopologicalRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_TopologicalRun_free(datamunge_algorithms_TopologicalRun* run);

/** @brief Whether @p order (order_size entries) is a permutation of 0..n-1 placing every edge's
 *         tail strictly before its head (out-of-range edges give false).
 *  @param out Receives the answer.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_is_topological_order(
    size_t n, const datamunge_algorithms_TopologicalEdge* edges, size_t edge_count, const size_t* order,
    size_t order_size, bool* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TOPOLOGICAL_SORT_H */
