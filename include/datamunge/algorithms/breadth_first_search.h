/** @file breadth_first_search.h
 *  @brief FIFO shortest-hop graph search with optional queue/discovery traces.
 *
 *  Vertices are 0..n-1 and edges are interleaved (u, v) pairs. Adjacency lists keep input
 *  edge order (an undirected edge adds v to u's list, then u to v's list), vertices are marked
 *  when enqueued, and a single-goal search stops when the goal is dequeued, before expanding
 *  it. All terminals and endpoints are validated before anything is allocated.
 *
 *  C++: datamunge/algorithms/breadth_first_search.hpp wraps this API.
 *
 *  Reference: C. Y. Lee (1961), An Algorithm for Path Connections and Its Applications,
 *  IRE Transactions on Electronic Computers EC-10(3), 346-365.
 */
#ifndef DATAMUNGE_ALGORITHMS_BREADTH_FIRST_SEARCH_H
#define DATAMUNGE_ALGORITHMS_BREADTH_FIRST_SEARCH_H

#include <datamunge/algorithms/unweighted_search_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One dequeue and the discoveries made while expanding it. Variable-length parts live
 *         in the owning trace's pooled arrays. */
typedef struct datamunge_algorithms_BreadthFirstStep {
  size_t vertex;            /**< Vertex removed from the FIFO front. */
  size_t depth;             /**< Minimum number of edges from the start to vertex. */
  size_t queue_size_before; /**< Active queue length immediately before this removal. */
  size_t queue_size_after;  /**< Active queue length after the removal and any new enqueues. */
  size_t queue_offset;      /**< Start of the queue_size_before snapshot entries in the trace's
                                 queue_values (meaningful only when queues_recorded). */
  size_t discovered_offset; /**< Start of this step's discoveries in the trace's discovered_values. */
  size_t discovered_size;   /**< Number of vertices newly discovered by this expansion. */
  size_t edges_examined;    /**< Adjacency entries inspected by this expansion. */
  bool reached_goal;        /**< This dequeue is the goal, so no successors were inspected. */
} datamunge_algorithms_BreadthFirstStep;

/** @brief Library-owned BFS result, discovered state and chronological queue events. Release
 *         with datamunge_algorithms_BreadthFirstTrace_free(). */
typedef struct datamunge_algorithms_BreadthFirstTrace {
  datamunge_algorithms_UnweightedSearchResult result; /**< Path, dequeue order and success flag. */
  size_t vertex_count;       /**< n: the length of distance/predecessor and their sentinel. */
  size_t* distance;          /**< Minimum-hop distances; n for undiscovered vertices. */
  size_t* predecessor;       /**< First-discovery parent; n for start/undiscovered vertices. */
  datamunge_algorithms_BreadthFirstStep* steps; /**< Dequeue records in order. */
  size_t step_count;         /**< Number of steps. */
  size_t* discovered_values; /**< Pooled discovered vertices of all steps, in order. */
  size_t discovered_values_size; /**< Number of pooled discovered vertices. */
  size_t* queue_values;      /**< Pooled pre-removal FIFO snapshots (empty unless queues_recorded). */
  size_t queue_values_size;  /**< Number of pooled snapshot entries. */
  size_t* layer_counts;      /**< Number discovered at each distance. */
  size_t layer_count;        /**< Number of layers. */
  size_t vertices_enqueued;  /**< Distinct vertices ever enqueued, including the start. */
  size_t max_queue_size;     /**< Maximum active FIFO length. */
  size_t edges_examined;     /**< Sum of actual adjacency inspections. */
  size_t adjacency_entries;  /**< Stored adjacency entries: E directed, 2E undirected. */
  bool directed;             /**< Whether edges were used only in their given orientation. */
  bool queues_recorded;      /**< Whether queue_values holds full FIFO snapshots. */
  bool goal_requested;       /**< True for a single-goal search, false for a full traversal. */
} datamunge_algorithms_BreadthFirstTrace;

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BreadthFirstTrace_free(datamunge_algorithms_BreadthFirstTrace* t);

/** @brief Minimum-edge start-to-goal path by FIFO breadth-first search.
 *  @param n Number of vertices.
 *  @param edges Interleaved (u, v) pairs (may be NULL when edge_count is 0).
 *  @param edge_count Number of edges.
 *  @param start Starting vertex.
 *  @param goal Target vertex.
 *  @param directed Whether each edge is used only as given.
 *  @param out Receives the path, the dequeue order (including the goal when reached) and found.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("breadth_first_search: terminal out of
 *          range", "breadth_first_search: endpoint out of range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_breadth_first_search(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, bool directed,
    datamunge_algorithms_UnweightedSearchResult* out);

/** @brief Single-goal BFS recording discoveries, predecessors, queue lengths and optionally
 *         full FIFO snapshots.
 *  @param n Number of vertices.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param start Starting vertex.
 *  @param goal Target vertex.
 *  @param directed Whether each edge is used only as given.
 *  @param capture_queue Whether to copy the active queue before each dequeue.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_breadth_first_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_breadth_first_search_trace(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal, bool directed, bool capture_queue,
    datamunge_algorithms_BreadthFirstTrace* out);

/** @brief Traverses every vertex reachable from start (no goal) with the same recording.
 *  @param n Number of vertices.
 *  @param edges Interleaved (u, v) pairs.
 *  @param edge_count Number of edges.
 *  @param start Starting vertex.
 *  @param directed Whether each edge is used only as given.
 *  @param capture_queue Whether to copy the active queue before each dequeue.
 *  @param out Receives the trace (empty path, found = false, goal_requested = false).
 *  @return As datamunge_algorithms_breadth_first_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_breadth_first_traversal(
    size_t n, const size_t* edges, size_t edge_count, size_t start, bool directed, bool capture_queue,
    datamunge_algorithms_BreadthFirstTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BREADTH_FIRST_SEARCH_H */
