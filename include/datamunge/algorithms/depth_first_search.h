/** @file depth_first_search.h
 *  @brief Directed global-marking depth-first search with explicit continuation frames and
 *         optional chronological transition traces.
 *
 *  Vertices are 0..n-1 and arcs are interleaved directed (u, v) pairs; adjacency keeps input
 *  order with loops and duplicates, and edge ids are input positions. Vertices are marked
 *  when entered (recursive DFS order), a goal search stops when the goal is entered, before
 *  its adjacency is scanned, and the path is the active frame stack. Terminals and endpoints
 *  are validated before anything is allocated.
 *
 *  C++: datamunge/algorithms/depth_first_search.hpp wraps this API.
 *
 *  Reference: R. Tarjan (1972), Depth-First Search and Linear Graph Algorithms, SIAM Journal
 *  on Computing 1(2), 146-160.
 */
#ifndef DATAMUNGE_ALGORITHMS_DEPTH_FIRST_SEARCH_H
#define DATAMUNGE_ALGORITHMS_DEPTH_FIRST_SEARCH_H

#include <datamunge/algorithms/basic_path_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Vertex state at stopping time. */
typedef enum datamunge_algorithms_DepthFirstState {
  DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN = 0,  /**< Never entered. */
  DATAMUNGE_ALGORITHMS_DEPTH_FIRST_ACTIVE = 1,  /**< Entered and still on the frame path. */
  DATAMUNGE_ALGORITHMS_DEPTH_FIRST_FINISHED = 2 /**< All outgoing entries exhausted. */
} datamunge_algorithms_DepthFirstState;

/** @brief Kind of a recorded transition. */
typedef enum datamunge_algorithms_DepthFirstEventKind {
  DATAMUNGE_ALGORITHMS_DEPTH_FIRST_DISCOVER = 0, /**< An unseen vertex was marked and pushed. */
  DATAMUNGE_ALGORITHMS_DEPTH_FIRST_EXAMINE = 1,  /**< One adjacency entry was inspected. */
  DATAMUNGE_ALGORITHMS_DEPTH_FIRST_FINISH = 2,   /**< An exhausted frame was popped. */
  DATAMUNGE_ALGORITHMS_DEPTH_FIRST_GOAL = 3      /**< The entered target stopped the search. */
} datamunge_algorithms_DepthFirstEventKind;

/** @brief Traced-call ceilings (zero disables each); the C++ defaults are 1e6, 1e6, 3e6. */
typedef struct datamunge_algorithms_DepthFirstOptions {
  size_t max_vertices; /**< Cap on n. */
  size_t max_edges;    /**< Cap on the arc count. */
  size_t max_events;   /**< Cap on retained events. */
} datamunge_algorithms_DepthFirstOptions;

/** @brief One recorded transition. */
typedef struct datamunge_algorithms_DepthFirstEvent {
  datamunge_algorithms_DepthFirstEventKind kind; /**< Transition kind. */
  size_t vertex;                                 /**< Source/current vertex. */
  size_t neighbor;                               /**< Examined target, or n when unused. */
  size_t edge_index;                             /**< Examined/incoming edge id, or m when unused. */
  size_t depth;                                  /**< Current vertex's tree depth. */
  size_t stack_size;                             /**< Active-frame count at the event. */
  datamunge_algorithms_DepthFirstState neighbor_state; /**< Target state before an examine. */
} datamunge_algorithms_DepthFirstEvent;

/** @brief Actual work counts. */
typedef struct datamunge_algorithms_DepthFirstWork {
  size_t discovered;     /**< Distinct entries, including a reached goal. */
  size_t finished;       /**< Frames exhausted and popped. */
  size_t edges_examined; /**< Adjacency entries inspected. */
  size_t unseen_edges;   /**< Scans to an unseen target. */
  size_t active_edges;   /**< Scans to a target on the active path. */
  size_t finished_edges; /**< Scans to a finished target. */
  size_t max_stack_size; /**< Maximum active-frame count. */
} datamunge_algorithms_DepthFirstWork;

/** @brief Library-owned DFS trace. Per-vertex arrays have length n. Release with
 *         datamunge_algorithms_DepthFirstTrace_free(). */
typedef struct datamunge_algorithms_DepthFirstTrace {
  datamunge_algorithms_BasicPathResult result; /**< First path and distinct entry count. */
  size_t n;                                    /**< Vertex count (parent/depth sentinel). */
  size_t start;                                /**< Source. */
  size_t goal;                                 /**< Goal, or n for a full traversal. */
  bool goal_requested;                         /**< Whether the search could stop at a target. */
  size_t* edges;                               /**< Copy of the interleaved input arcs. */
  size_t edge_count;                           /**< Number of arcs (m). */
  size_t* preorder;                            /**< First-entry order. */
  size_t preorder_size;                        /**< Number of preorder entries. */
  size_t* postorder;                           /**< Finish order. */
  size_t postorder_size;                       /**< Number of postorder entries. */
  size_t* parent;                              /**< Discovery parent, n for root/unseen. */
  size_t* parent_edge;                         /**< Incoming edge id, m for root/unseen. */
  size_t* depth;                               /**< Tree depth, n for unseen. */
  size_t* discovered_at;                       /**< Discovery ticks, 2n for unseen. */
  size_t* finished_at;                         /**< Finish ticks, 2n for active/unseen. */
  datamunge_algorithms_DepthFirstState* state; /**< State at stopping time. */
  datamunge_algorithms_DepthFirstEvent* events; /**< Chronological transitions. */
  size_t event_count;                          /**< Number of events. */
  datamunge_algorithms_DepthFirstWork work;    /**< Work counts. */
} datamunge_algorithms_DepthFirstTrace;

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DepthFirstTrace_free(datamunge_algorithms_DepthFirstTrace* t);

/** @brief First start-to-goal path found by directed DFS.
 *  @param n Vertex count.
 *  @param edges Interleaved directed (u, v) arcs (may be NULL when edge_count is 0).
 *  @param edge_count Number of arcs.
 *  @param start Source.
 *  @param goal Target.
 *  @param out Receives the active-stack path, the distinct entry count and found.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DFS terminal outside graph", "DFS
 *          endpoint outside graph"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_depth_first_search(size_t n, const size_t* edges,
                                                                         size_t edge_count, size_t start, size_t goal,
                                                                         datamunge_algorithms_BasicPathResult* out);

/** @brief The goal search with full per-vertex metadata and transitions.
 *  @param n Vertex count.
 *  @param edges Interleaved directed arcs.
 *  @param edge_count Number of arcs.
 *  @param start Source.
 *  @param goal Target.
 *  @param options Ceilings.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_depth_first_search(), plus DATAMUNGE_LENGTH_ERROR ("DFS
 *          complete graph cap exceeded", "DFS timestamp sentinel overflow", "DFS actual event
 *          cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_depth_first_search_trace(
    size_t n, const size_t* edges, size_t edge_count, size_t start, size_t goal,
    datamunge_algorithms_DepthFirstOptions options, datamunge_algorithms_DepthFirstTrace* out);

/** @brief Exhausts the source's reachable component (no goal).
 *  @param n Vertex count.
 *  @param edges Interleaved directed arcs.
 *  @param edge_count Number of arcs.
 *  @param start Source.
 *  @param options Ceilings.
 *  @param out Receives the trace (goal = n, found false).
 *  @return As datamunge_algorithms_depth_first_search_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_depth_first_traversal(
    size_t n, const size_t* edges, size_t edge_count, size_t start, datamunge_algorithms_DepthFirstOptions options,
    datamunge_algorithms_DepthFirstTrace* out);

/** @brief Directed rooted-tree arcs ((i-1)/branching, i) for i = 1..n-1.
 *  @param n Vertex count.
 *  @param branching Positive children per parent.
 *  @param max_edges Cap on the arc count (zero disables).
 *  @param out_edges Receives interleaved pairs (NULL when empty); release with datamunge_free().
 *  @param out_count Receives the arc count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rooted tree branching must be
 *          positive"); DATAMUNGE_LENGTH_ERROR ("rooted tree complete edge cap exceeded",
 *          "vector::reserve"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rooted_tree_edges(size_t n, size_t branching, size_t max_edges,
                                                                        size_t** out_edges, size_t* out_count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DEPTH_FIRST_SEARCH_H */
