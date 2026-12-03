/** @file informed_search.h
 *  @brief Directed single- and multi-goal A* search with reopening, with optional expansion
 *         snapshots.
 *
 *  C++: datamunge/algorithms/informed_search.hpp wraps this API (a_star_search, b_star_search,
 *  b_star_search_trace).
 *
 *  Reference: Hart, Nilsson and Raphael (1968), A Formal Basis for the Heuristic Determination
 *  of Minimum Cost Paths, doi:10.1109/TSSC.1968.300136.
 */
#ifndef DATAMUNGE_ALGORITHMS_INFORMED_SEARCH_H
#define DATAMUNGE_ALGORITHMS_INFORMED_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A directed weighted edge u -> v. */
typedef struct datamunge_algorithms_InformedSearchEdge {
  size_t u;      /**< Source vertex. */
  size_t v;      /**< Destination vertex. */
  double weight; /**< Finite nonnegative weight. */
} datamunge_algorithms_InformedSearchEdge;

/** @brief Search answer. Release with datamunge_algorithms_InformedSearchResult_free(). */
typedef struct datamunge_algorithms_InformedSearchResult {
  double cost;      /**< Total weight of the found path; zero when none was found. */
  size_t* path;     /**< Vertices from start through the reached goal (NULL when empty). */
  size_t path_size; /**< Path length. */
  size_t expanded;  /**< Non-stale queue entries expanded, including the goal. */
  int found;        /**< Nonzero when a goal was reached. */
} datamunge_algorithms_InformedSearchResult;

/** @brief One non-stale queue removal, recorded before its outgoing edges are relaxed. */
typedef struct datamunge_algorithms_InformedSearchExpansion {
  size_t vertex;    /**< Removed vertex. */
  double path_cost; /**< Best known cost g at removal. */
  double priority;  /**< Queue key g + h at removal. */
  size_t queued;    /**< Remaining queue entries, including stale ones. */
} datamunge_algorithms_InformedSearchExpansion;

/** @brief Search answer plus its expansions. Release with
 *         datamunge_algorithms_InformedSearchTrace_free(). */
typedef struct datamunge_algorithms_InformedSearchTrace {
  datamunge_algorithms_InformedSearchResult result;         /**< Same answer as the unrecorded search. */
  datamunge_algorithms_InformedSearchExpansion* expansions; /**< Non-stale removals in order. */
  size_t expansion_count;                                    /**< Number of expansions. */
} datamunge_algorithms_InformedSearchTrace;

/** @brief Single-goal reopening A*; see datamunge_algorithms_b_star_search().
 *  @param n Vertex count.
 *  @param edges Directed edges.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goal Goal vertex.
 *  @param heuristic Finite per-vertex estimates.
 *  @param heuristic_size Length of @p heuristic (must be n).
 *  @param out Receives the result (zeroed first).
 *  @return As datamunge_algorithms_b_star_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_a_star_search(
    size_t n, const datamunge_algorithms_InformedSearchEdge* edges, size_t edge_count, size_t start, size_t goal,
    const double* heuristic, size_t heuristic_size, datamunge_algorithms_InformedSearchResult* out);

/** @brief Multi-goal reopening A* ordered by (g + h, vertex, g); equal-cost relaxations keep the
 *         first parent.
 *  @param n Vertex count.
 *  @param edges Directed edges.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goals Goal vertices (duplicates allowed).
 *  @param goal_count Number of goals (positive).
 *  @param bound Finite per-vertex lower bounds on the cost to the nearest goal.
 *  @param bound_size Length of @p bound (must be n).
 *  @param out Receives the result (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("informed search: no goals", "informed search: invalid
 *          goal", "informed search: invalid input dimensions or start", "informed search:
 *          nonfinite heuristic", "informed search: invalid edge"); DATAMUNGE_OVERFLOW
 *          ("informed search: path cost overflow", "informed search: priority overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_b_star_search(
    size_t n, const datamunge_algorithms_InformedSearchEdge* edges, size_t edge_count, size_t start,
    const size_t* goals, size_t goal_count, const double* bound, size_t bound_size,
    datamunge_algorithms_InformedSearchResult* out);

/** @brief datamunge_algorithms_b_star_search() recording every non-stale expansion.
 *  @param n Vertex count.
 *  @param edges Directed edges.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param goals Goal vertices.
 *  @param goal_count Number of goals.
 *  @param bound Per-vertex lower bounds.
 *  @param bound_size Length of @p bound.
 *  @param out Receives the trace (zeroed first).
 *  @return As datamunge_algorithms_b_star_search(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_b_star_search_trace(
    size_t n, const datamunge_algorithms_InformedSearchEdge* edges, size_t edge_count, size_t start,
    const size_t* goals, size_t goal_count, const double* bound, size_t bound_size,
    datamunge_algorithms_InformedSearchTrace* out);

/** @brief Releases a result's path (accepts NULL) and zeroes it.
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_InformedSearchResult_free(datamunge_algorithms_InformedSearchResult* result);

/** @brief Releases a trace's arrays (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_InformedSearchTrace_free(datamunge_algorithms_InformedSearchTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_INFORMED_SEARCH_H */
