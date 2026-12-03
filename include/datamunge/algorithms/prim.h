/** @file prim.h
 *  @brief Lazy-heap Prim minimum spanning tree of the start vertex's component, with selected-work
 *         caps and an optional frontier event trace.
 *
 *  Undirected edges are expanded into both adjacency lists in input order; heap entries are
 *  ordered by (weight, source, target).
 *
 *  C++: datamunge/algorithms/prim.hpp wraps this API.
 *
 *  Reference: Prim (1957), Shortest connection networks and some generalizations, BSTJ 36(6).
 */
#ifndef DATAMUNGE_ALGORITHMS_PRIM_H
#define DATAMUNGE_ALGORITHMS_PRIM_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work and history caps (zero disables each). */
typedef struct datamunge_algorithms_PrimOptions {
  size_t max_operations;    /**< Adjacency inspections plus heap pushes/pops (C++ default 10000000). */
  size_t max_trace_records; /**< Retained events (C++ default 1000000). */
} datamunge_algorithms_PrimOptions;

/** @brief One heap push or pop. */
typedef struct datamunge_algorithms_PrimEvent {
  bool push;             /**< True for a push, false for a pop. */
  size_t from;           /**< In-tree endpoint at insertion. */
  size_t to;             /**< Candidate target. */
  double weight;         /**< Edge weight. */
  size_t frontier_after; /**< Heap size after the event. */
  bool accepted;         /**< Popped edge was emitted. */
  size_t reached_after;  /**< Joined vertices after the event. */
} datamunge_algorithms_PrimEvent;

/** @brief Tree and work. Release with datamunge_algorithms_PrimRun_free(). */
typedef struct datamunge_algorithms_PrimRun {
  datamunge_algorithms_MinimumSpanningTree tree; /**< Emitted tree (library-allocated edges). */
  size_t reached;                                /**< Joined vertices, including start. */
  size_t pushes;                                 /**< Heap insertions. */
  size_t pops;                                   /**< Heap removals. */
  size_t stale;                                  /**< Removals whose target was joined. */
  size_t adjacency_entries;                      /**< Adjacency entries inspected. */
  size_t operations;                             /**< pushes + pops + adjacency_entries. */
} datamunge_algorithms_PrimRun;

/** @brief Run, start and events. Release with datamunge_algorithms_PrimTrace_free(). */
typedef struct datamunge_algorithms_PrimTrace {
  datamunge_algorithms_PrimRun run;      /**< Tree and work. */
  size_t start;                          /**< Start vertex. */
  datamunge_algorithms_PrimEvent* events; /**< Library-allocated events. */
  size_t event_count;                    /**< Number of events. */
} datamunge_algorithms_PrimTrace;

/** @brief Releases @p r's tree edges and zeroes it (NULL is allowed).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_PrimRun_free(datamunge_algorithms_PrimRun* r);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PrimTrace_free(datamunge_algorithms_PrimTrace* t);

/** @brief Runs Prim from @p start.
 *  @param n Vertex count.
 *  @param edges Undirected edges; may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param options Caps (max_trace_records ignored).
 *  @param out Receives the run; release with datamunge_algorithms_PrimRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT "prim start out of range" / "prim invalid edge";
 *          DATAMUNGE_LENGTH_ERROR "prim selected work cap"; DATAMUNGE_OVERFLOW "prim total overflow";
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prim_run(size_t n, const datamunge_algorithms_WeightedEdge* edges,
                                                               size_t edge_count, size_t start,
                                                               datamunge_algorithms_PrimOptions options,
                                                               datamunge_algorithms_PrimRun* out);

/** @brief As datamunge_algorithms_prim_run(), recording every push and pop.
 *  @param n Vertex count.
 *  @param edges Undirected edges.
 *  @param edge_count Number of edges.
 *  @param start Start vertex.
 *  @param options Caps.
 *  @param out Receives the trace; release with datamunge_algorithms_PrimTrace_free().
 *  @return As the run; DATAMUNGE_LENGTH_ERROR "prim history cap". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_prim_trace(size_t n,
                                                                 const datamunge_algorithms_WeightedEdge* edges,
                                                                 size_t edge_count, size_t start,
                                                                 datamunge_algorithms_PrimOptions options,
                                                                 datamunge_algorithms_PrimTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PRIM_H */
