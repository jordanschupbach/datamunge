/** @file kruskal.h
 *  @brief Kruskal minimum spanning forest (stable weight order, path-halving union by rank) with
 *         work counters and an optional decision trace.
 *
 *  C++: datamunge/algorithms/kruskal.hpp wraps this API.
 *
 *  Reference: Kruskal (1956), On the shortest spanning subtree of a graph and the traveling
 *  salesman problem, Proc. AMS 7(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_KRUSKAL_H
#define DATAMUNGE_ALGORITHMS_KRUSKAL_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters. */
typedef struct datamunge_algorithms_KruskalWork {
  size_t input_edges;      /**< Input edges. */
  size_t scanned_edges;    /**< Sorted edges visited. */
  size_t accepted_edges;   /**< Successful merges. */
  size_t cycle_rejections; /**< Edges whose endpoints shared a root. */
  size_t find_calls;       /**< Root searches (two per scanned edge). */
} datamunge_algorithms_KruskalWork;

/** @brief Forest and work. Release with datamunge_algorithms_KruskalOutcome_free(). */
typedef struct datamunge_algorithms_KruskalOutcome {
  datamunge_algorithms_MinimumSpanningTree result; /**< Forest (library-allocated edges). */
  datamunge_algorithms_KruskalWork work;           /**< Counters. */
} datamunge_algorithms_KruskalOutcome;

/** @brief One merge decision. */
typedef struct datamunge_algorithms_KruskalStep {
  size_t input_index;      /**< Original edge index. */
  size_t root_u;           /**< First endpoint root. */
  size_t root_v;           /**< Second endpoint root. */
  bool accepted;           /**< Roots differed and merged. */
  size_t components_after; /**< Components after the decision. */
} datamunge_algorithms_KruskalStep;

/** @brief Input copy, steps and outcome. Release with datamunge_algorithms_KruskalTrace_free(). */
typedef struct datamunge_algorithms_KruskalTrace {
  datamunge_algorithms_WeightedEdge* input_edges; /**< Copy of the input. */
  size_t input_count;                             /**< Number of input edges. */
  datamunge_algorithms_KruskalStep* steps;        /**< Decisions. */
  size_t step_count;                              /**< Number of decisions. */
  datamunge_algorithms_KruskalOutcome outcome;    /**< Forest and work. */
  size_t captured_entries;                        /**< Input edges plus steps. */
} datamunge_algorithms_KruskalTrace;

/** @brief Releases @p o's forest edges and zeroes it (NULL is allowed).
 *  @param o The outcome. */
DATAMUNGE_C_API void datamunge_algorithms_KruskalOutcome_free(datamunge_algorithms_KruskalOutcome* o);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KruskalTrace_free(datamunge_algorithms_KruskalTrace* t);

/** @brief Runs Kruskal.
 *  @param n Vertex count.
 *  @param edges Undirected edges; may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param out Receives the outcome; release with datamunge_algorithms_KruskalOutcome_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid endpoints or nonfinite weights;
 *          DATAMUNGE_LENGTH_ERROR on size limits; DATAMUNGE_OVERFLOW for a nonfinite total;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kruskal_work(size_t n,
                                                                   const datamunge_algorithms_WeightedEdge* edges,
                                                                   size_t edge_count,
                                                                   datamunge_algorithms_KruskalOutcome* out);

/** @brief As datamunge_algorithms_kruskal_work(), recording the decisions.
 *  @param n Vertex count.
 *  @param edges Undirected edges.
 *  @param edge_count Number of edges.
 *  @param max_entries Cap on input edges plus steps (admitted before each); zero disables it.
 *  @param out Receives the trace; release with datamunge_algorithms_KruskalTrace_free().
 *  @return As the work call; DATAMUNGE_LENGTH_ERROR "kruskal capture limit exceeded". */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kruskal_trace(size_t n,
                                                                    const datamunge_algorithms_WeightedEdge* edges,
                                                                    size_t edge_count, size_t max_entries,
                                                                    datamunge_algorithms_KruskalTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KRUSKAL_H */
