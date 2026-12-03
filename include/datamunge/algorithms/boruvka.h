/** @file boruvka.h
 *  @brief Deterministic Boruvka minimum spanning forest with optional phase records.
 *
 *  Each phase scans every edge in input order and keeps, per union-find root, the first
 *  strictly lightest outgoing edge; roots are then processed in increasing order and their
 *  choices joined (union by rank, first root kept on ties). The total is accumulated in long
 *  double.
 *
 *  C++: datamunge/algorithms/boruvka.hpp wraps this API.
 *
 *  Reference: Boruvka (1926), O jistem problemu minimalnim; Nesetril, Milkova and Nesetrilova
 *  (2001), Otakar Boruvka on minimum spanning tree problem, Discrete Math. 233.
 */
#ifndef DATAMUNGE_ALGORITHMS_BORUVKA_H
#define DATAMUNGE_ALGORITHMS_BORUVKA_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One component's cheapest outgoing choice. */
typedef struct datamunge_algorithms_BoruvkaChoice {
  size_t component_label; /**< Minimum vertex of the selecting component. */
  size_t edge_index;      /**< Original edge index. */
} datamunge_algorithms_BoruvkaChoice;

/** @brief One phase. */
typedef struct datamunge_algorithms_BoruvkaPhase {
  size_t* component_labels;                    /**< Minimum-vertex label per vertex before the scan (vertex_count entries). */
  datamunge_algorithms_BoruvkaChoice* choices; /**< Choices in root order. */
  size_t choice_count;                         /**< Number of choices. */
  size_t* accepted_edge_indices;               /**< Edges joined, in order. */
  size_t accepted_count;                       /**< Number of accepted edges. */
  size_t components_before;                    /**< Components before the phase. */
  size_t components_after;                     /**< Components after the phase. */
  size_t edges_scanned;                        /**< Edges inspected. */
} datamunge_algorithms_BoruvkaPhase;

/** @brief Forest, counts and phases. Release with datamunge_algorithms_BoruvkaTrace_free(). */
typedef struct datamunge_algorithms_BoruvkaTrace {
  datamunge_algorithms_MinimumSpanningTree forest; /**< Forest (library-allocated edges). */
  size_t vertex_count;                             /**< Vertex count. */
  size_t component_count;                          /**< Final components. */
  size_t edge_scans;                               /**< Sum of phase edge inspections. */
  datamunge_algorithms_BoruvkaPhase* phases;       /**< Phases (NULL when not recorded or none). */
  size_t phase_count;                              /**< Number of phases. */
} datamunge_algorithms_BoruvkaTrace;

/** @brief Releases everything @p t owns and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BoruvkaTrace_free(datamunge_algorithms_BoruvkaTrace* t);

/** @brief Runs Boruvka.
 *  @param n Vertex count.
 *  @param edges Undirected edges; may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param record Nonzero to record phases.
 *  @param out Receives the trace; release with datamunge_algorithms_BoruvkaTrace_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT "boruvka: invalid edge"; DATAMUNGE_OVERFLOW when
 *          the total exceeds the finite double range; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_boruvka_trace(size_t n,
                                                                    const datamunge_algorithms_WeightedEdge* edges,
                                                                    size_t edge_count, int record,
                                                                    datamunge_algorithms_BoruvkaTrace* out);

/** @brief Path 0-1-...-(n-1) with edge (i-1, i) weighted 1 + trailing zeros of i.
 *  @param n Vertex count.
 *  @param out Receives max(n - 1, 0) library-allocated edges (NULL when none); release with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR "vector::reserve" when n - 1 edges exceed
 *          PTRDIFF_MAX bytes; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dyadic_path_edges(size_t n,
                                                                        datamunge_algorithms_WeightedEdge** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BORUVKA_H */
