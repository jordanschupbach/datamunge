/** @file reverse_delete.h
 *  @brief Checked reverse-delete minimum forests with whole-graph connectivity decisions.
 *
 *  C++: datamunge/algorithms/reverse_delete.hpp wraps this API (reverse_delete_run(),
 *  reverse_delete_trace(), reverse_delete(), reverse_delete_cycle()).
 */
#ifndef DATAMUNGE_ALGORITHMS_REVERSE_DELETE_H
#define DATAMUNGE_ALGORITHMS_REVERSE_DELETE_H

#include <datamunge/algorithms/mst_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Input, scanned-edge and retained-mask policies; zero disables a cap. */
typedef struct datamunge_algorithms_ReverseDeleteOptions {
  size_t max_vertices;      /**< Complete vertex count (default 1000000). */
  size_t max_edges;         /**< Complete input edge count (default 1000000). */
  size_t max_edge_visits;   /**< Edge-slot inspections in connectivity passes (default 10000000). */
  size_t max_trace_entries; /**< Mask scalars plus one header per decision (default 1000000). */
} datamunge_algorithms_ReverseDeleteOptions;

/** @brief Returns the default policies (1000000, 1000000, 10000000, 1000000). */
DATAMUNGE_C_API datamunge_algorithms_ReverseDeleteOptions datamunge_algorithms_ReverseDeleteOptions_default(void);

/** @brief One temporary edge omission and its committed decision. */
typedef struct datamunge_algorithms_ReverseDeleteStep {
  size_t edge_index;         /**< Original caller edge id. */
  size_t components_without; /**< Whole-graph components with the tested edge omitted. */
  bool removed;              /**< Whether the edge was deleted. */
  char* kept;                /**< Post-decision mask in input order (edge_count entries, owned). */
} datamunge_algorithms_ReverseDeleteStep;

/** @brief Minimum forest and connectivity work. Release with datamunge_algorithms_ReverseDeleteRun_free(). */
typedef struct datamunge_algorithms_ReverseDeleteRun {
  datamunge_algorithms_MinimumSpanningTree forest; /**< Forest, original edge orientation. */
  size_t* order;              /**< Descending-weight original ids, ties by id (edge_count entries). */
  char* kept;                 /**< Final original-id mask (edge_count entries). */
  size_t edge_count;          /**< Number of input edges. */
  size_t initial_components;  /**< Original whole-graph component count. */
  size_t connectivity_passes; /**< Initial pass plus one per input edge. */
  size_t edge_visits;         /**< Inspected edge slots, including omitted/deleted slots. */
  size_t union_attempts;      /**< Retained, non-omitted union calls. */
  datamunge_algorithms_ReverseDeleteStep* steps; /**< Decision histories (trace only). */
  size_t step_count;                             /**< Number of steps. */
} datamunge_algorithms_ReverseDeleteRun;

/** @brief Runs the checked reverse-delete forest producer.
 *  @param n Number of vertices.  @param edges Undirected edges.  @param edge_count Their number.
 *  @param options Policies (NULL for the defaults).
 *  @param capture Nonzero to record a ReverseDeleteStep with its mask for every decision.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("reverse delete: input policy", "reverse delete:
 *          work policy", "reverse delete: history policy", "reverse delete: pass capacity",
 *          "reverse delete: union capacity"); DATAMUNGE_INVALID_ARGUMENT ("reverse delete: invalid
 *          edge"); DATAMUNGE_OVERFLOW ("reverse delete: total weight"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reverse_delete_run(
    size_t n, const datamunge_algorithms_WeightedEdge* edges, size_t edge_count,
    const datamunge_algorithms_ReverseDeleteOptions* options, int capture, datamunge_algorithms_ReverseDeleteRun* out);

/** @brief Releases everything @p run owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_ReverseDeleteRun_free(datamunge_algorithms_ReverseDeleteRun* run);

/** @brief Builds the weighted cycle 0-1-...-(n-1)-0 with weights 1..n.
 *  @param n Vertex count, 3..100000.
 *  @param out Receives n edges (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("reverse delete cycle: need three vertices");
 *          DATAMUNGE_LENGTH_ERROR ("reverse delete cycle: vertex policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reverse_delete_cycle(size_t n,
                                                                           datamunge_algorithms_WeightedEdge** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_REVERSE_DELETE_H */
