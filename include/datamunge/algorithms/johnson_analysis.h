/** @file johnson_analysis.h
 *  @brief Johnson study fixtures (demo edges, negative-unit paths) and a diagram of one
 *         recorded reweight event.
 *
 *  C++: datamunge/algorithms/johnson_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_JOHNSON_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_JOHNSON_ANALYSIS_H

#include <datamunge/algorithms/johnson.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/diagram.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief The three demo edges 0->1 (1), 1->2 (-2), 0->2 (4) in input order.
 *  @param count Receives 3.
 *  @return The static edge list. */
DATAMUNGE_C_API const datamunge_algorithms_WeightedEdge* datamunge_algorithms_johnson_demo_edges(size_t* count);

/** @brief The directed path i -> i + 1 with weight -1 on @p n vertices (n - 1 edges, none for
 *         n <= 1), ascending or in reversed order.
 *  @param n Vertex count.
 *  @param reversed Nonzero to reverse the edge order.
 *  @param max_edges Edge cap; 0 disables it.
 *  @param edges Receives the edges (NULL when empty), released with datamunge_free().
 *  @param count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Johnson complete path edge ceiling");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_johnson_path_edges(size_t n, bool reversed, size_t max_edges,
                                                                        datamunge_algorithms_WeightedEdge** edges,
                                                                        size_t* count);

/** @brief Diagram of the first Reweight event of edge @p edge: original edge and weight, the
 *         two terminal potentials and the recorded reduced weight, as four linked nodes.
 *  @param vertex_count Trace vertex count.
 *  @param edges Trace edges.  @param edge_count Their number.
 *  @param potentials Final potentials.  @param potential_count Their number.
 *  @param events Trace events.  @param event_count Their number.
 *  @param edge Original edge index.
 *  @param out Receives the diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("Johnson diagram edge");
 *          DATAMUNGE_INVALID_ARGUMENT ("Johnson diagram actual shape"); a diagram error;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_johnson_reweight_diagram(
    size_t vertex_count, const datamunge_algorithms_WeightedEdge* edges, size_t edge_count,
    const long double* potentials, size_t potential_count, const datamunge_algorithms_JohnsonEvent* events,
    size_t event_count, size_t edge, datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_JOHNSON_ANALYSIS_H */
