/** @file flow_diagram.h
 *  @brief Draw directed flow, capacity, and a supplied cut in a native diagram. */
#ifndef DATAMUNGE_ALGORITHMS_FLOW_DIAGRAM_H
#define DATAMUNGE_ALGORITHMS_FLOW_DIAGRAM_H

#include <datamunge/algorithms/edmonds_karp.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Build an editable native diagram with one clipped lane or loop per input edge.
 *
 *  Endpoint pairs are drawn in lexicographic order, with lanes ordered by input edge ID.
 *  Cut membership colours the diagram and does not imply certified feasibility.
 *  @param vertices Number of vertices.
 *  @param edges Borrowed original capacities and endpoint IDs.
 *  @param edge_count Number of input edges.
 *  @param source Valid source vertex.
 *  @param sink Valid sink vertex, distinct from source.
 *  @param max_flow Finite reported total flow.
 *  @param edge_flow One finite reported flow per input edge.
 *  @param cut Unique in-range source-side cut IDs.
 *  @param positions One finite diagram coordinate per vertex.
 *  @param count Number of positions.
 *  @param out Receives an owned diagram on success, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_max_flow(
    size_t                               vertices,
    const datamunge_algorithms_FlowEdge* edges,
    size_t                               edge_count,
    size_t                               source,
    size_t                               sink,
    double                               max_flow,
    datamunge_cvec_f64                   edge_flow,
    datamunge_cvec_sz                    cut,
    const datamunge_plot_DiagramPoint*   positions,
    size_t                               count,
    datamunge_plot_Diagram**             out);

DATAMUNGE_C_END
#endif
