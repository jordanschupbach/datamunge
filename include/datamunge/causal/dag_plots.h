/** @file dag_plots.h
 *  @brief Native diagram of an adjustment set and the paths it opens or blocks.
 *
 *  C++: datamunge/causal/dag_plots.hpp.
 */
#ifndef DATAMUNGE_CAUSAL_DAG_PLOTS_H
#define DATAMUNGE_CAUSAL_DAG_PLOTS_H

#include <datamunge/causal/dag.h>

DATAMUNGE_C_BEGIN

/** @brief Draws the graph, adjustment verdict, and up to 1,000 classified paths.
 *
 *  Blue edges are on open causal paths, red edges are on open non-causal paths,
 *  dashed gray edges are on blocked paths, and light gray edges are on none of
 *  the enumerated paths. When an edge occurs in multiple classes, red takes
 *  precedence over blue and blue over dashed gray. The adjustment verdict
 *  uses the whole graph independently of the display limit.
 *  @param graph The DAG, borrowed for the call.
 *  @param exposure Exposure vertex.
 *  @param outcome Outcome vertex, distinct from the exposure.
 *  @param adjustment Unique non-endpoint indices, or NULL if empty.
 *  @param n_adjustment Number of adjustment indices.
 *  @param positions One coordinate per vertex, with y increasing upward.
 *  @param n_positions Number of coordinates.
 *  @param labels Optional vertex labels. Vertex numbers are used when empty.
 *  @param n_labels Number of labels, zero or the vertex count.
 *  @param out Receives the diagram on success. Release it with datamunge_plot_Diagram_free().
 *             The caller's output is unchanged on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid positions, counts or
 *          adjustment sets, DATAMUNGE_OUT_OF_RANGE for invalid vertex indices,
 *          or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_causal_DagEdge edges[] = {{0, 1}, {0, 2}, {1, 2}};
 *  const datamunge_plot_DiagramPoint positions[] = {{5, 3}, {0, 0}, {10, 0}};
 *  const size_t adjustment[] = {0};
 *  datamunge_causal_DAG* graph = NULL;
 *  datamunge_plot_Diagram* diagram = NULL;
 *  if (datamunge_causal_DAG_create(3, edges, 3, &graph) == DATAMUNGE_OK) {
 *    datamunge_causal_dag_adjustment_diagram(graph, 1, 2, adjustment, 1,
 *                                             positions, 3, NULL, 0, &diagram);
 *    datamunge_plot_Diagram_free(diagram);
 *    datamunge_causal_DAG_free(graph);
 *  }
 *  @endcode
 *  @see datamunge_causal_dag_paths(), datamunge_causal_DAG_is_backdoor_adjustment()
 */
DATAMUNGE_C_API datamunge_status datamunge_causal_dag_adjustment_diagram(const datamunge_causal_DAG* graph,
    size_t exposure, size_t outcome, const size_t* adjustment, size_t n_adjustment,
    const datamunge_plot_DiagramPoint* positions, size_t n_positions, const datamunge_text* labels, size_t n_labels,
    datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
