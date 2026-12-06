/** @file graph_coloring_analysis.h
 *  @brief Complete graph families, crown witnesses and diagrams of supplied labels. */
#ifndef DATAMUNGE_ALGORITHMS_GRAPH_COLORING_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_GRAPH_COLORING_ANALYSIS_H

#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Owned graph fixture including isolated vertices. */
typedef struct datamunge_algorithms_ColoringGraph {
  size_t  vertices;   /**< Complete vertex count. */
  size_t* edges;      /**< Owned array of interleaved endpoint pairs. */
  size_t  edge_count; /**< Number of endpoint pairs. */
} datamunge_algorithms_ColoringGraph;

/** @brief Check a family size product before allocation or enumeration.
 *  @param a First factor.
 *  @param b Second factor.
 *  @param out Receives the complete product.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_coloring_family_product(size_t a, size_t b, size_t* out);

/** @brief Check complete edge storage and an optional display-independent edge cap.
 *  @param count Number of required edges.
 *  @param cap Maximum edges, or zero to disable it.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_coloring_family_edges(size_t count, size_t cap);

/** @brief Generate a simple cycle, retaining ascending first endpoints.
 *  @param n Vertex count, at least three.
 *  @param max_edges Complete edge cap, or zero to disable it.
 *  @param out Receives an owned fixture.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_coloring_cycle(
    size_t                              n,
    size_t                              max_edges,
    datamunge_algorithms_ColoringGraph* out);

/** @brief Generate each unordered edge of a complete simple graph.
 *  @param n Vertex count, including zero.
 *  @param max_edges Complete edge cap, or zero to disable it.
 *  @param out Receives an owned fixture in lexicographic edge order.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_coloring_complete(
    size_t                              n,
    size_t                              max_edges,
    datamunge_algorithms_ColoringGraph* out);

/** @brief Generate a crown graph in the requested numbering, omitting each matched pair.
 *  @param k Number of pairs, at least two.
 *  @param paired If true interleave sides, otherwise use consecutive groups per side.
 *  @param max_edges Complete edge cap, or zero to disable it.
 *  @param out Receives an owned fixture, grouped by source pair index.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_coloring_crown(
    size_t                              k,
    bool                                paired,
    size_t                              max_edges,
    datamunge_algorithms_ColoringGraph* out);

/** @brief Release and clear a generated graph.
 *  @param graph Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_ColoringGraph_free(
    datamunge_algorithms_ColoringGraph* graph);

/** @brief Return an explicit two-colour assignment for the numbered crown.
 *  @param k Number of pairs, at least two.
 *  @param paired Crown numbering.
 *  @param labels Receives the owned labels, released with datamunge_free().
 *  @param count Receives the complete vertex count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_coloring_crown_witness(size_t k, bool paired, size_t** labels, size_t* count);

/** @brief Draw the checked input graph and supplied labels on a circle, without recolouring.
 *  @param n Vertex count, at most 32.
 *  @param edges Borrowed interleaved endpoints. Loops are validated and then omitted.
 *  @param edge_count Number of endpoint pairs.
 *  @param labels Borrowed labels in vertex order.
 *  @param label_count Number of labels, must equal n.
 *  @param title Borrowed display title.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_coloring_diagram(
    size_t                   n,
    const size_t*            edges,
    size_t                   edge_count,
    const size_t*            labels,
    size_t                   label_count,
    datamunge_text           title,
    datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
