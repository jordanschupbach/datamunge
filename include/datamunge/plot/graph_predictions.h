/** @file graph_predictions.h
 *  @brief Native graph prediction diagrams with weighted edges and class labels.
 *  C++: datamunge/plot/graph_predictions.hpp.
 */
#ifndef DATAMUNGE_PLOT_GRAPH_PREDICTIONS_H
#define DATAMUNGE_PLOT_GRAPH_PREDICTIONS_H

#include <datamunge/plot/network_layout.h>

DATAMUNGE_C_BEGIN

/** @brief One directed weighted edge. A matching sender and receiver represent a loop. */
typedef struct datamunge_plot_GraphEdge {
  size_t from; /**< Sender index. */
  size_t to; /**< Receiver index. */
  double weight; /**< Finite nonnegative weight. */
} datamunge_plot_GraphEdge;

/** @brief One graph node and its classification, when available. */
typedef struct datamunge_plot_GraphNode {
  datamunge_text label; /**< Node caption. */
  int truth; /**< Negative when the true label is unavailable. */
  int predicted; /**< Negative when a prediction is unavailable. */
  double probability; /**< Predicted probability. NaN omits it from the label. */
} datamunge_plot_GraphNode;

/** @brief Placement, names, and styling for the graph. */
typedef struct datamunge_plot_GraphPredictionOptions {
  const datamunge_plot_DiagramPoint* positions; /**< Borrowed positions, or NULL to use force placement. */
  size_t n_positions; /**< Zero or one position per node. */
  const datamunge_text* class_names; /**< Borrowed label list. Unnamed classes use their indices. */
  size_t n_class_names; /**< Number of class labels. */
  double min_weight; /**< Threshold for drawing edges. */
  double max_edge_width; /**< Width of the heaviest edge in pixels. */
  datamunge_text title; /**< Optional title. */
  uint32_t seed; /**< Starting position seed for the force layout. */
} datamunge_plot_GraphPredictionOptions;

/** @brief Draws predicted and true node classes with directed arrows and labelled self-loops.
 *  @param plot Destination builder, typically a fresh plot.
 *  @param nodes Borrowed graph nodes.
 *  @param count Positive number of nodes.
 *  @param edges Borrowed directed edges. May be NULL when there are no edges.
 *  @param n_edges Number of edges.
 *  @param options Placement and style, or NULL for the defaults.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_GraphNode nodes[] = {{datamunge_text_of("a"), 0, 0, .9},
 *                                           {datamunge_text_of("b"), 1, 0, .6}};
 *  const datamunge_plot_GraphEdge edge = {0, 1, .75};
 *  datamunge_plot_graph_predictions(&builder, nodes, 2, &edge, 1, NULL);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_graph_predictions(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_GraphNode* nodes, size_t count, const datamunge_plot_GraphEdge* edges, size_t n_edges,
    const datamunge_plot_GraphPredictionOptions* options);

DATAMUNGE_C_END
#endif
