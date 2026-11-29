#pragma once
/// @file graph_predictions.hpp
/// @brief A graph drawn with a model's node predictions against the truth and its learned edge
///        weights (e.g. attention coefficients), for any graph neural network.

#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief A directed, weighted edge (a self-loop when from == to).
struct GraphEdge {
  std::size_t from{0};  ///< Sender node.
  std::size_t to{0};    ///< Receiver node.
  double weight{1};     ///< Learned weight (e.g. attention of `to` on `from`).
};

/// @brief A node with its truth and prediction (−1 / NaN: not available).
struct GraphNode {
  std::string label;                                           ///< Node name.
  int truth{-1};                                               ///< True class.
  int predicted{-1};                                           ///< Predicted class.
  double probability{std::numeric_limits<double>::quiet_NaN()};///< Probability of the predicted class.
};

/// @brief Options for plot_graph_predictions().
struct GraphPredictionOptions {
  std::vector<std::array<double, 2>> positions;  ///< Node positions (empty: force layout of the edges).
  std::vector<std::string> class_names;          ///< Class names for the node captions (empty: indices).
  double min_weight{0};                          ///< Edges with weight below this are not drawn.
  double max_edge_width{7};                      ///< Width (px) of the heaviest edge.
  std::string title;                             ///< Title.
  unsigned seed{1};                              ///< Force-layout seed.
};

/// @brief Draws nodes coloured by predicted class (ringed red when the prediction is wrong, grey when
///        there is none) and captioned "label: prediction (p)", and edges as arrows whose width is
///        proportional to the weight, labelled with it. Reciprocal edges are offset sideways so both
///        are visible; self-loops are drawn as small rings above the node.
///
/// Subtitle: "k of n labelled nodes right; E edges with weight ≥ w".
/// @param nodes Nodes.
/// @param edges Edges.
/// @param options Layout, names, filtering and styling.
/// @return The plot (axes hidden).
/// @throws std::invalid_argument For no nodes, edges to missing nodes, negative or non-finite weights, or a positions list of the wrong size.
/// @par Example
/// @code
/// const auto p = dm::graphics::plot_graph_predictions({{"a", 0, 0, 0.9}, {"b", 1, 0, 0.6}}, {{0, 1, 0.75}},
///                                                     {.positions = {{0, 0}, {1, 0}}});
/// std::println("{}", p.subtitle_text()); // 1 of 2 labelled nodes right; 1 edge with weight ≥ 0
/// @endcode
/// @see network_plot()
[[nodiscard]] RPlot plot_graph_predictions(const std::vector<GraphNode>& nodes, const std::vector<GraphEdge>& edges,
                                           const GraphPredictionOptions& options = {});

} // namespace datamunge::graphics
