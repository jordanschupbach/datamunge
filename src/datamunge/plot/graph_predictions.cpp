/// @file graph_predictions.cpp
/// @brief C++ adapters for native graph prediction plots.
#include <datamunge/plot/graph_predictions.hpp>
#include <datamunge/plot/graph_predictions.h>

#include "detail/builder.hpp"

namespace datamunge::graphics {

RPlot plot_graph_predictions(const std::vector<GraphNode>& nodes, const std::vector<GraphEdge>& edges,
                             const GraphPredictionOptions& options) {
  std::vector<datamunge_plot_GraphNode> native_nodes;
  std::vector<datamunge_plot_GraphEdge> native_edges;
  std::vector<datamunge_plot_DiagramPoint> points;
  native_nodes.reserve(nodes.size());
  native_edges.reserve(edges.size());
  points.reserve(options.positions.size());
  for (const auto& node : nodes) native_nodes.push_back({base::text(node.label), node.truth, node.predicted, node.probability});
  for (const auto& edge : edges) native_edges.push_back({edge.from, edge.to, edge.weight});
  for (const auto& point : options.positions) points.push_back({point[0], point[1]});
  const detail::TextArray names(options.class_names);
  const datamunge_plot_GraphPredictionOptions native{points.data(), points.size(), names.data(), names.size(),
      options.min_weight, options.max_edge_width, base::text(options.title), options.seed};
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_graph_predictions(builder.c(), native_nodes.data(), native_nodes.size(),
      native_edges.data(), native_edges.size(), &native));
  return plot;
}

} // namespace datamunge::graphics
