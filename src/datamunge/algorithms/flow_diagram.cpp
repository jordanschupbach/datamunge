/// @file flow_diagram.cpp
/// @brief C++ adapter for the native directed flow diagram.
#include <datamunge/algorithms/flow_diagram.h>

#include <datamunge/algorithms/flow_diagram.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {

graphics::Diagram plot_max_flow(
    const FlowNetwork&                         network,
    const MaxFlowResult&                       result,
    const std::vector<graphics::DiagramPoint>& positions) {
  std::vector<datamunge_algorithms_FlowEdge> edges;
  edges.reserve(network.edges.size());
  for (const auto& [u, v, capacity] : network.edges)
    edges.push_back({u, v, capacity});
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_plot_max_flow(
      network.vertex_count,
      edges.data(),
      edges.size(),
      network.source,
      network.sink,
      result.max_flow,
      datamunge_cvec_f64_of(result.edge_flow.data(), result.edge_flow.size()),
      datamunge_cvec_sz_of(result.min_cut_source_side.data(), result.min_cut_source_side.size()),
      graphics::c_points(positions),
      positions.size(),
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
