/// @file dag_plots.cpp
/// @brief C++ binding for the native DAG adjustment display.

#include <datamunge/causal/dag_plots.h>
#include <datamunge/causal/dag_plots.hpp>

#include "dag.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::causal {

graphics::Diagram dag_adjustment_diagram(const DAG& graph, std::size_t exposure, std::size_t outcome,
                                         const std::vector<std::size_t>& adjustment,
                                         const std::vector<graphics::DiagramPoint>& positions,
                                         const std::vector<std::string>& labels) {
  std::vector<datamunge_text> names;
  names.reserve(labels.size());
  for (const auto& label : labels) names.push_back(base::text(label));
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_causal_dag_adjustment_diagram(DAGAccess::get(graph), exposure, outcome,
      adjustment.data(), adjustment.size(), graphics::c_points(positions), positions.size(),
      names.data(), names.size(), &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::causal
