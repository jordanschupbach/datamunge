#pragma once
/// @file dag_plots.hpp
/// @brief DAG adjustment display: open and blocked paths between exposure and outcome given an
/// adjustment set.

#include <datamunge/causal/dag.hpp>
#include <datamunge/plot/diagram.hpp>

#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief DAG adjustment diagram: the exposure, outcome and adjustment set highlighted, edges
/// coloured by the paths they lie on, and every exposure–outcome path listed with its status.
///
/// Edges on an open causal path are blue, edges on an open non-causal (biasing) path red, and
/// edges only on blocked paths grey and dashed; edges on no path between exposure and outcome are
/// light grey. The exposure is filled blue, the outcome green and adjusted nodes grey. Beneath the
/// graph, each path is written out with its status (from dag_paths()) and the verdict of
/// DAG::is_backdoor_adjustment() for the set.
/// @param graph The DAG.
/// @param exposure Exposure node.
/// @param outcome Outcome node.
/// @param adjustment Adjustment (conditioning) set.
/// @param positions Centre of each node in diagram units (y up).
/// @param labels Label of each node (empty: node indices).
/// @return The diagram.
/// @throws std::invalid_argument If positions or labels have the wrong length, or exposure equals
///         outcome.
/// @throws std::out_of_range For an invalid node index.
/// @par Example
/// @code
/// const dm::causal::DAG g(3, {{0, 1}, {0, 2}, {1, 2}});
/// const auto d = dm::causal::dag_adjustment_diagram(g, 1, 2, {0}, {{5, 3}, {0, 0}, {10, 0}});
/// std::println("{}", d.to_svg().empty()); // false
/// @endcode
/// @par References
/// - J. Pearl (2009). *Causality*, 2nd ed. Cambridge University Press, section 3.3.
///   doi:10.1017/CBO9780511803161
/// - J. Textor, B. van der Zander, M. S. Gilthorpe, M. Liśkiewicz and G. T. H. Ellison (2016).
///   "Robust causal inference using directed acyclic graphs: the R package 'dagitty'".
///   *International Journal of Epidemiology* 45(6), 1887-1894. doi:10.1093/ije/dyw341
/// @see dag_paths(), DAG::backdoor_adjustment(), DAG::diagram()
[[nodiscard]] graphics::Diagram dag_adjustment_diagram(const DAG& graph, std::size_t exposure, std::size_t outcome,
                                                       const std::vector<std::size_t>& adjustment,
                                                       const std::vector<graphics::DiagramPoint>& positions,
                                                       const std::vector<std::string>& labels = {});

} // namespace datamunge::causal
