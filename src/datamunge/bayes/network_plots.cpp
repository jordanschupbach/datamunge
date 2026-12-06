/// @file network_plots.cpp
/// @brief C++ adapters for diagrams and marginal plots backed by the C network.

#include <datamunge/bayes/network_plots.h>
#include <datamunge/bayes/network_plots.hpp>

#include "discrete_network_bridge.hpp"
#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::bayes {

/// @brief Label adapters used by both network figures.
namespace {

/// @brief Owns native text views and the per-node lists that borrow them.
struct StateNameViews {
  std::vector<graphics::detail::TextArray> texts;    ///< Text views by node.
  std::vector<datamunge_bayes_StateNames> lists;      ///< List descriptors for the native call.

  /// @brief Adapts one string list per node, keeping the labels in their original order.
  /// @param names Source strings, which outlive these views.
  explicit StateNameViews(const std::vector<std::vector<std::string>>& names) {
    texts.reserve(names.size());
    lists.reserve(names.size());
    for (const auto& node_names : names) {
      const auto& node = texts.emplace_back(node_names);
      lists.push_back({node.data(), node.size()});
    }
  }
};

} // namespace

graphics::Diagram network_diagram(const DiscreteBayesianNetwork& network,
    const std::vector<graphics::DiagramPoint>& positions, const std::vector<std::string>& names,
    const std::vector<std::vector<std::string>>& state_names, int digits) {
  const graphics::detail::TextArray node_names(names);
  const StateNameViews labels(state_names);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_bayes_network_diagram(DiscreteNetworkAccess::get(network), graphics::c_points(positions),
      positions.size(), node_names.data(), node_names.size(), labels.lists.data(), labels.lists.size(), digits, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot plot_network_marginals(const DiscreteBayesianNetwork& network, const std::vector<std::string>& names,
    const DiscreteAssignments& evidence, const DiscreteAssignments& intervention,
    const std::vector<std::vector<std::string>>& state_names) {
  const graphics::detail::TextArray node_names(names);
  const StateNameViews labels(state_names);
  const auto observed = native_assignments(evidence), fixed = native_assignments(intervention);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_bayes_plot_network_marginals(builder.c(), DiscreteNetworkAccess::get(network), node_names.data(),
      node_names.size(), observed.data(), observed.size(), fixed.data(), fixed.size(), labels.lists.data(), labels.lists.size()));
  return plot;
}

} // namespace datamunge::bayes
