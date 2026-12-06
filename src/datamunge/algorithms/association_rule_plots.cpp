/// @file association_rule_plots.cpp
/// @brief C++ adapters for the native association-rule plots.
#include <datamunge/algorithms/association_rule_plots.h>

#include <datamunge/algorithms/association_rule_plots.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {
/// @brief Borrow rule sides and names from the legacy C++ input.
class PlotInput {
 public:
  PlotInput(const std::vector<AssociationRule>& rules, const std::vector<std::string>& names)
      : labels(names) {
    native.reserve(rules.size());
    for (const auto& rule : rules)
      native.push_back(
          {datamunge_cvec_sz_of(rule.antecedent.data(), rule.antecedent.size()),
           datamunge_cvec_sz_of(rule.consequent.data(), rule.consequent.size()),
           rule.support,
           rule.confidence,
           rule.lift});
  }

  datamunge_algorithms_RulePlotInput view() const {
    return {native.data(), native.size(), labels.data(), labels.size()};
  }

 private:
  std::vector<datamunge_algorithms_AssociationRule> native;
  graphics::detail::TextArray                       labels;
};
} // namespace

graphics::RPlot plot_rule_scatter(
    const std::vector<AssociationRule>& rules,
    std::size_t                         transactions,
    const std::vector<std::string>&     labels,
    std::size_t                         top) {
  const PlotInput           input(rules, labels);
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_algorithms_plot_rule_scatter(builder.c(), input.view(), transactions, top));
  return plot;
}

graphics::RPlot plot_rule_matrix(
    const std::vector<AssociationRule>& rules,
    const std::vector<std::string>&     labels,
    std::size_t                         max_items) {
  const PlotInput           input(rules, labels);
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_algorithms_plot_rule_matrix(builder.c(), input.view(), max_items));
  return plot;
}

graphics::Diagram rule_graph(
    const std::vector<AssociationRule>& rules,
    const std::vector<std::string>&     labels,
    std::size_t                         max_rules) {
  const PlotInput         input(rules, labels);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_rule_graph(input.view(), max_rules, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}
} // namespace datamunge::algorithms
