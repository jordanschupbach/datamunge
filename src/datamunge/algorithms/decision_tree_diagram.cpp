/// @file decision_tree_diagram.cpp
/// @brief C++ adapter for native fitted decision-tree diagrams.
#include <datamunge/algorithms/decision_tree_diagram.h>

#include <datamunge/algorithms/decision_tree_diagram.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {
/// @brief Borrow length-delimited strings from the C++ options.
std::vector<datamunge_text> names(const std::vector<std::string>& strings) {
  std::vector<datamunge_text> view;
  view.reserve(strings.size());
  for (const auto& text : strings)
    view.push_back(base::text(text));
  return view;
}
} // namespace

graphics::Diagram plot_decision_tree(
    const DecisionTree&               tree,
    const DecisionTreeDiagramOptions& options) {
  const dti_detail::TreeView                         view(tree);
  const auto                                         features = names(options.feature_names);
  const auto                                         classes  = names(options.class_names);
  std::vector<std::vector<datamunge_text>>           value_storage;
  std::vector<datamunge_algorithms_TreeDiagramNames> values;
  value_storage.reserve(options.value_names.size());
  values.reserve(options.value_names.size());
  for (const auto& group : options.value_names) {
    const auto& text = value_storage.emplace_back(names(group));
    values.push_back({text.data(), text.size()});
  }
  std::vector<datamunge_cvec_f64> rows;
  rows.reserve(options.rows.size());
  for (const auto& row : options.rows)
    rows.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
  const datamunge_algorithms_DecisionTreeDiagramOptions native{
      {features.data(), features.size()},
      {classes.data(), classes.size()},
      values.data(),
      values.size(),
      rows.data(),
      rows.size(),
      options.labels.data(),
      options.labels.size(),
      base::text(options.title),
      options.max_nodes};
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_plot_decision_tree(&view.c, &native, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}
} // namespace datamunge::algorithms
