/// @file tree_plots.cpp
/// @brief C++ wrappers for native tree plots and rule extraction.

#include <datamunge/stats/tree_plots.hpp>
#include <datamunge/stats/tree_plots.h>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

#include <stdexcept>

namespace datamunge::stats {

using graphics::RPlot;

/// @brief C++ adapters for borrowed tree inputs.
namespace {

/// @brief Adapts C++ node and label vectors to a borrowed native tree view.
struct TreeView {
  std::vector<datamunge_stats_BinaryTreeNode> nodes; ///< Native nodes borrowing their class counts.
  std::vector<datamunge_text> names;                 ///< Predictor label views.
  std::vector<datamunge_text> classes;               ///< Class label views.

  /// @brief Borrows the counts and labels of a C++ tree.
  explicit TreeView(const std::vector<BinaryTreeNode>& tree, const std::vector<std::string>& features = {},
                    const std::vector<std::string>& labels = {}) {
    nodes.reserve(tree.size());
    names.reserve(features.size());
    classes.reserve(labels.size());
    for (const auto& n : tree)
      nodes.push_back({n.leaf ? 1 : 0, n.feature, n.threshold, n.left, n.right, n.depth, n.samples, n.value, n.impurity,
                       const_cast<double*>(n.class_counts.data()), n.class_counts.size()});
    for (const auto& name : features) names.push_back(base::text(name));
    for (const auto& label : labels) classes.push_back(base::text(label));
  }

  /// @brief Views the converted node and label records.
  [[nodiscard]] datamunge_stats_TreePlotView view() const {
    return {nodes.data(), nodes.size(), names.data(), names.size(), classes.data(), classes.size()};
  }
};

} // namespace

RPlot plot_tree_partition(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                          const std::vector<double>& x, const std::vector<double>& y,
                          const std::vector<double>& response, const TreePartitionOptions& options) {
  const TreeView tree(nodes, names, options.classes);
  const datamunge_stats_TreePartitionOptions native{options.x_feature, options.y_feature,
      base::cview(options.fixed), base::text(options.title), base::text(options.response_label)};
  auto plot = RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_plot_tree_partition(builder.c(), tree.view(), base::cview(x), base::cview(y),
        base::cview(response), &native));
  }
  return plot;
}

RPlot plot_tree_steps(const std::vector<std::vector<BinaryTreeNode>>& trees, const std::vector<std::string>& labels,
                      std::size_t feature, const std::vector<double>& x, const std::vector<double>& y,
                      const std::vector<double>& fixed, const std::string& x_label, const std::string& y_label) {
  if (labels.size() != trees.size()) throw std::invalid_argument("plot_tree_steps: need one label per tree");
  std::vector<TreeView> storage;
  std::vector<datamunge_stats_TreePlotView> views;
  std::vector<datamunge_text> native_labels;
  storage.reserve(trees.size());
  views.reserve(trees.size());
  native_labels.reserve(labels.size());
  for (const auto& tree : trees) views.push_back(storage.emplace_back(tree).view());
  for (const auto& label : labels) native_labels.push_back(base::text(label));
  auto plot = RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_plot_tree_steps(builder.c(), views.data(), views.size(), native_labels.data(), feature,
        base::cview(x), base::cview(y), base::cview(fixed), base::text(x_label), base::text(y_label)));
  }
  return plot;
}

TreeDecisionPath tree_decision_path(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                                    const std::vector<double>& observation, const std::vector<std::string>& classes) {
  const TreeView tree(nodes, names, classes);
  datamunge_stats_TreeDecisionPath native{};
  const base::Handle<datamunge_stats_TreeDecisionPath, datamunge_stats_TreeDecisionPath_clear> owner(&native);
  base::check(datamunge_stats_tree_decision_path(tree.view(), base::cview(observation), &native));
  TreeDecisionPath path;
  path.nodes.assign(native.nodes, native.nodes + native.count);
  path.conditions.reserve(native.condition_count);
  for (std::size_t i = 0; i < native.condition_count; ++i)
    path.conditions.emplace_back(native.conditions[i].data, native.conditions[i].size);
  path.rule.assign(native.rule.data, native.rule.size);
  path.leaf = native.leaf;
  path.prediction = native.prediction;
  return path;
}

graphics::Diagram plot_tree_path(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                                 const std::vector<double>& observation, const std::vector<std::string>& classes,
                                 const std::string& title) {
  const TreeView tree(nodes, names, classes);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_stats_plot_tree_path(tree.view(), base::cview(observation), base::text(title), &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

std::vector<TreeRule> tree_rules(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                                 const std::vector<std::string>& classes) {
  const TreeView tree(nodes, names, classes);
  datamunge_stats_TreeRules native{};
  const base::Handle<datamunge_stats_TreeRules, datamunge_stats_TreeRules_clear> owner(&native);
  base::check(datamunge_stats_tree_rules(tree.view(), &native));
  std::vector<TreeRule> rules;
  rules.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i) {
    const auto& r = native.rows[i];
    rules.push_back({r.leaf, std::string(r.condition.data, r.condition.size), r.prediction,
                     std::string(r.outcome.data, r.outcome.size), r.samples, r.spread});
  }
  return rules;
}

RPlot plot_tree_rules(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                      const std::vector<std::string>& classes, const std::string& title) {
  const TreeView tree(nodes, names, classes);
  auto plot = RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_plot_tree_rules(builder.c(), tree.view(), base::text(title)));
  }
  return plot;
}

graphics::Diagram plot_tree_nodes(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                                  const TreeNodesPlotOptions& options) {
  const TreeView tree(nodes, names, options.classes);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_stats_plot_tree_nodes(tree.view(), base::text(options.title), base::text(options.value_name),
                                             options.show_gain, options.max_nodes, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

std::vector<BinaryTreeNode> stump_tree_nodes(const algorithms::DecisionStump& stump) {
  datamunge_stats_BinaryTreeNode native[3];
  datamunge_stats_stump_tree_nodes(stump.feature, stump.threshold, stump.polarity, native);
  std::vector<BinaryTreeNode> tree(3);
  for (std::size_t i = 0; i < tree.size(); ++i) {
    const auto& n = native[i];
    tree[i] = {.leaf = n.leaf != 0, .feature = n.feature, .threshold = n.threshold, .left = n.left, .right = n.right,
               .depth = n.depth, .samples = n.samples, .value = n.value, .impurity = n.impurity, .class_counts = {}};
  }
  return tree;
}

} // namespace datamunge::stats
