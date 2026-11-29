/// @file decision_tree_diagram.cpp
/// @brief Converts ID3/C4.5 node arrays (and optional routed training rows) into tree diagrams.
#include <datamunge/algorithms/decision_tree_diagram.hpp>

#include <datamunge/plot/tree_diagram.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <set>
#include <stdexcept>

namespace datamunge::algorithms {

/// @brief Helpers for plot_decision_tree().
namespace {
/// @brief Child of a C4.5 node or ID3 node that a row moves to.
/// @param node Internal node.
/// @param row Row.
/// @return Child index, or -1 when an ID3 category has no branch.
int route(const DecisionTreeNode& node, const std::vector<double>& row) {
  if (node.feature >= row.size())
    throw std::invalid_argument("plot_decision_tree: a row is too short for a split feature");
  const double value = row[node.feature];
  if (!node.children.empty()) {
    const auto found = node.children.find(static_cast<int>(value));
    return found == node.children.end() ? -1 : found->second;
  }
  return value <= node.threshold ? node.left : node.right;
}
} // namespace

graphics::Diagram plot_decision_tree(const DecisionTree& tree, const DecisionTreeDiagramOptions& options) {
  const auto& nodes = tree.nodes;
  const std::size_t n = nodes.size();
  if (n == 0)
    throw std::invalid_argument("plot_decision_tree: empty tree");
  if (options.max_nodes && n > options.max_nodes)
    throw std::length_error("plot_decision_tree: more nodes than max_nodes");
  if (options.rows.size() != options.labels.size())
    throw std::invalid_argument("plot_decision_tree: rows and labels must have the same length");
  const auto valid = [&](int c) { return c > 0 && static_cast<std::size_t>(c) < n; };
  for (const auto& node : nodes)
    if (!node.leaf) {
      if (!node.children.empty()) {
        for (const auto& [value, child] : node.children)
          if (!valid(child))
            throw std::invalid_argument("plot_decision_tree: child index out of range");
      } else if (!valid(node.left) || !valid(node.right)) {
        throw std::invalid_argument("plot_decision_tree: internal node without children");
      }
      if (!options.feature_names.empty() && node.feature >= options.feature_names.size())
        throw std::invalid_argument("plot_decision_tree: too few feature names");
    }

  // Classes: every label that appears as a prediction or in the training rows.
  std::set<int> class_set(options.labels.begin(), options.labels.end());
  for (const auto& node : nodes)
    if (node.leaf)
      class_set.insert(node.prediction);
  const std::vector<int> classes(class_set.begin(), class_set.end());
  const auto class_index = [&](int label) {
    return static_cast<std::size_t>(std::ranges::lower_bound(classes, label) - classes.begin());
  };
  const auto class_name = [&](int label) {
    return label >= 0 && static_cast<std::size_t>(label) < options.class_names.size()
               ? options.class_names[static_cast<std::size_t>(label)]
               : std::to_string(label);
  };
  const auto feature_name = [&](std::size_t f) {
    return options.feature_names.empty() ? "x" + std::to_string(f) : options.feature_names[f];
  };

  // Route training rows; counts[i][k] is the number of class-k rows reaching node i.
  std::vector<std::vector<double>> counts(n, std::vector<double>(classes.size(), 0.0));
  for (std::size_t r = 0; r < options.rows.size(); ++r) {
    const std::size_t k = class_index(options.labels[r]);
    int               at = 0;
    for (std::size_t steps = 0; steps <= n; ++steps) {
      counts[static_cast<std::size_t>(at)][k] += 1;
      const auto& node = nodes[static_cast<std::size_t>(at)];
      if (node.leaf)
        break;
      at = route(node, options.rows[r]);
      if (at < 0)
        break;
      if (steps == n)
        throw std::invalid_argument("plot_decision_tree: the tree has a cycle");
    }
  }

  const auto& palette = graphics::tree_diagram_palette();
  const bool  data    = !options.rows.empty();
  std::vector<graphics::TreeDiagramNode> picture(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& node = nodes[i];
    auto&       out  = picture[i];
    if (data) {
      double total = 0, entropy = 0;
      for (const double c : counts[i])
        total += c;
      for (const double c : counts[i])
        if (c > 0)
          entropy -= c / total * std::log2(c / total);
      out.detail = total > 0 ? std::format("n = {} · H {:.3f}", total, entropy) : "n = 0";
      if (total > 0)
        out.shares = counts[i];
    }
    if (node.leaf) {
      out.heading = class_name(node.prediction);
      out.fill    = graphics::tint(palette[class_index(node.prediction) % palette.size()], 0.8);
    } else if (!node.children.empty()) {
      out.heading = feature_name(node.feature) + "?";
      for (const auto& [value, child] : node.children) {
        const auto& names = node.feature < options.value_names.size()
                                ? options.value_names[node.feature]
                                : std::vector<std::string>{};
        out.children.push_back(static_cast<std::size_t>(child));
        out.branch_labels.push_back(value >= 0 && static_cast<std::size_t>(value) < names.size()
                                        ? names[static_cast<std::size_t>(value)]
                                        : std::to_string(value));
      }
    } else {
      const auto cut    = graphics::tree_diagram_number(node.threshold);
      out.heading       = feature_name(node.feature);
      out.children      = {static_cast<std::size_t>(node.left), static_cast<std::size_t>(node.right)};
      out.branch_labels = {"≤ " + cut, "> " + cut};
    }
  }
  std::vector<std::string> legend;
  if (data)
    for (const int c : classes)
      legend.push_back(class_name(c));
  return graphics::tree_diagram(picture, {.title = options.title, .legend = legend, .max_nodes = 0});
}

} // namespace datamunge::algorithms
