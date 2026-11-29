#pragma once

/// @file decision_tree_diagram.hpp
/// @brief Diagrams of fitted ID3 (categorical, multiway) and C4.5-style (threshold) decision trees.

#include <datamunge/algorithms/decision_tree_induction.hpp>
#include <datamunge/plot/diagram.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::algorithms {

/// @brief Names and optional training data for plot_decision_tree().
/// With rows and labels, every training row is routed down the tree as prediction does, which
/// gives each node its row count, entropy and class-mix bar.
/// @par Example
/// @code
/// dm::algorithms::DecisionTreeDiagramOptions o{.feature_names = {"outlook"},
///                                              .class_names = {"no", "yes"}};
/// std::println("{}", o.class_names[1]); // yes
/// @endcode
struct DecisionTreeDiagramOptions {
  std::vector<std::string> feature_names; ///< Name of feature f at index f; default "x0", "x1", ...
  std::vector<std::string> class_names;   ///< Name of class label k at index k; default the integer.
  std::vector<std::vector<std::string>> value_names; ///< ID3: [f][v] names category v of feature f.
  std::vector<std::vector<double>> rows; ///< Optional training rows, routed to count each node.
  std::vector<int>                 labels;          ///< Class label of each training row.
  std::string                      title;           ///< Diagram title; empty for none.
  std::size_t                      max_nodes{255};  ///< Refuse larger trees (0 disables the cap).
};

/// @brief Draw a fitted ID3 or C4.5-style tree: the question at each node, the answer on each
/// branch and the predicted class at each leaf.
///
/// An ID3 node asks "feature?" and has one branch per category. A C4.5 node names its feature,
/// and its branches read "≤ t" and "> t". Leaves are tinted by predicted class. Without training
/// rows, nodes show only the questions and predictions. With them, every node also shows the
/// number of rows reaching it, their entropy in bits and a bar of their class mix. ID3 rows whose
/// category has no branch stop at that node, which then predicts its majority class.
/// @param tree Tree from id3_train(), c45_train() or c45_train_trace().
/// @param options Names and optional training data.
/// @return The diagram.
/// @throws std::invalid_argument If the tree is empty or malformed, a name list is too short, or
/// rows and labels differ in length or a row is too short for a split feature.
/// @throws std::length_error If the tree exceeds a nonzero max_nodes.
/// @par Example
/// @code
/// const auto t = dm::algorithms::c45_train({{1}, {2}, {3}, {4}}, {0, 0, 1, 1});
/// const auto d = dm::algorithms::plot_decision_tree(t, {.feature_names = {"x"},
///                                                       .class_names = {"A", "B"}});
/// std::println("{}", d.to_svg().find("2.5") != std::string::npos); // true
/// @endcode
graphics::Diagram plot_decision_tree(const DecisionTree& tree, const DecisionTreeDiagramOptions& options = {});

/// @brief The uniform name for plot_decision_tree(): the same diagram and arguments.
/// @param tree A trained tree.
/// @param options Feature and class names and layout.
/// @return The node diagram.
/// @par Example
/// See plot_decision_tree().
/// @see plot_decision_tree()
inline graphics::Diagram plot_tree(const DecisionTree& tree, const DecisionTreeDiagramOptions& options = {}) {
  return plot_decision_tree(tree, options);
}

} // namespace datamunge::algorithms
