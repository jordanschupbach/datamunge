#pragma once
/// @file tree_plots.hpp
/// @brief Plots of fitted binary decision trees from their nodes: the partition of two
/// predictors into rectangles.

#include <datamunge/algorithms/adaboost.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/tree_structure.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_tree_partition().
struct TreePartitionOptions {
    std::size_t x_feature{0};         ///< Predictor on the horizontal axis.
    std::size_t y_feature{1};         ///< Predictor on the vertical axis.

    /// @brief Values of the other predictors, indexed like the feature names, used to follow their
    /// splits (entries for the two plotted predictors are ignored). Required only when the tree
    /// splits on another predictor.
    std::vector<double> fixed;
    std::vector<std::string> classes; ///< Class names: non-empty draws a classification tree.
    std::string title;                ///< Title (empty: "Tree partition").
    std::string response_label{"prediction"}; ///< Name of the regression prediction in the subtitle.
};

/// @brief The rectangles a fitted tree cuts in the plane of two predictors, each filled and
/// labelled with its leaf prediction, with the training data on top.
///
/// For a regression tree, darker rectangles predict larger responses and each label is the leaf
/// mean; the points are drawn in grey. For a classification tree (`options.classes` non-empty),
/// rectangles are tinted with the predicted class colour and points take the colour of their
/// observed class, so misclassified points stand out. A leaf too small to label is left
/// unlabelled. Splits on other predictors are followed at `options.fixed`, so the picture is the
/// slice of the partition at those values.
/// @param nodes Tree nodes (from tree_nodes()).
/// @param feature_names Predictor names, indexed like the node features.
/// @param x Values of the horizontal predictor.
/// @param y Values of the vertical predictor.
/// @param response Observed response (regression) or class index into `options.classes`.
/// @param options Predictors, fixed values, classes and title.
/// @return The plot.
/// @throws std::invalid_argument For an empty or malformed tree, mismatched lengths, a feature
///         index out of range, a split on another predictor without a finite fixed value, or a
///         class index out of range.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].value = 1, t[2].value = 3;
/// const auto p = dm::stats::plot_tree_partition(t, {"a", "b"}, {0, 1}, {0, 1}, {1, 3});
/// std::println("{}", p.subtitle_text()); // 2 leaves; prediction from 1.00 to 3.00; darker: larger
/// @endcode
/// @par References
/// - L. Breiman, J. H. Friedman, R. A. Olshen and C. J. Stone (1984). *Classification and
///   Regression Trees*. Wadsworth, Belmont, CA.
/// - T. Hastie, R. Tibshirani and J. Friedman (2009). *The Elements of Statistical Learning*,
///   2nd ed. Springer, figure 9.2. doi:10.1007/978-0-387-84858-7
/// @see DecisionTreeRegressor::tree_nodes(), DecisionTreeClassifier::tree_nodes()
[[nodiscard]] graphics::RPlot plot_tree_partition(const std::vector<BinaryTreeNode>& nodes,
                                                  const std::vector<std::string>& feature_names,
                                                  const std::vector<double>& x, const std::vector<double>& y,
                                                  const std::vector<double>& response,
                                                  const TreePartitionOptions& options = {});

/// @brief One or more fitted regression trees of one predictor drawn as step functions over the
/// data.
///
/// Each tree's leaves become intervals of the predictor; the function is constant on each
/// interval at the leaf mean, with vertical jumps at the split thresholds. Splits on other
/// predictors are followed at `fixed`. Several trees (say, of increasing depth) are overlaid in
/// distinct colours.
/// @param trees Tree nodes of each tree (from tree_nodes()).
/// @param labels One legend label per tree.
/// @param feature Index of the plotted predictor in the trees' feature numbering.
/// @param x Predictor values of the data.
/// @param y Response values of the data.
/// @param fixed Values of the other predictors (empty when the trees use only `feature`).
/// @param x_label Predictor axis label.
/// @param y_label Response axis label.
/// @return The plot.
/// @throws std::invalid_argument For no trees, a label count that does not match, a malformed
///         tree, mismatched data, or a split on another predictor without a fixed value.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].value = 1, t[2].value = 3;
/// const auto p = dm::stats::plot_tree_steps({t}, {"depth 1"}, 0, {0, 1}, {1, 3});
/// std::println("{}", p.subtitle_text()); // depth 1: 2 steps, jump at 0.5
/// @endcode
/// @see plot_tree_partition(), DecisionTreeRegressor::tree_nodes()
[[nodiscard]] graphics::RPlot plot_tree_steps(const std::vector<std::vector<BinaryTreeNode>>& trees,
                                              const std::vector<std::string>& labels, std::size_t feature,
                                              const std::vector<double>& x, const std::vector<double>& y,
                                              const std::vector<double>& fixed = {}, const std::string& x_label = "x",
                                              const std::string& y_label = "y");

/// @brief The route one observation takes through a fitted tree.
struct TreeDecisionPath {
    std::vector<std::size_t> nodes;      ///< Visited node indices, root first, leaf last.
    std::vector<std::string> conditions; ///< One condition per internal node on the path, e.g. "Temp > 82.5".

    /// @brief The path as one rule: conditions on the same predictor merged into an interval, joined by
    /// "and", then "→" and the prediction, e.g. "82.5 < Temp ≤ 87.5 and Wind ≤ 8.9 → 72.31".
    std::string rule;
    double prediction{};                 ///< Leaf value: mean response or class index.
    std::size_t leaf{};                  ///< Leaf node index.
};

/// @brief Follows one observation from the root to its leaf.
/// @param nodes Tree nodes (from tree_nodes()).
/// @param feature_names Predictor names, indexed like the node features.
/// @param observation Predictor values, indexed like the feature names.
/// @param classes Class names for a classification tree (empty: regression).
/// @return The path, its conditions and its rule.
/// @throws std::invalid_argument For a malformed tree, an observation of the wrong length, or a
///         non-finite value of a predictor on the path.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].value = 1, t[2].value = 3;
/// std::println("{}", dm::stats::tree_decision_path(t, {"a"}, {0.9}).rule); // a > 0.5 → 3
/// @endcode
/// @see plot_tree_path()
[[nodiscard]] TreeDecisionPath tree_decision_path(const std::vector<BinaryTreeNode>& nodes,
                                                  const std::vector<std::string>& feature_names,
                                                  const std::vector<double>& observation,
                                                  const std::vector<std::string>& classes = {});

/// @brief Tree diagram with one observation's decision path highlighted: nodes on the path are
/// drawn in orange with the observation's value of the split predictor, the other nodes are
/// muted, and the subtitle gives the path as a rule.
/// @param nodes Tree nodes (from tree_nodes()).
/// @param feature_names Predictor names.
/// @param observation Predictor values.
/// @param classes Class names for a classification tree (empty: regression).
/// @param title Diagram title (empty: "Decision path").
/// @return The diagram.
/// @throws std::invalid_argument As tree_decision_path().
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].value = 1, t[2].value = 3;
/// const auto d = dm::stats::plot_tree_path(t, {"a"}, {0.9});
/// std::println("{}", d.to_svg().find("a = 0.9") != std::string::npos); // true
/// @endcode
/// @see tree_decision_path(), graphics::tree_diagram()
[[nodiscard]] graphics::Diagram plot_tree_path(const std::vector<BinaryTreeNode>& nodes,
                                               const std::vector<std::string>& feature_names,
                                               const std::vector<double>& observation,
                                               const std::vector<std::string>& classes = {},
                                               const std::string& title = "");

/// @brief One leaf of a tree written as a rule.
struct TreeRule {
    std::size_t leaf{};        ///< Leaf node index.
    std::string condition;     ///< Conditions on the path, merged per predictor (as tree_decision_path()); "always" for a stump.
    double prediction{};       ///< Leaf value: mean response or class index.
    std::string outcome;       ///< The prediction as text: the number or the class name.
    std::size_t samples{};     ///< Training rows in the leaf.
    double spread{};           ///< Regression: SD of the leaf's responses (root of its MSE); classification: share of the predicted class.
};

/// @brief Every leaf of a tree as an if-then rule, in left-to-right leaf order.
/// @param nodes Tree nodes (from tree_nodes()).
/// @param feature_names Predictor names.
/// @param classes Class names for a classification tree (empty: regression).
/// @return One rule per leaf.
/// @throws std::invalid_argument For a malformed tree.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1] = {.samples = 2, .value = 1}, t[2] = {.samples = 3, .value = 3};
/// std::println("{}", dm::stats::tree_rules(t, {"a"})[1].condition); // a > 0.5
/// @endcode
/// @see plot_tree_rules(), tree_decision_path()
[[nodiscard]] std::vector<TreeRule> tree_rules(const std::vector<BinaryTreeNode>& nodes,
                                               const std::vector<std::string>& feature_names,
                                               const std::vector<std::string>& classes = {});

/// @brief The rule list of a tree as a table figure, one row per leaf, sorted by prediction
/// (largest first) for a regression tree and by class then size for a classification tree.
///
/// Columns: the rule, the prediction, the number of training rows, and the leaf's SD
/// (regression) or purity (classification).
/// @param nodes Tree nodes.
/// @param feature_names Predictor names.
/// @param classes Class names for a classification tree (empty: regression).
/// @param title Table title (empty: "Tree rules").
/// @return The table figure (graphics::table_figure()).
/// @throws std::invalid_argument As tree_rules().
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1] = {.samples = 2, .value = 1}, t[2] = {.samples = 3, .value = 3};
/// std::println("{}", dm::stats::plot_tree_rules(t, {"a"}).subtitle_text()); // 2 leaves covering 5 training rows
/// @endcode
/// @see tree_rules(), graphics::table_figure()
[[nodiscard]] graphics::RPlot plot_tree_rules(const std::vector<BinaryTreeNode>& nodes,
                                              const std::vector<std::string>& feature_names,
                                              const std::vector<std::string>& classes = {},
                                              const std::string& title = "");

/// @brief Options for plot_tree_nodes().
struct TreeNodesPlotOptions {
    std::vector<std::string> classes; ///< Class names: non-empty draws leaf values as classes.
    std::string title;                ///< Diagram title.
    std::string value_name{"predict"}; ///< Word before a numeric leaf value ("predict", "weight", "score").
    bool show_gain{false};            ///< Show each split's `impurity` field as its gain (XGBoost trees).
    std::size_t max_nodes{255};       ///< Refuse larger trees (0: no limit).
};

/// @brief Diagram of any tree given as BinaryTreeNode values, such as one member of an ensemble.
///
/// Internal nodes name their split predictor, with "≤ c" and "> c" on the branches; leaves show
/// their value (darker blue for larger numeric values, or the class colour), and every node shows
/// its training count when recorded. The subtitle counts leaves and gives the depth.
/// @param nodes Tree nodes.
/// @param feature_names Predictor names.
/// @param options Classes, title, value label and gain display.
/// @return The diagram.
/// @throws std::invalid_argument For a malformed tree; std::length_error above max_nodes.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].value = -0.2, t[2].value = 0.4;
/// const auto d = dm::stats::plot_tree_nodes(t, {"a"}, {.value_name = "weight"});
/// std::println("{}", d.to_svg().find("weight 0.4") != std::string::npos); // true
/// @endcode
/// @see RandomForestClassifier::tree(), GBMRegressor::tree(), XGBoostRegressor::tree_nodes(),
///      stump_tree_nodes()
[[nodiscard]] graphics::Diagram plot_tree_nodes(const std::vector<BinaryTreeNode>& nodes,
                                                const std::vector<std::string>& feature_names,
                                                const TreeNodesPlotOptions& options = {});

/// @brief An AdaBoost decision stump as a three-node tree whose leaves hold class indices
/// (1 for the +1 class, 0 for the −1 class, as AdaBoostClassifier::classes()).
/// @param stump The stump.
/// @return Three nodes: the split and its two leaves.
/// @par Example
/// @code
/// const auto t = dm::stats::stump_tree_nodes({.feature = 0, .threshold = 2.5, .polarity = -1, .alpha = 0.7});
/// std::println("{} {}", t[1].value, t[2].value); // 0 1
/// @endcode
/// @see AdaBoostClassifier::model(), plot_tree_nodes()
[[nodiscard]] std::vector<BinaryTreeNode> stump_tree_nodes(const algorithms::DecisionStump& stump);

} // namespace datamunge::stats
