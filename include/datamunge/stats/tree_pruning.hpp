#pragma once
/// @file tree_pruning.hpp
/// @brief Minimal cost-complexity (weakest-link) pruning of fitted binary trees, its
/// cross-validation, and the pruning plot.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/tree_structure.hpp>

#include <cstddef>
#include <functional>
#include <vector>

namespace datamunge::stats {

/// @brief One subtree of the cost-complexity sequence.
struct PruningStep {
    double alpha{};                   ///< Complexity parameter at which this subtree becomes optimal.
    std::size_t leaves{};             ///< Number of leaves.
    double risk{};                    ///< Training risk: SSE (regression) or misclassified rows (classification).
    std::vector<BinaryTreeNode> tree; ///< The pruned tree, re-indexed with the root at 0.
};

/// @brief The nested sequence of subtrees that minimise \f$R(T)+\alpha|T|\f$ as α grows, from the
/// full tree (after collapsing splits that do not reduce the risk) to the root alone.
///
/// The node risk is the SSE \f$n_t\cdot\mathrm{MSE}_t\f$ for a regression tree (empty
/// `class_counts`) and the number of misclassified rows \f$n_t-\max_k n_{tk}\f$ for a
/// classification tree. At each step every internal node with the smallest
/// \f$g(t)=(R(t)-R(T_t))/(|T_t|-1)\f$ is collapsed to a leaf.
/// @param nodes Fitted tree (from tree_nodes()); internal nodes must carry their prediction in `value`.
/// @return The steps, by increasing α; the last is the root alone.
/// @throws std::invalid_argument For an empty or malformed tree.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .left = 1, .right = 2, .samples = 4, .value = 2, .impurity = 1};
/// t[1] = {.samples = 2, .value = 1}, t[2] = {.samples = 2, .value = 3};
/// const auto path = dm::stats::cost_complexity_path(t);
/// std::println("{} {}", path.size(), path[1].alpha); // 2 4
/// @endcode
/// @par References
/// - L. Breiman, J. H. Friedman, R. A. Olshen and C. J. Stone (1984). *Classification and
///   Regression Trees*. Wadsworth, chapter 3.3.
/// @see prune_tree(), cross_validate_cost_complexity()
[[nodiscard]] std::vector<PruningStep> cost_complexity_path(const std::vector<BinaryTreeNode>& nodes);

/// @brief The subtree of the cost-complexity sequence optimal at complexity `alpha` (the last step
/// whose α does not exceed it).
/// @param nodes Fitted tree.
/// @param alpha Complexity parameter (≥ 0; infinity gives the root alone).
/// @return The pruned tree.
/// @throws std::invalid_argument For a negative or NaN alpha, or as cost_complexity_path().
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .left = 1, .right = 2, .samples = 4, .value = 2, .impurity = 1};
/// t[1] = {.samples = 2, .value = 1}, t[2] = {.samples = 2, .value = 3};
/// std::println("{} {}", dm::stats::prune_tree(t, 3).size(), dm::stats::prune_tree(t, 5).size()); // 3 1
/// @endcode
/// @see cost_complexity_path()
[[nodiscard]] std::vector<BinaryTreeNode> prune_tree(const std::vector<BinaryTreeNode>& nodes, double alpha);

/// @brief Prediction of a tree for one observation: the value of the leaf it reaches.
/// @param nodes Tree nodes.
/// @param x Predictor values, indexed like the node features.
/// @return The leaf value (mean response or class index).
/// @throws std::invalid_argument For a malformed tree or a feature index outside `x`.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> t(3);
/// t[0] = {.leaf = false, .feature = 0, .threshold = 0.5, .left = 1, .right = 2};
/// t[1].value = 1, t[2].value = 3;
/// std::println("{}", dm::stats::tree_predict(t, {0.9})); // 3
/// @endcode
/// @see tree_decision_path()
[[nodiscard]] double tree_predict(const std::vector<BinaryTreeNode>& nodes, const std::vector<double>& x);

/// @brief Cross-validated error along a cost-complexity sequence.
struct CostComplexityCV {
    std::vector<PruningStep> path;  ///< Sequence of the tree fitted to all rows.
    std::vector<double> alpha;      ///< Representative α per step: \f$\sqrt{\alpha_k\alpha_{k+1}}\f$, ∞ for the root.
    std::vector<double> cv_error;   ///< Cross-validated mean squared error or misclassification rate per step.
    std::vector<double> cv_se;      ///< Its standard error.
    double root_error{};            ///< Training error of the root alone (MSE or misclassification rate).
    bool classification{};          ///< Whether the trees are classification trees.
    std::size_t best{};             ///< Step with the smallest cross-validated error.
    std::size_t one_se{};           ///< Smallest tree within one SE of the minimum (the one-SE rule).
};

/// @brief Fits the tree on each training fold, prunes each fold's tree at the representative α of
/// every step of the full tree's sequence, and scores the held-out rows.
/// @param full Tree fitted to all rows.
/// @param fit Fits a tree to the given training rows and returns its nodes, grown with the
///        same settings as `full`.
/// @param x Predictor rows, indexed like the node features.
/// @param y Responses (class indices for classification).
/// @param fold Fold of each row (0, 1, …).
/// @return Errors, standard errors and the minimum and one-SE choices.
/// @throws std::invalid_argument For mismatched sizes, fewer than two folds, or an empty fold.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> stump(1);
/// stump[0] = {.samples = 4, .value = 2.5, .impurity = 1.25};
/// const auto cv = dm::stats::cross_validate_cost_complexity(
///     stump, [&](const std::vector<std::size_t>&) { return stump; }, {{0}, {1}, {2}, {3}}, {1, 2, 3, 4}, {0, 1, 0, 1});
/// std::println("{} {}", cv.path.size(), cv.cv_error[0]); // 1 1.25
/// @endcode
/// @par References
/// - L. Breiman et al. (1984), chapters 3.4 and 8.5 (the one-SE rule).
/// - T. M. Therneau and E. J. Atkinson (2023). "An introduction to recursive partitioning using
///   the RPART routines". R package rpart vignette.
/// @see plot_cost_complexity()
[[nodiscard]] CostComplexityCV cross_validate_cost_complexity(
    const std::vector<BinaryTreeNode>& full,
    const std::function<std::vector<BinaryTreeNode>(const std::vector<std::size_t>&)>& fit,
    const std::vector<std::vector<double>>& x, const std::vector<double>& y, const std::vector<std::size_t>& fold);

/// @brief Cost-complexity pruning plot: training and cross-validated error, relative to the root's
/// error, against the number of leaves, with ±1 SE bars, the one-SE line, the minimum (red) and
/// the one-SE choice (green).
/// @param cv Output of cross_validate_cost_complexity().
/// @return The plot.
/// @throws std::invalid_argument For an empty result.
/// @par Example
/// @code
/// std::vector<dm::stats::BinaryTreeNode> stump(1);
/// stump[0] = {.samples = 4, .value = 2.5, .impurity = 1.25};
/// const auto cv = dm::stats::cross_validate_cost_complexity(
///     stump, [&](const std::vector<std::size_t>&) { return stump; }, {{0}, {1}, {2}, {3}}, {1, 2, 3, 4}, {0, 1, 0, 1});
/// std::println("{}", dm::stats::plot_cost_complexity(cv).title_text()); // Cost-complexity pruning
/// @endcode
/// @see cross_validate_cost_complexity()
[[nodiscard]] graphics::RPlot plot_cost_complexity(const CostComplexityCV& cv);

} // namespace datamunge::stats
