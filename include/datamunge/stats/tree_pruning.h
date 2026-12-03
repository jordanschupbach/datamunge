/** @file tree_pruning.h
 *  @brief Weakest-link (cost-complexity) pruning of binary trees, prediction with a pruned tree,
 *         cross-validation of the pruning sequence and its plot.
 *
 *  Pruned trees are arrays of datamunge_stats_BinaryTreeNode re-indexed with the root at 0;
 *  their `class_counts` pointers borrow the class counts of the input tree's nodes (valid while
 *  the input lives). Library-allocated results are released with the `_clear` functions or
 *  datamunge_free().
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages ("tree
 *  pruning: empty tree", "tree pruning: malformed tree", "prune_tree: alpha must be
 *  non-negative", "tree_predict: tree has a cycle", ...), plot verb errors, a callback's status,
 *  DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/tree_pruning.hpp (PruningStep, cost_complexity_path(), prune_tree(),
 *  tree_predict(), CostComplexityCV, cross_validate_cost_complexity(), plot_cost_complexity())
 *  wraps this API.
 */
#ifndef DATAMUNGE_STATS_TREE_PRUNING_H
#define DATAMUNGE_STATS_TREE_PRUNING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/tree_structure.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One subtree of the pruning sequence (C++ PruningStep). */
typedef struct datamunge_stats_PruningStep {
  double alpha;                         /**< Complexity parameter at which the subtree becomes optimal. */
  size_t leaves;                        /**< Number of leaves. */
  double risk;                          /**< Training risk (SSE or misclassified rows). */
  datamunge_stats_BinaryTreeNode* tree; /**< The pruned tree (datamunge_alloc; class counts borrowed). */
  size_t n_nodes;                       /**< Its number of nodes. */
} datamunge_stats_PruningStep;

/** @brief The nested sequence of optimal subtrees, from the full tree to the root. */
typedef struct datamunge_stats_PruningPath {
  datamunge_stats_PruningStep* steps; /**< Steps by increasing alpha (datamunge_alloc). */
  size_t n_steps;                     /**< Number of steps. */
} datamunge_stats_PruningPath;

/** @brief Releases a path and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_PruningPath_clear(datamunge_stats_PruningPath* path);

/** @brief Weakest-link pruning sequence of a fitted tree (C++ cost_complexity_path()).
 *  @param nodes The tree (node 0 is the root).  @param n Number of nodes.
 *  @param out Receives the path (empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cost_complexity_path(const datamunge_stats_BinaryTreeNode* nodes,
                                                                     size_t n, datamunge_stats_PruningPath* out);

/** @brief The optimal subtree for complexity parameter @p alpha (C++ prune_tree()).
 *  @param out Receives the tree (datamunge_alloc; class counts borrowed from @p nodes).
 *  @param n_out Receives its number of nodes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_prune_tree(const datamunge_stats_BinaryTreeNode* nodes, size_t n,
                                                           double alpha, datamunge_stats_BinaryTreeNode** out,
                                                           size_t* n_out);

/** @brief Prediction of a tree for one observation (C++ tree_predict()).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tree_predict(const datamunge_stats_BinaryTreeNode* nodes, size_t n,
                                                             const double* x, size_t nx, double* out);

/** @brief Fits a tree to the training rows of one fold.
 *  @param user The caller's pointer.
 *  @param train Training row indices.  @param n_train Their number.
 *  @param nodes Receives the fitted tree, valid until the next call or the end of
 *         datamunge_stats_cross_validate_cost_complexity().
 *  @param n_nodes Receives its number of nodes.
 *  @return DATAMUNGE_OK, or a status that stops the cross-validation and is returned. */
typedef datamunge_status (*datamunge_stats_TreeFitFn)(void* user, const size_t* train, size_t n_train,
                                                      const datamunge_stats_BinaryTreeNode** nodes, size_t* n_nodes);

/** @brief Cross-validated pruning sequence (C++ CostComplexityCV). */
typedef struct datamunge_stats_CostComplexityCV {
  datamunge_stats_PruningPath path; /**< Sequence of the tree fitted to all rows. */
  double* alpha;                    /**< Representative alpha per step (n_steps values). */
  double* cv_error;                 /**< Cross-validated error per step. */
  double* cv_se;                    /**< Its standard error. */
  double root_error;                /**< Training error of the root alone. */
  bool classification;              /**< Whether the trees are classification trees. */
  size_t best;                      /**< Step with the smallest cross-validated error. */
  size_t one_se;                    /**< Smallest tree within one SE of the minimum. */
} datamunge_stats_CostComplexityCV;

/** @brief Releases a cross-validation result and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_CostComplexityCV_clear(datamunge_stats_CostComplexityCV* cv);

/** @brief Cross-validates the pruning sequence of @p full (C++ cross_validate_cost_complexity()).
 *  @param full The tree fitted to all rows.  @param n_full Its number of nodes.
 *  @param fit Refits a tree on a fold's training rows.  @param user Passed to @p fit.
 *  @param x Observation rows.  @param nx Their number.
 *  @param y Responses (class indices for classification).  @param ny Their number.
 *  @param fold Fold index per row.  @param nfold Their number.
 *  @param out Receives the result (empty on failure; its path borrows the class counts of @p full).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("cross_validate_cost_complexity: sizes do
 *          not match", "...: need at least two folds", "...: empty fold"), a tree error, the
 *          callback's status or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cross_validate_cost_complexity(
    const datamunge_stats_BinaryTreeNode* full, size_t n_full, datamunge_stats_TreeFitFn fit, void* user,
    const datamunge_cvec_f64* x, size_t nx, const double* y, size_t ny, const size_t* fold, size_t nfold,
    datamunge_stats_CostComplexityCV* out);

/** @brief Cost-complexity plot (C++ plot_cost_complexity()).
 *  @param p Builder (normally an empty plot).
 *  @param leaves Leaves per step.  @param risk Training risk per step.  @param n_steps Steps.
 *  @param alpha Representative alpha per step.  @param n_alpha Their number.
 *  @param cv_error Cross-validated errors.  @param n_error Their number.
 *  @param cv_se Their standard errors.  @param n_se Their number.
 *  @param root_error Training error of the root.  @param classification Classification trees.
 *  @param best Step of the minimum.  @param one_se Step of the one-SE rule.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_cost_complexity: empty result",
 *          "plot_cost_complexity: step index out of range"), a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cost_complexity(
    datamunge_plot_PlotBuilder* p, const size_t* leaves, const double* risk, size_t n_steps, const double* alpha,
    size_t n_alpha, const double* cv_error, size_t n_error, const double* cv_se, size_t n_se, double root_error,
    bool classification, size_t best, size_t one_se);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TREE_PRUNING_H */
