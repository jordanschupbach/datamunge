/** @file decision_tree_classifier.h
 *  @brief Greedy CART classification on resolved numeric predictors and encoded classes.
 *
 *  The formula and DataFrame interface is in datamunge/stats/decision_tree_classifier.hpp.
 */
#ifndef DATAMUNGE_STATS_DECISION_TREE_CLASSIFIER_H
#define DATAMUNGE_STATS_DECISION_TREE_CLASSIFIER_H

#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>
#include <datamunge/stats/tree_structure.h>

DATAMUNGE_C_BEGIN

/** @brief Impurity used to compare splits. */
typedef enum datamunge_stats_SplitCriterion {
  DATAMUNGE_STATS_SPLIT_GINI,    /**< One minus the sum of squared class proportions. */
  DATAMUNGE_STATS_SPLIT_ENTROPY /**< Shannon entropy in bits. */
} datamunge_stats_SplitCriterion;

/** @brief Tree growth controls. */
typedef struct datamunge_stats_DecisionTreeClassifierOptions {
  size_t max_depth;             /**< Positive depth limit, with the root at zero. */
  size_t min_samples_split;     /**< Minimum rows to attempt a split. */
  size_t min_samples_leaf;      /**< Minimum rows on each side of the sorted split. */
  double min_impurity_decrease; /**< Required weighted impurity reduction. */
  datamunge_stats_SplitCriterion criterion; /**< Impurity measure. */
  size_t max_features;          /**< Random feature candidates per node, or zero for all. */
  uint64_t random_seed;         /**< Seed for the predictor subsets. */
} datamunge_stats_DecisionTreeClassifierOptions;

/** @brief Returns depth 5, split size 2, leaf size 1, Gini impurity and all predictors.
 *  @return Default options.
 */
DATAMUNGE_C_API datamunge_stats_DecisionTreeClassifierOptions datamunge_stats_DecisionTreeClassifierOptions_default(void);

/** @brief Immutable owned classification tree. */
typedef struct datamunge_stats_DecisionTreeClassifier datamunge_stats_DecisionTreeClassifier;

/** @brief Fits a binary classification tree.
 *  Equal gains prefer the first candidate. Equal class counts prefer the smallest index.
 *  NaN predictor values sort last during fitting and route right during traversal.
 *  @param x Complete numeric design with at least one row. Zero predictors fit a single leaf.
 *  @param y Class indices in training row order.
 *  @param classes Number of classes. Every index in [0, classes) must be observed.
 *  @param options Optional controls copied into the fit; NULL uses defaults.
 *  @param out Receives the owned fit on success, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 3};
 *  const size_t y[] = {0, 0, 1, 1};
 *  datamunge_stats_DecisionTreeClassifier* model = NULL;
 *  datamunge_stats_DecisionTreeClassifier_create(datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_sz_of(y, 4), 2, NULL, &model);
 *  datamunge_stats_DecisionTreeClassifier_free(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeClassifier_create(datamunge_cmat_f64 x, datamunge_cvec_sz y,
    size_t classes, const datamunge_stats_DecisionTreeClassifierOptions* options, datamunge_stats_DecisionTreeClassifier** out);

/** @brief Releases the model and its borrowed output views.
 *  @param model Owned fit, or NULL.
 */
DATAMUNGE_C_API void datamunge_stats_DecisionTreeClassifier_free(datamunge_stats_DecisionTreeClassifier* model);

/** @brief Borrowed fitted results, valid while the model lives. */
typedef struct datamunge_stats_DecisionTreeClassifierView {
  const datamunge_stats_BinaryTreeNode* nodes; /**< Root-first nodes with class counts in input class order. */
  size_t node_count;            /**< Number of nodes. */
  size_t leaf_count;            /**< Number of terminal nodes. */
  size_t depth;                 /**< Maximum depth reached. */
  size_t classes;               /**< Number of classes. */
  size_t predictors;            /**< Number of resolved predictors. */
  datamunge_cvec_sz fitted;     /**< Predicted class indices on training rows. */
  double accuracy;              /**< Fraction of correctly classified training rows. */
} datamunge_stats_DecisionTreeClassifierView;

/** @brief Borrows the fitted tree, predictions and training accuracy.
 *  @param model Fitted tree, or NULL.
 *  @return Borrowed results, or an empty view.
 */
DATAMUNGE_C_API datamunge_stats_DecisionTreeClassifierView datamunge_stats_DecisionTreeClassifier_view(
    const datamunge_stats_DecisionTreeClassifier* model);

/** @brief Borrows the encoded labels used for fitting.
 *  @param model Fitted tree, or NULL.
 *  @return Training labels in input order, valid while the model lives, or an empty view.
 *  @par Example
 *  See datamunge_stats_DecisionTreeClassifier_create().
 */
DATAMUNGE_C_API datamunge_cvec_sz datamunge_stats_DecisionTreeClassifier_responses(
    const datamunge_stats_DecisionTreeClassifier* model);

/** @brief Predicts class indices and optionally probabilities.
 *  @param model Fitted tree.
 *  @param x Resolved rows in training feature order.
 *  @param labels Writable class indices; a zero view skips them.
 *  @param probabilities Writable matrix indexed by row then class; a zero view skips it.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for incompatible views.
 *  @par Example
 *  @code
 *  const double rows[] = {0, 3};
 *  size_t labels[2];
 *  datamunge_stats_DecisionTreeClassifier_predict(model, datamunge_cmat_f64_of(rows, 2, 1),
 *      datamunge_vec_sz_of(labels, 2), (datamunge_mat_f64){0});
 *  // labels[] is {0, 1} for the tree in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeClassifier_predict(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_cmat_f64 x, datamunge_vec_sz labels,
    datamunge_mat_f64 probabilities);

/** @brief Predicts the majority class of one row.
 *  @param model Fitted tree.
 *  @param x Predictors in training order.
 *  @param out Receives a class index.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeClassifier_predict_row(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_cvec_f64 x, size_t* out);

/** @brief Sums weighted impurity decreases and normalizes positive totals.
 *  @param model Fitted tree.
 *  @param out Writable vector in predictor order.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeClassifier_feature_importance(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_vec_f64 out);

/** @brief Counts training predictions by actual and predicted class.
 *  @param model Fitted tree.
 *  @param out Writable square matrix indexed by actual class then predicted class.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeClassifier_confusion_matrix(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_mat_f64 out);

/** @brief Draws the entire tree with a class composition strip in every node.
 *  @param model Fitted tree.
 *  @param features Feature names in training order.
 *  @param classes Class labels in class-index order.
 *  @param max_nodes Maximum permitted node count, or zero for no cap.
 *  @param out Receives an owned diagram, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_LOGIC_ERROR, DATAMUNGE_INVALID_ARGUMENT, or a plot error.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeClassifier_plot_tree(
    const datamunge_stats_DecisionTreeClassifier* model, const datamunge_text* features, const datamunge_text* classes,
    size_t max_nodes, datamunge_plot_Diagram** out);

/** @brief Draws grid predictions on the plane of a two-feature fit.
 *  @param model Fitted tree with two predictors.
 *  @param x Feature index shown on the horizontal axis.
 *  @param y Feature index shown on the vertical axis.
 *  @param features Both feature labels in training order.
 *  @param classes Class labels in class-index order.
 *  @param resolution Grid points per axis.
 *  @param plot Plot builder receiving the point layers and labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or a plot/allocator error.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeClassifier_plot_decision_regions(
    const datamunge_stats_DecisionTreeClassifier* model, size_t x, size_t y, const datamunge_text* features,
    const datamunge_text* classes, size_t resolution, datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DECISION_TREE_CLASSIFIER_H */
