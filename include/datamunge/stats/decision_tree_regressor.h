/** @file decision_tree_regressor.h
 *  @brief Squared-error regression trees on resolved numeric designs.
 *
 *  The formula and DataFrame interface is in datamunge/stats/decision_tree_regressor.hpp.
 */
#ifndef DATAMUNGE_STATS_DECISION_TREE_REGRESSOR_H
#define DATAMUNGE_STATS_DECISION_TREE_REGRESSOR_H

#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>
#include <datamunge/stats/tree_structure.h>

DATAMUNGE_C_BEGIN

/** @brief Controls binary regression tree growth and feature subsampling.
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_create().
 */
typedef struct datamunge_stats_DecisionTreeRegressorOptions {
  size_t max_depth;              /**< Maximum depth below the root, at least one. */
  size_t min_samples_split;      /**< Minimum training rows to attempt a split. */
  size_t min_samples_leaf;       /**< Minimum training rows in either child. */
  double min_impurity_decrease;  /**< Required additional reduction in unscaled squared error. */
  size_t max_features;           /**< Features sampled per node, or zero for all. */
  uint64_t random_seed;          /**< Seed for sampling features without replacement. */
} datamunge_stats_DecisionTreeRegressorOptions;

/** @brief Returns depth 5, split size 2, leaf size 1 and all features.
 *  @return Default options.
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_create().
 */
DATAMUNGE_C_API datamunge_stats_DecisionTreeRegressorOptions datamunge_stats_DecisionTreeRegressorOptions_default(void);

/** @brief Immutable owned decision tree. Release with datamunge_stats_DecisionTreeRegressor_free().
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_create().
 */
typedef struct datamunge_stats_DecisionTreeRegressor datamunge_stats_DecisionTreeRegressor;

/** @brief Grows a binary tree by greedily minimizing residual sum of squares.
 *  Nodes try midpoints of consecutive distinct feature values. A leaf predicts its mean.
 *  Earlier candidates win ties within the split tolerance.
 *  @param x Training design with at least one row. Zero columns fit a single leaf.
 *  @param y Numeric responses in row order. The fit copies these values.
 *  @param options Growth controls, or NULL for defaults.
 *  @param out Receives an owned fit, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 3}, y[] = {1, 1, 4, 4};
 *  datamunge_stats_DecisionTreeRegressorOptions opts = datamunge_stats_DecisionTreeRegressorOptions_default();
 *  opts.max_depth = 1;
 *  datamunge_stats_DecisionTreeRegressor* model = NULL;
 *  datamunge_stats_DecisionTreeRegressor_create(datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_f64_of(y, 4), &opts, &model);
 *  const datamunge_stats_DecisionTreeRegressorView fit = datamunge_stats_DecisionTreeRegressor_view(model);
 *  // fit.node_count == 3, fit.nodes[0].threshold == 1.5
 *  datamunge_stats_DecisionTreeRegressor_free(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeRegressor_create(datamunge_cmat_f64 x,
    datamunge_cvec_f64 y, const datamunge_stats_DecisionTreeRegressorOptions* options,
    datamunge_stats_DecisionTreeRegressor** out);

/** @brief Releases the model and all borrowed views.
 *  @param model Owned fit, or NULL.
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_create().
 */
DATAMUNGE_C_API void datamunge_stats_DecisionTreeRegressor_free(datamunge_stats_DecisionTreeRegressor* model);

/** @brief Borrowed tree structure and training predictions, valid until the model is freed.
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_create().
 */
typedef struct datamunge_stats_DecisionTreeRegressorView {
  const datamunge_stats_BinaryTreeNode* nodes; /**< Preorder nodes with mean squared error as impurity. */
  size_t node_count;                         /**< Number of nodes. */
  size_t leaf_count;                         /**< Number of leaves. */
  size_t depth;                              /**< Maximum depth reached, zero for the unsplit root. */
  size_t predictors;                         /**< Number of columns in the training design. */
  datamunge_cvec_f64 node_sse;                /**< Sum of squared errors per node in node order. */
  datamunge_cvec_f64 fitted;                  /**< Predictions on the original training rows. */
} datamunge_stats_DecisionTreeRegressorView;

/** @brief Borrows the nodes and training predictions.
 *  @param model Fitted tree, or NULL.
 *  @return Borrowed tree and predictions, or a zero-initialized view.
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_create().
 */
DATAMUNGE_C_API datamunge_stats_DecisionTreeRegressorView
datamunge_stats_DecisionTreeRegressor_view(const datamunge_stats_DecisionTreeRegressor* model);

/** @brief Borrows the responses used to fit the tree in their original order.
 *  @param model Fitted tree, or NULL.
 *  @return Responses valid while the model lives, or an empty view.
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_create(); the view contains `{1, 1, 4, 4}`.
 */
DATAMUNGE_C_API datamunge_cvec_f64 datamunge_stats_DecisionTreeRegressor_responses(
    const datamunge_stats_DecisionTreeRegressor* model);

/** @brief Routes resolved rows to their terminal predictions and/or leaf indices.
 *  A false threshold comparison (including NaN) descends to the right.
 *  @param model Fitted tree.
 *  @param x Prediction rows in training column order.
 *  @param prediction Writable vector of one mean per row. An empty null view skips predictions.
 *  @param leaf Writable vector of one preorder node index per row. An empty null view skips indices.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT on a missing model or incompatible views.
 *  @par Example
 *  @code
 *  double pred[1];
 *  const double x[] = {2};
 *  datamunge_stats_DecisionTreeRegressor_predict(model, datamunge_cmat_f64_of(x, 1, 1),
 *      datamunge_vec_f64_of(pred, 1), (datamunge_vec_sz){0});
 *  // pred[0] == 4 for the fit in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeRegressor_predict(
    const datamunge_stats_DecisionTreeRegressor* model, datamunge_cmat_f64 x,
    datamunge_vec_f64 prediction, datamunge_vec_sz leaf);

/** @brief Computes one normalized weighted squared-error reduction per predictor.
 *  A tree with no splits gives all zeros.
 *  @param model Fitted tree.
 *  @param out Writable vector in training column order.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an incompatible view or missing model.
 *  @par Example
 *  @code
 *  double importance[1];
 *  datamunge_stats_DecisionTreeRegressor_feature_importance(model, datamunge_vec_f64_of(importance, 1));
 *  // importance[0] == 1 for the fit in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeRegressor_feature_importance(
    const datamunge_stats_DecisionTreeRegressor* model, datamunge_vec_f64 out);

/** @brief Goodness of fit on the training rows.
 *  @par Example
 *  See datamunge_stats_DecisionTreeRegressor_diagnostics().
 */
typedef struct datamunge_stats_DecisionTreeRegressorDiagnostics {
  double r_squared; /**< One minus relative squared error; one for constant training responses. */
  double rmse;      /**< Root mean squared residual in response units. */
} datamunge_stats_DecisionTreeRegressorDiagnostics;

/** @brief Computes training goodness of fit.
 *  @param model Fitted tree, or NULL.
 *  @return Training metrics. A null model reports R squared of one and missing RMSE.
 *  @par Example
 *  @code
 *  const datamunge_stats_DecisionTreeRegressorDiagnostics fit = datamunge_stats_DecisionTreeRegressor_diagnostics(model);
 *  // fit.r_squared == 1 and fit.rmse == 0 for the fit in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_DecisionTreeRegressorDiagnostics datamunge_stats_DecisionTreeRegressor_diagnostics(
    const datamunge_stats_DecisionTreeRegressor* model);

/** @brief Draws the fitted tree, with darker leaf boxes for larger predictions.
 *  @param model Fitted tree with finite node labels.
 *  @param names Predictor labels in training column order, borrowed until return.
 *  @param name_count Number of entries in names, equal to the number of predictors.
 *  @param max_nodes Node limit, or zero to draw the entire tree.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_LOGIC_ERROR for an absent fit, DATAMUNGE_LENGTH_ERROR for
 *          a cap violation, DATAMUNGE_INVALID_ARGUMENT for malformed labels, or plot/allocator errors.
 *  @par Example
 *  @code
 *  const datamunge_text name[] = {datamunge_text_of("x")};
 *  datamunge_plot_Diagram* diagram = NULL;
 *  datamunge_stats_DecisionTreeRegressor_plot_tree(model, name, 1, 255, &diagram);
 *  datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_DecisionTreeRegressor_plot_tree(
    const datamunge_stats_DecisionTreeRegressor* model, const datamunge_text* names, size_t name_count,
    size_t max_nodes, datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DECISION_TREE_REGRESSOR_H */
