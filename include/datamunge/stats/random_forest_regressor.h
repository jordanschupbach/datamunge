/** @file random_forest_regressor.h
 *  @brief Regression forests, out-of-bag errors, and leaf-weighted conditional quantiles.
 *
 *  The formula and DataFrame interface is in datamunge/stats/random_forest_regressor.hpp.
 */
#ifndef DATAMUNGE_STATS_RANDOM_FOREST_REGRESSOR_H
#define DATAMUNGE_STATS_RANDOM_FOREST_REGRESSOR_H

#include <datamunge/stats/decision_tree_regressor.h>

DATAMUNGE_C_BEGIN

/** @brief Bagging and per-tree split controls.
 *  @par Example
 *  See datamunge_stats_RandomForestRegressor_create().
 */
typedef struct datamunge_stats_RandomForestRegressorOptions {
  size_t n_trees;           /**< Positive number of trees. */
  size_t max_depth;         /**< Positive depth cap per tree. */
  size_t min_samples_split; /**< Minimum training rows to attempt a split. */
  size_t min_samples_leaf;  /**< Minimum rows in each child. */
  size_t max_features;      /**< Feature sample size at each split; zero selects floor(p/3), at least one if p is positive. */
  bool bootstrap;           /**< Sample with replacement. Without replacement the sample is capped at the row count. */
  double sample_fraction;   /**< Positive sampling fraction. NaN keeps the legacy one-draw sample. */
  uint64_t seed;            /**< Seed for bags and split candidates. */
} datamunge_stats_RandomForestRegressorOptions;

/** @brief Returns 100 trees, depth 10, split size 2, leaf size 1, automatic feature count, full bootstrap bags and seed 42.
 *  @return Default options.
 *  @par Example
 *  See datamunge_stats_RandomForestRegressor_create().
 */
DATAMUNGE_C_API datamunge_stats_RandomForestRegressorOptions datamunge_stats_RandomForestRegressorOptions_default(void);

/** @brief Checks the forest-wide controls before resolving the training design.
 *  @param options Controls, or NULL for defaults.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See datamunge_stats_RandomForestRegressor_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestRegressorOptions_check(
    const datamunge_stats_RandomForestRegressorOptions* options);

/** @brief Immutable owned regression forest.
 *  @par Example
 *  See datamunge_stats_RandomForestRegressor_create().
 */
typedef struct datamunge_stats_RandomForestRegressor datamunge_stats_RandomForestRegressor;

/** @brief Produces one bag-specific model matrix for formulas that resolve again within each bag.
 *  @param user Adapter state.
 *  @param tree Zero-based tree index.
 *  @param sample Complete-row indices in sampling order, with repetitions for bootstrap bags.
 *  @param x Receives the resolved numeric design for that bag.
 *  @param y Receives the responses for that design.
 *  @param feature_map Writable forest-to-tree predictor indices, using SIZE_MAX for absent predictors.
 *  @return DATAMUNGE_OK or an error status to abort the fit. Views must stay readable until the next callback.
 *  @par Example
 *  The C++ formula adapter resolves each bag and passes these views to the native fitter.
 */
typedef datamunge_status (*datamunge_stats_RandomForestFitDesignFn)(void* user, size_t tree,
    datamunge_cvec_sz sample, datamunge_cmat_f64* x, datamunge_cvec_f64* y, datamunge_vec_sz feature_map);

/** @brief Resolves prediction rows using one tree's fitted design.
 *  @param user Adapter state.
 *  @param tree Zero-based tree index.
 *  @param x Receives the compact resolved rows in original order.
 *  @param rows Receives their strictly increasing indices in the input query. An empty view with
 *         a full-sized matrix indicates that every original row is present in input order.
 *  @return DATAMUNGE_OK or an error status. Views must stay readable until the next callback.
 *  @par Example
 *  The C++ formula adapter supplies compact matrices with the null rows omitted.
 */
typedef datamunge_status (*datamunge_stats_RandomForestQueryDesignFn)(void* user, size_t tree,
    datamunge_cmat_f64* x, datamunge_cvec_sz* rows);

/** @brief Optional query adapter for trees with separately resolved designs.
 *  @par Example
 *  See datamunge_stats_RandomForestQueryDesignFn.
 */
typedef struct datamunge_stats_RandomForestQueryAdapter {
  datamunge_stats_RandomForestQueryDesignFn design; /**< Resolves a tree's query matrix. */
  void* user;                                     /**< Borrowed callback context. */
} datamunge_stats_RandomForestQueryAdapter;

/** @brief Optional bag and training query adapters, used only during fitting.
 *  @par Example
 *  See datamunge_stats_RandomForestFitDesignFn and datamunge_stats_RandomForestQueryDesignFn.
 */
typedef struct datamunge_stats_RandomForestFitAdapter {
  datamunge_stats_RandomForestFitDesignFn design; /**< Resolves columns within each bag. */
  datamunge_stats_RandomForestQueryAdapter training; /**< Resolves the complete training rows for each fitted tree. */
  void* user;                                     /**< Borrowed fitting context. */
} datamunge_stats_RandomForestFitAdapter;

/** @brief Fits bagged regression trees and computes full-sample and cumulative out-of-bag metrics.
 *  @param x Complete training design. For an adapter, only row and column counts are required.
 *  @param y Responses in complete-row order.
 *  @param options Optional fit controls, or NULL for defaults.
 *  @param adapter Bag-specific formula adapters, or NULL for a single resolved design.
 *  @param out Receives the owned forest on success, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or an adapter error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 3}, y[] = {1, 1, 4, 4};
 *  datamunge_stats_RandomForestRegressorOptions options = datamunge_stats_RandomForestRegressorOptions_default();
 *  options.n_trees = 3;
 *  options.bootstrap = false;
 *  datamunge_stats_RandomForestRegressor* model = NULL;
 *  datamunge_stats_RandomForestRegressor_create(datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_f64_of(y, 4), &options, NULL, &model);
 *  datamunge_stats_RandomForestRegressor_free(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestRegressor_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_RandomForestRegressorOptions* options, const datamunge_stats_RandomForestFitAdapter* adapter,
    datamunge_stats_RandomForestRegressor** out);

/** @brief Releases the forest, its trees and all borrowed training results.
 *  @param model Owned forest, or NULL.
 *  @par Example
 *  See datamunge_stats_RandomForestRegressor_create().
 */
DATAMUNGE_C_API void datamunge_stats_RandomForestRegressor_free(datamunge_stats_RandomForestRegressor* model);

/** @brief Borrowed fit details valid until the model is freed.
 *  @par Example
 *  See datamunge_stats_RandomForestRegressor_view().
 */
typedef struct datamunge_stats_RandomForestRegressorView {
  size_t predictors;            /**< Number of columns in the full training design. */
  size_t max_features;          /**< Maximum feature candidates used at each split. */
  size_t tree_count;            /**< Number of fitted trees. */
  datamunge_cvec_f64 fitted;     /**< Mean predictions on the complete training rows. */
  datamunge_cvec_f64 oob_rmse_path; /**< Out-of-bag RMSE after each tree, NaN before any OOB predictions. */
  double oob_rmse;               /**< Final out-of-bag RMSE, or NaN without eligible rows. */
  double oob_r_squared;          /**< Final out-of-bag R squared, or NaN without eligible variance. */
} datamunge_stats_RandomForestRegressorView;

/** @brief Borrows training predictions and out-of-bag diagnostics.
 *  @param model Fitted forest, or NULL.
 *  @return Borrowed fit data, or a zero-initialized view.
 *  @par Example
 *  @code
 *  const datamunge_stats_RandomForestRegressorView result = datamunge_stats_RandomForestRegressor_view(model);
 *  // result.fitted.data[3] == 4 and result.tree_count == 3 in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_RandomForestRegressorView datamunge_stats_RandomForestRegressor_view(
    const datamunge_stats_RandomForestRegressor* model);

/** @brief Borrows one fitted tree.
 *  @param model Fitted forest.
 *  @param tree Zero-based tree index.
 *  @return Tree valid while the forest lives, or NULL for an invalid index or model.
 *  @par Example
 *  @code
 *  const datamunge_stats_DecisionTreeRegressor* first = datamunge_stats_RandomForestRegressor_tree(model, 0);
 *  // The example forest's first tree has two leaves.
 *  @endcode
 */
DATAMUNGE_C_API const datamunge_stats_DecisionTreeRegressor* datamunge_stats_RandomForestRegressor_tree(
    const datamunge_stats_RandomForestRegressor* model, size_t tree);

/** @brief Predicts ensemble means, individual tree values, or both.
 *  @param model Fitted forest.
 *  @param x Query design with training columns, or only its dimensions when an adapter is supplied.
 *  @param adapter Optional query resolver, required if the trees were fit with separate formulas.
 *  @param mean Writable predictions in observation order; a zero-initialized view skips means.
 *  @param trees Writable matrix indexed by observation then tree; a zero-initialized view skips it.
 *  @return DATAMUNGE_OK or an error for incompatible views, unavailable memory, or an adapter failure.
 *  @par Example
 *  @code
 *  const double query[] = {0, 3};
 *  double predicted[2];
 *  datamunge_stats_RandomForestRegressor_predict(model, datamunge_cmat_f64_of(query, 2, 1),
 *      NULL, datamunge_vec_f64_of(predicted, 2), (datamunge_mat_f64){0});
 *  // predicted[] is {1, 4} in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestRegressor_predict(
    const datamunge_stats_RandomForestRegressor* model, datamunge_cmat_f64 x,
    const datamunge_stats_RandomForestQueryAdapter* adapter, datamunge_vec_f64 mean, datamunge_mat_f64 trees);

/** @brief Evaluates conditional response quantiles from weighted training leaf memberships.
 *  @param model Fitted forest.
 *  @param x Query design with training columns, or only its dimensions when an adapter is supplied.
 *  @param adapter Optional query resolver, required if the trees were fit with separate formulas.
 *  @param probabilities Quantiles in [0, 1] in caller order.
 *  @param response_order Optional permutation of the complete training rows in response order.
 *         An empty view uses native ordering, with equal values ordered by input row and NaNs last.
 *  @param out Writable matrix indexed by observation then probability.
 *  @return DATAMUNGE_OK or an error for invalid probabilities or views, unavailable memory, or an adapter failure.
 *  @par Example
 *  @code
 *  const double query[] = {3}, probabilities[] = {0, 0.5, 1};
 *  double quantiles[3];
 *  datamunge_stats_RandomForestRegressor_predict_quantiles(model, datamunge_cmat_f64_of(query, 1, 1),
 *      NULL, datamunge_cvec_f64_of(probabilities, 3), (datamunge_cvec_sz){0},
 *      datamunge_mat_f64_of(quantiles, 1, 3));
 *  // All three quantiles are 4 in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestRegressor_predict_quantiles(
    const datamunge_stats_RandomForestRegressor* model, datamunge_cmat_f64 x,
    const datamunge_stats_RandomForestQueryAdapter* adapter, datamunge_cvec_f64 probabilities,
    datamunge_cvec_sz response_order, datamunge_mat_f64 out);

/** @brief Averages impurity importance across trees containing each feature and normalizes positive totals.
 *  @param model Fitted forest.
 *  @param out Writable vector in global predictor order.
 *  @return DATAMUNGE_OK or an error for an incompatible output or unavailable memory.
 *  @par Example
 *  @code
 *  double importance[1];
 *  datamunge_stats_RandomForestRegressor_feature_importance(model, datamunge_vec_f64_of(importance, 1));
 *  // importance[0] == 1 in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestRegressor_feature_importance(
    const datamunge_stats_RandomForestRegressor* model, datamunge_vec_f64 out);

/** @brief Full-forest training metrics.
 *  @par Example
 *  See datamunge_stats_RandomForestRegressor_diagnostics().
 */
typedef struct datamunge_stats_RandomForestRegressorDiagnostics {
  double r_squared; /**< One minus relative training squared error, or one for a constant response. */
  double rmse;      /**< Training root mean squared residual. */
} datamunge_stats_RandomForestRegressorDiagnostics;

/** @brief Computes diagnostic metrics on the complete training rows.
 *  @param model Fitted forest, or NULL.
 *  @return Metrics, or R squared of one and missing RMSE for NULL.
 *  @par Example
 *  @code
 *  const datamunge_stats_RandomForestRegressorDiagnostics d = datamunge_stats_RandomForestRegressor_diagnostics(model);
 *  // d.r_squared == 1 and d.rmse == 0 in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_RandomForestRegressorDiagnostics datamunge_stats_RandomForestRegressor_diagnostics(
    const datamunge_stats_RandomForestRegressor* model);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RANDOM_FOREST_REGRESSOR_H */
