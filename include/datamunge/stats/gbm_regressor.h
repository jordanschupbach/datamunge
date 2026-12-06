/** @file gbm_regressor.h
 *  @brief Squared-error gradient boosting on resolved numeric designs.
 *
 *  The formula and DataFrame interface is in datamunge/stats/gbm_regressor.hpp.
 */
#ifndef DATAMUNGE_STATS_GBM_REGRESSOR_H
#define DATAMUNGE_STATS_GBM_REGRESSOR_H

#include <datamunge/stats/decision_tree_regressor.h>

DATAMUNGE_C_BEGIN

/** @brief Regression tree boosting and subsampling controls.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_create().
 */
typedef struct datamunge_stats_GBMRegressorOptions {
  size_t n_trees;          /**< Positive number of boosting rounds. */
  double learning_rate;    /**< Multiplier applied to each residual tree prediction. */
  size_t max_depth;        /**< Positive weak learner depth cap. */
  size_t min_samples_split;/**< Minimum node size to attempt a split. */
  size_t min_samples_leaf; /**< Minimum sample count per child. */
  double subsample;        /**< Fraction in (0, 1] sampled without replacement each round; NaN uses all rows. */
  uint64_t seed;           /**< SplitMix64 seed for row sampling. */
} datamunge_stats_GBMRegressorOptions;

/** @brief Returns 100 rounds, learning rate 0.1, depth 3, split size 2, leaf size 1, all rows, and seed 42.
 *  @return Default options.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_create().
 */
DATAMUNGE_C_API datamunge_stats_GBMRegressorOptions datamunge_stats_GBMRegressorOptions_default(void);

/** @brief Checks the number of rounds and the sampling fraction.
 *  Tree-specific controls are checked when fitting the weak learner.
 *  @param options Controls, or NULL for defaults.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_create().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GBMRegressorOptions_check(const datamunge_stats_GBMRegressorOptions* options);

/** @brief Immutable owned fitted ensemble.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_create().
 */
typedef struct datamunge_stats_GBMRegressor datamunge_stats_GBMRegressor;

/** @brief Fits residual trees from an initial constant equal to the training response mean.
 *  Subsampling draws max(1, round(subsample * rows)) training rows and restores their original
 *  order before fitting. Every round updates scores and mean squared error on all training rows.
 *  @param x Resolved design with at least one row and one predictor.
 *  @param y Responses in training row order.
 *  @param options Optional controls copied into the fit, or NULL for defaults.
 *  @param out Receives an owned model on success, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 3}, y[] = {0, 0, 4, 4};
 *  datamunge_stats_GBMRegressorOptions opt = datamunge_stats_GBMRegressorOptions_default();
 *  opt.n_trees = 2;
 *  opt.learning_rate = 0.5;
 *  datamunge_stats_GBMRegressor* fit = NULL;
 *  datamunge_stats_GBMRegressor_create(datamunge_cmat_f64_of(x, 4, 1), datamunge_cvec_f64_of(y, 4), &opt, &fit);
 *  // The full fit predicts 0.5, 0.5, 3.5, 3.5.
 *  datamunge_stats_GBMRegressor_free(fit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GBMRegressor_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_GBMRegressorOptions* options, datamunge_stats_GBMRegressor** out);

/** @brief Releases the ensemble and invalidates borrowed results.
 *  @param model Owned fit, or NULL.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_create().
 */
DATAMUNGE_C_API void datamunge_stats_GBMRegressor_free(datamunge_stats_GBMRegressor* model);

/** @brief Borrowed fit details, valid until the model is freed.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_view().
 */
typedef struct datamunge_stats_GBMRegressorView {
  size_t predictors;                   /**< Number of resolved design columns. */
  double initial_prediction;           /**< Mean training response, used at prefix zero. */
  datamunge_cvec_f64 fitted;            /**< Full fit on the original training rows. */
  datamunge_cvec_f64 training_deviance; /**< Training MSE after each round. Its size is the number of trees. */
} datamunge_stats_GBMRegressorView;

/** @brief Borrows full-fit predictions and per-round training error.
 *  @param model Fitted ensemble, or NULL.
 *  @return Borrowed results, or zero-initialized values for NULL.
 *  @par Example
 *  @code
 *  const datamunge_stats_GBMRegressorView view = datamunge_stats_GBMRegressor_view(fit);
 *  // view.initial_prediction == 2 and view.training_deviance.data[1] == 0.25 in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_GBMRegressorView datamunge_stats_GBMRegressor_view(const datamunge_stats_GBMRegressor* model);

/** @brief Borrows one weak learner for inspection or direct prediction of unscaled residuals.
 *  @param model Fitted ensemble.
 *  @param round Zero-based learner index.
 *  @return Tree valid while the ensemble lives, or NULL if the model or index is invalid.
 *  @par Example
 *  @code
 *  const datamunge_stats_DecisionTreeRegressor* tree = datamunge_stats_GBMRegressor_tree(fit, 0);
 *  // In the create example the residual tree's first fitted value is -2.
 *  @endcode
 */
DATAMUNGE_C_API const datamunge_stats_DecisionTreeRegressor* datamunge_stats_GBMRegressor_tree(
    const datamunge_stats_GBMRegressor* model, size_t round);

/** @brief Predicts with the entire ensemble.
 *  @param model Fitted ensemble.
 *  @param x Prediction rows in training column order.
 *  @param out Writable, one prediction per row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible views, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_staged_predict().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GBMRegressor_predict(const datamunge_stats_GBMRegressor* model,
    datamunge_cmat_f64 x, datamunge_vec_f64 out);

/** @brief Evaluates requested prefixes in one boosting pass, in arbitrary order and with duplicates.
 *  @param model Fitted ensemble.
 *  @param x Prediction rows in training column order.
 *  @param rounds Prefix sizes, each from zero through the number of trees.
 *  @param out Writable matrix indexed by requested prefix and then observation.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid prefix or shape, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double query[] = {0, 3};
 *  const size_t stages[] = {2, 0, 1};
 *  double scores[6];
 *  datamunge_stats_GBMRegressor_staged_predict(fit, datamunge_cmat_f64_of(query, 2, 1),
 *      datamunge_cvec_sz_of(stages, 3), datamunge_mat_f64_of(scores, 3, 2));
 *  // In the create example scores[] is {0.5, 3.5, 2, 2, 1, 3}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GBMRegressor_staged_predict(const datamunge_stats_GBMRegressor* model,
    datamunge_cmat_f64 x, datamunge_cvec_sz rounds, datamunge_mat_f64 out);

/** @brief Averages the individual trees' normalized feature importances.
 *  Unsplit trees contribute zeros, so the resulting values can sum to less than one.
 *  @param model Fitted ensemble.
 *  @param out Writable vector in training column order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an incompatible output, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double importance[1];
 *  datamunge_stats_GBMRegressor_feature_importance(fit, datamunge_vec_f64_of(importance, 1));
 *  // importance[0] == 1 in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GBMRegressor_feature_importance(
    const datamunge_stats_GBMRegressor* model, datamunge_vec_f64 out);

/** @brief Training fit metrics for the final boosting round.
 *  @par Example
 *  See datamunge_stats_GBMRegressor_diagnostics().
 */
typedef struct datamunge_stats_GBMRegressorDiagnostics {
  double r_squared; /**< One minus relative squared error, or one for a constant response. */
  double rmse;      /**< Root mean squared residual in response units. */
} datamunge_stats_GBMRegressorDiagnostics;

/** @brief Computes goodness of fit on the original training rows.
 *  @param model Fitted ensemble, or NULL.
 *  @return Training metrics, or R squared of one and missing RMSE for NULL.
 *  @par Example
 *  @code
 *  const datamunge_stats_GBMRegressorDiagnostics diagnostics = datamunge_stats_GBMRegressor_diagnostics(fit);
 *  // diagnostics.rmse == 0.5 in the create example.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_GBMRegressorDiagnostics datamunge_stats_GBMRegressor_diagnostics(
    const datamunge_stats_GBMRegressor* model);

/** @brief Adds the mean squared training error line against one-based boosting rounds.
 *  @param model Fitted ensemble.
 *  @param plot Writable plot builder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a plot builder error.
 *  @par Example
 *  @code
 *  datamunge_plot_RPlot* plot = NULL;
 *  datamunge_plot_RPlot_create(&plot);
 *  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
 *  datamunge_stats_GBMRegressor_plot_training_deviance(fit, &builder);
 *  datamunge_plot_RPlot_free(plot);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_GBMRegressor_plot_training_deviance(
    const datamunge_stats_GBMRegressor* model, datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GBM_REGRESSOR_H */
