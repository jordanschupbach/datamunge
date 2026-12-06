/** @file random_forest_classifier.h
 *  @brief Bagged classification trees, out-of-bag diagnostics and permutation importance.
 *
 *  The C++ formula and label adapter is in datamunge/stats/random_forest_classifier.hpp.
 */
#ifndef DATAMUNGE_STATS_RANDOM_FOREST_CLASSIFIER_H
#define DATAMUNGE_STATS_RANDOM_FOREST_CLASSIFIER_H

#include <datamunge/stats/decision_tree_classifier.h>

DATAMUNGE_C_BEGIN

/** @brief Controls tree growth and row sampling. */
typedef struct datamunge_stats_RandomForestClassifierOptions {
  size_t n_trees;            /**< Positive number of trees. */
  size_t max_depth;          /**< Positive depth cap per tree. */
  size_t min_samples_split;  /**< Minimum training rows needed to attempt a split. */
  size_t min_samples_leaf;   /**< Minimum training rows on either side of a split. */
  size_t max_features;       /**< Split candidates, or zero for max(1, floor(sqrt(p))) when p is positive. */
  datamunge_stats_SplitCriterion criterion; /**< Split impurity. */
  bool bootstrap;            /**< True for sampling with replacement. */
  double sample_fraction;    /**< Positive fraction of rows per bag. NaN uses the historical one-draw sample. */
  uint64_t seed;             /**< Seed for row draws and per-tree predictor sampling. */
} datamunge_stats_RandomForestClassifierOptions;

/** @brief Returns 100 Gini trees, depth 10, full bootstrap bags and automatic feature count.
 *  @return Default controls.
 */
DATAMUNGE_C_API datamunge_stats_RandomForestClassifierOptions datamunge_stats_RandomForestClassifierOptions_default(void);

/** @brief Checks forest-wide controls before resolving any training rows.
 *  @param options Controls, or NULL for defaults.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifierOptions_check(
    const datamunge_stats_RandomForestClassifierOptions* options);

/** @brief One bag's resolved design and its maps back to the forest.
 *  Views remain readable until the next callback invocation.
 */
typedef struct datamunge_stats_RandomForestClassifierBag {
  datamunge_cmat_f64 x;       /**< Numeric design for the bag. */
  datamunge_cvec_sz y;        /**< Class indices in the bag's class order. */
  datamunge_cvec_sz classes;  /**< Local-to-global class indices. */
  datamunge_cvec_sz columns;  /**< Local-to-global feature indices. SIZE_MAX denotes an unavailable feature. */
  datamunge_cvec_sz importance; /**< Global-to-local feature indices, SIZE_MAX when absent. */
  const datamunge_text* feature_names; /**< Optional local labels for validation errors. */
} datamunge_stats_RandomForestClassifierBag;

/** @brief Resolves a sampled bag, allowing a formula to select different classes and columns.
 *  @param user Borrowed caller state.
 *  @param tree Zero-based tree index.
 *  @param sample Complete training row indices in draw order.
 *  @param out Resolved bag or untouched when the callback fails.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT to retry the bag, or another status to stop.
 */
typedef datamunge_status (*datamunge_stats_RandomForestClassifierBagFn)(void* user, size_t tree,
    datamunge_cvec_sz sample, datamunge_stats_RandomForestClassifierBag* out);

/** @brief Immutable owned fitted classifier. */
typedef struct datamunge_stats_RandomForestClassifier datamunge_stats_RandomForestClassifier;

/** @brief Draws bags and trains class-index decision trees with out-of-bag evaluation.
 *  Bags that cannot fit a tree are retried up to 25 times. Raw tree predictions use the
 *  forest design projected onto each tree's corresponding feature indices.
 *  @param x Complete numeric design, copied by the fit.
 *  @param y Global class labels encoded from zero through classes - 1 in training order.
 *  @param classes Number of represented classes, at least two.
 *  @param options Optional controls.
 *  @param resolve Optional bag-specific design callback, or NULL for direct native fitting.
 *  @param user Callback context; ignored without a callback.
 *  @param out Receives the owned classifier, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          DATAMUNGE_RUNTIME_ERROR for exhausted retries, or a callback error.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2, 3};
 *  const size_t y[] = {0, 0, 1, 1};
 *  datamunge_stats_RandomForestClassifierOptions opts = datamunge_stats_RandomForestClassifierOptions_default();
 *  opts.n_trees = 3;
 *  opts.bootstrap = false;
 *  datamunge_stats_RandomForestClassifier* fit = NULL;
 *  datamunge_stats_RandomForestClassifier_create(datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_sz_of(y, 4), 2, &opts, NULL, NULL, &fit);
 *  datamunge_stats_RandomForestClassifier_free(fit);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_create(datamunge_cmat_f64 x, datamunge_cvec_sz y,
    size_t classes, const datamunge_stats_RandomForestClassifierOptions* options,
    datamunge_stats_RandomForestClassifierBagFn resolve, void* user, datamunge_stats_RandomForestClassifier** out);

/** @brief Releases a fitted forest and invalidates all borrowed views.
 *  @param model Fit, or NULL.
 */
DATAMUNGE_C_API void datamunge_stats_RandomForestClassifier_free(datamunge_stats_RandomForestClassifier* model);

/** @brief Borrowed fit and out-of-bag summaries in original training order. */
typedef struct datamunge_stats_RandomForestClassifierView {
  size_t n_trees;               /**< Number of fitted trees. */
  size_t max_features;          /**< Effective feature limit per split. */
  size_t predictors;            /**< Forest design columns. */
  size_t classes;               /**< Number of global encoded classes. */
  double accuracy;              /**< Resubstitution accuracy. */
  double oob_accuracy;          /**< Accuracy over rows with an out-of-bag vote, or NaN. */
  datamunge_cvec_sz fitted;     /**< Full-forest training predictions. */
  datamunge_cvec_sz oob_class;  /**< Out-of-bag predictions; SIZE_MAX denotes no vote. */
  datamunge_cvec_i32 oob_count; /**< Number of out-of-bag votes per training row. */
  datamunge_cvec_f64 oob_path;  /**< Out-of-bag accuracy after each tree. */
  datamunge_cvec_f64 oob_tree_accuracy; /**< Out-of-bag accuracy for each tree separately. */
  datamunge_cmat_f64 oob_class_error; /**< Per-class out-of-bag error, indexed by class then tree. */
  datamunge_cmat_sz training_leaves; /**< Training leaves, indexed by tree then observation. */
} datamunge_stats_RandomForestClassifierView;

/** @brief Borrows training diagnostics and leaf indices until the forest is freed.
 *  @param model Fitted forest or NULL.
 *  @return Borrowed view, or an empty view.
 */
DATAMUNGE_C_API datamunge_stats_RandomForestClassifierView datamunge_stats_RandomForestClassifier_view(
    const datamunge_stats_RandomForestClassifier* model);

/** @brief One borrowed learner and its sampling metadata. */
typedef struct datamunge_stats_RandomForestClassifierTree {
  const datamunge_stats_DecisionTreeClassifier* tree; /**< Fitted native classifier. */
  datamunge_cvec_sz classes;     /**< Local-to-global class indices. */
  datamunge_cvec_i32 in_bag;     /**< Draw count for every complete training row. */
  uint64_t random_seed;          /**< Feature seed for the successful bag. */
} datamunge_stats_RandomForestClassifierTree;

/** @brief Borrows a fitted learner and its bag membership.
 *  @param model Fitted forest.
 *  @param index Zero-based tree index.
 *  @return Borrowed learner, or an empty view if the index or forest is invalid.
 */
DATAMUNGE_C_API datamunge_stats_RandomForestClassifierTree datamunge_stats_RandomForestClassifier_tree(
    const datamunge_stats_RandomForestClassifier* model, size_t index);

/** @brief Predicts majority classes and optional vote shares for resolved rows.
 *  @param model Fitted forest.
 *  @param x Query design in global predictor order.
 *  @param classes Writable class indices, or a zero view.
 *  @param shares Writable votes divided by number of trees, indexed by row then class, or a zero view.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_predict(
    const datamunge_stats_RandomForestClassifier* model, datamunge_cmat_f64 x,
    datamunge_vec_sz classes, datamunge_mat_f64 shares);

/** @brief Evaluates a single row with each tree, optionally accumulating individual vote fractions.
 *  @param model Fitted forest.
 *  @param x Query features in global order.
 *  @param votes Writable tree votes, or a zero view.
 *  @param shares Writable class shares, or a zero view.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_tree_votes(
    const datamunge_stats_RandomForestClassifier* model, datamunge_cvec_f64 x, datamunge_vec_sz votes,
    datamunge_vec_f64 shares);

/** @brief Computes out-of-bag predictive votes and margins.
 *  @param model Fitted forest.
 *  @param shares Writable matrix indexed by observation then class, or a zero view.
 *         Rows without votes contain NaN.
 *  @param margins Writable true-class share minus the strongest rival, or a zero view.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_oob(
    const datamunge_stats_RandomForestClassifier* model, datamunge_mat_f64 shares, datamunge_vec_f64 margins);

/** @brief Breiman's forest strength and mean correlation estimates. */
typedef struct datamunge_stats_RandomForestStrength {
  double strength;        /**< Mean out-of-bag margin. */
  double margin_variance; /**< Population variance of the margins. */
  double mean_tree_sd;    /**< Mean tree standard deviation estimate. */
  double correlation;     /**< Margin variance divided by squared mean tree standard deviation. */
  double error_bound;     /**< Chebyshev upper bound on the error. */
  size_t rows;            /**< Number of rows with out-of-bag votes. */
} datamunge_stats_RandomForestStrength;

/** @brief Computes strength and correlation using the strongest out-of-bag rival per row.
 *  @param model Fitted forest.
 *  @param out Receives the diagnostic.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_strength_correlation(
    const datamunge_stats_RandomForestClassifier* model, datamunge_stats_RandomForestStrength* out);

/** @brief Computes weighted impurity importance and normalizes positive totals.
 *  @param model Fitted forest.
 *  @param importance Writable vector in global feature order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_feature_importance(
    const datamunge_stats_RandomForestClassifier* model, datamunge_vec_f64 importance);

/** @brief Computes out-of-bag mean decrease in accuracy under seeded feature permutations.
 *  @param model Fitted forest.
 *  @param seed Seed for permutations.
 *  @param importance Writable means in global feature order.
 *  @param standard_error Writable standard errors in global feature order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_permutation_importance(
    const datamunge_stats_RandomForestClassifier* model, uint64_t seed,
    datamunge_vec_f64 importance, datamunge_vec_f64 standard_error);

/** @brief Counts training predictions by actual and predicted class.
 *  @param model Fitted forest.
 *  @param out Writable square matrix indexed by actual then predicted class.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_confusion_matrix(
    const datamunge_stats_RandomForestClassifier* model, datamunge_mat_f64 out);

/** @brief Shades a two-feature plane by class and vote unanimity and overlays training points.
 *  @param model Fitted forest with two predictors.
 *  @param x Horizontal feature index.
 *  @param y Vertical feature index.
 *  @param features Two feature names in design order.
 *  @param classes Class names in global class order.
 *  @param resolution Cells per axis.
 *  @param limits Optional four-element box, or NULL for padded training limits.
 *  @param plot Writable plot builder.
 *  @return DATAMUNGE_OK or an error for invalid views, allocation failure, or plot failure.
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_RandomForestClassifier_plot_decision_regions(
    const datamunge_stats_RandomForestClassifier* model, size_t x, size_t y, const datamunge_text* features,
    const datamunge_text* classes, size_t resolution, const double* limits, datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RANDOM_FOREST_CLASSIFIER_H */
