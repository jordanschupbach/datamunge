/** @file knn_classifier.h
 *  @brief k-nearest-neighbour classification on complete numeric rows with integer class IDs.
 *
 *  Caller-owned outputs must be separate from the inputs. Class IDs follow the caller's
 *  label order. The C++ wrapper in datamunge/stats/knn_classifier.hpp supplies sorted names.
 */
#ifndef DATAMUNGE_STATS_KNN_CLASSIFIER_H
#define DATAMUNGE_STATS_KNN_CLASSIFIER_H

#include <datamunge/plot/plot.h>
#include <datamunge/stats/detail/knn_common.h>

DATAMUNGE_C_BEGIN

/** @brief Numeric nearest-neighbour classification settings. */
typedef struct datamunge_stats_KNNClassifierOptions {
  size_t k;                             /**< Maximum neighbours to consider, at least one. */
  datamunge_stats_DistanceMetric metric; /**< Euclidean or Manhattan distance. */
  bool weighted;                        /**< Inverse-distance votes if true, uniform votes otherwise. */
  bool standardize;                     /**< Scale differences by the population standard deviation. */
} datamunge_stats_KNNClassifierOptions;

/** @brief Borrows model inputs, with one class code per complete training row. */
typedef struct datamunge_stats_KNNClassifier {
  datamunge_cmat_f64 predictors;               /**< Raw predictor values. */
  datamunge_cvec_sz classes;                   /**< Zero-based class codes for the training rows. */
  size_t class_count;                          /**< Number of classes, at least two. */
  datamunge_stats_KNNClassifierOptions options; /**< Voting and scaling settings. */
} datamunge_stats_KNNClassifier;

/** @brief Caller-owned feature outputs from fitting. */
typedef struct datamunge_stats_KNNClassifierScaling {
  size_t size;         /**< Elements in each array, at least the feature count. */
  double* mean;        /**< Fitted means. */
  double* scale;       /**< Fitted population scales. */
  double* ss;          /**< Centred sums of squares for leave-one-out scaling. */
  double* multipliers; /**< Inverse scales for prediction. */
  double* minimum;     /**< Smallest training value in each feature. */
  double* maximum;     /**< Largest training value in each feature. */
} datamunge_stats_KNNClassifierScaling;

/** @brief Fits the feature transformations and classifies each training row with itself left out.
 *  @param model Aligned numeric predictors and class IDs.
 *  @param scaling Caller-owned feature buffers populated by fitting.
 *  @param fitted Caller-owned class IDs, one slot per training row.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 8, 9};
 *  const size_t y[] = {0, 0, 1, 1};
 *  const datamunge_stats_KNNClassifier model = {datamunge_cmat_f64_of(x, 4, 1), datamunge_cvec_sz_of(y, 4),
 *      2, {1, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, false, false}};
 *  double mean, scale, ss, multiplier, lower, upper;
 *  size_t fitted[4];
 *  datamunge_stats_KNNClassifier_fit(&model,
 *      (datamunge_stats_KNNClassifierScaling){1, &mean, &scale, &ss, &multiplier, &lower, &upper},
 *      datamunge_vec_sz_of(fitted, 4)); // fitted = {0, 0, 1, 1}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_fit(const datamunge_stats_KNNClassifier* model,
    datamunge_stats_KNNClassifierScaling scaling, datamunge_vec_sz fitted);

/** @brief Predicts class IDs and, optionally, one row of vote shares for each query.
 *  @param model Borrowed training sample and voting settings.
 *  @param multipliers Fitted inverse scales, one per feature.
 *  @param query Complete query points in training feature order.
 *  @param classes Caller-owned class IDs, one slot per query.
 *  @param shares Optional per-query output views with room for model->class_count values each.
 *  @param share_count Number of views. Zero omits the individual shares.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double query[] = {8.5};
 *  size_t prediction;
 *  datamunge_stats_KNNClassifier_predict(&model, datamunge_cvec_f64_of(&multiplier, 1),
 *      datamunge_cmat_f64_of(query, 1, 1), datamunge_vec_sz_of(&prediction, 1), NULL, 0); // prediction = 1
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_predict(const datamunge_stats_KNNClassifier* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, datamunge_vec_sz classes,
    const datamunge_vec_f64* shares, size_t share_count);

/** @brief Gets the training-row indices and fitted distances of each query's nearest neighbours.
 *  @param model Borrowed training sample and voting settings.
 *  @param multipliers Fitted inverse scales.
 *  @param query Complete query points in training feature order.
 *  @param out One output record per query; room for min(k, training rows) neighbours.
 *  @param output_count Number of records available.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const double query[] = {8.5};
 *  size_t row; double distance;
 *  const datamunge_stats_KNNNeighborOutput out = {datamunge_vec_sz_of(&row, 1), datamunge_vec_f64_of(&distance, 1)};
 *  datamunge_stats_KNNClassifier_kneighbors(&model, datamunge_cvec_f64_of(&multiplier, 1),
 *      datamunge_cmat_f64_of(query, 1, 1), &out, 1); // row = 2, distance = 0.5
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_kneighbors(const datamunge_stats_KNNClassifier* model,
    datamunge_cvec_f64 multipliers, datamunge_cmat_f64 query, const datamunge_stats_KNNNeighborOutput* out,
    size_t output_count);

/** @brief Borrowed fitted features used for leave-one-out scaling. */
typedef struct datamunge_stats_KNNClassifierLooScaling {
  size_t size;         /**< Elements in each array. */
  const double* mean;  /**< Fitted means. */
  const double* scale; /**< Fitted population scales. */
  const double* ss;    /**< Centred sums of squares. */
} datamunge_stats_KNNClassifierLooScaling;

/** @brief Evaluates leave-one-out accuracy for each neighbour count up to max_k.
 *  @param model Borrowed training sample and voting settings.
 *  @param scaling Fitted feature summaries.
 *  @param max_k Positive upper bound, capped at training rows minus one.
 *  @param out One output slot per evaluated neighbour count, in increasing order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double path[2];
 *  datamunge_stats_KNNClassifier_loo_accuracy_path(&model,
 *      (datamunge_stats_KNNClassifierLooScaling){1, &mean, &scale, &ss}, 2, datamunge_vec_f64_of(path, 2));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_loo_accuracy_path(
    const datamunge_stats_KNNClassifier* model, datamunge_stats_KNNClassifierLooScaling scaling,
    size_t max_k, datamunge_vec_f64 out);

/** @brief Counts the training classifications that agree with their observed IDs.
 *  @param actual Nonempty observed class IDs.
 *  @param fitted Aligned leave-one-out class IDs.
 *  @param out Receives the fraction equal.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid views.
 *  @par Example
 *  @code
 *  double accuracy;
 *  datamunge_stats_KNNClassifier_training_accuracy(model.classes, datamunge_cvec_sz_of(fitted, 4), &accuracy);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_training_accuracy(datamunge_cvec_sz actual,
    datamunge_cvec_sz fitted, double* out);

/** @brief Counts observed and predicted class pairs by class ID.
 *  @param actual Nonempty observed IDs.
 *  @param fitted Aligned predicted IDs.
 *  @param out Square, caller-owned matrix, one row and column per class. Rows are observed classes.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid IDs or views.
 *  @par Example
 *  @code
 *  double cells[4];
 *  datamunge_stats_KNNClassifier_confusion_matrix(model.classes, datamunge_cvec_sz_of(fitted, 4),
 *      datamunge_mat_f64_of(cells, 2, 2)); // diagonal counts are both 2
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_confusion_matrix(datamunge_cvec_sz actual,
    datamunge_cvec_sz fitted, datamunge_mat_f64 out);

/** @brief Coordinate lookup for a classification scatter plot.
 *  @param row Input row position.
 *  @param user Borrowed callback context.
 *  @param x Writes the horizontal coordinate if the row is present.
 *  @param y Writes the vertical coordinate if the row is present.
 *  @param present True when both coordinates are available.
 *  @return DATAMUNGE_OK or a failure to propagate to the caller.
 */
typedef datamunge_status (*datamunge_stats_KNNCoordinatesFn)(size_t row, void* user, double* x, double* y, bool* present);

/** @brief Inputs to a classification scatter plot with fitted class labels. */
typedef struct datamunge_stats_KNNClassificationPlot {
  datamunge_cvec_sz actual;                      /**< Observed IDs; SIZE_MAX for missing, class_count for unseen. */
  datamunge_cvec_sz predicted;                   /**< Aligned IDs; SIZE_MAX for missing or suppressed prediction. */
  const datamunge_text* classes;                 /**< Labels in class-ID order. */
  size_t class_count;                            /**< Number of labels. */
  datamunge_stats_KNNCoordinatesFn coordinates;   /**< Supplies raw plot coordinates for visible rows. */
  void* user;                                    /**< Callback context. */
  datamunge_text x_label;                         /**< Horizontal feature name. */
  datamunge_text y_label;                         /**< Vertical feature name. */
} datamunge_stats_KNNClassificationPlot;

/** @brief Draws observed classes and highlights predictions that disagree with them.
 *  @param plot Destination plot builder.
 *  @param input Borrowed plot inputs and coordinate callback.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a callback/builder error.
 *  @par Example
 *  @code
 *  datamunge_stats_KNNClassifier_plot_classification(builder, &classification);
 *  // classification borrows the plotted labels and the coordinate callback.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_plot_classification(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_KNNClassificationPlot* input);

/** @brief Controls the decision surface and its training point overlay. */
typedef struct datamunge_stats_KNNDecisionPlot {
  size_t x_feature;                /**< Index of the horizontal feature. */
  size_t y_feature;                /**< Index of the vertical feature. */
  size_t resolution;               /**< Grid cells per axis (at least two are used). */
  const double* limits;            /**< Optional bounds [x_min, x_max, y_min, y_max], or NULL. */
  datamunge_cvec_f64 minimum;       /**< Fitted feature minima for automatic limits. */
  datamunge_cvec_f64 maximum;       /**< Fitted feature maxima for automatic limits. */
  const datamunge_text* classes;    /**< Class labels in model order. */
  size_t class_count;              /**< Number of class labels. */
  datamunge_text x_label;           /**< Horizontal axis label. */
  datamunge_text y_label;           /**< Vertical axis label. */
} datamunge_stats_KNNDecisionPlot;

/** @brief Draws prediction regions for a two-feature classifier and overlays the training data.
 *  @param plot Destination plot builder.
 *  @param model Borrowed fitted sample and settings.
 *  @param multipliers Fitted inverse scales.
 *  @param input Selected axes, labels and plotting bounds.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a builder error.
 *  @par Example
 *  @code
 *  datamunge_stats_KNNClassifier_plot_decision_regions(builder, &model, multipliers, &decision);
 *  // decision supplies the two features of the fitted model and their display labels.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_KNNClassifier_plot_decision_regions(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_KNNClassifier* model, datamunge_cvec_f64 multipliers, const datamunge_stats_KNNDecisionPlot* input);

/** @brief Computes binary large-sample error with a fair coin for tied votes.
 *  @param eta Class-one probability in [0, 1].
 *  @param k Positive number of neighbours.
 *  @param out Receives the error probability.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid inputs.
 *  @par Example
 *  @code
 *  double risk;
 *  datamunge_stats_knn_asymptotic_risk(0.2, 1, &risk); // risk = 0.32
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_knn_asymptotic_risk(double eta, size_t k, double* out);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_KNN_CLASSIFIER_H */
