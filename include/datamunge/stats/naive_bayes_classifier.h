/** @file naive_bayes_classifier.h
 *  @brief Gaussian and smoothed categorical naïve Bayes with exact leave-one-out diagnostics.
 *
 *  Numeric columns use their raw values. Categorical columns use zero-based
 *  level indices supplied as doubles. C++: datamunge/stats/naive_bayes_classifier.hpp.
 */
#ifndef DATAMUNGE_STATS_NAIVE_BAYES_CLASSIFIER_H
#define DATAMUNGE_STATS_NAIVE_BAYES_CLASSIFIER_H

#include <datamunge/plot/class_regions.h>

DATAMUNGE_C_BEGIN

/** @brief Smoothing and prior controls, borrowed during fitting. */
typedef struct datamunge_stats_NaiveBayesClassifierOptions {
  double laplace_smoothing; /**< Nonnegative additive categorical smoothing. */
  double var_smoothing;     /**< Share of the largest overall population variance. */
  datamunge_cvec_f64 priors; /**< Positive probabilities summing to one, or empty for empirical priors. */
} datamunge_stats_NaiveBayesClassifierOptions;

/** @brief Immutable fitted model. Release with datamunge_stats_NaiveBayesClassifier_free().
 *  @par Example
 *  See datamunge_stats_NaiveBayesClassifier_fit().
 */
typedef struct datamunge_stats_NaiveBayesClassifier datamunge_stats_NaiveBayesClassifier;

/** @brief Borrowed fit statistics, valid while the model lives. */
typedef struct datamunge_stats_NaiveBayesTraining {
  datamunge_cvec_f64 priors;       /**< Prior probabilities in class order. */
  datamunge_cvec_sz actual;       /**< Label indices in complete training row order. */
  datamunge_cvec_sz fitted;       /**< Resubstitution class indices. */
  datamunge_cvec_sz loo_fitted;   /**< Predictions from the corresponding deleted-row fits. */
  double variance_floor;         /**< Floor added to each fitted Gaussian variance. */
} datamunge_stats_NaiveBayesTraining;

/** @brief Gaussian and categorical parameter report values. */
typedef struct datamunge_stats_NaiveBayesParameter {
  double count;    /**< Class size for a Gaussian, or within-class level count. */
  double mean;     /**< Gaussian mean, or zero for a categorical parameter. */
  double sd;       /**< Gaussian standard deviation including the floor, or zero for a categorical parameter. */
  double probability; /**< Smoothed level probability, or zero for a Gaussian. */
} datamunge_stats_NaiveBayesParameter;

/** @brief Returns defaults of Laplace smoothing 1 and a relative variance floor of 1e-9.
 *  @return Default controls with empirical class priors.
 *  @par Example
 *  See datamunge_stats_NaiveBayesClassifier_fit().
 */
DATAMUNGE_C_API datamunge_stats_NaiveBayesClassifierOptions datamunge_stats_NaiveBayesClassifierOptions_default(void);

/** @brief Validates controls before resolving training data.
 *  @param options Training options.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing options or negative or NaN Laplace smoothing.
 *  @par Example
 *  See datamunge_stats_NaiveBayesClassifier_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifierOptions_check(
    const datamunge_stats_NaiveBayesClassifierOptions* options);

/** @brief Fits numeric and/or categorical predictors, retaining per-row fit and leave-one-out predictions.
 *  @param x Complete resolved rows in input feature order.
 *  @param y A zero-based class index per row. Each class must appear in y.
 *  @param levels Level count per column, with zero for numeric predictors.
 *  @param classes Number of distinct class indices, at least two.
 *  @param options Smoothing and prior controls, or NULL to use defaults.
 *  @param out Receives an owning pointer, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible inputs,
 *          DATAMUNGE_RUNTIME_ERROR when there are no complete rows,
 *          DATAMUNGE_LENGTH_ERROR for an oversized input, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double x[] = {-2, 0, -1, 0, 1, 1, 2, 1};
 *  size_t y[] = {0, 0, 1, 1}, levels[] = {0, 2};
 *  datamunge_stats_NaiveBayesClassifier* model = NULL;
 *  datamunge_stats_NaiveBayesClassifier_fit(datamunge_cmat_f64_of(x, 4, 2),
 *      datamunge_cvec_sz_of(y, 4), datamunge_cvec_sz_of(levels, 2), 2, NULL, &model);
 *  datamunge_stats_NaiveBayesClassifier_free(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifier_fit(
    datamunge_cmat_f64 x, datamunge_cvec_sz y, datamunge_cvec_sz levels, size_t classes,
    const datamunge_stats_NaiveBayesClassifierOptions* options, datamunge_stats_NaiveBayesClassifier** out);

/** @brief Releases a model, accepting NULL.
 *  @param model Owned model.
 *  @par Example
 *  See datamunge_stats_NaiveBayesClassifier_fit().
 */
DATAMUNGE_C_API void datamunge_stats_NaiveBayesClassifier_free(datamunge_stats_NaiveBayesClassifier* model);

/** @brief Returns borrowed class priors, training row predictions and the variance floor.
 *  @param model Live fitted model.
 *  @return Training diagnostics, valid while the model lives.
 *  @par Example
 *  @code
 *  datamunge_stats_NaiveBayesTraining fit = datamunge_stats_NaiveBayesClassifier_training(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_NaiveBayesTraining datamunge_stats_NaiveBayesClassifier_training(
    const datamunge_stats_NaiveBayesClassifier* model);

/** @brief Writes resubstitution counts, with true classes in rows and predicted classes in columns.
 *  @param model Live fitted model.
 *  @param out Square output view with one row and column per class.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an incompatible output.
 *  @par Example
 *  @code
 *  double counts[4];
 *  datamunge_stats_NaiveBayesClassifier_confusion_matrix(model, datamunge_mat_f64_of(counts, 2, 2));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifier_confusion_matrix(
    const datamunge_stats_NaiveBayesClassifier* model, datamunge_mat_f64 out);

/** @brief Reports the resubstitution or exact leave-one-out accuracy.
 *  @param model Live fitted model.
 *  @param loo Nonzero for leave-one-out accuracy.
 *  @return Fraction of correctly classified training rows.
 *  @par Example
 *  @code
 *  double accuracy = datamunge_stats_NaiveBayesClassifier_accuracy(model, 1);
 *  @endcode
 */
DATAMUNGE_C_API double datamunge_stats_NaiveBayesClassifier_accuracy(
    const datamunge_stats_NaiveBayesClassifier* model, int loo);

/** @brief Reads one Gaussian or categorical parameter as displayed in the parameter tables.
 *  @param model Live fitted model.
 *  @param feature Zero-based predictor index.
 *  @param label Zero-based class index.
 *  @param level A categorical level index, or zero for a Gaussian.
 *  @param out Receives the displayed parameter fields.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid indices or a missing output.
 *  @par Example
 *  @code
 *  datamunge_stats_NaiveBayesParameter parameter;
 *  datamunge_stats_NaiveBayesClassifier_parameter(model, 0, 0, 0, &parameter);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifier_parameter(
    const datamunge_stats_NaiveBayesClassifier* model, size_t feature, size_t label, size_t level,
    datamunge_stats_NaiveBayesParameter* out);

/** @brief Predicts the class and posterior distribution of each complete row.
 *  Uses the first class on ties. Zero probabilities in unsmoothed tables
 *  may make every class impossible, yielding NaN posteriors and index zero.
 *  If a category code is invalid, the preceding rows may already be written.
 *  @param model Fitted model.
 *  @param x Encoded predictor rows in training feature order.
 *  @param probabilities Output of shape x.rows by class count, or an all-zero view to omit.
 *  @param labels Output class indices in row order, or an all-zero view to omit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid view or category code,
 *          or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  size_t predicted[4];
 *  datamunge_stats_NaiveBayesClassifier_predict(model, datamunge_cmat_f64_of(x, 4, 2),
 *      (datamunge_mat_f64){0}, datamunge_vec_sz_of(predicted, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifier_predict(
    const datamunge_stats_NaiveBayesClassifier* model, datamunge_cmat_f64 x, datamunge_mat_f64 probabilities,
    datamunge_vec_sz labels);

/** @brief Decomposes a row's evidence into prior, predictor likelihoods, joint and posterior.
 *  @param model Fitted model.
 *  @param x One complete encoded predictor row.
 *  @param out Output with predictors + 3 rows and one column per class. Row 0 is the log prior,
 *             followed by log likelihoods in feature order, the log joint, and the posterior.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid view or category code,
 *          or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double values[10];
 *  datamunge_stats_NaiveBayesClassifier_posterior_terms(model, datamunge_cvec_f64_of(x, 2),
 *      datamunge_mat_f64_of(values, 5, 2));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifier_posterior_terms(
    const datamunge_stats_NaiveBayesClassifier* model, datamunge_cvec_f64 x, datamunge_mat_f64 out);

/** @brief Supplies raw, possibly missing plot coordinates for a row.
 *  @param row Original plot row index.
 *  @param user Context passed to the plot builder.
 *  @param x Receives the horizontal coordinate when present.
 *  @param y Receives the vertical coordinate when present.
 *  @param present Receives true when both coordinates are available.
 *  @return DATAMUNGE_OK or a status propagated by the plot builder.
 */
typedef datamunge_status (*datamunge_stats_NaiveBayesCoordinatesFn)(
    size_t row, void* user, double* x, double* y, bool* present);

/** @brief Inputs to a classification scatter plot. */
typedef struct datamunge_stats_NaiveBayesScatter {
  datamunge_cvec_sz actual;    /**< True indices, SIZE_MAX for missing, or class_count for unseen. */
  datamunge_cvec_sz predicted; /**< Predicted indices, or SIZE_MAX for missing. */
  const datamunge_text* classes; /**< Label names in class order. */
  size_t class_count;         /**< Number of labels. */
  datamunge_stats_NaiveBayesCoordinatesFn coordinates; /**< Callback for displayed rows. */
  void* user;                 /**< Callback context. */
  datamunge_text x_label;      /**< Horizontal axis label. */
  datamunge_text y_label;      /**< Vertical axis label. */
} datamunge_stats_NaiveBayesScatter;

/** @brief Draws labeled observations and marks disagreeing predictions.
 *  @param input Borrowed labels and coordinate source.
 *  @param plot Writable plot builder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY, or a callback or plot builder error.
 *  @par Example
 *  @code
 *  datamunge_stats_NaiveBayesClassifier_plot_classification(&scatter, &builder);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifier_plot_classification(
    const datamunge_stats_NaiveBayesScatter* input, datamunge_plot_PlotBuilder* plot);

/** @brief Draws the decision regions of a two-numeric-predictor fit and its training points.
 *  @param model Live fitted model.
 *  @param x_feature Horizontal predictor index (0 or 1).
 *  @param y_feature Vertical predictor index, distinct from x_feature.
 *  @param names Two predictor names in design order.
 *  @param labels Class labels in class order.
 *  @param resolution Grid cells per axis, at least two after clamping.
 *  @param limits Optional [x_min, x_max, y_min, y_max], or NULL for padded training limits.
 *  @param plot Writable plot builder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a plot builder failure.
 *  @par Example
 *  @code
 *  datamunge_stats_NaiveBayesClassifier_plot_decision_regions(
 *      two_numeric_model, 0, 1, names, classes, 50, NULL, &builder);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_NaiveBayesClassifier_plot_decision_regions(
    const datamunge_stats_NaiveBayesClassifier* model, size_t x_feature, size_t y_feature, const datamunge_text names[2],
    const datamunge_text* labels, size_t resolution, const double* limits, datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END
#endif
