/** @file mlp_classifier.h
 *  @brief Mini-batch feed-forward classifier over complete, resolved numeric predictor rows.
 *
 *  C++: datamunge/stats/mlp_classifier.hpp adapts formulas and DataFrames.
 */
#ifndef DATAMUNGE_STATS_MLP_CLASSIFIER_H
#define DATAMUNGE_STATS_MLP_CLASSIFIER_H

#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Hidden-layer nonlinearity. The output always uses softmax. */
typedef enum datamunge_stats_MLPActivation {
  DATAMUNGE_STATS_MLP_RELU,    /**< Rectified linear unit. */
  DATAMUNGE_STATS_MLP_TANH,    /**< Hyperbolic tangent. */
  DATAMUNGE_STATS_MLP_SIGMOID  /**< Logistic sigmoid. */
} datamunge_stats_MLPActivation;

/** @brief Training controls, borrowed during fitting. */
typedef struct datamunge_stats_MLPClassifierOptions {
  datamunge_cvec_sz hidden;                /**< Hidden widths in input-to-output order, possibly empty. */
  datamunge_stats_MLPActivation activation; /**< Hidden nonlinearity. */
  double learning_rate;                   /**< Gradient step size. */
  size_t max_epochs;                      /**< Number of complete passes. */
  size_t batch_size;                      /**< Mini-batch size, or zero for all rows. */
  double l2;                              /**< Weight penalty. */
  uint64_t seed;                          /**< Seed for the built-in random stream. */
  int standardize;                        /**< Center and scale input when nonzero. */
} datamunge_stats_MLPClassifierOptions;

/** @brief Optional initialization and permutation stream, borrowed by fit.
 *
 *  The two callbacks share user context. A supplied stream must implement both
 *  callbacks. Use NULL in fit to use the native MT19937-64 stream.
 */
typedef struct datamunge_stats_MLPRandom {
  void* user; /**< User context. */
  /** @brief Initializes one layer using centered normal draws with the supplied deviation. */
  datamunge_status (*initialize)(void* user, double deviation, double* weights, size_t count);
  /** @brief Permutes the current array of row indices in place, preserving its contents. */
  datamunge_status (*shuffle)(void* user, size_t* rows, size_t count);
} datamunge_stats_MLPRandom;

/** @brief Immutable fitted classifier, released with datamunge_stats_MLPClassifier_free(). */
typedef struct datamunge_stats_MLPClassifier datamunge_stats_MLPClassifier;

/** @brief Borrows fitted training diagnostics for the life of the model. */
typedef struct datamunge_stats_MLPTraining {
  datamunge_cvec_sz architecture; /**< Layer widths including input and output. */
  datamunge_cvec_f64 loss;        /**< Mean cross-entropy after each epoch. */
  datamunge_cvec_sz fitted;       /**< Training row class indices, first class on ties. */
  datamunge_cmat_f64 confusion;  /**< Actual class by predicted class. */
  size_t parameters;            /**< Trainable weights and biases. */
  size_t correct;               /**< Number of correct predictions on training data. */
  int converged;                /**< True for one epoch or a final loss change below 1e-5. */
} datamunge_stats_MLPTraining;

/** @brief Returns default training controls.
 *  @return Controls with one 16-unit ReLU layer, 400 epochs, rate 0.05,
 *          batch size 32, no L2, seed 42 and standardization enabled.
 *  @par Example
 *  @code
 *  datamunge_stats_MLPClassifierOptions options = datamunge_stats_MLPClassifierOptions_default();
 *  options.max_epochs = 80;
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_MLPClassifierOptions datamunge_stats_MLPClassifierOptions_default(void);

/** @brief Checks controls before resolving training data.
 *  @param options Training controls.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an unknown activation,
 *          a nonpositive learning rate, zero epochs, or a missing argument.
 *  @par Example
 *  See datamunge_stats_MLPClassifier_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_MLPClassifierOptions_check(
    const datamunge_stats_MLPClassifierOptions* options);

/** @brief Fits the network with softmax cross-entropy and batch-averaged SGD.
 *  @param x Resolved predictors with at least one row and column.
 *  @param y Class index per row in [0, classes).
 *  @param classes Number of classes, at least two.
 *  @param options Training controls.
 *  @param random Optional compatibility stream or NULL for native draws.
 *  @param out Receives an owning pointer on success, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible inputs,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a callback failure.
 *  @par Example
 *  @code
 *  double x[] = {-2, -1, 1, 2};
 *  size_t y[] = {0, 0, 1, 1};
 *  datamunge_stats_MLPClassifierOptions o = datamunge_stats_MLPClassifierOptions_default();
 *  datamunge_stats_MLPClassifier* model = NULL;
 *  datamunge_stats_MLPClassifier_fit(datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_sz_of(y, 4), 2, &o, NULL, &model);
 *  datamunge_stats_MLPClassifier_free(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_MLPClassifier_fit(
    datamunge_cmat_f64 x, datamunge_cvec_sz y, size_t classes, const datamunge_stats_MLPClassifierOptions* options,
    const datamunge_stats_MLPRandom* random, datamunge_stats_MLPClassifier** out);

/** @brief Releases a fitted model, accepting NULL.
 *  @param model Model to release.
 *  @par Example
 *  See datamunge_stats_MLPClassifier_fit().
 */
DATAMUNGE_C_API void datamunge_stats_MLPClassifier_free(datamunge_stats_MLPClassifier* model);

/** @brief Returns borrowed training diagnostics.
 *  @param model Live fitted classifier.
 *  @return Observations, layer widths, loss, confusion and fit statistics.
 *  @par Example
 *  @code
 *  datamunge_stats_MLPTraining fit = datamunge_stats_MLPClassifier_training(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_MLPTraining datamunge_stats_MLPClassifier_training(
    const datamunge_stats_MLPClassifier* model);

/** @brief Returns the fraction of correctly fitted training rows.
 *  @param model Live fitted classifier.
 *  @return A fraction between zero and one.
 *  @par Example
 *  @code
 *  double training_accuracy = datamunge_stats_MLPClassifier_training_accuracy(model);
 *  @endcode
 */
DATAMUNGE_C_API double datamunge_stats_MLPClassifier_training_accuracy(const datamunge_stats_MLPClassifier* model);

/** @brief Computes class probabilities and/or predicted indices for resolved rows.
 *  @param model Trained classifier.
 *  @param x Raw resolved design in training feature order, possibly strided.
 *  @param probabilities Output of shape x.rows by class count, or an all-zero view to omit.
 *  @param labels Output of length x.rows, or an all-zero view to omit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible views or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  size_t labels[4];
 *  datamunge_stats_MLPClassifier_predict(model, datamunge_cmat_f64_of(x, 4, 1),
 *      (datamunge_mat_f64){0}, datamunge_vec_sz_of(labels, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_MLPClassifier_predict(
    const datamunge_stats_MLPClassifier* model, datamunge_cmat_f64 x, datamunge_mat_f64 probabilities,
    datamunge_vec_sz labels);

/** @brief Computes the fraction of correctly predicted complete rows.
 *  @param model Fitted classifier.
 *  @param x Raw resolved design in training feature order.
 *  @param y True class indices. An out-of-range index counts as a mismatch.
 *  @param out Receives the fraction, or zero for empty inputs.
 *  @return As datamunge_stats_MLPClassifier_predict().
 *  @par Example
 *  @code
 *  double accuracy;
 *  datamunge_stats_MLPClassifier_accuracy(model, datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_sz_of(y, 4), &accuracy);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_MLPClassifier_accuracy(
    const datamunge_stats_MLPClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_sz y, double* out);

/** @brief Draws the training cross-entropy curve in epoch order.
 *  @param model Fitted classifier.
 *  @param plot Builder receiving the curve and its axis labels.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or a plot builder failure.
 *  @par Example
 *  @code
 *  datamunge_stats_MLPClassifier_plot_loss(model, &builder);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_MLPClassifier_plot_loss(
    const datamunge_stats_MLPClassifier* model, datamunge_plot_PlotBuilder* plot);

/** @brief Draws the decision-region grid of a two-feature model.
 *  The plot has one tinted scatter layer per class, visited in class order.
 *  @param model Fitted classifier.
 *  @param x_feature Horizontal training column index.
 *  @param y_feature Vertical training column index.
 *  @param resolution Grid points per axis.
 *  @param x_name Horizontal axis name.
 *  @param y_name Vertical axis name.
 *  @param labels One text label per class, without the appended " region" suffix.
 *  @param plot Builder receiving the regions.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for an oversized grid,
 *          DATAMUNGE_NO_MEMORY, or DATAMUNGE_INVALID_ARGUMENT for bad axes or an empty layer.
 *  @par Example
 *  @code
 *  datamunge_stats_MLPClassifier_plot_regions(two_feature_model, 0, 1, 80,
 *      datamunge_text_of("x"), datamunge_text_of("y"), classes, &builder);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_MLPClassifier_plot_regions(
    const datamunge_stats_MLPClassifier* model, size_t x_feature, size_t y_feature, size_t resolution,
    datamunge_text x_name, datamunge_text y_name, const datamunge_text* labels, datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END
#endif
