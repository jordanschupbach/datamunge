/** @file svm.h
 *  @brief One-vs-one soft-margin SVM on complete, resolved predictor rows.
 *
 *  Pair order is lexicographic by increasing class ID. A nonnegative binary
 *  decision votes for the first class; the first class also wins a voting tie.
 *  C++: datamunge/stats/svm.hpp adapts formulas and DataFrames.
 */
#ifndef DATAMUNGE_STATS_SVM_H
#define DATAMUNGE_STATS_SVM_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Kernel configuration for all one-vs-one models. */
typedef enum datamunge_stats_SVMKernel {
  DATAMUNGE_STATS_SVM_LINEAR,      /**< Linear dot product. */
  DATAMUNGE_STATS_SVM_POLYNOMIAL,  /**< Polynomial of the affine dot product. */
  DATAMUNGE_STATS_SVM_RADIAL,      /**< Exponential of negative gamma times squared distance. */
  DATAMUNGE_STATS_SVM_SIGMOID      /**< Hyperbolic tangent of the affine dot product. */
} datamunge_stats_SVMKernel;

/** @brief Controls the binary kernels, scaling and deterministic solver. */
typedef struct datamunge_stats_SVMOptions {
  int kernel;           /**< Kernel code from datamunge_stats_SVMKernel. */
  double cost;          /**< Positive finite upper bound on the dual coefficients. */
  double gamma;         /**< Finite kernel gamma; nonpositive selects 1 / predictors. */
  double coef0;         /**< Finite offset for polynomial and sigmoid kernels. */
  int degree;           /**< Positive polynomial exponent. */
  double tolerance;     /**< Positive finite KKT tolerance for selecting a coordinate. */
  size_t max_passes;    /**< Unchanged-sweep budget; total limit is max(200, 20 * max_passes). */
  int scale;            /**< Center and divide by training sample SDs when nonzero. */
} datamunge_stats_SVMOptions;

/** @brief Immutable fitted SVM, released with datamunge_stats_SVM_free().
 *  @par Example
 *  See datamunge_stats_SVM_fit().
 */
typedef struct datamunge_stats_SVM datamunge_stats_SVM;

/** @brief Borrowed training metadata valid until the model is released. */
typedef struct datamunge_stats_SVMTraining {
  datamunge_cvec_sz actual;             /**< Original class indices in complete row order. */
  datamunge_cvec_sz fitted;             /**< Training predictions in complete row order. */
  datamunge_cvec_sz support_per_class;  /**< Count of unique support rows for each class. */
  size_t support_count;                /**< Total number of unique support rows. */
  size_t pair_count;                   /**< Number of one-vs-one models. */
  double gamma;                        /**< Effective gamma. */
} datamunge_stats_SVMTraining;

/** @brief Optimality and work diagnostics for one binary model. */
typedef struct datamunge_stats_SVMPair {
  size_t positive_class;         /**< First class index. */
  size_t negative_class;         /**< Second class index. */
  size_t observations;           /**< Number of retained pair rows. */
  size_t support_count;          /**< Number of coefficients above the prediction cutoff. */
  size_t sweeps;                 /**< Number of completed solver sweeps. */
  double bias;                   /**< Binary intercept. */
  double norm_squared;           /**< Squared feature-space normal norm. */
  double hinge_loss;             /**< Sum of unweighted hinge losses. */
  double primal;                 /**< Primal objective. */
  double dual;                   /**< Dual objective. */
  double gap;                    /**< Primal minus dual. */
  double equality_residual;      /**< Absolute equality residual. */
  double max_kkt_violation;      /**< Largest box-aware KKT residual. */
} datamunge_stats_SVMPair;

/** @brief Dense dual and prediction diagnostics for a training observation in one pair. */
typedef struct datamunge_stats_SVMPairRow {
  size_t row;      /**< Position among complete training rows. */
  size_t label;    /**< Actual class index. */
  double sign;     /**< Binary response sign. */
  double alpha;    /**< Dense dual coefficient. */
  double decision; /**< Full functional decision including bias. */
  double margin;   /**< Sign times functional decision. */
  double slack;    /**< Positive part of 1 minus the margin. */
} datamunge_stats_SVMPairRow;

/** @brief Returns radial-kernel defaults with scaling enabled.
 *  @return Cost 1, automatic gamma, offset 0, degree 3, tolerance 1e-3 and 50 unchanged sweeps.
 *  @par Example
 *  See datamunge_stats_SVM_fit().
 */
DATAMUNGE_C_API datamunge_stats_SVMOptions datamunge_stats_SVMOptions_default(void);

/** @brief Checks solver controls before building a formula design.
 *  @param options Training controls.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing or invalid controls.
 *  @par Example
 *  See datamunge_stats_SVM_fit().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVMOptions_check(const datamunge_stats_SVMOptions* options);

/** @brief Fits each one-vs-one binary model with simplified sequential minimal optimization.
 *  @param x Complete training design with at least one finite predictor per row.
 *  @param y Class index per complete row, with every class represented.
 *  @param classes Number of class indices, at least two.
 *  @param options Solver controls, or NULL for defaults.
 *  @param out Receives an owning pointer, or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible inputs or nonfinite kernels,
 *          DATAMUNGE_LENGTH_ERROR for oversized inputs, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double x[] = {-2, -1, 1, 2};
 *  size_t y[] = {0, 0, 1, 1};
 *  datamunge_stats_SVM* model = NULL;
 *  datamunge_stats_SVM_fit(datamunge_cmat_f64_of(x, 4, 1), datamunge_cvec_sz_of(y, 4), 2, NULL, &model);
 *  datamunge_stats_SVM_free(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_fit(datamunge_cmat_f64 x, datamunge_cvec_sz y,
    size_t classes, const datamunge_stats_SVMOptions* options, datamunge_stats_SVM** out);

/** @brief Releases a model, accepting NULL.
 *  @param model Model to release.
 *  @par Example
 *  See datamunge_stats_SVM_fit().
 */
DATAMUNGE_C_API void datamunge_stats_SVM_free(datamunge_stats_SVM* model);

/** @brief Borrows complete-row diagnostics and support-vector counts.
 *  @param model Live fitted model.
 *  @return Training metadata, valid until the model is released.
 *  @par Example
 *  @code
 *  datamunge_stats_SVMTraining training = datamunge_stats_SVM_training(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_SVMTraining datamunge_stats_SVM_training(const datamunge_stats_SVM* model);

/** @brief Writes predictions, vote counts or pairwise decisions for complete rows.
 *  @param model Fitted SVM.
 *  @param x Unscaled design rows in fitted feature order.
 *  @param labels Class index per row, or a zero view to omit.
 *  @param votes Matrix of rows by classes, or a zero view to omit.
 *  @param decisions Matrix of rows by pairs, or a zero view to omit.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible buffers, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  size_t prediction[4];
 *  datamunge_stats_SVM_predict(model, datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_vec_sz_of(prediction, 4), (datamunge_mat_f64){0}, (datamunge_mat_f64){0});
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_predict(const datamunge_stats_SVM* model,
    datamunge_cmat_f64 x, datamunge_vec_sz labels, datamunge_mat_f64 votes, datamunge_mat_f64 decisions);

/** @brief Writes the complete symmetric Gram matrix of the scaled training rows.
 *  @param model Fitted SVM.
 *  @param out Square training-row by training-row output.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for incompatible buffers.
 *  @par Example
 *  @code
 *  double gram[16];
 *  datamunge_stats_SVM_kernel_matrix(model, datamunge_mat_f64_of(gram, 4, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_kernel_matrix(
    const datamunge_stats_SVM* model, datamunge_mat_f64 out);

/** @brief Returns training resubstitution accuracy.
 *  @param model Live fitted model.
 *  @return Correct fraction in [0, 1].
 *  @par Example
 *  @code
 *  double accuracy = datamunge_stats_SVM_training_accuracy(model);
 *  @endcode
 */
DATAMUNGE_C_API double datamunge_stats_SVM_training_accuracy(const datamunge_stats_SVM* model);

/** @brief Counts wrong predictions among aligned, evaluable class indices.
 *  @param actual True class indices, with SIZE_MAX for missing responses.
 *  @param predicted Predicted class indices, with SIZE_MAX for missing predictions.
 *  @param out Receives the wrong fraction. An unseen truth index counts as wrong.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for mismatched or unevaluable rows.
 *  @par Example
 *  @code
 *  double error;
 *  datamunge_stats_SVM_error(datamunge_cvec_sz_of(y, 4), datamunge_cvec_sz_of(prediction, 4), &error);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_error(
    datamunge_cvec_sz actual, datamunge_cvec_sz predicted, double* out);

/** @brief Writes training confusion counts, actual class by fitted class.
 *  @param model Fitted model.
 *  @param out Square output of class count by class count.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for incompatible buffers.
 *  @par Example
 *  @code
 *  double counts[4];
 *  datamunge_stats_SVM_confusion_matrix(model, datamunge_mat_f64_of(counts, 2, 2));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_confusion_matrix(
    const datamunge_stats_SVM* model, datamunge_mat_f64 out);

/** @brief Reports the final objective quantities and work for a class pair.
 *  @param model Fitted model.
 *  @param pair Zero-based class-pair index.
 *  @param out Receives the binary model diagnostics.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid arguments.
 *  @par Example
 *  @code
 *  datamunge_stats_SVMPair pair;
 *  datamunge_stats_SVM_pair(model, 0, &pair);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_pair(
    const datamunge_stats_SVM* model, size_t pair, datamunge_stats_SVMPair* out);

/** @brief Reads the coefficient and margin diagnostics of a row in one pair.
 *  @param model Fitted model.
 *  @param pair Zero-based class-pair index.
 *  @param row Zero-based row position within the pair, in training order.
 *  @param out Receives the diagnostic record.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid arguments.
 *  @par Example
 *  @code
 *  datamunge_stats_SVMPairRow row;
 *  datamunge_stats_SVM_pair_row(model, 0, 0, &row);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_pair_row(
    const datamunge_stats_SVM* model, size_t pair, size_t row, datamunge_stats_SVMPairRow* out);

/** @brief Draws decision regions from two numeric predictors and overlays the training rows.
 *  @param model Fitted two-column model.
 *  @param x Horizontal feature index (0 or 1).
 *  @param y Vertical feature index, distinct from x.
 *  @param names Two feature names in design order.
 *  @param classes Class labels in fitted class order.
 *  @param resolution Cells per axis, clamped to at least two.
 *  @param limits Optional finite increasing [x_min, x_max, y_min, y_max] box.
 *  @param plot Destination builder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a plot builder failure.
 *  @par Example
 *  @code
 *  datamunge_stats_SVM_plot_decision_regions(two_feature_model, 0, 1, names, classes, 50, NULL, &builder);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_SVM_plot_decision_regions(const datamunge_stats_SVM* model,
    size_t x, size_t y, const datamunge_text names[2], const datamunge_text* classes, size_t resolution,
    const double* limits, datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END
#endif
