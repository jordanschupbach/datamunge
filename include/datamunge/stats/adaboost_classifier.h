/** @file adaboost_classifier.h
 *  @brief Binary AdaBoost.M1 on an encoded predictor matrix.
 *
 *  The caller encodes classes as -1 and +1 and supplies complete rows.
 *  C++: datamunge/stats/adaboost_classifier.hpp adapts formulas and DataFrames.
 *  @see datamunge_algorithms_adaboost_train
 */
#ifndef DATAMUNGE_STATS_ADABOOST_CLASSIFIER_H
#define DATAMUNGE_STATS_ADABOOST_CLASSIFIER_H

#include <datamunge/algorithms/adaboost.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief An immutable fitted stump ensemble. Free it with datamunge_stats_AdaBoostClassifier_free().
 *  @par Example
 *  See datamunge_stats_AdaBoostClassifier_fit().
 *  @par References
 *  - Freund and Schapire (1997). A decision-theoretic generalization of on-line learning
 *    and an application to boosting. doi:10.1006/jcss.1997.1504
 */
typedef struct datamunge_stats_AdaBoostClassifier datamunge_stats_AdaBoostClassifier;

/** @brief One fitted stump and its training diagnostics.
 *  @par Example
 *  See datamunge_stats_AdaBoostClassifier_history().
 */
typedef struct datamunge_stats_AdaBoostRound {
  datamunge_algorithms_DecisionStump stump; /**< Split and vote weight. */
  double weak_error;                      /**< Weighted stump error. */
  double normalization;                   /**< 2 sqrt(weak_error * (1 - weak_error)). */
  double bound;                           /**< Cumulative product of normalizations. */
  double training_error;                  /**< Ensemble misclassification fraction. */
} datamunge_stats_AdaBoostRound;

/** @brief Checks the round limit before resolving training data.
 *  @param rounds Maximum number of stumps.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for zero rounds.
 *  @par Example
 *  @code
 *  datamunge_stats_AdaBoostClassifier_check_rounds(8); // DATAMUNGE_OK
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_check_rounds(size_t rounds);

/** @brief Fits binary AdaBoost using the existing weighted stump trainer.
 *  Training can stop early on a perfect or useless stump. Inputs are borrowed
 *  for the call and may be released after it returns.
 *  @param x Complete training rows by feature, without NaN predictors.
 *  @param y One label per row, with both -1 and +1 represented.
 *  @param rounds Maximum number of stumps, at least one.
 *  @param out Receives an owning pointer or NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs,
 *          DATAMUNGE_LENGTH_ERROR for an oversized design, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  double x[] = {-2, -1, 1, 2};
 *  int32_t y[] = {-1, -1, 1, 1};
 *  datamunge_stats_AdaBoostClassifier* model = NULL;
 *  datamunge_stats_AdaBoostClassifier_fit(datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_i32_of(y, 4), 8, &model);
 *  datamunge_stats_AdaBoostClassifier_free(model);
 *  @endcode
 *  @see datamunge_algorithms_adaboost_train
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_fit(
    datamunge_cmat_f64 x, datamunge_cvec_i32 y, size_t rounds, datamunge_stats_AdaBoostClassifier** out);

/** @brief Releases a fitted model, accepting NULL.
 *  @param model Model to release.
 *  @par Example
 *  See datamunge_stats_AdaBoostClassifier_fit().
 */
DATAMUNGE_C_API void datamunge_stats_AdaBoostClassifier_free(datamunge_stats_AdaBoostClassifier* model);

/** @brief Borrowed stump and error arrays in training order.
 *  @par Example
 *  See datamunge_stats_AdaBoostClassifier_ensemble().
 */
typedef struct datamunge_stats_AdaBoostEnsembleView {
  const datamunge_algorithms_DecisionStump* stumps; /**< Weak learners. */
  const double* training_error;                   /**< Resubstitution classification errors. */
  const double* weak_error;                       /**< Weighted stump errors. */
  size_t rounds;                                  /**< Length of each array. */
} datamunge_stats_AdaBoostEnsembleView;

/** @brief Borrows the ensemble's fitted stumps and errors.
 *  @param model Live fitted classifier.
 *  @return Read-only arrays valid until the model is released.
 *  @par Example
 *  @code
 *  datamunge_stats_AdaBoostEnsembleView ensemble = datamunge_stats_AdaBoostClassifier_ensemble(model);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_stats_AdaBoostEnsembleView datamunge_stats_AdaBoostClassifier_ensemble(
    const datamunge_stats_AdaBoostClassifier* model);

/** @brief Writes fitted stumps and their training diagnostics.
 *  @param model Fitted classifier.
 *  @param out Array receiving one entry per fitted stump.
 *  @param count Length of out, equal to the fitted stump count.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for a mismatched or missing output.
 *  @par Example
 *  @code
 *  datamunge_stats_AdaBoostRound round[1];
 *  datamunge_stats_AdaBoostClassifier_history(model, round, 1);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_history(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_stats_AdaBoostRound* out, size_t count);

/** @brief Computes one ordered sum of stump votes per row.
 *  @param model Fitted classifier.
 *  @param x Complete prediction rows by feature.
 *  @param rounds Prefix length capped at fitted count, or zero for all.
 *  @param out View of length x.rows receiving raw scores. A score of zero votes +1.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid shape or missing buffer.
 *  @par Example
 *  @code
 *  double scores[4];
 *  datamunge_stats_AdaBoostClassifier_scores(model, datamunge_cmat_f64_of(x, 4, 1),
 *      0, datamunge_vec_f64_of(scores, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_scores(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, size_t rounds, datamunge_vec_f64 out);

/** @brief Predicts the encoded class for each row, breaking ties toward +1.
 *  @param model Fitted classifier.
 *  @param x Complete prediction rows by feature.
 *  @param out View of length x.rows receiving -1 or +1, or 0 for a NaN score.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid shape or missing buffer.
 *  @par Example
 *  @code
 *  int32_t predicted[4];
 *  datamunge_stats_AdaBoostClassifier_predict(model, datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_vec_i32_of(predicted, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_predict(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_vec_i32 out);

/** @brief Computes one stump's unweighted votes.
 *  @param model Fitted classifier.
 *  @param x Complete prediction rows by feature.
 *  @param round Zero-based fitted stump index.
 *  @param out View of length x.rows receiving -1 or +1.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE for an invalid round,
 *          or DATAMUNGE_INVALID_ARGUMENT for an invalid shape or missing buffer.
 *  @par Example
 *  @code
 *  int32_t votes[4];
 *  datamunge_stats_AdaBoostClassifier_round_predictions(model, datamunge_cmat_f64_of(x, 4, 1),
 *      0, datamunge_vec_i32_of(votes, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_round_predictions(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, size_t round, datamunge_vec_i32 out);

/** @brief Computes the misclassification fraction, or zero when there are no rows.
 *  @param model Fitted classifier.
 *  @param x Complete prediction rows by feature.
 *  @param y One encoded label per row.
 *  @param rounds Prefix length capped at fitted count, or zero for all.
 *  @param out Receives the fraction.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid shape or missing buffer.
 *  @par Example
 *  @code
 *  double error;
 *  datamunge_stats_AdaBoostClassifier_error(model, datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_i32_of(y, 4), 0, &error);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_error(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_i32 y,
    size_t rounds, double* out);

/** @brief Computes the misclassification fraction after each fitted round.
 *  @param model Fitted classifier.
 *  @param x Complete prediction rows by feature.
 *  @param y One encoded label per row.
 *  @param out View with one element per fitted stump. Empty data produce zero fractions.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an invalid shape or missing buffer,
 *          DATAMUNGE_LENGTH_ERROR for oversized data, or DATAMUNGE_NO_MEMORY for unavailable score workspace.
 *  @par Example
 *  @code
 *  double staged[1]; // The example training data fit one perfect stump.
 *  datamunge_stats_AdaBoostClassifier_staged_error(model, datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_i32_of(y, 4), datamunge_vec_f64_of(staged, 1));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_staged_error(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_i32 y,
    datamunge_vec_f64 out);

/** @brief Computes signed votes normalized by the sum of the included weights.
 *  @param model Fitted classifier.
 *  @param x Complete prediction rows by feature.
 *  @param y One encoded label per row.
 *  @param rounds Prefix length capped at fitted count, or zero for all.
 *  @param out View of length x.rows. Zero total weight produces zero margins.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid shape or missing buffer.
 *  @par Example
 *  @code
 *  double margins[4];
 *  datamunge_stats_AdaBoostClassifier_margins(model, datamunge_cmat_f64_of(x, 4, 1),
 *      datamunge_cvec_i32_of(y, 4), 0, datamunge_vec_f64_of(margins, 4));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_margins(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_i32 y,
    size_t rounds, datamunge_vec_f64 out);

/** @brief Writes the share of stump votes for each feature in original feature order.
 *  @param model Fitted classifier.
 *  @param out View with one value per feature. Zero total weight produces all zeros.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid shape or missing buffer.
 *  @par Example
 *  @code
 *  double share[1];
 *  datamunge_stats_AdaBoostClassifier_importance(model, datamunge_vec_f64_of(share, 1));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_importance(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_vec_f64 out);

/** @brief Receives one rectangle from the exact decision-region grid.
 *  @param user Context supplied to the enumeration.
 *  @param x_min Left edge.
 *  @param x_max Right edge.
 *  @param y_min Bottom edge.
 *  @param y_max Top edge.
 *  @param label Predicted class, -1 or +1.
 *  @return DATAMUNGE_OK to continue or a failure status to stop.
 *  @see datamunge_stats_AdaBoostClassifier_regions
 */
typedef datamunge_status (*datamunge_stats_AdaBoostRegionCallback)(
    void* user, double x_min, double x_max, double y_min, double y_max, int label);

/** @brief Returns the padded training ranges for a two-feature model.
 *  @param model Fitted classifier.
 *  @param out Receives [x_min, x_max, y_min, y_max].
 *  @return DATAMUNGE_OK, DATAMUNGE_LOGIC_ERROR for a feature count other than two,
 *          or DATAMUNGE_INVALID_ARGUMENT for a missing argument.
 *  @par Example
 *  @code
 *  double limits[4];
 *  datamunge_stats_AdaBoostClassifier_region_limits(two_feature_model, limits);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_region_limits(
    const datamunge_stats_AdaBoostClassifier* model, double out[4]);

/** @brief Enumerates the exact decision regions as rectangles within the training limits.
 *  Visits x strips in ascending order and merges vertically adjacent cells of the same class.
 *  @param model Fitted classifier.
 *  @param callback Function receiving rectangles synchronously.
 *  @param user Opaque callback context.
 *  @return As datamunge_stats_AdaBoostClassifier_region_limits(), plus DATAMUNGE_LENGTH_ERROR for an
 *          oversized grid, DATAMUNGE_NO_MEMORY, or the callback's first failure status.
 *  @par Example
 *  @code
 *  datamunge_stats_AdaBoostClassifier_regions(two_feature_model, count_region, &count);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_regions(
    const datamunge_stats_AdaBoostClassifier* model, datamunge_stats_AdaBoostRegionCallback callback, void* user);

/** @brief Draws the exact regions of a two-feature fit in the shared class palette.
 *  @param model Fitted classifier.
 *  @param names Two predictor names in design order, borrowed during the call.
 *  @param plot Writable plot. Limits and axis names are set, and rectangles are appended.
 *  @return As datamunge_stats_AdaBoostClassifier_regions(), or a plot builder failure.
 *  @par Example
 *  @code
 *  datamunge_text names[] = {datamunge_text_of("x"), datamunge_text_of("y")};
 *  datamunge_stats_AdaBoostClassifier_plot_regions(two_feature_model, names, &builder);
 *  @endcode
 *  @see datamunge_stats_AdaBoostClassifier_plot_points
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_plot_regions(
    const datamunge_stats_AdaBoostClassifier* model, const datamunge_text names[2], datamunge_plot_PlotBuilder* plot);

/** @brief Adds points in two class layers to a decision-region plot.
 *  @param x Complete rows with two predictor columns in axis order.
 *  @param y Labels coded -1 and +1.
 *  @param classes Two display labels in negative, positive order, used for the legend.
 *  @param plot Builder receiving points in the shared class palette.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for incompatible views or an empty class,
 *          DATAMUNGE_LENGTH_ERROR for oversized data, DATAMUNGE_NO_MEMORY, or a plot builder failure.
 *  @par Example
 *  @code
 *  datamunge_text classes[] = {datamunge_text_of("negative"), datamunge_text_of("positive")};
 *  datamunge_stats_AdaBoostClassifier_plot_points(two_predictors, binary_labels, classes, &builder);
 *  @endcode
 *  @see datamunge_stats_AdaBoostClassifier_plot_regions
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_AdaBoostClassifier_plot_points(
    datamunge_cmat_f64 x, datamunge_cvec_i32 y, const datamunge_text classes[2], datamunge_plot_PlotBuilder* plot);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ADABOOST_CLASSIFIER_H */
