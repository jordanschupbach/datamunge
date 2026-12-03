/** @file perceptron.h
 *  @brief Checked ordered binary perceptron with the online visit history.
 *
 *  Feature rows are given as row pointers with per-row widths, so ragged input is reported as
 *  in C++.
 *
 *  C++: datamunge/algorithms/perceptron.hpp wraps this API (datamunge::algorithms::
 *  perceptron_train, perceptron_trace, perceptron_predict).
 *
 *  Reference: Rosenblatt (1958), The perceptron, Psychological Review 65, 386-408,
 *  doi:10.1037/h0042519.
 */
#ifndef DATAMUNGE_ALGORITHMS_PERCEPTRON_H
#define DATAMUNGE_ALGORITHMS_PERCEPTRON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Trained linear rule sign(w . x + b). Release with datamunge_algorithms_PerceptronModel_free(). */
typedef struct datamunge_algorithms_PerceptronModel {
  double* weights;       /**< Weight vector (dim entries; NULL when dim is 0). */
  size_t dim;            /**< Number of weights. */
  double bias;           /**< Bias. */
  size_t epochs_run;     /**< Passes made. */
  bool converged;        /**< Whether a whole pass made no update. */
  size_t total_mistakes; /**< Updates across all passes. */
} datamunge_algorithms_PerceptronModel;

/** @brief One online visit; its post-visit weights are trace->visit_weights[k*dim .. (k+1)*dim). */
typedef struct datamunge_algorithms_PerceptronVisit {
  size_t epoch; /**< One-based pass number. */
  size_t row;   /**< Training row. */
  double score; /**< Pre-update dot product plus bias. */
  bool updated; /**< Whether label * score <= 0. */
  double bias;  /**< Post-visit bias. */
} datamunge_algorithms_PerceptronVisit;

/** @brief Model and ordered visits. Release with datamunge_algorithms_PerceptronTrace_free(). */
typedef struct datamunge_algorithms_PerceptronTrace {
  datamunge_algorithms_PerceptronModel model;   /**< The fitted model. */
  datamunge_algorithms_PerceptronVisit* visits; /**< Visits in order. */
  size_t visit_count;                           /**< Number of visits. */
  double* visit_weights;                        /**< visit_count x model.dim post-visit weights. */
} datamunge_algorithms_PerceptronTrace;

/** @brief Trains in row order from zero weights, updating on label * score <= 0.
 *  @param rows Feature row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows.
 *  @param labels n labels, each -1 or +1.
 *  @param label_count Number of labels (must equal @p n).
 *  @param max_epochs Maximum passes.
 *  @param learning_rate Positive finite step.
 *  @param out Receives the model (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("perceptron shapes/rate", "perceptron
 *          shape/label", "perceptron nonfinite feature"); DATAMUNGE_OVERFLOW ("perceptron
 *          arithmetic overflow", "perceptron update count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_perceptron_train(const double* const* rows, const size_t* widths,
                                                                       size_t n, const int* labels,
                                                                       size_t label_count, size_t max_epochs,
                                                                       double learning_rate,
                                                                       datamunge_algorithms_PerceptronModel* out);

/** @brief As datamunge_algorithms_perceptron_train(), recording every visit.
 *  @param rows Feature row pointers.
 *  @param widths Row widths.
 *  @param n Number of rows.
 *  @param labels Labels.
 *  @param label_count Number of labels.
 *  @param max_epochs Maximum passes.
 *  @param learning_rate Positive finite step.
 *  @param max_entries Cap on retained entries (dim + 1 per visit); zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As perceptron_train, plus DATAMUNGE_LENGTH_ERROR ("perceptron history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_perceptron_trace(const double* const* rows, const size_t* widths,
                                                                       size_t n, const int* labels,
                                                                       size_t label_count, size_t max_epochs,
                                                                       double learning_rate, size_t max_entries,
                                                                       datamunge_algorithms_PerceptronTrace* out);

/** @brief Predicts +1 when w . x + b > 0, else -1.
 *  @param weights Weights.
 *  @param dim Number of weights.
 *  @param bias Bias.
 *  @param x Features.
 *  @param n Number of features (must equal @p dim).
 *  @param out Receives the label.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("perceptron prediction shape/bias",
 *          "perceptron prediction finite values"); DATAMUNGE_OVERFLOW ("perceptron arithmetic overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_perceptron_predict(const double* weights, size_t dim, double bias,
                                                                         const double* x, size_t n, int* out);

/** @brief Releases a model's weights and zeroes it (NULL is ignored).
 *  @param model The model. */
DATAMUNGE_C_API void datamunge_algorithms_PerceptronModel_free(datamunge_algorithms_PerceptronModel* model);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PerceptronTrace_free(datamunge_algorithms_PerceptronTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PERCEPTRON_H */
