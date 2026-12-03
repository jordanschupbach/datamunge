/** @file logitboost.h
 *  @brief Binary LogitBoost (Friedman, Hastie and Tibshirani 2000) with weighted least-squares
 *         regression stumps, clipped working responses and floored Newton weights, plus optional
 *         capture of every round.
 *
 *  C++: datamunge/algorithms/logitboost.hpp wraps this API (datamunge::algorithms::logitboost_train,
 *  logitboost_trace). Feature matrices are row-major n x dim arrays.
 */
#ifndef DATAMUNGE_ALGORITHMS_LOGITBOOST_H
#define DATAMUNGE_ALGORITHMS_LOGITBOOST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A one-split regression stump (C++: RegressionStump). */
typedef struct datamunge_algorithms_RegressionStump {
  size_t feature;     /**< Feature index. */
  double threshold;   /**< Split; equality goes left. */
  double left_value;  /**< Output for x[feature] <= threshold. */
  double right_value; /**< Output for x[feature] > threshold. */
} datamunge_algorithms_RegressionStump;

/** @brief Fitted model. Release with datamunge_algorithms_LogitBoostModel_free(). */
typedef struct datamunge_algorithms_LogitBoostModel {
  datamunge_algorithms_RegressionStump* stumps; /**< Each adds 0.5 * stump to F (library-allocated). */
  double* log_likelihood;                       /**< Clipped training log-likelihood after each round. */
  size_t round_count;                           /**< Number of stumps and diagnostics. */
} datamunge_algorithms_LogitBoostModel;

/** @brief One committed round (C++: LogitBoostRound). Arrays hold n values. */
typedef struct datamunge_algorithms_LogitBoostRound {
  double* responses;                          /**< Clipped working responses. */
  double* weights;                            /**< Floored Newton weights. */
  double* probabilities;                      /**< Probabilities after the update. */
  datamunge_algorithms_RegressionStump stump; /**< Selected stump. */
  double log_likelihood;                      /**< Diagnostic. */
} datamunge_algorithms_LogitBoostRound;

/** @brief Complete record. Release with datamunge_algorithms_LogitBoostTrace_free(). */
typedef struct datamunge_algorithms_LogitBoostTrace {
  datamunge_algorithms_LogitBoostModel model;  /**< Result. */
  datamunge_algorithms_LogitBoostRound* rounds; /**< Rounds. */
  size_t round_count;                          /**< Number of rounds. */
  size_t n;                                    /**< Samples (length of each round array). */
} datamunge_algorithms_LogitBoostTrace;

/** @brief Weighted least-squares stump over all features and midpoint thresholds.
 *  @param features n x dim values (n >= 1, dim >= 1).
 *  @param n Rows.
 *  @param dim Columns.
 *  @param z Responses.
 *  @param w Weights.
 *  @param out Receives the stump with the smallest weighted SSE (first wins ties).
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("logitboost: nonfinite weighted fit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fit_regression_stump(const double* features, size_t n,
                                                                           size_t dim, const double* z,
                                                                           const double* w,
                                                                           datamunge_algorithms_RegressionStump* out);

/** @brief Evaluates a stump.
 *  @param stump The stump.
 *  @param x Query.
 *  @param dim Query length.
 *  @param out Receives the output.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("logitboost: invalid stump or query dimension",
 *          "logitboost: nonfinite query"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_regression_stump_predict(
    const datamunge_algorithms_RegressionStump* stump, const double* x, size_t dim, double* out);

/** @brief Trains LogitBoost.
 *  @param features n x dim values.
 *  @param n Rows.
 *  @param dim Columns.
 *  @param labels Labels (0 or 1).
 *  @param label_count Number of labels (must equal n).
 *  @param num_rounds Rounds.
 *  @param max_response Positive finite working-response cap.
 *  @param out Receives the model (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("logitboost: size mismatch",
 *          "logitboost: response cap must be positive finite", "logitboost: invalid matrix or labels",
 *          "logitboost: nonfinite feature"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_logitboost_train(const double* features, size_t n, size_t dim,
                                                                       const int* labels, size_t label_count,
                                                                       size_t num_rounds, double max_response,
                                                                       datamunge_algorithms_LogitBoostModel* out);

/** @brief Trains with round capture.
 *  @param features n x dim values.
 *  @param n Rows.
 *  @param dim Columns.
 *  @param labels Labels.
 *  @param label_count Number of labels.
 *  @param num_rounds Rounds.
 *  @param max_response Response cap.
 *  @param max_entries Quota on rounds x (1 + 3n), 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As train(); DATAMUNGE_LENGTH_ERROR ("logitboost: trace quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_logitboost_trace(const double* features, size_t n, size_t dim,
                                                                       const int* labels, size_t label_count,
                                                                       size_t num_rounds, double max_response,
                                                                       size_t max_entries,
                                                                       datamunge_algorithms_LogitBoostTrace* out);

/** @brief P(y = 1 | x) = 1 / (1 + exp(-2F)).
 *  @param model The model.
 *  @param x Query.
 *  @param dim Query length.
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK; stump errors; DATAMUNGE_OVERFLOW ("logitboost: nonfinite score"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_logitboost_probability(
    const datamunge_algorithms_LogitBoostModel* model, const double* x, size_t dim, double* out);

/** @brief 1 when the probability is at least 0.5, else 0.
 *  @param model The model.
 *  @param x Query.
 *  @param dim Query length.
 *  @param out Receives the class.
 *  @return As probability(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_logitboost_predict(
    const datamunge_algorithms_LogitBoostModel* model, const double* x, size_t dim, int* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The model. */
DATAMUNGE_C_API void datamunge_algorithms_LogitBoostModel_free(datamunge_algorithms_LogitBoostModel* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_LogitBoostTrace_free(datamunge_algorithms_LogitBoostTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LOGITBOOST_H */
