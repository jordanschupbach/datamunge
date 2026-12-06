/** @file winnow.h
 *  @brief Winnow2 updates, Boolean feature encoding, and pass diagnostics (C++: winnow.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_WINNOW_H
#define DATAMUNGE_ALGORITHMS_WINNOW_H

#include <datamunge/base/view.h>
#include <datamunge/dstruct/dataframe.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed Boolean values stored as native ints. */
typedef struct datamunge_algorithms_WinnowRow {
  const int* data; /**< Entries in predictor order. */
  size_t     size; /**< Number of entries. */
} datamunge_algorithms_WinnowRow;

/** @brief Borrowed rectangular rows and aligned Boolean labels. */
typedef struct datamunge_algorithms_WinnowData {
  const datamunge_algorithms_WinnowRow* rows;  /**< Feature rows in visit order. */
  size_t                                count; /**< Number of rows. */
  size_t                         dimension; /**< Feature count, including for an empty dataset. */
  datamunge_algorithms_WinnowRow labels;    /**< One Boolean response per row. */
} datamunge_algorithms_WinnowData;

/** @brief Owned positive weights and actual online training counts. */
typedef struct datamunge_algorithms_WinnowModel {
  double* weights;        /**< Owned weights in feature order. */
  size_t  dimension;      /**< Number of weights. */
  double  threshold;      /**< Strict prediction threshold. */
  double  alpha;          /**< Update multiplier. */
  size_t  epochs_run;     /**< Number of completed passes. */
  bool    converged;      /**< A complete pass made no mistakes. */
  size_t  total_mistakes; /**< Cumulative online updates. */
} datamunge_algorithms_WinnowModel;

/** @brief Actual online updates and post-pass diagnostics. */
typedef struct datamunge_algorithms_WinnowEpoch {
  size_t epoch;               /**< One-based pass index. */
  size_t false_positives;     /**< Online demotions this pass. */
  size_t false_negatives;     /**< Online promotions this pass. */
  size_t cumulative_mistakes; /**< Online updates through this pass. */
  double accuracy;            /**< Post-pass fraction correct on the training rows. */
  double total_weight;        /**< Post-pass total weight. */
} datamunge_algorithms_WinnowEpoch;

/** @brief Observe one actual completed pass.
 *  @param user Caller context.
 *  @param epoch Borrowed pass record valid during the callback.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_WinnowObserver)(
    void*                                   user,
    const datamunge_algorithms_WinnowEpoch* epoch);

/** @brief Train with strict threshold comparisons and promotion/demotion of active weights.
 *  @param data Borrowed Boolean inputs.
 *  @param alpha Finite multiplier greater than one.
 *  @param threshold Finite threshold; negative selects dimension.
 *  @param max_epochs Maximum passes; zero preserves the initial weights.
 *  @param observe Optional callback for epoch diagnostics.
 *  @param user Observer context.
 *  @param out Receives the owned model on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or observer error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_train(
    datamunge_algorithms_WinnowData     data,
    double                              alpha,
    double                              threshold,
    size_t                              max_epochs,
    datamunge_algorithms_WinnowObserver observe,
    void*                               user,
    datamunge_algorithms_WinnowModel*   out);

/** @brief Release and clear the model.
 *  @param model Owned model or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_WinnowModel_free(datamunge_algorithms_WinnowModel* model);

/** @brief Sum the weights of active features.
 *  @param weights Finite positive weights.
 *  @param threshold Nonnegative finite model threshold.
 *  @param row Matching Boolean feature row.
 *  @param out Receives the finite sum on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_score(
    datamunge_cvec_f64             weights,
    double                         threshold,
    datamunge_algorithms_WinnowRow row,
    double*                        out);

/** @brief Predict a Boolean label using a strict threshold comparison.
 *  @param weights Finite positive weights.
 *  @param threshold Nonnegative finite model threshold.
 *  @param row Matching Boolean feature row.
 *  @param out Receives whether the weighted score exceeds threshold.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_predict(
    datamunge_cvec_f64             weights,
    double                         threshold,
    datamunge_algorithms_WinnowRow row,
    bool*                          out);

/** @brief Named feature mappings used by the three Winnow frame workflows. */
typedef enum datamunge_algorithms_WinnowMapping {
  DATAMUNGE_WINNOW_FIT_MAPPING,         /**< Require a distinct response and unique predictors. */
  DATAMUNGE_WINNOW_DISJUNCTION_MAPPING, /**< Require nonempty response and finite cutoff as well. */
  DATAMUNGE_WINNOW_PROBE_MAPPING        /**< Validate fitted predictors and relevant names. */
} datamunge_algorithms_WinnowMapping;

/** @brief Validate named feature sets and resolve relevant names in caller order.
 *  @param mode Frame workflow being validated.
 *  @param names Borrowed predictor names in fitted order.
 *  @param dimension Number of predictor names.
 *  @param relevant Borrowed names of relevant predictors, or NULL for no relevant names.
 *  @param count Number of relevant names.
 *  @param response Borrowed response name, unused for probes.
 *  @param cutoff Used for disjunction mapping.
 *  @param indices Destination of count predictor indices, or NULL if count is zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_map_names(
    datamunge_algorithms_WinnowMapping mode,
    const datamunge_text*              names,
    size_t                             dimension,
    const datamunge_text*              relevant,
    size_t                             count,
    datamunge_text                     response,
    double                             cutoff,
    size_t*                            indices);

/** @brief Encode one finite numeric column and accumulate a Boolean OR response.
 *  @param column Borrowed numeric column.
 *  @param count Number of rows to read and write.
 *  @param cutoff Finite strict cutoff.
 *  @param relevant Whether active rows contribute to the response.
 *  @param out Destination of count Boolean values stored as doubles.
 *  @param labels Initialized in/out Boolean response, count entries.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_disjunction_column(
    datamunge_dstruct_ColumnView column,
    size_t                       count,
    double                       cutoff,
    bool                         relevant,
    double*                      out,
    double*                      labels);

/** @brief Fetch a numeric column, borrowing storage until decoding returns.
 *  @param user Caller context.
 *  @param index Predictor index, or dimension for the response, which is read first.
 *  @param out Receives a borrowed column view.
 *  @return DATAMUNGE_OK or a callback error. */
typedef datamunge_status (*datamunge_algorithms_WinnowColumn)(
    void*                         user,
    size_t                        index,
    datamunge_dstruct_ColumnView* out);

/** @brief Owned storage for decoded Boolean inputs. */
typedef struct datamunge_algorithms_WinnowDecoded {
  datamunge_algorithms_WinnowData data;   /**< Views over the owned storage. */
  int*                            values; /**< Row-major Boolean predictor values. */
  int*                            labels; /**< Boolean responses. */
  datamunge_algorithms_WinnowRow* rows;   /**< Feature row records. */
} datamunge_algorithms_WinnowDecoded;

/** @brief Validate numeric Boolean columns and assemble dense inputs for training or evaluation.
 *  @param count Number of rows.
 *  @param dimension Number of predictors.
 *  @param column Callback supplying the response and predictors.
 *  @param user Callback context.
 *  @param out Receives owned data on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_decode(
    size_t                              count,
    size_t                              dimension,
    datamunge_algorithms_WinnowColumn   column,
    void*                               user,
    datamunge_algorithms_WinnowDecoded* out);

/** @brief Release decoded storage and clear its views.
 *  @param data Owned data or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_WinnowDecoded_free(
    datamunge_algorithms_WinnowDecoded* data);

/** @brief Counts and accuracy from a frozen model. */
typedef struct datamunge_algorithms_WinnowEvaluation {
  double positives;           /**< Positive labels. */
  double predicted_positives; /**< Positive predictions. */
  double false_positives;     /**< Predicted positive, labelled negative. */
  double false_negatives;     /**< Predicted negative, labelled positive. */
  double mistakes;            /**< Sum of both error counts. */
  double accuracy;            /**< Fraction correct, or NaN for zero rows. */
} datamunge_algorithms_WinnowEvaluation;

/** @brief Evaluate a frozen model on aligned Boolean rows.
 *  @param data Borrowed data.
 *  @param weights Borrowed finite positive weights.
 *  @param threshold Model threshold.
 *  @param out Receives evaluation metrics on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_evaluate(
    datamunge_algorithms_WinnowData        data,
    datamunge_cvec_f64                     weights,
    double                                 threshold,
    datamunge_algorithms_WinnowEvaluation* out);

/** @brief Score and labels for one actual counterfactual probe. */
typedef struct datamunge_algorithms_WinnowProbe {
  double score;     /**< Weighted Boolean feature sum. */
  bool   expected;  /**< Expected OR label. */
  bool   predicted; /**< Model prediction. */
} datamunge_algorithms_WinnowProbe;

/** @brief Score zero, individual relevant, other-only and relevant-only Boolean probes in that
 * order.
 *  @param weights Borrowed model weights.
 *  @param threshold Model threshold.
 *  @param dimension Fitted feature count.
 *  @param indices Unique relevant feature indices in probe order.
 *  @param count Number of relevant features.
 *  @param out Caller buffer for count + 3 probes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_winnow_probes(
    datamunge_cvec_f64                weights,
    double                            threshold,
    size_t                            dimension,
    const size_t*                     indices,
    size_t                            count,
    datamunge_algorithms_WinnowProbe* out);

/** @brief Compute the log2 diagnostic weight column.
 *  @param weights Borrowed positive model weights.
 *  @param out Caller buffer of weights.size entries. */
DATAMUNGE_C_API void datamunge_algorithms_winnow_weight_logs(
    datamunge_cvec_f64 weights,
    double*            out);

DATAMUNGE_C_END
#endif
