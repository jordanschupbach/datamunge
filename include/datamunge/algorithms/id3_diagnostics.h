/** @file id3_diagnostics.h
 *  @brief Native categorical ID3 diagnostics and first-occurrence encoding.
 *
 *  C++: datamunge/algorithms/id3_diagnostics.hpp adapts these results to DataFrames. */
#ifndef DATAMUNGE_ALGORITHMS_ID3_DIAGNOSTICS_H
#define DATAMUNGE_ALGORITHMS_ID3_DIAGNOSTICS_H

#include <datamunge/algorithms/decision_tree_induction.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed encoded features and corresponding labels. */
typedef struct datamunge_algorithms_ID3Samples {
  datamunge_algorithms_TreeFeatures
             layout;      /**< Compressed rows with one offset per row and a sentinel. */
  const int* values;      /**< Row-major category values. */
  const int* labels;      /**< One class per row. */
  size_t     label_count; /**< Number of labels. */
} datamunge_algorithms_ID3Samples;

/** @brief The static 14-row Play Tennis fixture with four named predictors.
 *  @param feature_names If non-NULL, receives the static array of four names.
 *  @return Borrowed immutable fixture; all arrays have static lifetime. */
DATAMUNGE_C_API datamunge_algorithms_ID3Samples
datamunge_algorithms_id3_tennis(const datamunge_text** feature_names);

/** @brief Entropy and gain for one feature in increasing column order. */
typedef struct datamunge_algorithms_ID3Split {
  size_t branches;            /**< Number of observed categories. */
  double entropy;             /**< Base entropy in bits. */
  double conditional_entropy; /**< Weighted branch entropy in bits. */
  double gain;                /**< Base minus conditional entropy. */
} datamunge_algorithms_ID3Split;

/** @brief Compute the complete candidate root split table.
 *  @param samples Borrowed rectangular data; empty is permitted.
 *  @param name_count Zero or the feature count.
 *  @param out Receives owned rows, released with datamunge_free().
 *  @param count Receives the number of features.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_split_table(
    datamunge_algorithms_ID3Samples samples,
    size_t                          name_count,
    datamunge_algorithms_ID3Split** out,
    size_t*                         count);

/** @brief One distinct category's weighted entropy and majority. */
typedef struct datamunge_algorithms_ID3Branch {
  int    value;            /**< Category value. */
  size_t rows;             /**< Number of training rows in the branch. */
  double weight;           /**< Share of training rows. */
  double entropy;          /**< Branch entropy in bits. */
  double weighted_entropy; /**< Weight times entropy. */
  int    majority;         /**< Most frequent class, smallest label on ties. */
} datamunge_algorithms_ID3Branch;

/** @brief Summarize one categorical partition in ascending category order.
 *  @param samples Borrowed nonempty rectangular data.
 *  @param feature Column to inspect.
 *  @param out Receives owned records, released with datamunge_free().
 *  @param count Receives the number of observed categories.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_branch_table(
    datamunge_algorithms_ID3Samples  samples,
    size_t                           feature,
    datamunge_algorithms_ID3Branch** out,
    size_t*                          count);

/** @brief Validate the complete topology and return depths in native node order.
 *  @param tree Borrowed categorical tree; empty is permitted.
 *  @param out Receives one owned depth per node, released with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_id3_node_depths(const datamunge_algorithms_DecisionTree* tree, size_t** out);

/** @brief One visited test or terminal stop in a categorical query. */
typedef struct datamunge_algorithms_ID3TraceRow {
  size_t node;       /**< Tested or terminal node index. */
  size_t feature;    /**< Tested feature; SIZE_MAX at a leaf. */
  int    value;      /**< Tested category; -1 at a leaf. */
  int    prediction; /**< Fitted prediction at the visited node. */
  bool   leaf;       /**< Whether this node is a leaf. */
  bool   unseen;     /**< Whether the query stopped on an absent branch. */
} datamunge_algorithms_ID3TraceRow;

/** @brief Record the producing native prediction path.
 *  @param tree Borrowed tree.
 *  @param x Query categories.
 *  @param x_size Number of categories.
 *  @param out Receives owned records, released with datamunge_free().
 *  @param count Receives the number of visited nodes.
 *  @return As datamunge_algorithms_id3_predict(), plus DATAMUNGE_LENGTH_ERROR and
 * DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_trace(
    const datamunge_algorithms_DecisionTree* tree,
    const int*                               x,
    size_t                                   x_size,
    datamunge_algorithms_ID3TraceRow**       out,
    size_t*                                  count);

/** @brief Unweighted fitted accuracy, unseen stops, and the fitted root baseline. */
typedef struct datamunge_algorithms_ID3Evaluation {
  size_t rows;              /**< Number of evaluated observations. */
  size_t correct;           /**< Correct producing predictions. */
  double accuracy;          /**< Correct prediction share. */
  size_t fallbacks;         /**< Number of unseen-branch stops. */
  double baseline_accuracy; /**< Share matching the fitted root prediction. */
} datamunge_algorithms_ID3Evaluation;

/** @brief Evaluate native predictions without storing individual traces.
 *  @param tree Borrowed nonempty tree.
 *  @param samples Borrowed nonempty rectangular evaluation data.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_evaluate(
    const datamunge_algorithms_DecisionTree* tree,
    datamunge_algorithms_ID3Samples          samples,
    datamunge_algorithms_ID3Evaluation*      out);

/** @brief Draw the historical leaf-order categorical plot, at most 31 nodes and eight levels.
 *  @param plot Builder receiving the plot.
 *  @param tree Borrowed categorical topology.
 *  @param names Optional feature names.
 *  @param name_count Number of feature names.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY or
 * a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_id3_tree(
    datamunge_plot_PlotBuilder*              plot,
    const datamunge_algorithms_DecisionTree* tree,
    const datamunge_text*                    names,
    size_t                                   name_count);

/** @brief Borrowed typed predictor value. Numeric and string levels are distinct. */
typedef struct datamunge_algorithms_ID3Category {
  bool           numeric; /**< True for number, false for text. */
  double         number;  /**< Finite numeric value when numeric is true. */
  datamunge_text text;    /**< Borrowed length-delimited string otherwise. */
} datamunge_algorithms_ID3Category;

/** @brief One frozen category/code pair. */
typedef struct datamunge_algorithms_ID3Level {
  datamunge_algorithms_ID3Category category; /**< Borrowed key. */
  int                              code;     /**< Fitted nonnegative code. */
} datamunge_algorithms_ID3Level;

/** @brief Assign the same integer code to equal values, in training first-occurrence order.
 *  @param values Borrowed typed values for one predictor.
 *  @param count Number of values.
 *  @param codes Caller buffer for count codes.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_learn_levels(
    const datamunge_algorithms_ID3Category* values,
    size_t                                  count,
    int*                                    codes);

/** @brief Encode queries using a frozen dictionary.
 *  @param levels Borrowed, distinct keys sorted by type (numbers first), then byte or numeric
 * order.
 *  @param level_count Number of fitted levels.
 *  @param values Borrowed queries for one predictor.
 *  @param count Number of queries.
 *  @param codes Caller buffer for count codes. Unseen keys receive -1.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_encode_levels(
    const datamunge_algorithms_ID3Level*    levels,
    size_t                                  level_count,
    const datamunge_algorithms_ID3Category* values,
    size_t                                  count,
    int*                                    codes);

DATAMUNGE_C_END
#endif
