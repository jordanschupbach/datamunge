/** @file one_r.h
 *  @brief OneR (Holte 1993): a single-feature nominal rule chosen by minimum training error,
 *         with bucket histories, fixed-model prediction/evaluation and category checks.
 *
 *  Features are rows of int categories (row pointers plus sizes, validated as rectangular).
 *  Ties: a bucket predicts its smallest most frequent label; the default class is the smallest
 *  most frequent training label; the first feature with the minimum error wins.
 *
 *  C++: datamunge/algorithms/one_r.hpp wraps this API (std::map models and DataFrame access stay C++).
 *
 *  Reference: R. C. Holte (1993), Very simple classification rules perform well on most
 *  commonly used datasets, Machine Learning 11, 63-90.
 */
#ifndef DATAMUNGE_ALGORITHMS_ONE_R_H
#define DATAMUNGE_ALGORITHMS_ONE_R_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A one-feature rule: sorted distinct values and their predicted classes. */
typedef struct datamunge_algorithms_OneRModel {
  size_t feature;    /**< Chosen feature (0 for an empty model). */
  int* values;       /**< Ascending rule values (rule_size). */
  int* classes;      /**< Predicted class per value (rule_size). */
  size_t rule_size;  /**< Number of rule entries. */
  int default_class; /**< Global training majority (fallback for unseen values). */
  size_t errors;     /**< Training errors of the chosen rule. */
  size_t total;      /**< Training rows (0 = untrained). */
} datamunge_algorithms_OneRModel;

/** @brief One (label, count) tally of a bucket. */
typedef struct datamunge_algorithms_OneRClassCount {
  int label;    /**< Class label. */
  size_t count; /**< Rows with that label. */
} datamunge_algorithms_OneRClassCount;

/** @brief One value bucket of a candidate feature. */
typedef struct datamunge_algorithms_OneRBucket {
  int value;          /**< Feature value. */
  int prediction;     /**< Majority label (smallest on ties). */
  size_t total;       /**< Rows in the bucket. */
  size_t errors;      /**< total minus the largest count. */
  size_t first_count; /**< Index of its first tally in the trace's counts. */
  size_t count_size;  /**< Number of tallies (ascending labels). */
} datamunge_algorithms_OneRBucket;

/** @brief One candidate feature. */
typedef struct datamunge_algorithms_OneRFeature {
  size_t feature;      /**< Feature index. */
  size_t errors;       /**< Sum of bucket errors. */
  size_t first_bucket; /**< Index of its first bucket in the trace's buckets. */
  size_t bucket_count; /**< Number of buckets (ascending values). */
} datamunge_algorithms_OneRFeature;

/** @brief Training history (all arrays library-allocated). */
typedef struct datamunge_algorithms_OneRTrace {
  datamunge_algorithms_OneRFeature* candidates;  /**< Candidates in feature order. */
  size_t candidate_count;                        /**< Number of candidates. */
  datamunge_algorithms_OneRBucket* buckets;      /**< All buckets. */
  size_t bucket_count;                           /**< Number of buckets. */
  datamunge_algorithms_OneRClassCount* counts;   /**< All tallies. */
  size_t count_size;                             /**< Number of tallies. */
  datamunge_algorithms_OneRModel model;          /**< The selected model. */
  size_t captured_entries; /**< Logical units: n*d + n, then 1 per candidate, 1 + 2k per bucket, 2R for the rule. */
} datamunge_algorithms_OneRTrace;

/** @brief Fixed-model evaluation (arrays library-allocated). */
typedef struct datamunge_algorithms_OneREvaluation {
  size_t rows;        /**< Evaluated rows. */
  size_t correct;     /**< Correct predictions. */
  size_t fallbacks;   /**< Rows whose value is not in the rule. */
  int* predictions;   /**< Prediction per row (rows). */
  int* classes;       /**< Ascending union of labels and predictions (class_count). */
  size_t class_count; /**< Number of classes. */
  size_t* confusion;  /**< Row-major [true][predicted] counts (class_count^2). */
} datamunge_algorithms_OneREvaluation;

/** @brief Releases the arrays of @p model (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_OneRModel_free(datamunge_algorithms_OneRModel* model);
/** @brief Releases the arrays of @p trace (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_OneRTrace_free(datamunge_algorithms_OneRTrace* trace);
/** @brief Releases the arrays of @p evaluation (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_OneREvaluation_free(datamunge_algorithms_OneREvaluation* evaluation);

/** @brief Trains the minimum-error single-feature rule.
 *  @param rows Feature rows (nrows pointers).
 *  @param row_sizes Row lengths (all equal and positive when nrows > 0).
 *  @param nrows Number of rows.
 *  @param labels Labels.
 *  @param nlabels Number of labels (must equal nrows).
 *  @param out Receives the model; free with datamunge_algorithms_OneRModel_free(). Empty input gives an
 *         empty model (total 0).
 *  @return DATAMUNGE_INVALID_ARGUMENT for inconsistent shapes, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_one_r_train(const int* const* rows, const size_t* row_sizes,
                                                                  size_t nrows, const int* labels, size_t nlabels,
                                                                  datamunge_algorithms_OneRModel* out);

/** @brief Trains and records every candidate and bucket, charging the logical units against a quota.
 *  @param rows Feature rows.
 *  @param row_sizes Row lengths.
 *  @param nrows Number of rows.
 *  @param labels Labels.
 *  @param nlabels Number of labels.
 *  @param max_entries Quota of captured units (0 = unlimited).
 *  @param out Receives the trace; free with datamunge_algorithms_OneRTrace_free().
 *  @return As datamunge_algorithms_one_r_train(); DATAMUNGE_LENGTH_ERROR when the quota is exceeded. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_one_r_train_trace(const int* const* rows,
                                                                        const size_t* row_sizes, size_t nrows,
                                                                        const int* labels, size_t nlabels,
                                                                        size_t max_entries,
                                                                        datamunge_algorithms_OneRTrace* out);

/** @brief Predicts one row with a fitted model.
 *  @param model A trained model (total > 0, errors <= total, nonempty rule, sorted values).
 *  @param x Feature row.
 *  @param size Row length (must exceed model->feature).
 *  @param out Receives the class.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an unusable model or a short row. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_one_r_predict(const datamunge_algorithms_OneRModel* model,
                                                                    const int* x, size_t size, int* out);

/** @brief Evaluates a fixed model on labelled rows (accuracy counts and confusion matrix).
 *  @param model A trained model.
 *  @param rows Feature rows.
 *  @param row_sizes Row lengths.
 *  @param nrows Number of rows.
 *  @param labels Labels.
 *  @param nlabels Number of labels.
 *  @param out Receives the evaluation; free with datamunge_algorithms_OneREvaluation_free().
 *  @return DATAMUNGE_INVALID_ARGUMENT for shapes, an unusable model or an absent feature,
 *          DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_one_r_evaluate(const datamunge_algorithms_OneRModel* model,
                                                                     const int* const* rows, const size_t* row_sizes,
                                                                     size_t nrows, const int* labels, size_t nlabels,
                                                                     datamunge_algorithms_OneREvaluation* out);

/** @brief Checks predictor/response names: nonempty, distinct, none equal to the response, and an
 *         n x d matrix whose element count fits size_t.
 *  @param predictors Predictor names.
 *  @param npredictors Number of predictors.
 *  @param response Response name.
 *  @param nrows Rows of the table.
 *  @return DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_one_r_check_names(const datamunge_text* predictors,
                                                                        size_t npredictors, datamunge_text response,
                                                                        size_t nrows);

/** @brief Converts a numeric column to int categories (finite, integral, in int range).
 *  @param values Values.
 *  @param valid Validity flags (nonzero = present), or NULL.
 *  @param n Number of values.
 *  @param out Caller buffer of n ints, or NULL to validate only.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a null or invalid value. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_one_r_categories(const double* values, const uint8_t* valid,
                                                                       size_t n, int* out);

/** @brief The 14-row weather (play tennis) dataset: outlook, temperature, humidity, windy.
 *  @param features Receives the row-major 14 x 4 categories.
 *  @param labels Receives the 14 labels.
 *  @param names Receives the 4 feature names. */
DATAMUNGE_C_API void datamunge_algorithms_one_r_weather_data(const int** features, const int** labels,
                                                             const char* const** names);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ONE_R_H */
