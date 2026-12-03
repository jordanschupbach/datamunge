/** @file zero_r.h
 *  @brief Column adapters for the integer-label ZeroR baseline: label validation, class counts,
 *         per-class confusion summaries and held-out evaluation without refitting.
 *
 *  A response column is a numeric array with an optional validity mask (nonzero = present).
 *  Labels must be present, finite, integral and within int's range.
 *
 *  C++: datamunge/algorithms/zero_r.hpp wraps this API (zero_r_train, zero_r_counts,
 *  zero_r_confusion, zero_r_evaluate on DataFrame columns).
 *
 *  Reference: Weka ZeroR classifier; K. H. Brodersen et al. (2010), The balanced accuracy and its
 *  posterior distribution.
 */
#ifndef DATAMUNGE_ALGORITHMS_ZERO_R_H
#define DATAMUNGE_ALGORITHMS_ZERO_R_H

#include <datamunge/algorithms/rule_learners.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Class counts, sorted by class (arrays library-allocated; release with
 *         datamunge_algorithms_ZeroRCounts_free()). */
typedef struct datamunge_algorithms_ZeroRCounts {
  double* class_values; /**< Distinct classes, increasing. */
  double* count;        /**< Rows per class. */
  double* proportion;   /**< count / rows. */
  size_t rows;          /**< Number of classes. */
} datamunge_algorithms_ZeroRCounts;

/** @brief Per-class confusion summary of a fixed ZeroR decision (release with
 *         datamunge_algorithms_ZeroRConfusion_free()). */
typedef struct datamunge_algorithms_ZeroRConfusion {
  double* class_values;  /**< Sorted union of observed classes and the prediction. */
  double* support;       /**< Evaluation rows per class. */
  double* predicted;     /**< Rows predicted as the class (all rows for the prediction). */
  double* true_positive; /**< Correct predictions of the class. */
  double* recall;        /**< 1 for an observed predicted class, else 0. */
  double* precision;     /**< true_positive / rows for the prediction, else 0. */
  size_t rows;           /**< Number of classes. */
} datamunge_algorithms_ZeroRConfusion;

/** @brief One-row evaluation summary (C++ zero_r_evaluate() columns). */
typedef struct datamunge_algorithms_ZeroREvaluation {
  double prediction;        /**< The model's class. */
  double training_rows;     /**< model total. */
  double training_accuracy; /**< majority_count / total. */
  double evaluated_rows;    /**< Evaluation rows. */
  double observed_classes;  /**< Classes with support. */
  double accuracy;          /**< Correct / evaluated rows. */
  double balanced_accuracy; /**< Mean recall over observed classes. */
} datamunge_algorithms_ZeroREvaluation;

/** @brief Releases the arrays of @p counts and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_ZeroRCounts_free(datamunge_algorithms_ZeroRCounts* counts);

/** @brief Releases the arrays of @p confusion and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_ZeroRConfusion_free(datamunge_algorithms_ZeroRConfusion* confusion);

/** @brief Converts a response column to int labels, row by row.
 *  @param values Column values (@p n).
 *  @param valid Validity mask (@p n entries) or NULL for no nulls.
 *  @param n Rows.
 *  @param out Receives @p n labels (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("NullableColumn::at cannot access null value"
 *          for the first null, "ZeroR: expected finite integer labels in int range" for the first
 *          invalid value, whichever row comes first). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zero_r_labels(const double* values, const uint8_t* valid,
                                                                    size_t n, int* out);

/** @brief Trains ZeroR on a response column (see datamunge_algorithms_zero_r_labels()).
 *  @return The label errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zero_r_train_column(const double* values, const uint8_t* valid,
                                                                          size_t n,
                                                                          datamunge_algorithms_ZeroRModel* out);

/** @brief Class counts and proportions of a response column (no rows for empty input).
 *  @return The label errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zero_r_counts(const double* values, const uint8_t* valid,
                                                                    size_t n, datamunge_algorithms_ZeroRCounts* out);

/** @brief Per-class confusion of @p model on an evaluation column.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("zero_r_confusion: empty model or evaluation data", checked
 *          first), the label errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zero_r_confusion(const datamunge_algorithms_ZeroRModel* model,
                                                                       const double* values, const uint8_t* valid,
                                                                       size_t n,
                                                                       datamunge_algorithms_ZeroRConfusion* out);

/** @brief Ordinary and balanced accuracy of @p model on an evaluation column.
 *  @return As datamunge_algorithms_zero_r_confusion(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_zero_r_evaluate(const datamunge_algorithms_ZeroRModel* model,
                                                                      const double* values, const uint8_t* valid,
                                                                      size_t n,
                                                                      datamunge_algorithms_ZeroREvaluation* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ZERO_R_H */
