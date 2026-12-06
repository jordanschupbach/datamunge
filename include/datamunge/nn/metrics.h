/** @file metrics.h
 *  @brief Native confusion matrix statistics and classification ranking metrics.
 *  C++: metrics.hpp. */
#ifndef DATAMUNGE_NN_METRICS_H
#define DATAMUNGE_NN_METRICS_H

#include <datamunge/nn/dtype.h>

DATAMUNGE_C_BEGIN

/** @brief Classwise precision, recall, F1, IoU and support.
 *  Zero denominators yield zero except for IoU, which yields NaN when the class is absent.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ClassMetrics result;
 *  datamunge_nn_ConfusionMatrix_macro(view, &result);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_per_class() */
typedef struct datamunge_nn_ClassMetrics {
  double   precision; /**< True positives divided by predicted positives. */
  double   recall;    /**< True positives divided by actual positives. */
  double   f1;        /**< Twice true positives divided by combined support. */
  double   iou;       /**< Intersection over union, or NaN for an absent class. */
  uint64_t support;   /**< Number of actual positives, summed across classes for a macro result. */
} datamunge_nn_ClassMetrics;

/** @brief Borrow one row with room for the full class count.
 *  @param context Caller state.
 *  @param row True-class index.
 *  @return Read-only row of predicted-class counts. */
typedef const uint64_t* (*datamunge_nn_ConfusionReadRow)(const void* context, size_t row);

/** @brief Borrow a writable row with room for the full class count.
 *  @param context Caller state.
 *  @param row True-class index.
 *  @return Writable row of predicted-class counts. */
typedef uint64_t* (*datamunge_nn_ConfusionWriteRow)(void* context, size_t row);

/** @brief Read-only square count matrix, allowing rows stored in separate allocations.
 *  Borrowed rows remain valid throughout the operation. Accessors do not throw, and readers
 *  can share a matrix when it is not being mutated.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConfusionMatrixView view = {counts, 2, read_row};
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_accuracy() */
typedef struct datamunge_nn_ConfusionMatrixView {
  const void*                   context; /**< Caller state passed to the accessor. */
  size_t                        classes; /**< Positive number of classes. */
  datamunge_nn_ConfusionReadRow row;     /**< Borrows a count row by true-class index. */
} datamunge_nn_ConfusionMatrixView;

/** @brief Writable square count matrix, allowing rows stored in separate allocations.
 *  Rows and input labels must use disjoint storage. Mutating the same matrix from different
 *  threads requires external synchronization.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConfusionMatrixBuffer buffer = {counts, 2, write_row};
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_add() */
typedef struct datamunge_nn_ConfusionMatrixBuffer {
  void*                          context; /**< Caller state passed to the accessor. */
  size_t                         classes; /**< Positive number of classes. */
  datamunge_nn_ConfusionWriteRow row;     /**< Borrows a writable count row. */
} datamunge_nn_ConfusionMatrixBuffer;

/** @brief Increment the cell for one truth and prediction pair.
 *  @param matrix Writable count matrix.
 *  @param truth True class index.
 *  @param prediction Predicted class index.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OUT_OF_RANGE.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ConfusionMatrix_add(buffer, 1, 0);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_add_labels() */
DATAMUNGE_C_API datamunge_status datamunge_nn_ConfusionMatrix_add(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    size_t                             truth,
    size_t                             prediction);

/** @brief Count pairs of packed class labels in observation order.
 *  On a bad class index, all preceding pairs have already been counted.
 *  @param matrix Writable count matrix.
 *  @param truth Borrowed Int32 or Int64 true labels.
 *  @param truth_dtype Type of the truth labels.
 *  @param prediction Borrowed Int32 or Int64 predicted labels.
 *  @param prediction_dtype Type of the predictions.
 *  @param count Number of pairs.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int32_t truth[] = {0, 1};
 *  int64_t prediction[] = {1, 1};
 *  datamunge_nn_ConfusionMatrix_add_labels(buffer, truth, DATAMUNGE_NN_INT32, prediction,
 * DATAMUNGE_NN_INT64, 2);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_add() */
DATAMUNGE_C_API datamunge_status datamunge_nn_ConfusionMatrix_add_labels(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    const void*                        truth,
    datamunge_nn_DType                 truth_dtype,
    const void*                        prediction,
    datamunge_nn_DType                 prediction_dtype,
    size_t                             count);

/** @brief Replace the rows with packed Int32 or Int64 counts after validating the input.
 *  @param matrix Writable count matrix.
 *  @param counts Borrowed nonnegative source counts, classes squared, row-major.
 *  @param dtype Source count type.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int32_t source[] = {3, 1, 2, 4};
 *  datamunge_nn_ConfusionMatrix_set_counts(buffer, source, DATAMUNGE_NN_INT32);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_copy_counts() */
DATAMUNGE_C_API datamunge_status datamunge_nn_ConfusionMatrix_set_counts(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    const void*                        counts,
    datamunge_nn_DType                 dtype);

/** @brief Copy the counts to packed Int64, keeping the low 64 bits of each count.
 *  @param matrix Borrowed count matrix.
 *  @param out Writable array of classes squared values, disjoint from the rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t packed[4];
 *  datamunge_nn_ConfusionMatrix_copy_counts(view, packed);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_set_counts() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_ConfusionMatrix_copy_counts(datamunge_nn_ConfusionMatrixView matrix, int64_t* out);

/** @brief Calculate the precision, recall, F1, IoU and support of one class.
 *  @param matrix Borrowed count matrix.
 *  @param index Class index.
 *  @param out Receives the metrics.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OUT_OF_RANGE.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ClassMetrics positive;
 *  datamunge_nn_ConfusionMatrix_per_class(view, 1, &positive);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_macro() */
DATAMUNGE_C_API datamunge_status datamunge_nn_ConfusionMatrix_per_class(
    datamunge_nn_ConfusionMatrixView matrix,
    size_t                           index,
    datamunge_nn_ClassMetrics*       out);

/** @brief Calculate the fraction of counts on the matrix diagonal.
 *  @param matrix Borrowed count matrix.
 *  @param out Receives the accuracy.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LOGIC_ERROR for zero total count.
 *  @par Example
 *  @code{.c}
 *  double accuracy;
 *  datamunge_nn_ConfusionMatrix_accuracy(view, &accuracy);
 *  @endcode
 *  @see datamunge_nn_accuracy_packed() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_ConfusionMatrix_accuracy(datamunge_nn_ConfusionMatrixView matrix, double* out);

/** @brief Average precision, recall, F1 and defined IoU over classes and sum the support.
 *  @param matrix Borrowed count matrix.
 *  @param out Receives the macro metrics.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_ClassMetrics metrics;
 *  datamunge_nn_ConfusionMatrix_macro(view, &metrics);
 *  @endcode
 *  @see datamunge_nn_ConfusionMatrix_per_class() */
DATAMUNGE_C_API datamunge_status datamunge_nn_ConfusionMatrix_macro(
    datamunge_nn_ConfusionMatrixView matrix,
    datamunge_nn_ClassMetrics*       out);

/** @brief Fraction of matching predictions and labels using Float64 comparisons.
 *  @param prediction Packed values in prediction_dtype.
 *  @param prediction_dtype Dtype of the predictions.
 *  @param truth Packed values in truth_dtype.
 *  @param truth_dtype Dtype of the labels.
 *  @param count Positive number of pairs.
 *  @param out Receives the accuracy.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int32_t prediction[] = {1, 1}, truth[] = {0, 1};
 *  double accuracy;
 *  datamunge_nn_accuracy_packed(prediction, DATAMUNGE_NN_INT32, truth, DATAMUNGE_NN_INT32, 2,
 * &accuracy);
 *  @endcode
 *  @see datamunge_nn_top_k_accuracy_packed() */
DATAMUNGE_C_API datamunge_status datamunge_nn_accuracy_packed(
    const void*        prediction,
    datamunge_nn_DType prediction_dtype,
    const void*        truth,
    datamunge_nn_DType truth_dtype,
    size_t             count,
    double*            out);

/** @brief Fraction of rows where fewer than k scores strictly exceed the true label's score.
 *  @param scores Finite row-major scores with rows times classes elements.
 *  @param score_dtype Dtype of the scores. Comparisons use Float64.
 *  @param labels Packed integer labels with one element per row.
 *  @param label_dtype Int32 or Int64.
 *  @param rows Positive row count.
 *  @param classes Positive class count.
 *  @param k Positive rank cutoff at or below classes.
 *  @param out Receives the fraction.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  float scores[] = {0, 1, 2, 3};
 *  int32_t labels[] = {0, 1};
 *  double accuracy;
 *  datamunge_nn_top_k_accuracy_packed(scores, DATAMUNGE_NN_FLOAT32, labels, DATAMUNGE_NN_INT32, 2,
 * 2, 1, &accuracy);
 *  @endcode
 *  @see datamunge_nn_accuracy_packed() */
DATAMUNGE_C_API datamunge_status datamunge_nn_top_k_accuracy_packed(
    const void*        scores,
    datamunge_nn_DType score_dtype,
    const void*        labels,
    datamunge_nn_DType label_dtype,
    size_t             rows,
    size_t             classes,
    size_t             k,
    double*            out);

/** @brief Area under a binary ROC curve, giving equal-score pairs half credit.
 *  @param truth Packed binary labels with both classes present.
 *  @param scores Packed finite classifier scores.
 *  @param count Number of pairs.
 *  @param out Receives the AUC.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  double auc;
 *  datamunge_nn_roc_auc((int[]){0, 1}, (double[]){0, 1}, 2, &auc); // 1
 *  @endcode
 *  @see datamunge_nn_average_precision() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_roc_auc(const int* truth, const double* scores, size_t count, double* out);

/** @brief Step-interpolated area under the precision-recall curve with ties grouped.
 *  @param truth Packed binary labels. An all-negative sample gives zero.
 *  @param scores Packed finite classifier scores.
 *  @param count Positive number of pairs.
 *  @param out Receives the average precision.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  double precision;
 *  datamunge_nn_average_precision((int[]){0, 1}, (double[]){1, 1}, 2, &precision); // 0.5
 *  @endcode
 *  @see datamunge_nn_roc_auc() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_average_precision(const int* truth, const double* scores, size_t count, double* out);

DATAMUNGE_C_END
#endif
