/** @file metrics_impl.h
 *  @brief Shared inline count kernels so the C++ adapter can specialize its row callback. */
#ifndef DATAMUNGE_NN_METRICS_IMPL_H
#define DATAMUNGE_NN_METRICS_IMPL_H

#include <datamunge/nn/metrics.h>
#include <math.h>
#include <string.h>

/** @brief Zero-safe ratio. */
static inline double datamunge_nn_metric_ratio(double numerator, double denominator) {
  return denominator ? numerator / denominator : 0.0;
}

/** @brief Shared shape diagnostic for readonly and writable matrix adapters. */
static inline datamunge_status datamunge_nn_metric_missing_matrix(void) {
  return datamunge_error(
      DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix: need at least one class and a row accessor");
}

/** @brief Class index diagnostic. */
static inline datamunge_status datamunge_nn_metric_bad_class(void) {
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ConfusionMatrix: class label out of range");
}

/** @brief Add one observation to a validated writable matrix. */
static inline bool datamunge_nn_confusion_add_inline(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    size_t                             truth,
    size_t                             prediction) {
  if (truth >= matrix.classes || prediction >= matrix.classes)
    return false;
  ++matrix.row(matrix.context, truth)[prediction];
  return true;
}

/** @brief Copy rows into a packed signed buffer. */
static inline datamunge_status datamunge_nn_confusion_copy_inline(
    datamunge_nn_ConfusionMatrixView matrix,
    int64_t*                         out) {
  if (!matrix.row)
    return datamunge_nn_metric_missing_matrix();
  const size_t n = matrix.classes;
  if (!n)
    return DATAMUNGE_OK;
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix: missing count buffer");
  if (n > SIZE_MAX / sizeof *out / n)
    return datamunge_error(DATAMUNGE_OVERFLOW, "ConfusionMatrix: count extent overflow");
  for (size_t i = 0; i < n; ++i)
    memcpy(out + n * i, matrix.row(matrix.context, i), n * sizeof *out);
  return DATAMUNGE_OK;
}

/** @brief Sum one row with the unsigned wraparound of the count table. */
static inline uint64_t datamunge_nn_metric_row_sum(const uint64_t* row, size_t size) {
  uint64_t count = 0;
  for (size_t i = 0; i < size; ++i)
    count += row[i];
  return count;
}

/** @brief Derive ratios from exact counts, preserving absent-class IoU behavior. */
static inline datamunge_nn_ClassMetrics
datamunge_nn_metric_class_metrics(uint64_t tp, uint64_t support, uint64_t predicted) {
  const uint64_t                  combined = support + predicted;
  const datamunge_nn_ClassMetrics result   = {
      datamunge_nn_metric_ratio((double)tp, (double)predicted),
      datamunge_nn_metric_ratio((double)tp, (double)support),
      datamunge_nn_metric_ratio(2.0 * (double)tp, (double)combined),
      combined > tp ? datamunge_nn_metric_ratio((double)tp, (double)(combined - tp)) : NAN,
      support};
  return result;
}

/** @brief Calculate class metrics for an in-range index. */
static inline datamunge_nn_ClassMetrics datamunge_nn_confusion_per_class_inline(
    datamunge_nn_ConfusionMatrixView matrix,
    size_t                           index) {
  const uint64_t* row     = matrix.row(matrix.context, index);
  uint64_t        support = 0, predicted = 0;
  for (size_t r = 0; r < matrix.classes; ++r) {
    support += row[r];
    predicted += matrix.row(matrix.context, r)[index];
  }
  return datamunge_nn_metric_class_metrics(row[index], support, predicted);
}

/** @brief Calculate diagonal coverage, returning false when the count sum is zero. */
static inline bool datamunge_nn_confusion_accuracy_inline(
    datamunge_nn_ConfusionMatrixView matrix,
    double*                          out) {
  uint64_t correct = 0, count = 0;
  for (size_t i = 0; i < matrix.classes; ++i) {
    const uint64_t* row = matrix.row(matrix.context, i);
    correct += row[i];
    count += datamunge_nn_metric_row_sum(row, matrix.classes);
  }
  if (!count)
    return false;
  *out = datamunge_nn_metric_ratio((double)correct, (double)count);
  return true;
}

/** @brief Read an exact signed label from a validated packed Int32 or Int64 array. */
static inline int64_t
datamunge_nn_metric_label_at(const void* data, datamunge_nn_DType dtype, size_t i) {
  return dtype == DATAMUNGE_NN_INT32 ? ((const int32_t*)data)[i] : ((const int64_t*)data)[i];
}

/** @brief Validate and import counts from a packed, typed source. */
static inline datamunge_status datamunge_nn_confusion_set_inline(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    const void*                        counts,
    datamunge_nn_DType                 dtype) {
  if (!matrix.classes || !matrix.row)
    return datamunge_nn_metric_missing_matrix();
  if (!counts || !datamunge_nn_dtype_is_integral(dtype))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "ConfusionMatrix::from_counts: need a nonempty square integer tensor");
  const size_t n = matrix.classes;
  if (n > SIZE_MAX / sizeof(uint64_t) / n)
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "ConfusionMatrix::from_counts: count extent overflow");
  for (size_t i = 0; i < n * n; ++i)
    if (datamunge_nn_metric_label_at(counts, dtype, i) < 0)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix::from_counts: counts must be nonnegative");
  for (size_t r = 0; r < n; ++r) {
    uint64_t* row = matrix.row(matrix.context, r);
    if (dtype == DATAMUNGE_NN_INT64) {
      memcpy(row, (const int64_t*)counts + r * n, n * sizeof *row);
    } else {
      for (size_t c = 0; c < n; ++c)
        row[c] = (uint64_t)((const int32_t*)counts)[r * n + c];
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Compute macro metrics with a workspace of two counts per class. */
static inline datamunge_nn_ClassMetrics datamunge_nn_confusion_macro_inline(
    datamunge_nn_ConfusionMatrixView matrix,
    uint64_t*                        workspace) {
  const size_t n         = matrix.classes;
  uint64_t*    predicted = workspace;
  uint64_t*    support   = workspace + n;
  for (size_t c = 0; c < n; ++c)
    predicted[c] = 0;

  for (size_t r = 0; r < n; ++r) {
    const uint64_t* row   = matrix.row(matrix.context, r);
    uint64_t        count = 0;
    for (size_t c = 0; c < n; ++c) {
      count += row[c];
      predicted[c] += row[c];
    }
    support[r] = count;
  }

  datamunge_nn_ClassMetrics result  = {0, 0, 0, 0, 0};
  size_t                    present = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_nn_ClassMetrics cur = datamunge_nn_metric_class_metrics(
        matrix.row(matrix.context, i)[i], support[i], predicted[i]);
    result.precision += cur.precision;
    result.recall += cur.recall;
    result.f1 += cur.f1;
    result.support += cur.support;
    if (isfinite(cur.iou)) {
      result.iou += cur.iou;
      ++present;
    }
  }
  result.precision /= (double)n;
  result.recall /= (double)n;
  result.f1 /= (double)n;
  result.iou = present ? result.iou / (double)present : NAN;
  return result;
}

#endif
