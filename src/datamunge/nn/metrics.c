/** @file metrics.c
 *  @brief Ordered count totals, classification accuracy and stable score ranking. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/metrics.h>
#include <float.h>
#include <math.h>
#include <string.h>

#include "dtype_impl.h"
#include "metrics_impl.h"

datamunge_status datamunge_nn_ConfusionMatrix_add(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    size_t                             truth,
    size_t                             prediction) {
  if (!matrix.row)
    return datamunge_nn_metric_missing_matrix();
  return datamunge_nn_confusion_add_inline(matrix, truth, prediction)
             ? DATAMUNGE_OK
             : datamunge_nn_metric_bad_class();
}

datamunge_status datamunge_nn_ConfusionMatrix_add_labels(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    const void*                        truth,
    datamunge_nn_DType                 truth_dtype,
    const void*                        prediction,
    datamunge_nn_DType                 prediction_dtype,
    size_t                             count) {
  if (!matrix.row)
    return datamunge_nn_metric_missing_matrix();
  if (!datamunge_nn_dtype_is_integral(truth_dtype) ||
      !datamunge_nn_dtype_is_integral(prediction_dtype) || (count && (!truth || !prediction)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix::add: expected packed integer labels");
  if (count > SIZE_MAX / datamunge_nn_dtype_size_inline(truth_dtype) ||
      count > SIZE_MAX / datamunge_nn_dtype_size_inline(prediction_dtype))
    return datamunge_error(DATAMUNGE_OVERFLOW, "ConfusionMatrix::add: label extent overflow");
  for (size_t i = 0; i < count; ++i) {
    const int64_t t = datamunge_nn_metric_label_at(truth, truth_dtype, i);
    const int64_t p = datamunge_nn_metric_label_at(prediction, prediction_dtype, i);
    if (t < 0 || p < 0 || (uint64_t)t >= matrix.classes || (uint64_t)p >= matrix.classes)
      return datamunge_nn_metric_bad_class();
    ++matrix.row(matrix.context, (size_t)t)[(size_t)p];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_ConfusionMatrix_set_counts(
    datamunge_nn_ConfusionMatrixBuffer matrix,
    const void*                        counts,
    datamunge_nn_DType                 dtype) {
  return datamunge_nn_confusion_set_inline(matrix, counts, dtype);
}

datamunge_status datamunge_nn_ConfusionMatrix_copy_counts(
    datamunge_nn_ConfusionMatrixView matrix,
    int64_t*                         out) {
  return datamunge_nn_confusion_copy_inline(matrix, out);
}

datamunge_status datamunge_nn_ConfusionMatrix_per_class(
    datamunge_nn_ConfusionMatrixView matrix,
    size_t                           index,
    datamunge_nn_ClassMetrics*       out) {
  if (!matrix.row)
    return datamunge_nn_metric_missing_matrix();
  if (index >= matrix.classes)
    return datamunge_nn_metric_bad_class();
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix: missing result");
  *out = datamunge_nn_confusion_per_class_inline(matrix, index);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_ConfusionMatrix_accuracy(
    datamunge_nn_ConfusionMatrixView matrix,
    double*                          out) {
  if (!matrix.row)
    return datamunge_nn_metric_missing_matrix();
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix: missing result");
  if (!datamunge_nn_confusion_accuracy_inline(matrix, out))
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "ConfusionMatrix: accuracy needs observations");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_ConfusionMatrix_macro(
    datamunge_nn_ConfusionMatrixView matrix,
    datamunge_nn_ClassMetrics*       out) {
  if (!matrix.classes || !matrix.row)
    return datamunge_nn_metric_missing_matrix();
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConfusionMatrix: missing result");
  const size_t n = matrix.classes;
  uint64_t     local[128];
  if (n > SIZE_MAX / sizeof(uint64_t) / 2)
    return datamunge_error(DATAMUNGE_OVERFLOW, "ConfusionMatrix: macro workspace extent overflow");
  uint64_t* workspace = n <= 64 ? local : datamunge_alloc(2 * n * sizeof *workspace);
  if (!workspace)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ConfusionMatrix: macro workspace allocation");
  *out = datamunge_nn_confusion_macro_inline(matrix, workspace);
  if (workspace != local)
    datamunge_free(workspace);
  return DATAMUNGE_OK;
}

/** @brief Count same-dtype predictions without converting or copying the inputs. */
#define COUNT_ACCURACY(TYPE)           \
  do {                                 \
    const TYPE* p = prediction;        \
    const TYPE* t = truth;             \
    for (size_t i = 0; i < count; ++i) \
      correct += p[i] == t[i];         \
  } while (0)

datamunge_status datamunge_nn_accuracy_packed(
    const void*        prediction,
    datamunge_nn_DType prediction_dtype,
    const void*        truth,
    datamunge_nn_DType truth_dtype,
    size_t             count,
    double*            out) {
  if (count == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "accuracy: no labels");
  const size_t pw = datamunge_nn_dtype_size_inline(prediction_dtype);
  const size_t tw = datamunge_nn_dtype_size_inline(truth_dtype);
  if (!prediction || !truth || !out || !pw || !tw)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "accuracy: invalid dtype or buffer");
  if (count > SIZE_MAX / pw || count > SIZE_MAX / tw)
    return datamunge_error(DATAMUNGE_OVERFLOW, "accuracy: label extent overflow");
  size_t correct = 0;
  if (prediction_dtype == DATAMUNGE_NN_FLOAT64 && truth_dtype == DATAMUNGE_NN_FLOAT64) {
    COUNT_ACCURACY(double);
  } else if (prediction_dtype == DATAMUNGE_NN_FLOAT32 && truth_dtype == DATAMUNGE_NN_FLOAT32) {
    COUNT_ACCURACY(float);
  } else if (prediction_dtype == DATAMUNGE_NN_INT32 && truth_dtype == DATAMUNGE_NN_INT32) {
    COUNT_ACCURACY(int32_t);
  } else {
    const uint8_t* p = prediction;
    const uint8_t* t = truth;
    for (size_t i = 0; i < count; ++i)
      correct += datamunge_nn_dtype_read_f64_inline(p + i * pw, prediction_dtype) ==
                 datamunge_nn_dtype_read_f64_inline(t + i * tw, truth_dtype);
  }
  *out = (double)correct / (double)count;
  return DATAMUNGE_OK;
}
#undef COUNT_ACCURACY

/** @brief Count scores exceeding a validated target without a sorting pass. */
#define TOP_K_FLOAT(TYPE)                                                                         \
  do {                                                                                            \
    const TYPE* data = scores;                                                                    \
    for (size_t r = 0; r < rows; ++r) {                                                           \
      const int64_t label = datamunge_nn_metric_label_at(labels, label_dtype, r);                 \
      if (label < 0 || (uint64_t)label >= classes)                                                \
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top_k_accuracy: label out of range"); \
      const TYPE* row    = data + r * classes;                                                    \
      const TYPE  target = row[label];                                                            \
      size_t      higher = 0;                                                                     \
      for (size_t c = 0; c < classes; ++c) {                                                      \
        if (!isfinite(row[c]))                                                                    \
          return datamunge_error(                                                                 \
              DATAMUNGE_INVALID_ARGUMENT, "top_k_accuracy: scores must be finite");               \
        higher += row[c] > target;                                                                \
      }                                                                                           \
      correct += higher < k;                                                                      \
    }                                                                                             \
  } while (0)

datamunge_status datamunge_nn_top_k_accuracy_packed(
    const void*        scores,
    datamunge_nn_DType score_dtype,
    const void*        labels,
    datamunge_nn_DType label_dtype,
    size_t             rows,
    size_t             classes,
    size_t             k,
    double*            out) {
  if (!rows || !k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top_k_accuracy: invalid inputs");
  if (k > classes)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "top_k_accuracy: k exceeds number of classes");
  const size_t width = datamunge_nn_dtype_size_inline(score_dtype);
  if (!datamunge_nn_dtype_is_integral(label_dtype) || !scores || !labels || !width || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top_k_accuracy: invalid dtype or buffer");
  if (rows > SIZE_MAX / width / classes ||
      rows > SIZE_MAX / datamunge_nn_dtype_size_inline(label_dtype))
    return datamunge_error(DATAMUNGE_OVERFLOW, "top_k_accuracy: score or label extent overflow");

  size_t correct = 0;
  if (score_dtype == DATAMUNGE_NN_FLOAT64) {
    TOP_K_FLOAT(double);
  } else if (score_dtype == DATAMUNGE_NN_FLOAT32) {
    TOP_K_FLOAT(float);
  } else {
    const uint8_t* data = scores;
    for (size_t r = 0; r < rows; ++r) {
      const int64_t label = datamunge_nn_metric_label_at(labels, label_dtype, r);
      if (label < 0 || (uint64_t)label >= classes)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top_k_accuracy: label out of range");
      const uint8_t* row = data + r * classes * width;
      const double   target =
          datamunge_nn_dtype_read_f64_inline(row + (size_t)label * width, score_dtype);
      size_t higher = 0;
      for (size_t c = 0; c < classes; ++c)
        higher += datamunge_nn_dtype_read_f64_inline(row + c * width, score_dtype) > target;
      correct += higher < k;
    }
  }
  *out = (double)correct / (double)rows;
  return DATAMUNGE_OK;
}
#undef TOP_K_FLOAT

/** @brief Validated score and label used in stable descending order. */
typedef struct Ranked {
  uint64_t key;
  int      label;
} Ranked;

_Static_assert(
    sizeof(double) == sizeof(uint64_t) && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
    "Ranking keys require IEEE binary64 scores");

/** @brief Map finite IEEE doubles to ascending integer keys for descending numeric order. */
static uint64_t rank_key(double score) {
  uint64_t bits;
  memcpy(&bits, &score, sizeof bits);
  const uint64_t sign = UINT64_C(1) << 63;
  if ((bits & (sign - 1)) == 0)
    bits = 0; // Both zero signs belong to the same tied group.
  return bits & sign ? bits : ~(bits | sign);
}

/** @brief Stable sort small score arrays in place with insertion leaves and a reusable merge
 * buffer. */
static void merge_sort_scores(Ranked* entries, Ranked* scratch, size_t n) {
  if (n <= 16) {
    for (size_t i = 1; i < n; ++i) {
      const Ranked current = entries[i];
      size_t       j       = i;
      while (j && entries[j - 1].key > current.key) {
        entries[j] = entries[j - 1];
        --j;
      }
      entries[j] = current;
    }
    return;
  }
  const size_t mid = n / 2;
  merge_sort_scores(entries, scratch, mid);
  merge_sort_scores(entries + mid, scratch, n - mid);
  if (entries[mid - 1].key <= entries[mid].key)
    return;
  memcpy(scratch, entries, mid * sizeof *entries);
  size_t left = 0, right = mid, out = 0;
  while (left < mid && right < n) {
    if (scratch[left].key <= entries[right].key)
      entries[out++] = scratch[left++];
    else
      entries[out++] = entries[right++];
  }
  if (left < mid)
    memcpy(entries + out, scratch + left, (mid - left) * sizeof *entries);
}

/** @brief Stable noncomparison sort, skipping bytes that are identical across all keys. */
static Ranked* radix_sort_scores(Ranked* data, Ranked* work, size_t n, uint64_t varying) {
  for (unsigned shift = 0; shift < 64; shift += 8) {
    if (((varying >> shift) & 255) == 0)
      continue;
    size_t offsets[256] = {0};
    for (size_t i = 0; i < n; ++i)
      ++offsets[(data[i].key >> shift) & 255];
    size_t offset = 0;
    for (size_t bucket = 0; bucket < 256; ++bucket) {
      const size_t count = offsets[bucket];
      offsets[bucket]    = offset;
      offset += count;
    }
    for (size_t i = 0; i < n; ++i) {
      const size_t bucket     = (data[i].key >> shift) & 255;
      work[offsets[bucket]++] = data[i];
    }
    Ranked* const old = data;
    data              = work;
    work              = old;
  }
  return data;
}

/** @brief Partition medium inputs by the six most significant varying bits, then sort each bucket.
 */
static Ranked* bucket_sort_scores(Ranked* data, Ranked* work, size_t n, uint64_t varying) {
  unsigned shift = 0;
  for (; varying > 63; varying >>= 1)
    ++shift;
  size_t offsets[64] = {0};
  for (size_t i = 0; i < n; ++i)
    ++offsets[(data[i].key >> shift) & 63];
  size_t offset = 0;
  for (size_t bucket = 0; bucket < 64; ++bucket) {
    const size_t count = offsets[bucket];
    offsets[bucket]    = offset;
    offset += count;
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t bucket     = (data[i].key >> shift) & 63;
    work[offsets[bucket]++] = data[i];
  }
  size_t start = 0;
  for (size_t bucket = 0; bucket < 64; ++bucket) {
    const size_t end = offsets[bucket];
    if (end - start > 1)
      merge_sort_scores(work + start, data, end - start);
    start = end;
  }
  return work;
}

/** @brief Inspect scores in descending tied groups, accumulating either ROC wins or PR area. */
static double grouped_area(const Ranked* ranked, size_t count, size_t positive, bool roc) {
  double       tp = 0, sum = 0;
  const double positives = (double)positive;
  for (size_t i = 0; i < count;) {
    size_t j     = i;
    double added = 0, negatives = 0;
    do {
      added += ranked[j].label;
      negatives += 1 - ranked[j].label;
      ++j;
    } while (j < count && ranked[j].key == ranked[i].key);

    if (roc) {
      sum += negatives * (tp + 0.5 * added);
      tp += added;
    } else {
      tp += added;
      sum += added / positives * tp / (double)j;
    }
    i = j;
  }
  return roc ? sum / (positives * ((double)count - positives)) : sum;
}

/** @brief Validate binary observations, build a ranked buffer and evaluate the chosen curve. */
static datamunge_status
ranking(const int* truth, const double* scores, size_t count, bool roc, double* out) {
  if (!count || !truth || !scores || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ranking: invalid inputs");
  if (count > SIZE_MAX / sizeof(Ranked) / 2)
    return datamunge_error(DATAMUNGE_OVERFLOW, "ranking: workspace extent overflow");
  Ranked       local[96];
  const bool   use_radix = count >= 192;
  const size_t needed    = count + (use_radix ? count : count / 2);
  Ranked*      ranked    = count <= 64 ? local : datamunge_alloc(needed * sizeof *ranked);
  if (!ranked)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ranking: allocate score workspace");

  size_t   positives    = 0;
  uint64_t first_key[2] = {0, 0};
  uint64_t varying      = 0;
  bool     sorted       = true;
  size_t   i            = 0;
  for (; i < count; ++i) {
    if ((truth[i] != 0 && truth[i] != 1) || !isfinite(scores[i]))
      break;
    positives += (size_t)truth[i];
    const uint64_t key  = rank_key(scores[i]);
    const size_t   sign = key >> 63;
    if (!first_key[sign])
      first_key[sign] = key;
    varying |= key ^ first_key[sign];
    if (i)
      sorted = sorted && ranked[i - 1].key <= key;
    ranked[i] = (Ranked){key, truth[i]};
  }

  datamunge_status status = DATAMUNGE_OK;
  if (i < count) {
    status = datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ranking: needs binary labels and finite scores");
  } else if (roc && (positives == 0 || positives == count)) {
    status =
        datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "roc_auc: needs positive and negative labels");
  } else if (!positives) {
    *out = 0.0;
  } else {
    const Ranked* order = ranked;
    if (!sorted) {
      // Constant bytes may differ between signs. Their order is resolved by the most significant
      // bit.
      if (first_key[0] && first_key[1])
        varying |= UINT64_C(1) << 63;
      unsigned passes = 0;
      for (uint64_t mask = varying; mask; mask >>= 8)
        passes += (mask & 255) != 0;
      if (count >= 2048 || (use_radix && passes <= 4))
        order = radix_sort_scores(ranked, ranked + count, count, varying);
      else if (use_radix)
        order = bucket_sort_scores(ranked, ranked + count, count, varying);
      else
        merge_sort_scores(ranked, ranked + count, count);
    }
    *out = grouped_area(order, count, positives, roc);
  }
  if (ranked != local)
    datamunge_free(ranked);
  return status;
}

datamunge_status
datamunge_nn_roc_auc(const int* truth, const double* scores, size_t count, double* out) {
  return ranking(truth, scores, count, true, out);
}

datamunge_status
datamunge_nn_average_precision(const int* truth, const double* scores, size_t count, double* out) {
  return ranking(truth, scores, count, false, out);
}
