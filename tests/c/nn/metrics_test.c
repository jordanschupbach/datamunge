/** @file metrics_test.c
 *  @brief Native confusion matrices, exact class labels, accuracy and tied score sweeps. */
#include <datamunge/nn/metrics.h>
#include <float.h>

#include "../check.h"

typedef struct Counts {
  uint64_t values[3][3];
} Counts;

static const uint64_t* read_row(const void* context, size_t row) {
  return ((const Counts*)context)->values[row];
}

static uint64_t* write_row(void* context, size_t row) {
  return ((Counts*)context)->values[row];
}

/** @brief Compare native ROC ties against exhaustive positive-negative pairing. */
static double direct_auc(const int* truth, const double* scores, size_t n) {
  double wins  = 0;
  size_t pairs = 0;
  for (size_t a = 0; a < n; ++a) {
    if (!truth[a])
      continue;
    for (size_t b = 0; b < n; ++b) {
      if (truth[b])
        continue;
      ++pairs;
      wins += scores[a] > scores[b] ? 1.0 : scores[a] == scores[b] ? 0.5 : 0.0;
    }
  }
  return wins / (double)pairs;
}

int main(void) {
  Counts                                   counts = {0};
  const datamunge_nn_ConfusionMatrixView   view   = {&counts, 3, read_row};
  const datamunge_nn_ConfusionMatrixBuffer buffer = {&counts, 3, write_row};
  double                                   accuracy;
  CHECK_STATUS(datamunge_nn_ConfusionMatrix_accuracy(view, &accuracy), DATAMUNGE_LOGIC_ERROR);
  CHECK_OK(datamunge_nn_ConfusionMatrix_add(buffer, 0, 0));
  CHECK_STATUS(datamunge_nn_ConfusionMatrix_add(buffer, 3, 0), DATAMUNGE_OUT_OF_RANGE);
  CHECK_OK(datamunge_nn_ConfusionMatrix_add_labels(
      buffer, (int32_t[]){0, 1}, DATAMUNGE_NN_INT32, (int64_t[]){1, 0}, DATAMUNGE_NN_INT64, 2));
  CHECK_STATUS(
      datamunge_nn_ConfusionMatrix_add_labels(
          buffer,
          (int64_t[]){1, INT64_MAX},
          DATAMUNGE_NN_INT64,
          (int32_t[]){1, 0},
          DATAMUNGE_NN_INT32,
          2),
      DATAMUNGE_OUT_OF_RANGE);
  CHECK(counts.values[1][1] == 1);
  CHECK_OK(datamunge_nn_ConfusionMatrix_accuracy(view, &accuracy));
  CHECK(accuracy == 0.5);

  datamunge_nn_ClassMetrics metric;
  CHECK_OK(datamunge_nn_ConfusionMatrix_per_class(view, 0, &metric));
  CHECK(
      metric.precision == 0.5 && metric.recall == 0.5 && metric.f1 == 0.5 &&
      metric.iou == 1.0 / 3.0);
  CHECK(metric.support == 2);
  CHECK_OK(datamunge_nn_ConfusionMatrix_per_class(view, 2, &metric));
  CHECK(metric.precision == 0.0 && metric.recall == 0.0 && metric.f1 == 0.0 && isnan(metric.iou));
  CHECK_OK(datamunge_nn_ConfusionMatrix_macro(view, &metric));
  CHECK(metric.precision == 1.0 / 3.0 && metric.iou == 1.0 / 3.0 && metric.support == 4);
  CHECK_STATUS(datamunge_nn_ConfusionMatrix_per_class(view, 3, &metric), DATAMUNGE_OUT_OF_RANGE);

  const int32_t input[] = {3, 1, 0, 2, 4, 0, 0, 0, 0};
  CHECK_OK(datamunge_nn_ConfusionMatrix_set_counts(buffer, input, DATAMUNGE_NN_INT32));
  CHECK_STATUS(
      datamunge_nn_ConfusionMatrix_set_counts(
          buffer, (int64_t[]){9, 0, 0, 0, 0, 0, 0, 0, -1}, DATAMUNGE_NN_INT64),
      DATAMUNGE_INVALID_ARGUMENT);
  int64_t copy[9];
  CHECK_OK(datamunge_nn_ConfusionMatrix_copy_counts(view, copy));
  for (size_t i = 0; i < 9; ++i)
    CHECK(copy[i] == input[i]);
  counts.values[1][1] = UINT64_MAX;
  CHECK_OK(datamunge_nn_ConfusionMatrix_copy_counts(view, copy));
  CHECK(copy[4] == -1);

  const int64_t high = INT64_C(9007199254740992);
  CHECK_OK(datamunge_nn_accuracy_packed(
      (int64_t[]){high, 0},
      DATAMUNGE_NN_INT64,
      (int64_t[]){high + 1, 1},
      DATAMUNGE_NN_INT64,
      2,
      &accuracy));
  CHECK(accuracy == 0.5);
  CHECK_OK(datamunge_nn_accuracy_packed(
      (float[]){NAN, -0.0f},
      DATAMUNGE_NN_FLOAT32,
      (double[]){NAN, 0.0},
      DATAMUNGE_NN_FLOAT64,
      2,
      &accuracy));
  CHECK(accuracy == 0.5);
  CHECK_OK(datamunge_nn_top_k_accuracy_packed(
      (float[]){0, 1, 1, 2, 3, 3},
      DATAMUNGE_NN_FLOAT32,
      (int32_t[]){2, 0},
      DATAMUNGE_NN_INT32,
      2,
      3,
      1,
      &accuracy));
  CHECK(accuracy == 0.5);
  CHECK_STATUS(
      datamunge_nn_top_k_accuracy_packed(
          (double[]){1, INFINITY},
          DATAMUNGE_NN_FLOAT64,
          (int32_t[]){0},
          DATAMUNGE_NN_INT32,
          1,
          2,
          1,
          &accuracy),
      DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_nn_roc_auc((int[]){0, 1}, (double[]){-0.0, 0.0}, 2, &accuracy));
  CHECK(accuracy == 0.5);
  CHECK_OK(
      datamunge_nn_average_precision((int[]){1, 1, 0, 0}, (double[]){4, 2, 3, 2}, 4, &accuracy));
  CHECK(accuracy == 0.75);
  CHECK_STATUS(
      datamunge_nn_roc_auc((int[]){0, 0}, (double[]){0, 1}, 2, &accuracy),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_average_precision((int[]){0, 0}, (double[]){0, 1}, 2, &accuracy));
  CHECK(accuracy == 0.0);
  CHECK_STATUS(
      datamunge_nn_average_precision((int[]){0, 2}, (double[]){0, 1}, 2, &accuracy),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_average_precision((int[]){0, 1}, (double[]){0, NAN}, 2, &accuracy),
      DATAMUNGE_INVALID_ARGUMENT);

  int    truth[517];
  double scores[517];
  for (size_t n = 3; n <= 517; n += 7) {
    for (size_t i = 0; i < n; ++i) {
      truth[i]  = (i % 11) < 7;
      scores[i] = (double)((i * 79777 + n * 101) % (27 + n % 91));
    }
    truth[0] = 0;
    CHECK_OK(datamunge_nn_roc_auc(truth, scores, n, &accuracy));
    CHECK(accuracy == direct_auc(truth, scores, n));
  }
  const double extremes[] = {-DBL_MAX, -DBL_MIN, -0.0, 0.0, DBL_MIN, DBL_MAX};
  int          broad_truth[2053];
  double       broad_scores[2053];
  for (size_t i = 0; i < 2053; ++i) {
    broad_truth[i] = i % 5 < 2;
    broad_scores[i] =
        i % 7 < 6 ? extremes[(i * 11) % 6] : ldexp((double)i / 2053, (int)(i % 400) - 200);
  }
  CHECK_OK(datamunge_nn_roc_auc(broad_truth, broad_scores, 2053, &accuracy));
  CHECK(accuracy == direct_auc(broad_truth, broad_scores, 2053));
  return check_finish();
}
