/** @file calibration.c
 *  @brief Native temperature fitting and reliability histogram kernels. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/calibration.h>
#include <datamunge/nn/parallel.h>

#include "vector_math.h"

#include <stdbool.h>
#include <string.h>

/** @brief Check the signed index and byte extents of a packed score matrix. */
static bool addressable_matrix(int64_t rows, int64_t columns) {
  return rows <= INT64_MAX / columns && (uint64_t)rows <= SIZE_MAX / sizeof(double) / (uint64_t)columns;
}

/** @brief Workspaces reused throughout the inverse-temperature search. */
typedef struct TemperatureFit {
  const double* centered; /**< Row-major scores after centering. */
  const int64_t* labels;  /**< One target index per row. */
  int64_t rows;          /**< Number of observations. */
  int64_t classes;       /**< Scores per row. */
  double* work;          /**< One scratch row per input row for parallel processing. */
  double* sums;          /**< Derivatives indexed by input row. */
  double beta;           /**< Candidate inverse temperature. */
} TemperatureFit;

/** @brief Compute independent row derivatives in the same order as the tensor operations. */
static datamunge_status temperature_rows(void* context, int64_t first, int64_t last) {
  const TemperatureFit* fit = context;
  const int64_t classes = fit->classes;
  for (int64_t r = first; r < last; ++r) {
    const double* scores = fit->centered + r * classes;
    double* work = fit->work + r * classes;
    const int64_t label = fit->labels[r];
    for (int64_t c = 0; c < classes; ++c) work[c] = scores[c] * fit->beta;
    const double largest = datamunge_nn_max_f64(work, classes);
    for (int64_t c = 0; c < classes; ++c) work[c] -= largest;
    datamunge_nn_exp_f64(work, work, classes);
    const double denominator = datamunge_nn_sum_f64(work, classes);
    for (int64_t c = 0; c < classes; ++c)
      work[c] = (work[c] / denominator - (c == label ? 1.0 : 0.0)) * scores[c];
    fit->sums[r] = datamunge_nn_sum_f64(work, classes);
  }
  return DATAMUNGE_OK;
}

/** @brief Average the row derivatives in the original reduction order. */
static datamunge_status temperature_slope(TemperatureFit* fit, double beta, double* out) {
  fit->beta = beta;
  const int64_t grain = 32768 / fit->classes;
  DATAMUNGE_TRY(datamunge_nn_parallel_for(0, fit->rows, grain > 1 ? grain : 1, temperature_rows, fit));
  *out = datamunge_nn_sum_f64(fit->sums, fit->rows) / (double)fit->rows;
  if (!isfinite(*out))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "temperature scaling derivative overflowed");
  return DATAMUNGE_OK;
}

/** @brief Solve the bounded monotone root problem using its endpoint slopes. */
static datamunge_status search_temperature(TemperatureFit* fit, double upper, double* out) {
  double left, right;
  DATAMUNGE_TRY(temperature_slope(fit, 0.0, &left));
  DATAMUNGE_TRY(temperature_slope(fit, upper, &right));
  double lower = 0.0;
  if (left == 0.0 && right == 0.0) {
    *out = upper < 1.0 ? upper : 1.0;
  } else if (left >= 0.0) {
    *out = lower;
  } else if (right <= 0.0) {
    *out = upper;
  } else {
    for (int i = 0; i < 48; ++i) {
      const double middle = lower + (upper - lower) / 2.0;
      double slope;
      DATAMUNGE_TRY(temperature_slope(fit, middle, &slope));
      if (slope < 0.0) lower = middle;
      else upper = middle;
    }
    *out = lower + (upper - lower) / 2.0;
  }
  return DATAMUNGE_OK;
}

/** @brief Center all rows and reject any overflow before bisection. */
static datamunge_status center_logits(
    const double* logits, int64_t rows, int64_t classes, double* centered) {
  for (int64_t r = 0; r < rows; ++r) {
    const double* scores = logits + r * classes;
    double* dst = centered + r * classes;
    const double largest = datamunge_nn_max_f64(scores, classes);
    for (int64_t c = 0; c < classes; ++c) {
      dst[c] = scores[c] - largest;
      if (!isfinite(dst[c]))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "temperature scaling centering overflowed");
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_fit_inverse_temperature(
    const double* logits, const int64_t* labels, int64_t rows, int64_t classes, double upper, double* out) {
  if (rows < 1 || classes < 2 || !logits || !labels || !out || !isfinite(upper) || upper <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid logits, labels or inverse-temperature bound");
  if (!addressable_matrix(rows, classes))
    return datamunge_error(DATAMUNGE_OVERFLOW, "temperature scaling: score buffer extent overflow");
  const size_t count = (size_t)(rows * classes);
  if (count > (SIZE_MAX / sizeof(double) - (size_t)rows) / 2)
    return datamunge_error(DATAMUNGE_OVERFLOW, "temperature scaling: workspace extent overflow");
  for (int64_t r = 0; r < rows; ++r)
    if (labels[r] < 0 || labels[r] >= classes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "temperature scaling requires finite logits and valid labels");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(logits[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "temperature scaling requires finite logits and valid labels");

  double scratch[256];
  const size_t work_size = 2 * count + (size_t)rows;
  double* centered = work_size <= sizeof scratch / sizeof *scratch ? scratch : datamunge_alloc(work_size * sizeof(double));
  if (!centered)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "temperature scaling: cannot allocate workspace");
  datamunge_status status = center_logits(logits, rows, classes, centered);
  if (status == DATAMUNGE_OK) {
    TemperatureFit fit = {centered, labels, rows, classes, centered + count, centered + 2 * count, 0.0};
    status = search_temperature(&fit, upper, out);
  }
  if (centered != scratch) datamunge_free(centered);
  return status;
}

datamunge_status datamunge_nn_top_label_reliability(
    const double* probabilities, const int64_t* labels, int64_t rows, int64_t classes,
    int64_t bin_count, double* bins, int64_t* predictions, double* ece) {
  if (rows < 1 || classes < 2 || bin_count < 1 || bin_count > INT64_MAX / 3 ||
      !probabilities || !labels || !bins || !predictions || !ece)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid data or reliability bin count");
  if (!addressable_matrix(rows, classes) || !addressable_matrix(bin_count, 3))
    return datamunge_error(DATAMUNGE_OVERFLOW, "reliability: buffer extent overflow");

  memset(bins, 0, (size_t)(3 * bin_count) * sizeof *bins);
  for (int64_t r = 0; r < rows; ++r) {
    const double* row = probabilities + r * classes;
    int64_t winner = 0;
    double total = 0.0;
    for (int64_t c = 0; c < classes; ++c) {
      const double value = row[c];
      if (!isfinite(value) || value < 0.0 || value > 1.0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected finite probabilities in [0,1]");
      total += value;
      if (value > row[winner]) winner = c;
    }
    if (fabs(total - 1.0) > 1e-6 || labels[r] < 0 || labels[r] >= classes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected normalized probabilities and valid labels");

    const double confidence = row[winner];
    int64_t bin = (int64_t)(confidence * (double)bin_count);
    if (bin >= bin_count) bin = bin_count - 1;
    predictions[r] = winner;
    bins[3 * bin] += 1.0;
    bins[3 * bin + 1] += confidence;
    bins[3 * bin + 2] += winner == labels[r] ? 1.0 : 0.0;
  }

  double error = 0.0;
  for (int64_t b = 0; b < bin_count; ++b) {
    double* bin = bins + 3 * b;
    const double count = bin[0];
    if (count == 0.0) continue;
    bin[1] /= count;
    bin[2] /= count;
    error += count / (double)rows * fabs(bin[1] - bin[2]);
  }
  *ece = error;
  return DATAMUNGE_OK;
}
