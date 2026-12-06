/** @file balance.c
 *  @brief Weighted covariate balance and sandwich treatment contrasts.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include "balance_impl.h"

#include <math.h>
#include <string.h>

datamunge_status datamunge_causal_finite_covariates(datamunge_cmat_f64 x) {
  if (x.rows && x.cols && !x.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal model: missing matrix data");
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(x, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal model: nonfinite matrix entry");
  return DATAMUNGE_OK;
}

int datamunge_causal_binary_covariate(datamunge_cmat_f64 x, size_t col) {
  for (size_t i = 0; i < x.rows; ++i) {
    const double value = datamunge_cmat_f64_get(x, i, col);
    if (value != 0 && value != 1) return 0;
  }
  return 1;
}

/** @brief Reads a supplied weight or the default unit weight.
 *  @param weights Validated unit weights, or an empty view.
 *  @param row Observation index.
 *  @return The weight at that row, defaulting to one. */
static double unit_weight(datamunge_cvec_f64 weights, size_t row) {
  return weights.size ? datamunge_cvec_f64_get(weights, row) : 1;
}

/** @brief Computes the weighted mean and normalized-weight unbiased variance of an arm.
 *  @param x Covariate matrix.
 *  @param col Column index.
 *  @param treatment Binary arm labels.
 *  @param arm Group to summarize.
 *  @param weights Validated unit weights, or an empty view.
 *  @param mean Receives the weighted mean.
 *  @param variance Receives the weighted variance, or NaN when undefined. */
static void weighted_moments(datamunge_cmat_f64 x, size_t col, datamunge_cvec_i32 treatment, int arm,
                             datamunge_cvec_f64 weights, double* mean, double* variance) {
  double sw = 0, sw2 = 0, m = 0;
  for (size_t i = 0; i < x.rows; ++i) {
    const double w = unit_weight(weights, i);
    if (datamunge_cvec_i32_get(treatment, i) != arm || w <= 0) continue;
    sw += w;
    sw2 += w * w;
    m += w * datamunge_cmat_f64_get(x, i, col);
  }
  m /= sw;
  double ss = 0;
  for (size_t i = 0; i < x.rows; ++i) {
    const double w = unit_weight(weights, i);
    if (datamunge_cvec_i32_get(treatment, i) != arm || w <= 0) continue;
    const double d = datamunge_cmat_f64_get(x, i, col) - m;
    ss += w * d * d;
  }
  const double denom = sw - sw2 / sw;
  *mean = m;
  *variance = denom > 0 ? ss / denom : NAN;
}

/** @brief A weighted observation in a sorted covariate column. */
typedef struct CdfRow {
  double value;  /**< Covariate value. */
  size_t index;  /**< Original row index, used to order tied values. */
} CdfRow;

/** @brief Stably merges runs of CDF rows in ascending value order.
 *  @param rows Original rows in input order.
 *  @param scratch Alternate storage for at least count rows.
 *  @param count Number of positive-weight rows to sort.
 *  @return Sorted buffer, which may point to either input array. */
static const CdfRow* sort_cdf_rows(CdfRow* rows, CdfRow* scratch, size_t count) {
  for (size_t width = 1; width < count; width *= 2) {
    for (size_t start = 0; start < count; start += 2 * width) {
      const size_t mid = count - start < width ? count : start + width;
      const size_t end = count - mid < width ? count : mid + width;
      if (mid == end || rows[mid - 1].value <= rows[mid].value) {
        memcpy(scratch + start, rows + start, (end - start) * sizeof *rows);
        continue;
      }
      size_t left = start, right = mid, dest = start;
      while (left < mid && right < end)
        scratch[dest++] = rows[left].value <= rows[right].value ? rows[left++] : rows[right++];
      if (left < mid)
        memcpy(scratch + dest, rows + left, (mid - left) * sizeof *rows);
      else
        memcpy(scratch + dest, rows + right, (end - right) * sizeof *rows);
    }
    CdfRow* previous = rows;
    rows = scratch;
    scratch = previous;
  }
  return rows;
}

/** @brief Scans the weighted CDFs in value order, evaluating each tie as a single jump.
 *  @param x Covariate matrix.
 *  @param col Column index.
 *  @param treatment Binary arm labels.
 *  @param weights Validated unit weights, or an empty view.
 *  @param total Positive weight totals in control, treated order.
 *  @param rows Scratch storage for two arrays of x.rows entries.
 *  @return Largest absolute difference in weighted CDFs. */
static double ecdf_distance(datamunge_cmat_f64 x, size_t col, datamunge_cvec_i32 treatment,
                            datamunge_cvec_f64 weights, const double total[2], CdfRow* rows) {
  size_t count = 0;
  for (size_t i = 0; i < x.rows; ++i)
    if (unit_weight(weights, i) > 0)
      rows[count++] = (CdfRow){datamunge_cmat_f64_get(x, i, col), i};
  const CdfRow* order = sort_cdf_rows(rows, rows + x.rows, count);
  double cdf[2] = {0}, gap = 0;
  for (size_t k = 0; k < count; ++k) {
    const size_t i = order[k].index;
    const int arm = datamunge_cvec_i32_get(treatment, i);
    cdf[arm] += unit_weight(weights, i) / total[arm];
    if (k + 1 == count || order[k + 1].value != order[k].value) {
      const double diff = fabs(cdf[1] - cdf[0]);
      if (diff > gap) gap = diff;
    }
  }
  return gap;
}

void datamunge_causal_CovariateBalance_clear(datamunge_causal_CovariateBalance* result) {
  if (!result) return;
  datamunge_free(result->treated_mean);
  *result = (datamunge_causal_CovariateBalance){0};
}

datamunge_status datamunge_causal_covariate_balance(datamunge_cvec_i32 treatment, datamunge_cmat_f64 x,
                                                   datamunge_cvec_f64 weights, datamunge_cvec_f64 sd,
                                                   datamunge_causal_CovariateBalance* out) {
  if (!out || (treatment.size && !treatment.data) || (weights.size && !weights.data) ||
      (sd.size && !sd.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "covariate_balance: missing data or output");
  const size_t n = treatment.size;
  size_t counts[2] = {0};
  for (size_t i = 0; i < n; ++i) {
    const int arm = datamunge_cvec_i32_get(treatment, i);
    if (arm != 0 && arm != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching: treatment must be 0 or 1");
    ++counts[arm];
  }
  if (!counts[0] || !counts[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching: both treatment groups need units");
  if (x.cols && x.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching: covariates need one row per unit");
  DATAMUNGE_TRY(datamunge_causal_finite_covariates(x));
  if (weights.size && weights.size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "covariate_balance: weights need one entry per unit");
  if (sd.size && sd.size != x.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "covariate_balance: reference_sd needs one entry per covariate");
  double total[2] = {0};
  for (size_t i = 0; i < n; ++i) {
    const double w = unit_weight(weights, i);
    if (!(w >= 0) || !isfinite(w))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "covariate_balance: weights must be finite and nonnegative");
    total[datamunge_cvec_i32_get(treatment, i)] += w;
  }
  if (!(total[0] > 0 && total[1] > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "covariate_balance: each group needs positive total weight");
  datamunge_causal_CovariateBalance result = {.size = x.cols};
  if (x.cols) {
    double* values = datamunge_calloc(x.cols, 5 * sizeof *values);
    CdfRow* rows = datamunge_calloc(n, 2 * sizeof *rows);
    if (!values || !rows) {
      datamunge_free(rows);
      datamunge_free(values);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "covariate_balance: allocation failed");
    }
    result.treated_mean = values;
    result.control_mean = values + x.cols;
    result.standardized_difference = values + 2 * x.cols;
    result.variance_ratio = values + 3 * x.cols;
    result.ecdf_max = values + 4 * x.cols;
    for (size_t j = 0; j < x.cols; ++j) {
      const int binary = datamunge_causal_binary_covariate(x, j);
      double vt, vc, denom;
      weighted_moments(x, j, treatment, 1, weights, &result.treated_mean[j], &vt);
      weighted_moments(x, j, treatment, 0, weights, &result.control_mean[j], &vc);
      if (sd.size) {
        denom = datamunge_cvec_f64_get(sd, j);
      } else {
        double mean, variance;
        weighted_moments(x, j, treatment, 1, (datamunge_cvec_f64){0}, &mean, &variance);
        denom = sqrt(binary ? mean * (1 - mean) : variance);
      }
      result.standardized_difference[j] = denom > 0 ?
          (result.treated_mean[j] - result.control_mean[j]) / denom : NAN;
      result.variance_ratio[j] = binary ? NAN : vt / vc;
      result.ecdf_max[j] = ecdf_distance(x, j, treatment, weights, total, rows);
    }
    datamunge_free(rows);
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_contrast_inference(double estimate, double se, double df, double confidence,
                                                     datamunge_causal_MatchedEffect* out) {
  double cdf, q;
  DATAMUNGE_TRY(datamunge_random_student_t_cdf(fabs(estimate / se), df, &cdf));
  DATAMUNGE_TRY(datamunge_random_student_t_quantile(0.5 + confidence / 2, df, &q));
  *out = (datamunge_causal_MatchedEffect){estimate, se, df, 2 * (1 - cdf), estimate - q * se, estimate + q * se};
  return DATAMUNGE_OK;
}

/** @brief Accumulated projected sandwich score for one unit or cluster. */
typedef struct ClusterScore {
  double value; /**< Projected residual score. */
  int present;  /**< True when the cluster has a positive-weight observation. */
} ClusterScore;

datamunge_status datamunge_causal_weighted_contrast(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
                                                    datamunge_cvec_f64 weights, datamunge_cvec_sz clusters,
                                                    int small_sample, double confidence,
                                                    datamunge_causal_MatchedEffect* out) {
  const size_t n = treatment.size;
  if (outcome.size != n || weights.size != n || (clusters.size && clusters.size != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "effect: outcome, treatment, weights and clusters must describe the same units");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "effect: confidence must lie in (0, 1)");
  if (!out || (n && (!outcome.data || !treatment.data || !weights.data)) || (clusters.size && !clusters.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "effect: missing data or output");
  double sw[2] = {0}, sy[2] = {0};
  size_t used = 0;
  for (size_t i = 0; i < n; ++i) {
    const double w = datamunge_cvec_f64_get(weights, i);
    if (!(w >= 0) || !isfinite(w))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "effect: weights must be finite and nonnegative");
    if (!w) continue;
    const double y = datamunge_cvec_f64_get(outcome, i);
    const int arm = datamunge_cvec_i32_get(treatment, i);
    if (!isfinite(y) || (arm != 0 && arm != 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "effect: outcomes must be finite and treatment 0 or 1");
    sw[arm] += w;
    sy[arm] += w * y;
    ++used;
  }
  if (used < 3 || sw[0] <= 0 || sw[1] <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "effect: too few weighted units in a group");
  const double mean[2] = {sy[0] / sw[0], sy[1] / sw[1]};
  // Reuse the rounded control entry for the second term of the inverse row.
  const double b10 = -1 / sw[0], b11 = 1 / sw[1] - b10;
  ClusterScore* score = datamunge_calloc(n, sizeof *score);
  if (!score) return datamunge_error(DATAMUNGE_NO_MEMORY, "effect: allocation failed");
  for (size_t i = 0; i < n; ++i) {
    const double w = datamunge_cvec_f64_get(weights, i);
    if (!w) continue;
    const size_t g = clusters.size ? datamunge_cvec_sz_get(clusters, i) : i;
    if (g >= n) {
      datamunge_free(score);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "effect: weighted unit without a cluster");
    }
    const int arm = datamunge_cvec_i32_get(treatment, i);
    const double e = datamunge_cvec_f64_get(outcome, i) - mean[arm];
    score[g].value += w * e * (b10 + b11 * arm);
    score[g].present = 1;
  }
  double meat = 0;
  size_t groups = 0;
  for (size_t g = 0; g < n; ++g)
    if (score[g].present) {
      ++groups;
      meat += score[g].value * score[g].value;
    }
  datamunge_free(score);
  const double nu = (double)used, G = (double)groups;
  double adjust = 1;
  if (small_sample)
    adjust = clusters.size ? G / (G - 1) * (nu - 1) / (nu - 2) : nu / (nu - 2);
  return datamunge_causal_contrast_inference(mean[1] - mean[0], sqrt(adjust * meat), nu - 2, confidence, out);
}
