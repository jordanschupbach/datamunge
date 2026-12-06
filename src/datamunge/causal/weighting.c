/** @file weighting.c
 *  @brief Entropy balancing and covariate-adjusted sandwich inference.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/weighting.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/survey_calibration.h>

#include "balance_impl.h"

#include <math.h>

datamunge_causal_EntropyBalanceOptions datamunge_causal_EntropyBalanceOptions_default(void) {
  return (datamunge_causal_EntropyBalanceOptions){
      .estimand = DATAMUNGE_CAUSAL_WEIGHTING_ATT, .moments = 1, .tolerance = 1e-10, .max_iterations = 200};
}

void datamunge_causal_EntropyBalanceResult_clear(datamunge_causal_EntropyBalanceResult* result) {
  if (!result) return;
  datamunge_free(result->weights);
  datamunge_causal_CovariateBalance_clear(&result->before);
  datamunge_causal_CovariateBalance_clear(&result->after);
  *result = (datamunge_causal_EntropyBalanceResult){0};
}

/** @brief Checks whether the row belongs to the selected arm.
 *  @param treatment Binary treatment indicators.
 *  @param row Observation index.
 *  @param arm Selected arm, or -1 to include both.
 *  @return Nonzero when the row is included. */
static int in_arm(datamunge_cvec_i32 treatment, size_t row, int arm) {
  return arm < 0 || datamunge_cvec_i32_get(treatment, row) == arm;
}

/** @brief Computes the base-weighted means of the supplied moment columns.
 *  @param x Covariate or expanded moment matrix.
 *  @param treatment Binary treatment indicators.
 *  @param q Positive base weights.
 *  @param arm Reference arm, or -1 for all observations.
 *  @param means Zero-initialized storage receiving the weighted means. */
static void target_means(datamunge_cmat_f64 x, datamunge_cvec_i32 treatment, const double* q,
                         int arm, double* means) {
  double total = 0;
  for (size_t i = 0; i < x.rows; ++i) {
    if (!in_arm(treatment, i, arm)) continue;
    total += q[i];
    for (size_t j = 0; j < x.cols; ++j)
      means[j] += q[i] * datamunge_cmat_f64_get(x, i, j);
  }
  for (size_t j = 0; j < x.cols; ++j) means[j] /= total;
}

/** @brief Computes reference SDs using the binary or weighted sample formula by column.
 *  @param x Covariate or expanded moment matrix.
 *  @param treatment Binary treatment indicators.
 *  @param q Positive base weights.
 *  @param arm Reference arm, or -1 for all observations.
 *  @param mean Workspace for the weighted means.
 *  @param sd Receives the weighted standard deviations. */
static void reference_sd(datamunge_cmat_f64 x, datamunge_cvec_i32 treatment, const double* q, int arm,
                         double* mean, double* sd) {
  for (size_t j = 0; j < x.cols; ++j) mean[j] = sd[j] = 0;
  target_means(x, treatment, q, arm, mean);
  double total = 0, total2 = 0;
  for (size_t i = 0; i < x.rows; ++i) {
    if (!in_arm(treatment, i, arm)) continue;
    total += q[i];
    total2 += q[i] * q[i];
    for (size_t j = 0; j < x.cols; ++j) {
      const double d = datamunge_cmat_f64_get(x, i, j) - mean[j];
      sd[j] += q[i] * d * d;
    }
  }
  for (size_t j = 0; j < x.cols; ++j)
    sd[j] = datamunge_causal_binary_covariate(x, j) ? sqrt(mean[j] * (1 - mean[j])) :
                                                    sqrt(sd[j] / (total - total2 / total));
}

/** @brief Copies original columns followed by the selected squared moment columns.
 *  @param x Original matrix.
 *  @param squared Indices of the original columns to square.
 *  @param count Number of indices.
 *  @param moments Receives the expanded matrix. */
static void moment_columns(datamunge_cmat_f64 x, const size_t* squared, size_t count, datamunge_mat_f64 moments) {
  for (size_t i = 0; i < x.rows; ++i) {
    for (size_t j = 0; j < x.cols; ++j)
      *datamunge_mat_f64_at(moments, i, j) = datamunge_cmat_f64_get(x, i, j);
    for (size_t j = 0; j < count; ++j) {
      const double value = datamunge_cmat_f64_get(x, i, squared[j]);
      *datamunge_mat_f64_at(moments, i, x.cols + j) = value * value;
    }
  }
}

/** @brief Calibrates one arm with intercept and centered, scaled moments.
 *  @param moments Original and optional squared columns.
 *  @param means Target means for the moment columns.
 *  @param sd Full-sample SDs for scaling the constraints.
 *  @param treatment Binary treatment indicators.
 *  @param arm Arm to calibrate.
 *  @param count Number of rows in the arm.
 *  @param q Base weights.
 *  @param options Raking solver settings.
 *  @param result Receives updated weights, iteration count and convergence flag.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY, or a calibration error. */
static datamunge_status reweight_arm(datamunge_cmat_f64 moments, const double* means, const double* sd,
                                     datamunge_cvec_i32 treatment, int arm, size_t count, const double* q,
                                     datamunge_stats_CalibrationOptions options,
                                     datamunge_causal_EntropyBalanceResult* result) {
  const size_t p = moments.cols + 1;
  if (count > SIZE_MAX / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "entropy_balance: design too large");
  double* aux = datamunge_calloc(count * p, sizeof *aux);
  double* base = datamunge_calloc(count, sizeof *base);
  double* target = datamunge_calloc(p, sizeof *target);
  datamunge_stats_CalibrationResult fit = {0};
  datamunge_status status;
  if (aux && base && target) {
    size_t r = 0;
    for (size_t i = 0; i < treatment.size; ++i) {
      if (!in_arm(treatment, i, arm)) continue;
      base[r] = q[i];
      target[0] += base[r];
      double* row = aux + r++ * p;
      row[0] = 1;
      for (size_t j = 0; j < moments.cols; ++j)
        row[j + 1] = (datamunge_cmat_f64_get(moments, i, j) - means[j]) / (sd[j] > 0 ? sd[j] : 1.0);
    }
    status = datamunge_stats_calibrate_weights(base, count, datamunge_cmat_f64_of(aux, count, p),
                                                target, p, &options, &fit);
    if (status == DATAMUNGE_OK) {
      result->iterations += fit.iterations;
      result->converged = result->converged && fit.converged;
      r = 0;
      for (size_t i = 0; i < treatment.size; ++i)
        if (in_arm(treatment, i, arm)) result->weights[i] = fit.weights[r++];
    }
  } else {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "entropy_balance: allocation failed");
  }
  datamunge_stats_CalibrationResult_clear(&fit);
  datamunge_free(target);
  datamunge_free(base);
  datamunge_free(aux);
  return status;
}

/** @brief Updates Kish effective sizes and maximum within-arm weight share.
 *  @param treatment Binary treatment indicators.
 *  @param result Entropy balancing result containing the calibrated weights. */
static void weight_diagnostics(datamunge_cvec_i32 treatment, datamunge_causal_EntropyBalanceResult* result) {
  double sw[2] = {0}, sw2[2] = {0}, largest[2] = {0};
  for (size_t i = 0; i < treatment.size; ++i) {
    const int arm = datamunge_cvec_i32_get(treatment, i);
    const double weight = result->weights[i];
    sw[arm] += weight;
    sw2[arm] += weight * weight;
    if (weight > largest[arm]) largest[arm] = weight;
  }
  for (int arm = 0; arm < 2; ++arm) {
    result->effective_sample_size[arm] = sw[arm] * sw[arm] / sw2[arm];
    const double share = largest[arm] / sw[arm];
    if (share > result->max_weight_share) result->max_weight_share = share;
  }
}

/** @brief Validates entropy-balance inputs and counts the units in each arm.
 *  @param treatment Binary treatment indicators.
 *  @param x Original covariate matrix.
 *  @param options Entropy balancing options including optional design weights.
 *  @param count Zero-initialized control and treated counters.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status entropy_counts(datamunge_cvec_i32 treatment, datamunge_cmat_f64 x,
                                       datamunge_causal_EntropyBalanceOptions options, size_t count[2]) {
  for (size_t i = 0; i < treatment.size; ++i) {
    const int arm = datamunge_cvec_i32_get(treatment, i);
    if (arm != 0 && arm != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "entropy_balance: treatment must be 0 or 1");
    ++count[arm];
  }
  if (!count[0] || !count[1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "entropy_balance: both treatment groups need units");
  if (x.rows != treatment.size || !x.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "entropy_balance: covariates need one row per unit and at least one column");
  DATAMUNGE_TRY(datamunge_causal_finite_covariates(x));
  if (options.moments != 1 && options.moments != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "entropy_balance: moments must be 1 or 2");
  const datamunge_cvec_f64 weights = options.base_weights;
  if (!weights.size) return DATAMUNGE_OK;
  if (weights.size == treatment.size && weights.data) {
    for (size_t i = 0; i < weights.size; ++i) {
      const double weight = datamunge_cvec_f64_get(weights, i);
      if (!(weight > 0) || !isfinite(weight))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "entropy_balance: base weights must be positive and one per unit");
    }
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "entropy_balance: base weights must be positive and one per unit");
}

datamunge_status datamunge_causal_entropy_balance(datamunge_cvec_i32 treatment, datamunge_cmat_f64 x,
                                                 const datamunge_causal_EntropyBalanceOptions* options,
                                                 datamunge_causal_EntropyBalanceResult* out) {
  if (!out || (treatment.size && !treatment.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "entropy_balance: missing treatment or output");
  const datamunge_causal_EntropyBalanceOptions opt = options ? *options : datamunge_causal_EntropyBalanceOptions_default();
  size_t count[2] = {0};
  DATAMUNGE_TRY(entropy_counts(treatment, x, opt, count));
  const size_t n = treatment.size, p = x.cols;
  if (p > ((size_t)PTRDIFF_MAX - 1) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "entropy_balance: design too large");
  datamunge_causal_EntropyBalanceResult result = {.size = n, .converged = 1};
  result.weights = datamunge_calloc(n, sizeof *result.weights);
  double* q = datamunge_calloc(n, sizeof *q);
  double* work = datamunge_calloc(p, 7 * sizeof *work);
  double* moment_data = NULL;
  size_t* squared = opt.moments == 2 ? datamunge_calloc(p, sizeof *squared) : NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!q || !work || !result.weights || (opt.moments == 2 && !squared)) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "entropy_balance: allocation failed");
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    result.weights[i] = q[i] = opt.base_weights.size ? datamunge_cvec_f64_get(opt.base_weights, i) : 1;
  size_t square_count = 0;
  if (squared)
    for (size_t j = 0; j < p; ++j)
      if (!datamunge_causal_binary_covariate(x, j)) squared[square_count++] = j;
  datamunge_cmat_f64 moments = x;
  if (square_count) {
    const size_t cols = p + square_count;
    if (n > SIZE_MAX / cols) {
      status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "entropy_balance: design too large");
      goto done;
    }
    moment_data = datamunge_calloc(n * cols, sizeof *moment_data);
    if (!moment_data) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "entropy_balance: allocation failed");
      goto done;
    }
    const datamunge_mat_f64 expanded = datamunge_mat_f64_of(moment_data, n, cols);
    moment_columns(x, squared, square_count, expanded);
    moments = datamunge_mat_f64_const(expanded);
  }
  double* target = work;
  double* mean = work + 2 * p;
  double* sd = work + 4 * p;
  double* sd_control = work + 6 * p;
  const int ref_arm = opt.estimand == DATAMUNGE_CAUSAL_WEIGHTING_ATT ? 1 :
                      opt.estimand == DATAMUNGE_CAUSAL_WEIGHTING_ATC ? 0 : -1;
  target_means(moments, treatment, q, ref_arm, target);
  reference_sd(moments, treatment, q, -1, mean, sd);
  datamunge_stats_CalibrationOptions calibration = datamunge_stats_CalibrationOptions_default();
  calibration.distance = DATAMUNGE_STATS_CALIBRATION_RAKING;
  calibration.tolerance = opt.tolerance;
  calibration.max_iterations = opt.max_iterations;
  for (int arm = 0; arm < 2; ++arm)
    if (opt.estimand == DATAMUNGE_CAUSAL_WEIGHTING_ATE || (ref_arm >= 0 && ref_arm != arm)) {
      status = reweight_arm(moments, target, sd, treatment, arm, count[arm], q, calibration, &result);
      if (status != DATAMUNGE_OK) goto done;
    }
  weight_diagnostics(treatment, &result);
  reference_sd(x, treatment, q, ref_arm >= 0 ? ref_arm : 1, mean, sd);
  if (ref_arm < 0) {
    reference_sd(x, treatment, q, 0, mean, sd_control);
    for (size_t j = 0; j < p; ++j)
      sd[j] = sqrt((sd[j] * sd[j] + sd_control[j] * sd_control[j]) / 2);
  }
  const datamunge_cvec_f64 reference = datamunge_cvec_f64_of(sd, p);
  status = datamunge_causal_covariate_balance(treatment, x, datamunge_cvec_f64_of(q, n), reference, &result.before);
  if (status == DATAMUNGE_OK)
    status = datamunge_causal_covariate_balance(treatment, x, datamunge_cvec_f64_of(result.weights, n), reference,
                                               &result.after);
done:
  datamunge_free(moment_data);
  datamunge_free(squared);
  datamunge_free(work);
  datamunge_free(q);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_causal_EntropyBalanceResult_clear(&result);
  return status;
}

/** @brief Builds the intercept, treatment and standardized covariate design for positive-weight rows.
 *  @param covariates Original matrix.
 *  @param treatment Binary treatment indicators for included rows.
 *  @param rows Included unit indices.
 *  @param m Number of included units.
 *  @param p Number of design columns.
 *  @param design Receives the row-major design. */
static void adjustment_design(datamunge_cmat_f64 covariates, datamunge_cvec_i32 treatment, const size_t* rows,
                              size_t m, size_t p, double* design) {
  for (size_t r = 0; r < m; ++r) {
    design[r * p] = 1;
    design[r * p + 1] = datamunge_cvec_i32_get(treatment, rows[r]);
  }
  for (size_t j = 0; j < covariates.cols; ++j) {
    double mean = 0, ss = 0;
    for (size_t r = 0; r < m; ++r)
      mean += datamunge_cmat_f64_get(covariates, rows[r], j) / (double)m;
    for (size_t r = 0; r < m; ++r) {
      const double d = datamunge_cmat_f64_get(covariates, rows[r], j) - mean;
      ss += d * d;
    }
    const double scale = ss > 0 ? sqrt(ss / (double)m) : 1;
    for (size_t r = 0; r < m; ++r)
      design[r * p + j + 2] = (datamunge_cmat_f64_get(covariates, rows[r], j) - mean) / scale;
  }
}

/** @brief Solves the weighted normal equations and projects HC0 scores on the treatment coefficient.
 *  @param outcome Outcome of each unit.
 *  @param weights Weight of each unit.
 *  @param rows Included unit indices.
 *  @param m Number of included units.
 *  @param p Number of design columns.
 *  @param x Row-major design matrix.
 *  @param confidence Confidence level in (0, 1).
 *  @param out Receives the adjusted effect.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for a deficient rank, DATAMUNGE_NO_MEMORY,
 *  or an error from the underlying factorization or inference. */
static datamunge_status adjusted_fit(datamunge_cvec_f64 outcome, datamunge_cvec_f64 weights,
                                     const size_t* rows, size_t m, size_t p, const double* x,
                                     double confidence, datamunge_causal_MatchedEffect* out) {
  double* xtwx = datamunge_calloc(p * p, sizeof *xtwx);
  double* lower = datamunge_calloc(p * p, sizeof *lower);
  double* work = datamunge_calloc(p, 4 * sizeof *work);
  datamunge_status status;
  if (!xtwx || !lower || !work) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "weighted_effect: allocation failed");
    goto done;
  }
  double* xtwy = work;
  double* beta = work + p;
  double* row = work + 2 * p;
  double* e1 = work + 3 * p;
  for (size_t r = 0; r < m; ++r) {
    const double w = datamunge_cvec_f64_get(weights, rows[r]), y = datamunge_cvec_f64_get(outcome, rows[r]);
    const double* v = x + r * p;
    for (size_t a = 0; a < p; ++a) {
      xtwy[a] += w * v[a] * y;
      for (size_t b = 0; b < p; ++b) xtwx[a * p + b] += w * v[a] * v[b];
    }
  }
  int ok = 0;
  const datamunge_cmat_f64 l = datamunge_cmat_f64_of(lower, p, p);
  status = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(xtwx, p, p),
                                          datamunge_mat_f64_of(lower, p, p), &ok);
  if (status != DATAMUNGE_OK) goto done;
  if (!ok) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "weighted_effect: rank-deficient weighted design");
    goto done;
  }
  status = datamunge_linalg_CholeskyDecomposition_solve_f64(l, ok, datamunge_cvec_f64_of(xtwy, p),
                                                             datamunge_vec_f64_of(beta, p));
  if (status != DATAMUNGE_OK) goto done;
  e1[1] = 1;
  status = datamunge_linalg_CholeskyDecomposition_solve_f64(l, ok, datamunge_cvec_f64_of(e1, p),
                                                             datamunge_vec_f64_of(row, p));
  if (status != DATAMUNGE_OK) goto done;
  double meat = 0;
  for (size_t r = 0; r < m; ++r) {
    double fit = 0, proj = 0;
    const double* v = x + r * p;
    for (size_t a = 0; a < p; ++a) {
      fit += v[a] * beta[a];
      proj += v[a] * row[a];
    }
    const double u = datamunge_cvec_f64_get(weights, rows[r]) *
                     (datamunge_cvec_f64_get(outcome, rows[r]) - fit) * proj;
    meat += u * u;
  }
  status = datamunge_causal_contrast_inference(beta[1], sqrt(meat), (double)(m - p), confidence, out);
done:
  datamunge_free(work);
  datamunge_free(lower);
  datamunge_free(xtwx);
  return status;
}

/** @brief Validates adjusted outcomes and copies the row indices having positive weights.
 *  @param outcome Outcome of each unit.
 *  @param treatment Treatment of each unit.
 *  @param weights Weight of each unit.
 *  @param rows Receives the included unit indices.
 *  @param count Receives the count of included units, initially zero.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status adjustment_rows(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
                                         datamunge_cvec_f64 weights, size_t* rows, size_t* count) {
  for (size_t i = 0; i < treatment.size; ++i) {
    const double w = datamunge_cvec_f64_get(weights, i);
    if (!(w >= 0) || !isfinite(w))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_effect: weights must be finite and nonnegative");
    if (w == 0) continue;
    const int arm = datamunge_cvec_i32_get(treatment, i);
    if (!isfinite(datamunge_cvec_f64_get(outcome, i)) || (arm != 0 && arm != 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_effect: outcomes must be finite and treatment 0 or 1");
    rows[(*count)++] = i;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_weighted_effect_adjusted(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
                                                           datamunge_cvec_f64 weights, datamunge_cmat_f64 covariates,
                                                           double confidence, datamunge_causal_MatchedEffect* out) {
  const size_t n = treatment.size;
  if (outcome.size != n || weights.size != n || covariates.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "weighted_effect: outcome, treatment, weights and covariates must match");
  if (!(confidence > 0 && confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_effect: confidence must lie in (0, 1)");
  if (!out || (n && (!outcome.data || !treatment.data || !weights.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_effect: missing data or output");
  DATAMUNGE_TRY(datamunge_causal_finite_covariates(covariates));
  if (covariates.cols > (size_t)PTRDIFF_MAX - 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "weighted_effect: design too large");
  const size_t p = covariates.cols + 2;
  size_t* rows = datamunge_calloc(n, sizeof *rows);
  if (n && !rows) return datamunge_error(DATAMUNGE_NO_MEMORY, "weighted_effect: allocation failed");
  size_t m = 0;
  datamunge_status status = adjustment_rows(outcome, treatment, weights, rows, &m);
  if (status != DATAMUNGE_OK) goto done;
  if (m <= p) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_effect: too few weighted units for the adjusted regression");
    goto done;
  }
  if (m > SIZE_MAX / p) {
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "weighted_effect: design too large");
    goto done;
  }
  double* x = datamunge_calloc(m * p, sizeof *x);
  if (!x) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "weighted_effect: allocation failed");
    goto done;
  }
  adjustment_design(covariates, treatment, rows, m, p, x);
  status = adjusted_fit(outcome, weights, rows, m, p, x, confidence, out);
  datamunge_free(x);
done:
  datamunge_free(rows);
  return status;
}
