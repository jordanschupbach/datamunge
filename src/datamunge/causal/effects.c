/** @file effects.c
 *  @brief Binary effects, panel differences and two-stage least squares.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/effects.h>
#include <datamunge/linalg/least_squares.h>
#include <datamunge/stats/glm.h>

#include "balance_impl.h"

#include <math.h>

/** @brief Checks the length and finiteness of a numeric column.
 *  @param values Column to check.
 *  @param n Expected length.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status check_column(datamunge_cvec_f64 values, size_t n) {
  const char* error = "Effect estimator columns must have matching lengths and finite values";
  if (values.size != n || (n && !values.data)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(datamunge_cvec_f64_get(values, i))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", error);
  return DATAMUNGE_OK;
}

/** @brief Checks outcomes and counts each represented treatment arm.
 *  @param treatment Binary indicators.
 *  @param outcome Corresponding outcomes.
 *  @param counts Zero-initialized output counts indexed by treatment.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status effect_counts(datamunge_cvec_i32 treatment, datamunge_cvec_f64 outcome, size_t counts[2]) {
  DATAMUNGE_TRY(check_column(outcome, treatment.size));
  if (treatment.size && !treatment.data) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Missing treatment indicators");
  for (size_t i = 0; i < treatment.size; ++i) {
    const int a = datamunge_cvec_i32_get(treatment, i);
    if (a != 0 && a != 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Treatment must be 0 or 1");
    ++counts[a];
  }
  if (!counts[0] || !counts[1]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Both treatment arms need observations");
  return DATAMUNGE_OK;
}

/** @brief Checks row counts and finiteness, permitting the default empty matrix.
 *  @param matrix Covariate matrix.
 *  @param n Expected row count.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status check_matrix(datamunge_cmat_f64 matrix, size_t n) {
  if (matrix.rows != n && (matrix.rows || matrix.cols))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Effect estimator matrix row count mismatch");
  return datamunge_causal_finite_covariates(matrix);
}

/** @brief Performs full-rank least squares using the native SVD solver.
 *  @param x Prepared design.
 *  @param y Response aligned to design rows.
 *  @param beta Receives coefficients.
 *  @param residual Receives residuals.
 *  @param norm Receives residual Euclidean norm.
 *  @return DATAMUNGE_OK, DATAMUNGE_RUNTIME_ERROR for deficient rank, or solver status. */
static datamunge_status regress(datamunge_cmat_f64 x, datamunge_cvec_f64 y, double* beta, double* residual, double* norm) {
  size_t rank;
  DATAMUNGE_TRY(datamunge_linalg_least_squares_f64(x, y, DATAMUNGE_LINALG_LEAST_SQUARES_SVD, beta, residual, norm, &rank));
  if (rank != x.cols) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Rank-deficient effect regression");
  return DATAMUNGE_OK;
}

/** @brief Combines aligned outcome and propensity predictions after length and arm validation.
 *  @param y Observed outcomes.
 *  @param treatment Binary treatment indicators.
 *  @param propensity Treatment probabilities.
 *  @param m0 Predicted control means.
 *  @param m1 Predicted treated means.
 *  @param counts Control and treated counts.
 *  @param out Receives effects and overlap.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for boundary probabilities. */
static datamunge_status combine_effects(datamunge_cvec_f64 y, datamunge_cvec_i32 treatment,
    datamunge_cvec_f64 propensity, datamunge_cvec_f64 m0, datamunge_cvec_f64 m1, const size_t counts[2],
    datamunge_causal_BinaryATE* out) {
  long double sums[2] = {0}, weights[2] = {0}, weighted_sums[2] = {0};
  long double g = 0, augmented = 0;
  double lo = 1, hi = 0;
  for (size_t i = 0; i < treatment.size; ++i) {
    const double e = datamunge_cvec_f64_get(propensity, i);
    if (!(e > 0 && e < 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Propensities must lie strictly between zero and one");
    const int a = datamunge_cvec_i32_get(treatment, i);
    const double observed = datamunge_cvec_f64_get(y, i);
    const double control = datamunge_cvec_f64_get(m0, i), treated = datamunge_cvec_f64_get(m1, i);
    const double probability = a ? e : 1.0 - e;
    const long double weight = 1.0L / probability;
    const long double contrast = (long double)treated - control;
    const long double residual = (long double)observed - (a ? treated : control);
    const long double adjustment = (a ? 1 : -1) * weight * residual;
    sums[a] += observed;
    weights[a] += weight;
    weighted_sums[a] += weight * observed;
    g += contrast;
    augmented += contrast + adjustment;
    if (e < lo) lo = e;
    if (e > hi) hi = e;
  }
  const long double treated_mean = sums[1] / counts[1], control_mean = sums[0] / counts[0];
  const long double treated_ipw = weighted_sums[1] / weights[1], control_ipw = weighted_sums[0] / weights[0];
  *out = (datamunge_causal_BinaryATE){(double)(treated_mean - control_mean), (double)(g / treatment.size),
      (double)(treated_ipw - control_ipw), (double)(augmented / treatment.size), lo, hi};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_binary_ate(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
    datamunge_cvec_f64 propensity, datamunge_cvec_f64 control_mean, datamunge_cvec_f64 treated_mean,
    datamunge_causal_BinaryATE* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Missing binary effect output");
  const size_t n = treatment.size;
  size_t counts[2] = {0};
  DATAMUNGE_TRY(effect_counts(treatment, outcome, counts));
  DATAMUNGE_TRY(check_column(propensity, n));
  DATAMUNGE_TRY(check_column(control_mean, n));
  DATAMUNGE_TRY(check_column(treated_mean, n));
  return combine_effects(outcome, treatment, propensity, control_mean, treated_mean, counts, out);
}

/** @brief Fits an arm-specific outcome model and predicts it on the complete design.
 *  @param design Prepared full design including intercept.
 *  @param outcome Finite responses.
 *  @param treatment Binary indicators.
 *  @param arm Selected treatment arm.
 *  @param count Number of observations in the arm.
 *  @param prediction Receives means for all design rows.
 *  @return A validation, allocation, or least-squares status. */
static datamunge_status outcome_model(datamunge_cmat_f64 design, datamunge_cvec_f64 outcome,
    datamunge_cvec_i32 treatment, int arm, size_t count, double* prediction) {
  const size_t p = design.cols;
  if (count < p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Too few observations for an arm-specific outcome model");
  double* x = datamunge_calloc(count * p, sizeof(double));
  double* columns = datamunge_calloc(count, 2 * sizeof(double));
  double* beta = datamunge_calloc(p, sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!x || !columns || !beta) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "Effect estimator allocation failed");
    goto done;
  }
  size_t r = 0;
  for (size_t i = 0; i < design.rows; ++i) {
    if (datamunge_cvec_i32_get(treatment, i) != arm) continue;
    for (size_t j = 0; j < p; ++j) x[r * p + j] = datamunge_cmat_f64_get(design, i, j);
    columns[r++] = datamunge_cvec_f64_get(outcome, i);
  }
  double norm;
  status = regress(datamunge_cmat_f64_of(x, count, p), datamunge_cvec_f64_of(columns, count), beta, columns + count, &norm);
  if (status == DATAMUNGE_OK)
    for (size_t i = 0; i < design.rows; ++i)
      for (size_t j = 0; j < p; ++j) prediction[i] += datamunge_cmat_f64_get(design, i, j) * beta[j];
done:
  datamunge_free(beta);
  datamunge_free(columns);
  datamunge_free(x);
  return status;
}

/** @brief Fits the effect estimator's logit model on the prepared design.
 *  @param design Prepared design including intercept.
 *  @param treatment Binary indicators.
 *  @param outcome Scratch space for a floating treatment column.
 *  @param fit Receives the owned native GLM fit.
 *  @return DATAMUNGE_OK or a GLM failure, including unstable estimates. */
static datamunge_status fit_propensity(datamunge_cmat_f64 design, datamunge_cvec_i32 treatment, double* outcome,
                                       datamunge_stats_GLMResult* fit) {
  for (size_t i = 0; i < treatment.size; ++i) outcome[i] = datamunge_cvec_i32_get(treatment, i);
  datamunge_stats_GLMOptions options = datamunge_stats_GLMOptions_default();
  options.family = DATAMUNGE_STATS_GLM_BINOMIAL;
  DATAMUNGE_TRY(datamunge_stats_glm_fit(design, datamunge_cvec_f64_of(outcome, treatment.size),
      (datamunge_cvec_f64){0}, (datamunge_cvec_f64){0}, &options, fit));
  if (!fit->converged || fit->boundary) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Unstable logistic propensity fit");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_fit_binary_ate(datamunge_cvec_f64 outcome, datamunge_cvec_i32 treatment,
    datamunge_cmat_f64 adjustment, datamunge_causal_BinaryATE* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Missing binary effect output");
  const size_t n = treatment.size;
  size_t counts[2] = {0};
  DATAMUNGE_TRY(effect_counts(treatment, outcome, counts));
  DATAMUNGE_TRY(check_matrix(adjustment, n));
  if (adjustment.cols >= PTRDIFF_MAX || n > (SIZE_MAX - 1) / (adjustment.cols + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Effect estimator design too large");
  const size_t p = adjustment.cols + 1;
  double* x = datamunge_calloc(n * p, sizeof(double));
  double* columns = datamunge_calloc(n, 3 * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  datamunge_stats_GLMResult model = {0};
  if (!x || !columns) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "Effect estimator allocation failed");
    goto done;
  }
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(x, n, p);
  double* control = columns + n;
  double* treated = columns + 2 * n;
  for (size_t i = 0; i < n; ++i) {
    x[i * p] = 1;
    for (size_t j = 1; j < p; ++j) x[i * p + j] = datamunge_cmat_f64_get(adjustment, i, j - 1);
  }
  const double* e = columns;
  if (p > 1) {
    status = fit_propensity(design, treatment, columns, &model);
    if (status != DATAMUNGE_OK) goto done;
    e = model.fitted;
  } else {
    const double frequency = (double)counts[1] / (double)n;
    for (size_t i = 0; i < n; ++i) columns[i] = frequency;
  }
  status = outcome_model(design, outcome, treatment, 0, counts[0], control);
  if (status != DATAMUNGE_OK) goto done;
  status = outcome_model(design, outcome, treatment, 1, counts[1], treated);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_causal_binary_ate(outcome, treatment, datamunge_cvec_f64_of(e, n),
      datamunge_cvec_f64_of(control, n), datamunge_cvec_f64_of(treated, n), out);
done:
  datamunge_stats_GLMResult_clear(&model);
  datamunge_free(columns);
  datamunge_free(x);
  return status;
}

datamunge_status datamunge_causal_difference_in_differences(datamunge_cvec_f64 before,
    datamunge_cvec_f64 after, datamunge_cvec_i32 treatment, double* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Missing difference-in-differences output");
  size_t counts[2] = {0};
  DATAMUNGE_TRY(effect_counts(treatment, before, counts));
  DATAMUNGE_TRY(check_column(after, treatment.size));
  long double changes[2] = {0};
  for (size_t i = 0; i < treatment.size; ++i) {
    const long double initial = datamunge_cvec_f64_get(before, i), final = datamunge_cvec_f64_get(after, i);
    changes[datamunge_cvec_i32_get(treatment, i)] += final - initial;
  }
  const long double treated = changes[1] / counts[1], control = changes[0] / counts[0];
  *out = (double)(treated - control);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_two_stage_least_squares(datamunge_cvec_f64 outcome,
    datamunge_cvec_f64 exposure, datamunge_cmat_f64 instruments, datamunge_cmat_f64 controls,
    datamunge_causal_InstrumentalEffect* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Missing instrumental effect output");
  const size_t n = outcome.size, q = instruments.cols;
  DATAMUNGE_TRY(check_column(outcome, n));
  DATAMUNGE_TRY(check_column(exposure, n));
  DATAMUNGE_TRY(check_matrix(instruments, n));
  DATAMUNGE_TRY(check_matrix(controls, n));
  if (!q || controls.cols >= n || n - controls.cols <= 1 || q >= n - controls.cols - 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "2SLS needs excluded instruments and first-stage residual degrees of freedom");
  const size_t p = controls.cols + 1, cols = p + q;
  if (cols > PTRDIFF_MAX || n > (SIZE_MAX - 1) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Effect estimator design too large");
  double* full = datamunge_calloc(n * cols, sizeof(double));
  double* restricted = datamunge_calloc(n * (p + 1), sizeof(double));
  double* beta = datamunge_calloc(cols, sizeof(double));
  double* residuals = datamunge_calloc(n, sizeof(double));
  datamunge_status status;
  if (!full || !restricted || !beta || !residuals) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "Effect estimator allocation failed");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    full[i * cols] = restricted[i * (p + 1)] = 1;
    for (size_t j = 1; j < p; ++j)
      full[i * cols + j] = restricted[i * (p + 1) + j] = datamunge_cmat_f64_get(controls, i, j - 1);
    for (size_t j = 0; j < q; ++j) full[i * cols + p + j] = datamunge_cmat_f64_get(instruments, i, j);
  }
  double full_norm, reduced_norm, second_norm;
  status = regress(datamunge_cmat_f64_of(full, n, cols), exposure, beta, residuals, &full_norm);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i)
    restricted[i * (p + 1) + p] = datamunge_cvec_f64_get(exposure, i) - residuals[i];
  status = regress((datamunge_cmat_f64){restricted, n, p, (ptrdiff_t)(p + 1), 1}, exposure, beta, residuals, &reduced_norm);
  if (status != DATAMUNGE_OK) goto done;
  status = regress(datamunge_cmat_f64_of(restricted, n, p + 1), outcome, beta, residuals, &second_norm);
  if (status != DATAMUNGE_OK) goto done;
  const double ratio = reduced_norm / full_norm;
  const double partial = (ratio - 1) * (ratio + 1);
  const double f = full_norm == 0 ? INFINITY : (partial > 0 ? partial : 0) * (double)(n - p - q) / (double)q;
  *out = (datamunge_causal_InstrumentalEffect){beta[p], f};
done:
  datamunge_free(residuals);
  datamunge_free(beta);
  datamunge_free(restricted);
  datamunge_free(full);
  return status;
}
