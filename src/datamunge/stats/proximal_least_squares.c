/** @file proximal_least_squares.c
 *  @brief Shared preparation and accelerated proximal steps for penalized least squares.
 */
#include "proximal_least_squares.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Allocates @p count long doubles (NULL for zero). */
static datamunge_status pls_alloc(size_t count, long double** out) {
  *out = NULL;
  if (count == 0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(long double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "penalized least squares: out of memory");
  *out = (long double*)datamunge_alloc(count * sizeof(long double));
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "penalized least squares: out of memory");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_proximal_output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "penalized least squares: value exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

long double datamunge_stats_proximal_soft_threshold(long double value, long double threshold) {
  const long double shrunk = fabsl(value) - threshold;
  return copysignl(shrunk < 0.0L ? 0.0L : shrunk, value); /* std::max(shrunk, 0.0L) */
}

datamunge_status datamunge_stats_proximal_prepare(datamunge_cmat_f64 design, const double* response,
                                                  const double* case_weights, size_t case_weight_count,
                                                  bool standardize, long double* x, long double* y,
                                                  long double* centers, long double* scales, long double* intercept,
                                                  long double* curvature) {
  const size_t n = design.rows, d = design.cols;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "penalized least squares: no observations");
  long double* weights = NULL;
  DATAMUNGE_TRY(pls_alloc(n, &weights));
  for (size_t i = 0; i < n; ++i) weights[i] = 1;
  for (size_t j = 0; j < d; ++j) {
    centers[j] = 0;
    scales[j] = 1;
  }
  *intercept = 0;
  *curvature = 0;
  if (case_weight_count != 0) {
    double max = case_weights[0]; /* std::ranges::max */
    for (size_t i = 1; i < case_weight_count; ++i)
      if (max < case_weights[i]) max = case_weights[i];
    const long double largest = max;
    for (size_t i = 0; i < n; ++i) weights[i] = case_weights[i] / largest;
  }
  long double total = 0.0L;
  for (size_t i = 0; i < n; ++i) total = total + weights[i];
  const long double response_origin = response[0];
  for (size_t i = 0; i < n; ++i) {
    weights[i] /= total;
    *intercept += weights[i] * (response[i] - response_origin);
    for (size_t j = 0; j < d; ++j)
      centers[j] += weights[i] * ((long double)datamunge_cmat_f64_get(design, i, j) - datamunge_cmat_f64_get(design, 0, j));
  }
  for (size_t i = 0; i < n; ++i) {
    weights[i] = sqrtl(weights[i]);
    y[i] = weights[i] * ((response[i] - response_origin) - *intercept);
  }
  *intercept += response_origin;
  for (size_t j = 0; j < d; ++j) {
    const long double origin = datamunge_cmat_f64_get(design, 0, j);
    long double norm = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double value = weights[i] * ((datamunge_cmat_f64_get(design, i, j) - origin) - centers[j]);
      x[i * d + j] = value;
      norm = hypotl(norm, value);
    }
    centers[j] += origin;
    if (standardize && norm > 0) {
      scales[j] = norm;
      for (size_t i = 0; i < n; ++i) x[i * d + j] /= norm;
      *curvature = *curvature < 1.0L ? 1.0L : *curvature; /* std::max(curvature, 1.0L) */
    } else {
      const long double square = norm * norm;
      *curvature = *curvature < square ? square : *curvature;
    }
  }
  datamunge_free(weights);
  if (!isfinite(*curvature))
    return datamunge_error(DATAMUNGE_OVERFLOW, "penalized least squares: predictor norm exceeds the working range");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_proximal_evaluate(const datamunge_stats_ProximalProblem* problem,
                                                   const long double* beta, size_t count, long double* loss,
                                                   long double* gradient) {
  long double sum = 0;
  for (size_t j = 0; j < count; ++j) gradient[j] = 0;
  for (size_t i = 0; i < problem->rows; ++i) {
    const long double* row = problem->x + i * problem->cols;
    long double residual = -problem->y[i];
    for (size_t j = 0; j < count; ++j) residual += row[j] * beta[j];
    sum += residual * residual / 2;
    for (size_t j = 0; j < count; ++j) gradient[j] += row[j] * residual;
  }
  *loss = sum;
  int finite = isfinite(sum);
  for (size_t j = 0; finite && j < count; ++j) finite = isfinite(gradient[j]);
  if (!finite)
    return datamunge_error(DATAMUNGE_OVERFLOW, "penalized least squares: loss or gradient exceeds the working range");
  return DATAMUNGE_OK;
}

/** @brief proximal_step with caller scratch: @p delta (count) and @p change (rows). */
static datamunge_status pls_step(const datamunge_stats_ProximalProblem* problem, const long double* origin,
                                 const long double* gradient, size_t count, long double* curvature,
                                 datamunge_stats_ProximalOperator prox, void* prox_data, long double* candidate,
                                 long double* delta, long double* change) {
  const datamunge_cmat_ld x = datamunge_cmat_ld_of(problem->x, problem->rows, problem->cols);
  for (int trial = 0; trial < 128 && isfinite(*curvature); ++trial, *curvature *= 2) {
    for (size_t j = 0; j < count; ++j) candidate[j] = origin[j] - gradient[j] / *curvature;
    DATAMUNGE_TRY(prox(candidate, count, *curvature, prox_data));
    long double distance = 0;
    for (size_t j = 0; j < count; ++j) {
      delta[j] = candidate[j] - origin[j];
      distance += delta[j] * delta[j];
    }
    for (size_t i = 0; i < problem->rows; ++i) change[i] = 0;
    DATAMUNGE_TRY(datamunge_linalg_dense_matvec_ld(x, datamunge_cvec_ld_of(delta, count),
                                                   datamunge_vec_ld_of(change, problem->rows)));
    long double actual = 0.0L;
    for (size_t i = 0; i < problem->rows; ++i) actual = actual + change[i] * change[i];
    if (isfinite(actual) && actual <= *curvature * distance * (1 + 64 * LDBL_EPSILON)) return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "penalized least squares: could not bound quadratic curvature");
}

datamunge_status datamunge_stats_proximal_step(const datamunge_stats_ProximalProblem* problem,
                                               const long double* origin, const long double* gradient, size_t count,
                                               long double* curvature, datamunge_stats_ProximalOperator prox,
                                               void* prox_data, long double* candidate) {
  long double *delta = NULL, *change = NULL;
  datamunge_status status = pls_alloc(count, &delta);
  if (status == DATAMUNGE_OK) status = pls_alloc(problem->rows, &change);
  if (status == DATAMUNGE_OK)
    status = pls_step(problem, origin, gradient, count, curvature, prox, prox_data, candidate, delta, change);
  datamunge_free(delta);
  datamunge_free(change);
  return status;
}

datamunge_status datamunge_stats_proximal_solve(const datamunge_stats_ProximalProblem* problem, long double* beta,
                                                size_t count, long double* curvature, size_t limit,
                                                datamunge_stats_ProximalOperator prox, void* prox_data,
                                                datamunge_stats_ProximalStationary stationary, void* stationary_data,
                                                long double* loss, long double* gradient, size_t* iterations,
                                                bool* converged) {
  long double *origin = NULL, *trial = NULL, *candidate = NULL, *delta = NULL, *change = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if ((status = pls_alloc(count, &origin)) != DATAMUNGE_OK || (status = pls_alloc(count, &trial)) != DATAMUNGE_OK ||
      (status = pls_alloc(count, &candidate)) != DATAMUNGE_OK || (status = pls_alloc(count, &delta)) != DATAMUNGE_OK ||
      (status = pls_alloc(problem->rows, &change)) != DATAMUNGE_OK)
    goto done;
  if (count) memcpy(origin, beta, count * sizeof(long double));
  long double state_loss = 0, trial_loss = 0;
  if ((status = datamunge_stats_proximal_evaluate(problem, beta, count, &state_loss, gradient)) != DATAMUNGE_OK)
    goto done;
  long double acceleration = 1;
  bool done_flag = false;
  if ((status = stationary(beta, gradient, count, &done_flag, stationary_data)) != DATAMUNGE_OK) goto done;
  size_t accepted = 0;
  while (!done_flag && accepted < limit) {
    if ((status = datamunge_stats_proximal_evaluate(problem, origin, count, &trial_loss, trial)) != DATAMUNGE_OK)
      goto done;
    if ((status = pls_step(problem, origin, trial, count, curvature, prox, prox_data, candidate, delta, change)) !=
        DATAMUNGE_OK)
      goto done;
    long double restart = 0;
    for (size_t j = 0; j < count; ++j) restart += (origin[j] - candidate[j]) * (candidate[j] - beta[j]);
    const long double next = restart > 0 ? 1 : (1 + sqrtl(1 + 4 * acceleration * acceleration)) / 2;
    const long double momentum = restart > 0 ? 0 : (acceleration - 1) / next;
    for (size_t j = 0; j < count; ++j) origin[j] = candidate[j] + momentum * (candidate[j] - beta[j]);
    acceleration = next;
    if (count) memcpy(beta, candidate, count * sizeof(long double));
    if ((status = datamunge_stats_proximal_evaluate(problem, beta, count, &state_loss, gradient)) != DATAMUNGE_OK)
      goto done;
    if ((status = stationary(beta, gradient, count, &done_flag, stationary_data)) != DATAMUNGE_OK) goto done;
    ++accepted;
  }
  *loss = state_loss;
  *iterations = accepted;
  *converged = done_flag;
done:
  datamunge_free(origin);
  datamunge_free(trial);
  datamunge_free(candidate);
  datamunge_free(delta);
  datamunge_free(change);
  return status;
}

datamunge_status datamunge_stats_proximal_predict(datamunge_cmat_f64 design, const double* coefficients, size_t count,
                                                  double intercept, double* out) {
  int valid = design.cols == count && isfinite(intercept);
  for (size_t i = 0; valid && i < design.rows; ++i)
    for (size_t j = 0; valid && j < design.cols; ++j) valid = isfinite(datamunge_cmat_f64_get(design, i, j));
  for (size_t j = 0; valid && j < count; ++j) valid = isfinite(coefficients[j]);
  if (!valid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "penalized least squares: invalid prediction dimensions or data");
  for (size_t i = 0; i < design.rows; ++i) {
    long double mean = intercept;
    for (size_t j = 0; j < design.cols; ++j)
      mean = fmal((long double)datamunge_cmat_f64_get(design, i, j), coefficients[j], mean);
    DATAMUNGE_TRY(datamunge_stats_proximal_output(mean, &out[i]));
  }
  return DATAMUNGE_OK;
}
