/** @file var.c
 *  @brief Least-squares VAR estimation and post-fit time-series calculations.
 */
#include <datamunge/stats/var.h>
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include "../nn/linalg_dispatch.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Returns the deterministic column count for a trend.
 *  @param trend Deterministic specification.
 *  @return Number of deterministic design columns.
 */
static size_t deterministic_count(datamunge_stats_VarTrend trend) {
  return trend == DATAMUNGE_STATS_VAR_NONE ? 0 : (trend == DATAMUNGE_STATS_VAR_CONSTANT ? 1 : 2);
}

/** @brief Reports a failed allocation with a VAR diagnostic.
 *  @return DATAMUNGE_NO_MEMORY.
 */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "VAR: out of memory");
}

/** @brief Reports a matrix or sequence too large for addressable storage.
 *  @return DATAMUNGE_LENGTH_ERROR.
 */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "VAR: workspace exceeds storage capacity");
}

/** @brief Tests if a row-major double matrix fits in one addressable object.
 *  @param rows Matrix height.
 *  @param columns Matrix width.
 *  @return Whether dimensions and byte size are addressable.
 */
static bool fits(size_t rows, size_t columns) {
  return columns <= (size_t)PTRDIFF_MAX && (!rows || columns <= (size_t)PTRDIFF_MAX / sizeof(double) / rows);
}

/** @brief Tests if count packed square matrices can be allocated.
 *  @param count Number of matrices.
 *  @param order Width and height of each matrix.
 *  @return Whether total byte size is addressable.
 */
static bool sequence_fits(size_t count, size_t order) {
  return count <= (size_t)PTRDIFF_MAX && fits(order, order) && fits(count, order * order);
}

/** @brief Allocates a zero-filled matrix whose dimensions have been checked by the caller.
 *  @param rows Checked row count.
 *  @param columns Checked column count.
 *  @return Owning matrix with a NULL data pointer if allocation fails.
 */
static datamunge_mat_f64 zero_matrix(size_t rows, size_t columns) {
  return datamunge_mat_f64_of(datamunge_calloc(rows * columns, sizeof(double)), rows, columns);
}

/** @brief Releases an owning read-only view created by the VAR implementation.
 *  @param view Library-owned matrix storage, including empty views.
 */
static void free_matrix(datamunge_cmat_f64 view) {
  datamunge_free((void*)view.data);
}

void datamunge_stats_VarModel_clear(datamunge_stats_VarModel* model) {
  if (!model) return;
  free_matrix(model->view.parameters);
  free_matrix(model->view.design_inverse);
  free_matrix(model->view.sigma);
  free_matrix(model->view.history);
  for (size_t i = 0; i < model->view.lag_count; ++i) free_matrix(model->view.lag_matrices[i]);
  datamunge_free((void*)model->view.lag_matrices);
  free_matrix(model->standard_errors);
  free_matrix(model->sigma_mle);
  free_matrix(model->residuals);
  datamunge_free((void*)model->companion_moduli.data);
  *model = (datamunge_stats_VarModel){0};
}

void datamunge_stats_VarOrderSelection_clear(datamunge_stats_VarOrderSelection* result) {
  if (!result) return;
  datamunge_free(result->aic);
  datamunge_free(result->bic);
  datamunge_free(result->hqic);
  datamunge_free(result->fpe);
  *result = (datamunge_stats_VarOrderSelection){0};
}

void datamunge_stats_VarMatrices_clear(datamunge_stats_VarMatrices* matrices) {
  if (!matrices) return;
  datamunge_free(matrices->data);
  *matrices = (datamunge_stats_VarMatrices){0};
}

void datamunge_stats_VarForecast_clear(datamunge_stats_VarForecast* forecast) {
  if (!forecast) return;
  free_matrix(forecast->mean);
  datamunge_stats_VarMatrices_clear(&forecast->covariance);
  *forecast = (datamunge_stats_VarForecast){0};
}

void datamunge_stats_VarImpulseResponse_clear(datamunge_stats_VarImpulseResponse* response) {
  if (!response) return;
  datamunge_stats_VarMatrices_clear(&response->responses);
  datamunge_stats_VarMatrices_clear(&response->lower);
  datamunge_stats_VarMatrices_clear(&response->upper);
  *response = (datamunge_stats_VarImpulseResponse){0};
}

/** @brief Allocates count zero-filled square matrices, with checked dimensions.
 *  @param count Number of matrices.
 *  @param order Width and height of each matrix.
 *  @param out Receives the allocated sequence.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status zero_sequence(size_t count, size_t order, datamunge_stats_VarMatrices* out) {
  if (!sequence_fits(count, order)) return too_large();
  *out = (datamunge_stats_VarMatrices){count, order, datamunge_calloc(count * order * order, sizeof(double))};
  return out->data ? DATAMUNGE_OK : no_memory();
}

/** @brief Returns the base address of one matrix within a packed sequence.
 *  @param matrices Sequence of contiguous square matrices.
 *  @param index Index in the sequence.
 *  @return Matrix base address.
 */
static double* slice(const datamunge_stats_VarMatrices* matrices, size_t index) {
  return matrices->data + index * matrices->order * matrices->order;
}

/** @brief Computes the log determinant and optionally inverts an SPD matrix.
 *  @param a Square input, with zero order allowed.
 *  @param inverse Optional zero-filled contiguous matrix buffer.
 *  @param logdet Output log determinant.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a singular matrix, or a solver error.
 */
static datamunge_status spd_inverse(datamunge_cmat_f64 a, double* inverse, double* logdet) {
  const size_t k = a.rows;
  *logdet = 0;
  if (!k) return DATAMUNGE_OK;
  double* values = datamunge_alloc(k * sizeof(double));
  datamunge_mat_f64 vectors = zero_matrix(k, k);
  datamunge_status status;
  if (values && vectors.data) {
    status = datamunge_linalg_symmetric_eigen_f64(a, values, vectors);
    if (status == DATAMUNGE_OK) {
      double top = values[0];
      for (size_t i = 1; i < k; ++i)
        if (top < values[i]) top = values[i];
      for (size_t i = 0; i < k; ++i) {
        if (!(values[i] > 1e-12 * top)) {
          status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "VAR: singular design or residual covariance");
          break;
        }
      }
      if (status == DATAMUNGE_OK) {
        for (size_t e = 0; e < k; ++e) {
          *logdet += log(values[e]);
          if (inverse)
            for (size_t i = 0; i < k; ++i)
              for (size_t j = i; j < k; ++j)
                inverse[i * k + j] += vectors.data[i * k + e] * vectors.data[j * k + e] / values[e];
        }
        if (inverse)
          for (size_t i = 0; i < k; ++i)
            for (size_t j = i + 1; j < k; ++j)
              inverse[j * k + i] = inverse[i * k + j];
      }
    }
  } else {
    status = no_memory();
  }
  datamunge_free(vectors.data);
  datamunge_free(values);
  return status;
}

/** @brief Validates the observation buffer and rejects nonfinite input.
 *  @param y Observation matrix.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR.
 */
static datamunge_status check_data(datamunge_cmat_f64 y) {
  if (!fits(y.rows, y.cols)) return too_large();
  if (y.rows && y.cols && !y.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: missing observations");
  for (size_t i = 0; i < y.rows; ++i)
    for (size_t j = 0; j < y.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(y, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: observations must be finite");
  return DATAMUNGE_OK;
}

/** @brief Populates the lag coefficient matrices from the regressor layout.
 *  @param view Fitted parameters and output lag sequence.
 *  @param deterministic Count of leading deterministic regressors.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status extract_lags(datamunge_stats_VarModelView* view, size_t deterministic) {
  const size_t p = view->lags, k = view->variables;
  if (!p) return DATAMUNGE_OK;
  if (p > (size_t)PTRDIFF_MAX / sizeof(datamunge_cmat_f64)) return too_large();
  datamunge_cmat_f64* lags = datamunge_alloc(p * sizeof(*lags));
  if (!lags) return no_memory();
  view->lag_matrices = lags;
  for (size_t l = 0; l < p; ++l) {
    double* a = datamunge_alloc(k * k * sizeof(double));
    if (!a) return no_memory();
    lags[view->lag_count++] = datamunge_cmat_f64_of(a, k, k);
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j)
        a[i * k + j] = datamunge_cmat_f64_get(view->parameters, deterministic + l * k + j, i);
  }
  return DATAMUNGE_OK;
}

/** @brief Fits on the common response sample beginning at offset + p.
 *  @param y Observations.
 *  @param p Lag order.
 *  @param offset Leading observations skipped before the presample.
 *  @param trend Deterministic specification.
 *  @param fit Output owned by the caller even on failure.
 *  @return DATAMUNGE_OK, a fitting status, or a solver error.
 */
static datamunge_status estimate(datamunge_cmat_f64 y, size_t p, size_t offset, datamunge_stats_VarTrend trend,
    datamunge_stats_VarModel* fit) {
  const size_t n = y.rows, k = y.cols, d = deterministic_count(trend);
  if (!k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: need at least one variable");
  if (offset >= n || p >= n - offset)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: too few observations for the lag order");
  const size_t t_count = n - offset - p;
  if (p > (SIZE_MAX - d) / k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: too few observations for the number of coefficients");
  const size_t m = d + k * p;
  if (t_count <= m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: too few observations for the number of coefficients");
  if (!fits(t_count, m) || !fits(t_count, k) || !fits(m, m) || !fits(m, k) || !fits(k, k) || !fits(p, k))
    return too_large();

  datamunge_mat_f64 design = zero_matrix(t_count, m);
  datamunge_mat_f64 gram = zero_matrix(m, m);
  datamunge_mat_f64 zty = zero_matrix(m, k);
  datamunge_mat_f64 inverse = zero_matrix(m, m);
  datamunge_mat_f64 parameters = zero_matrix(m, k);
  datamunge_mat_f64 residuals = zero_matrix(t_count, k);
  datamunge_mat_f64 sigma = zero_matrix(k, k);
  datamunge_mat_f64 sigma_mle = zero_matrix(k, k);
  datamunge_mat_f64 standard_errors = zero_matrix(m, k);
  datamunge_mat_f64 history = zero_matrix(p, k);
  fit->view = (datamunge_stats_VarModelView){p, k, t_count, trend,
    datamunge_mat_f64_const(parameters), datamunge_mat_f64_const(inverse), datamunge_mat_f64_const(sigma),
    datamunge_mat_f64_const(history), NULL, 0};
  fit->residuals = datamunge_mat_f64_const(residuals);
  fit->sigma_mle = datamunge_mat_f64_const(sigma_mle);
  fit->standard_errors = datamunge_mat_f64_const(standard_errors);
  datamunge_status status;
  if (!design.data || !gram.data || !zty.data || !inverse.data || !parameters.data ||
      !residuals.data || !sigma.data || !sigma_mle.data || !standard_errors.data || !history.data) {
    status = no_memory();
    goto done;
  }
  double* restrict gram_values = gram.data;
  double* restrict zty_values = zty.data;
  for (size_t t = 0; t < t_count; ++t) {
    const size_t time = offset + p + t;
    double* z = design.data + t * m;
    double* target = residuals.data + t * k;
    for (size_t j = 0; j < k; ++j) target[j] = datamunge_cmat_f64_get(y, time, j);
    size_t c = 0;
    if (d >= 1) z[c++] = 1;
    if (d == 2) z[c++] = (double)(time + 1);
    for (size_t l = 1; l <= p; ++l)
      for (size_t j = 0; j < k; ++j)
        z[c++] = datamunge_cmat_f64_get(y, time - l, j);
    for (size_t a = 0; a < m; ++a) {
      for (size_t j = 0; j < k; ++j)
        zty_values[a * k + j] += z[a] * target[j];
      // The symmetric eigensolver reads the upper triangle.
      for (size_t b = a; b < m; ++b)
        gram_values[a * m + b] += z[a] * z[b];
    }
  }
  double logdet;
  status = spd_inverse(datamunge_mat_f64_const(gram), inverse.data, &logdet);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t a = 0; a < m; ++a)
    for (size_t j = 0; j < k; ++j)
      for (size_t b = 0; b < m; ++b)
        parameters.data[a * k + j] += inverse.data[a * m + b] * zty.data[b * k + j];
  for (size_t t = 0; t < t_count; ++t) {
    double* r = residuals.data + t * k;
    for (size_t j = 0; j < k; ++j) {
      double f = 0;
      for (size_t a = 0; a < m; ++a) f += design.data[t * m + a] * parameters.data[a * k + j];
      r[j] -= f;
    }
    for (size_t i = 0; i < k; ++i)
      for (size_t j = i; j < k; ++j)
        sigma_mle.data[i * k + j] += r[i] * r[j];
  }
  const double td = (double)t_count, df = (double)(t_count - m), kd = (double)k;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = i; j < k; ++j) {
      const double cross_product = sigma_mle.data[i * k + j];
      sigma.data[i * k + j] = sigma.data[j * k + i] = cross_product / df;
      sigma_mle.data[i * k + j] = sigma_mle.data[j * k + i] = cross_product / td;
    }
  for (size_t a = 0; a < m; ++a)
    for (size_t j = 0; j < k; ++j)
      standard_errors.data[a * k + j] = sqrt(inverse.data[a * m + a] * sigma.data[j * k + j]);
  status = extract_lags(&fit->view, d);
  if (status != DATAMUNGE_OK) goto done;
  status = spd_inverse(datamunge_mat_f64_const(sigma_mle), NULL, &logdet);
  if (status != DATAMUNGE_OK) goto done;

  const double pi = 0x1.921fb54442d18p+1;
  fit->log_likelihood = -.5 * td * kd * log(2 * pi) - .5 * td * logdet - .5 * td * kd;
  const double free_parameters = (double)p * kd * kd + kd * (double)d;
  fit->aic = logdet + 2 * free_parameters / td;
  fit->bic = logdet + log(td) * free_parameters / td;
  fit->hqic = logdet + 2 * log(log(td)) * free_parameters / td;
  fit->fpe = pow((td + (double)m) / df, kd) * exp(logdet);
  for (size_t l = 0; l < p; ++l)
    for (size_t j = 0; j < k; ++j)
      history.data[l * k + j] = datamunge_cmat_f64_get(y, n - p + l, j);
done:
  datamunge_free(zty.data);
  datamunge_free(gram.data);
  datamunge_free(design.data);
  return status;
}

/** @brief Orders doubles from small to large for qsort.
 *  @param a Pointer to first double.
 *  @param b Pointer to second double.
 *  @return Negative, zero or positive as a compares to b.
 */
static int ascending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Orders companion eigenvalue moduli from large to small.
 *  @param a Pointer to first modulus.
 *  @param b Pointer to second modulus.
 *  @return Negative, zero or positive as b compares to a.
 */
static int descending(const void* a, const void* b) {
  return ascending(b, a);
}

/** @brief Forms the companion matrix and stores its ordered eigenvalue moduli.
 *  @param fit Fitted coefficient model receiving companion moduli and stability.
 *  @return DATAMUNGE_OK, a storage error or an eigenanalysis error.
 */
static datamunge_status stability(datamunge_stats_VarModel* fit) {
  const size_t k = fit->view.variables, p = fit->view.lags, order = k * p;
  if (!order) {
    fit->stable = true;
    return DATAMUNGE_OK;
  }
  if (!fits(order, order)) return too_large();
  datamunge_mat_f64 companion = zero_matrix(order, order);
  double* re = datamunge_alloc(order * sizeof(double));
  double* im = datamunge_alloc(order * sizeof(double));
  fit->companion_moduli = datamunge_cvec_f64_of(re, order);
  datamunge_status status;
  if (!companion.data || !re || !im) {
    status = no_memory();
  } else {
    for (size_t l = 0; l < p; ++l)
      for (size_t i = 0; i < k; ++i)
        for (size_t j = 0; j < k; ++j)
          companion.data[i * order + l * k + j] = datamunge_cmat_f64_get(fit->view.lag_matrices[l], i, j);
    for (size_t i = k; i < order; ++i) companion.data[i * order + i - k] = 1;
    status = datamunge_nn_eig_dispatch(companion.data, re, im, NULL, NULL, (int64_t)order);
    if (status == DATAMUNGE_OK) {
      for (size_t i = 0; i < order; ++i) re[i] = hypot(re[i], im[i]);
      qsort(re, order, sizeof(double), descending);
      fit->stable = re[0] < 1;
    }
  }
  datamunge_free(im);
  datamunge_free(companion.data);
  return status;
}

datamunge_status datamunge_stats_fit_var(datamunge_cmat_f64 y, datamunge_stats_VarOptions options,
    datamunge_stats_VarModel* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: missing output");
  *out = (datamunge_stats_VarModel){0};
  DATAMUNGE_TRY(check_data(y));
  datamunge_status status = estimate(y, options.lags, 0, options.trend, out);
  if (status == DATAMUNGE_OK) status = stability(out);
  if (status != DATAMUNGE_OK) datamunge_stats_VarModel_clear(out);
  return status;
}

/** @brief Returns the first index minimizing a nonempty criterion array.
 *  @param values Criteria in ascending lag order.
 *  @param count Positive array length.
 *  @return Smallest index attaining the minimum.
 */
static size_t best(const double* values, size_t count) {
  size_t at = 0;
  for (size_t i = 1; i < count; ++i)
    if (values[i] < values[at]) at = i;
  return at;
}

datamunge_status datamunge_stats_select_var_order(datamunge_cmat_f64 y, size_t max_lags, datamunge_stats_VarTrend trend,
    datamunge_stats_VarOrderSelection* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "select_var_order: missing output");
  *out = (datamunge_stats_VarOrderSelection){0};
  DATAMUNGE_TRY(check_data(y));
  if (!y.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: need at least one variable");
  if (max_lags >= y.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_var: too few observations for the lag order");
  const size_t count = max_lags + 1;
  if (!fits(count, 1)) return too_large();
  datamunge_stats_VarOrderSelection result = {0};
  result.count = count;
  result.aic = datamunge_alloc(count * sizeof(double));
  result.bic = datamunge_alloc(count * sizeof(double));
  result.hqic = datamunge_alloc(count * sizeof(double));
  result.fpe = datamunge_alloc(count * sizeof(double));
  datamunge_status status = DATAMUNGE_OK;
  if (!result.aic || !result.bic || !result.hqic || !result.fpe) status = no_memory();
  for (size_t p = 0; status == DATAMUNGE_OK && p < count; ++p) {
    datamunge_stats_VarModel fit = {0};
    status = estimate(y, p, max_lags - p, trend, &fit);
    if (status == DATAMUNGE_OK) {
      result.aic[p] = fit.aic;
      result.bic[p] = fit.bic;
      result.hqic[p] = fit.hqic;
      result.fpe[p] = fit.fpe;
    }
    datamunge_stats_VarModel_clear(&fit);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_stats_VarOrderSelection_clear(&result);
    return status;
  }
  result.aic_order = best(result.aic, count);
  result.bic_order = best(result.bic, count);
  result.hqic_order = best(result.hqic, count);
  result.fpe_order = best(result.fpe, count);
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Checks that a borrowed matrix has the region used by an operation.
 *  @param view Borrowed view.
 *  @param rows Required number of rows.
 *  @param cols Required number of columns.
 *  @return Whether the rectangular region is available.
 */
static bool has_region(datamunge_cmat_f64 view, size_t rows, size_t cols) {
  return !rows || !cols || (view.data && view.rows >= rows && view.cols >= cols);
}

/** @brief Reports missing or undersized borrowed model storage.
 *  @param caller Name of the operation requiring model storage.
 *  @return DATAMUNGE_INVALID_ARGUMENT.
 */
static datamunge_status bad_model(const char* caller) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: incomplete or incompatible VAR model", caller);
}

/** @brief Validates that the necessary lag coefficient matrices exist.
 *  @param model Borrowed model.
 *  @param count Number of lag matrices required.
 *  @return Whether the first count matrices have the required shape.
 */
static bool has_lags(const datamunge_stats_VarModelView* model, size_t count) {
  if (count > model->lag_count || (count && !model->lag_matrices)) return false;
  for (size_t l = 0; l < count; ++l)
    if (!has_region(model->lag_matrices[l], model->variables, model->variables)) return false;
  return true;
}

/** @brief Validates restriction index lists for range, uniqueness and disjointness.
 *  @param k Number of variables.
 *  @param caused Borrowed equation indices.
 *  @param causing Borrowed lagged variable indices.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or a storage failure.
 */
static datamunge_status check_roles(size_t k, datamunge_cvec_sz caused, datamunge_cvec_sz causing) {
  if (!caused.size || !causing.size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "granger_causality: need caused and causing series");
  if (!caused.data || !causing.data) return bad_model("granger_causality");
  if (k > (size_t)PTRDIFF_MAX) return too_large();
  uint8_t* role = datamunge_calloc(k, sizeof(uint8_t));
  if (!role) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t a = 0; a < caused.size; ++a) {
    const size_t i = datamunge_cvec_sz_get(caused, a);
    if (i >= k || role[i]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "granger_causality: invalid or repeated caused index");
      goto done;
    }
    role[i] = 1;
  }
  for (size_t a = 0; a < causing.size; ++a) {
    const size_t j = datamunge_cvec_sz_get(causing, a);
    if (j >= k || role[j]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "granger_causality: invalid, repeated or overlapping causing index");
      goto done;
    }
    role[j] = 2;
  }
done:
  datamunge_free(role);
  return status;
}

/** @brief A restricted parameter at one regressor row and equation column. */
typedef struct Restriction {
  size_t regressor; /**< Row in the parameter matrix. */
  size_t equation;  /**< Column in the parameter matrix. */
} Restriction;

/** @brief Computes the Wald quadratic form for the specified restricted cells.
 *  @param model Borrowed parameters, inverse design and innovation covariance.
 *  @param cells Restricted coefficients, in test order.
 *  @param r Number of restricted cells.
 *  @param wald Receives the quadratic form on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a solver error.
 */
static datamunge_status wald_form(const datamunge_stats_VarModelView* model, const Restriction* cells, size_t r,
    double* wald) {
  datamunge_mat_f64 covariance = zero_matrix(r, r), inverse = zero_matrix(r, r);
  double* b = datamunge_alloc(r * sizeof(double));
  datamunge_status status;
  if (!covariance.data || !inverse.data || !b) {
    status = no_memory();
  } else {
    for (size_t i = 0; i < r; ++i) {
      b[i] = datamunge_cmat_f64_get(model->parameters, cells[i].regressor, cells[i].equation);
      for (size_t j = 0; j < r; ++j)
        covariance.data[i * r + j] = datamunge_cmat_f64_get(model->design_inverse, cells[i].regressor, cells[j].regressor) *
            datamunge_cmat_f64_get(model->sigma, cells[i].equation, cells[j].equation);
    }
    double unused;
    status = spd_inverse(datamunge_mat_f64_const(covariance), inverse.data, &unused);
    if (status == DATAMUNGE_OK) {
      *wald = 0;
      for (size_t i = 0; i < r; ++i)
        for (size_t j = 0; j < r; ++j)
          *wald += b[i] * inverse.data[i * r + j] * b[j];
    }
  }
  datamunge_free(b);
  datamunge_free(inverse.data);
  datamunge_free(covariance.data);
  return status;
}

datamunge_status datamunge_stats_granger_causality(const datamunge_stats_VarModelView* model, datamunge_cvec_sz caused,
    datamunge_cvec_sz causing, datamunge_stats_GrangerStatistic kind, datamunge_stats_GrangerTest* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "granger_causality: missing output");
  *out = (datamunge_stats_GrangerTest){0};
  if (!model) return bad_model("granger_causality");
  const size_t k = model->variables, p = model->lags, d = deterministic_count(model->trend);
  if (!p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "granger_causality: the VAR has no lags");
  DATAMUNGE_TRY(check_roles(k, caused, causing));
  if (p > (SIZE_MAX - d) / k || p > SIZE_MAX / caused.size / causing.size) return too_large();
  const size_t m = d + k * p, r = p * caused.size * causing.size;
  if (!fits(r, r) || r > (size_t)PTRDIFF_MAX / sizeof(Restriction)) return too_large();
  if (!has_region(model->parameters, m, k) || !has_region(model->design_inverse, m, m) ||
      !has_region(model->sigma, k, k))
    return bad_model("granger_causality");
  Restriction* cells = datamunge_alloc(r * sizeof(*cells));
  if (!cells) return no_memory();
  size_t count = 0;
  for (size_t i = 0; i < caused.size; ++i)
    for (size_t l = 0; l < p; ++l)
      for (size_t j = 0; j < causing.size; ++j)
        cells[count++] = (Restriction){d + l * k + datamunge_cvec_sz_get(causing, j), datamunge_cvec_sz_get(caused, i)};
  double wald = 0;
  const datamunge_status status = wald_form(model, cells, r, &wald);
  datamunge_free(cells);
  if (status != DATAMUNGE_OK) return status;

  datamunge_stats_GrangerTest result = {0};
  result.restrictions = r;
  const double rd = (double)r;
  if (kind == DATAMUNGE_STATS_GRANGER_WALD) {
    result.statistic = wald;
    result.p_value = datamunge_random_gamma_probability(.5L * (long double)wald, .5 * rd, false);
  } else {
    const size_t degrees = model->observations - m;
    if (k && degrees > SIZE_MAX / k) return too_large();
    const double df2 = (double)(k * degrees);
    result.statistic = wald / rd;
    result.denominator_df = df2;
    DATAMUNGE_TRY(datamunge_random_regularized_incomplete_beta(.5 * df2, .5 * rd,
        df2 / (df2 + rd * result.statistic), &result.p_value));
  }
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Computes the moving-average sequence in preallocated storage.
 *  @param lags Borrowed lag matrices.
 *  @param p Number of supplied lags.
 *  @param skip_zero Whether to skip zero multiplicands in impulse calculations.
 *  @param phi Output workspace, which may be reused between simulations.
 */
static void moving_average(const datamunge_cmat_f64* lags, size_t p, bool skip_zero,
    const datamunge_stats_VarMatrices* phi) {
  const size_t k = phi->order;
  memset(phi->data, 0, phi->count * k * k * sizeof(double));
  for (size_t i = 0; i < k; ++i) phi->data[i * k + i] = 1;
  for (size_t h = 1; h < phi->count; ++h) {
    double* next = slice(phi, h);
    for (size_t l = 1; l <= p && l <= h; ++l) {
      const double* previous = slice(phi, h - l);
      const datamunge_cmat_f64 a = lags[l - 1];
      for (size_t i = 0; i < k; ++i)
        for (size_t r = 0; r < k; ++r) {
          const double v = previous[i * k + r];
          if (skip_zero && v == 0) continue;
          for (size_t j = 0; j < k; ++j)
            next[i * k + j] += v * datamunge_cmat_f64_get(a, r, j);
        }
    }
  }
}

/** @brief Computes means and innovation covariance given allocated forecast storage.
 *  @param model Borrowed parameters, lags, history and covariance.
 *  @param horizon Positive forecast length.
 *  @param mean Destination mean matrix.
 *  @param covariance Destination covariance sequence.
 *  @return DATAMUNGE_OK or a workspace allocation error.
 */
static datamunge_status forecast(const datamunge_stats_VarModelView* model, size_t horizon, datamunge_mat_f64 mean,
    datamunge_stats_VarMatrices* covariance) {
  const size_t k = model->variables, p = model->lags, d = deterministic_count(model->trend);
  for (size_t h = 0; h < horizon; ++h)
    for (size_t i = 0; i < k; ++i) {
      double next = 0;
      if (d >= 1) next += datamunge_cmat_f64_get(model->parameters, 0, i);
      if (d == 2) next += datamunge_cmat_f64_get(model->parameters, 1, i) * (double)(model->observations + p + h + 1);
      for (size_t l = 1; l <= p; ++l)
        for (size_t j = 0; j < k; ++j) {
          const double previous = h >= l ? mean.data[(h - l) * k + j]
              : datamunge_cmat_f64_get(model->history, p - (l - h), j);
          next += datamunge_cmat_f64_get(model->lag_matrices[l - 1], i, j) * previous;
        }
      mean.data[h * k + i] = next;
    }

  datamunge_stats_VarMatrices phi = {0};
  const datamunge_status status = zero_sequence(horizon, k, &phi);
  if (status == DATAMUNGE_OK) {
    moving_average(model->lag_matrices, p, false, &phi);
    for (size_t h = 0; h < horizon; ++h) {
      const double* q = slice(&phi, h);
      double* mse = slice(covariance, h);
      const double* previous = h ? slice(covariance, h - 1) : NULL;
      for (size_t i = 0; i < k; ++i)
        for (size_t j = 0; j < k; ++j) {
          double s = 0;
          for (size_t a = 0; a < k; ++a)
            for (size_t b = 0; b < k; ++b)
              s += q[i * k + a] * datamunge_cmat_f64_get(model->sigma, a, b) * q[j * k + b];
          mse[i * k + j] = (previous ? previous[i * k + j] : 0.0) + s;
        }
    }
  }
  datamunge_stats_VarMatrices_clear(&phi);
  return status;
}

datamunge_status datamunge_stats_forecast_var(const datamunge_stats_VarModelView* model, size_t horizon,
    datamunge_stats_VarForecast* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_var: missing output");
  *out = (datamunge_stats_VarForecast){0};
  if (!horizon) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_var: horizon must be positive");
  if (!model) return bad_model("forecast_var");
  const size_t k = model->variables, d = deterministic_count(model->trend);
  if (!has_region(model->parameters, d, k) || !has_region(model->history, model->lags, k) ||
      !has_region(model->sigma, k, k) || !has_lags(model, model->lags))
    return bad_model("forecast_var");
  if (!fits(horizon, k)) return too_large();

  datamunge_stats_VarForecast result = {0};
  const datamunge_mat_f64 mean = zero_matrix(horizon, k);
  result.mean = datamunge_mat_f64_const(mean);
  datamunge_status status = mean.data ? zero_sequence(horizon, k, &result.covariance) : no_memory();
  if (status == DATAMUNGE_OK) status = forecast(model, horizon, mean, &result.covariance);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_stats_VarForecast_clear(&result);
  return status;
}

/** @brief Computes an owning lower Cholesky factor with operation-specific diagnostics.
 *  @param matrix Borrowed square matrix.
 *  @param caller Operation requesting the factor.
 *  @param kind Matrix name for a positive-definiteness error.
 *  @param lower Receives owned factor storage, including partial allocation on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or a storage error.
 */
static datamunge_status factor(datamunge_cmat_f64 matrix, const char* caller, const char* kind,
    datamunge_mat_f64* lower) {
  if (!fits(matrix.rows, matrix.rows)) return too_large();
  if (!has_region(matrix, matrix.rows, matrix.cols)) return bad_model(caller);
  *lower = zero_matrix(matrix.rows, matrix.rows);
  if (!lower->data) return no_memory();
  int positive;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(matrix, *lower, &positive));
  return positive ? DATAMUNGE_OK
      : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %s is not positive definite", caller, kind);
}

/** @brief Right-multiplies each response matrix by its lower-triangular shock factor.
 *  @param responses Sequence whose entries are updated in place.
 *  @param shock Borrowed lower factor, or an empty view for no transform.
 *  @param work Square workspace in response dimensions.
 */
static void apply_shock(const datamunge_stats_VarMatrices* responses, datamunge_cmat_f64 shock, double* work) {
  const size_t k = responses->order;
  if (!shock.rows) return;
  for (size_t h = 0; h < responses->count; ++h) {
    double* m = slice(responses, h);
    memset(work, 0, k * k * sizeof(double));
    for (size_t i = 0; i < k; ++i)
      for (size_t r = 0; r < k; ++r)
        for (size_t j = 0; j <= r; ++j)
          work[i * k + j] += m[i * k + r] * datamunge_cmat_f64_get(shock, r, j);
    memcpy(m, work, k * k * sizeof(double));
  }
}

/** @brief Computes baseline responses and optionally applies an orthogonal shock factor.
 *  @param model Borrowed lag matrices.
 *  @param shock Lower factor or an empty view for reduced-form shocks.
 *  @param count Number of matrices including the impact response.
 *  @param out Receives owning response storage.
 *  @return DATAMUNGE_OK or a storage error.
 */
static datamunge_status point_responses(const datamunge_stats_VarModelView* model, datamunge_cmat_f64 shock,
    size_t count, datamunge_stats_VarMatrices* out) {
  const size_t k = model->variables;
  DATAMUNGE_TRY(zero_sequence(count, k, out));
  moving_average(model->lag_matrices, model->lag_count, true, out);
  if (shock.rows) {
    double* work = datamunge_alloc(k * k * sizeof(double));
    if (!work) return no_memory();
    apply_shock(out, shock, work);
    datamunge_free(work);
  }
  return DATAMUNGE_OK;
}

/** @brief Produces one simulated lag sequence conditional on the fitted innovation covariance.
 *  @param model Borrowed fitted parameters and model dimensions.
 *  @param design Lower Cholesky factor of the inverse design matrix.
 *  @param sigma Lower Cholesky factor of the innovation covariance.
 *  @param rng Seeded coefficient-draw stream.
 *  @param normals Scratch regressors-by-variables Gaussian entries.
 *  @param left Scratch for the design factor times the Gaussian entries.
 *  @param lags Output simulated lag matrices in contiguous storage.
 *  @return DATAMUNGE_OK or a sampling error.
 */
static datamunge_status simulate_lags(const datamunge_stats_VarModelView* model, datamunge_cmat_f64 design,
    datamunge_cmat_f64 sigma, datamunge_random_Source* rng, double* normals, double* left,
    datamunge_stats_VarMatrices* lags) {
  const size_t m = model->parameters.rows, k = model->variables, d = deterministic_count(model->trend);
  for (size_t a = 0; a < m * k; ++a) DATAMUNGE_TRY(datamunge_random_normal(rng, normals + a));
  for (size_t a = 0; a < m; ++a)
    for (size_t j = 0; j < k; ++j) {
      double sum = 0;
      for (size_t c = 0; c <= a; ++c) sum += datamunge_cmat_f64_get(design, a, c) * normals[c * k + j];
      left[a * k + j] = sum;
    }
  for (size_t l = 0; l < lags->count; ++l) {
    double* a = slice(lags, l);
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) {
        const size_t row = d + l * k + j;
        double sum = datamunge_cmat_f64_get(model->parameters, row, i);
        for (size_t q = 0; q <= i; ++q)
          sum += left[row * k + q] * datamunge_cmat_f64_get(sigma, i, q);
        a[i * k + j] = sum;
      }
  }
  return DATAMUNGE_OK;
}

/** @brief Partitions draws to find the requested order statistic without sorting the sample.
 *  @param values Mutable sample.
 *  @param count Nonzero sample size.
 *  @param rank Zero-based order statistic.
 *  @return Value at rank in ascending order.
 */
static double ranked(double* values, size_t count, size_t rank) {
  ptrdiff_t low = 0, high = (ptrdiff_t)count - 1, at = (ptrdiff_t)rank;
  while (low < high) {
    const double pivot = values[low + (high - low) / 2];
    ptrdiff_t i = low, j = high;
    while (i <= j) {
      while (values[i] < pivot) ++i;
      while (pivot < values[j]) --j;
      if (i <= j) {
        const double x = values[i];
        values[i++] = values[j];
        values[j--] = x;
      }
    }
    if (at <= j) high = j;
    else if (at >= i) low = i;
    else break;
  }
  return values[rank];
}

/** @brief Linearly interpolates a quantile from adjacent order statistics.
 *  @param draws Simulation sample, reordered in place.
 *  @param count Positive sample size.
 *  @param probability Quantile level in [0, 1].
 *  @return Linearly interpolated sample quantile.
 */
static double quantile(double* draws, size_t count, double probability) {
  const double position = probability * (double)(count - 1);
  const size_t lo = (size_t)floor(position), hi = lo + 1 < count ? lo + 1 : lo;
  const double lower = ranked(draws, count, lo);
  const double upper = hi == lo ? lower : ranked(draws + lo + 1, count - lo - 1, 0);
  return lower + (position - (double)lo) * (upper - lower);
}

/** @brief Allocates simulation storage and computes pointwise empirical bands.
 *  @param model Borrowed model, including coefficients and inverse design.
 *  @param sigma Lower Cholesky factor of the innovation covariance.
 *  @param shock Orthogonalization factor or empty view.
 *  @param options Band coverage, seed and positive draw count.
 *  @param out Existing responses and destination band arrays.
 *  @return DATAMUNGE_OK, a storage error or a factorization or sampling error.
 */
static datamunge_status simulate_bands(const datamunge_stats_VarModelView* model, datamunge_cmat_f64 sigma,
    datamunge_cmat_f64 shock, datamunge_stats_VarIrfOptions options, datamunge_stats_VarImpulseResponse* out) {
  const size_t k = model->variables, p = model->lags, m = model->parameters.rows;
  const size_t count = out->responses.count, cells = count * k * k;
  const size_t d = deterministic_count(model->trend);
  if ((k && p > (SIZE_MAX - d) / k) || p > (size_t)PTRDIFF_MAX / sizeof(datamunge_cmat_f64) ||
      !fits(m, k) || !fits(cells, options.draws))
    return too_large();
  if ((k && (m < d + p * k || !has_region(model->parameters, m, k))) ||
      !has_region(model->design_inverse, m, m) || !has_region(sigma, k, k))
    return bad_model("var_impulse_response");

  datamunge_mat_f64 design = {0};
  datamunge_status status = factor(model->design_inverse, "var_impulse_response", "design inverse", &design);
  double* normals = NULL;
  double* left = NULL;
  double* simulated = NULL;
  double* work = NULL;
  datamunge_cmat_f64* lag_views = NULL;
  datamunge_stats_VarMatrices lags = {0}, responses = {0};
  if (status != DATAMUNGE_OK) goto done;
  status = zero_sequence(p, k, &lags);
  if (status != DATAMUNGE_OK) goto done;
  status = zero_sequence(count, k, &responses);
  if (status != DATAMUNGE_OK) goto done;
  normals = datamunge_alloc(m * k * sizeof(double));
  left = datamunge_alloc(m * k * sizeof(double));
  work = datamunge_alloc(k * k * sizeof(double));
  simulated = datamunge_alloc(cells * options.draws * sizeof(double));
  lag_views = datamunge_alloc(p * sizeof(*lag_views));
  if (!normals || !left || !work || !simulated || !lag_views) {
    status = no_memory();
    goto done;
  }
  for (size_t l = 0; l < p; ++l) lag_views[l] = datamunge_cmat_f64_of(slice(&lags, l), k, k);

  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, options.seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  for (size_t draw = 0; draw < options.draws; ++draw) {
    status = simulate_lags(model, datamunge_mat_f64_const(design), sigma, &rng, normals, left, &lags);
    if (status != DATAMUNGE_OK) goto done;
    moving_average(lag_views, p, true, &responses);
    apply_shock(&responses, shock, work);
    for (size_t i = 0; i < cells; ++i) simulated[i * options.draws + draw] = responses.data[i];
  }
  status = zero_sequence(count, k, &out->lower);
  if (status != DATAMUNGE_OK) goto done;
  status = zero_sequence(count, k, &out->upper);
  if (status != DATAMUNGE_OK) goto done;
  const double tail = (1 - options.coverage) / 2;
  for (size_t i = 0; i < cells; ++i) {
    double* samples = simulated + i * options.draws;
    out->lower.data[i] = quantile(samples, options.draws, tail);
    out->upper.data[i] = quantile(samples, options.draws, 1 - tail);
  }
done:
  datamunge_free(lag_views);
  datamunge_free(simulated);
  datamunge_free(work);
  datamunge_free(left);
  datamunge_free(normals);
  datamunge_stats_VarMatrices_clear(&responses);
  datamunge_stats_VarMatrices_clear(&lags);
  datamunge_free(design.data);
  return status;
}

datamunge_status datamunge_stats_var_impulse_response(const datamunge_stats_VarModelView* model, size_t horizon,
    datamunge_stats_VarIrfOptions options, datamunge_stats_VarImpulseResponse* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "var_impulse_response: missing output");
  *out = (datamunge_stats_VarImpulseResponse){0};
  if (!horizon) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "var_impulse_response: horizon must be positive");
  if (!(options.coverage > 0 && options.coverage < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "var_impulse_response: coverage must be in (0, 1)");
  if (horizon == SIZE_MAX) return too_large();
  if (!model || !has_lags(model, model->lag_count)) return bad_model("var_impulse_response");
  datamunge_mat_f64 lower = {0};
  datamunge_stats_VarImpulseResponse result = {0};
  result.coverage = options.coverage;
  result.orthogonalized = options.orthogonalized;
  datamunge_status status = factor(model->sigma, "var_impulse_response", "residual covariance", &lower);
  const datamunge_cmat_f64 sigma = datamunge_mat_f64_const(lower);
  const datamunge_cmat_f64 shock = options.orthogonalized ? sigma : (datamunge_cmat_f64){0};
  if (status == DATAMUNGE_OK) {
    if (shock.rows && !has_region(shock, model->variables, model->variables))
      status = bad_model("var_impulse_response");
    else
      status = point_responses(model, shock, horizon + 1, &result.responses);
  }
  if (status == DATAMUNGE_OK && options.draws) status = simulate_bands(model, sigma, shock, options, &result);
  datamunge_free(lower.data);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_stats_VarImpulseResponse_clear(&result);
  return status;
}

datamunge_status datamunge_stats_var_variance_decomposition(const datamunge_stats_VarModelView* model, size_t horizon,
    datamunge_stats_VarMatrices* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "var_variance_decomposition: missing output");
  *out = (datamunge_stats_VarMatrices){0};
  if (!horizon) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "var_variance_decomposition: horizon must be positive");
  if (!model || !has_lags(model, model->lag_count)) return bad_model("var_variance_decomposition");
  const size_t k = model->variables;
  if (!sequence_fits(horizon, k)) return too_large();
  datamunge_mat_f64 lower = {0};
  datamunge_status status = factor(model->sigma, "var_variance_decomposition", "residual covariance", &lower);
  datamunge_stats_VarMatrices responses = {0};
  if (status == DATAMUNGE_OK) {
    const datamunge_cmat_f64 shock = datamunge_mat_f64_const(lower);
    if (shock.rows && !has_region(shock, k, k))
      status = bad_model("var_variance_decomposition");
    else
      status = point_responses(model, shock, horizon, &responses);
  }
  if (status == DATAMUNGE_OK) {
    datamunge_mat_f64 cumulative = zero_matrix(k, k);
    if (!cumulative.data) {
      status = no_memory();
    } else {
      for (size_t h = 0; h < horizon; ++h) {
        double* response = slice(&responses, h);
        for (size_t i = 0; i < k; ++i) {
          double total = 0;
          for (size_t j = 0; j < k; ++j) {
            const size_t idx = i * k + j;
            cumulative.data[idx] += response[idx] * response[idx];
            total += cumulative.data[idx];
          }
          for (size_t j = 0; j < k; ++j)
            response[i * k + j] = cumulative.data[i * k + j] / total;
        }
      }
      *out = responses;
    }
    datamunge_free(cumulative.data);
  }
  datamunge_free(lower.data);
  if (status != DATAMUNGE_OK) datamunge_stats_VarMatrices_clear(&responses);
  return status;
}
