/** @file robust_regression.c
 *  @brief Iteratively reweighted least squares with Huber or bisquare weights. */
#include <datamunge/stats/robust_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define VAT(v, i) ((v).data[(ptrdiff_t)(i) * (v).stride])

static datamunge_status finite_result(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "robust_regression: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static int compare_ld(const void* a, const void* b) {
  const long double x = *(const long double*)a, y = *(const long double*)b;
  return x < y ? -1 : y < x ? 1 : 0;
}

/* libstdc++ std::midpoint for floating point. */
static long double midpointl_(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/* Normal-consistent median absolute residual about zero; work holds n values. */
static long double residual_scale(const long double* residuals, size_t n, long double* work) {
  for (size_t i = 0; i < n; ++i) work[i] = fabsl(residuals[i]);
  qsort(work, n, sizeof(long double), compare_ld);
  const size_t m = n / 2;
  const long double median = n % 2 ? work[m] : midpointl_(work[m - 1], work[m]);
  return median / 0.6744897501960817432L;
}

static long double robust_weight(long double absolute_residual, long double cutoff,
                                 datamunge_stats_RobustRegressionLoss loss) {
  if (absolute_residual == 0) return 1;
  if (loss == DATAMUNGE_STATS_ROBUST_LOSS_HUBER) {
    const long double r = cutoff / absolute_residual;
    return r < 1.0L ? r : 1.0L;
  }
  if (absolute_residual >= cutoff) return 0;
  const long double ratio = absolute_residual / cutoff;
  const long double distance = (1 - ratio) * (1 + ratio);
  return distance * distance;
}

static datamunge_status model_residuals(const long double* design, size_t n, size_t p, const long double* response,
                                        const long double* coefficients, long double* residuals) {
  for (size_t i = 0; i < n; ++i) {
    residuals[i] = response[i];
    long double magnitude = fabsl(response[i]);
    for (size_t j = 0; j < p; ++j) {
      residuals[i] = fmal(-design[i * p + j], coefficients[j], residuals[i]);
      magnitude += fabsl(design[i * p + j] * coefficients[j]);
    }
    if (!isfinite(residuals[i]) || !isfinite(magnitude))
      return datamunge_error(DATAMUNGE_OVERFLOW, "robust_regression: scaled prediction exceeds working range");
    if (fabsl(residuals[i]) <= 8 * LDBL_EPSILON * magnitude) residuals[i] = 0;
  }
  return DATAMUNGE_OK;
}

datamunge_stats_RobustRegressionOptions datamunge_stats_RobustRegressionOptions_default(void) {
  datamunge_stats_RobustRegressionOptions o;
  memset(&o, 0, sizeof o);
  o.loss = DATAMUNGE_STATS_ROBUST_LOSS_HUBER;
  o.max_iterations = 100;
  o.tolerance = 1e-8;
  return o;
}

void datamunge_stats_RobustRegressionResult_clear(datamunge_stats_RobustRegressionResult* r) {
  if (!r) return;
  datamunge_free(r->coefficients);
  datamunge_free(r->residuals);
  datamunge_free(r->weights);
  memset(r, 0, sizeof *r);
}

static int positive(double v) { return isfinite(v) && v > 0; }

/* SVD of an n x p long double matrix (n > p); returns converged and the rank. */
static datamunge_status svd_fit(const long double* a, size_t n, size_t p, long double* U, long double* s,
                                long double* V, int* converged, size_t* rank) {
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  DATAMUNGE_TRY(datamunge_linalg_svd_ld(datamunge_cmat_ld_of(a, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, p), s,
                                        datamunge_mat_ld_of(V, p, p), &info));
  *converged = info.converged != 0;
  *rank = datamunge_linalg_SVDDecomposition_rank_ld(s, p, n, p, -1.0L);
  return DATAMUNGE_OK;
}

static datamunge_status svd_solve(const long double* U, const long double* s, const long double* V, size_t n,
                                  size_t p, const long double* b, long double* x) {
  return datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, n, p), s, datamunge_cmat_ld_of(V, p, p),
                                                    -1.0L, datamunge_cvec_ld_of(b, n), datamunge_vec_ld_of(x, p));
}

datamunge_status datamunge_stats_robust_regression(datamunge_cmat_f64 design, datamunge_cvec_f64 response,
                                                   const datamunge_stats_RobustRegressionOptions* options,
                                                   datamunge_stats_RobustRegressionResult* result) {
  memset(result, 0, sizeof *result);
  const datamunge_stats_RobustRegressionOptions defaults = datamunge_stats_RobustRegressionOptions_default();
  const datamunge_stats_RobustRegressionOptions* o = options ? options : &defaults;
  const size_t n = design.rows, p = design.cols;
  int finite = 1;
  for (size_t i = 0; finite && i < response.size; ++i) finite = isfinite(VAT(response, i));
  for (size_t i = 0; finite && i < n; ++i)
    for (size_t j = 0; finite && j < p; ++j) finite = isfinite(AT(design, i, j));
  if (p == 0 || n <= p || response.size != n || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust_regression: invalid design or response");
  if (o->loss != DATAMUNGE_STATS_ROBUST_LOSS_HUBER && o->loss != DATAMUNGE_STATS_ROBUST_LOSS_TUKEY_BISQUARE)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust_regression: unrecognized loss");
  const double tuning = o->has_tuning_constant ? o->tuning_constant
                        : o->loss == DATAMUNGE_STATS_ROBUST_LOSS_HUBER ? 1.345
                                                                       : 4.685;
  int initial_ok = 1;
  for (size_t j = 0; j < o->initial_coefficients_size; ++j)
    if (!isfinite(o->initial_coefficients[j])) initial_ok = 0;
  if (!positive(tuning) || o->max_iterations == 0 || !positive(o->tolerance) ||
      (o->has_fixed_scale && !positive(o->fixed_scale)) ||
      (o->initial_coefficients_size != 0 && o->initial_coefficients_size != p) || !initial_ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust_regression: invalid fitting controls");

  datamunge_status st = DATAMUNGE_OK;
  long double* column_scale = (long double*)datamunge_calloc(p, sizeof(long double));
  long double* scaled = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* scaled_response = (long double*)datamunge_calloc(n, sizeof(long double));
  long double* weighted = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* weighted_response = (long double*)datamunge_calloc(n, sizeof(long double));
  long double* U = (long double*)datamunge_calloc(n * p, sizeof(long double));
  long double* s = (long double*)datamunge_calloc(p, sizeof(long double));
  long double* V = (long double*)datamunge_calloc(p * p, sizeof(long double));
  long double* coefficients = (long double*)datamunge_calloc(p, sizeof(long double));
  long double* residuals = (long double*)datamunge_calloc(n, sizeof(long double));
  long double* next = (long double*)datamunge_calloc(n, sizeof(long double));
  long double* work = (long double*)datamunge_calloc(n, sizeof(long double));
  if (!column_scale || !scaled || !scaled_response || !weighted || !weighted_response || !U || !s || !V ||
      !coefficients || !residuals || !next || !work) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "robust_regression: out of memory");
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      const long double a = fabsl((long double)AT(design, i, j));
      column_scale[j] = column_scale[j] < a ? a : column_scale[j];
    }
  for (size_t j = 0; j < p; ++j)
    if (column_scale[j] == 0.0L) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust_regression: design is rank deficient");
      goto done;
    }
  long double response_scale = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double a = fabsl((long double)VAT(response, i));
    response_scale = response_scale < a ? a : response_scale;
  }
  if (response_scale == 0) response_scale = 1;
  for (size_t i = 0; i < n; ++i) {
    scaled_response[i] = VAT(response, i) / response_scale;
    for (size_t j = 0; j < p; ++j) scaled[i * p + j] = AT(design, i, j) / column_scale[j];
  }
  {
    int converged = 0;
    size_t rank = 0;
    if ((st = svd_fit(scaled, n, p, U, s, V, &converged, &rank)) != DATAMUNGE_OK) goto done;
    if (!converged) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "robust_regression: initial design's SVD reached its sweep limit");
      goto done;
    }
    if (rank != p) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust_regression: design is rank deficient");
      goto done;
    }
    if ((st = svd_solve(U, s, V, n, p, scaled_response, coefficients)) != DATAMUNGE_OK) goto done;
  }
  if (o->initial_coefficients_size != 0)
    for (size_t j = 0; j < p; ++j) coefficients[j] = (o->initial_coefficients[j] / response_scale) * column_scale[j];
  if ((st = model_residuals(scaled, n, p, scaled_response, coefficients, residuals)) != DATAMUNGE_OK) goto done;

  result->status = DATAMUNGE_STATS_ROBUST_ITERATION_LIMIT;
  long double relative_change = 0;
  while (result->iterations < o->max_iterations) {
    const long double scale =
        o->has_fixed_scale ? o->fixed_scale / response_scale : residual_scale(residuals, n, work);
    if (scale == 0) break;
    const long double cutoff = scale * tuning;
    for (size_t i = 0; i < n; ++i) {
      const long double root_weight = sqrtl(robust_weight(fabsl(residuals[i]), cutoff, o->loss));
      weighted_response[i] = root_weight * scaled_response[i];
      for (size_t j = 0; j < p; ++j) weighted[i * p + j] = root_weight * scaled[i * p + j];
    }
    int converged = 0;
    size_t rank = 0;
    if ((st = svd_fit(weighted, n, p, U, s, V, &converged, &rank)) != DATAMUNGE_OK) goto done;
    if (!converged) {
      result->status = DATAMUNGE_STATS_ROBUST_LINEAR_SOLVE_LIMIT;
      break;
    }
    if (rank != p) {
      result->status = DATAMUNGE_STATS_ROBUST_RANK_DEFICIENT;
      break;
    }
    if ((st = svd_solve(U, s, V, n, p, weighted_response, coefficients)) != DATAMUNGE_OK) goto done;
    if ((st = model_residuals(scaled, n, p, scaled_response, coefficients, next)) != DATAMUNGE_OK) goto done;
    long double change = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double d = fabsl(next[i] - residuals[i]);
      change = change < d ? d : change;
    }
    relative_change = change / scale;
    long double* t = residuals;
    residuals = next;
    next = t;
    ++result->iterations;
    if (relative_change <= o->tolerance) {
      result->status = DATAMUNGE_STATS_ROBUST_CONVERGED;
      break;
    }
  }
  {
    const long double final_scale =
        o->has_fixed_scale ? o->fixed_scale / response_scale : residual_scale(residuals, n, work);
    if (final_scale == 0) result->status = DATAMUNGE_STATS_ROBUST_ZERO_SCALE;
    if ((st = finite_result(final_scale * response_scale, &result->scale)) != DATAMUNGE_OK) goto done;
    if ((st = finite_result(relative_change, &result->relative_change)) != DATAMUNGE_OK) goto done;
    result->coefficients = (double*)datamunge_calloc(p, sizeof(double));
    result->residuals = (double*)datamunge_calloc(n, sizeof(double));
    result->weights = (double*)datamunge_calloc(n, sizeof(double));
    if (!result->coefficients || !result->residuals || !result->weights) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "robust_regression: out of memory");
      goto done;
    }
    result->p = p;
    result->n = n;
    for (size_t j = 0; j < p; ++j)
      if ((st = finite_result(coefficients[j] * response_scale / column_scale[j], &result->coefficients[j])) !=
          DATAMUNGE_OK)
        goto done;
    for (size_t i = 0; i < n; ++i) {
      if ((st = finite_result(residuals[i] * response_scale, &result->residuals[i])) != DATAMUNGE_OK) goto done;
      result->weights[i] = (double)robust_weight(fabsl(residuals[i]), final_scale * tuning, o->loss);
    }
  }
done:
  datamunge_free(column_scale);
  datamunge_free(scaled);
  datamunge_free(scaled_response);
  datamunge_free(weighted);
  datamunge_free(weighted_response);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(coefficients);
  datamunge_free(residuals);
  datamunge_free(next);
  datamunge_free(work);
  if (st != DATAMUNGE_OK) datamunge_stats_RobustRegressionResult_clear(result);
  return st;
}
