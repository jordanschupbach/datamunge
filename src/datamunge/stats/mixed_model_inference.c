/** @file mixed_model_inference.c
 *  @brief REML information, contrast moments and the Kenward-Roger covariance adjustment (see
 *         mixed_model_inference.h). */
#include <datamunge/stats/mixed_model_inference.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief A row-major long double working matrix. */
typedef struct Mat {
  long double* a; /**< Elements. */
  size_t r, c;    /**< Shape. */
} Mat;

/** @brief Every working allocation, released together. */
typedef struct Pool {
  void** items;  /**< Allocations. */
  size_t count;  /**< In use. */
  size_t cap;    /**< Capacity. */
} Pool;

/** @brief The out-of-memory error. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "mixed-model inference: out of memory");
}

/** @brief Zeroed allocation of @p bytes owned by @p pool (NULL when out of memory). */
static void* pool_alloc(Pool* pool, size_t count, size_t size) {
  void* p;
  if (pool->count == pool->cap) {
    const size_t next = pool->cap ? pool->cap * 2 : 64;
    void** grown = (void**)datamunge_realloc(pool->items, next * sizeof *grown);
    if (!grown) return NULL;
    pool->items = grown;
    pool->cap = next;
  }
  p = datamunge_calloc(count ? count : 1, size);
  if (p) pool->items[pool->count++] = p;
  return p;
}

/** @brief Releases everything in @p pool. */
static void pool_free(Pool* pool) {
  for (size_t i = 0; i < pool->count; ++i) datamunge_free(pool->items[i]);
  datamunge_free(pool->items);
}

/** @brief A zero r x c matrix (a == NULL when out of memory). */
static Mat mat_new(Pool* pool, size_t r, size_t c) {
  Mat m;
  m.r = r;
  m.c = c;
  m.a = (long double*)pool_alloc(pool, r * c, sizeof(long double));
  return m;
}

/** @brief Read-only view. */
static datamunge_cmat_ld cv(Mat m) { return datamunge_cmat_ld_of(m.a, m.r, m.c); }
/** @brief Mutable view. */
static datamunge_mat_ld mv(Mat m) { return datamunge_mat_ld_of(m.a, m.r, m.c); }

/** @brief out = x y (DenseMatrix::operator*). */
static datamunge_status mul(Pool* pool, Mat x, Mat y, Mat* out) {
  *out = mat_new(pool, x.r, y.c);
  if (!out->a) return no_memory();
  return datamunge_linalg_dense_matmul_ld(cv(x), cv(y), mv(*out));
}

/** @brief out = x^T. */
static datamunge_status transpose(Pool* pool, Mat x, Mat* out) {
  *out = mat_new(pool, x.c, x.r);
  if (!out->a) return no_memory();
  return datamunge_linalg_dense_transpose_ld(cv(x), mv(*out));
}

/** @brief y = x v (DenseMatrix::operator*(vector)); y has x.r elements. */
static datamunge_status matvec(Pool* pool, Mat x, const long double* v, long double** y) {
  *y = (long double*)pool_alloc(pool, x.r, sizeof(long double));
  if (!*y) return no_memory();
  return datamunge_linalg_dense_matvec_ld(cv(x), datamunge_cvec_ld_of(v, x.c), datamunge_vec_ld_of(*y, x.r));
}

/** @brief An n x n identity. */
static datamunge_status identity(Pool* pool, size_t n, Mat* out) {
  *out = mat_new(pool, n, n);
  if (!out->a) return no_memory();
  return datamunge_linalg_dense_set_identity_ld(mv(*out));
}

/** @brief Converts a finite statistic, detecting overflow. */
static datamunge_status output(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "mixed-model inference: result exceeds finite reporting range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

/** @brief Inner product in working precision (std::inner_product from 0.0L). */
static long double dot(const long double* x, const long double* y, size_t n) {
  long double result = 0.0L;
  for (size_t i = 0; i < n; ++i) result = result + x[i] * y[i];
  return result;
}

/** @brief Trace of a square matrix. */
static long double trace(Mat x) {
  long double result = 0;
  for (size_t i = 0; i < x.r; ++i) result += x.a[i * x.c + i];
  return result;
}

/** @brief trace(x y) without storing the product. */
static long double trace_product(Mat x, Mat y) {
  long double result = 0;
  for (size_t i = 0; i < x.r; ++i)
    for (size_t j = 0; j < x.c; ++j) result += x.a[i * x.c + j] * y.a[j * y.c + i];
  return result;
}

/** @brief Inverts positive information after equilibration to its diagonal. */
static datamunge_status inverse_spd(Pool* pool, Mat a, Mat* out) {
  const size_t d = a.r;
  long double* scale = (long double*)pool_alloc(pool, d, sizeof(long double));
  Mat corr = mat_new(pool, d, d), L = mat_new(pool, d, d), I, result;
  int ok = 0;
  if (!scale || !corr.a || !L.a) return no_memory();
  for (size_t i = 0; i < d; ++i) {
    const long double aii = a.a[i * d + i];
    if (!(aii > 0) || !isfinite(aii))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mixed-model inference: information has an invalid diagonal");
    scale[i] = sqrtl(aii);
    corr.a[i * d + i] = 1;
    for (size_t j = 0; j < i; ++j) {
      const long double entry = .5L * (a.a[i * d + j] + a.a[j * d + i]) / scale[i] / scale[j];
      if (!isfinite(entry))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mixed-model inference: nonfinite scaled information");
      corr.a[i * d + j] = entry;
    }
  }
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(cv(corr), mv(L), &ok));
  if (!ok)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "mixed-model inference: covariance or information is singular or indefinite");
  for (size_t j = 0; j < d; ++j)
    if (!(L.a[j * d + j] > 16 * sqrtl(LDBL_EPSILON)))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mixed-model inference: covariance or information is ill-conditioned");
  DATAMUNGE_TRY(identity(pool, d, &I));
  result = mat_new(pool, d, d);
  if (!result.a) return no_memory();
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_matrix_ld(cv(L), ok, cv(I), mv(result)));
  for (size_t i = 0; i < d; ++i)
    for (size_t j = 0; j <= i; ++j)
      result.a[i * d + j] = result.a[j * d + i] = result.a[i * d + j] / scale[i] / scale[j];
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Covariance of the active variance parameters from (observed or expected) REML information. */
static datamunge_status variance_covariance(Pool* pool, const Mat* kernels, size_t count, Mat projector,
                                            const double* response, long double sigma2, int observed, Mat* out) {
  Mat* products = (Mat*)pool_alloc(pool, count, sizeof(Mat));
  long double **error_parts = NULL, **projected = NULL, *error = NULL;
  Mat information;
  const size_t n = projector.r;
  if (!products) return no_memory();
  if (observed) {
    long double* raw = (long double*)pool_alloc(pool, n, sizeof(long double));
    const long double scale = sqrtl(sigma2);
    error_parts = (long double**)pool_alloc(pool, count, sizeof(long double*));
    projected = (long double**)pool_alloc(pool, count, sizeof(long double*));
    if (!raw || !error_parts || !projected) return no_memory();
    for (size_t i = 0; i < n; ++i) raw[i] = response[i];
    for (size_t i = 0; i < n; ++i) raw[i] /= scale;
    DATAMUNGE_TRY(matvec(pool, projector, raw, &error));
  }
  for (size_t k = 0; k < count; ++k) {
    DATAMUNGE_TRY(mul(pool, projector, kernels[k], &products[k]));
    if (observed) {
      DATAMUNGE_TRY(matvec(pool, kernels[k], error, &error_parts[k]));
      DATAMUNGE_TRY(matvec(pool, projector, error_parts[k], &projected[k]));
    }
  }
  information = mat_new(pool, count, count);
  if (!information.a) return no_memory();
  for (size_t i = 0; i < count; ++i)
    for (size_t j = 0; j <= i; ++j) {
      const long double expected = .5L * trace_product(products[i], products[j]);
      information.a[i * count + j] = information.a[j * count + i] =
          observed ? dot(error_parts[i], projected[j], n) - expected : expected;
    }
  return inverse_spd(pool, information, out);
}

/** @brief std::midpoint for long double, implemented from the reference algorithm of P0811R3
 *         ("Well-behaved interpolation for numbers and pointers"). */
static long double midpoint_ld(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  if (fabsl(a) <= hi && fabsl(b) <= hi) return (a + b) / 2;
  if (fabsl(a) < lo) return a + b / 2;
  if (fabsl(b) < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Matches the moments of the independent eigen-contrast t statistics. */
static datamunge_status satterthwaite(Pool* pool, Mat covariance, const Mat* derivative, size_t count, Mat variance,
                                      long double* out) {
  const size_t q = covariance.r;
  long double* values = (long double*)pool_alloc(pool, q, sizeof(long double));
  long double* indices = (long double*)pool_alloc(pool, q, sizeof(long double));
  long double* direction = (long double*)pool_alloc(pool, q, sizeof(long double));
  long double* gradient = (long double*)pool_alloc(pool, count, sizeof(long double));
  Mat vectors = mat_new(pool, q, q);
  long double lo, hi, excess = 0;
  if (!values || !indices || !direction || !gradient || !vectors.a) return no_memory();
  DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_ld(cv(covariance), values, mv(vectors)));
  for (size_t j = 0; j < q; ++j) {
    const long double value = values[j];
    long double relative_variance;
    long double* projected_variance = NULL;
    if (!(value > 0))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mixed-model inference: nonpositive eigen-contrast variance");
    for (size_t i = 0; i < q; ++i) direction[i] = vectors.a[i * q + j];
    for (size_t k = 0; k < count; ++k) {
      long double* gd = NULL;
      DATAMUNGE_TRY(matvec(pool, derivative[k], direction, &gd));
      gradient[k] = dot(direction, gd, q) / value;
    }
    DATAMUNGE_TRY(matvec(pool, variance, gradient, &projected_variance));
    relative_variance = dot(gradient, projected_variance, count);
    if (!(relative_variance >= 0) || !isfinite(relative_variance))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mixed-model inference: invalid contrast variance uncertainty");
    indices[j] = relative_variance == 0 ? (long double)INFINITY : 2 / relative_variance;
  }
  if (q == 1) {
    *out = indices[0];
    return DATAMUNGE_OK;
  }
  lo = hi = indices[0];
  for (size_t j = 1; j < q; ++j) {
    if (indices[j] < lo) lo = indices[j];
    if (!(indices[j] < hi)) hi = indices[j];
  }
  if (lo == hi) {
    *out = lo;
    return DATAMUNGE_OK;
  }
  if (hi - lo < 1e-8L) {
    *out = midpoint_ld(lo, hi);
    return DATAMUNGE_OK;
  }
  if (lo <= 2) {
    *out = 2;
    return DATAMUNGE_OK;
  }
  for (size_t j = 0; j < q; ++j) excess += 2 / (indices[j] - 2);
  *out = 2 + 2 * q / excess;
  return DATAMUNGE_OK;
}

/** @brief Kenward-Roger denominator degrees of freedom and F scale. */
static datamunge_status kenward_roger(Pool* pool, Mat covariance, const Mat* derivative, size_t count, Mat variance,
                                      long double* df_out, long double* scale_out) {
  Mat inverse;
  Mat* transformed = (Mat*)pool_alloc(pool, count, sizeof(Mat));
  long double* traces = (long double*)pool_alloc(pool, count, sizeof(long double));
  long double *vt = NULL, a1, a2 = 0;
  if (!transformed || !traces) return no_memory();
  DATAMUNGE_TRY(inverse_spd(pool, covariance, &inverse));
  for (size_t k = 0; k < count; ++k) {
    DATAMUNGE_TRY(mul(pool, inverse, derivative[k], &transformed[k]));
    traces[k] = trace(transformed[k]);
  }
  DATAMUNGE_TRY(matvec(pool, variance, traces, &vt));
  a1 = dot(traces, vt, count);
  for (size_t i = 0; i < count; ++i)
    for (size_t j = 0; j < count; ++j)
      a2 += variance.a[i * variance.c + j] * trace_product(transformed[i], transformed[j]);
  if (!(a1 >= 0) || !(a2 >= 0) || !isfinite(a1) || !isfinite(a2))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mixed-model inference: invalid Kenward\xe2\x80\x93Roger moment");
  if (a2 == 0) {
    *df_out = (long double)INFINITY;
    *scale_out = 1;
    return DATAMUNGE_OK;
  }
  if (covariance.r == 1) {
    *df_out = 2 / a2;
    *scale_out = 1;
    return DATAMUNGE_OK;
  }
  {
    const long double q = (long double)covariance.r;
    const long double b = (a1 + 6 * a2) / (2 * q);
    const long double g = ((q + 1) * a1 - (q + 4) * a2) / ((q + 2) * a2);
    const long double common = 3 * q + 2 * (1 - g);
    const long double c1 = g / common, c2 = (q - g) / common, c3 = (q + 2 - g) / common;
    const long double v0 = 1 + c1 * b, v1 = 1 - c2 * b, v2 = 1 - c3 * b;
    const long double inverse_mean = 1 - a2 / q;
    const long double denominator = v1 * v1 * v2;
    const long double rho_remainder = (inverse_mean * inverse_mean * v0 - denominator) / denominator;
    const long double df = 4 + (q + 2) / rho_remainder;
    const long double scale = inverse_mean / (1 - 2 / df);
    if (!(df > 0) || !(scale > 0) || !isfinite(scale))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                             "mixed-model inference: Kenward\xe2\x80\x93Roger F moments are undefined");
    *df_out = df;
    *scale_out = scale;
  }
  return DATAMUNGE_OK;
}

/** @brief F survival function (chi-squared limit for infinite or huge denominators). */
static datamunge_status f_upper(long double statistic, size_t numerator, long double denominator, double* out) {
  if (!isfinite(denominator) || denominator > 1e10L) {
    *out = datamunge_random_gamma_probability(.5L * numerator * statistic, .5 * numerator, 0);
    return DATAMUNGE_OK;
  }
  return datamunge_random_beta_cdf((double)(1 / (1 + numerator * statistic / denominator)), (double)(.5L * denominator),
                                   .5 * numerator, out);
}

datamunge_stats_MixedModelFitView datamunge_stats_MixedModelFitView_of(const datamunge_stats_VarianceComponentsFit* fit) {
  datamunge_stats_MixedModelFitView v;
  v.coefficients = fit->coefficients;
  v.coefficient_count = fit->p;
  v.fitted_count = fit->n;
  v.variances = fit->variances;
  v.variance_count = fit->blocks;
  v.effect_sizes = fit->effect_counts;
  v.effect_count = fit->blocks;
  v.residual_variance = fit->residual_variance;
  v.status = (int)fit->status;
  v.reml = fit->reml;
  return v;
}

void datamunge_stats_MixedModelContrastTest_free(datamunge_stats_MixedModelContrastTest* test) {
  if (!test) return;
  datamunge_free(test->covariance);
  memset(test, 0, sizeof *test);
}

/** @brief Whether every element of @p m is finite. */
static int all_finite(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(m, i, j))) return 0;
  return 1;
}

/** @brief The body of datamunge_stats_mixed_model_contrast_test() (allocations in @p pool). */
static datamunge_status contrast_test(Pool* pool, const datamunge_stats_MixedModelFitView* fit,
                                      datamunge_cmat_f64 design, const double* response, size_t response_size,
                                      const datamunge_cmat_f64* random_designs, size_t random_count,
                                      datamunge_cmat_f64 contrast, int method, const double* null_value,
                                      size_t null_count, datamunge_stats_MixedModelContrastTest* out) {
  const size_t n = design.rows, p = design.cols, q = contrast.rows;
  const int adjusted = method == DATAMUNGE_STATS_MIXED_MODEL_DF_KENWARD_ROGER;
  Mat x, l, shape, precision, precision_x, covariance, xt, xtpx, lc, lt, lcl, inverse_contrast;
  Mat* kernels;
  size_t kernel_count = 0;
  long double *delta, *id = NULL, sigma2, degrees, scale = 1, statistic;
  double* result_cov;
  {
    int ok = !(n <= p || p == 0 || response_size != n || q == 0 || q > p || contrast.cols != p ||
               (null_count != 0 && null_count != q) || (!adjusted && method != DATAMUNGE_STATS_MIXED_MODEL_DF_SATTERTHWAITE) ||
               !fit->reml ||
               (fit->status != DATAMUNGE_STATS_VARIANCE_COMPONENTS_CONVERGED &&
                fit->status != DATAMUNGE_STATS_VARIANCE_COMPONENTS_BOUNDARY) ||
               fit->coefficient_count != p || fit->fitted_count != n || fit->variance_count != random_count ||
               fit->effect_count != random_count || !isfinite(fit->residual_variance) || !(fit->residual_variance > 0));
    for (size_t j = 0; ok && j < p; ++j) ok = isfinite(fit->coefficients[j]);
    if (ok) ok = all_finite(design) && all_finite(contrast);
    for (size_t i = 0; ok && i < n; ++i) ok = isfinite(response[i]);
    for (size_t i = 0; ok && i < null_count; ++i) ok = isfinite(null_value[i]);
    if (!ok)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "mixed-model inference: invalid training data, contrast, or REML fit");
  }
  {
    /* std::vector<long double>::max_size(): PTRDIFF_MAX / sizeof(long double). */
    const size_t capacity = (size_t)PTRDIFF_MAX / sizeof(long double), components = fit->variance_count + 1;
    if (n > capacity / n || components > capacity / components)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR,
                             "mixed-model inference: dense working matrices exceed storage capacity");
  }

  x = mat_new(pool, n, p);
  l = mat_new(pool, q, p);
  delta = (long double*)pool_alloc(pool, q, sizeof(long double));
  if (!x.a || !l.a || !delta) return no_memory();
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) x.a[i * p + j] = datamunge_cmat_f64_get(design, i, j);
  for (size_t i = 0; i < q; ++i) {
    long double s = 0;
    for (size_t j = 0; j < p; ++j) {
      const long double v = fabsl((long double)datamunge_cmat_f64_get(contrast, i, j));
      s = s < v ? v : s; /* std::max(scale, v) */
    }
    if (s == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mixed-model inference: zero contrast row");
    delta[i] = null_count == 0 ? 0 : -null_value[i] / s;
    for (size_t j = 0; j < p; ++j) {
      l.a[i * p + j] = datamunge_cmat_f64_get(contrast, i, j) / s;
      delta[i] += l.a[i * p + j] * fit->coefficients[j];
    }
  }
  {
    const size_t k = q < p ? q : p;
    Mat U = mat_new(pool, q, k), V = mat_new(pool, p, k);
    long double* s = (long double*)pool_alloc(pool, k, sizeof(long double));
    datamunge_linalg_SVDInfo info;
    if (!U.a || !V.a || !s) return no_memory();
    DATAMUNGE_TRY(datamunge_linalg_svd_ld(cv(l), 0, 60, mv(U), s, mv(V), &info));
    if (!info.converged || datamunge_linalg_SVDDecomposition_rank_ld(s, k, q, p, -1) != q)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mixed-model inference: contrast rows must be independent");
  }

  sigma2 = fit->residual_variance;
  kernels = (Mat*)pool_alloc(pool, random_count + 1, sizeof(Mat));
  if (!kernels) return no_memory();
  DATAMUNGE_TRY(identity(pool, n, &shape));
  DATAMUNGE_TRY(identity(pool, n, &kernels[kernel_count]));
  ++kernel_count;
  for (size_t j = 0; j < random_count; ++j) {
    const datamunge_cmat_f64 z_design = random_designs[j];
    Mat z, zt, kernel, sum;
    long double zs;
    if (z_design.rows != n || z_design.cols == 0 || z_design.cols != fit->effect_sizes[j] ||
        !isfinite(fit->variances[j]) || fit->variances[j] < 0 || !all_finite(z_design))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "mixed-model inference: invalid random-effect design or variance");
    if (fit->variances[j] == 0) continue;
    z = mat_new(pool, n, z_design.cols);
    if (!z.a) return no_memory();
    zs = sqrtl(fit->variances[j] / sigma2);
    for (size_t i = 0; i < n; ++i)
      for (size_t c = 0; c < z.c; ++c) z.a[i * z.c + c] = zs * datamunge_cmat_f64_get(z_design, i, c);
    DATAMUNGE_TRY(transpose(pool, z, &zt));
    DATAMUNGE_TRY(mul(pool, z, zt, &kernel));
    kernels[kernel_count++] = kernel;
    sum = mat_new(pool, n, n);
    if (!sum.a) return no_memory();
    DATAMUNGE_TRY(datamunge_linalg_dense_add_ld(cv(shape), cv(kernel), mv(sum)));
    shape = sum;
  }

  DATAMUNGE_TRY(inverse_spd(pool, shape, &precision));
  DATAMUNGE_TRY(mul(pool, precision, x, &precision_x));
  DATAMUNGE_TRY(transpose(pool, x, &xt));
  DATAMUNGE_TRY(mul(pool, xt, precision_x, &xtpx));
  DATAMUNGE_TRY(inverse_spd(pool, xtpx, &covariance));
  degrees = (long double)(n - p);
  if (kernel_count > 1) {
    Mat pxc, pxt, pxcpxt, projector, weight, moment_contrast, transposed_contrast, mc_cov, contrast_covariance, mapped,
        mapped_t, mc_mapped_t;
    Mat* parts = (Mat*)pool_alloc(pool, kernel_count, sizeof(Mat));
    Mat* derivatives = (Mat*)pool_alloc(pool, kernel_count, sizeof(Mat));
    if (!parts || !derivatives) return no_memory();
    DATAMUNGE_TRY(mul(pool, precision_x, covariance, &pxc));
    DATAMUNGE_TRY(transpose(pool, precision_x, &pxt));
    DATAMUNGE_TRY(mul(pool, pxc, pxt, &pxcpxt));
    projector = mat_new(pool, n, n);
    if (!projector.a) return no_memory();
    DATAMUNGE_TRY(datamunge_linalg_dense_sub_ld(cv(precision), cv(pxcpxt), mv(projector)));
    DATAMUNGE_TRY(variance_covariance(pool, kernels, kernel_count, projector, response, sigma2, !adjusted, &weight));
    moment_contrast = l;
    if (!adjusted && q > 1) {
      /* The Satterthwaite eigenvectors use the supplied contrast coordinates: scale all rows
       * together, preserving those axes. */
      long double largest = 0;
      moment_contrast = mat_new(pool, q, p);
      if (!moment_contrast.a) return no_memory();
      for (size_t i = 0; i < q; ++i)
        for (size_t j = 0; j < p; ++j) {
          const long double v = fabsl((long double)datamunge_cmat_f64_get(contrast, i, j));
          largest = largest < v ? v : largest;
        }
      for (size_t i = 0; i < q; ++i)
        for (size_t j = 0; j < p; ++j) moment_contrast.a[i * p + j] = datamunge_cmat_f64_get(contrast, i, j) / largest;
    }
    DATAMUNGE_TRY(transpose(pool, moment_contrast, &transposed_contrast));
    DATAMUNGE_TRY(mul(pool, moment_contrast, covariance, &mc_cov));
    DATAMUNGE_TRY(mul(pool, mc_cov, transposed_contrast, &contrast_covariance));
    DATAMUNGE_TRY(mul(pool, precision_x, covariance, &mapped));
    DATAMUNGE_TRY(transpose(pool, mapped, &mapped_t));
    DATAMUNGE_TRY(mul(pool, moment_contrast, mapped_t, &mc_mapped_t));
    for (size_t k = 0; k < kernel_count; ++k) {
      Mat t1;
      DATAMUNGE_TRY(mul(pool, kernels[k], mapped, &parts[k]));
      DATAMUNGE_TRY(mul(pool, mc_mapped_t, parts[k], &t1));
      DATAMUNGE_TRY(mul(pool, t1, transposed_contrast, &derivatives[k]));
    }
    if (adjusted) {
      Mat* projected = (Mat*)pool_alloc(pool, kernel_count, sizeof(Mat));
      Mat corrected = mat_new(pool, p, p);
      if (!projected || !corrected.a) return no_memory();
      DATAMUNGE_TRY(kenward_roger(pool, contrast_covariance, derivatives, kernel_count, weight, &degrees, &scale));
      for (size_t k = 0; k < kernel_count; ++k) DATAMUNGE_TRY(mul(pool, projector, parts[k], &projected[k]));
      memcpy(corrected.a, covariance.a, p * p * sizeof(long double));
      for (size_t i = 0; i < kernel_count; ++i) {
        Mat part_t;
        DATAMUNGE_TRY(transpose(pool, parts[i], &part_t));
        for (size_t j = 0; j < kernel_count; ++j) {
          Mat term;
          DATAMUNGE_TRY(mul(pool, part_t, projected[j], &term));
          for (size_t k = 0; k < p * p; ++k) corrected.a[k] += 2 * weight.a[i * kernel_count + j] * term.a[k];
        }
      }
      covariance = corrected;
    } else {
      DATAMUNGE_TRY(satterthwaite(pool, contrast_covariance, derivatives, kernel_count, weight, &degrees));
    }
  }

  DATAMUNGE_TRY(mul(pool, l, covariance, &lc));
  DATAMUNGE_TRY(transpose(pool, l, &lt));
  DATAMUNGE_TRY(mul(pool, lc, lt, &lcl));
  DATAMUNGE_TRY(inverse_spd(pool, lcl, &inverse_contrast));
  DATAMUNGE_TRY(matvec(pool, inverse_contrast, delta, &id));
  statistic = dot(delta, id, q) * scale / sigma2 / q;
  if (!(statistic >= 0)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "mixed-model inference: invalid F statistic");
  result_cov = (double*)datamunge_calloc(p * p, sizeof(double));
  if (!result_cov) return no_memory();
  out->covariance = result_cov;
  out->p = p;
  out->numerator_df = q;
  DATAMUNGE_TRY(output(statistic, &out->statistic));
  if (isinf(degrees))
    out->denominator_df = INFINITY;
  else
    DATAMUNGE_TRY(output(degrees, &out->denominator_df));
  DATAMUNGE_TRY(output(scale, &out->scale));
  DATAMUNGE_TRY(f_upper(statistic, q, degrees, &out->p_value));
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j <= i; ++j) {
      double v = 0;
      DATAMUNGE_TRY(output(.5L * sigma2 * (covariance.a[i * p + j] + covariance.a[j * p + i]), &v));
      result_cov[i * p + j] = result_cov[j * p + i] = v;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_mixed_model_contrast_test(const datamunge_stats_MixedModelFitView* fit,
                                                           datamunge_cmat_f64 design, const double* response,
                                                           size_t response_size, const datamunge_cmat_f64* random_designs,
                                                           size_t random_count, datamunge_cmat_f64 contrast, int method,
                                                           const double* null_value, size_t null_count,
                                                           datamunge_stats_MixedModelContrastTest* out) {
  Pool pool = {NULL, 0, 0};
  datamunge_status st;
  memset(out, 0, sizeof *out);
  st = contrast_test(&pool, fit, design, response, response_size, random_designs, random_count, contrast, method,
                     null_value, null_count, out);
  pool_free(&pool);
  if (st != DATAMUNGE_OK) datamunge_stats_MixedModelContrastTest_free(out);
  return st;
}
