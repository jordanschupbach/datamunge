/** @file response_surface.c
 *  @brief Central composite and Box-Behnken run construction, second-order fits and canonical
 *         analysis (see response_surface.h).
 */
#include <datamunge/stats/response_surface.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/least_squares.h>
#include <datamunge/stats/factorial_design.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Zero-filled rows x cols array, or NULL (also on size overflow). */
static double* zeros(size_t rows, size_t cols) {
  if (cols && rows > SIZE_MAX / sizeof(double) / cols) return NULL;
  const size_t count = rows * cols;
  double* p = (double*)datamunge_alloc((count ? count : 1) * sizeof(double));
  if (p)
    for (size_t i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

void datamunge_stats_CentralCompositeDesign_clear(datamunge_stats_CentralCompositeDesign* design) {
  if (!design) return;
  datamunge_free(design->runs);
  memset(design, 0, sizeof *design);
}

void datamunge_stats_QuadraticSurface_clear(datamunge_stats_QuadraticSurface* s) {
  if (!s) return;
  datamunge_free(s->coefficients);
  datamunge_free(s->linear);
  datamunge_free(s->quadratic);
  datamunge_free(s->stationary_point);
  datamunge_free(s->eigenvalues);
  datamunge_free(s->eigenvectors);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_stats_central_composite_design(size_t factors,
                                                          const datamunge_stats_CentralCompositeOptions* options,
                                                          datamunge_stats_CentralCompositeDesign* out) {
  memset(out, 0, sizeof *out);
  if (factors < 2 || factors > 20)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "central_composite_design: need 2 to 20 factors");
  datamunge_stats_TwoLevelDesign cube;
  memset(&cube, 0, sizeof cube);
  datamunge_status st = options->generator_count == 0
                            ? datamunge_stats_full_factorial_design(factors, &cube)
                            : datamunge_stats_fractional_factorial_design(factors, options->generators,
                                                                          options->generator_count, &cube);
  if (st != DATAMUNGE_OK) return st;
  double alpha = 0;
  switch (options->axial) {
    case DATAMUNGE_STATS_AXIAL_DISTANCE_ROTATABLE:
      alpha = pow((double)cube.run_count, .25);
      break;
    case DATAMUNGE_STATS_AXIAL_DISTANCE_FACE_CENTERED:
      alpha = 1;
      break;
    case DATAMUNGE_STATS_AXIAL_DISTANCE_SPHERICAL:
      alpha = sqrt((double)factors);
      break;
    case DATAMUNGE_STATS_AXIAL_DISTANCE_CUSTOM:
      if (!(options->alpha > 0) || !isfinite(options->alpha)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "central_composite_design: custom alpha must be positive and finite");
        goto done;
      }
      alpha = options->alpha;
      break;
    default:
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "central_composite_design: invalid axial distance");
      goto done;
  }
  {
    const size_t n = cube.run_count + options->factorial_center_points + 2 * factors + options->axial_center_points;
    double* runs = zeros(n, factors);
    if (!runs) {
      st = no_memory();
      goto done;
    }
    size_t row = 0;
    for (size_t r = 0; r < cube.run_count; ++r, ++row)
      for (size_t j = 0; j < factors; ++j) runs[row * factors + j] = cube.runs[r * cube.factor_count + j];
    row += options->factorial_center_points;
    for (size_t j = 0; j < factors; ++j) {
      runs[(row++) * factors + j] = -alpha;
      runs[(row++) * factors + j] = alpha;
    }
    out->runs = runs;
    out->run_count = n;
    out->factor_count = factors;
    out->alpha = alpha;
    out->factorial_runs = cube.run_count;
  }
done:
  datamunge_stats_TwoLevelDesign_clear(&cube);
  return st;
}

datamunge_status datamunge_stats_box_behnken_design(size_t factors, size_t center_points, double** runs,
                                                    size_t* rows) {
  *runs = NULL;
  *rows = 0;
  if (factors < 3 || factors > 20)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "box_behnken_design: need 3 to 20 factors");
  const size_t n = 2 * factors * (factors - 1) + center_points;
  double* r = zeros(n, factors);
  if (!r) return no_memory();
  size_t row = 0;
  for (size_t i = 0; i < factors; ++i)
    for (size_t j = i + 1; j < factors; ++j)
      for (int corner = 0; corner < 4; ++corner, ++row) {
        r[row * factors + i] = (corner & 1) ? 1.0 : -1.0;
        r[row * factors + j] = (corner & 2) ? 1.0 : -1.0;
      }
  *runs = r;
  *rows = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_predict_quadratic_surface(double intercept, const double* linear, size_t k,
                                                           datamunge_cmat_f64 quadratic, const double* x, size_t nx,
                                                           double* out) {
  if (nx != k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "predict_quadratic_surface: point has the wrong number of factors");
  if (quadratic.rows < k || quadratic.cols < k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "predict_quadratic_surface: quadratic matrix is smaller than the number of factors");
  double value = intercept;
  for (size_t i = 0; i < k; ++i) {
    value += linear[i] * x[i];
    for (size_t j = 0; j < k; ++j)
      value += x[i] * quadratic.data[(ptrdiff_t)i * quadratic.row_stride + (ptrdiff_t)j * quadratic.col_stride] * x[j];
  }
  *out = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_quadratic_surface(datamunge_cmat_f64 x, const double* y, size_t ny,
                                                       datamunge_stats_QuadraticSurface* out) {
  memset(out, 0, sizeof *out);
  const size_t n = x.rows, k = x.cols;
#define X(r, j) x.data[(ptrdiff_t)(r) * x.row_stride + (ptrdiff_t)(j) * x.col_stride]
  if (k < 1 || k > 20) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_quadratic_surface: need 1 to 20 factors");
  if (ny != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_quadratic_surface: y must have one value per run");
  for (size_t r = 0; r < n; ++r) {
    if (!isfinite(y[r])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_quadratic_surface: nonfinite response");
    for (size_t j = 0; j < k; ++j)
      if (!isfinite(X(r, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_quadratic_surface: nonfinite factor setting");
  }
  const size_t p = (k + 1) * (k + 2) / 2;
  if (n <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_quadratic_surface: need more runs than second-order coefficients");
  datamunge_status st = DATAMUNGE_OK;
  double* model = zeros(n, p);
  double* residuals = zeros(n, 1);
  out->factor_count = k;
  out->coefficient_count = p;
  out->coefficients = zeros(p, 1);
  out->linear = zeros(k, 1);
  out->quadratic = zeros(k, k);
  out->stationary_point = zeros(k, 1);
  out->eigenvalues = zeros(k, 1);
  out->eigenvectors = zeros(k, k);
  if (!model || !residuals || !out->coefficients || !out->linear || !out->quadratic || !out->stationary_point ||
      !out->eigenvalues || !out->eigenvectors) {
    st = no_memory();
    goto done;
  }
  for (size_t r = 0; r < n; ++r) {
    size_t c = 0;
    double* row = model + r * p;
    row[c++] = 1;
    for (size_t j = 0; j < k; ++j) row[c++] = X(r, j);
    for (size_t i = 0; i < k; ++i)
      for (size_t j = i + 1; j < k; ++j) row[c++] = X(r, i) * X(r, j);
    for (size_t j = 0; j < k; ++j) row[c++] = X(r, j) * X(r, j);
  }
#undef X
  {
    double residual_norm = 0;
    size_t rank = 0;
    if ((st = datamunge_linalg_least_squares_f64(datamunge_cmat_f64_of(model, n, p), datamunge_cvec_f64_of(y, n),
                                                 DATAMUNGE_LINALG_LEAST_SQUARES_HOUSEHOLDER_QR, out->coefficients,
                                                 residuals, &residual_norm, &rank)) != DATAMUNGE_OK)
      goto done;
    if (rank < p) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_quadratic_surface: design cannot estimate all second-order terms");
      goto done;
    }
    const double* b = out->coefficients;
    out->intercept = b[0];
    for (size_t j = 0; j < k; ++j) out->linear[j] = b[1 + j];
    double* q = out->quadratic;
    size_t c = 1 + k;
    for (size_t i = 0; i < k; ++i)
      for (size_t j = i + 1; j < k; ++j) q[i * k + j] = q[j * k + i] = b[c++] / 2;
    for (size_t j = 0; j < k; ++j) q[j * k + j] = b[c++];
    double mean = 0, total = 0;
    for (size_t r = 0; r < n; ++r) mean += y[r] / (double)n;
    for (size_t r = 0; r < n; ++r) total += (y[r] - mean) * (y[r] - mean);
    const double rss = residual_norm * residual_norm;
    out->residual_sd = sqrt(rss / (double)(n - p));
    out->r_squared = total > 0 ? 1 - rss / total : 1.0;
  }
  if ((st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(out->quadratic, k, k), out->eigenvalues,
                                                 datamunge_mat_f64_of(out->eigenvectors, k, k))) != DATAMUNGE_OK)
    goto done;
  {
    const double* l = out->eigenvalues;
    const double* v = out->eigenvectors;
    double largest = 0;
    for (size_t m = 0; m < k; ++m) {
      const double a = fabs(l[m]);
      largest = largest < a ? a : largest; /* std::max(largest, |l|) */
    }
    int positive = 0, negative = 0, zero = 0;
    for (size_t m = 0; m < k; ++m) {
      if (!(largest > 0) || fabs(l[m]) <= 1e-8 * largest) {
        zero = 1;
        continue;
      }
      if (l[m] > 0)
        positive = 1;
      else
        negative = 1;
      double projection = 0;
      for (size_t i = 0; i < k; ++i) projection += v[i * k + m] * out->linear[i];
      for (size_t i = 0; i < k; ++i) out->stationary_point[i] -= .5 * projection / l[m] * v[i * k + m];
    }
    out->kind = zero ? DATAMUNGE_STATS_STATIONARY_KIND_RIDGE
                     : (positive && negative ? DATAMUNGE_STATS_STATIONARY_KIND_SADDLE
                                             : (negative ? DATAMUNGE_STATS_STATIONARY_KIND_MAXIMUM
                                                         : DATAMUNGE_STATS_STATIONARY_KIND_MINIMUM));
    st = datamunge_stats_predict_quadratic_surface(out->intercept, out->linear, k,
                                                   datamunge_cmat_f64_of(out->quadratic, k, k),
                                                   out->stationary_point, k, &out->stationary_response);
  }
done:
  datamunge_free(model);
  datamunge_free(residuals);
  if (st != DATAMUNGE_OK) datamunge_stats_QuadraticSurface_clear(out);
  return st;
}
