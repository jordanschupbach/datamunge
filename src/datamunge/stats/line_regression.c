/** @file line_regression.c
 *  @brief Median slope estimators and Deming errors-in-variables regression. */
#include <datamunge/stats/line_regression.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Rejects unequal, insufficient or nonfinite measurements. */
static datamunge_status check_pairs(const double* x, const double* y, size_t n) {
  int ok = n >= 2;
  for (size_t i = 0; ok && i < n; ++i) ok = isfinite(x[i]) && isfinite(y[i]);
  if (!ok)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "line regression: need at least two finite paired measurements");
  return DATAMUNGE_OK;
}

static int representable(long double value) { return isfinite(value) && fabsl(value) <= DBL_MAX; }

/* Midpoint of a and b without overflow (C++20 std::midpoint semantics). */
static long double midpointl(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/* Rearranges v so that v[k] holds the k-th smallest value (quickselect, median of three). */
static void select_kth(long double* v, size_t n, size_t k) {
  size_t lo = 0, hi = n - 1;
  while (hi > lo) {
    const size_t mid = lo + (hi - lo) / 2;
    long double a = v[lo], b = v[mid], c = v[hi];
    long double pivot = a < b ? (b < c ? b : (a < c ? c : a)) : (a < c ? a : (b < c ? c : b));
    size_t i = lo, j = hi;
    while (i <= j) {
      while (v[i] < pivot) ++i;
      while (pivot < v[j]) --j;
      if (i <= j) {
        const long double t = v[i];
        v[i] = v[j];
        v[j] = t;
        ++i;
        if (j == 0) break;
        --j;
      }
    }
    if (k <= j)
      hi = j;
    else if (k >= i)
      lo = i;
    else
      return;
  }
}

/* Midpoint median of a nonempty working array (reordered). */
static long double median(long double* values, size_t n) {
  const size_t mid = n / 2;
  select_kth(values, n, mid);
  if (n % 2 != 0) return values[mid];
  long double lower = values[0];
  for (size_t i = 1; i < mid; ++i)
    if (lower < values[i]) lower = values[i];
  return midpointl(lower, values[mid]);
}

/* Slope for a pair of observations with distinct predictors. */
static long double pair_slope(double xi, double yi, double xj, double yj) {
  const long double dx = (long double)xj - xi;
  const long double dy = (long double)yj - yi;
  if (isfinite(dx) && isfinite(dy)) return dy / dx;
  return (yj / 2.0L - yi / 2.0L) / (xj / 2.0L - xi / 2.0L);
}

/* Converts a median slope and a median residual intercept to coefficients. */
static datamunge_status median_line(const double* x, const double* y, size_t n, long double slope,
                                    datamunge_stats_LineCoefficients* out) {
  if (!representable(slope))
    return datamunge_error(DATAMUNGE_OVERFLOW, "line regression: slope exceeds finite double range");
  long double* intercepts = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!intercepts) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    // Materialize both operands for TinyCC's long-double call convention.
    const long double xi = x[i], yi = y[i];
    intercepts[i] = fmal(-slope, xi, yi);
  }
  const long double intercept = median(intercepts, n);
  datamunge_free(intercepts);
  if (!representable(intercept))
    return datamunge_error(DATAMUNGE_OVERFLOW, "line regression: intercept exceeds finite double range");
  out->intercept = (double)intercept;
  out->slope = (double)slope;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_theil_sen_regression(const double* x, const double* y, size_t n,
                                                      datamunge_stats_LineCoefficients* out) {
  DATAMUNGE_TRY(check_pairs(x, y, n));
  size_t count = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j)
      if (x[j] != x[i]) ++count;
  if (count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "theil_sen_regression: predictor must vary");
  long double* slopes = (long double*)datamunge_alloc(count * sizeof(long double));
  if (!slopes) return no_memory();
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j)
      if (x[j] != x[i]) slopes[k++] = pair_slope(x[i], y[i], x[j], y[j]);
  const long double slope = median(slopes, count);
  datamunge_free(slopes);
  return median_line(x, y, n, slope, out);
}

datamunge_status datamunge_stats_repeated_median_regression(const double* x, const double* y, size_t n,
                                                            datamunge_stats_LineCoefficients* out) {
  DATAMUNGE_TRY(check_pairs(x, y, n));
  int varies = 0;
  for (size_t i = 0; i < n && !varies; ++i) varies = x[i] != x[0];
  if (!varies) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "repeated_median_regression: predictor must vary");
  long double* slopes = (long double*)datamunge_alloc(2 * n * sizeof(long double));
  if (!slopes) return no_memory();
  long double* local_medians = slopes + n;
  for (size_t i = 0; i < n; ++i) {
    size_t count = 0;
    for (size_t j = 0; j < n; ++j)
      if (x[j] != x[i]) slopes[count++] = pair_slope(x[i], y[i], x[j], y[j]);
    local_medians[i] = median(slopes, count);
  }
  const long double slope = median(local_medians, n);
  datamunge_free(slopes);
  return median_line(x, y, n, slope, out);
}

datamunge_status datamunge_stats_deming_regression(const double* x, const double* y, size_t n,
                                                   double error_variance_ratio, datamunge_stats_DemingLine* out) {
  DATAMUNGE_TRY(check_pairs(x, y, n));
  if (!isfinite(error_variance_ratio) || error_variance_ratio <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "deming_regression: error variance ratio must be positive and finite");
  const long double response_scale = sqrtl((long double)error_variance_ratio);
  const long double x_origin = x[0];
  const long double y_origin = y[0];
#define DX(i) ((long double)x[i] - x_origin)
#define DY(i) (((long double)y[i] - y_origin) / response_scale)
  long double scale = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double a = fabsl(DX(i)), b = fabsl(DY(i));
    if (scale < a) scale = a;
    if (scale < b) scale = b;
  }
  if (!isfinite(scale))
    return datamunge_error(DATAMUNGE_OVERFLOW, "deming_regression: centered measurements exceed working range");
  if (scale == 0)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "deming_regression: identical measurements have no principal direction");
  long double cx = 0, cy = 0;
  for (size_t i = 0; i < n; ++i) {
    cx += DX(i) / scale;
    cy += DY(i) / scale;
  }
  cx /= (long double)n;
  cy /= (long double)n;
  long double xx = 0, yy = 0, xy = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double u = DX(i) / scale - cx;
    const long double v = DY(i) / scale - cy;
    xx += u * u;
    yy += v * v;
    xy += u * v;
  }
#undef DX
#undef DY
  const long double difference = xx - yy;
  if (difference == 0 && xy == 0)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "deming_regression: scaled principal directions are tied");
  /* Select the eigenvector expression with the well-resolved large component. */
  const long double gap = hypotl(difference, 2 * xy);
  const long double major = gap + fabsl(difference);
  const long double vx = difference >= 0 ? major : 2 * fabsl(xy);
  const long double vy = response_scale * (difference >= 0 ? 2 * xy : (xy < 0 ? -major : major));
  const long double norm = hypotl(vx, vy);
  const long double center_x = fmal(cx, scale, x_origin);
  const long double center_y = fmal(cy, scale * response_scale, y_origin);
  if (!representable(center_x) || !representable(center_y) || !isfinite(norm))
    return datamunge_error(DATAMUNGE_OVERFLOW, "deming_regression: line geometry exceeds working range");
  datamunge_stats_DemingLine r;
  r.center_x = (double)center_x;
  r.center_y = (double)center_y;
  r.direction_x = (double)(vx / norm);
  r.direction_y = (double)(vy / norm);
  r.has_coefficients = 0;
  r.coefficients.intercept = 0.0;
  r.coefficients.slope = 0.0;
  if (vx > 0) {
    const long double slope = vy / vx;
    const long double intercept = fmal(-slope, center_x, center_y);
    if (representable(slope) && representable(intercept)) {
      r.has_coefficients = 1;
      r.coefficients.intercept = (double)intercept;
      r.coefficients.slope = (double)slope;
    }
  }
  *out = r;
  return DATAMUNGE_OK;
}
