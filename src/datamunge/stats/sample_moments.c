/** @file sample_moments.c
 *  @brief Widened moment, L-moment, Lorenz, Fieller and delta-method computations. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/sample_moments.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Midpoint of two long doubles without overflow (from the P0811R3 specification). */
static long double midpoint_ld(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

static datamunge_status check_moment(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sample moments: moment overflow");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "sample moments: out of memory");
}

static double at(datamunge_cmat_f64 m, size_t i, size_t j) {
  return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];
}

datamunge_status datamunge_stats_weighted_sample_moments(datamunge_cmat_f64 values, const double* weights,
                                                         size_t n_weights, datamunge_stats_SampleWeightType type,
                                                         double* mean, double* covariance) {
  const size_t rows = values.rows, p = values.cols;
  int analytic;
  size_t i, j, k, origin_row = 0;
  double max_weight;
  long double *offsets, *origin, total = 0, weight_pairs = 0, divisor = 0;
  datamunge_status status = DATAMUNGE_OK;
  if (rows == 0 || p == 0 || n_weights != rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "weighted_sample_moments: weights must match a nonempty matrix");
  analytic = type == DATAMUNGE_STATS_SAMPLE_WEIGHT_TYPE_ANALYTIC;
  if (!analytic && type != DATAMUNGE_STATS_SAMPLE_WEIGHT_TYPE_FREQUENCY)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_sample_moments: unknown weight type");
  for (i = 0; i < rows; ++i) {
    const double weight = weights[i];
    if (!isfinite(weight) || weight < 0 || (!analytic && weight != floor(weight)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_sample_moments: invalid weight");
  }
  max_weight = weights[0];
  for (i = 1; i < rows; ++i)
    if (max_weight < weights[i]) {
      max_weight = weights[i];
      origin_row = i;
    }
  if (max_weight == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_sample_moments: need positive weight");
  offsets = (long double*)datamunge_calloc(2 * p, sizeof(long double));
  if (!offsets) return no_memory();
  origin = offsets + p;
  for (j = 0; j < p; ++j) origin[j] = at(values, origin_row, j);
  for (i = 0; i < rows && status == DATAMUNGE_OK; ++i) {
    const long double w = (long double)weights[i] / max_weight;
    weight_pairs += w * total;
    total += w;
    for (j = 0; j < p; ++j) {
      const double x = at(values, i, j);
      if (!isfinite(x)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_sample_moments: observations must be finite");
        break;
      }
      if (w > 0) offsets[j] += w * (x - origin[j]);
    }
  }
  if (status == DATAMUNGE_OK) {
    divisor = analytic ? 2 * weight_pairs / total : total - 1.0L / max_weight;
    if (!(divisor > 0))
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_sample_moments: nonpositive covariance divisor");
  }
  for (j = 0; j < p && status == DATAMUNGE_OK; ++j) {
    offsets[j] /= total;
    status = check_moment(origin[j] + offsets[j], &mean[j]);
  }
  for (j = 0; j < p && status == DATAMUNGE_OK; ++j) {
    for (k = 0; k <= j && status == DATAMUNGE_OK; ++k) {
      long double cov = 0;
      double value = 0;
      for (i = 0; i < rows; ++i) {
        long double w;
        if (weights[i] == 0) continue;
        w = (long double)weights[i] / max_weight;
        cov += w * ((at(values, i, j) - origin[j]) - offsets[j]) * ((at(values, i, k) - origin[k]) - offsets[k]);
      }
      status = check_moment(cov / divisor, &value);
      covariance[j * p + k] = covariance[k * p + j] = value;
    }
  }
  datamunge_free(offsets);
  return status;
}

/** @brief First minimum and last maximum (std::minmax_element). */
static void minmax(const double* values, size_t n, double* minimum, double* maximum) {
  size_t i;
  *minimum = *maximum = values[0];
  for (i = 1; i < n; ++i) {
    if (values[i] < *minimum) *minimum = values[i];
    if (!(values[i] < *maximum)) *maximum = values[i];
  }
}

datamunge_status datamunge_stats_sample_shape(const double* values, size_t n, int bias_correct,
                                              datamunge_stats_SampleShape* out) {
  double lo, hi;
  long double minimum, maximum, count, scale, origin, mean = 0, m2 = 0, m3 = 0, m4 = 0, skewness, excess;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, bias_correct ? 4 : 2));
  minmax(values, n, &lo, &hi);
  minimum = lo;
  maximum = hi;
  if (minimum == maximum)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sample_shape: positive variance required");
  count = (long double)n;
  scale = fabsl(minimum) < fabsl(maximum) ? fabsl(maximum) : fabsl(minimum);
  origin = minimum / scale;
  for (i = 0; i < n; ++i) mean += values[i] / scale - origin;
  mean /= count;
  for (i = 0; i < n; ++i) {
    const long double centered = (values[i] / scale - origin) - mean;
    const long double square = centered * centered;
    m2 += square;
    m3 += square * centered;
    m4 += square * square;
  }
  m2 /= count;
  m3 /= count;
  m4 /= count;
  skewness = m3 / (m2 * sqrtl(m2));
  excess = m4 / (m2 * m2) - 3;
  if (bias_correct) {
    skewness *= sqrtl(count * (count - 1)) / (count - 2);
    excess = (count - 1) * ((count + 1) * excess + 6) / ((count - 2) * (count - 3));
  }
  out->skewness = (double)skewness;
  out->excess_kurtosis = (double)excess;
  return DATAMUNGE_OK;
}

static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

datamunge_status datamunge_stats_sample_l_moments(const double* values, size_t n,
                                                  datamunge_stats_SampleLMoments* out) {
  double* sorted;
  long double low, high, origin, range_scale, count, pwm[4] = {0, 0, 0, 0}, second, third, fourth;
  size_t i, r;
  datamunge_stats_SampleLMoments result;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 4));
  sorted = (double*)datamunge_alloc(n * sizeof(double));
  if (!sorted) return no_memory();
  memcpy(sorted, values, n * sizeof(double));
  qsort(sorted, n, sizeof(double), compare_double);
  low = sorted[0];
  high = sorted[n - 1];
  if (low == high) {
    result.location = sorted[0];
    result.scale = result.third = result.fourth = 0;
    result.skewness = result.kurtosis = 0;
    result.has_ratios = 0;
    datamunge_free(sorted);
    *out = result;
    return DATAMUNGE_OK;
  }
  origin = midpoint_ld(low, high);
  range_scale = high - origin < origin - low ? origin - low : high - origin;
  count = (long double)n;
  for (i = 0; i < n; ++i) {
    const long double x = ((sorted[i] - origin) / range_scale) / count;
    const long double rank = (long double)i;
    long double weight = 1;
    pwm[0] += x;
    for (r = 1; r < 4 && r <= i; ++r) {
      weight *= (rank - (r - 1)) / (count - r);
      pwm[r] += weight * x;
    }
  }
  datamunge_free(sorted);
  second = 2 * pwm[1] - pwm[0];
  third = 6 * (pwm[2] - pwm[1]) + pwm[0];
  fourth = 20 * pwm[3] - 30 * pwm[2] + 12 * pwm[1] - pwm[0];
  DATAMUNGE_TRY(check_moment(origin + pwm[0] * range_scale, &result.location));
  DATAMUNGE_TRY(check_moment(second * range_scale, &result.scale));
  DATAMUNGE_TRY(check_moment(third * range_scale, &result.third));
  DATAMUNGE_TRY(check_moment(fourth * range_scale, &result.fourth));
  DATAMUNGE_TRY(check_moment(third / second, &result.skewness));
  DATAMUNGE_TRY(check_moment(fourth / second, &result.kurtosis));
  result.has_ratios = 1;
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief A positively weighted observation. */
typedef struct Pair {
  double value;
  double weight;
} Pair;

static int compare_pair(const void* a, const void* b) {
  const Pair* x = (const Pair*)a;
  const Pair* y = (const Pair*)b;
  if (x->value < y->value) return -1;
  if (y->value < x->value) return 1;
  return (x->weight > y->weight) - (x->weight < y->weight);
}

datamunge_status datamunge_stats_lorenz_curve(const double* values, size_t n, const double* weights, size_t n_weights,
                                              double* population_share, double* value_share, size_t* count,
                                              double* gini_out) {
  Pair* ordered;
  long double* suffix;
  size_t m = 0, i;
  double max_weight = 0;
  long double max_value, total_value = 0, population = 0, value_sum = 0, gini = 0, previous = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  if (n_weights != 0 && n_weights != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lorenz_curve: weights must match observations");
  ordered = (Pair*)datamunge_alloc(n * sizeof(Pair));
  suffix = (long double*)datamunge_alloc((n + 1) * sizeof(long double));
  if (!ordered || !suffix) {
    datamunge_free(ordered);
    datamunge_free(suffix);
    return no_memory();
  }
  for (i = 0; i < n; ++i) {
    const double weight = n_weights == 0 ? 1.0 : weights[i];
    if (values[i] < 0 || !isfinite(weight) || weight < 0) {
      datamunge_free(ordered);
      datamunge_free(suffix);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lorenz_curve: expected nonnegative observations and weights");
    }
    if (weight > 0) {
      ordered[m].value = values[i];
      ordered[m].weight = weight;
      ++m;
      if (max_weight < weight) max_weight = weight;
    }
  }
  qsort(ordered, m, sizeof(Pair), compare_pair);
  if (m == 0 || ordered[m - 1].value == 0) {
    datamunge_free(ordered);
    datamunge_free(suffix);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lorenz_curve: positive total weighted value required");
  }
  max_value = ordered[m - 1].value;
  suffix[m] = 0;
  for (i = m; i > 0; --i) {
    const long double weight = (long double)ordered[i - 1].weight / max_weight;
    suffix[i - 1] = suffix[i] + weight;
    total_value += weight * (ordered[i - 1].value / max_value);
  }
  if (!(total_value > 0)) {
    datamunge_free(ordered);
    datamunge_free(suffix);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lorenz_curve: weighted value underflow");
  }
  population_share[0] = 0;
  value_share[0] = 0;
  for (i = 0; i < m; ++i) {
    const long double x = ordered[i].value / max_value;
    const long double weight = (long double)ordered[i].weight / max_weight;
    long double a, b;
    gini += ((x - previous) * suffix[i] / total_value) * (population / suffix[0]);
    population += weight;
    value_sum += weight * x;
    a = population / suffix[0];
    b = value_sum / total_value;
    population_share[i + 1] = (double)(a < 1.0L ? a : 1.0L);
    value_share[i + 1] = (double)(b < 1.0L ? b : 1.0L);
    previous = x;
  }
  population_share[m] = 1;
  value_share[m] = 1;
  {
    const long double t = gini < 0.0L ? 0.0L : gini;
    *gini_out = (double)(1.0L < t ? 1.0L : t);
  }
  *count = m + 1;
  datamunge_free(ordered);
  datamunge_free(suffix);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fieller_confidence_set(double numerator, double denominator,
                                                        double numerator_variance, double denominator_variance,
                                                        double covariance, double critical_value, double* lower,
                                                        double* upper, size_t* count) {
  long double sigma_x, sigma_y, smallest_sigma, correlation, unit, rho, x, y, sx, sy, a, b, c, gap, qd, q, first,
      second;
  double hi_crit, lo_crit;
  if (!isfinite(numerator) || !isfinite(denominator) || !isfinite(covariance) ||
      !(numerator_variance >= 0 && isfinite(numerator_variance)) ||
      !(denominator_variance >= 0 && isfinite(denominator_variance)) ||
      !(critical_value > 0 && isfinite(critical_value)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fieller_confidence_set: invalid estimates or uncertainty");
  sigma_x = sqrtl((long double)numerator_variance);
  sigma_y = sqrtl((long double)denominator_variance);
  smallest_sigma = sigma_y < sigma_x ? sigma_y : sigma_x;
  if (smallest_sigma == 0 && covariance != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fieller_confidence_set: covariance matrix must be positive semidefinite");
  correlation = covariance == 0 ? 0 : (covariance / (sigma_x < sigma_y ? sigma_y : sigma_x)) / smallest_sigma;
  if (fabsl(correlation) > 1 + 8 * DBL_EPSILON)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fieller_confidence_set: covariance matrix must be positive semidefinite");
  *count = 0;
  if (sigma_x == 0 && sigma_y == 0) {
    if (denominator != 0) {
      const double ratio = numerator / denominator;
      lower[0] = upper[0] = ratio;
      *count = 1;
      return DATAMUNGE_OK;
    }
    if (numerator == 0) {
      lower[0] = -INFINITY;
      upper[0] = INFINITY;
      *count = 1;
    }
    return DATAMUNGE_OK;
  }
  {
    /* std::max({...}) keeps the first of equal maxima. */
    const long double candidates[4] = {fabsl((long double)numerator), fabsl((long double)denominator), sigma_x,
                                       sigma_y};
    int i;
    unit = candidates[0];
    for (i = 1; i < 4; ++i)
      if (unit < candidates[i]) unit = candidates[i];
  }
  {
    const long double t = correlation < -1.0L ? -1.0L : correlation;
    rho = 1.0L < t ? 1.0L : t;
  }
  hi_crit = 1.0 < critical_value ? critical_value : 1.0;
  lo_crit = critical_value < 1.0 ? critical_value : 1.0;
  x = (numerator / unit) / hi_crit;
  y = (denominator / unit) / hi_crit;
  sx = (sigma_x / unit) * lo_crit;
  sy = (sigma_y / unit) * lo_crit;
  a = (y - sy) * (y + sy);
  b = -2 * fmal(x, y, -rho * sx * sy);
  c = (x - sx) * (x + sx);
  if (a == 0) {
    double endpoint;
    if (b == 0) {
      if (c <= 0) {
        lower[0] = -INFINITY;
        upper[0] = INFINITY;
        *count = 1;
      }
      return DATAMUNGE_OK;
    }
    endpoint = (double)(-c / b);
    *count = 1;
    if (b > 0) {
      lower[0] = -INFINITY;
      upper[0] = endpoint;
    } else {
      lower[0] = endpoint;
      upper[0] = INFINITY;
    }
    return DATAMUNGE_OK;
  }
  gap = fmal(x, sy, -rho * y * sx);
  qd = fmal((1 - rho) * (1 + rho) * sx * sx, a, gap * gap);
  if (qd < 0 || (qd == 0 && a < 0)) {
    if (a < 0) {
      lower[0] = -INFINITY;
      upper[0] = INFINITY;
      *count = 1;
    }
    return DATAMUNGE_OK;
  }
  q = -.5L * b - copysignl(sqrtl(qd), b);
  first = q / a;
  second = q == 0 ? first : c / q;
  {
    const double lo = (double)(second < first ? second : first);
    const double hi = (double)(first < second ? second : first);
    if (a > 0) {
      lower[0] = lo;
      upper[0] = hi;
      *count = 1;
    } else {
      lower[0] = -INFINITY;
      upper[0] = lo;
      lower[1] = hi;
      upper[1] = INFINITY;
      *count = 2;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_delta_method_covariance(datamunge_cmat_f64 jacobian, datamunge_cmat_f64 covariance,
                                                         double* out) {
  const size_t p = jacobian.cols, q = jacobian.rows;
  size_t i, j;
  long double *work, *derivatives, *symmetric, *product, *transposed, *transformed;
  datamunge_status status = DATAMUNGE_OK;
  if (p == 0 || q == 0 || covariance.rows != p || covariance.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "delta_method_covariance: incompatible or empty matrix dimensions");
  if (p > SIZE_MAX / sizeof(long double) / (p + 4 * q + 1) - 1) return no_memory();
  work = (long double*)datamunge_calloc(q * p * 3 + p * p + q * q, sizeof(long double));
  if (!work) return no_memory();
  derivatives = work;
  product = derivatives + q * p;
  transposed = product + q * p;
  symmetric = transposed + p * q;
  transformed = symmetric + p * p;
  for (i = 0; i < q && status == DATAMUNGE_OK; ++i)
    for (j = 0; j < p; ++j) {
      const double value = at(jacobian, i, j);
      if (!isfinite(value)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "delta_method_covariance: Jacobian entries must be finite");
        break;
      }
      derivatives[i * p + j] = value;
    }
  for (i = 0; i < p && status == DATAMUNGE_OK; ++i)
    for (j = 0; j <= i; ++j) {
      const long double lo = at(covariance, i, j), up = at(covariance, j, i);
      const long double big = fabsl(lo) < fabsl(up) ? fabsl(up) : fabsl(lo);
      if (!isfinite(lo) || !isfinite(up) || (i == j && lo < 0) || fabsl(lo - up) > 8 * DBL_EPSILON * big) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "delta_method_covariance: covariance must be finite and symmetric with nonnegative "
                                 "diagonal");
        break;
      }
      symmetric[i * p + j] = symmetric[j * p + i] = midpoint_ld(lo, up);
    }
  if (status == DATAMUNGE_OK)
    status = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(derivatives, q, p),
                                              datamunge_cmat_ld_of(symmetric, p, p),
                                              datamunge_mat_ld_of(product, q, p));
  if (status == DATAMUNGE_OK)
    status = datamunge_linalg_dense_transpose_ld(datamunge_cmat_ld_of(derivatives, q, p),
                                                 datamunge_mat_ld_of(transposed, p, q));
  if (status == DATAMUNGE_OK)
    status = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(product, q, p),
                                              datamunge_cmat_ld_of(transposed, p, q),
                                              datamunge_mat_ld_of(transformed, q, q));
  for (i = 0; i < q && status == DATAMUNGE_OK; ++i)
    for (j = 0; j <= i && status == DATAMUNGE_OK; ++j) {
      double value = 0;
      status = check_moment(midpoint_ld(transformed[i * q + j], transformed[j * q + i]), &value);
      out[i * q + j] = out[j * q + i] = value;
    }
  datamunge_free(work);
  return status;
}
