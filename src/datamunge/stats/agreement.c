/** @file agreement.c
 *  @brief Chance correction, paired difference limits and concordance inference (agreement.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/agreement.h>
#include <datamunge/stats/detail/test_common.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

/** @brief Chance correction from disagreement probabilities. */
static datamunge_status chance_correct(long double observed, long double expected,
                                       datamunge_stats_KappaAgreement* out) {
  if (!(expected > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kappa: expected disagreement must be positive");
  out->kappa              = (double)(1 - observed / expected);
  out->observed_agreement = (double)(1 - observed);
  out->expected_agreement = (double)(1 - expected);
  return DATAMUNGE_OK;
}

static datamunge_status check_pairs(const double* first, size_t n_first, const double* second, size_t n_second,
                                    size_t minimum) {
  if (n_first != n_second)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "agreement: measurement vectors must have equal lengths");
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(first, n_first, minimum));
  return datamunge_stats_detail_check_sample(second, n_second, minimum);
}

/** @brief A finite agreement value rounded to double. */
static datamunge_status checked_result(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "agreement: result exceeds finite double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Scaled ordinal distance of categories i and j. */
static long double penalty(datamunge_stats_KappaWeights weights, size_t k, size_t i, size_t j) {
  long double distance;
  if (weights == DATAMUNGE_STATS_KAPPA_UNWEIGHTED) return (long double)(i != j);
  distance = (long double)((i < j ? j : i) - (j < i ? j : i)) / (k - 1);
  return weights == DATAMUNGE_STATS_KAPPA_LINEAR ? distance : distance * distance;
}

datamunge_status datamunge_stats_cohen_kappa(const size_t* const* rows, const size_t* row_sizes, size_t k,
                                             datamunge_stats_KappaWeights weights, datamunge_stats_KappaAgreement* out) {
  long double *sums, total = 0, observed = 0, expected = 0;
  size_t       i, j;
  if (k < 2 || (weights != DATAMUNGE_STATS_KAPPA_UNWEIGHTED && weights != DATAMUNGE_STATS_KAPPA_LINEAR &&
                weights != DATAMUNGE_STATS_KAPPA_QUADRATIC))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cohen kappa: invalid categories or weight mode");
  for (i = 0; i < k; ++i)
    if (row_sizes[i] != k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cohen kappa: count table must be square");
  sums = (long double*)datamunge_calloc(2 * k, sizeof(long double)); /* row then column sums */
  if (!sums) return datamunge_error(DATAMUNGE_NO_MEMORY, "Cohen kappa: out of memory");
  for (i = 0; i < k; ++i)
    for (j = 0; j < k; ++j) {
      const size_t count = rows[i][j];
      total += count;
      sums[i] += count;
      sums[k + j] += count;
      observed += penalty(weights, k, i, j) * count;
    }
  if (total == 0) {
    datamunge_free(sums);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cohen kappa: count table is empty");
  }
  for (i = 0; i < k; ++i)
    for (j = 0; j < k; ++j) expected += penalty(weights, k, i, j) * (sums[i] / total) * (sums[k + j] / total);
  datamunge_free(sums);
  return chance_correct(observed / total, expected, out);
}

datamunge_status datamunge_stats_fleiss_kappa(const size_t* const* rows, const size_t* row_sizes, size_t items,
                                              datamunge_stats_KappaAgreement* out) {
  long double *columns, observed = 0, total, expected = 0, prior = 0;
  size_t       categories, panel = 0, r, j;
  if (items == 0 || row_sizes[0] < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fleiss kappa: need items and at least two categories");
  categories = row_sizes[0];
  columns    = (long double*)datamunge_calloc(categories, sizeof(long double));
  if (!columns) return datamunge_error(DATAMUNGE_NO_MEMORY, "Fleiss kappa: out of memory");
  for (r = 0; r < items; ++r) {
    size_t      size  = 0;
    long double pairs = 0;
    if (row_sizes[r] != categories) {
      datamunge_free(columns);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fleiss kappa: ragged rating table");
    }
    for (j = 0; j < categories; ++j) {
      if (rows[r][j] > SIZE_MAX - size) {
        datamunge_free(columns);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Fleiss kappa: panel size exceeds index range");
      }
      pairs += (long double)size * rows[r][j];
      size += rows[r][j];
      columns[j] += rows[r][j];
    }
    if (panel == 0) panel = size;
    if (size < 2 || size != panel) {
      datamunge_free(columns);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "Fleiss kappa: items require equal panels of at least two raters");
    }
    observed += 2 * pairs / ((long double)panel * (panel - 1));
  }
  total = (long double)panel * items;
  for (j = 0; j < categories; ++j) {
    const long double share = columns[j] / total;
    expected += 2 * share * prior;
    prior += share;
  }
  datamunge_free(columns);
  return chance_correct(observed / items, expected, out);
}

datamunge_status datamunge_stats_bland_altman(const double* first, size_t n_first, const double* second,
                                              size_t n_second, double population_coverage, double confidence_level,
                                              datamunge_stats_BlandAltmanAgreement* out) {
  long double                          n, origin, offset = 0, ss = 0, mean, sd, z, t, half_width, bias_error,
                                                     limit_error, lower, upper;
  double                               q = 0;
  datamunge_stats_BlandAltmanAgreement r;
  size_t                               i;
  DATAMUNGE_TRY(check_pairs(first, n_first, second, n_second, 2));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(population_coverage));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  n      = (long double)n_first;
  origin = (long double)first[0] - second[0];
  for (i = 0; i < n_first; ++i) offset += (((long double)first[i] - second[i]) - origin) / n;
  for (i = 0; i < n_first; ++i) {
    const long double d = (((long double)first[i] - second[i]) - origin) - offset;
    ss += d * d;
  }
  mean = origin + offset;
  sd   = sqrtl(ss / (n - 1));
  DATAMUNGE_TRY(datamunge_random_normal_quantile((1 - population_coverage) / 2, 0.0, 1.0, &q));
  z = -q;
  DATAMUNGE_TRY(datamunge_random_student_t_quantile((1 - confidence_level) / 2, (double)(n - 1), &q));
  t           = -q;
  half_width  = z * sd;
  bias_error  = t * sd / sqrtl(n);
  limit_error = t * sd * sqrtl(1 / n + z * z / (2 * (n - 1)));
  lower       = mean - half_width;
  upper       = mean + half_width;
  DATAMUNGE_TRY(checked_result(mean, &r.bias));
  DATAMUNGE_TRY(checked_result(sd, &r.difference_sd));
  DATAMUNGE_TRY(checked_result(lower, &r.limits.first));
  DATAMUNGE_TRY(checked_result(upper, &r.limits.second));
  DATAMUNGE_TRY(checked_result(mean - bias_error, &r.bias_interval.first));
  DATAMUNGE_TRY(checked_result(mean + bias_error, &r.bias_interval.second));
  DATAMUNGE_TRY(checked_result(lower - limit_error, &r.lower_interval.first));
  DATAMUNGE_TRY(checked_result(lower + limit_error, &r.lower_interval.second));
  DATAMUNGE_TRY(checked_result(upper - limit_error, &r.upper_interval.first));
  DATAMUNGE_TRY(checked_result(upper + limit_error, &r.upper_interval.second));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_lin_concordance(const double* first, size_t n_first, const double* second,
                                                 size_t n_second, double confidence_level,
                                                 datamunge_stats_LinConcordance* out) {
  long double n, ox, oy, scale, mx = 0, my = 0, gap, variance = 0, covariance = 0, mismatch = 0, opposition = 0;
  long double denominator, coefficient, from_one, from_minus_one, squared = 0, se, z, margin, c;
  double      estimate, q = 0;
  size_t      i;
  DATAMUNGE_TRY(check_pairs(first, n_first, second, n_second, 3));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  n     = (long double)n_first;
  ox    = first[0];
  oy    = second[0];
  scale = fabsl(ox - oy);
  for (i = 0; i < n_first; ++i) {
    /* std::max({scale, |first - ox|, |second - oy|}) */
    const long double a = fabsl(first[i] - ox), b = fabsl(second[i] - oy);
    if (scale < a) scale = a;
    if (scale < b) scale = b;
  }
  if (scale == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lin concordance: zero concordance denominator");

  for (i = 0; i < n_first; ++i) {
    mx += ((first[i] - ox) / scale) / n;
    my += ((second[i] - oy) / scale) / n;
  }
  gap = (ox - oy) / scale + (mx - my);
  for (i = 0; i < n_first; ++i) {
    const long double x = (first[i] - ox) / scale - mx;
    const long double y = (second[i] - oy) / scale - my;
    variance += (x * x + y * y) / n;
    covariance += x * y / n;
    mismatch += (x - y) * (x - y) / n;
    opposition += (x + y) * (x + y) / n;
  }
  denominator    = variance + gap * gap;
  c              = 2 * covariance / denominator;
  c              = c < -1.0L ? -1.0L : c; /* std::clamp(c, -1.0L, 1.0L) */
  coefficient    = 1.0L < c ? 1.0L : c;
  estimate       = (double)coefficient;
  from_one       = (mismatch + gap * gap) / denominator;
  from_minus_one = (opposition + gap * gap) / denominator;
  if (from_one == 0 || from_minus_one == 0) {
    out->concordance     = estimate;
    out->standard_error  = 0;
    out->interval.first  = estimate;
    out->interval.second = estimate;
    return DATAMUNGE_OK;
  }
  for (i = 0; i < n_first; ++i) {
    const long double x = (first[i] - ox) / scale - mx;
    const long double y = (second[i] - oy) / scale - my;
    const long double v = x * x + y * y + 2 * gap * (x - y);
    /* Equivalent derivatives expressed through distances to +/-1 near a boundary. */
    const long double influence =
        coefficient >= 0
            ? ((mismatch - (x - y) * (x - y)) - 2 * gap * (x - y) + from_one * (v - variance)) / denominator
            : (((x + y) * (x + y) - opposition) + 2 * gap * (x - y) - from_minus_one * (v - variance)) / denominator;
    squared += influence * influence;
  }
  se = sqrtl(squared / (n * (n - 1)));
  z  = .5L * (logl(from_minus_one) - logl(from_one));
  DATAMUNGE_TRY(datamunge_random_normal_quantile((1 - confidence_level) / 2, 0.0, 1.0, &q));
  margin               = -q * se / (from_one * from_minus_one);
  out->concordance     = estimate;
  out->standard_error  = (double)se;
  out->interval.first  = (double)tanhl(z - margin);
  out->interval.second = (double)tanhl(z + margin);
  return DATAMUNGE_OK;
}
