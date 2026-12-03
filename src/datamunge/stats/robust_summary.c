/** @file robust_summary.c
 *  @brief Quantiles, exact quantile intervals, ECDF bands and robust location and scale estimators. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/robust_summary.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ private helpers */

/** @brief Midpoint of two doubles without overflow (from the P0811R3 specification). */
static double midpoint_d(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = fabs(a), abs_b = fabs(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Midpoint of two long doubles without overflow (from the P0811R3 specification). */
static long double midpoint_ld(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Midpoint of a <= b rounded towards a (P0811R3 integer midpoint). */
static size_t midpoint_z(size_t a, size_t b) {
  return a <= b ? a + (b - a) / 2 : a - (a - b) / 2;
}

/** @brief Linear interpolation a + t (b - a) (from the P0811R3 specification). */
static double lerp_d(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

/** @brief Long double lerp (from the P0811R3 specification). */
static long double lerp_ld(long double a, long double b, long double t) {
  long double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static int compare_ld(const void* a, const void* b) {
  const long double x = *(const long double*)a, y = *(const long double*)b;
  return (x > y) - (x < y);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "robust summary: out of memory");
}

/** @brief A sorted copy of @p values (NULL on allocation failure). */
static double* sorted_copy(const double* values, size_t n) {
  double* sorted = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!sorted) return NULL;
  memcpy(sorted, values, n * sizeof(double));
  qsort(sorted, n, sizeof(double), compare_double);
  return sorted;
}

static datamunge_status check_probabilities(const double* p, size_t np) {
  size_t i;
  for (i = 0; i < np; ++i)
    if (!(p[i] >= 0 && p[i] <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quantile: probability must be in [0, 1]");
  return DATAMUNGE_OK;
}

/** @brief Hyndman-Fan quantile of a sorted sample. */
static double sample_quantile_sorted(const double* sorted, size_t size, double p, int type) {
  static const double offsets[6] = {0, .5, 0, 1, 1.0 / 3, 3.0 / 8};
  static const double end_offsets[6] = {1, .5, 0, 1, 1.0 / 3, 3.0 / 8};
  double n, position, fuzz, rank, fraction;
  size_t index;
  if (p == 0) return sorted[0];
  if (p == 1) return sorted[size - 1];
  n = (double)size;
  position = type <= 3 ? n * p - (type == 3 ? .5 : 0)
                       : offsets[type - 4] + p * (n + 1 - offsets[type - 4] - end_offsets[type - 4]);
  fuzz = type == 7 ? 0 : 4 * DBL_EPSILON;
  rank = floor(position * (1 + fuzz));
  if (rank < 1) return sorted[0];
  if (rank >= n) return sorted[size - 1];
  index = (size_t)rank;
  fraction = 0.0 < position - rank ? position - rank : 0.0;
  switch (type) {
    case 1: fraction = fraction > 0 ? 1 : 0; break;
    case 2: fraction = fraction > 0 ? 1 : .5; break;
    case 3: fraction = position == rank && index % 2 == 0 ? 0 : 1; break;
    default: break;
  }
  return lerp_d(sorted[index - 1], sorted[index], fraction);
}

/** @brief Harrell-Davis estimate of a sorted sample. */
static datamunge_status harrell_davis_sorted(const double* sorted, size_t size, double p, double* out) {
  double n, a, b, previous = 0;
  int previous_is_upper = 0;
  long double total = 0, estimate = 0;
  size_t i;
  if (p == 0) {
    *out = sorted[0];
    return DATAMUNGE_OK;
  }
  if (p == 1 || size == 1) {
    *out = sorted[size - 1];
    return DATAMUNGE_OK;
  }
  n = (double)size;
  a = (n + 1) * p;
  b = (n + 1) * (1 - p);
  for (i = 0; i < size; ++i) {
    const double rank = (double)(i + 1);
    const int upper = rank / n > p;
    double tail = 0, mass;
    long double weight;
    if (upper)
      DATAMUNGE_TRY(datamunge_random_beta_cdf((n - rank) / n, b, a, &tail));
    else
      DATAMUNGE_TRY(datamunge_random_beta_cdf(rank / n, a, b, &tail));
    mass = upper ? (previous_is_upper ? previous - tail : 1 - previous - tail) : tail - previous;
    weight = 0.0 < mass ? mass : 0.0;
    if (weight > 0) {
      total += weight;
      estimate = lerp_ld(estimate, (long double)sorted[i], weight / total);
    }
    previous = tail;
    previous_is_upper = upper;
  }
  if (!(total > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "harrell_davis_quantiles: could not resolve beta weights");
  *out = (double)estimate;
  return DATAMUNGE_OK;
}

/** @brief Median of a sorted long double sample. */
static long double median_sorted(const long double* sorted, size_t n) {
  const size_t mid = n / 2;
  if (n % 2 != 0) return sorted[mid];
  return midpoint_ld(sorted[mid - 1], sorted[mid]);
}

/** @brief Median of @p values, reordering it. */
static long double median_in_place(long double* values, size_t n) {
  qsort(values, n, sizeof(long double), compare_ld);
  return median_sorted(values, n);
}

static datamunge_status checked_summary(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "robust summary: result overflow");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Checked, sorted long double copy for the Qn and Sn scales. */
static datamunge_status sorted_scale_sample(const double* values, size_t n, long double** out) {
  long double* sorted;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  sorted = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!sorted) return no_memory();
  for (i = 0; i < n; ++i) sorted[i] = values[i];
  qsort(sorted, n, sizeof(long double), compare_ld);
  *out = sorted;
  return DATAMUNGE_OK;
}

/** @brief The rank-th smallest pairwise distance of a sorted sample (bisection over attained distances). */
static long double pairwise_distance_rank(const long double* sorted, size_t size, size_t rank) {
  long double lo = 0, hi = sorted[size - 1] - sorted[0];
  while (lo < hi) {
    long double probe = midpoint_ld(lo, hi), below = 0, above = hi;
    size_t count = 0, end = 0, i;
    if (probe == hi) probe = lo;
    for (i = 0; i + 1 < size; ++i) {
      size_t step;
      end = end < i ? i : end;
      while (end + 1 < size && sorted[end + 1] - sorted[i] <= probe) ++end;
      step = end - i < rank - count ? end - i : rank - count;
      count += step;
      if (below < sorted[end] - sorted[i]) below = sorted[end] - sorted[i];
      if (end + 1 < size && sorted[end + 1] - sorted[i] < above) above = sorted[end + 1] - sorted[i];
    }
    if (count >= rank)
      hi = below;
    else
      lo = above;
  }
  return lo;
}

/** @brief High median of the distances from sorted[index] to every observation. */
static long double high_distance_median(const long double* sorted, size_t size, size_t index) {
  const long double origin = sorted[index];
  const size_t right_size = size - index;
  const size_t rank = size / 2 + 1;
  size_t lo = rank > right_size ? rank - right_size : 0;
  size_t hi = index < rank ? index : rank, right;
  long double last_left, last_right;
  while (lo < hi) {
    const size_t left = midpoint_z(lo, hi);
    const size_t r = rank - left;
    if (r > 0 && left < index && sorted[index + r - 1] - origin > origin - sorted[index - left - 1])
      lo = left + 1;
    else
      hi = left;
  }
  right = rank - lo;
  last_left = lo == 0 ? 0 : origin - sorted[index - lo];
  last_right = right == 0 ? 0 : sorted[index + right - 1] - origin;
  return last_left < last_right ? last_right : last_left;
}

/** @brief Hull and mean of a nonconstant sample. */
typedef struct MeanProfile {
  double minimum;
  double maximum;
  double mean;
} MeanProfile;

/** @brief First minimum and last maximum (std::minmax_element). */
static void minmax(const double* values, size_t n, double* minimum, double* maximum) {
  size_t i;
  *minimum = *maximum = values[0];
  for (i = 1; i < n; ++i) {
    if (values[i] < *minimum) *minimum = values[i];
    if (!(values[i] < *maximum)) *maximum = values[i];
  }
}

static datamunge_status check_mean_profile(const double* values, size_t n, MeanProfile* out) {
  double minimum, maximum;
  long double magnitude, average = 0;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 2));
  minmax(values, n, &minimum, &maximum);
  if (minimum == maximum)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical likelihood: nonconstant sample required");
  magnitude = fabs(minimum) < fabs(maximum) ? fabs(maximum) : fabs(minimum);
  for (i = 0; i < n; ++i) average += (values[i] / magnitude) / n;
  out->minimum = minimum;
  out->maximum = maximum;
  out->mean = (double)(average * magnitude);
  return DATAMUNGE_OK;
}

/** @brief Score of the Lagrange multiplier, or -inf outside the feasible range. */
static long double el_score(const long double* residuals, size_t n, long double multiplier) {
  long double sum = 0;
  size_t i;
  for (i = 0; i < n; ++i) {
    const long double denominator = fmal(multiplier, residuals[i], 1.0L);
    if (denominator <= 0) return -INFINITY;
    sum += residuals[i] / denominator;
  }
  return sum;
}

/** @brief -2 log empirical likelihood ratio at @p null_mean (residuals: n-slot workspace). */
static double mean_profile_statistic(const double* values, size_t n, const MeanProfile* profile, double null_mean,
                                     long double* residuals, double* weights) {
  long double unit, score_at_zero = 0, multiplier = 0, log_ratio = 0;
  size_t i;
  if (null_mean <= profile->minimum || null_mean >= profile->maximum) return INFINITY;
  unit = fabs(profile->minimum) < fabs(profile->maximum) ? fabs(profile->maximum) : fabs(profile->minimum);
  for (i = 0; i < n; ++i) {
    const double value = values[i];
    residuals[i] = (signbit(value) != 0) == (signbit(null_mean) != 0)
                       ? ((long double)value - null_mean) / unit
                       : value / unit - null_mean / unit;
  }
  for (i = 0; i < n; ++i) score_at_zero += residuals[i];
  if (score_at_zero < 0)
    for (i = 0; i < n; ++i) residuals[i] = -residuals[i];
  if (score_at_zero != 0) {
    long double smallest = residuals[0], limit, lo = 0, hi;
    for (i = 1; i < n; ++i)
      if (residuals[i] < smallest) smallest = residuals[i];
    limit = -1 / smallest;
    hi = limit < 1.0L ? limit : 1.0L;
    while (hi < limit && el_score(residuals, n, hi) > 0) {
      lo = hi;
      hi = limit < 2 * hi ? limit : 2 * hi;
    }
    for (;;) {
      const long double mid = midpoint_ld(lo, hi);
      if (mid == lo || mid == hi) break;
      if (el_score(residuals, n, mid) > 0)
        lo = mid;
      else
        hi = mid;
    }
    multiplier = lo;
  }
  for (i = 0; i < n; ++i) {
    const long double denominator = fmal(multiplier, residuals[i], 1.0L);
    log_ratio += fabsl(multiplier * residuals[i]) < .5L ? log1pl(multiplier * residuals[i]) : logl(denominator);
    if (weights) weights[i] = (double)(1 / (denominator * n));
  }
  return (double)(0.0L < 2 * log_ratio ? 2 * log_ratio : 0.0L);
}

/* ------------------------------------------------------------------ quantiles */

datamunge_status datamunge_stats_sample_quantiles(const double* values, size_t n, const double* probabilities,
                                                  size_t np, int type, double* out) {
  double* sorted;
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  DATAMUNGE_TRY(check_probabilities(probabilities, np));
  if (type < 1 || type > 9)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sample_quantiles: type must be in [1, 9]");
  sorted = sorted_copy(values, n);
  if (!sorted) return no_memory();
  for (i = 0; i < np; ++i) out[i] = sample_quantile_sorted(sorted, n, probabilities[i], type);
  datamunge_free(sorted);
  return DATAMUNGE_OK;
}

/** @brief A positively weighted observation (value, then cumulative weight). */
typedef struct WeightedValue {
  double value;
  long double weight;
} WeightedValue;

static int compare_weighted(const void* a, const void* b) {
  const WeightedValue* x = (const WeightedValue*)a;
  const WeightedValue* y = (const WeightedValue*)b;
  if (x->value < y->value) return -1;
  if (y->value < x->value) return 1;
  return (x->weight > y->weight) - (x->weight < y->weight);
}

datamunge_status datamunge_stats_weighted_empirical_quantiles(const double* values, size_t n, const double* weights,
                                                              size_t nw, const double* probabilities, size_t np,
                                                              double* out) {
  WeightedValue* ordered;
  size_t count = 0, i;
  long double max_weight = 0, total = 0;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  DATAMUNGE_TRY(check_probabilities(probabilities, np));
  if (nw != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_empirical_quantiles: values and weights must match");
  ordered = (WeightedValue*)datamunge_alloc(n * sizeof(WeightedValue));
  if (!ordered) return no_memory();
  for (i = 0; i < n; ++i) {
    if (!(weights[i] >= 0) || !isfinite(weights[i])) {
      datamunge_free(ordered);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_empirical_quantiles: invalid weight");
    }
    if (weights[i] > 0) {
      ordered[count].value = values[i];
      ordered[count].weight = weights[i];
      ++count;
      if (max_weight < (long double)weights[i]) max_weight = weights[i];
    }
  }
  if (count == 0) {
    datamunge_free(ordered);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weighted_empirical_quantiles: need a positive weight");
  }
  qsort(ordered, count, sizeof(WeightedValue), compare_weighted);
  for (i = 0; i < count; ++i) {
    total += ordered[i].weight / max_weight;
    ordered[i].weight = total;
  }
  for (i = 0; i < np; ++i) {
    const double p = probabilities[i];
    size_t lo = 0, hi = count;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if ((double)(ordered[mid].weight / total) < p)
        lo = mid + 1;
      else
        hi = mid;
    }
    out[i] = p == 1 ? ordered[count - 1].value : ordered[lo].value;
  }
  datamunge_free(ordered);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_harrell_davis_quantiles(const double* values, size_t n, const double* probabilities,
                                                         size_t np, double* out) {
  double* sorted;
  size_t i;
  datamunge_status status = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  DATAMUNGE_TRY(check_probabilities(probabilities, np));
  sorted = sorted_copy(values, n);
  if (!sorted) return no_memory();
  for (i = 0; i < np && status == DATAMUNGE_OK; ++i)
    status = harrell_davis_sorted(sorted, n, probabilities[i], &out[i]);
  datamunge_free(sorted);
  return status;
}

datamunge_status datamunge_stats_exact_quantile_interval(const double* values, size_t n, double probability,
                                                         double confidence_level,
                                                         datamunge_stats_ExactQuantileInterval* out) {
  double tail_budget, lower_tail = 0, upper_tail = 0;
  size_t left = 0, right = n + 1, lower_rank, upper_rank;
  double* sorted;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  if (!(probability > 0 && probability < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exact_quantile_interval: probability must be in (0, 1)");
  tail_budget = (1 - confidence_level) / 2;
  while (right - left > 1) {
    const size_t rank = midpoint_z(left, right);
    double tail = 0;
    DATAMUNGE_TRY(
        datamunge_stats_detail_binomial_test_p(rank - 1, n, probability, DATAMUNGE_STATS_ALTERNATIVE_LESS, &tail));
    if (tail <= tail_budget) {
      left = rank;
      lower_tail = tail;
    } else {
      right = rank;
    }
  }
  lower_rank = left;
  left = 0;
  right = n + 1;
  while (right - left > 1) {
    const size_t rank = midpoint_z(left, right);
    double tail = 0;
    DATAMUNGE_TRY(
        datamunge_stats_detail_binomial_test_p(rank, n, probability, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &tail));
    if (tail <= tail_budget) {
      right = rank;
      upper_tail = tail;
    } else {
      left = rank;
    }
  }
  upper_rank = right;
  sorted = sorted_copy(values, n);
  if (!sorted) return no_memory();
  out->lower = lower_rank == 0 ? -INFINITY : sorted[lower_rank - 1];
  out->upper = upper_rank > n ? INFINITY : sorted[upper_rank - 1];
  out->lower_rank = lower_rank;
  out->upper_rank = upper_rank;
  out->coverage = 1 - (lower_tail + upper_tail);
  datamunge_free(sorted);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ ECDF band */

void datamunge_stats_EmpiricalCdfBand_clear(datamunge_stats_EmpiricalCdfBand* band) {
  if (!band) return;
  datamunge_free(band->knots);
  memset(band, 0, sizeof *band);
}

datamunge_stats_EmpiricalCdfPoint datamunge_stats_EmpiricalCdfBand_point(const datamunge_stats_EmpiricalCdfBand* band,
                                                                         double x, double cdf) {
  datamunge_stats_EmpiricalCdfPoint p;
  const double lo = cdf - band->half_width, hi = cdf + band->half_width;
  p.x = x;
  p.cdf = cdf;
  p.lower = 0.0 < lo ? lo : 0.0;
  p.upper = hi < 1.0 ? hi : 1.0;
  return p;
}

datamunge_status datamunge_stats_EmpiricalCdfBand_build(const double* values, size_t n, double confidence_level,
                                                        datamunge_stats_EmpiricalCdfBand* out) {
  datamunge_stats_EmpiricalCdfBand band;
  double* sorted;
  size_t i;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  band.half_width = sqrt((log(2.0) - log1p(-confidence_level)) / (2.0 * n));
  band.count = 0;
  sorted = sorted_copy(values, n);
  band.knots = (datamunge_stats_EmpiricalCdfPoint*)datamunge_alloc(n * sizeof(datamunge_stats_EmpiricalCdfPoint));
  if (!sorted || !band.knots) {
    datamunge_free(sorted);
    datamunge_free(band.knots);
    return no_memory();
  }
  for (i = 0; i < n; ++i)
    if (i + 1 == n || sorted[i] != sorted[i + 1])
      band.knots[band.count++] = datamunge_stats_EmpiricalCdfBand_point(&band, sorted[i], (double)(i + 1) / n);
  datamunge_free(sorted);
  *out = band;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_EmpiricalCdfBand_evaluate(const datamunge_stats_EmpiricalCdfBand* band, double x,
                                                           datamunge_stats_EmpiricalCdfPoint* out) {
  size_t lo = 0, hi = band->count;
  if (isnan(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EmpiricalCdfBand: query cannot be NaN");
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (x < band->knots[mid].x)
      hi = mid;
    else
      lo = mid + 1;
  }
  *out = datamunge_stats_EmpiricalCdfBand_point(band, x, lo == 0 ? 0.0 : band->knots[lo - 1].cdf);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ location and scale */

datamunge_status datamunge_stats_median_absolute_deviation(const double* values, size_t n, const double* center,
                                                           double scale, double* out) {
  long double* sample;
  long double location;
  size_t i;
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 1));
  if ((center && !isfinite(*center)) || !isfinite(scale) || scale < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "median_absolute_deviation: finite center and nonnegative scale required");
  sample = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!sample) return no_memory();
  for (i = 0; i < n; ++i) sample[i] = values[i];
  location = center ? *center : median_in_place(sample, n);
  for (i = 0; i < n; ++i) sample[i] = fabsl(sample[i] - location);
  status = checked_summary(scale * median_in_place(sample, n), out);
  datamunge_free(sample);
  return status;
}

datamunge_status datamunge_stats_trimmed_summary(const double* values, size_t n, double fraction,
                                                 datamunge_stats_TrimmedSummary* out) {
  double* sorted;
  size_t trim, first, last, i;
  long double origin, trimmed_sum = 0, winsorized_offset, squared = 0;
  double lo, hi;
  datamunge_stats_TrimmedSummary r = {0, 0, 0};
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 2));
  if (!(fraction >= 0 && fraction < .5))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trimmed_summary: fraction must be in [0, 0.5)");
  sorted = sorted_copy(values, n);
  if (!sorted) return no_memory();
  trim = (size_t)(fraction * (double)n);
  first = trim;
  last = n - trim;
  origin = sorted[first];
  for (i = first; i != last; ++i) trimmed_sum += sorted[i] - origin;
  winsorized_offset = (trimmed_sum + trim * (sorted[last - 1] - origin)) / n;
  lo = sorted[first];
  hi = sorted[last - 1];
  for (i = 0; i < n; ++i) {
    const double v = sorted[i];
    const double t = v < lo ? lo : v;
    const double clamped = hi < t ? hi : t;
    const long double residual = (clamped - origin) - winsorized_offset;
    squared += residual * residual;
  }
  datamunge_free(sorted);
  status = checked_summary(origin + trimmed_sum / (long double)(last - first), &r.trimmed_mean);
  if (status == DATAMUNGE_OK) status = checked_summary(origin + winsorized_offset, &r.winsorized_mean);
  if (status == DATAMUNGE_OK) status = checked_summary(squared / (n - 1), &r.winsorized_variance);
  if (status == DATAMUNGE_OK) *out = r;
  return status;
}

datamunge_status datamunge_stats_huber_location_scale(const double* values, size_t n, double tuning_constant,
                                                      double tolerance, size_t max_iterations,
                                                      datamunge_stats_HuberLocationScale* out) {
  double minimum, maximum, pdf0 = 0, cdf_neg = 0, pdf_k = 0;
  long double unit, location, scale, k, factor, calibration, count;
  long double* clipped;
  size_t i, iterations = 0;
  int converged = 0;
  datamunge_stats_HuberLocationScale r;
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(values, n, 2));
  if (!(tuning_constant > 0 && isfinite(tuning_constant)) || !(tolerance > 0 && isfinite(tolerance)) ||
      max_iterations == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "huber_location_scale: invalid tuning, tolerance or iteration count");
  minmax(values, n, &minimum, &maximum);
  if (minimum == maximum) {
    out->location = minimum;
    out->scale = 0;
    out->tuning_constant = tuning_constant;
    out->iterations = 0;
    out->converged = 0;
    return DATAMUNGE_OK;
  }
  unit = fabs(minimum) < fabs(maximum) ? fabs(maximum) : fabs(minimum);
  clipped = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!clipped) return no_memory();
  for (i = 0; i < n; ++i) clipped[i] = (long double)values[i] / unit;
  location = median_in_place(clipped, n);
  for (i = 0; i < n; ++i) clipped[i] = fabsl(clipped[i] - location);
  scale = 1.4826L * median_in_place(clipped, n);
  k = tuning_constant;
  factor = k < 1.0L ? k : 1.0L;
  if (k < .01L) {
    status = datamunge_random_normal_pdf(0, 0.0, 1.0, &pdf0);
    calibration = 1 + pdf0 * k * (-4.0L / 3 + k * k * (2.0L / 15 - k * k / 70));
  } else if (k >= 12) {
    status = DATAMUNGE_OK;
    calibration = 1;
  } else {
    status = datamunge_random_normal_cdf(-tuning_constant, 0.0, 1.0, &cdf_neg);
    if (status == DATAMUNGE_OK) status = datamunge_random_normal_pdf(tuning_constant, 0.0, 1.0, &pdf_k);
    calibration = (erfl(k / sqrtl(2.0L)) + 2 * k * k * cdf_neg - 2 * k * pdf_k) / (factor * factor);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_free(clipped);
    return status;
  }
  count = (long double)n;
  while (scale > 0 && iterations < max_iterations) {
    const long double cutoff = (k / factor) * scale;
    long double clipped_mean = 0, sum_squares = 0, next_scale, mean_shift, threshold;
    for (i = 0; i < n; ++i) {
      const long double residual = ((long double)values[i] / unit - location) / factor;
      const long double t = residual < -cutoff ? -cutoff : residual;
      clipped[i] = cutoff < t ? cutoff : t;
      clipped_mean += clipped[i];
    }
    clipped_mean /= count;
    for (i = 0; i < n; ++i) {
      const long double deviation = clipped[i] - clipped_mean;
      sum_squares += deviation * deviation;
    }
    next_scale = sqrtl(sum_squares / ((count - 1) * calibration));
    mean_shift = clipped_mean * factor;
    threshold = tolerance * scale;
    converged = next_scale > 0 && fabsl(mean_shift) <= threshold && fabsl(next_scale - scale) <= threshold;
    location += mean_shift;
    scale = next_scale;
    ++iterations;
    if (converged) break;
  }
  datamunge_free(clipped);
  DATAMUNGE_TRY(checked_summary(location * unit, &r.location));
  DATAMUNGE_TRY(checked_summary(scale * unit, &r.scale));
  r.tuning_constant = tuning_constant;
  r.iterations = iterations;
  r.converged = converged;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_qn_scale(const double* values, size_t n, int finite_correction, double* out) {
  static const long double small[11] = {.399356L, .99365L, .51321L, .84401L, .61220L, .85877L,
                                        .66993L,  .87344L, .72014L, .88906L, .75743L};
  long double* sorted = NULL;
  size_t half, factor1, factor2;
  long double correction = 1;
  datamunge_status status;
  DATAMUNGE_TRY(sorted_scale_sample(values, n, &sorted));
  if (n == 1) {
    datamunge_free(sorted);
    *out = 0;
    return DATAMUNGE_OK;
  }
  half = n / 2 + 1;
  factor1 = half % 2 == 0 ? half / 2 : (half - 1) / 2;
  factor2 = half % 2 == 0 ? half - 1 : half;
  if (factor1 > SIZE_MAX / factor2) {
    datamunge_free(sorted);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qn_scale: distance rank overflow");
  }
  if (finite_correction) {
    const long double m = (long double)n;
    const long double adjustment = n % 2 != 0 ? 1.60188L + (-2.1284L - 5.172L / m) / m
                                              : 3.67561L + (1.9654L + (6.987L - 77 / m) / m) / m;
    correction = n <= 12 ? small[n - 2] : 1 / (1 + adjustment / m);
  }
  status = checked_summary((2.21914L * correction) * pairwise_distance_rank(sorted, n, factor1 * factor2), out);
  datamunge_free(sorted);
  return status;
}

datamunge_status datamunge_stats_sn_scale(const double* values, size_t n, int finite_correction, double* out) {
  static const long double small[8] = {.743L, 1.851L, .954L, 1.351L, .993L, 1.198L, 1.005L, 1.131L};
  long double* sorted = NULL;
  long double* medians;
  long double correction = 1, low_median;
  size_t index;
  datamunge_status status;
  DATAMUNGE_TRY(sorted_scale_sample(values, n, &sorted));
  if (n == 1) {
    datamunge_free(sorted);
    *out = 0;
    return DATAMUNGE_OK;
  }
  medians = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!medians) {
    datamunge_free(sorted);
    return no_memory();
  }
  for (index = 0; index < n; ++index) medians[index] = high_distance_median(sorted, n, index);
  qsort(medians, n, sizeof(long double), compare_ld);
  low_median = medians[(n - 1) / 2];
  if (finite_correction) {
    const long double m = (long double)n;
    correction = n <= 9 ? small[n - 2] : n % 2 != 0 ? m / (m - .9L) : 1;
  }
  status = checked_summary((1.1926L * correction) * low_median, out);
  datamunge_free(medians);
  datamunge_free(sorted);
  return status;
}

/* ------------------------------------------------------------------ empirical likelihood */

datamunge_status datamunge_stats_empirical_likelihood_mean_test(const double* values, size_t n, double null_mean,
                                                                datamunge_stats_EmpiricalLikelihoodMeanTest* out,
                                                                double* weights, size_t* weight_count) {
  MeanProfile profile = {0};
  long double* residuals;
  datamunge_stats_EmpiricalLikelihoodMeanTest r;
  if (!isfinite(null_mean))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empirical likelihood: null mean must be finite");
  DATAMUNGE_TRY(check_mean_profile(values, n, &profile));
  residuals = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!residuals) return no_memory();
  r.statistic = mean_profile_statistic(values, n, &profile, null_mean, residuals, weights);
  datamunge_free(residuals);
  r.p_value = datamunge_stats_detail_chi_squared_test_survival(r.statistic, 1);
  if (weight_count) *weight_count = null_mean <= profile.minimum || null_mean >= profile.maximum ? 0 : n;
  *out = r;
  return DATAMUNGE_OK;
}

/** @brief Bisection from the mean towards @p outside for the cutoff crossing. */
static double el_endpoint(const double* values, size_t n, const MeanProfile* profile, double cutoff, double outside,
                          long double* residuals) {
  double inside = profile->mean;
  for (;;) {
    const double mid = midpoint_d(inside, outside);
    if (mid == inside || mid == outside) return inside;
    if (mean_profile_statistic(values, n, profile, mid, residuals, NULL) <= cutoff)
      inside = mid;
    else
      outside = mid;
  }
}

datamunge_status datamunge_stats_empirical_likelihood_mean_interval(
    const double* values, size_t n, double confidence_level, datamunge_stats_EmpiricalLikelihoodMeanInterval* out) {
  MeanProfile profile;
  double cutoff = 0;
  long double* residuals;
  datamunge_stats_EmpiricalLikelihoodMeanInterval r;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  DATAMUNGE_TRY(check_mean_profile(values, n, &profile));
  DATAMUNGE_TRY(datamunge_random_gamma_quantile(1 - confidence_level, .5, 2, 0, &cutoff));
  residuals = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!residuals) return no_memory();
  r.estimate = profile.mean;
  r.lower = el_endpoint(values, n, &profile, cutoff, profile.minimum, residuals);
  r.upper = el_endpoint(values, n, &profile, cutoff, profile.maximum, residuals);
  r.cutoff = cutoff;
  datamunge_free(residuals);
  *out = r;
  return DATAMUNGE_OK;
}
