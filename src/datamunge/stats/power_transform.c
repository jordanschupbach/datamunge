/** @file power_transform.c
 *  @brief Widened power formulas, scaled log-distances and the bounded profile fit. */
#include <datamunge/algorithms/golden_section_search.h>
#include <datamunge/base/alloc.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/power_transform.h>

#include <float.h>
#include <math.h>

typedef datamunge_stats_PowerTransformFamily Family;
#define BOX_COX DATAMUNGE_STATS_POWER_TRANSFORM_FAMILY_BOX_COX
#define YEO_JOHNSON DATAMUNGE_STATS_POWER_TRANSFORM_FAMILY_YEO_JOHNSON

static datamunge_status check_parameters(Family family, double power) {
  if ((family != BOX_COX && family != YEO_JOHNSON) || !isfinite(power))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power transform: invalid family or power");
  return DATAMUNGE_OK;
}

/** @brief (exp(power * log_base) - 1) / power, or its logarithmic limit. */
static long double power_value(long double log_base, long double power) {
  const long double exponent = power * log_base;
  if (exponent == 0) return log_base;
  if (exponent > 1) return copysignl(expl(exponent - logl(fabsl(power)) + logl(-expm1l(-exponent))), power);
  return expm1l(exponent) / power;
}

/** @brief Logarithm of the positive base of a transformed value. */
static datamunge_status inverse_log_base(long double value, long double power, long double* out) {
  const long double product = power * value;
  if (product == 0) {
    *out = value;
    return DATAMUNGE_OK;
  }
  if (product < -.5L) {
    const long double base = fmal(power, value, 1.L);
    if (!(base > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power transform: value is outside the inverse domain");
    *out = logl(base) / power;
    return DATAMUNGE_OK;
  }
  if (isinf(product)) {
    *out = (logl(fabsl(power)) + logl(fabsl(value))) / power;
    return DATAMUNGE_OK;
  }
  *out = log1pl(product) / power;
  return DATAMUNGE_OK;
}

/** @brief Finite double conversion that never rounds a nonzero value to zero. */
static datamunge_status checked_double(long double value, double* out) {
  double result;
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "power transform: result exceeds the finite double range");
  result = (double)value;
  if (result == 0 && value != 0) return datamunge_error(DATAMUNGE_OVERFLOW, "power transform: result rounds to zero");
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Scaled log-distance between two power-transformed bases. */
static long double power_log_distance(long double low, long double high, long double power, long double center,
                                      int shifted) {
  const long double ratio = (high - low) / (shifted ? 1 + low : low);
  const long double gap = isfinite(ratio) ? log1pl(ratio) : logl(high) - logl(low);
  const long double amount = fabsl(power) * gap;
  const long double endpoint = power < 0 ? low : high;
  const long double log_endpoint = shifted ? log1pl(endpoint) : logl(endpoint);
  const long double scale = power * (log_endpoint - center) + center;
  if (amount < .5L) return scale + logl(gap) + (amount == 0 ? 0 : logl(-expm1l(-amount) / amount));
  return scale + logl(-expm1l(-amount)) - logl(fabsl(power));
}

/** @brief Scaled log-distance from the minimum observation to @p value. */
static long double log_distance(long double origin, long double value, long double lambda, long double center,
                                Family family) {
  long double negative, positive;
  if (value == origin) return -INFINITY;
  if (family == BOX_COX) return power_log_distance(origin, value, lambda, center, 0);
  if (origin >= 0) return power_log_distance(origin, value, lambda, center, 1);
  if (value <= 0) return power_log_distance(-value, -origin, 2 - lambda, -center, 1);
  negative = power_log_distance(0, -origin, 2 - lambda, -center, 1);
  positive = power_log_distance(0, value, lambda, center, 1);
  return (negative < positive ? positive : negative) + log1pl(expl(-fabsl(negative - positive)));
}

/** @brief Sample, its minimum and the profile workspace. */
typedef struct Profile {
  const double* sample;
  size_t n;
  double minimum;
  long double center;
  Family family;
  long double* distances;
  double lower, upper;
} Profile;

/** @brief Jacobian-adjusted Gaussian profile objective per observation at @p lambda. */
static long double profile(const Profile* p, long double lambda) {
  long double largest, mean = 0, ss = 0;
  size_t i, count = 0;
  for (i = 0; i < p->n; ++i) p->distances[i] = log_distance(p->minimum, p->sample[i], lambda, p->center, p->family);
  largest = p->distances[0];
  for (i = 1; i < p->n; ++i)
    if (largest < p->distances[i]) largest = p->distances[i];
  for (i = 0; i < p->n; ++i) {
    const long double scaled = expl(p->distances[i] - largest);
    const long double delta = scaled - mean;
    mean += delta / ++count;
    ss += delta * (scaled - mean);
  }
  return -largest - .5L * logl(ss / p->n);
}

/** @brief std::clamp(sinh(u), lower, upper) in long double. */
static long double clamped_power(const Profile* p, long double u) {
  const long double v = sinhl(u), lo = p->lower, hi = p->upper;
  const long double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static datamunge_status objective(void* context, double u, double* out) {
  const Profile* p = (const Profile*)context;
  *out = (double)asinhl(profile(p, clamped_power(p, (long double)u)));
  return DATAMUNGE_OK;
}

static datamunge_status fit_power(const double* sample, size_t n, double lower, double upper, Family family,
                                  datamunge_stats_FittedPowerTransform* out) {
  Profile p;
  double minimum, maximum, lambda;
  long double value;
  size_t i;
  int box_cox, e;
  datamunge_algorithms_GoldenRun run;
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(sample, n, 2));
  if (!isfinite(lower) || !isfinite(upper) || !(lower < upper))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power transform: search bounds must be finite and increasing");
  minimum = maximum = sample[0];
  for (i = 1; i < n; ++i) {
    if (sample[i] < minimum) minimum = sample[i];
    if (!(sample[i] < maximum)) maximum = sample[i];
  }
  box_cox = family == BOX_COX;
  if (minimum == maximum || (box_cox && minimum <= 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "power transform: need distinct observations, all positive for Box–Cox");
  p.center = 0;
  for (i = 0; i < n; ++i) {
    const long double v = sample[i];
    p.center += (box_cox ? logl(v) : copysignl(log1pl(fabsl(v)), v)) / n;
  }
  p.sample = sample;
  p.n = n;
  p.minimum = minimum;
  p.family = family;
  p.lower = lower;
  p.upper = upper;
  p.distances = (long double*)datamunge_alloc(n * sizeof(long double));
  if (!p.distances) return datamunge_error(DATAMUNGE_NO_MEMORY, "power transform: out of memory");
  status = datamunge_algorithms_golden_section_run(objective, &p, asinh(lower), asinh(upper), 1e-9, 500, &run);
  if (status != DATAMUNGE_OK) {
    datamunge_free(p.distances);
    return status;
  }
  lambda = (double)clamped_power(&p, (long double)run.result.argmax);
  value = profile(&p, lambda);
  for (e = 0; e < 2; ++e) {
    const double edge = e == 0 ? lower : upper;
    const long double candidate = profile(&p, edge);
    if (candidate >= value) {
      lambda = edge;
      value = candidate;
    }
  }
  datamunge_free(p.distances);
  out->family = family;
  out->lambda = lambda;
  DATAMUNGE_TRY(checked_double(value * n, &out->profile_log_likelihood));
  out->at_search_limit = lambda == lower || lambda == upper;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_box_cox(const double* x, size_t n, double lower, double upper,
                                             datamunge_stats_FittedPowerTransform* out) {
  datamunge_stats_FittedPowerTransform r = {BOX_COX, 0, 0, 0};
  DATAMUNGE_TRY(fit_power(x, n, lower, upper, BOX_COX, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_yeo_johnson(const double* x, size_t n, double lower, double upper,
                                                 datamunge_stats_FittedPowerTransform* out) {
  datamunge_stats_FittedPowerTransform r = {YEO_JOHNSON, 0, 0, 0};
  DATAMUNGE_TRY(fit_power(x, n, lower, upper, YEO_JOHNSON, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_FittedPowerTransform_apply(const datamunge_stats_FittedPowerTransform* t,
                                                            double value, double* out) {
  int box_cox, negative;
  long double x, power, log_base;
  double transformed = 0;
  DATAMUNGE_TRY(check_parameters(t->family, t->lambda));
  box_cox = t->family == BOX_COX;
  if (!isfinite(value) || (box_cox && value <= 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power transform: invalid observation");
  negative = !box_cox && value < 0;
  x = value;
  power = negative ? 2.L - t->lambda : t->lambda;
  if (!box_cox && power == 1) {
    *out = value;
    return DATAMUNGE_OK;
  }
  log_base = box_cox ? logl(x) : log1pl(fabsl(x));
  DATAMUNGE_TRY(checked_double(power == 1 ? x - 1 : power_value(log_base, power), &transformed));
  if (!(fmal(power, (long double)transformed, 1.L) > 0))
    return datamunge_error(DATAMUNGE_OVERFLOW, "power transform: result rounds outside the invertible range");
  *out = negative ? -transformed : transformed;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_FittedPowerTransform_inverse(const datamunge_stats_FittedPowerTransform* t,
                                                              double value, double* out) {
  int box_cox, negative;
  long double power, log_base = 0;
  double restored = 0;
  DATAMUNGE_TRY(check_parameters(t->family, t->lambda));
  if (!isfinite(value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power transform: transformed observation must be finite");
  box_cox = t->family == BOX_COX;
  negative = !box_cox && value < 0;
  power = negative ? 2.L - t->lambda : t->lambda;
  if (!box_cox && power == 1) {
    *out = value;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(inverse_log_base(negative ? -value : value, power, &log_base));
  if (!box_cox) return checked_double(negative ? -expm1l(log_base) : expm1l(log_base), out);
  DATAMUNGE_TRY(checked_double(expl(log_base), &restored));
  if (restored == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "power transform: inverse underflows the positive domain");
  *out = restored;
  return DATAMUNGE_OK;
}
