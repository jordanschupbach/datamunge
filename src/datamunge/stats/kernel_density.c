/** @file kernel_density.c
 *  @brief Gaussian mixture evaluation and unbinned bandwidth objectives.
 */
#include <datamunge/stats/kernel_density.h>

#include <datamunge/algorithms/bisection.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/robust_summary.h>

#include <math.h>

/* std::numbers::inv_sqrtpi_v<long double> and sqrt2_v<long double>. */
#define INV_SQRTPI_L 0.564189583547756286948079451560772586L
#define SQRT2_L 1.414213562373095048801688724209698079L

/* Inverse square root of two and the standard normal density at zero. */
static const long double inverse_root_two = 1 / SQRT2_L;
static const long double normal_peak = INV_SQRTPI_L * (1 / SQRT2_L);

/* Standard normal probability between standardized endpoints. */
static long double normal_interval(long double lower, long double upper, long double width) {
  /* With very close endpoints, the midpoint rule avoids cancellation in tail differences. */
  const long double center = lower + width / 2;
  if (width * (1 + fabsl(center)) < 1e-6L) return normal_peak * expl(-.5L * center * center) * width;
  if (lower > -1 && upper < 1) return .5L * (erfl(upper * inverse_root_two) - erfl(lower * inverse_root_two));
  if (lower >= 0) return .5L * (erfcl(lower * inverse_root_two) - erfcl(upper * inverse_root_two));
  if (upper <= 0) return .5L * (erfcl(-upper * inverse_root_two) - erfcl(-lower * inverse_root_two));
  return .5L * (erfl(upper * inverse_root_two) - erfl(lower * inverse_root_two));
}

typedef long double (*pair_kernel)(const void* ctx, long double squared);

/* Sum of a kernel of squared standardized differences over the strict lower triangle of pairs. */
static long double pair_sum(const double* sample, size_t n, long double h, pair_kernel kernel, const void* ctx) {
  long double sum = 0;
  size_t i, j;
  for (i = 1; i < n; ++i)
    for (j = 0; j < i; ++j) {
      const long double z = ((long double)sample[i] - sample[j]) / h;
      sum += kernel(ctx, z * z);
    }
  return sum;
}

/* Hermite factor of the fourth or sixth Gaussian derivative times its Gaussian multiplier. */
static long double pilot_kernel(const void* ctx, long double squared) {
  const int order = *(const int*)ctx;
  long double hermite;
  if (squared > 10000) return 0.0L;
  hermite = order == 4 ? (squared - 6) * squared + 3 : ((squared - 15) * squared + 45) * squared - 15;
  return expl(-squared / 2) * hermite;
}

/* Gaussian-smoothed density derivative functional at a pilot bandwidth (scaled coordinates). */
static long double pilot_derivative(const double* sample, size_t count, long double scale, long double h, int order) {
  const long double n = (long double)count;
  const long double sum = n * pilot_kernel(&order, 0) + 2 * pair_sum(sample, count, scale * h, pilot_kernel, &order);
  return normal_peak * sum / (n * (n - 1) * powl(h, (long double)(order + 1)));
}

typedef struct lscv_weights {
  long double convolution;
  long double leave_one_out;
} lscv_weights;

static long double lscv_kernel(const void* ctx, long double d) {
  const lscv_weights* w = (const lscv_weights*)ctx;
  const long double e = expl(-d / 4);
  return e * (w->convolution - w->leave_one_out * e);
}

static long double lscv_slope_kernel(const void* ctx, long double d) {
  const lscv_weights* w = (const lscv_weights*)ctx;
  const long double e = expl(-d / 4);
  if (d > 10000) return 0.0L;
  return e * (w->convolution * (d / 2 - 1) - w->leave_one_out * e * (d - 1));
}

/* Objective times scale, or (slope) its log-bandwidth slope times scale and h. */
static long double lscv_terms(const double* sample, size_t count, long double scale, long double h, int slope) {
  const long double n = (long double)count;
  lscv_weights w;
  long double diagonal;
  w.convolution = INV_SQRTPI_L / (n * n);
  w.leave_one_out = 4 * normal_peak / (n * (n - 1));
  diagonal = INV_SQRTPI_L / (2 * n);
  if (slope) return -diagonal + pair_sum(sample, count, scale * h, lscv_slope_kernel, &w);
  return (diagonal + pair_sum(sample, count, scale * h, lscv_kernel, &w)) / h;
}

/* A computed bandwidth must be a positive finite double. */
static datamunge_status checked_bandwidth(long double h, double* out) {
  const double result = (double)h;
  if (!(result > 0 && isfinite(result)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "kernel density: selected bandwidth out of range");
  *out = result;
  return DATAMUNGE_OK;
}

/* Sample standard deviation with exact zero for constant input. */
static datamunge_status sample_standard_deviation(const double* sample, size_t n, long double* out) {
  datamunge_stats_TestMoments moments;
  size_t i;
  int constant = 1;
  DATAMUNGE_TRY(datamunge_stats_detail_test_moments(sample, n, &moments));
  for (i = 0; i < n && constant; ++i) constant = sample[i] == sample[0];
  *out = constant ? 0 : sqrtl(moments.variance);
  return DATAMUNGE_OK;
}

static int outside(const datamunge_stats_KdeBoundary* b, double v) {
  return b->lower ? v < b->location : v > b->location;
}

datamunge_status datamunge_stats_gaussian_kde_check(const double* sample, size_t n, double bandwidth,
                                                    const datamunge_stats_KdeBoundary* boundary) {
  size_t i;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(sample, n, 1));
  if (!(bandwidth > 0 && isfinite(bandwidth)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel density: bandwidth must be positive and finite");
  if (boundary && !isfinite(boundary->location))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel density: boundary must be finite");
  if (boundary)
    for (i = 0; i < n; ++i)
      if (outside(boundary, sample[i]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel density: observation outside the support");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gaussian_kde_density(const double* sample, size_t n, double bandwidth,
                                                      const datamunge_stats_KdeBoundary* boundary, double value,
                                                      double* out) {
  long double point, sum = 0;
  size_t i;
  if (isnan(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel density: invalid coordinate");
  if (isinf(value) || (boundary && outside(boundary, value))) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  point = value;
  for (i = 0; i < n; ++i) {
    const long double center = sample[i];
    const long double z = (point - center) / bandwidth;
    sum += expl(-.5L * z * z);
    if (boundary) {
      const long double reflected = ((point - boundary->location) + (center - boundary->location)) / bandwidth;
      sum += expl(-.5L * reflected * reflected);
    }
  }
  *out = (double)((sum / (long double)n) * normal_peak / bandwidth);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gaussian_kde_probability(const double* sample, size_t n, double bandwidth,
                                                          const datamunge_stats_KdeBoundary* boundary, double lower,
                                                          double upper, double* out) {
  long double sum = 0, lo, hi, width, mean, t;
  size_t i;
  if (!(lower <= upper)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel density: invalid interval");
  if (boundary) {
    if (boundary->lower)
      lower = lower < boundary->location ? boundary->location : lower; /* std::max */
    else
      upper = boundary->location < upper ? boundary->location : upper; /* std::min */
  }
  if (lower >= upper) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  lo = lower;
  hi = upper;
  width = (hi - lo) / bandwidth;
  for (i = 0; i < n; ++i) {
    const long double center = sample[i];
    sum += normal_interval((lo - center) / bandwidth, (hi - center) / bandwidth, width);
    if (boundary) {
      const long double b = boundary->location;
      const long double displaced_center = center - b;
      sum += normal_interval(((lo - b) + displaced_center) / bandwidth, ((hi - b) + displaced_center) / bandwidth,
                             width);
    }
  }
  mean = sum / (long double)n;
  t = mean < 0.0L ? 0.0L : mean; /* std::clamp(mean, 0, 1) */
  *out = (double)(1.0L < t ? 1.0L : t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_kde_sheather_jones_bandwidth(const double* sample, size_t count, double* out) {
  static const double probabilities[2] = {.25, .75};
  double quartiles[2];
  long double sd, iqr, scale, n, sixth, fourth;
  DATAMUNGE_TRY(sample_standard_deviation(sample, count, &sd));
  DATAMUNGE_TRY(datamunge_stats_sample_quantiles(sample, count, probabilities, 2, 7, quartiles));
  iqr = ((long double)quartiles[1] - quartiles[0]) / 1.349L;
  scale = iqr > 0 ? (iqr < sd ? iqr : sd) : sd;
  if (!(scale > 0 && isfinite(scale)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Sheather\xE2\x80\x93Jones bandwidth: sample must have positive finite spread");
  n = (long double)count;
  sixth = -pilot_derivative(sample, count, scale, 1.23L * powl(n, -1.0L / 9), 6);
  if (!(sixth > 0 && isfinite(sixth)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Sheather\xE2\x80\x93Jones bandwidth: invalid sixth-derivative pilot");
  fourth = pilot_derivative(sample, count, scale, powl(2.394L / (n * sixth), 1.0L / 7), 4);
  if (!(fourth > 0 && isfinite(fourth)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Sheather\xE2\x80\x93Jones bandwidth: invalid fourth-derivative pilot");
  return checked_bandwidth(scale * powl(INV_SQRTPI_L / (2 * n * fourth), .2L), out);
}

/* std::lerp(a, b, t) for doubles, written from the specification in P0811R3 (exact at t = 0 and
 * t = 1, monotonic in t, and bounded by b when extrapolating). */
static double lerp_p0811(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  if ((t > 1) == (b > a)) return b < x ? x : b;
  return x < b ? x : b;
}

typedef struct lscv_context {
  const double* sample;
  size_t n;
  long double scale, lo, hi;
} lscv_context;

static long double scaled_bandwidth(const lscv_context* c, double log_h) {
  const long double v = expl((long double)log_h);
  const long double t = v < c->lo ? c->lo : v;
  return c->hi < t ? c->hi : t;
}

static datamunge_status lscv_slope(void* context, double log_h, double* out) {
  const lscv_context* c = (const lscv_context*)context;
  *out = (double)lscv_terms(c->sample, c->n, c->scale, scaled_bandwidth(c, log_h), 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_kde_lscv_bandwidth(const double* sample, size_t n, const double* range,
                                                    datamunge_stats_KdeLscvResult* out) {
  enum { subdivisions = 64 };
  lscv_context c;
  long double sd, upper_default, best_score, h, score;
  double lower_log, upper_log, best_log, previous, previous_slope, bandwidth = 0;
  int i, at_boundary;
  DATAMUNGE_TRY(sample_standard_deviation(sample, n, &sd));
  if (range && !(range[0] > 0 && range[0] < range[1] && isfinite(range[1])))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LSCV bandwidth: require positive finite ordered endpoints");
  if (!range && !(sd > 0 && isfinite(sd)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "LSCV bandwidth: explicit search interval required for zero or nonfinite spread");
  c.sample = sample;
  c.n = n;
  c.scale = range ? (long double)range[0] : sd;
  upper_default = 1.144L * powl((long double)n, -.2L);
  c.lo = range ? range[0] / c.scale : .1L * upper_default;
  c.hi = range ? range[1] / c.scale : upper_default;
  lower_log = (double)logl(c.lo);
  upper_log = (double)logl(c.hi);

  best_log = lower_log;
  best_score = lscv_terms(sample, n, c.scale, c.lo, 0);
  score = lscv_terms(sample, n, c.scale, scaled_bandwidth(&c, upper_log), 0);
  if (score < best_score) {
    best_log = upper_log;
    best_score = score;
  }
  previous = lower_log;
  DATAMUNGE_TRY(lscv_slope(&c, previous, &previous_slope));
  for (i = 1; i <= subdivisions; ++i) {
    const double current = lerp_p0811(lower_log, upper_log, (double)i / subdivisions);
    double current_slope;
    DATAMUNGE_TRY(lscv_slope(&c, current, &current_slope));
    if (previous_slope < 0 && current_slope >= 0) {
      datamunge_algorithms_BisectionOptions opt;
      datamunge_algorithms_BisectionTrace bracket;
      double root;
      opt.x_tolerance = 1e-12;
      opt.residual_tolerance = 0;
      opt.max_iterations = 60;
      DATAMUNGE_TRY(datamunge_algorithms_bisection_trace(lscv_slope, &c, previous, current, opt, 0, &bracket));
      root = bracket.result.root;
      datamunge_algorithms_BisectionTrace_free(&bracket);
      score = lscv_terms(sample, n, c.scale, scaled_bandwidth(&c, root), 0);
      if (score < best_score) {
        best_log = root;
        best_score = score;
      }
    }
    previous = current;
    previous_slope = current_slope;
  }
  at_boundary = best_log == lower_log || best_log == upper_log;
  h = scaled_bandwidth(&c, best_log);
  DATAMUNGE_TRY(checked_bandwidth(c.scale * h, &bandwidth));
  if (range && at_boundary) bandwidth = best_log == lower_log ? range[0] : range[1];
  h = bandwidth / c.scale;
  score = lscv_terms(sample, n, c.scale, h, 0) / c.scale;
  out->bandwidth = bandwidth;
  out->objective = (double)score;
  out->at_boundary = at_boundary;
  return DATAMUNGE_OK;
}
