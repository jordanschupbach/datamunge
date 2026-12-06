/** @file control_chart.c
 *  @brief Control chart fitting, limit calculations and plot (C port of control_chart.cpp).
 */
#include <datamunge/stats/control_chart.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <math.h>
#include <string.h>

/* ------------------------------------------------------------------ helpers */

/** @brief Checks options and resolves the size of the fit prefix. */
static datamunge_status baseline_length(size_t size, datamunge_stats_ControlChartOptions options, size_t minimum,
                                        size_t* out) {
  const size_t n = options.baseline_size == 0 ? size : options.baseline_size;
  if (n < minimum || n > size || !(options.sigma_multiplier > 0) || !isfinite(options.sigma_multiplier))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: invalid baseline size or limit multiplier");
  *out = n;
  return DATAMUNGE_OK;
}

/** @brief Validates a nonempty, finite series of continuous observations. */
static datamunge_status validate_values(const double* values, size_t n) {
  size_t i;
  int ok = n > 0;
  for (i = 0; ok && i < n; ++i) ok = isfinite(values[i]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: observations must be nonempty and finite");
  return DATAMUNGE_OK;
}

/** @brief Validates process parameters for monitoring against a fixed baseline. */
static datamunge_status validate_known(double target, double sigma, double multiplier) {
  if (!isfinite(target) || !isfinite(sigma) || sigma <= 0 || !isfinite(multiplier) || multiplier <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: invalid target, scale or limit");
  return DATAMUNGE_OK;
}

/** @brief Starts an empty chart with room for @p capacity points. */
static datamunge_status chart_init(datamunge_stats_ControlChart* c, const char* title, const char* statistic,
                                   size_t capacity) {
  memset(c, 0, sizeof *c);
  c->title = title;
  c->statistic = statistic;
  if (capacity) {
    c->points = (datamunge_stats_ControlChartPoint*)datamunge_alloc(capacity * sizeof *c->points);
    if (!c->points) return datamunge_error(DATAMUNGE_NO_MEMORY, "control chart: out of memory");
    c->capacity = capacity;
  }
  return DATAMUNGE_OK;
}

/** @brief Whether a statistic or limit converts to a finite double. */
static int representable(long double x) {
  const long double max = DBL_MAX;
  return x >= -max && x <= max;
}

/** @brief Appends a checked statistic and limits, marking a strict limit violation. */
static datamunge_status append(datamunge_stats_ControlChart* c, size_t index, long double value, long double center,
                               long double lower, long double upper) {
  datamunge_stats_ControlChartPoint* p;
  double y, lo, hi;
  if (!representable(value) || !representable(center) || !representable(lower) || !representable(upper))
    return datamunge_error(DATAMUNGE_OVERFLOW, "control chart: statistic or limit is not finite");
  if (c->n_points == c->capacity) {
    const size_t cap = c->capacity ? 2 * c->capacity : 8;
    datamunge_stats_ControlChartPoint* grown =
        (datamunge_stats_ControlChartPoint*)datamunge_realloc(c->points, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "control chart: out of memory");
    c->points = grown;
    c->capacity = cap;
  }
  y = (double)value;
  lo = (double)lower;
  hi = (double)upper;
  p = &c->points[c->n_points++];
  p->index = index;
  p->value = y;
  p->center = (double)center;
  p->lower = lo;
  p->upper = hi;
  p->outside = y < lo || y > hi;
  return DATAMUNGE_OK;
}

/** @brief max(a, b) as std::max: a < b ? b : a. */
static long double maxl_(long double a, long double b) { return a < b ? b : a; }
/** @brief min(a, b) as std::min: b < a ? b : a. */
static long double minl_(long double a, long double b) { return b < a ? b : a; }

/** @brief Mean and standard deviation of the range (or SD) of standard Normal observations. */
typedef struct RangeMoments {
  long double mean; /**< Expected value (d2 or c4). */
  long double sd;   /**< Standard deviation (d3). */
} RangeMoments;

/** @brief Range moments for two observations, from a half-normal difference. */
static const RangeMoments pair_range = {1.12837916709551257L, 0.85250246642742171L};

/** @brief Normal range moments indexed by subgroup size minus two (NIST d2, d3). */
static const RangeMoments range_table[9] = {
    {1.12837916709551257L, 0.85250246642742171L}, {1.692569L, 0.888368L}, {2.058751L, 0.879808L},
    {2.325929L, 0.864082L}, {2.534413L, 0.848040L}, {2.704357L, 0.833205L},
    {2.847201L, 0.819831L}, {2.970026L, 0.807834L}, {3.077505L, 0.797050L}};

/** @brief Attribute model and units. */
typedef enum Attribute { ATTR_COUNT, ATTR_RATE, ATTR_PROPORTION, ATTR_DEFECTIVES } Attribute;

/** @brief Standard deviation of an attribute observation in plotted units. */
static long double standard_error(Attribute kind, long double denominator, long double rate) {
  const int binomial = kind == ATTR_PROPORTION || kind == ATTR_DEFECTIVES;
  const long double variance = binomial ? rate * (1 - rate) : rate;
  return kind == ATTR_DEFECTIVES ? sqrtl(variance * denominator) : sqrtl(variance / denominator);
}

/** @brief Fits and evaluates a Poisson, binomial or Laney attribute chart over long double denominators. */
static datamunge_status attribute_chart(const size_t* counts, size_t size, const long double* denominators,
                                        size_t n_denominators, datamunge_stats_ControlChartOptions options,
                                        Attribute kind, int laney, datamunge_stats_ControlChart* chart) {
  size_t n = 0, i;
  const int binomial = kind == ATTR_PROPORTION || kind == ATTR_DEFECTIVES;
  long double total_count = 0, total_exposure = 0, rate, scale = 1;
  DATAMUNGE_TRY(baseline_length(size, options, laney ? 2 : 1, &n));
  if (size != n_denominators)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: counts and denominators differ in length");
  for (i = 0; i < size; ++i) {
    const long double denominator = denominators[i];
    if (!isfinite(denominator) || denominator <= 0 || (binomial && (long double)counts[i] > denominator))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "control chart: invalid exposure, sample size or defective count");
    if (i < n) {
      total_count += counts[i];
      total_exposure += denominator;
    }
  }
  rate = total_count / total_exposure;
  if (laney) {
    long double moving_sum = 0, previous = 0;
    if (rate == 0 || (binomial && rate == 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Laney chart: baseline theoretical variance is zero");
    for (i = 0; i < n; ++i) {
      const long double d = denominators[i];
      const long double z = (counts[i] / d - rate) / standard_error(kind, d, rate);
      if (i > 0) moving_sum += fabsl(z - previous);
      previous = z;
    }
    scale = moving_sum / (n - 1) / pair_range.mean;
  }
  for (i = 0; i < size; ++i) {
    const long double d = denominators[i];
    const int count = kind == ATTR_COUNT || kind == ATTR_DEFECTIVES;
    const long double value = count ? (long double)counts[i] : counts[i] / d;
    const long double center = kind == ATTR_DEFECTIVES ? d * rate : rate;
    const long double delta = options.sigma_multiplier * scale * standard_error(kind, d, rate);
    const long double cap = kind == ATTR_PROPORTION ? 1.L : d;
    DATAMUNGE_TRY(append(chart, i + 1, value, center, maxl_(0.L, center - delta),
                         binomial ? minl_(cap, center + delta) : center + delta));
  }
  return DATAMUNGE_OK;
}

/** @brief Runs a chart builder into @p out, leaving it empty on failure. */
static datamunge_status finish(datamunge_status st, datamunge_stats_ControlChart* out) {
  if (st != DATAMUNGE_OK) datamunge_stats_ControlChart_clear(out);
  return st;
}

/** @brief Attribute chart with denominators given as size_t or double (or a constant). */
static datamunge_status attribute_entry(const size_t* counts, size_t n, const size_t* sizes, const double* exposure,
                                        size_t n_den, int constant, size_t constant_value,
                                        datamunge_stats_ControlChartOptions options, Attribute kind, int laney,
                                        const char* title, const char* statistic,
                                        datamunge_stats_ControlChart* out) {
  long double* den = NULL;
  size_t i;
  datamunge_status st = chart_init(out, title, statistic, 0);
  if (st != DATAMUNGE_OK) return st;
  if (n_den) {
    den = (long double*)datamunge_alloc(n_den * sizeof *den);
    if (!den) return datamunge_error(DATAMUNGE_NO_MEMORY, "control chart: out of memory");
    for (i = 0; i < n_den; ++i)
      den[i] = constant ? (long double)constant_value : sizes ? (long double)sizes[i] : (long double)exposure[i];
  }
  st = attribute_chart(counts, n, den, n_den, options, kind, laney, out);
  datamunge_free(den);
  return finish(st, out);
}

/** @brief Individuals or moving-range chart. */
static datamunge_status individuals_or_ranges(const double* values, size_t size,
                                              datamunge_stats_ControlChartOptions options, int ranges,
                                              datamunge_stats_ControlChart* result) {
  size_t n = 0, i;
  long double total, sum_ranges = 0, mr, scale, center, delta, lower;
  DATAMUNGE_TRY(validate_values(values, size));
  DATAMUNGE_TRY(baseline_length(size, options, 2, &n));
  total = values[0];
  for (i = 1; i < n; ++i) {
    total += values[i];
    sum_ranges += fabsl((long double)values[i] - values[i - 1]);
  }
  mr = sum_ranges / (n - 1);
  scale = mr / pair_range.mean;
  center = ranges ? mr : total / n;
  delta = options.sigma_multiplier * scale * (ranges ? pair_range.sd : 1);
  lower = ranges ? maxl_(0.L, center - delta) : center - delta;
  DATAMUNGE_TRY(chart_init(result, ranges ? "Moving-range chart" : "Individuals chart",
                           ranges ? "Moving range" : "Measurement", size));
  for (i = ranges ? 1 : 0; i < size; ++i) {
    const long double value = ranges ? fabsl((long double)values[i] - values[i - 1]) : (long double)values[i];
    DATAMUNGE_TRY(append(result, i + 1, value, center, lower, center + delta));
  }
  return DATAMUNGE_OK;
}

/** @brief Subgroup location and spread with Normal calibration factors. */
typedef struct Subgroup {
  size_t size;          /**< Number of observations. */
  long double mean;     /**< Mean. */
  long double spread;   /**< Range or sample SD. */
  RangeMoments factors; /**< Moments of spread at unit scale. */
} Subgroup;

/** @brief Mean and SD of a sample SD of n Normal observations at unit scale (c4 moments). */
static RangeMoments sd_moments(size_t n) {
  const long double df = (long double)(n - 1);
  const long double c4 = minl_(1.L, sqrtl(2 / df) * expl(lgammal((df + 1) / 2) - lgammal(df / 2)));
  RangeMoments r;
  r.mean = c4;
  r.sd = sqrtl((1 - c4) * (1 + c4));
  return r;
}

/** @brief Sample SD around a supplied mean (divisor n - 1). */
static long double sample_sd(const double* values, size_t n, ptrdiff_t stride, long double mean) {
  long double squared = 0;
  size_t i;
  for (i = 0; i < n; ++i) {
    const double value = values[(ptrdiff_t)i * stride];
    squared += (value - mean) * (value - mean);
  }
  return sqrtl(squared / (n - 1));
}

/** @brief Summarises one subgroup. */
static datamunge_status summarize_subgroup(datamunge_cvec_f64 g, int range, Subgroup* out) {
  const size_t n = g.size;
  long double mean = 0.L;
  size_t i;
  if (n < 2 || (range && n > 10)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: unsupported subgroup size");
  for (i = 0; i < n; ++i)
    if (!isfinite(g.data[(ptrdiff_t)i * g.stride]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: observations must be nonempty and finite");
  for (i = 0; i < n; ++i) mean += g.data[(ptrdiff_t)i * g.stride];
  mean /= n;
  out->size = n;
  out->mean = mean;
  if (range) {
    double lo = g.data[0], hi = g.data[0];
    for (i = 1; i < n; ++i) {
      const double v = g.data[(ptrdiff_t)i * g.stride];
      if (v < lo) lo = v;
      if (!(v < hi)) hi = v;
    }
    out->spread = (long double)hi - lo;
    out->factors = range_table[n - 2];
  } else {
    out->spread = sample_sd(g.data, n, g.stride, mean);
    out->factors = sd_moments(n);
  }
  return DATAMUNGE_OK;
}

/** @brief X-bar or subgroup dispersion chart. */
static datamunge_status subgroup_chart(const datamunge_cvec_f64* groups, size_t size,
                                       datamunge_stats_ControlChartOptions options, int range, int dispersion,
                                       const char* title, const char* statistic,
                                       datamunge_stats_ControlChart* result) {
  size_t n = 0, i;
  Subgroup* summaries;
  long double sum = 0, count = 0, spread = 0, correction = 0, target, sigma;
  datamunge_status st;
  DATAMUNGE_TRY(chart_init(result, title, statistic, 0));
  DATAMUNGE_TRY(baseline_length(size, options, 1, &n));
  summaries = (Subgroup*)datamunge_alloc(size * sizeof *summaries);
  if (!summaries) return datamunge_error(DATAMUNGE_NO_MEMORY, "control chart: out of memory");
  for (i = 0; i < size; ++i) {
    st = summarize_subgroup(groups[i], range, &summaries[i]);
    if (st != DATAMUNGE_OK) goto done;
  }
  for (i = 0; i < n; ++i) {
    const Subgroup* group = &summaries[i];
    sum += group->mean * group->size;
    count += group->size;
    spread += group->spread;
    correction += group->factors.mean;
  }
  target = sum / count;
  sigma = spread / correction;
  st = DATAMUNGE_OK;
  for (i = 0; i < size && st == DATAMUNGE_OK; ++i) {
    const Subgroup* group = &summaries[i];
    const long double center = dispersion ? sigma * group->factors.mean : target;
    const long double se = dispersion ? sigma * group->factors.sd : sigma / sqrtl((long double)group->size);
    const long double delta = options.sigma_multiplier * se;
    const long double lower = dispersion ? maxl_(0.L, center - delta) : center - delta;
    st = append(result, i + 1, dispersion ? group->spread : group->mean, center, lower, center + delta);
  }
done:
  datamunge_free(summaries);
  return st;
}

/** @brief One-sided Normal tail probability of a multiplier. */
static datamunge_status tail_probability(double k, long double* out) {
  /* sqrt(2) correctly rounded to long double (std::numbers::sqrt2_v<long double>). */
  const long double sqrt2 = 1.41421356237309504880168872420969807857L;
  const long double tail = erfcl((long double)k / sqrt2) / 2;
  if (tail == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: tail probability underflows");
  *out = tail;
  return DATAMUNGE_OK;
}

/** @brief Linear interpolation a + t (b - a), exact at the ends and monotone: the reference
 *         implementation of P0811R3 ("Well-behaved interpolation for numbers and pointers"),
 *         which std::lerp specifies. */
static long double lerp_ld(long double a, long double b, long double t) {
  long double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  if ((t > 1) == (b > a)) return b < x ? x : b;
  return b > x ? x : b;
}

/* ------------------------------------------------------------------ public API */

void datamunge_stats_ControlChart_clear(datamunge_stats_ControlChart* chart) {
  if (!chart) return;
  datamunge_free(chart->points);
  chart->points = NULL;
  chart->n_points = 0;
  chart->capacity = 0;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = 1.0;
  return c;
}

datamunge_status datamunge_stats_ControlChart_plot(datamunge_plot_PlotBuilder* p, datamunge_text title,
                                                  datamunge_text statistic,
                                                  const datamunge_stats_ControlChartPoint* points, size_t n) {
  double *buf, *x, *y, *center, *lower, *upper, *fx, *fy;
  size_t i, nf = 0, nl;
  datamunge_status st;
  double min_value, max_value, bottom, top, lmin, cmin, umax, cmax;
  long double span;
  const long double max = DBL_MAX;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Observation or subgroup")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, statistic));
  if (n == 0) return DATAMUNGE_OK;
  nl = n == 1 ? 2 : n;
  buf = (double*)datamunge_alloc((5 * nl + 2 * n) * sizeof *buf);
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "control chart: out of memory");
  x = buf, y = x + nl, center = y + nl, lower = center + nl, upper = lower + nl, fx = upper + nl, fy = fx + n;
  for (i = 0; i < n; ++i) {
    x[i] = (double)points[i].index;
    y[i] = points[i].value;
    center[i] = points[i].center;
    lower[i] = points[i].lower;
    upper[i] = points[i].upper;
    if (points[i].outside) fx[nf] = x[i], fy[nf] = y[i], ++nf;
  }
  if (n == 1) {
    const double x0 = x[0];
    x[0] = x0 - 0.35, x[1] = x0 + 0.35;
    center[1] = center[0], lower[1] = lower[0], upper[1] = upper[0];
  }
#define CHECK(expr)                     \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
  CHECK(datamunge_plot_line(p, x, nl, center, nl, datamunge_text_of("Center"), rgb(95, 95, 95), 2.0));
  CHECK(datamunge_plot_line(p, x, nl, lower, nl, datamunge_text_of("Lower limit"), rgb(180, 90, 40), 2.0));
  CHECK(datamunge_plot_line(p, x, nl, upper, nl, datamunge_text_of("Upper limit"), rgb(150, 65, 35), 2.0));
  if (n == 1) x[0] = (double)points[0].index;
  if (n > 1) CHECK(datamunge_plot_line(p, x, n, y, n, datamunge_text_n(NULL, 0), rgb(36, 105, 172), 1));
  CHECK(datamunge_plot_points(p, x, n, y, n, datamunge_text_of("Statistic"), rgb(36, 105, 172), 3));
  if (nf) CHECK(datamunge_plot_points(p, fx, nf, fy, nf, datamunge_text_of("Outside limits"), rgb(180, 44, 45), 5));
  /* Keep the automatic legend above the highest plotted point or limit. As std::minmax_element:
     the first smallest and the last largest statistic. */
  min_value = y[0], max_value = y[0];
  for (i = 1; i < n; ++i) {
    if (y[i] < min_value) min_value = y[i];
    if (!(y[i] < max_value)) max_value = y[i];
  }
  /* min_element / max_element: the first extreme. lower/center/upper have n (>= 1) leading entries. */
  lmin = lower[0], cmin = center[0], umax = upper[0], cmax = center[0];
  for (i = 1; i < n; ++i) {
    if (lower[i] < lmin) lmin = lower[i];
    if (center[i] < cmin) cmin = center[i];
    if (umax < upper[i]) umax = upper[i];
    if (cmax < center[i]) cmax = center[i];
  }
  /* std::min({a, b, c}) / std::max({a, b, c}): the first extreme in list order. */
  bottom = min_value;
  if (lmin < bottom) bottom = lmin;
  if (cmin < bottom) bottom = cmin;
  top = max_value;
  if (top < umax) top = umax;
  if (top < cmax) top = cmax;
  span = (long double)top - bottom;
  if (span > 0) {
    const long double lo = bottom - 0.08L * span, hi = top + 0.32L * span;
    CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), (double)(-max < lo ? lo : -max),
                                                   (double)(hi < max ? hi : max)));
  }
  st = DATAMUNGE_OK;
#undef CHECK
done:
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_stats_c_chart(const size_t* counts, size_t n, datamunge_stats_ControlChartOptions options,
                                        datamunge_stats_ControlChart* out) {
  return attribute_entry(counts, n, NULL, NULL, n, 1, 1, options, ATTR_COUNT, 0, "c-chart", "Defect count", out);
}

datamunge_status datamunge_stats_u_chart(const size_t* counts, size_t n, const double* exposure, size_t n_exposure,
                                        datamunge_stats_ControlChartOptions options,
                                        datamunge_stats_ControlChart* out) {
  return attribute_entry(counts, n, NULL, exposure, n_exposure, 0, 0, options, ATTR_RATE, 0, "u-chart",
                         "Defects per unit", out);
}

datamunge_status datamunge_stats_p_chart(const size_t* counts, size_t n, const size_t* sizes, size_t n_sizes,
                                        datamunge_stats_ControlChartOptions options,
                                        datamunge_stats_ControlChart* out) {
  return attribute_entry(counts, n, sizes, NULL, n_sizes, 0, 0, options, ATTR_PROPORTION, 0, "p-chart",
                         "Defective proportion", out);
}

datamunge_status datamunge_stats_np_chart(const size_t* counts, size_t n, size_t size,
                                         datamunge_stats_ControlChartOptions options,
                                         datamunge_stats_ControlChart* out) {
  return attribute_entry(counts, n, NULL, NULL, n, 1, size, options, ATTR_DEFECTIVES, 0, "np-chart",
                         "Defective units", out);
}

datamunge_status datamunge_stats_laney_p_chart(const size_t* counts, size_t n, const size_t* sizes, size_t n_sizes,
                                              datamunge_stats_ControlChartOptions options,
                                              datamunge_stats_ControlChart* out) {
  return attribute_entry(counts, n, sizes, NULL, n_sizes, 0, 0, options, ATTR_PROPORTION, 1,
                         "Laney p\xE2\x80\xB2 chart", "Defective proportion", out);
}

datamunge_status datamunge_stats_laney_u_chart(const size_t* counts, size_t n, const double* exposure,
                                              size_t n_exposure, datamunge_stats_ControlChartOptions options,
                                              datamunge_stats_ControlChart* out) {
  return attribute_entry(counts, n, NULL, exposure, n_exposure, 0, 0, options, ATTR_RATE, 1,
                         "Laney u\xE2\x80\xB2 chart", "Defects per unit", out);
}

datamunge_status datamunge_stats_individuals_chart(const double* values, size_t n,
                                                  datamunge_stats_ControlChartOptions options,
                                                  datamunge_stats_ControlChart* out) {
  memset(out, 0, sizeof *out);
  return finish(individuals_or_ranges(values, n, options, 0, out), out);
}

datamunge_status datamunge_stats_moving_range_chart(const double* values, size_t n,
                                                   datamunge_stats_ControlChartOptions options,
                                                   datamunge_stats_ControlChart* out) {
  memset(out, 0, sizeof *out);
  return finish(individuals_or_ranges(values, n, options, 1, out), out);
}

datamunge_status datamunge_stats_xbar_chart(const datamunge_cvec_f64* groups, size_t n,
                                           datamunge_stats_ControlChartOptions options,
                                           datamunge_stats_ControlChart* out) {
  return finish(subgroup_chart(groups, n, options, 1, 0, "X-bar chart (range estimate)", "Subgroup mean", out), out);
}

datamunge_status datamunge_stats_r_chart(const datamunge_cvec_f64* groups, size_t n,
                                        datamunge_stats_ControlChartOptions options,
                                        datamunge_stats_ControlChart* out) {
  return finish(subgroup_chart(groups, n, options, 1, 1, "R-chart", "Subgroup range", out), out);
}

datamunge_status datamunge_stats_xbar_s_chart(const datamunge_cvec_f64* groups, size_t n,
                                             datamunge_stats_ControlChartOptions options,
                                             datamunge_stats_ControlChart* out) {
  return finish(subgroup_chart(groups, n, options, 0, 0, "X-bar chart (SD estimate)", "Subgroup mean", out), out);
}

datamunge_status datamunge_stats_s_chart(const datamunge_cvec_f64* groups, size_t n,
                                        datamunge_stats_ControlChartOptions options,
                                        datamunge_stats_ControlChart* out) {
  return finish(subgroup_chart(groups, n, options, 0, 1, "S-chart", "Subgroup standard deviation", out), out);
}

/** @brief EWMA chart body. */
static datamunge_status ewma(const double* values, size_t n, double target, double sigma, double lambda, double k,
                             datamunge_stats_ControlChart* result) {
  long double weight, z, variance_factor = 0;
  size_t i;
  DATAMUNGE_TRY(validate_values(values, n));
  DATAMUNGE_TRY(validate_known(target, sigma, k));
  if (!(lambda > 0 && lambda <= 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EWMA chart: lambda must be in (0, 1]");
  weight = lambda;
  z = target;
  DATAMUNGE_TRY(chart_init(result, "EWMA chart", "Exponentially weighted mean", n));
  for (i = 0; i < n; ++i) {
    long double delta;
    z = lerp_ld(z, (long double)values[i], weight);
    variance_factor = weight * weight + (1 - weight) * (1 - weight) * variance_factor;
    delta = (long double)k * sigma * sqrtl(variance_factor);
    DATAMUNGE_TRY(append(result, i + 1, z, target, target - delta, target + delta));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ewma_chart(const double* values, size_t n, double target, double sigma,
                                           double lambda, double k, datamunge_stats_ControlChart* out) {
  memset(out, 0, sizeof *out);
  return finish(ewma(values, n, target, sigma, lambda, k, out), out);
}

/** @brief Moving average chart body. */
static datamunge_status moving_average(const double* values, size_t n, size_t window, double target, double sigma,
                                       double k, datamunge_stats_ControlChart* result) {
  long double delta, sum = 0;
  size_t i;
  DATAMUNGE_TRY(validate_values(values, n));
  DATAMUNGE_TRY(validate_known(target, sigma, k));
  if (window == 0 || window > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "moving average chart: invalid window");
  delta = (long double)k * sigma / sqrtl((long double)window);
  DATAMUNGE_TRY(chart_init(result, "Moving average chart", "Trailing mean", n - window + 1));
  for (i = 0; i < n; ++i) {
    sum += values[i];
    if (i >= window) sum -= values[i - window];
    if (i >= window - 1) DATAMUNGE_TRY(append(result, i + 1, sum / window, target, target - delta, target + delta));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_moving_average_chart(const double* values, size_t n, size_t window, double target,
                                                     double sigma, double k, datamunge_stats_ControlChart* out) {
  memset(out, 0, sizeof *out);
  return finish(moving_average(values, n, window, target, sigma, k, out), out);
}

/** @brief Moving SD chart body. */
static datamunge_status moving_sd(const double* values, size_t n, size_t window, double sigma, double k,
                                  datamunge_stats_ControlChart* result) {
  RangeMoments moments;
  long double center, delta;
  size_t i, j;
  DATAMUNGE_TRY(validate_values(values, n));
  DATAMUNGE_TRY(validate_known(0, sigma, k));
  if (window < 2 || window > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "moving SD chart: invalid window");
  moments = sd_moments(window);
  center = sigma * moments.mean;
  delta = (long double)k * sigma * moments.sd;
  DATAMUNGE_TRY(chart_init(result, "Moving SD chart", "Trailing sample standard deviation", n - window + 1));
  for (i = window; i <= n; ++i) {
    const double* sample = values + (i - window);
    long double mean = 0.L;
    for (j = 0; j < window; ++j) mean += sample[j];
    mean /= window;
    DATAMUNGE_TRY(append(result, i, sample_sd(sample, window, 1, mean), center, maxl_(0.L, center - delta),
                         center + delta));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_moving_sd_chart(const double* values, size_t n, size_t window, double sigma,
                                                double k, datamunge_stats_ControlChart* out) {
  memset(out, 0, sizeof *out);
  return finish(moving_sd(values, n, window, sigma, k, out), out);
}

/** @brief CUSUM chart body. */
static datamunge_status cusum(const double* values, size_t n, double target, double sigma, double reference,
                              double decision, datamunge_stats_ControlChart* up, datamunge_stats_ControlChart* down) {
  long double positive = 0, negative = 0;
  size_t i;
  DATAMUNGE_TRY(validate_values(values, n));
  DATAMUNGE_TRY(validate_known(target, sigma, decision));
  if (!isfinite(reference) || reference < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CUSUM chart: invalid reference");
  DATAMUNGE_TRY(chart_init(up, "Upward CUSUM", "Standardized cumulative sum", n));
  DATAMUNGE_TRY(chart_init(down, "Downward CUSUM", "Standardized cumulative sum", n));
  for (i = 0; i < n; ++i) {
    const long double z = ((long double)values[i] - target) / sigma;
    positive = maxl_(0.L, positive + z - reference);
    negative = maxl_(0.L, negative - z - reference);
    DATAMUNGE_TRY(append(up, i + 1, positive, 0, 0, decision));
    DATAMUNGE_TRY(append(down, i + 1, negative, 0, 0, decision));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cusum_chart(const double* values, size_t n, double target, double sigma,
                                            double reference, double decision, datamunge_stats_ControlChart* up,
                                            datamunge_stats_ControlChart* down) {
  datamunge_status st;
  memset(up, 0, sizeof *up);
  memset(down, 0, sizeof *down);
  st = cusum(values, n, target, sigma, reference, decision, up, down);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_ControlChart_clear(up);
    datamunge_stats_ControlChart_clear(down);
  }
  return st;
}

/** @brief g-chart body. */
static datamunge_status g_chart(const size_t* gaps, size_t size, datamunge_stats_ControlChartOptions options,
                                datamunge_stats_ControlChart* result) {
  size_t n = 0, i;
  long double mean = 0.L, tail = 0, center = 0, lower = 0, upper = 0;
  DATAMUNGE_TRY(baseline_length(size, options, 1, &n));
  for (i = 0; i < n; ++i) mean += gaps[i];
  mean /= n;
  DATAMUNGE_TRY(tail_probability(options.sigma_multiplier, &tail));
  if (mean > 0) {
    const long double log_survival = -log1pl(1 / mean);
    center = maxl_(0.L, ceill(logl(0.5L) / log_survival) - 1);
    lower = maxl_(0.L, floorl(log1pl(-tail) / log_survival));
    upper = maxl_(0.L, ceill(logl(tail) / log_survival) - 1);
  }
  DATAMUNGE_TRY(chart_init(result, "g-chart", "Non-events between events", size));
  for (i = 0; i < size; ++i) DATAMUNGE_TRY(append(result, i + 1, (long double)gaps[i], center, lower, upper));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_g_chart(const size_t* gaps, size_t n, datamunge_stats_ControlChartOptions options,
                                        datamunge_stats_ControlChart* out) {
  memset(out, 0, sizeof *out);
  return finish(g_chart(gaps, n, options, out), out);
}

/** @brief t-chart body. */
static datamunge_status t_chart(const double* intervals, size_t size, datamunge_stats_ControlChartOptions options,
                                datamunge_stats_ControlChart* result) {
  size_t n = 0, i;
  long double mean = 0.L, tail = 0, center, lower, upper;
  DATAMUNGE_TRY(baseline_length(size, options, 1, &n));
  for (i = 0; i < size; ++i)
    if (!(isfinite(intervals[i]) && intervals[i] > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "t-chart: durations must be positive and finite");
  for (i = 0; i < n; ++i) mean += intervals[i];
  mean /= n;
  DATAMUNGE_TRY(tail_probability(options.sigma_multiplier, &tail));
  center = mean * logl(2.L);
  lower = -mean * log1pl(-tail);
  upper = -mean * logl(tail);
  DATAMUNGE_TRY(chart_init(result, "t-chart", "Time between events", size));
  for (i = 0; i < size; ++i) DATAMUNGE_TRY(append(result, i + 1, intervals[i], center, lower, upper));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_t_chart(const double* intervals, size_t n, datamunge_stats_ControlChartOptions options,
                                        datamunge_stats_ControlChart* out) {
  memset(out, 0, sizeof *out);
  return finish(t_chart(intervals, n, options, out), out);
}

/** @brief Hotelling chart body; @p scratch holds dim*dim + dim*dim + dim long doubles. */
static datamunge_status hotelling(const datamunge_cvec_f64* observations, size_t nobs, const double* target,
                                  size_t dim, datamunge_cmat_f64 cov, double alpha, long double* scratch,
                                  datamunge_stats_ControlChart* result) {
  long double *a = scratch, *L = scratch + dim * dim, *whitened = L + dim * dim;
  size_t i, j, k;
  int ok = 0;
  double upper;
  for (i = 0; i < dim; ++i)
    for (j = 0; j < dim; ++j) {
      const double cij = cov.data[(ptrdiff_t)i * cov.row_stride + (ptrdiff_t)j * cov.col_stride];
      const double cji = cov.data[(ptrdiff_t)j * cov.row_stride + (ptrdiff_t)i * cov.col_stride];
      if (!isfinite(cij) || cij != cji)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling chart: covariance must be finite and symmetric");
      a[i * dim + j] = cij;
    }
  for (i = 0; i < dim * dim; ++i) L[i] = 0;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(a, dim, dim), datamunge_mat_ld_of(L, dim, dim), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling chart: covariance must be positive definite");
  DATAMUNGE_TRY(datamunge_random_chi_squared_quantile(1 - alpha, (double)dim, &upper));
  DATAMUNGE_TRY(chart_init(result, "Hotelling T\xC2\xB2 chart", "Squared Mahalanobis distance", nobs));
  for (i = 0; i < nobs; ++i) {
    const datamunge_cvec_f64 row = observations[i];
    long double distance = 0;
    if (row.size != dim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling chart: observation dimension mismatch");
    for (j = 0; j < dim; ++j)
      if (!isfinite(row.data[(ptrdiff_t)j * row.stride]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "control chart: observations must be nonempty and finite");
    for (j = 0; j < dim; ++j) {
      /* Solve Lz = x - target. The statistic is the squared norm of z. */
      long double residual = (long double)row.data[(ptrdiff_t)j * row.stride] - target[j];
      for (k = 0; k < j; ++k) residual -= L[j * dim + k] * whitened[k];
      whitened[j] = residual / L[j * dim + j];
      distance += whitened[j] * whitened[j];
    }
    DATAMUNGE_TRY(append(result, i + 1, distance, (long double)dim, 0, upper));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_hotelling_t2_chart(const datamunge_cvec_f64* observations, size_t n,
                                                   const double* target, size_t dim, datamunge_cmat_f64 covariance,
                                                   double alpha, datamunge_stats_ControlChart* out) {
  long double* scratch;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate_values(target, dim));
  if (n == 0 || covariance.rows != dim || covariance.cols != dim || !(alpha > 0 && alpha < 1 && 1 - alpha < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hotelling chart: invalid data, covariance shape or alpha");
  scratch = (long double*)datamunge_alloc((2 * dim * dim + dim) * sizeof *scratch);
  if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "control chart: out of memory");
  st = hotelling(observations, n, target, dim, covariance, alpha, scratch, out);
  datamunge_free(scratch);
  return finish(st, out);
}
