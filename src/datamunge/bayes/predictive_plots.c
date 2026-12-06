/** @file predictive_plots.c
 *  @brief Predictive checks, calibration and comparison layers for C plot builders.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/predictive_plots.h>
#include <datamunge/bayes/sbc.h>
#include <datamunge/plot/density_layers.h>
#include <datamunge/random/distributions.h>

#include "../stats/detail/model_plot_helpers.h"

#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Status for invalid plotting input. */
static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

/** @brief Status for unaddressable plot storage. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Predictive plot: too many values");
}

/** @brief Status for a failed scratch allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Predictive plot: out of memory");
}

/** @brief Lesser operand, retaining the first on a tie or unordered comparison. */
static double minimum(double a, double b) { return b < a ? b : a; }

/** @brief Greater operand, retaining the first on a tie or unordered comparison. */
static double maximum(double a, double b) { return a < b ? b : a; }

/** @brief Replaces opacity, keeping the RGB channels. */
static datamunge_plot_RGB opacity(datamunge_plot_RGB color, double alpha) {
  color.alpha = alpha;
  return color;
}

/** @brief Locale-neutral annotations with the original C++ nearest-rounding format. */
static void appendf(datamunge_text_buffer* out, const char* format, ...) {
  va_list args;
  va_start(args, format);
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_vappendf(out, format, args);
  if (restore) (void)fesetround(rounding);
  va_end(args);
}

/** @brief Borrows a finished text buffer as a view. */
static datamunge_text text(const datamunge_text_buffer* b) { return datamunge_text_n(b->data, b->size); }

/** @brief Sets the plot title, subtitle and axis captions in order. */
static datamunge_status captions(datamunge_plot_PlotBuilder* plot, datamunge_text title,
    const datamunge_text_buffer* subtitle, datamunge_text x, datamunge_text y) {
  if (subtitle->failed) return no_memory();
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, text(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

/** @brief Sets the title and axes when only the subtitle was constructed dynamically. */
static datamunge_status named(datamunge_plot_PlotBuilder* plot, const char* title,
    const datamunge_text_buffer* subtitle, const char* x, const char* y) {
  return captions(plot, datamunge_text_of(title), subtitle, datamunge_text_of(x), datamunge_text_of(y));
}

/** @brief Checks observed and replicate dimensions, retaining the public validation order. */
static datamunge_status check_replicates(const datamunge_bayes_PredictiveData* data, const char* who) {
  if (!data || data->observations.size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least 2 observations", who);
  if (!data->replicate_count || !data->replicates)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need replicated datasets", who);
  for (size_t r = 0; r < data->replicate_count; ++r)
    if (!data->observations.data || !data->replicates[r].data || data->replicates[r].size != data->observations.size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: replicates must match the data length", who);
  return DATAMUNGE_OK;
}

/** @brief Finite values in ascending order, then NaNs. */
static int compare_double(const void* lhs, const void* rhs) {
  const double a = *(const double*)lhs, b = *(const double*)rhs;
  if (a < b) return -1;
  if (b < a) return 1;
  return (isnan(a) != 0) - (isnan(b) != 0);
}

/** @brief Ranks rounded counts without subtracting potentially distant integers. */
static int compare_long(const void* lhs, const void* rhs) {
  const long a = *(const long*)lhs, b = *(const long*)rhs;
  return (a > b) - (a < b);
}

/** @brief The original linear interpolation of a nonempty sorted sample. */
static double sorted_quantile(const double* values, size_t n, double probability) {
  const double position = probability * (double)(n - 1);
  const size_t i = (size_t)position;
  return i + 1 < n ? values[i] + (position - (double)i) * (values[i + 1] - values[i]) : values[i];
}

/** @brief Copies a borrowed, potentially strided numeric vector. */
static void copy(double* dest, datamunge_cvec_f64 source) {
  if (source.stride == 1 && source.size) memcpy(dest, source.data, source.size * sizeof *dest);
  else for (size_t i = 0; i < source.size; ++i) dest[i] = datamunge_cvec_f64_get(source, i);
}

/** @brief Adds one filled quadrilateral from the four literal coordinates. */
static datamunge_status quad(datamunge_plot_PlotBuilder* plot, double a, double b, double lo, double hi,
                            datamunge_plot_RGB color) {
  const double x[] = {a, b, b, a}, y[] = {lo, lo, hi, hi};
  return datamunge_plot_polygon(plot, x, 4, y, 4, color, true);
}

/** @brief Draws one vertical range for each position. */
static datamunge_status ranges(datamunge_plot_PlotBuilder* plot, const double* x, const double* lo,
    const double* hi, size_t n, datamunge_plot_RGB color, double width) {
  return datamunge_plot_segments(plot, x, n, lo, n, x, n, hi, n, color, width);
}

/** @brief Converts, validates and sorts one row of rounded count data. */
static datamunge_status count_row(long* dest, datamunge_cvec_f64 values) {
  const double upper = (double)(LONG_MAX / 2 + 1) * 2;
  for (size_t i = 0; i < values.size; ++i) {
    const double v = datamunge_cvec_f64_get(values, i);
    const double rounded = round(v);
    if (!(rounded >= (double)LONG_MIN && rounded < upper))
      return invalid("plot_ppc_density: counts must round to representable integers");
    dest[i] = (long)rounded;
  }
  qsort(dest, values.size, sizeof *dest, compare_long);
  return DATAMUNGE_OK;
}

/** @brief Returns the first index after all counts equal to the current ordered value. */
static size_t count_end(const long* row, size_t size, size_t start, long value) {
  while (start < size && row[start] == value) ++start;
  return start;
}

/** @brief Draws observed frequencies and quantiles of replicate frequencies over the count range. */
static datamunge_status count_layers(datamunge_plot_PlotBuilder* plot, const long* values, const long* observed,
    size_t n, size_t m, long lo, size_t span, size_t* positions, double* shares, double* coordinates) {
  double* med = coordinates + span, *lower = med + span, *upper = lower + span;
  double top = 0;
  size_t obs = 0;
  const double unit = 1.0 / (double)n;
  long value = lo;
  for (size_t i = 0; i < span; ++i) {
    const size_t end = count_end(observed, n, obs, value);
    double ob = 0;
    while (obs < end) {
      ob += unit;
      ++obs;
    }
    for (size_t r = 0; r < m; ++r) {
      const size_t after = count_end(values + r * n, n, positions[r], value);
      shares[r] = (double)(after - positions[r]) / (double)n;
      positions[r] = after;
    }
    qsort(shares, m, sizeof *shares, compare_double);
    coordinates[i] = (double)value;
    med[i] = sorted_quantile(shares, m, 0.5);
    lower[i] = sorted_quantile(shares, m, 0.05);
    upper[i] = sorted_quantile(shares, m, 0.95);
    top = maximum(maximum(top, ob), upper[i]);
    if (ob > 0) DATAMUNGE_TRY(quad(plot, (double)value - 0.4, (double)value + 0.4, 0, ob,
        ((datamunge_plot_RGB){191, 219, 254, 1})));
    if (i + 1 < span) ++value;
  }
  DATAMUNGE_TRY(ranges(plot, coordinates, lower, upper, span, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 1.6));
  DATAMUNGE_TRY(datamunge_plot_points(plot, coordinates, span, med, span, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 4.5));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "bars: observed; points: replicated median, 90%% interval (%zu)", m);
  const datamunge_status status = named(plot, "Posterior predictive check", &subtitle, "Value", "Share of observations");
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, top * 1.1);
}

/** @brief Prepares the pooled cutoff and a packed array of sorted discrete draws. */
static datamunge_status discrete_density(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_PredictiveData* data) {
  const size_t n = data->observations.size, m = data->replicate_count;
  if (m >= SIZE_MAX / sizeof(long) / n || m > SIZE_MAX / sizeof(double) / n) return too_large();
  long* values = datamunge_alloc((m + 1) * n * sizeof *values);
  double* pooled = datamunge_alloc(m * n * sizeof *pooled);
  if (!values || !pooled) {
    datamunge_free(values);
    datamunge_free(pooled);
    return no_memory();
  }
  long* observed = values + m * n;
  datamunge_status status = count_row(observed, data->observations);
  if (status != DATAMUNGE_OK) goto done;
  long lo = observed[0];
  for (size_t r = 0; r < m; ++r) {
    long* row = values + r * n;
    status = count_row(row, data->replicates[r]);
    if (status != DATAMUNGE_OK) goto done;
    if (row[0] < lo) lo = row[0];
    copy(pooled + r * n, data->replicates[r]);
  }
  qsort(pooled, m * n, sizeof *pooled, compare_double);
  /* A convex quantile can round up to the exclusive long limit on mixed widths. */
  const double cutoff = round(sorted_quantile(pooled, m * n, 0.995));
  const double limit = (double)(LONG_MAX / 2 + 1) * 2;
  if (!(cutoff >= (double)LONG_MIN && cutoff < limit)) {
    status = invalid("plot_ppc_density: counts must round to representable integers");
    goto done;
  }
  const long hi = observed[n - 1] < (long)cutoff ? (long)cutoff : observed[n - 1];
  const unsigned long distance = (unsigned long)hi - (unsigned long)lo;
  if (distance >= SIZE_MAX / (4 * sizeof(double))) {
    status = too_large();
    goto done;
  }
  const size_t span = (size_t)distance + 1;
  double* layers = datamunge_alloc(span * 4 * sizeof *layers);
  size_t* positions = datamunge_calloc(m, sizeof *positions);
  status = layers && positions ? count_layers(plot, values, observed, n, m, lo, span, positions, pooled, layers) : no_memory();
  datamunge_free(positions);
  datamunge_free(layers);
done:
  datamunge_free(pooled);
  datamunge_free(values);
  return status;
}

/** @brief Uses the shared native KDE and exact spacing of the original predictive curves. */
static datamunge_status continuous_density(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_PredictiveData* data, size_t max_draws) {
  const size_t n = data->observations.size, m = data->replicate_count;
  if (m >= SIZE_MAX / sizeof(double) / n) return too_large();
  const size_t total = (m + 1) * n;
  double* all = datamunge_alloc(total * sizeof *all);
  if (!all) return no_memory();
  copy(all, data->observations);
  for (size_t r = 0; r < m; ++r) copy(all + (r + 1) * n, data->replicates[r]);
  qsort(all, total, sizeof *all, compare_double);
  const double lo = sorted_quantile(all, total, 0.002), hi = sorted_quantile(all, total, 0.998);
  datamunge_free(all);
  const double pad = 0.05 * (hi - lo);
  double grid[200], density[200];
  for (size_t i = 0; i < 200; ++i) grid[i] = lo - pad + (hi - lo + 2 * pad) * (double)i / 199.0;
  const datamunge_cvec_f64 g = datamunge_cvec_f64_of(grid, 200);
  const size_t shown = max_draws < m ? max_draws : m;
  size_t row = 0, carry = 0;
  double top = 0;
  for (size_t k = 0; k < shown; ++k) {
    DATAMUNGE_TRY(datamunge_plot_kernel_density(data->replicates[row], g, 0, density));
    for (size_t j = 0; j < 200; ++j) top = maximum(top, density[j]);
    DATAMUNGE_TRY(datamunge_plot_line(plot, grid, 200, density, 200, datamunge_text_of(k ? "" : "replicated"),
        ((datamunge_plot_RGB){147, 197, 253, 0.35}), 1.0));
    /* Advance by the integer and fractional parts of m / shown without multiplying indices. */
    row += m / shown;
    const size_t remainder = m % shown;
    if (carry >= shown - remainder) {
      ++row;
      carry -= shown - remainder;
    } else carry += remainder;
  }
  DATAMUNGE_TRY(datamunge_plot_kernel_density(data->observations, g, 0, density));
  for (size_t j = 0; j < 200; ++j) top = maximum(top, density[j]);
  DATAMUNGE_TRY(datamunge_plot_line(plot, grid, 200, density, 200, datamunge_text_of("observed"),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 2.0));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "%zu of %zu replicated densities", shown, m);
  const datamunge_status status = named(plot, "Posterior predictive check", &subtitle, "Value", "Density");
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, top * 1.25);
}

datamunge_status datamunge_bayes_plot_ppc_density(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_PredictiveData* data, size_t max_draws, bool discrete) {
  DATAMUNGE_TRY(check_replicates(data, "plot_ppc_density"));
  if (!plot) return invalid("plot_ppc_density: missing plot builder");
  return discrete ? discrete_density(plot, data) : continuous_density(plot, data, max_draws);
}

/** @brief Renders observed-statistic histogram results after collecting the callback outputs. */
static datamunge_status statistic_layers(datamunge_plot_PlotBuilder* plot, const double* values,
    size_t count, double observed, datamunge_text name) {
  if (!isfinite(observed)) return invalid("plot_ppc_statistic: statistic must be finite");
  size_t tail = 0;
  bool integer = true;
  double lo = values[0], hi = values[0];
  for (size_t i = 0; i < count; ++i) {
    const double v = values[i];
    if (!isfinite(v)) return invalid("plot_ppc_statistic: statistic must be finite");
    lo = minimum(lo, v);
    hi = maximum(hi, v);
    tail += v >= observed;
    integer = integer && v == round(v);
  }
  lo = minimum(lo, observed);
  hi = maximum(hi, observed);
  const double span = hi - lo;
  if (!isfinite(span)) return invalid("plot_ppc_statistic: statistic range must be finite");
  integer = integer && span <= 60;
  const size_t bins = integer ? (size_t)span + 1 : 30;
  const double width = integer ? 1.0 : (span > 0 ? span / 30 : 1.0);
  const double start = integer ? lo - 0.5 : lo;
  double counts[61] = {0};
  for (size_t i = 0; i < count; ++i) {
    const double bin = (values[i] - start) / width;
    counts[bin >= (double)(bins - 1) ? bins - 1 : (!isfinite(bin) || bin <= 0 ? 0 : (size_t)bin)] +=
        1.0 / (double)count;
  }
  double top = 0;
  for (size_t b = 0; b < bins; ++b) {
    const double a = start + width * (double)b;
    const double c = a + width * (integer ? 0.8 : 1.0) + (integer ? 0.1 * width : 0.0);
    const double a2 = integer ? a + 0.1 * width : a;
    if (counts[b] > 0)
      DATAMUNGE_TRY(quad(plot, a2, c, 0, counts[b], ((datamunge_plot_RGB){147, 197, 253, 1})));
    top = maximum(top, counts[b]);
  }
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, observed, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 2.0));
  datamunge_text_buffer title = {0}, subtitle = {0};
  datamunge_text_append(&title, datamunge_text_of("Test statistic: "));
  datamunge_text_append(&title, name);
  appendf(&subtitle, "observed %g; Pr(T(y_rep) ≥ T(y)) = %.3f over %zu replicates",
      observed, (double)tail / (double)count, count);
  const datamunge_status status = title.failed ? no_memory()
      : captions(plot, text(&title), &subtitle, name, datamunge_text_of("Share of replicates"));
  datamunge_text_buffer_free(&title);
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, start - width, start + width * (double)(bins + 1)));
  return datamunge_plot_PlotSettings_set_y_limits(settings, 0, top * 1.1);
}

datamunge_status datamunge_bayes_plot_ppc_statistic(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_PredictiveData* data, datamunge_bayes_PredictiveStatistic statistic,
    void* user, datamunge_text name) {
  DATAMUNGE_TRY(check_replicates(data, "plot_ppc_statistic"));
  if (!statistic) return invalid("plot_ppc_statistic: empty statistic");
  if (!plot || (name.size && !name.data)) return invalid("plot_ppc_statistic: missing plot builder or name");
  const size_t m = data->replicate_count;
  if (m > SIZE_MAX / sizeof(double)) return too_large();
  double scratch[256];
  double* t = m <= sizeof scratch / sizeof *scratch ? scratch : datamunge_alloc(m * sizeof *t);
  if (!t) return no_memory();
  double observed = 0;
  datamunge_status status = statistic(user, data, &observed, t);
  if (status == DATAMUNGE_OK) status = statistic_layers(plot, t, m, observed, name);
  if (t != scratch) datamunge_free(t);
  return status;
}

/** @brief Assembles sorted predictive interval endpoints, then draws bars and observations. */
static datamunge_status interval_layers(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_PredictiveData* data,
    datamunge_cvec_f64 x, datamunge_text x_label, double* draws, double* work) {
  const size_t n = data->observations.size, m = data->replicate_count;
  double* x0 = work, *o5 = x0 + n, *o25 = o5 + n, *o75 = o25 + n, *o95 = o75 + n, *med = o95 + n;
  double* ox = med + n, *oy = ox + n, *rx = oy + n, *ry = rx + n;
  size_t inside = 0, outside = 0;
  for (size_t i = 0; i < n; ++i) {
    x0[i] = x.size ? datamunge_cvec_f64_get(x, i) : (double)(i + 1);
    for (size_t r = 0; r < m; ++r) draws[r] = datamunge_cvec_f64_get(data->replicates[r], i);
    qsort(draws, m, sizeof *draws, compare_double);
    o5[i] = sorted_quantile(draws, m, 0.05);
    o25[i] = sorted_quantile(draws, m, 0.25);
    med[i] = sorted_quantile(draws, m, 0.5);
    o75[i] = sorted_quantile(draws, m, 0.75);
    o95[i] = sorted_quantile(draws, m, 0.95);
    const double y = datamunge_cvec_f64_get(data->observations, i);
    if (y < o5[i] || y > o95[i]) {
      rx[outside] = x0[i];
      ry[outside++] = y;
    } else {
      ox[inside] = x0[i];
      oy[inside++] = y;
    }
  }
  DATAMUNGE_TRY(ranges(plot, x0, o5, o95, n, ((datamunge_plot_RGB){147, 197, 253, 1}), 2));
  DATAMUNGE_TRY(ranges(plot, x0, o25, o75, n, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 4));
  DATAMUNGE_TRY(datamunge_plot_points(plot, x0, n, med, n, datamunge_text_of(""),
      ((datamunge_plot_RGB){255, 255, 255, 1}), 3));
  DATAMUNGE_TRY(datamunge_plot_points(plot, ox, inside, oy, inside, datamunge_text_of("observed"),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 4.5));
  if (outside)
    DATAMUNGE_TRY(datamunge_plot_points(plot, rx, outside, ry, outside, datamunge_text_of("outside 90%"),
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 5.5));
  double lo = o5[0], hi = o95[0];
  for (size_t i = 1; i < n; ++i) {
    lo = minimum(lo, o5[i]);
    hi = maximum(hi, o95[i]);
  }
  for (size_t i = 0; i < n; ++i) {
    const double v = datamunge_cvec_f64_get(data->observations, i);
    lo = minimum(lo, v);
    hi = maximum(hi, v);
  }
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "%zu of %zu observations outside their 90%% interval (red)", outside, n);
  const datamunge_status status = captions(plot, datamunge_text_of("Posterior predictive intervals"),
      &subtitle, x_label, datamunge_text_of("Value"));
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot),
      lo - 0.05 * (hi - lo), hi + 0.25 * (hi - lo));
}

datamunge_status datamunge_bayes_plot_predictive_intervals(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_PredictiveData* data, datamunge_cvec_f64 x, datamunge_text x_label) {
  DATAMUNGE_TRY(check_replicates(data, "plot_predictive_intervals"));
  const size_t n = data->observations.size, m = data->replicate_count;
  if (x.size && (x.size != n || !x.data)) return invalid("plot_predictive_intervals: one x per observation");
  if (!plot || (x_label.size && !x_label.data)) return invalid("plot_predictive_intervals: missing plot builder or label");
  if (n > SIZE_MAX / (10 * sizeof(double)) || m > SIZE_MAX / sizeof(double)) return too_large();
  double* work = datamunge_alloc(n * 10 * sizeof *work);
  double* draws = datamunge_alloc(m * sizeof *draws);
  const datamunge_status status = work && draws ? interval_layers(plot, data, x, x_label, draws, work) : no_memory();
  datamunge_free(draws);
  datamunge_free(work);
  return status;
}

/** @brief Draws a density histogram and its 99% uniform bin-count reference band. */
static datamunge_status uniform_histogram(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 values,
    size_t bins, double* counts, datamunge_text title, const datamunge_text_buffer* subtitle, datamunge_text x_label) {
  const double bin_count = (double)bins;
  for (size_t i = 0; i < values.size; ++i) {
    const double index = datamunge_cvec_f64_get(values, i) * bin_count;
    ++counts[index >= bin_count ? bins - 1 : (size_t)index];
  }
  const double scale = bin_count / (double)values.size;
  size_t q0 = 0, q1 = 0;
  DATAMUNGE_TRY(datamunge_random_binomial_quantile(0.005, values.size, 1.0 / bin_count, &q0));
  DATAMUNGE_TRY(datamunge_random_binomial_quantile(0.995, values.size, 1.0 / bin_count, &q1));
  const double lo = (double)q0 * scale, hi = (double)q1 * scale;
  DATAMUNGE_TRY(quad(plot, 0, 1, lo, hi, opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, 0.18)));
  double top = hi;
  for (size_t b = 0; b < bins; ++b) {
    const double a = (double)b / bin_count, c = (double)(b + 1) / bin_count;
    const double h = counts[b] * scale;
    top = maximum(top, h);
    DATAMUNGE_TRY(quad(plot, a, c, 0, h, opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 0.55)));
  }
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 1.0, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 1.0));
  DATAMUNGE_TRY(captions(plot, title, subtitle, x_label, datamunge_text_of("Density")));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, 1));
  return datamunge_plot_PlotSettings_set_y_limits(settings, 0, top * 1.12);
}

/** @brief Draws the centered ECDF with a uniform calibration band and reports excursions. */
static datamunge_status ecdf_layers(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_EcdfBand* band,
    const double* sorted, size_t n, double alpha, datamunge_text title, datamunge_text x_label, double* work) {
  const size_t points = band->count;
  double* x = work, *y = x + 2 * points, *diff = y + 2 * points;
  size_t count = 0, out = 0;
  double lim = 0;
  for (size_t k = 0; k < points; ++k) {
    const double z = band->z[k];
    while (count < n && sorted[count] <= z) ++count;
    diff[k] = (double)count / (double)n - z;
    out += diff[k] < band->lower[k] - 1e-12 || diff[k] > band->upper[k] + 1e-12;
    x[k] = z;
    x[2 * points - 1 - k] = z;
    y[k] = band->lower[k];
    y[2 * points - 1 - k] = band->upper[k];
    lim = maximum(lim, fabs(band->lower[k]));
    lim = maximum(lim, fabs(band->upper[k]));
    lim = maximum(lim, fabs(diff[k]));
  }
  DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 2 * points, y, 2 * points,
      opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, 0.22), true));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 1.0));
  DATAMUNGE_TRY(datamunge_plot_line(plot, band->z, points, diff, points, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 1.6));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "grey: simultaneous %g%% band; outside at %zu of %zu points", 100 * (1 - alpha), out, points);
  const datamunge_status status = captions(plot, title, &subtitle, x_label, datamunge_text_of("ECDF − uniform CDF"));
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, 1));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -lim * 1.15, lim * 1.15);
}

/** @brief Allocates the two reference panels' scratch and reuses the native simultaneous band. */
static datamunge_status calibration_pair(datamunge_plot_PlotBuilder* histogram, datamunge_plot_PlotBuilder* ecdf,
    datamunge_cvec_f64 u, size_t bins, double alpha, datamunge_text histogram_title,
    const datamunge_text_buffer* histogram_subtitle, datamunge_text ecdf_title, datamunge_text x) {
  if (bins > SIZE_MAX / sizeof(double) || u.size > SIZE_MAX / sizeof(double)) return too_large();
  double* counts = datamunge_calloc(bins, sizeof *counts);
  if (!counts) return no_memory();
  datamunge_status status = uniform_histogram(histogram, u, bins, counts, histogram_title, histogram_subtitle, x);
  datamunge_free(counts);
  if (status != DATAMUNGE_OK) return status;
  datamunge_bayes_EcdfBand band = {0};
  DATAMUNGE_TRY(datamunge_bayes_uniform_ecdf_band(u.size, 0, alpha, 1000, 1, &band));
  double* sorted = datamunge_alloc(u.size * sizeof *sorted);
  double* work = datamunge_alloc(5 * band.count * sizeof *work);
  if (sorted && work) {
    copy(sorted, u);
    qsort(sorted, u.size, sizeof *sorted, compare_double);
    status = ecdf_layers(ecdf, &band, sorted, u.size, alpha, ecdf_title, x, work);
  } else status = no_memory();
  datamunge_free(work);
  datamunge_free(sorted);
  datamunge_bayes_EcdfBand_free(&band);
  return status;
}

datamunge_status datamunge_bayes_plot_loo_pit(datamunge_plot_PlotBuilder* histogram,
    datamunge_plot_PlotBuilder* ecdf, datamunge_cvec_f64 pit, double alpha, size_t bins) {
  if (pit.size < 2) return invalid("plot_loo_pit: need at least 2 values");
  if (!bins) return invalid("plot_loo_pit: need at least one bin");
  if (!(alpha > 0 && alpha < 1)) return invalid("plot_loo_pit: alpha must be in (0, 1)");
  if (!histogram || !ecdf || !pit.data) return invalid("plot_loo_pit: missing plot builder or values");
  for (size_t i = 0; i < pit.size; ++i) {
    const double v = datamunge_cvec_f64_get(pit, i);
    if (!(v >= 0 && v <= 1)) return invalid("plot_loo_pit: values must lie in [0, 1]");
  }
  datamunge_text_buffer subtitle = {0};
  datamunge_text_append(&subtitle, datamunge_text_of("black: uniform density; grey: 99% range per bin"));
  const datamunge_status status = subtitle.failed ? no_memory() : calibration_pair(histogram, ecdf, pit, bins, alpha,
      datamunge_text_of("LOO-PIT histogram"), &subtitle, datamunge_text_of("LOO-PIT ECDF difference"), datamunge_text_of("LOO-PIT"));
  datamunge_text_buffer_free(&subtitle);
  return status;
}

/** @brief Computes threshold groups and the visible Pareto-k domain. */
static datamunge_status pareto_layers(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_LooPlotView* loo,
    datamunge_cvec_f64 x, datamunge_text x_label, double* values) {
  const size_t n = loo->count;
  double* gx = values, *gy = gx + n, *bx = gy + n, *by = bx + n;
  size_t good = 0, bad = 0, over_one = 0;
  double top = 1.1, bottom = -0.3;
  for (size_t i = 0; i < n; ++i) {
    const double xi = x.size ? datamunge_cvec_f64_get(x, i) : (double)(i + 1);
    const double k = loo->points[i].pareto_k;
    over_one += k > 1;
    if (k > loo->threshold) {
      bx[bad] = xi;
      by[bad++] = k;
    } else {
      gx[good] = xi;
      gy[good++] = k;
    }
    if (isfinite(k)) {
      top = maximum(top, k + 0.1);
      bottom = minimum(bottom, k - 0.05);
    }
  }
  DATAMUNGE_TRY(datamunge_plot_abline(plot, loo->threshold, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 1.0));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 1, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 1.0));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_LIGHT, 1.0));
  DATAMUNGE_TRY(datamunge_plot_points(plot, gx, good, gy, good, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_POINT, 4));
  if (bad) DATAMUNGE_TRY(datamunge_plot_points(plot, bx, bad, by, bad, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 5.5));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "%zu of %zu above %g (red); %zu above 1", bad, n, loo->threshold, over_one);
  const datamunge_status status = captions(plot, datamunge_text_of("Pareto k diagnostic"),
      &subtitle, x_label, datamunge_text_of("Pareto shape k"));
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), bottom, top);
}

datamunge_status datamunge_bayes_plot_pareto_k(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_LooPlotView* loo, datamunge_cvec_f64 x, datamunge_text x_label) {
  if (!loo || !loo->count) return invalid("plot_pareto_k: no pointwise results");
  const size_t n = loo->count;
  if (x.size && (x.size != n || !x.data)) return invalid("plot_pareto_k: one x per observation");
  if (!plot || !loo->points || (x_label.size && !x_label.data)) return invalid("plot_pareto_k: missing plot builder, results or label");
  if (n > SIZE_MAX / (4 * sizeof(double))) return too_large();
  double* work = datamunge_alloc(n * 4 * sizeof *work);
  if (!work) return no_memory();
  const datamunge_status status = pareto_layers(plot, loo, x, x_label, work);
  datamunge_free(work);
  return status;
}

/** @brief Model key and original index to preserve caller order among tied models. */
typedef struct ModelOrder {
  double elpd;  /**< Sort key. */
  size_t index; /**< Model index in the input lists. */
} ModelOrder;

/** @brief Sorts models from lowest to highest ELPD, retaining input order for ties. */
static int compare_model(const void* lhs, const void* rhs) {
  const ModelOrder* a = lhs;
  const ModelOrder* b = rhs;
  const int order = compare_double(&a->elpd, &b->elpd);
  return order ? order : (a->index > b->index) - (a->index < b->index);
}

/** @brief Computes paired intervals and plots the sorted estimates and differences. */
static datamunge_status model_layers(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_LooPlotView* models,
    const datamunge_text* names, size_t n, ModelOrder* order, datamunge_text* labels, double* work) {
  size_t best = 0;
  for (size_t i = 0; i < n; ++i) {
    order[i] = (ModelOrder){models[i].elpd, i};
    if (models[i].elpd > models[best].elpd) best = i;
  }
  qsort(order, n, sizeof *order, compare_model);
  double* y = work, *elpd = y + n, *lo = elpd + n, *hi = lo + n;
  double* dy = hi + n, *diff = dy + n, *dlo = diff + n, *dhi = dlo + n;
  size_t others = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t index = order[i].index;
    const datamunge_bayes_LooPlotView* model = models + index;
    y[i] = (double)i;
    elpd[i] = model->elpd;
    lo[i] = model->elpd - model->se;
    hi[i] = model->elpd + model->se;
    labels[i] = names[index];
    if (index != best) {
      datamunge_bayes_LooComparison comparison;
      DATAMUNGE_TRY(datamunge_bayes_loo_compare(models[best].points, models[best].count, model->points, model->count, &comparison));
      dy[others] = (double)i - 0.22;
      diff[others] = models[best].elpd + comparison.elpd_diff;
      dlo[others] = diff[others] - comparison.se_diff;
      dhi[others] = diff[others] + comparison.se_diff;
      ++others;
    }
  }
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, models[best].elpd, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_LIGHT, 1.0));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, lo, n, y, n, hi, n, y, n, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 2.0));
  DATAMUNGE_TRY(datamunge_plot_points(plot, elpd, n, y, n, datamunge_text_of("elpd_loo ± SE"),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 6));
  if (others) {
    DATAMUNGE_TRY(datamunge_plot_segments(plot, dlo, others, dy, others, dhi, others, dy, others,
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 2.0));
    DATAMUNGE_TRY(datamunge_plot_points(plot, diff, others, dy, others, datamunge_text_of("best + difference ± SE of difference"),
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 5));
  }
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(plot, labels, n));
  double xl = lo[0], xh = hi[0];
  for (size_t i = 1; i < n; ++i) { xl = minimum(xl, lo[i]); xh = maximum(xh, hi[i]); }
  for (size_t i = 0; i < others; ++i) { xl = minimum(xl, dlo[i]); xh = maximum(xh, dhi[i]); }
  datamunge_text_buffer subtitle = {0};
  datamunge_text_append(&subtitle, datamunge_text_of("best: "));
  datamunge_text_append(&subtitle, names[best]);
  const datamunge_status status = named(plot, "Model comparison", &subtitle, "Expected log predictive density (LOO)", "");
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, xl - 0.05 * (xh - xl), xh + 0.05 * (xh - xl)));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -0.6, (double)n + 0.4);
}

datamunge_status datamunge_bayes_plot_model_comparison(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_LooPlotView* models, const datamunge_text* names, size_t model_count) {
  const size_t n = model_count;
  if (n < 2 || !models || !names) return invalid("plot_model_comparison: need at least 2 models, each named");
  if (!plot) return invalid("plot_model_comparison: missing plot builder");
  for (size_t i = 0; i < n; ++i) {
    if (names[i].size && !names[i].data) return invalid("plot_model_comparison: need at least 2 models, each named");
    if (models[i].count && !models[i].points) return invalid("loo_compare: fits must score the same (at least two) observations");
  }
  if (n > SIZE_MAX / (8 * sizeof(double)) || n > SIZE_MAX / sizeof(ModelOrder) || n > SIZE_MAX / sizeof(datamunge_text))
    return too_large();
  ModelOrder* order = datamunge_alloc(n * sizeof *order);
  datamunge_text* labels = datamunge_alloc(n * sizeof *labels);
  double* work = datamunge_alloc(n * 8 * sizeof *work);
  const datamunge_status status = order && labels && work ? model_layers(plot, models, names, n, order, labels, work) : no_memory();
  datamunge_free(work);
  datamunge_free(labels);
  datamunge_free(order);
  return status;
}

/** @brief Writes a title prefix and the borrowed parameter name without assuming a terminator. */
static void prefixed(datamunge_text_buffer* out, const char* prefix, datamunge_text name) {
  datamunge_text_append(out, datamunge_text_of(prefix));
  datamunge_text_append(out, name);
}

datamunge_status datamunge_bayes_plot_sbc_parameter(datamunge_plot_PlotBuilder* histogram,
    datamunge_plot_PlotBuilder* ecdf, datamunge_cvec_sz ranks, size_t posterior_draws, size_t bins,
    double p_value, double mean_rank_fraction, datamunge_text name, double alpha) {
  if (!ranks.size || !ranks.data) return invalid("plot_sbc: no ranks");
  if (!histogram || !ecdf || (name.size && !name.data)) return invalid("plot_sbc: missing plot builder or name");
  if (ranks.size > SIZE_MAX / sizeof(double)) return too_large();
  double* u = datamunge_alloc(ranks.size * sizeof *u);
  if (!u) return no_memory();
  const double l = (double)posterior_draws;
  for (size_t i = 0; i < ranks.size; ++i) {
    const size_t r = datamunge_cvec_sz_get(ranks, i);
    if (r > posterior_draws) {
      datamunge_free(u);
      return invalid("plot_sbc: ranks exceed the number of posterior draws");
    }
    u[i] = ((double)r + 0.5) / (l + 1);
  }
  datamunge_text_buffer title = {0}, subtitle = {0}, ecdf_title = {0};
  prefixed(&title, "Rank histogram: ", name);
  prefixed(&ecdf_title, "ECDF difference: ", name);
  appendf(&subtitle, "%zu fits; χ² p ", ranks.size);
  if (p_value < 0.001) datamunge_text_append(&subtitle, datamunge_text_of("< 0.001"));
  else appendf(&subtitle, "= %.3f", p_value);
  appendf(&subtitle, "; mean scaled rank %.3f", mean_rank_fraction);
  const datamunge_status status = title.failed || subtitle.failed || ecdf_title.failed ? no_memory()
      : calibration_pair(histogram, ecdf, datamunge_cvec_f64_of(u, ranks.size), bins ? bins : 1, alpha,
          text(&title), &subtitle, text(&ecdf_title), datamunge_text_of("Scaled rank"));
  datamunge_text_buffer_free(&title);
  datamunge_text_buffer_free(&subtitle);
  datamunge_text_buffer_free(&ecdf_title);
  datamunge_free(u);
  return status;
}
