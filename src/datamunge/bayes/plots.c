/** @file plots.c
 *  @brief Numerical preparation and native layers for Bayesian posterior figures and MCMC diagnostics.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/diagnostics.h>
#include <datamunge/bayes/plots.h>
#include <datamunge/plot/density_layers.h>
#include <datamunge/plot/interval_layers.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>

#include "../stats/detail/model_plot_helpers.h"

#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief Width of the kernel-density grid shared by the posterior panels. */
enum { density_points = 200 /**< Number of grid coordinates, including both endpoints. */ };

/** @brief Reports an allocation failure while preparing plot inputs. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "Bayesian plot: out of memory");
}

/** @brief Reports malformed inputs with the original plot name. */
static datamunge_status invalid(const char* who, const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %s", who, message);
}

/** @brief Changes opacity without changing the RGB components. */
static datamunge_plot_RGB opacity(datamunge_plot_RGB color, double alpha) {
  color.alpha = alpha;
  return color;
}

/** @brief Formats plot annotations in the C locale using nearest rounding. */
static void appendf(datamunge_text_buffer* out, const char* format, ...) {
  va_list args;
  va_start(args, format);
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_vappendf(out, format, args);
  if (restore) (void)fesetround(rounding);
  va_end(args);
}

/** @brief Copies a possibly strided sample into contiguous storage. */
static void copy(double* values, datamunge_cvec_f64 sample) {
  for (size_t i = 0; i < sample.size; ++i) values[i] = datamunge_cvec_f64_get(sample, i);
}

/** @brief Orders finite values ascending and places NaNs last. */
static int compare_doubles(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  if (x < y) return -1;
  if (y < x) return 1;
  return (isnan(x) != 0) - (isnan(y) != 0);
}

/** @brief Interpolates a Type 7 quantile of an already sorted nonempty sample. */
static double quantile(const double* values, size_t n, double p) {
  const double index = p * (double)(n - 1);
  const size_t i = (size_t)index;
  return i + 1 < n ? values[i] + (index - (double)i) * (values[i + 1] - values[i]) : values[i];
}

/** @brief Ordered sum of a sample, before dividing by the number of draws. */
static double sum(datamunge_cvec_f64 v) {
  double out = 0;
  for (size_t i = 0; i < v.size; ++i) out += datamunge_cvec_f64_get(v, i);
  return out;
}

/** @brief Finds the original ordered extrema of a nonempty sample. */
static void bounds(datamunge_cvec_f64 v, double* lo, double* hi) {
  *lo = *hi = datamunge_cvec_f64_get(v, 0);
  for (size_t i = 1; i < v.size; ++i) {
    const double value = datamunge_cvec_f64_get(v, i);
    if (value < *lo) *lo = value;
    if (!(value < *hi)) *hi = value;
  }
}

/** @brief Maximum preserving the first operand on ties and unordered comparisons. */
static double maximum(double a, double b) { return a < b ? b : a; }

/** @brief Minimum preserving the first operand on ties and unordered comparisons. */
static double minimum(double a, double b) { return b < a ? b : a; }

/** @brief Builds the inclusive original kernel-density grid. */
static void density_grid(double lo, double hi, double* out) {
  for (size_t i = 0; i < density_points; ++i)
    out[i] = lo + (hi - lo) * (double)i / (density_points - 1);
}

/** @brief Publishes all four captions after any formatted text has been assembled. */
static datamunge_status captions(datamunge_plot_PlotBuilder* plot, datamunge_text title,
    datamunge_text subtitle, datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, subtitle));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

/** @brief Draws the histogram's bins as filled rectangles. */
static datamunge_status histogram_bars(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_DensityHistogram* h,
    datamunge_plot_RGB color) {
  for (size_t i = 0; i < h->bins; ++i) {
    const double a = h->centers[i] - h->width / 2, b = h->centers[i] + h->width / 2;
    const double x[] = {a, b, b, a}, y[] = {0, 0, h->density[i], h->density[i]};
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 4, y, 4, color, true));
  }
  return DATAMUNGE_OK;
}

/** @brief Adds a filled density outline with explicit baseline endpoints and then its profile. */
static datamunge_status density_area(datamunge_plot_PlotBuilder* plot, const double* grid, const double* values,
    double lo, double hi, datamunge_plot_RGB color, double alpha, const char* label, double stroke) {
  double x[density_points + 2], y[density_points + 2];
  x[0] = lo;
  y[0] = 0;
  for (size_t i = 0; i < density_points; ++i) {
    x[i + 1] = grid[i];
    y[i + 1] = values[i];
  }
  x[density_points + 1] = hi;
  y[density_points + 1] = 0;
  DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, density_points + 2, y, density_points + 2, opacity(color, alpha), true));
  return datamunge_plot_line(plot, grid, density_points, values, density_points, datamunge_text_of(label), color, stroke);
}

/** @brief Draws the elements of a validated marginal posterior in their original layer order. */
static datamunge_status posterior_layers(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 draws,
    datamunge_text name, datamunge_bayes_PosteriorPlotOptions options, const datamunge_bayes_DensityHistogram* h,
    double mn, double mx, double span, const double* interval, double point) {
  const datamunge_plot_RGB red = DATAMUNGE_STATS_PLOT_RED, blue = DATAMUNGE_STATS_PLOT_BLUE, ink = DATAMUNGE_STATS_PLOT_INK;
  double grid[density_points], kde[density_points], top = 0;
  density_grid(mn - 0.05 * span, mx + 0.05 * span, grid);
  DATAMUNGE_TRY(datamunge_plot_kernel_density(draws, datamunge_cvec_f64_of(grid, density_points), 0, kde));
  for (size_t i = 0; i < h->bins; ++i) top = maximum(top, h->density[i]);
  for (size_t i = 0; i < density_points; ++i) top = maximum(top, kde[i]);
  DATAMUNGE_TRY(histogram_bars(plot, h, (datamunge_plot_RGB){191, 219, 254, 1}));
  if (options.has_rope) {
    const double a = options.rope_lower, b = options.rope_upper;
    const double x[] = {a, b, b, a}, y[] = {0, 0, top * 1.05, top * 1.05};
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, 4, y, 4, opacity(red, 0.18), true));
  }
  const datamunge_text empty = {0};
  const double y = -0.06 * top;
  DATAMUNGE_TRY(datamunge_plot_line(plot, grid, density_points, kde, density_points, empty, blue, 1.6));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, interval, 1, &y, 1, interval + 1, 1, &y, 1, ink, 4));
  DATAMUNGE_TRY(datamunge_plot_points(plot, &point, 1, &y, 1, empty, ink, 7));
  DATAMUNGE_TRY(datamunge_plot_points(plot, &point, 1, &y, 1, empty, (datamunge_plot_RGB){255, 255, 255, 1}, 3.5));
  if (!isnan(options.reference)) DATAMUNGE_TRY(datamunge_plot_abline_v(plot, options.reference, red, 1.4));

  datamunge_text_buffer title = {0}, subtitle = {0};
  datamunge_text_append(&title, datamunge_text_of("Posterior of "));
  datamunge_text_append(&title, name);
  appendf(&subtitle, "%s %.3g; %g%% %s [%.3g, %.3g]", options.median ? "median" : "mean", point,
      100 * options.mass, options.hdi ? "HDI" : "interval", interval[0], interval[1]);
  if (options.has_rope) {
    size_t inside = 0;
    for (size_t i = 0; i < draws.size; ++i) {
      const double value = datamunge_cvec_f64_get(draws, i);
      inside += value >= options.rope_lower && value <= options.rope_upper;
    }
    appendf(&subtitle, "; P(in ROPE [%g, %g]) = %.3f", options.rope_lower, options.rope_upper, (double)inside / (double)draws.size);
  }
  if (!isnan(options.reference)) appendf(&subtitle, "; red: %g", options.reference);
  const datamunge_status status = title.failed || subtitle.failed ? no_memory() :
      captions(plot, datamunge_text_n(title.data, title.size), datamunge_text_n(subtitle.data, subtitle.size),
          name, datamunge_text_of("Density"));
  datamunge_text_buffer_free(&title);
  datamunge_text_buffer_free(&subtitle);
  DATAMUNGE_TRY(status);
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), -0.12 * top, top * 1.08);
}

datamunge_status datamunge_bayes_plot_posterior(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 draws,
    datamunge_text name, datamunge_bayes_PosteriorPlotOptions options) {
  const char* who = "plot_posterior";
  if (draws.size < 2 || !draws.data) return invalid(who, "need at least 2 draws");
  if (!options.bins) return invalid(who, "need at least one bin");
  if (options.has_rope && !(options.rope_upper > options.rope_lower)) return invalid(who, "empty ROPE");
  if (!(options.mass > 0 && options.mass < 1)) return invalid(who, "mass must be in (0, 1)");
  if (name.size && !name.data) return invalid(who, "missing parameter name");
  for (size_t i = 0; i < draws.size; ++i)
    if (!isfinite(datamunge_cvec_f64_get(draws, i))) return invalid(who, "draws must be finite");

  double lo, hi, interval[2], point = 0;
  bounds(draws, &lo, &hi);
  const double span = maximum(hi - lo, 1e-12);
  double* workspace = datamunge_calloc(draws.size, sizeof(*workspace));
  if (!workspace) return no_memory();
  copy(workspace, draws);
  datamunge_bayes_DensityHistogram h = {0};
  datamunge_status status = datamunge_bayes_posterior_histogram(workspace, draws.size, lo, hi + 1e-9 * span, options.bins, &h);
  if (status == DATAMUNGE_OK && options.hdi)
    status = datamunge_bayes_highest_density_interval(workspace, draws.size, options.mass, interval);
  if (status == DATAMUNGE_OK) {
    if (options.median || !options.hdi) qsort(workspace, draws.size, sizeof(*workspace), compare_doubles);
    if (!options.hdi) {
      interval[0] = quantile(workspace, draws.size, (1 - options.mass) / 2);
      interval[1] = quantile(workspace, draws.size, (1 + options.mass) / 2);
    }
    point = options.median ? quantile(workspace, draws.size, 0.5) : sum(draws) / (double)draws.size;
    status = posterior_layers(plot, draws, name, options, &h, lo, hi, span, interval, point);
  }
  datamunge_bayes_DensityHistogram_free(&h);
  datamunge_free(workspace);
  return status;
}

/** @brief Draws intervals on reversed rows, sorting each sample once for all five quantiles. */
static datamunge_status posterior_intervals(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* draws,
    size_t count, const datamunge_text* reversed, double reference, size_t longest) {
  double* sorted = datamunge_calloc(longest, sizeof(*sorted));
  double* values = datamunge_calloc(count, 5 * sizeof(*values));
  if (!sorted || !values) {
    datamunge_free(sorted);
    datamunge_free(values);
    return no_memory();
  }
  double* lo = values + count;
  double* hi = lo + count;
  double* inner_lo = hi + count;
  double* inner_hi = inner_lo + count;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cvec_f64 row = draws[count - 1 - i];
    copy(sorted, row);
    qsort(sorted, row.size, sizeof(*sorted), compare_doubles);
    values[i] = quantile(sorted, row.size, 0.5);
    lo[i] = quantile(sorted, row.size, 0.025);
    hi[i] = quantile(sorted, row.size, 0.975);
    inner_lo[i] = quantile(sorted, row.size, 0.25);
    inner_hi[i] = quantile(sorted, row.size, 0.75);
  }
  const datamunge_plot_IntervalPlotOptions options = {
      .labels = reversed, .label_count = count, .inner_lower = datamunge_cvec_f64_of(inner_lo, count),
      .inner_upper = datamunge_cvec_f64_of(inner_hi, count), .reference = reference, .color = DATAMUNGE_STATS_PLOT_BLUE};
  const datamunge_status status = datamunge_plot_interval_plot(plot, datamunge_cvec_f64_of(values, count),
      datamunge_cvec_f64_of(lo, count), datamunge_cvec_f64_of(hi, count), &options);
  datamunge_free(values);
  datamunge_free(sorted);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Posterior intervals")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE,
      datamunge_text_of("points: medians; thick: 50%; thin: 95% equal-tailed")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Value"));
}

/** @brief Draws reversed posterior density rows with the existing ridgeline defaults. */
static datamunge_status posterior_ridges(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* draws,
    size_t count, const datamunge_text* reversed, double reference) {
  datamunge_cvec_f64* groups = datamunge_calloc(count, sizeof(*groups));
  if (!groups) return no_memory();
  for (size_t i = 0; i < count; ++i) groups[i] = draws[count - 1 - i];
  const datamunge_plot_RidgelineOptions options = {.overlap = 1.4, .points = 256, .fill_alpha = 0.75, .common_scale = true};
  const datamunge_status drawn = datamunge_plot_add_ridgeline(plot, groups, count, reversed, count, options);
  datamunge_free(groups);
  DATAMUNGE_TRY(drawn);
  if (!isnan(reference)) DATAMUNGE_TRY(datamunge_plot_abline_v(plot, reference, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, 1));
  datamunge_text_buffer sub = {0};
  appendf(&sub, "%zu parameters", count);
  const datamunge_status status = sub.failed ? no_memory() : captions(plot, datamunge_text_of("Posterior densities"),
      datamunge_text_n(sub.data, sub.size), datamunge_text_of("Value"), (datamunge_text){0});
  datamunge_text_buffer_free(&sub);
  return status;
}

datamunge_status datamunge_bayes_plot_posterior_intervals(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* draws,
    size_t count, const datamunge_text* names, size_t name_count, bool ridgeline, double reference) {
  const char* who = "plot_posterior_intervals";
  if (!count || count != name_count || !draws || !names) return invalid(who, "need one name per parameter");
  size_t longest = 0;
  for (size_t i = 0; i < count; ++i) {
    if (draws[i].size < 2 || !draws[i].data) return invalid(who, "need at least 2 draws per parameter");
    if (names[i].size && !names[i].data) return invalid(who, "missing parameter name");
    if (longest < draws[i].size) longest = draws[i].size;
  }
  datamunge_text* reversed = datamunge_calloc(count, sizeof(*reversed));
  if (!reversed) return no_memory();
  for (size_t i = 0; i < count; ++i) reversed[i] = names[count - 1 - i];
  const datamunge_status status = ridgeline ? posterior_ridges(plot, draws, count, reversed, reference)
                                            : posterior_intervals(plot, draws, count, reversed, reference, longest);
  datamunge_free(reversed);
  return status;
}

/** @brief Checks the shared draw and flag shapes of pairs and parallel figures. */
static datamunge_status validate_joint(const datamunge_cvec_f64* draws, size_t count, const datamunge_text* names,
    size_t name_count, const int* flags, size_t flag_count, const char* who) {
  if (count < 2 || count != name_count || !draws || !names)
    return invalid(who, "need at least 2 parameters, each named");
  for (size_t i = 0; i < count; ++i) {
    if (!draws[i].size || !draws[i].data || draws[i].size != draws[0].size)
      return invalid(who, "draws differ in length");
    if (names[i].size && !names[i].data) return invalid(who, "missing parameter name");
  }
  if (flag_count && (!flags || flag_count != draws[0].size))
    return invalid(who, "one divergence flag per draw");
  return DATAMUNGE_OK;
}

/** @brief One workspace holding ordinary and divergent draw indices in their original order. */
typedef struct DrawSelection {
  size_t* keep;       /**< Ordinary indices, optionally thinned in place. Owns storage for both lists. */
  size_t* divergent;  /**< Divergent indices, borrowed from keep's allocation. */
  size_t kept;        /**< Number of ordinary draws to plot. */
  size_t flagged;     /**< Number of divergent draws to plot. */
} DrawSelection;

/** @brief Forms two stable groups and samples the ordinary group at floor(i * kept / cap). */
static datamunge_status select_draws(size_t n, const int* flags, size_t cap, DrawSelection* selected) {
  *selected = (DrawSelection){0};
  selected->keep = datamunge_calloc(n, 2 * sizeof(*selected->keep));
  if (!selected->keep) return no_memory();
  selected->divergent = selected->keep + n;
  for (size_t i = 0; i < n; ++i) {
    if (flags && flags[i]) selected->divergent[selected->flagged++] = i;
    else selected->keep[selected->kept++] = i;
  }
  if (cap && selected->kept > cap) {
    const size_t step = selected->kept / cap, rem = selected->kept % cap;
    size_t index = 0, phase = 0;
    for (size_t i = 0; i < cap; ++i) {
      selected->keep[i] = selected->keep[index];
      index += step;
      if (phase >= cap - rem) {
        phase -= cap - rem;
        ++index;
      } else {
        phase += rem;
      }
    }
    selected->kept = cap;
  }
  return DATAMUNGE_OK;
}

/** @brief Draws a marginal histogram for the diagonal of the pairs grid. */
static datamunge_status pair_marginal(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 draws, double* contiguous) {
  double lo, hi;
  bounds(draws, &lo, &hi);
  copy(contiguous, draws);
  datamunge_bayes_DensityHistogram h = {0};
  DATAMUNGE_TRY(datamunge_bayes_posterior_histogram(contiguous, draws.size, lo, hi + 1e-9 * maximum(hi - lo, 1e-12), 30, &h));
  const datamunge_status status = histogram_bars(plot, &h, (datamunge_plot_RGB){147, 197, 253, 1});
  datamunge_bayes_DensityHistogram_free(&h);
  return status;
}

/** @brief Copies selected draw coordinates into a scatter layer with no legend. */
static datamunge_status pair_points(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 horizontal,
    datamunge_cvec_f64 vertical, const size_t* indices, size_t n, double* x, double* y,
    datamunge_plot_RGB color, double size) {
  for (size_t i = 0; i < n; ++i) {
    x[i] = datamunge_cvec_f64_get(horizontal, indices[i]);
    y[i] = datamunge_cvec_f64_get(vertical, indices[i]);
  }
  return datamunge_plot_points(plot, x, n, y, n, (datamunge_text){0}, color, size);
}

/** @brief Draws the whole square pairs grid, reusing the coordinate workspace per panel. */
static datamunge_status pair_panels(datamunge_plot_PlotBuilder* panels, const datamunge_cvec_f64* draws,
    size_t count, const datamunge_text* names, const DrawSelection* selected, double* x, double* y) {
  const datamunge_text empty = {0};
  const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY, red = DATAMUNGE_STATS_PLOT_RED;
  for (size_t r = 0; r < count; ++r) {
    for (size_t c = 0; c < count; ++c) {
      datamunge_plot_PlotBuilder* plot = panels + r * count + c;
      if (r == c) {
        DATAMUNGE_TRY(pair_marginal(plot, draws[r], x));
      } else {
        DATAMUNGE_TRY(pair_points(plot, draws[c], draws[r], selected->keep, selected->kept, x, y, opacity(grey, 0.45), 2.2));
        if (selected->flagged)
          DATAMUNGE_TRY(pair_points(plot, draws[c], draws[r], selected->divergent, selected->flagged, x, y, red, 3.5));
      }
      DATAMUNGE_TRY(captions(plot, r == c ? names[r] : empty, empty, r == count - 1 ? names[c] : empty,
          !c && r ? names[r] : empty));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_plot_pairs(datamunge_plot_PlotBuilder* panels, size_t panel_count,
    const datamunge_cvec_f64* draws, size_t count, const datamunge_text* names, size_t name_count,
    const int* divergent, size_t flag_count) {
  DATAMUNGE_TRY(validate_joint(draws, count, names, name_count, divergent, flag_count, "plot_pairs"));
  if (panel_count / count != count || panel_count % count || !panels)
    return invalid("plot_pairs", "destination must contain one builder per panel");
  const size_t n = draws[0].size;
  DrawSelection selected;
  DATAMUNGE_TRY(select_draws(n, flag_count ? divergent : NULL, 1000, &selected));
  double* xy = datamunge_calloc(n, 2 * sizeof(*xy));
  const datamunge_status status = xy ? pair_panels(panels, draws, count, names, &selected, xy, xy + n) : no_memory();
  datamunge_free(xy);
  datamunge_free(selected.keep);
  return status;
}

/** @brief Draws one line across parameters for each selected sample index. */
static datamunge_status parallel_lines(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* draws, size_t count,
    const size_t* indices, size_t n, const double* mean, const double* sd, const double* x, double* y,
    datamunge_plot_RGB color, double width) {
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < count; ++j)
      y[j] = (datamunge_cvec_f64_get(draws[j], indices[i]) - mean[j]) / sd[j];
    DATAMUNGE_TRY(datamunge_plot_line(plot, x, count, y, count, (datamunge_text){0}, color, width));
  }
  return DATAMUNGE_OK;
}

/** @brief Computes ordinary and divergent lines over the same parameter coordinates. */
static datamunge_status parallel_layers(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* draws,
    size_t count, const DrawSelection* selection, bool standardize, double* mean) {
  double* sd = mean + count;
  double* x = sd + count;
  double* y = x + count;
  const size_t n = draws[0].size;
  for (size_t j = 0; j < count; ++j) {
    x[j] = (double)j;
    sd[j] = 1;
    if (standardize) {
      mean[j] = sum(draws[j]) / (double)n;
      double ss = 0;
      for (size_t i = 0; i < n; ++i) {
        const double d = datamunge_cvec_f64_get(draws[j], i) - mean[j];
        ss += d * d;
      }
      if (n > 1 && ss > 0) sd[j] = sqrt(ss / (double)(n - 1));
    }
  }
  const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY, red = DATAMUNGE_STATS_PLOT_RED;
  DATAMUNGE_TRY(parallel_lines(plot, draws, count, selection->keep, selection->kept, mean, sd, x, y, opacity(grey, 0.15), 0.7));
  return parallel_lines(plot, draws, count, selection->divergent, selection->flagged, mean, sd, x, y, opacity(red, 0.7), 1);
}

datamunge_status datamunge_bayes_plot_parallel(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* draws,
    size_t count, const datamunge_text* names, size_t name_count, const int* divergent, size_t flag_count,
    bool standardize, size_t max_lines) {
  DATAMUNGE_TRY(validate_joint(draws, count, names, name_count, divergent, flag_count, "plot_parallel"));
  DrawSelection selected;
  DATAMUNGE_TRY(select_draws(draws[0].size, flag_count ? divergent : NULL, max_lines, &selected));
  double* coordinates = datamunge_calloc(count, 4 * sizeof(*coordinates));
  const datamunge_status drawn = coordinates ? parallel_layers(plot, draws, count, &selected, standardize, coordinates) : no_memory();
  datamunge_free(coordinates);
  datamunge_free(selected.keep);
  DATAMUNGE_TRY(drawn);
  DATAMUNGE_TRY(datamunge_plot_x_tick_labels(plot, names, name_count));
  datamunge_text_buffer sub = {0};
  appendf(&sub, "%zu of %zu draws divergent (red)", selected.flagged, draws[0].size);
  const datamunge_status status = sub.failed ? no_memory() :
      captions(plot, datamunge_text_of("Parallel coordinates"), datamunge_text_n(sub.data, sub.size),
          (datamunge_text){0}, datamunge_text_of(standardize ? "Standardized value" : "Value"));
  datamunge_text_buffer_free(&sub);
  return status;
}

/** @brief Draws a prior/posterior comparison once its support and both IQRs are known. */
static datamunge_status prior_posterior_layers(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 prior,
    datamunge_cvec_f64 posterior, datamunge_text name, bool first, double lo, double hi, double ratio, double* filtered) {
  size_t retained = 0;
  for (size_t i = 0; i < prior.size; ++i) {
    const double v = datamunge_cvec_f64_get(prior, i);
    if (v >= lo && v <= hi) filtered[retained++] = v;
  }
  double grid[density_points], dp[density_points], dq[density_points], top = 0;
  density_grid(lo, hi, grid);
  const datamunge_cvec_f64 g = datamunge_cvec_f64_of(grid, density_points);
  DATAMUNGE_TRY(datamunge_plot_kernel_density(datamunge_cvec_f64_of(filtered, retained), g, 0, dp));
  const double mass = (double)retained / (double)prior.size;
  for (size_t i = 0; i < density_points; ++i) dp[i] *= mass;
  DATAMUNGE_TRY(density_area(plot, grid, dp, lo, hi, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, 0.3, first ? "prior" : "", 1.4));
  DATAMUNGE_TRY(datamunge_plot_kernel_density(posterior, g, 0, dq));
  DATAMUNGE_TRY(density_area(plot, grid, dq, lo, hi, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 0.25, first ? "posterior" : "", 1.6));
  for (size_t i = 0; i < density_points; ++i) top = maximum(top, dp[i]);
  for (size_t i = 0; i < density_points; ++i) top = maximum(top, dq[i]);
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "posterior IQR / prior IQR = %.2f", ratio);
  const datamunge_status status = subtitle.failed ? no_memory() : captions(plot, name,
      datamunge_text_n(subtitle.data, subtitle.size), name, datamunge_text_of(first ? "Density" : ""));
  datamunge_text_buffer_free(&subtitle);
  DATAMUNGE_TRY(status);
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, lo, hi));
  return datamunge_plot_PlotSettings_set_y_limits(settings, 0, top * (first ? 1.35 : 1.08));
}

datamunge_status datamunge_bayes_plot_prior_posterior_panel(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 prior,
    datamunge_cvec_f64 posterior, datamunge_text name, bool first_panel) {
  if (prior.size < 2 || posterior.size < 2 || !prior.data || !posterior.data)
    return invalid("plot_prior_posterior", "need at least 2 draws of each");
  if (name.size && !name.data) return invalid("plot_prior_posterior", "missing parameter name");
  const size_t longest = prior.size > posterior.size ? prior.size : posterior.size;
  double* sorted = datamunge_calloc(longest, sizeof(*sorted));
  if (!sorted) return no_memory();
  copy(sorted, prior);
  qsort(sorted, prior.size, sizeof(*sorted), compare_doubles);
  const double prior_lo = quantile(sorted, prior.size, 0.1), prior_hi = quantile(sorted, prior.size, 0.9);
  const double prior_iqr = quantile(sorted, prior.size, 0.75) - quantile(sorted, prior.size, 0.25);
  copy(sorted, posterior);
  qsort(sorted, posterior.size, sizeof(*sorted), compare_doubles);
  const double lo = minimum(prior_lo, quantile(sorted, posterior.size, 0.005));
  const double hi = maximum(prior_hi, quantile(sorted, posterior.size, 0.995));
  const double post_iqr = quantile(sorted, posterior.size, 0.75) - quantile(sorted, posterior.size, 0.25);
  const datamunge_status status = prior_posterior_layers(plot, prior, posterior, name, first_panel, lo, hi,
      post_iqr / prior_iqr, sorted);
  datamunge_free(sorted);
  return status;
}

/** @brief Fills separate marginal and transition workspaces in chain order and formats each BFMI. */
static datamunge_status energy_values(const datamunge_cvec_f64* chains, size_t count, double* marginal,
    double* transition, double* contiguous, datamunge_text_buffer* subtitle) {
  for (size_t c = 0; c < count; ++c) {
    const datamunge_cvec_f64 chain = chains[c];
    if (chain.size < 4 || !chain.data) return invalid("plot_energy", "need at least 4 energies per chain");
    copy(contiguous, chain);
    const double mean = sum(chain) / (double)chain.size;
    for (size_t i = 0; i < chain.size; ++i) marginal[i] = contiguous[i] - mean;
    for (size_t i = 1; i < chain.size; ++i) transition[i - 1] = contiguous[i] - contiguous[i - 1];
    const size_t nd = chain.size - 1;
    const double center = sum(datamunge_cvec_f64_of(transition, nd)) / (double)nd;
    for (size_t i = 0; i < nd; ++i) transition[i] -= center;
    double bfmi;
    DATAMUNGE_TRY(datamunge_bayes_energy_bfmi(contiguous, chain.size, &bfmi));
    appendf(subtitle, "%s%.2f", c ? ", " : "", bfmi);
    marginal += chain.size;
    transition += nd;
  }
  return DATAMUNGE_OK;
}

/** @brief Builds the two density layers over common trimmed support and applies the original axes. */
static datamunge_status energy_layers(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 marginal,
    datamunge_cvec_f64 transition, double* sorted, datamunge_text subtitle) {
  copy(sorted, marginal);
  qsort(sorted, marginal.size, sizeof(*sorted), compare_doubles);
  const double mlo = quantile(sorted, marginal.size, 0.001), mhi = quantile(sorted, marginal.size, 0.999);
  copy(sorted, transition);
  qsort(sorted, transition.size, sizeof(*sorted), compare_doubles);
  const double lo = minimum(mlo, quantile(sorted, transition.size, 0.001));
  const double hi = maximum(mhi, quantile(sorted, transition.size, 0.999));
  double grid[density_points], m[density_points], t[density_points], top = 0;
  density_grid(lo, hi, grid);
  const datamunge_cvec_f64 g = datamunge_cvec_f64_of(grid, density_points);
  DATAMUNGE_TRY(datamunge_plot_kernel_density(marginal, g, 0, m));
  DATAMUNGE_TRY(density_area(plot, grid, m, lo, hi, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 0.25, "marginal energy E − mean", 1.6));
  DATAMUNGE_TRY(datamunge_plot_kernel_density(transition, g, 0, t));
  DATAMUNGE_TRY(density_area(plot, grid, t, lo, hi, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 0.25, "energy transition ΔE", 1.6));
  for (size_t i = 0; i < density_points; ++i) top = maximum(top, m[i]);
  for (size_t i = 0; i < density_points; ++i) top = maximum(top, t[i]);
  DATAMUNGE_TRY(captions(plot, datamunge_text_of("Energy"), subtitle, datamunge_text_of("Energy (centred)"),
      datamunge_text_of("Density")));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, lo, hi));
  return datamunge_plot_PlotSettings_set_y_limits(settings, 0, top * 1.3);
}

datamunge_status datamunge_bayes_plot_energy(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* chains, size_t count) {
  if (!chains || !count) return invalid("plot_energy", "no chains");
  size_t n = 0;
  for (size_t c = 0; c < count; ++c) {
    if (chains[c].size > SIZE_MAX - n) return no_memory();
    n += chains[c].size;
  }
  if (n < 4) return invalid("plot_energy", "need at least 4 energies per chain");
  double* workspace = datamunge_calloc(n, 3 * sizeof(*workspace));
  if (!workspace) return no_memory();
  double* transition = workspace + n;
  double* sorted = transition + n;
  datamunge_text_buffer subtitle = {0};
  datamunge_text_append(&subtitle, datamunge_text_of("E-BFMI by chain: "));
  datamunge_status status = energy_values(chains, count, workspace, transition, sorted, &subtitle);
  if (status == DATAMUNGE_OK) {
    datamunge_text_append(&subtitle, datamunge_text_of(" (below 0.3 is a warning)"));
    status = subtitle.failed ? no_memory() : energy_layers(plot, datamunge_cvec_f64_of(workspace, n),
        datamunge_cvec_f64_of(transition, n - count), sorted, datamunge_text_n(subtitle.data, subtitle.size));
  }
  datamunge_text_buffer_free(&subtitle);
  datamunge_free(workspace);
  return status;
}

datamunge_status datamunge_bayes_pool_plot_chains(datamunge_bayes_PlotChains chains, double* out, size_t size) {
  if ((chains.count && !chains.rows) || (size && !out)) return invalid("pool_chains", "missing data");
  size_t offset = 0;
  for (size_t c = 0; c < chains.count; ++c) {
    const datamunge_cvec_f64 row = chains.rows[c];
    if (row.size > size - offset || (row.size && !row.data)) return invalid("pool_chains", "invalid row or output size");
    if (row.size) copy(out + offset, row);
    offset += row.size;
  }
  return size == offset ? DATAMUNGE_OK : invalid("pool_chains", "invalid output size");
}

datamunge_status datamunge_bayes_pool_divergent(const datamunge_bayes_PlotIntRow* chains, size_t count, int* out, size_t size) {
  if ((count && !chains) || (size && !out) || size > SIZE_MAX / sizeof(*out)) return invalid("divergent_flags", "invalid output size");
  size_t offset = 0;
  for (size_t c = 0; c < count; ++c) {
    if (chains[c].size > size - offset || (chains[c].size && !chains[c].data))
      return invalid("divergent_flags", "invalid row or output size");
    if (chains[c].size) memcpy(out + offset, chains[c].data, chains[c].size * sizeof(*out));
    offset += chains[c].size;
  }
  return size == offset ? DATAMUNGE_OK : invalid("divergent_flags", "invalid output size");
}

/** @brief Copies one parameter column, reporting the legacy trace error for a short row. */
static datamunge_status trace_column(const datamunge_cvec_f64* rows, size_t n, size_t index, double* out) {
  for (size_t i = 0; i < n; ++i) {
    if (rows[i].size <= index || !rows[i].data) return invalid("plot_trace", "parameter index out of range");
    out[i] = datamunge_cvec_f64_get(rows[i], index);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_extract_trace(const datamunge_cvec_f64* warmup, size_t warmup_count,
    const datamunge_cvec_f64* draws, size_t count, size_t index, double* out, size_t size) {
  if (warmup_count > size || count != size - warmup_count || (size && !out) ||
      (warmup_count && !warmup) || (count && !draws)) return invalid("plot_trace", "missing draw rows or invalid output size");
  DATAMUNGE_TRY(trace_column(warmup, warmup_count, index, out));
  return count ? trace_column(draws, count, index, out + warmup_count) : DATAMUNGE_OK;
}

/** @brief Validates one parameter's equal-length chains. */
static datamunge_status validate_chains(datamunge_bayes_PlotChains chains, const char* who) {
  if (!chains.rows || !chains.count || !chains.rows[0].size) return invalid(who, "empty chains");
  for (size_t c = 0; c < chains.count; ++c) {
    if (chains.rows[c].size != chains.rows[0].size) return invalid(who, "chains differ in length");
    if (!chains.rows[c].data) return invalid(who, "empty chains");
  }
  return DATAMUNGE_OK;
}

/** @brief Validates all chain groups before any figure-specific validation or drawing. */
static datamunge_status validate_parameters(const datamunge_bayes_PlotChains* parameters, size_t count,
    const datamunge_text* names, size_t name_count, const char* who) {
  if (!count || !parameters || !names || name_count != count) return invalid(who, "need one name per parameter");
  for (size_t i = 0; i < count; ++i) {
    DATAMUNGE_TRY(validate_chains(parameters[i], who));
    if (names[i].size && !names[i].data) return invalid(who, "missing parameter name");
  }
  return DATAMUNGE_OK;
}

/** @brief Adapts strided input rows to the contiguous native diagnostic APIs. */
typedef struct DiagnosticRows {
  const double** rows; /**< Pointers borrowed from the input or owned workspace. */
  size_t* sizes;       /**< Length per diagnostic row. */
  double* workspace;   /**< Copied rows if any input is strided. */
} DiagnosticRows;

/** @brief Releases scratch used for contiguous diagnostic rows. */
static void free_diagnostic_rows(DiagnosticRows rows) {
  datamunge_free(rows.workspace);
  datamunge_free(rows.sizes);
  datamunge_free(rows.rows);
}

/** @brief Borrows contiguous input and copies only strided rows, skipping leading warmup. */
static datamunge_status diagnostic_rows(datamunge_bayes_PlotChains chains, size_t skip, DiagnosticRows* out) {
  DiagnosticRows rows = {0};
  const size_t n = chains.rows[0].size - skip;
  size_t strided = 0;
  for (size_t c = 0; c < chains.count; ++c) strided += chains.rows[c].stride != 1;
  if (strided > SIZE_MAX / n) return no_memory();
  rows.rows = datamunge_calloc(chains.count, sizeof(*rows.rows));
  rows.sizes = datamunge_calloc(chains.count, sizeof(*rows.sizes));
  if (strided) rows.workspace = datamunge_calloc(strided * n, sizeof(*rows.workspace));
  if (!rows.rows || !rows.sizes || (strided && !rows.workspace)) {
    free_diagnostic_rows(rows);
    return no_memory();
  }
  size_t offset = 0;
  for (size_t c = 0; c < chains.count; ++c) {
    const datamunge_cvec_f64 row = chains.rows[c];
    rows.sizes[c] = n;
    if (row.stride == 1) {
      rows.rows[c] = row.data + skip;
    } else {
      rows.rows[c] = rows.workspace + offset;
      for (size_t i = 0; i < n; ++i) rows.workspace[offset + i] = datamunge_cvec_f64_get(row, skip + i);
      offset += n;
    }
  }
  *out = rows;
  return DATAMUNGE_OK;
}

/** @brief Calculates rank-normalized R-hat and bulk/tail ESS for one parameter. */
static datamunge_status convergence(DiagnosticRows rows, size_t count, double* rhat,
    datamunge_bayes_BulkTailEffectiveSampleSize* ess) {
  datamunge_bayes_RankNormalizedRhat r;
  DATAMUNGE_TRY(datamunge_bayes_rank_normalized_rhat(rows.rows, rows.sizes, count, &r));
  *rhat = r.maximum;
  return datamunge_bayes_bulk_tail_effective_sample_size(rows.rows, rows.sizes, count, 0.05, ess);
}

/** @brief Appends summary diagnostics, omitting invalid diagnostics while propagating allocation failures. */
static datamunge_status convergence_note(datamunge_bayes_PlotChains chains, size_t skip, datamunge_text_buffer* note) {
  DiagnosticRows rows;
  DATAMUNGE_TRY(diagnostic_rows(chains, skip, &rows));
  double rhat;
  datamunge_bayes_BulkTailEffectiveSampleSize ess;
  const datamunge_status status = convergence(rows, chains.count, &rhat, &ess);
  free_diagnostic_rows(rows);
  if (status == DATAMUNGE_INVALID_ARGUMENT) {
    datamunge_clear_error();
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(status);
  appendf(note, "R-hat %.3f, bulk ESS %.0f, tail ESS %.0f", rhat, ess.bulk, ess.tail);
  return note->failed ? no_memory() : DATAMUNGE_OK;
}

/** @brief Adds a numbered chain line and uses the original palette. */
static datamunge_status chain_line(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t n,
    size_t chain, bool labeled, double alpha, double width) {
  char label[3 * sizeof(size_t) + sizeof("chain ")];
  datamunge_text text = {0};
  if (labeled) {
    const int length = snprintf(label, sizeof(label), "chain %zu", chain + 1);
    text = datamunge_text_n(label, (size_t)length);
  }
  return datamunge_plot_line(plot, x, n, y, n, text, opacity(datamunge_plot_class_color(chain), alpha), width);
}

/** @brief Draws a translucent rectangle behind the early iterations. */
static datamunge_status warmup_shading(datamunge_plot_PlotBuilder* plot, size_t warmup, double low, double high) {
  const double end = (double)warmup + 0.5;
  const double x[] = {0.5, end, end, 0.5}, y[] = {low, low, high, high};
  return datamunge_plot_polygon(plot, x, 4, y, 4, opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, 0.15), true);
}

/** @brief Sets x and y ranges in the same order as the public plot verbs. */
static datamunge_status ranges(datamunge_plot_PlotBuilder* plot, double xmin, double xmax, double ymin, double ymax) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, xmin, xmax));
  return datamunge_plot_PlotSettings_set_y_limits(settings, ymin, ymax);
}

/** @brief Applies a prefixed title and up to two formatted captions. */
static datamunge_status diagnostic_captions(datamunge_plot_PlotBuilder* plot, const char* prefix, datamunge_text name,
    const datamunge_text_buffer* subtitle, datamunge_text x, datamunge_text y) {
  datamunge_text_buffer title = {0};
  datamunge_text_append(&title, datamunge_text_of(prefix));
  datamunge_text_append(&title, name);
  const datamunge_status status = title.failed || subtitle->failed ? no_memory() :
      captions(plot, datamunge_text_n(title.data, title.size), datamunge_text_n(subtitle->data, subtitle->size), x, y);
  datamunge_text_buffer_free(&title);
  return status;
}

/** @brief Draws the raw chains and warmup band of one trace panel. */
static datamunge_status trace_panel(datamunge_plot_PlotBuilder* plot, datamunge_bayes_PlotChains chains, datamunge_text name,
    size_t warmup, bool first, double* x, double* scratch) {
  const size_t n = chains.rows[0].size;
  double lo = chains.rows[0].data[0], hi = lo;
  for (size_t c = 0; c < chains.count; ++c)
    for (size_t i = 0; i < n; ++i) {
      const double value = datamunge_cvec_f64_get(chains.rows[c], i);
      lo = minimum(lo, value);
      hi = maximum(hi, value);
    }
  const double pad = 0.05 * maximum(hi - lo, 1e-12);
  const double top = hi + pad + (first ? 0.35 * (hi - lo) : 0.0);
  if (warmup) DATAMUNGE_TRY(warmup_shading(plot, warmup, lo - pad, top));
  for (size_t c = 0; c < chains.count; ++c) {
    const datamunge_cvec_f64 row = chains.rows[c];
    if (row.stride != 1) copy(scratch, row);
    DATAMUNGE_TRY(chain_line(plot, x, row.stride == 1 ? row.data : scratch, n, c, first, 0.75, 0.7));
  }
  datamunge_text_buffer subtitle = {0};
  datamunge_status status = convergence_note(chains, warmup, &subtitle);
  if (status == DATAMUNGE_OK) {
    if (warmup) appendf(&subtitle, "%sshaded: %zu warmup iterations", subtitle.size ? "; " : "", warmup);
    status = diagnostic_captions(plot, "Trace of ", name, &subtitle, datamunge_text_of("Iteration"), name);
  }
  datamunge_text_buffer_free(&subtitle);
  DATAMUNGE_TRY(status);
  return ranges(plot, 0, (double)n + 1, lo - pad, top);
}

datamunge_status datamunge_bayes_plot_trace(datamunge_plot_PlotBuilder* panels, const datamunge_bayes_PlotChains* parameters,
    size_t count, const datamunge_text* names, size_t name_count, size_t warmup) {
  DATAMUNGE_TRY(validate_parameters(parameters, count, names, name_count, "plot_trace"));
  const size_t n = parameters[0].rows[0].size;
  if (n < 4 || warmup > n - 4) return invalid("plot_trace", "warmup must leave at least 4 kept draws");
  for (size_t i = 1; i < count; ++i)
    if (parameters[i].rows[0].size != n) return invalid("plot_trace", "parameters differ in chain length");
  double* x = datamunge_calloc(n, 2 * sizeof(*x));
  if (!x) return no_memory();
  for (size_t i = 0; i < n; ++i) x[i] = (double)(i + 1);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i)
    status = trace_panel(panels + i, parameters[i], names[i], warmup, i == 0, x, x + n);
  datamunge_free(x);
  return status;
}

/** @brief Draw value and its original pooled index for average-rank assignment. */
typedef struct RankedDraw {
  double value; /**< Value being ranked. */
  size_t index; /**< Original index, chain-major. */
} RankedDraw;

/** @brief Sorts by draw values; ties share the same rank regardless of index. */
static int compare_ranked(const void* a, const void* b) {
  return compare_doubles(&((const RankedDraw*)a)->value, &((const RankedDraw*)b)->value);
}

/** @brief Draws the uniform reference and the rank-bin counts of individual chains. */
static datamunge_status rank_histograms(datamunge_plot_PlotBuilder* plot, size_t m, size_t n, size_t bins, bool first,
    const double* rank, double* workspace, double* top) {
  size_t lower, upper;
  const double probability = 1.0 / (double)bins;
  DATAMUNGE_TRY(datamunge_random_binomial_quantile(0.005, n, probability, &lower));
  DATAMUNGE_TRY(datamunge_random_binomial_quantile(0.995, n, probability, &upper));
  const double xpoly[] = {0, (double)bins, (double)bins, 0}, ypoly[] = {(double)lower, (double)lower, (double)upper, (double)upper};
  const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY;
  DATAMUNGE_TRY(datamunge_plot_polygon(plot, xpoly, 4, ypoly, 4, opacity(grey, 0.18), true));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, (double)n / (double)bins, 0, grey, 1.0));
  *top = (double)upper;
  double* x = workspace;
  double* y = x + 2 * bins;
  double* counts = y + 2 * bins;
  for (size_t b = 0; b < bins; ++b) {
    x[2 * b] = (double)b;
    x[2 * b + 1] = (double)(b + 1);
  }
  for (size_t c = 0; c < m; ++c) {
    memset(counts, 0, bins * sizeof(*counts));
    for (size_t i = 0; i < n; ++i) {
      const size_t b = (size_t)((rank[c * n + i] - 1) * (double)bins / (double)(m * n));
      counts[b < bins ? b : bins - 1] += 1;
    }
    for (size_t b = 0; b < bins; ++b) {
      y[2 * b] = y[2 * b + 1] = counts[b];
      *top = maximum(*top, counts[b]);
    }
    DATAMUNGE_TRY(chain_line(plot, x, y, 2 * bins, c, first, 1, 1.4));
  }
  return DATAMUNGE_OK;
}

/** @brief Assigns average ranks to tied draws and draws a single rank panel. */
static datamunge_status rank_panel(datamunge_plot_PlotBuilder* plot, datamunge_bayes_PlotChains chains, datamunge_text name,
    size_t bins, bool first, double* workspace) {
  const size_t n = chains.rows[0].size;
  if (chains.count > SIZE_MAX / n) return no_memory();
  const size_t total = chains.count * n;
  RankedDraw* order = datamunge_calloc(total, sizeof(*order));
  double* rank = datamunge_calloc(total, sizeof(*rank));
  if (!order || !rank) {
    datamunge_free(order);
    datamunge_free(rank);
    return no_memory();
  }
  for (size_t c = 0; c < chains.count; ++c)
    for (size_t i = 0; i < n; ++i)
      order[c * n + i] = (RankedDraw){datamunge_cvec_f64_get(chains.rows[c], i), c * n + i};
  qsort(order, total, sizeof(*order), compare_ranked);
  for (size_t i = 0; i < total;) {
    size_t j = i;
    while (j + 1 < total && order[j + 1].value == order[i].value) ++j;
    for (size_t t = i; t <= j; ++t) rank[order[t].index] = 0.5 * (double)(i + j) + 1;
    i = j + 1;
  }
  datamunge_free(order);
  double top;
  const datamunge_status drawn = rank_histograms(plot, chains.count, n, bins, first, rank, workspace, &top);
  datamunge_free(rank);
  DATAMUNGE_TRY(drawn);
  datamunge_text_buffer subtitle = {0}, axis = {0};
  datamunge_status status = convergence_note(chains, 0, &subtitle);
  if (status == DATAMUNGE_OK) {
    if (subtitle.size) datamunge_text_append(&subtitle, datamunge_text_of("; "));
    datamunge_text_append(&subtitle, datamunge_text_of("grey: 99% range per bin under uniform ranks"));
    appendf(&axis, "Rank bin (%zu draws each)", total / bins);
    status = axis.failed ? no_memory() : diagnostic_captions(plot, "Rank plot of ", name, &subtitle,
        datamunge_text_n(axis.data, axis.size), datamunge_text_of("Draws per bin"));
  }
  datamunge_text_buffer_free(&axis);
  datamunge_text_buffer_free(&subtitle);
  DATAMUNGE_TRY(status);
  return ranges(plot, 0, (double)bins, 0, top * (first ? 1.45 : 1.1));
}

datamunge_status datamunge_bayes_plot_rank(datamunge_plot_PlotBuilder* panels, const datamunge_bayes_PlotChains* parameters,
    size_t count, const datamunge_text* names, size_t name_count, size_t bins) {
  DATAMUNGE_TRY(validate_parameters(parameters, count, names, name_count, "plot_rank"));
  if (bins < 2) return invalid("plot_rank", "need at least 2 bins");
  double* workspace = datamunge_calloc(bins, 5 * sizeof(*workspace));
  if (!workspace) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i)
    status = rank_panel(panels + i, parameters[i], names[i], bins, i == 0, workspace);
  datamunge_free(workspace);
  return status;
}

/** @brief Computes the centered correlation sequence in the original summation order. */
static void autocorrelation(const double* row, size_t n, size_t lags, double* out) {
  const double mean = sum(datamunge_cvec_f64_of(row, n)) / (double)n;
  double c0 = 0;
  for (size_t i = 0; i < n; ++i) c0 += (row[i] - mean) * (row[i] - mean);
  for (size_t lag = 0; lag < lags; ++lag) {
    double covariance = 0;
    if (c0 > 0)
      for (size_t i = 0; i < n - lag; ++i) covariance += (row[i] - mean) * (row[i + lag] - mean);
    out[lag] = c0 > 0 ? covariance / c0 : 0;
  }
}

/** @brief Draws one autocorrelation panel using borrowed contiguous diagnostic rows. */
static datamunge_status acf_layers(datamunge_plot_PlotBuilder* plot, DiagnosticRows rows, size_t m, size_t n,
    datamunge_text name, size_t lags, bool first, double* x, double* y) {
  const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT;
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, light, 1));
  double lowest = 0;
  for (size_t c = 0; c < m; ++c) {
    autocorrelation(rows.rows[c], n, lags, y);
    for (size_t i = 0; i < lags; ++i) lowest = minimum(lowest, y[i]);
    DATAMUNGE_TRY(chain_line(plot, x, y, lags, c, first, 1, 1.4));
  }
  double ess;
  datamunge_status status = datamunge_bayes_effective_sample_size(rows.rows, rows.sizes, m, &ess);
  if (status == DATAMUNGE_INVALID_ARGUMENT) datamunge_clear_error();
  else DATAMUNGE_TRY(status);
  datamunge_text_buffer subtitle = {0};
  if (status == DATAMUNGE_OK && !isnan(ess)) appendf(&subtitle, "ESS %.0f of %zu draws", ess, m * n);
  status = diagnostic_captions(plot, "Autocorrelation of ", name, &subtitle, datamunge_text_of("Lag"), datamunge_text_of("ACF"));
  datamunge_text_buffer_free(&subtitle);
  DATAMUNGE_TRY(status);
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), minimum(-0.2, lowest - 0.05), first ? 1.45 : 1.05);
}

datamunge_status datamunge_bayes_plot_chain_autocorrelation(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_PlotChains* parameters, size_t count, const datamunge_text* names, size_t name_count, size_t max_lag) {
  DATAMUNGE_TRY(validate_parameters(parameters, count, names, name_count, "plot_chain_autocorrelation"));
  for (size_t i = 0; i < count; ++i)
    if (max_lag >= parameters[i].rows[0].size) return invalid("plot_chain_autocorrelation", "lag too large");
  const size_t lags = max_lag + 1;
  double* x = datamunge_calloc(lags, 2 * sizeof(*x));
  if (!x) return no_memory();
  for (size_t i = 0; i < lags; ++i) x[i] = (double)i;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i) {
    DiagnosticRows rows;
    status = diagnostic_rows(parameters[i], 0, &rows);
    if (status == DATAMUNGE_OK) {
      status = acf_layers(panels + i, rows, parameters[i].count, parameters[i].rows[0].size, names[i], lags, i == 0, x, x + lags);
      free_diagnostic_rows(rows);
    }
  }
  datamunge_free(x);
  return status;
}

/** @brief Combines a diagnostic curve and corresponding markers in one colour. */
static datamunge_status curve(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t n,
    const char* label, datamunge_plot_RGB color) {
  DATAMUNGE_TRY(datamunge_plot_line(plot, x, n, y, n, datamunge_text_of(label), color, 1.4));
  return datamunge_plot_points(plot, x, n, y, n, (datamunge_text){0}, color, 4);
}

/** @brief Publishes a diagnostic caption with an optional formatted subtitle, then frees the subtitle. */
static datamunge_status finish_captions(datamunge_plot_PlotBuilder* plot, const char* title,
    datamunge_text_buffer* subtitle, const char* x, const char* y) {
  const datamunge_status status = subtitle->failed ? no_memory() : captions(plot, datamunge_text_of(title),
      datamunge_text_n(subtitle->data, subtitle->size), datamunge_text_of(x), datamunge_text_of(y));
  datamunge_text_buffer_free(subtitle);
  return status;
}

/** @brief Constructs the three original ESS diagnostics sharing one chain mapping. */
static datamunge_status ess_panels(datamunge_plot_PlotBuilder* panels, DiagnosticRows rows, size_t m, size_t n,
    datamunge_text name, size_t intervals, double* lx, double* ly) {
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED;
  double qx[19], qy[19], gx[10], bulk[10], tail[10], top = 400, gtop = 400;
  for (size_t i = 0; i < intervals; ++i) {
    const double a = (double)i / (double)intervals, b = (double)(i + 1) / (double)intervals;
    lx[i] = 0.5 * (a + b);
    DATAMUNGE_TRY(datamunge_bayes_local_effective_sample_size(rows.rows, rows.sizes, m, a, b, ly + i));
    top = maximum(top, ly[i]);
  }
  for (size_t i = 0; i < 19; ++i) {
    qx[i] = 0.05 * (double)(i + 1);
    DATAMUNGE_TRY(datamunge_bayes_quantile_effective_sample_size(rows.rows, rows.sizes, m, qx[i], qy + i));
    top = maximum(top, qy[i]);
  }
  size_t prefixes = 0;
  for (size_t s = 1; s <= 10; ++s) {
    const size_t len = (n / 10) * s + ((n % 10) * s) / 10;
    if (len < 8) continue;
    for (size_t c = 0; c < m; ++c) rows.sizes[c] = len;
    datamunge_bayes_BulkTailEffectiveSampleSize result;
    DATAMUNGE_TRY(datamunge_bayes_bulk_tail_effective_sample_size(rows.rows, rows.sizes, m, 0.05, &result));
    gx[prefixes] = (double)(len * m);
    bulk[prefixes] = result.bulk;
    tail[prefixes++] = result.tail;
    gtop = maximum(maximum(gtop, result.bulk), result.tail);
  }
  for (size_t i = 0; i < 3; ++i) DATAMUNGE_TRY(datamunge_plot_abline(panels + i, 400, 0, red, 1));
  DATAMUNGE_TRY(curve(panels, lx, ly, intervals, "", blue));
  DATAMUNGE_TRY(curve(panels + 1, qx, qy, 19, "", blue));
  DATAMUNGE_TRY(curve(panels + 2, gx, bulk, prefixes, "bulk", blue));
  DATAMUNGE_TRY(curve(panels + 2, gx, tail, prefixes, "tail", datamunge_plot_class_color(2)));
  datamunge_text_buffer sub = {0};
  appendf(&sub, "%zu quantile intervals; red: 400", intervals);
  DATAMUNGE_TRY(finish_captions(panels, "Local efficiency", &sub, "Quantile", "ESS"));
  DATAMUNGE_TRY(ranges(panels, 0, 1, 0, top * 1.08));
  datamunge_text_append(&sub, datamunge_text_of("ESS for quantiles of "));
  datamunge_text_append(&sub, name);
  DATAMUNGE_TRY(finish_captions(panels + 1, "Quantile efficiency", &sub, "Quantile", "ESS"));
  DATAMUNGE_TRY(ranges(panels + 1, 0, 1, 0, top * 1.08));
  DATAMUNGE_TRY(captions(panels + 2, datamunge_text_of("Efficiency against draws"), datamunge_text_of("first k draws of every chain"),
      datamunge_text_of("Total draws"), datamunge_text_of("ESS")));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(panels + 2), 0, gtop * 1.3);
}

datamunge_status datamunge_bayes_plot_ess(datamunge_plot_PlotBuilder* panels, datamunge_bayes_PlotChains chains,
    datamunge_text name, size_t intervals) {
  if (intervals < 2) return invalid("plot_ess", "need at least 2 intervals");
  DATAMUNGE_TRY(validate_chains(chains, "plot_ess"));
  const size_t n = chains.rows[0].size;
  if (n < 8) return invalid("plot_ess", "need at least 8 draws per chain");
  if (name.size && !name.data) return invalid("plot_ess", "missing parameter name");
  if (chains.count > SIZE_MAX / n) return no_memory();
  DiagnosticRows rows;
  DATAMUNGE_TRY(diagnostic_rows(chains, 0, &rows));
  double* local = datamunge_calloc(intervals, 2 * sizeof(*local));
  const datamunge_status status = local ? ess_panels(panels, rows, chains.count, n, name, intervals, local, local + intervals) : no_memory();
  datamunge_free(local);
  free_diagnostic_rows(rows);
  return status;
}

/** @brief Calculates convergence summaries and draws the paired parameter panels. */
static datamunge_status convergence_panels(datamunge_plot_PlotBuilder* panels, const datamunge_bayes_PlotChains* parameters,
    size_t count, const datamunge_text* names, double* rhat, datamunge_plot_RGB* colors, datamunge_text* labels) {
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE, red = DATAMUNGE_STATS_PLOT_RED;
  double* bulk = rhat + count;
  double* tail = bulk + count;
  double* y = tail + count;
  size_t flagged = 0;
  for (size_t i = 0; i < count; ++i) {
    DiagnosticRows rows;
    DATAMUNGE_TRY(diagnostic_rows(parameters[i], 0, &rows));
    datamunge_bayes_BulkTailEffectiveSampleSize e;
    const datamunge_status status = convergence(rows, parameters[i].count, rhat + i, &e);
    free_diagnostic_rows(rows);
    DATAMUNGE_TRY(status);
    bulk[i] = e.bulk;
    tail[i] = e.tail;
    y[i] = (double)(count - 1 - i);
    labels[count - 1 - i] = names[i];
    colors[i] = rhat[i] > 1.01 ? red : blue;
    flagged += rhat[i] > 1.01;
  }
  double rlo = rhat[0], rhi = rhat[0], blo = bulk[0], tlo = tail[0], ehi = 400;
  for (size_t i = 0; i < count; ++i) {
    rlo = minimum(rlo, rhat[i]);
    rhi = maximum(rhi, rhat[i]);
    blo = minimum(blo, bulk[i]);
    tlo = minimum(tlo, tail[i]);
    ehi = maximum(maximum(ehi, bulk[i]), tail[i]);
  }
  DATAMUNGE_TRY(datamunge_plot_abline_v(panels, 1.01, red, 1));
  DATAMUNGE_TRY(datamunge_plot_points_colored(panels, rhat, count, y, count, colors, count, 6));
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(panels, labels, count));
  datamunge_text_buffer sub = {0};
  appendf(&sub, "largest %.3f; %zu above 1.01 (red line)", rhi, flagged);
  DATAMUNGE_TRY(finish_captions(panels, "Rank-normalized R-hat", &sub, "R-hat", ""));
  DATAMUNGE_TRY(ranges(panels, minimum(0.995, rlo - 0.002), maximum(1.02, rhi * 1.005), -0.6, (double)count - 0.4));
  DATAMUNGE_TRY(datamunge_plot_abline_v(panels + 1, 400, red, 1));
  DATAMUNGE_TRY(datamunge_plot_points(panels + 1, bulk, count, y, count, datamunge_text_of("bulk"), blue, 6));
  DATAMUNGE_TRY(datamunge_plot_points(panels + 1, tail, count, y, count, datamunge_text_of("tail"), datamunge_plot_class_color(2), 6));
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(panels + 1, labels, count));
  appendf(&sub, "smallest %.0f; red line: 400", minimum(blo, tlo));
  DATAMUNGE_TRY(finish_captions(panels + 1, "Effective sample size", &sub, "ESS", ""));
  return ranges(panels + 1, 0, ehi * 1.08, -0.6, (double)count - 0.4 + 0.12 * (double)count + 0.6);
}

datamunge_status datamunge_bayes_plot_convergence(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_PlotChains* parameters, size_t count, const datamunge_text* names, size_t name_count) {
  DATAMUNGE_TRY(validate_parameters(parameters, count, names, name_count, "plot_convergence"));
  double* coords = datamunge_calloc(count, 4 * sizeof(*coords));
  datamunge_plot_RGB* colors = datamunge_calloc(count, sizeof(*colors));
  datamunge_text* labels = datamunge_calloc(count, sizeof(*labels));
  const datamunge_status status = coords && colors && labels ?
      convergence_panels(panels, parameters, count, names, coords, colors, labels) : no_memory();
  datamunge_free(labels);
  datamunge_free(colors);
  datamunge_free(coords);
  return status;
}

/** @brief Draws one sampler chain, padding missing warmup diagnostics with NaN. */
static datamunge_status sampler_lines(datamunge_plot_PlotBuilder* panels, const datamunge_bayes_SamplerPlotChain* r,
    size_t chain, double* work, size_t capacity, size_t* divergences) {
  double* x = work;
  double* ls = x + capacity;
  double* td = ls + capacity;
  double* ac = td + capacity;
  double* dx = ac + capacity;
  double* dd = dx + capacity;
  double* da = dd + capacity;
  const double missing = copysign(NAN, 1.0);
  const size_t warm = r->warmup_step_size.size, n = warm + r->draws;
  for (size_t i = 0; i < warm; ++i) {
    x[i] = (double)(i + 1);
    ls[i] = log10(datamunge_cvec_f64_get(r->warmup_step_size, i));
    td[i] = i < r->warmup_depth.size ? (double)r->warmup_depth.data[i] : missing;
    ac[i] = i < r->warmup_accept.size ? datamunge_cvec_f64_get(r->warmup_accept, i) : missing;
  }
  const double final = log10(r->final_step_size);
  size_t marked = 0;
  for (size_t i = 0; i < r->draws; ++i) {
    const size_t j = i + warm;
    x[j] = (double)(j + 1);
    ls[j] = final;
    td[j] = (double)r->depth.data[i];
    ac[j] = datamunge_cvec_f64_get(r->accept, i);
    if (r->divergent.data[i]) {
      dx[marked] = x[j];
      dd[marked] = td[j];
      da[marked++] = ac[j];
    }
  }
  if (marked > SIZE_MAX - *divergences) return no_memory();
  *divergences += marked;
  const datamunge_text empty = {0};
  const datamunge_plot_RGB color = opacity(datamunge_plot_class_color(chain), 0.35), red = DATAMUNGE_STATS_PLOT_RED;
  DATAMUNGE_TRY(chain_line(panels, x, ls, n, chain, true, 0.7, 1.0));
  DATAMUNGE_TRY(datamunge_plot_line(panels + 1, x, n, td, n, empty, color, 0.6));
  DATAMUNGE_TRY(datamunge_plot_line(panels + 2, x, n, ac, n, empty, color, 0.5));
  if (marked) {
    DATAMUNGE_TRY(datamunge_plot_points(panels + 1, dx, marked, dd, marked, empty, red, 3.5));
    DATAMUNGE_TRY(datamunge_plot_points(panels + 2, dx, marked, da, marked, empty, red, 3.5));
  }
  return DATAMUNGE_OK;
}

/** @brief Describes the sampler iteration range and diagnostic limits. */
typedef struct SamplerRanges {
  size_t warm;     /**< Warmup shading width, taken from the first chain. */
  size_t extent;   /**< Maximum warmup plus retained iterations over all chains. */
  double step_lo;  /**< Minimum raw step size. */
  double step_hi;  /**< Maximum raw step size. */
  double depth_hi; /**< Maximum depth, floored to one. */
} SamplerRanges;

/** @brief Validates the sampler input and finds axis limits before drawing. */
static datamunge_status sampler_ranges(const datamunge_bayes_SamplerPlotChain* chains, size_t count, SamplerRanges* range) {
  *range = (SamplerRanges){chains[0].warmup_step_size.size, 0, INFINITY, -INFINITY, 1};
  for (size_t c = 0; c < count; ++c) {
    const datamunge_bayes_SamplerPlotChain* r = chains + c;
    if (r->depth.size != r->draws || r->accept.size != r->draws || r->divergent.size != r->draws ||
        (r->draws && (!r->depth.data || !r->accept.data || !r->divergent.data)))
      return invalid("plot_sampler_parameters", "chains lack per-draw diagnostics");
    const size_t warm = r->warmup_step_size.size;
    if ((warm && !r->warmup_step_size.data) || (r->warmup_depth.size && !r->warmup_depth.data) ||
        (r->warmup_accept.size && !r->warmup_accept.data)) return invalid("plot_sampler_parameters", "missing warmup diagnostics");
    if (r->draws > SIZE_MAX - warm) return no_memory();
    const size_t total = warm + r->draws;
    if (range->extent < total) range->extent = total;
    for (size_t i = 0; i < warm; ++i) {
      const double value = datamunge_cvec_f64_get(r->warmup_step_size, i);
      range->step_lo = minimum(range->step_lo, value);
      range->step_hi = maximum(range->step_hi, value);
    }
    range->step_lo = minimum(range->step_lo, r->final_step_size);
    range->step_hi = maximum(range->step_hi, r->final_step_size);
    for (size_t i = 0; i < r->depth.size; ++i) range->depth_hi = maximum(range->depth_hi, (double)r->depth.data[i]);
    for (size_t i = 0; i < r->warmup_depth.size; ++i) range->depth_hi = maximum(range->depth_hi, (double)r->warmup_depth.data[i]);
  }
  return DATAMUNGE_OK;
}

/** @brief Draws sampler panels in their original layer order and sets ranges and labels. */
static datamunge_status sampler_panels(datamunge_plot_PlotBuilder* panels, const datamunge_bayes_SamplerPlotChain* chains,
    size_t count, double target, SamplerRanges range, double* work) {
  const double llo = log10(range.step_lo), lhi = log10(range.step_hi), xmax = (double)range.extent + 1;
  if (range.warm) DATAMUNGE_TRY(warmup_shading(panels, range.warm, llo - 0.1, lhi + 0.1));
  size_t divergences = 0;
  for (size_t c = 0; c < count; ++c)
    DATAMUNGE_TRY(sampler_lines(panels, chains + c, c, work, range.extent, &divergences));
  if (range.warm) {
    DATAMUNGE_TRY(warmup_shading(panels + 1, range.warm, -0.05, 12.0));
    DATAMUNGE_TRY(warmup_shading(panels + 2, range.warm, -0.05, 1.05));
  }
  if (!isnan(target))
    DATAMUNGE_TRY(datamunge_plot_abline(panels + 2, target, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 1));
  datamunge_text_buffer subtitle = {0};
  datamunge_text_append(&subtitle, datamunge_text_of("log10 scale; final "));
  for (size_t c = 0; c < count; ++c) appendf(&subtitle, "%s%.3g", c ? ", " : "", chains[c].final_step_size);
  DATAMUNGE_TRY(finish_captions(panels, "Step size", &subtitle, "Iteration", "log10 step size"));
  DATAMUNGE_TRY(ranges(panels, 0, xmax, llo - 0.1, lhi + 0.1 + 0.45 * (lhi - llo + 0.2)));
  appendf(&subtitle, "red: %zu divergent iterations%s", divergences, range.warm ? "; shaded: warmup" : "");
  DATAMUNGE_TRY(finish_captions(panels + 1, "Tree depth", &subtitle, "Iteration", "Depth"));
  DATAMUNGE_TRY(ranges(panels + 1, 0, xmax, -0.05, range.depth_hi + 0.5));
  if (!isnan(target)) appendf(&subtitle, "black: adaptation target %g", target);
  DATAMUNGE_TRY(finish_captions(panels + 2, "Acceptance statistic", &subtitle, "Iteration", "Acceptance"));
  return ranges(panels + 2, 0, xmax, -0.05, 1.05);
}

datamunge_status datamunge_bayes_plot_sampler_parameters(datamunge_plot_PlotBuilder* panels,
    const datamunge_bayes_SamplerPlotChain* chains, size_t count, double target_accept) {
  if (!count || !chains) return invalid("plot_sampler_parameters", "no chains");
  SamplerRanges range;
  DATAMUNGE_TRY(sampler_ranges(chains, count, &range));
  double* work = datamunge_calloc(range.extent ? range.extent : 1, 7 * sizeof(*work));
  if (!work) return no_memory();
  const datamunge_status status = sampler_panels(panels, chains, count, target_accept, range, work);
  datamunge_free(work);
  return status;
}
