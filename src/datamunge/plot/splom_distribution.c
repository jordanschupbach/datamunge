/** @file splom_distribution.c
 *  @brief Native one-dimensional distribution panels of a pairs plot.
 */
#include <datamunge/plot/splom_distribution.h>

#include "../base/order_statistic.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/splom_numeric.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Grid dimensions for one-dimensional density evaluation. */
enum {
  curve_size = 64 /**< Number of samples in each density curve. */
};

/** @brief Label ink of Splom headings. */
static const datamunge_plot_RGB heading = {55,65,81,1};

/** @brief Outline, box strokes and whiskers. */
static const datamunge_plot_RGB ink = {31,41,55,1};

/** @brief Row-ordered finite observations partitioned into contiguous groups. */
typedef struct Samples {
  size_t* ends;    /**< Exclusive end of each group. */
  double* values;  /**< Owning observation array. */
  size_t count;    /**< Total retained values. */
  size_t largest;  /**< Largest group size, for shared workspace. */
} Samples;

/** @brief Cached range and density samples for one group. */
typedef struct Curve {
  double lo;                    /**< First abscissa. */
  double hi;                    /**< Last abscissa. */
  double density[curve_size];   /**< Samples in increasing abscissa order. */
  bool available;               /**< Whether a density was computed. */
} Curve;

/** @brief Reports insufficient workspace memory. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate Splom distribution panel");
}

/** @brief Reports overflow before allocating a panel's scratch arrays. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Splom::panel: too many observations or groups");
}

/** @brief Reports a missing usable value in the numeric diagonal. */
static datamunge_status empty_column(datamunge_text name) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: column %.*s has no finite values",
      name.size > INT_MAX ? INT_MAX : (int)name.size, name.data ? name.data : "");
}

/** @brief Reports a mixed panel with no complete rows. */
static datamunge_status empty_pair(datamunge_text category, datamunge_text numeric) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: no complete rows for %.*s vs %.*s",
      category.size > INT_MAX ? INT_MAX : (int)category.size, category.data ? category.data : "",
      numeric.size > INT_MAX ? INT_MAX : (int)numeric.size, numeric.data ? numeric.data : "");
}

/** @brief Releases the partitioned observations. */
static void samples_free(Samples samples) {
  datamunge_free(samples.values);
  datamunge_free(samples.ends);
}

/** @brief Fills contiguous groups, retaining the input order inside each group. */
static datamunge_status collect(const double* values, size_t count, const int* ids, size_t groups, Samples* out) {
  if (count > SIZE_MAX / sizeof(double) || groups > SIZE_MAX / sizeof(size_t)) return too_large();
  if (!groups) return DATAMUNGE_OK;
  size_t* ends = datamunge_calloc(groups, sizeof(*ends));
  if (!ends) return no_memory();
  size_t retained = 0, largest = 0;
  for (size_t i = 0; i < count; ++i) {
    const int code = ids ? ids[i] : 0;
    if (code < 0 || !isfinite(values[i])) continue;
    if ((size_t)code >= groups) {
      datamunge_free(ends);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: group index out of range");
    }
    ++ends[(size_t)code];
    ++retained;
  }
  if (!retained) {
    datamunge_free(ends);
    return DATAMUNGE_OK;
  }
  double* sorted_by_group = datamunge_alloc(retained * sizeof(*sorted_by_group));
  if (!sorted_by_group) {
    datamunge_free(ends);
    return no_memory();
  }
  size_t start = 0;
  for (size_t i = 0; i < groups; ++i) {
    const size_t n = ends[i];
    if (n > largest) largest = n;
    ends[i] = start;
    start += n;
  }
  for (size_t i = 0; i < count; ++i) {
    const int code = ids ? ids[i] : 0;
    if (code >= 0 && isfinite(values[i])) sorted_by_group[ends[(size_t)code]++] = values[i];
  }
  *out = (Samples){ends, sorted_by_group, retained, largest};
  return DATAMUNGE_OK;
}

/** @brief Copies a color with its existing opacity scaled. */
static datamunge_plot_RGB opacity(datamunge_plot_RGB color, double scale) {
  color.alpha *= scale;
  return color;
}

/** @brief Quantile by linear interpolation of type 7. */
static double quantile(const double* sorted, size_t n, double probability) {
  const double h = ((double)n - 1.0) * probability;
  const size_t lo = (size_t)floor(h), hi = lo + 1 < n ? lo + 1 : n - 1;
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

/** @brief Silverman's normal-reference bandwidth in the original accumulation order. */
static double bandwidth(const double* sorted, size_t n) {
  if (n < 2) return 0;
  double mean = 0, squares = 0;
  for (size_t i = 0; i < n; ++i) mean += sorted[i];
  mean /= (double)n;
  for (size_t i = 0; i < n; ++i) {
    const double centered = sorted[i] - mean;
    squares += centered * centered;
  }
  const double sd = sqrt(squares / ((double)n - 1.0));
  const double iqr = (quantile(sorted,n,.75) - quantile(sorted,n,.25)) / 1.34;
  const double spread = iqr > 0 && iqr < sd ? iqr : sd;
  return .9 * spread * pow((double)n, -.2);
}

/** @brief One abscissa on a density evaluation grid. */
static double grid_value(double lo, double hi, size_t i) {
  return lo + (hi - lo) * (double)i / (double)(curve_size - 1);
}

/** @brief Evaluates each curve and returns the maximum density over all groups. */
static double estimate(Curve* curves, Samples samples, size_t groups, double* sorted, const double* common) {
  double peak = 0;
  for (size_t g = 0; g < groups; ++g) {
    const size_t start = g ? samples.ends[g-1] : 0;
    const size_t count = samples.ends[g] - start;
    curves[g].available = false;
    if (count < 2) continue;
    memcpy(sorted, samples.values + start, count * sizeof(*sorted));
    datamunge_sort_ordered_f64(sorted, sorted + samples.largest, count);
    const double bw = bandwidth(sorted, count);
    if (!(bw > 0.0)) continue;
    Curve* c = curves + g;
    c->lo = common ? common[0] : sorted[0];
    c->hi = common ? common[1] : sorted[count - 1];
    c->available = true;
    const double normalizer = (double)count * bw * sqrt(2.0 * 0x1.921fb54442d18p+1);
    for (size_t i = 0; i < curve_size; ++i) {
      const double at = grid_value(c->lo, c->hi, i);
      double sum = 0;
      for (size_t j = 0; j < count; ++j) {
        const double z = (at - sorted[j]) / bw;
        sum += exp(-.5 * z * z);
      }
      c->density[i] = sum / normalizer;
      if (peak < c->density[i]) peak = c->density[i];
    }
  }
  return peak;
}

/** @brief Uses the standard histogram binning and places the title above the highest bar. */
static datamunge_status histogram(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomDistribution* column, size_t bins) {
  Samples samples = {0};
  DATAMUNGE_TRY(collect(column->values, column->count, NULL, 1, &samples));
  if (!samples.count) return empty_column(column->name);
  double lo = samples.values[0], hi = lo, peak = 0;
  const size_t index = plot->vt->series_count(plot->self);
  const datamunge_status status = datamunge_plot_hist_layer(plot, samples.values, samples.count, bins,
      (datamunge_text){0}, column->color);
  samples_free(samples);
  if (status != DATAMUNGE_OK) return status;
  datamunge_plot_DataSeriesView bars;
  plot->vt->series_at(plot->self, index, &bars);
  for (size_t i = 0; i < bars.nx; ++i) {
    if (bars.x[i] < lo) lo = bars.x[i];
    if (hi < bars.x[i]) hi = bars.x[i];
    if (peak < bars.y[i]) peak = bars.y[i];
  }
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, 1.3 * peak));
  return datamunge_plot_text(plot, (lo + hi) * .5, 1.15 * peak, column->name, heading, 12, .5);
}

/** @brief Fills the grouped densities first, then strokes them in the same palette order. */
static datamunge_status draw_diagonal(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomDistribution* column,
    const Curve* curves, size_t groups, const double range[2], double peak) {
  double x[curve_size + 2], y[curve_size + 2];
  for (size_t i = 0; i < curve_size; ++i) x[i] = grid_value(range[0], range[1], i);
  x[curve_size] = range[1];
  x[curve_size + 1] = range[0];
  y[curve_size] = y[curve_size + 1] = 0;
  for (size_t i = 0; i < groups; ++i) {
    if (!curves[i].available) continue;
    const datamunge_plot_RGB color = column->n_colors ? column->colors[i % column->n_colors] : column->color;
    memcpy(y, curves[i].density, curve_size * sizeof(*y));
    DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, curve_size + 2, y, curve_size + 2, opacity(color,.30), true));
  }
  for (size_t i = 0; i < groups; ++i) {
    if (!curves[i].available) continue;
    const datamunge_plot_RGB color = column->n_colors ? column->colors[i % column->n_colors] : column->color;
    DATAMUNGE_TRY(datamunge_plot_line(plot, x, curve_size, curves[i].density, curve_size,
        (datamunge_text){0}, color, 1.5));
  }
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, range[0], range[1]));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.3 * peak));
  return datamunge_plot_text(plot, (range[0] + range[1]) * .5, 1.15 * peak, column->name, heading, 12, .5);
}

datamunge_status datamunge_plot_splom_distribution(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomDistribution* column, bool density, size_t bins) {
  if (!plot || !column || (column->count && !column->values) ||
      (density && ((column->n_groups && !column->groups) || (column->n_colors && !column->colors))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing plot, observations or groups");
  if (!density) return histogram(plot, column, bins);
  const size_t groups = column->n_groups ? column->n_groups : 1;
  Samples samples = {0};
  DATAMUNGE_TRY(collect(column->values, column->count, column->n_groups ? column->groups : NULL, groups, &samples));
  if (!samples.count) return empty_column(column->name);
  datamunge_status status;
  double peak = 0;
  if (groups > SIZE_MAX / sizeof(Curve) || samples.largest > SIZE_MAX / sizeof(double) / 2) {
    status = too_large();
  } else {
    Curve* curves = datamunge_alloc(groups * sizeof(*curves));
    double* sorted = datamunge_alloc(2 * samples.largest * sizeof(*sorted));
    if (!curves || !sorted) status = no_memory();
    else {
      double range[2];
      datamunge_plot_splom_range(column->values, column->count, range);
      peak = estimate(curves, samples, groups, sorted, range);
      status = peak > 0 ? draw_diagonal(plot, column, curves, groups, range, peak) : DATAMUNGE_OK;
    }
    datamunge_free(curves);
    datamunge_free(sorted);
  }
  samples_free(samples);
  return status == DATAMUNGE_OK && !(peak > 0) ? histogram(plot, column, bins) : status;
}

/** @brief Base of the half violin relative to its category. */
static const double cloud_base = -.06;
/** @brief Width of a half violin at the shared peak density. */
static const double cloud_height = .46;
/** @brief Box center relative to its category. */
static const double box_center = -.16;
/** @brief Half the width of each quartile box. */
static const double box_half_width = .05;
/** @brief First edge of the jitter strip relative to the category. */
static const double rain_lo = -.42;
/** @brief Last edge of the jitter strip relative to the category. */
static const double rain_hi = -.26;

/** @brief Accumulates the three box strokes per group in the segment builder's order. */
typedef struct BoxStrokes {
  double* a0;  /**< Start in category units. */
  double* v0;  /**< Start in data units. */
  double* a1;  /**< End in category units. */
  double* v1;  /**< End in data units. */
  size_t size; /**< Number of segments. */
} BoxStrokes;

/** @brief Draws a polygon with category coordinates on the requested axis. */
static datamunge_status polygon(datamunge_plot_PlotBuilder* plot, const double* across, const double* along, size_t n,
    bool vertical, datamunge_plot_RGB color, bool filled) {
  return datamunge_plot_polygon(plot, vertical ? across : along, n, vertical ? along : across, n, color, filled);
}

/** @brief Builds a cloud from the kernel curve or draws a flat bar for a constant group. */
static datamunge_status cloud(datamunge_plot_PlotBuilder* plot, const Curve* curve, double first,
    double center, double peak, bool vertical, datamunge_plot_RGB color) {
  double across[curve_size+2], along[curve_size+2];
  const double base = center + cloud_base;
  size_t count = 4;
  if (curve->available && peak > 0) {
    count = curve_size + 2;
    for (size_t i = 0; i < curve_size; ++i) {
      across[i] = base + cloud_height * curve->density[i] / peak;
      along[i] = grid_value(curve->lo, curve->hi, i);
    }
    across[curve_size] = across[curve_size+1] = base;
    along[curve_size] = along[curve_size-1];
    along[curve_size+1] = along[0];
  } else {
    const double abs_first = fabs(first), thickness = .01 * (abs_first > 1 ? abs_first : 1);
    across[0] = across[3] = base;
    across[1] = across[2] = base + cloud_height;
    along[0] = along[1] = first - thickness;
    along[2] = along[3] = first + thickness;
  }
  DATAMUNGE_TRY(polygon(plot, across, along, count, vertical, opacity(color,.75), true));
  return polygon(plot, across, along, count, vertical, ink, false);
}

/** @brief Outputs each raw observation with the original deterministic golden-ratio jitter. */
static datamunge_status rain(datamunge_plot_PlotBuilder* plot, const double* values, size_t n,
    double* jitter, double center, bool vertical, datamunge_plot_RGB color) {
  for (size_t i = 0; i < n; ++i) {
    const double u = fmod((double)(i + 1) * .6180339887498949, 1.0);
    jitter[i] = center + rain_lo + (rain_hi - rain_lo) * u;
  }
  return datamunge_plot_points(plot, vertical ? jitter : values, n, vertical ? values : jitter, n,
      (datamunge_text){0}, opacity(color,.55), 1.6);
}

/** @brief Draws the white quartile box and queues median and whisker strokes. */
static datamunge_status box(datamunge_plot_PlotBuilder* plot, const double* sorted, size_t n,
    double center, bool vertical, BoxStrokes* strokes) {
  const double q1 = quantile(sorted,n,.25), q3 = quantile(sorted,n,.75), median = quantile(sorted,n,.5);
  const double fence = 1.5 * (q3 - q1);
  size_t lo = 0, hi = n;
  while (lo < n && sorted[lo] < q1 - fence) ++lo;
  while (hi && q3 + fence < sorted[hi-1]) --hi;
  const double whisker_lo = lo < n && sorted[lo] < q1 ? sorted[lo] : q1;
  const double whisker_hi = hi && q3 < sorted[hi-1] ? sorted[hi-1] : q3;
  const double at = center + box_center;
  const double b0 = at - box_half_width, b1 = at + box_half_width;
  const double across[] = {b0,b1,b1,b0}, along[] = {q1,q1,q3,q3};
  const size_t i = strokes->size;
  strokes->a0[i] = b0;
  strokes->a1[i] = b1;
  strokes->v0[i] = strokes->v1[i] = median;
  strokes->a0[i+1] = strokes->a1[i+1] = at;
  strokes->v0[i+1] = whisker_lo;
  strokes->v1[i+1] = q1;
  strokes->a0[i+2] = strokes->a1[i+2] = at;
  strokes->v0[i+2] = q3;
  strokes->v1[i+2] = whisker_hi;
  strokes->size += 3;
  DATAMUNGE_TRY(polygon(plot, across, along, 4, vertical, (datamunge_plot_RGB){255,255,255,1}, true));
  return polygon(plot, across, along, 4, vertical, ink, false);
}

/** @brief Sets numeric limits and emits truncated category ticks in input level order. */
static datamunge_status ticks(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomCategory* category,
    const datamunge_plot_SplomDistribution* numeric, bool vertical, double* positions, datamunge_text* labels) {
  datamunge_plot_PlotSettings* s = datamunge_plot_settings(plot);
  const size_t groups = category->n_levels;
  const double width = (double)s->width - s->margin_left - s->margin_right;
  const double horizontal = (width / ((double)groups + .2) - 2.0) / 5.0;
  double range[2];
  datamunge_plot_splom_range(numeric->values, numeric->count, range);
  for (size_t i = 0; i < groups; ++i) {
    positions[i] = (double)i;
    labels[i] = category->levels[i];
    const double max_bytes = vertical ? (horizontal > 1 ? horizontal : 1) : 10;
    if (max_bytes < (double)labels[i].size) labels[i].size = (size_t)max_bytes;
  }
  const double lo = -.6, hi = (double)groups - .4;
  if (vertical) {
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, lo, hi));
    DATAMUNGE_TRY(datamunge_plot_x_ticks(plot, positions, groups, labels, groups));
    return datamunge_plot_PlotSettings_set_y_limits(s, range[0], range[1]);
  }
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, lo, hi));
  DATAMUNGE_TRY(datamunge_plot_y_ticks(plot, positions, groups, labels, groups));
  return datamunge_plot_PlotSettings_set_x_limits(s, range[0], range[1]);
}

/** @brief Draws the raincloud components with workspace shared between groups. */
static datamunge_status draw_raincloud(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomCategory* category,
    const datamunge_plot_SplomDistribution* numeric, const datamunge_plot_RGB* colors, bool vertical, Samples samples,
    Curve* curves, double* sorted, double* other, datamunge_text* labels) {
  const size_t groups = category->n_levels;
  const double peak = estimate(curves, samples, groups, sorted, NULL);
  BoxStrokes strokes = {other, other + 3*groups, other + 6*groups, other + 9*groups, 0};
  double* scratch = sorted + samples.largest;
  for (size_t g = 0; g < groups; ++g) {
    const size_t start = g ? samples.ends[g-1] : 0;
    const size_t n = samples.ends[g] - start;
    if (!n) continue;
    const double* values = samples.values + start;
    const double center = (double)g;
    DATAMUNGE_TRY(cloud(plot, curves + g, values[0], center, peak, vertical, colors[g]));
    DATAMUNGE_TRY(rain(plot, values, n, scratch, center, vertical, colors[g]));
    memcpy(sorted, values, n * sizeof(*sorted));
    datamunge_sort_ordered_f64(sorted, scratch, n);
    DATAMUNGE_TRY(box(plot, sorted, n, center, vertical, &strokes));
  }

  const size_t n = strokes.size;
  DATAMUNGE_TRY(datamunge_plot_segments(plot, vertical ? strokes.a0 : strokes.v0, n,
      vertical ? strokes.v0 : strokes.a0, n, vertical ? strokes.a1 : strokes.v1, n,
      vertical ? strokes.v1 : strokes.a1, n, ink, 1.5));
  return ticks(plot, category, numeric, vertical, other, labels);
}

datamunge_status datamunge_plot_splom_raincloud(datamunge_plot_PlotBuilder* plot,
    const datamunge_plot_SplomCategory* category, const datamunge_plot_SplomDistribution* numeric,
    const datamunge_plot_RGB* colors, bool vertical) {
  if (!plot || !category || !numeric || (numeric->count && (!numeric->values || !category->codes)) ||
      (category->n_levels && (!colors || !category->levels)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing plot, observations or categories");
  const size_t groups = category->n_levels;
  if (groups > SIZE_MAX / sizeof(Curve) || groups > SIZE_MAX / sizeof(double) / 12 ||
      groups > SIZE_MAX / sizeof(datamunge_text)) return too_large();
  Samples samples = {0};
  DATAMUNGE_TRY(collect(numeric->values, numeric->count, category->codes, groups, &samples));
  if (!samples.count) return empty_pair(category->name, numeric->name);
  datamunge_status status;
  if (samples.largest > SIZE_MAX / sizeof(double) / 2) {
    status = too_large();
  } else {
    Curve* curves = datamunge_alloc(groups * sizeof(*curves));
    double* sorted = datamunge_alloc(2 * samples.largest * sizeof(*sorted));
    double* other = datamunge_alloc(12 * groups * sizeof(*other));
    datamunge_text* labels = datamunge_alloc(groups * sizeof(*labels));
    status = curves && sorted && other && labels ?
        draw_raincloud(plot,category,numeric,colors,vertical,samples,curves,sorted,other,labels) : no_memory();
    datamunge_free(curves);
    datamunge_free(sorted);
    datamunge_free(other);
    datamunge_free(labels);
  }
  samples_free(samples);
  return status;
}
